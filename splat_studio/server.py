"""FastAPI server for Splat Studio monocular 3D reconstruction."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import mimetypes
import os
import re
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
LIMIT = int(os.environ.get("SPLAT_VIEW_SPLATS", "2500000"))
MAX_UPLOAD = 20 * 1024 * 1024
MAX_IMPORT_BYTES = 1_500_000_000
IMPORT_SUFFIXES = {".ply", ".splat", ".spv1"}
MAX_ACTIVE = 3
MAX_PAUSED = 8
MAX_FINISHED = 8
TTL = int(os.environ.get("SPLAT_JOB_TTL", "86400"))
PAUSED_TTL = 1800
LOG = logging.getLogger("splat_studio")

# Windows registry can map .js to text/plain, breaking ES module imports.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

if LIMIT < 1:
    raise ValueError("Choose a positive splat limit.")
if TTL < 1:
    raise ValueError("Choose a positive job TTL.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch

    from splat_studio.layered.pipeline import LayeredRunner
    from splat_studio.layered.sam3_refine import Sam3Refiner
    from splat_studio.point_cloud import PointCloudExtractor

    cpu_threads = os.environ.get("SPLAT_CPU_THREADS")
    if cpu_threads:
        torch.set_num_threads(max(1, int(cpu_threads)))

    with tempfile.TemporaryDirectory(
        prefix="splat-studio-", ignore_cleanup_errors=True
    ) as storage:
        app.state.storage = Path(storage)
        app.state.pool = ThreadPoolExecutor(max_workers=1)
        app.state.layered_runner = LayeredRunner()
        app.state.sam3_refiner = Sam3Refiner()
        app.state.point_cloud_extractor = PointCloudExtractor()
        app.state.jobs = {}
        app.state.tasks = set()
        idle_task = asyncio.create_task(_point_cloud_idle_loop(app))
        try:
            yield
        finally:
            idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await idle_task
            if app.state.tasks:
                await asyncio.gather(*app.state.tasks, return_exceptions=True)
            app.state.sam3_refiner.unload()
            app.state.point_cloud_extractor.unload()
            app.state.pool.shutdown()


def _unload_point_cloud(state) -> None:
    """Release any warm MoGe-3 point-cloud extractor before heavy GPU work."""
    extractor = getattr(state, "point_cloud_extractor", None)
    if extractor is not None:
        extractor.unload()


async def _point_cloud_idle_loop(app: FastAPI) -> None:
    """Periodically unload the point-cloud extractor after its idle TTL."""
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(15.0)
        extractor = getattr(app.state, "point_cloud_extractor", None)
        if extractor is None:
            continue
        now = time.monotonic()
        if extractor.is_idle(now):
            await loop.run_in_executor(
                app.state.pool, extractor.maybe_unload_idle, now
            )


app = FastAPI(
    title="Splat Studio", lifespan=lifespan, docs_url=None, redoc_url=None
)


def advance(job, name, now):
    previous = job["_step"]
    if previous == name:
        return
    if previous is not None:
        elapsed = job["_seconds"].get(previous, 0.0)
        job["_seconds"][previous] = elapsed + now - job["_since"]
    job["_step"] = name
    job["_since"] = now


def public(job):
    seconds = job["_seconds"].copy()
    active = job["_step"]
    if active is not None:
        seconds[active] = (
            seconds.get(active, 0.0) + time.monotonic() - job["_since"]
        )
    return {
        **{
            key: value
            for key, value in job.items()
            if not key.startswith("_") and key != "finished"
        },
        "workflow": {
            "current": active,
            "seconds": {
                name: round(elapsed, 3) for name, elapsed in seconds.items()
            },
        },
    }


def _touch_finished_job(job: dict | None) -> None:
    """Refresh sliding expiration timestamp when a ready job is accessed."""
    if job is not None and job.get("phase") == "ready" and "finished" in job:
        job["finished"] = time.monotonic()


def prune(state):
    now = time.monotonic()
    finished = [
        (key, job["finished"])
        for key, job in state.jobs.items()
        if "finished" in job
    ]
    for index, (key, timestamp) in enumerate(
        sorted(finished, key=lambda item: item[1], reverse=True)
    ):
        if state.jobs[key].get("_export_tasks"):
            continue
        if index >= MAX_FINISHED or now - timestamp > TTL:
            delete_scene_files(state.storage / f"{key}.splat")
            del state.jobs[key]

    paused = [
        (key, job["_paused_at"])
        for key, job in state.jobs.items()
        if job.get("phase") == "awaiting_mask" and "_paused_at" in job
    ]
    for index, (key, timestamp) in enumerate(
        sorted(paused, key=lambda item: item[1], reverse=True)
    ):
        if index >= MAX_PAUSED or now - timestamp > PAUSED_TTL:
            state.jobs[key].pop("_sam_instances", None)
            if hasattr(state, "sam3_refiner"):
                state.sam3_refiner.clear_job_cache(key)
            delete_scene_files(state.storage / f"{key}.splat")
            del state.jobs[key]


def delete_scene_files(target: Path):
    target.unlink(missing_ok=True)
    target.with_suffix(".spv1").unlink(missing_ok=True)
    target.with_suffix(".ply").unlink(missing_ok=True)
    target.with_suffix(".pt").unlink(missing_ok=True)
    target.with_suffix(".upload").unlink(missing_ok=True)
    target.with_suffix(".mask.png").unlink(missing_ok=True)
    target.with_suffix(".metadata.json").unlink(missing_ok=True)
    for source_file in target.parent.glob(f"{target.stem}.source.*"):
        source_file.unlink(missing_ok=True)
    hybrid_dir = target.parent / f"{target.stem}_hybrid"
    if hybrid_dir.is_dir():
        import shutil

        shutil.rmtree(hybrid_dir, ignore_errors=True)


def _active_count(jobs: dict) -> int:
    """Count jobs currently queued or executing (excluding paused/finished)."""
    return sum(
        "finished" not in job and job.get("phase") != "awaiting_mask"
        for job in jobs.values()
    )


def _paused_count(jobs: dict) -> int:
    """Count jobs paused at awaiting_mask."""
    return sum(job.get("phase") == "awaiting_mask" for job in jobs.values())


def resolve_mode(raw_mode: str | None) -> str:
    """Resolve reconstruction mode ('layered' or 'full')."""
    if raw_mode is None:
        return "layered"
    if raw_mode not in {"layered", "full"}:
        raise HTTPException(400, "Mode must be layered or full.")
    return raw_mode


def resolve_full_quality(raw_quality: str | None) -> str:
    """Resolve Full Scene quality preset ('fast', 'high', or 'full')."""
    if raw_quality is None:
        return "high"
    key = raw_quality.strip().lower()
    if key not in {"fast", "high", "full"}:
        raise HTTPException(400, "Quality must be fast, high, or full.")
    return key


def _make_job_callbacks(job: dict):
    """Build thread-safe publish and step callbacks for an executor job."""
    loop = asyncio.get_running_loop()

    def publish(phase, percent):
        loop.call_soon_threadsafe(
            job.update, {"phase": phase, "progress": percent}
        )

    def step(name):
        loop.call_soon_threadsafe(advance, job, name, time.monotonic())

    return loop, publish, step


def _fail_job(job: dict, target: Path, detail: str) -> None:
    """Clean up artifacts and transition a job into the error state."""
    delete_scene_files(target)
    job.update(phase="error", detail=detail)
    job["finished"] = time.monotonic()
    advance(job, None, job["finished"])


def _run_full_scene(state, source: Path, target: Path, publish, step, opts):
    """Execute Full Scene reconstruction (gs-refine or MoGe-3 fallback)."""
    from splat_studio.layered.pipeline import FullSceneRequest
    from splat_studio.model import device_for

    if hasattr(state, "sam3_refiner"):
        state.sam3_refiner.unload()
    _unload_point_cloud(state)

    quality, auto_objects, export_meshes, object_preset = opts
    hybrid_dir = target.parent / f"{target.stem}_hybrid"
    req = FullSceneRequest(
        source=source,
        splat_out=target,
        device=device_for(),
        limit=LIMIT,
        publish=publish,
        step=step,
        quality=quality,
        auto_objects=auto_objects,
        export_meshes=export_meshes,
        object_preset=object_preset,
        hybrid_dir=hybrid_dir,
    )
    return state.layered_runner.reconstruct_full(req)


async def _maybe_autosave(
    state,
    job: dict,
    target: Path,
    source: Path | None,
    mask_path: Path | None,
    scene: dict,
) -> None:
    """Autosave finished generation assets without failing the job."""
    from splat_studio.autosave import (
        AutosaveRequest,
        autosave_generation_assets,
        resolve_autosave_dir,
    )

    autosave_root = resolve_autosave_dir(ROOT)
    if autosave_root is None:
        return
    req = AutosaveRequest(
        job_id=job["id"],
        mode=job["mode"],
        storage_base=target,
        source_path=source,
        mask_path=mask_path,
        filename=job.get("_filename"),
        scene=dict(scene),
        autosave_root=autosave_root,
        workflow=public(job).get("workflow"),
    )
    try:
        saved_dir = await asyncio.get_running_loop().run_in_executor(
            state.pool, autosave_generation_assets, req
        )
    except Exception:
        LOG.exception("Autosave failed for job %s", job["id"])
        return
    scene["autosave_dir"] = str(saved_dir)
    LOG.info("Autosaved job %s assets to %s", job["id"], saved_dir)


async def process_full_job(
    state,
    job,
    source: Path,
    quality: str = "high",
    auto_objects: bool = False,
    export_meshes: bool = False,
    object_preset: str = "vehicles",
) -> None:
    """Run full-scene reconstruction in the executor thread."""
    loop, publish, step = _make_job_callbacks(job)
    target = state.storage / f"{job['id']}.splat"
    opts = (quality, auto_objects, export_meshes, object_preset)
    try:
        scene = await loop.run_in_executor(
            state.pool,
            _run_full_scene,
            state,
            source,
            target,
            publish,
            step,
            opts,
        )
        scene["url"] = f"/api/jobs/{job['id']}/scene"
        if target.with_suffix(".spv1").is_file():
            scene["viewer_url"] = f"/api/jobs/{job['id']}/viewer"
        scene["ply_url"] = f"/api/jobs/{job['id']}/scene.ply"
        scene["prepare_ply_url"] = scene["ply_url"]
        if scene.get("has_hybrid"):
            scene["hybrid_scene_url"] = (
                f"/api/jobs/{job['id']}/hybrid/scene.json"
            )
            scene["hybrid_url"] = (
                f"/?hybrid=/api/jobs/{job['id']}/hybrid/scene.json"
            )
        await _maybe_autosave(state, job, target, source, None, scene)
        job.update(phase="ready", progress=100, scene=scene)
    except ValueError as exc:
        _fail_job(job, target, str(exc))
    except Exception:
        LOG.exception("Full-scene reconstruction failed")
        _fail_job(
            job,
            target,
            "Scene reconstruction failed. Check the server log.",
        )
    finally:
        source.unlink(missing_ok=True)
        source.with_suffix(".mask.png").unlink(missing_ok=True)
        job["finished"] = time.monotonic()
        advance(job, None, job["finished"])
        prune(state)


def _run_segment(state, source: Path, mask_path: Path):
    """Execute Phase 1 BiRefNet segmentation in the worker thread."""
    from splat_studio.model import device_for

    _unload_point_cloud(state)
    return state.layered_runner.segment(source, mask_path, device_for())


async def segment_job(state, job, source: Path) -> None:
    """Run Phase 1 segmentation and pause the job at awaiting_mask."""
    loop, publish, step = _make_job_callbacks(job)
    target = state.storage / f"{job['id']}.splat"
    mask_path = state.storage / f"{job['id']}.mask.png"
    try:
        step("segment")
        publish("segmenting", 20)
        meta = await loop.run_in_executor(
            state.pool, _run_segment, state, source, mask_path
        )
        now = time.monotonic()
        advance(job, None, now)
        job.update(
            phase="awaiting_mask",
            progress=100,
            _paused_at=now,
            mask_url=f"/api/jobs/{job['id']}/mask",
            mask_meta=meta,
        )
    except ValueError as exc:
        _fail_job(job, target, str(exc))
    except Exception:
        LOG.exception("Layered segmentation failed")
        _fail_job(
            job, target, "Subject segmentation failed. Check the server log."
        )
    finally:
        prune(state)


@dataclass(frozen=True)
class _ReconstructTask:
    """Bundled arguments for a Phase 2 layered job."""

    state: object
    job: dict
    source: Path
    mask_path: Path
    settings: object


def _run_reconstruct(task: _ReconstructTask, publish, step):
    """Execute Phase 2 layered reconstruction in the worker thread."""
    from splat_studio.layered.pipeline import ReconstructRequest
    from splat_studio.model import device_for

    if hasattr(task.state, "sam3_refiner"):
        task.state.sam3_refiner.unload()
    _unload_point_cloud(task.state)

    target = task.state.storage / f"{task.job['id']}.splat"
    req = ReconstructRequest(
        source=task.source,
        mask_path=task.mask_path,
        splat_out=target,
        settings=task.settings,
        device=device_for(),
        limit=LIMIT,
        publish=publish,
        step=step,
    )
    return task.state.layered_runner.reconstruct(req)


async def reconstruct_job(task: _ReconstructTask) -> None:
    """Run Phase 2 reconstruction to produce .splat and .pt."""
    loop, publish, step = _make_job_callbacks(task.job)
    target = task.state.storage / f"{task.job['id']}.splat"
    try:
        scene = await loop.run_in_executor(
            task.state.pool, _run_reconstruct, task, publish, step
        )
        scene["url"] = f"/api/jobs/{task.job['id']}/scene"
        if target.with_suffix(".spv1").is_file():
            scene["viewer_url"] = f"/api/jobs/{task.job['id']}/viewer"
        scene["ply_url"] = f"/api/jobs/{task.job['id']}/scene.ply"
        scene["prepare_ply_url"] = scene["ply_url"]
        await _maybe_autosave(
            task.state, task.job, target, task.source, task.mask_path, scene
        )
        task.job.update(phase="ready", progress=100, scene=scene)
    except ValueError as exc:
        _fail_job(target=target, job=task.job, detail=str(exc))
    except Exception:
        LOG.exception("Layered reconstruction failed")
        _fail_job(
            target=target,
            job=task.job,
            detail="Layered reconstruction failed. Check the server log.",
        )
    finally:
        task.source.unlink(missing_ok=True)
        task.mask_path.unlink(missing_ok=True)
        task.job["finished"] = time.monotonic()
        advance(task.job, None, task.job["finished"])
        prune(task.state)


def runtime_device() -> str:
    """Return the active compute device name for status reporting."""
    from splat_studio.model import device_for

    return device_for().type


@app.get("/api/status")
async def status():
    from splat_studio.layered.gs_refine_bridge import gs_refine_status
    from splat_studio.layered.sam3_refine import sam3_status
    from splat_studio.layered.sam3d import sam3d_status
    from splat_studio.layered.video import is_ffmpeg_available
    from splat_studio.scene_objects.blender_export import blender_status

    gs_refine_available, gs_refine_detail = gs_refine_status()
    sam3d_available, sam3d_detail = sam3d_status()
    sam3_available, sam3_detail = sam3_status()
    bl_status = blender_status()
    return {
        "ready": True,
        "backend": "torch",
        "device": runtime_device(),
        "detail": None,
        "example": (WEB / "assets/example.json").is_file(),
        "max_bytes": MAX_UPLOAD,
        "max_import_bytes": MAX_IMPORT_BYTES,
        "gs_refine_available": gs_refine_available,
        "gs_refine_detail": gs_refine_detail,
        "sam3d_available": sam3d_available,
        "sam3d_detail": sam3d_detail,
        "sam3_available": sam3_available,
        "sam3_detail": sam3_detail,
        "ffmpeg_available": is_ffmpeg_available(),
        "blender_available": bl_status.available,
        "blender_path": bl_status.executable,
        "blender_detail": bl_status.detail,
    }


async def _stream_upload(request: Request, source: Path) -> None:
    """Stream request body to source file within size and timeout limits."""
    size = 0
    with source.open("wb") as file:
        async with asyncio.timeout(90):
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Choose an image under 20 MB.")
                file.write(chunk)
    if not size:
        raise HTTPException(400, "Choose an image to upload.")


@app.post("/api/jobs", status_code=202)
async def create_job(
    request: Request,
    mode: str | None = None,
    quality: str | None = None,
    auto_objects: bool = False,
    export_meshes: bool = False,
    object_preset: str = "vehicles",
    filename: str | None = None,
):
    resolved_mode = resolve_mode(mode)
    resolved_quality = resolve_full_quality(quality)
    preset = object_preset.strip().lower()
    if preset not in {"vehicles", "street", "all"}:
        raise HTTPException(
            400, "object_preset must be vehicles, street, or all."
        )
    state = request.app.state
    prune(state)
    if _active_count(state.jobs) >= MAX_ACTIVE:
        raise HTTPException(
            429, "The processor is busy. Try again when a job completes."
        )
    if resolved_mode == "layered" and _paused_count(state.jobs) >= MAX_PAUSED:
        raise HTTPException(
            429,
            "Too many paused jobs awaiting mask review. Finish or cancel one first.",
        )

    identifier = uuid.uuid4().hex
    job = {
        "id": identifier,
        "phase": "uploading",
        "progress": 0,
        "mode": resolved_mode,
        "_filename": filename,
        "_step": "upload",
        "_since": time.monotonic(),
        "_seconds": {},
    }
    state.jobs[identifier] = job
    source = state.storage / f"{identifier}.upload"
    try:
        await _stream_upload(request, source)
    except BaseException:
        source.unlink(missing_ok=True)
        del state.jobs[identifier]
        raise

    advance(job, "queue", time.monotonic())
    job.update(phase="queued", progress=12)
    coro = (
        segment_job(state, job, source)
        if resolved_mode == "layered"
        else process_full_job(
            state,
            job,
            source,
            quality=resolved_quality,
            auto_objects=auto_objects,
            export_meshes=export_meshes,
            object_preset=preset,
        )
    )
    task = asyncio.create_task(coro)
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return public(job)


def _serve_hybrid_file(base_dir: Path, rel_path: str) -> FileResponse:
    """Serve a file safely confined within a hybrid bundle directory."""
    target = (base_dir / rel_path).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        raise HTTPException(404, "Hybrid asset not found.")
    mime_map = {
        ".json": "application/json",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".ply": "application/octet-stream",
        ".py": "text/x-python",
        ".blend": "application/octet-stream",
    }
    suffix = target.suffix.lower()
    media_type = mime_map.get(suffix, "application/octet-stream")
    cache_hdr = (
        "no-cache"
        if suffix in {".json", ".ply", ".glb", ".py", ".blend"}
        else "private, max-age=300"
    )
    return FileResponse(
        target,
        media_type=media_type,
        headers={"Cache-Control": cache_hdr},
    )


@app.get("/api/jobs/{identifier}/hybrid/{rel_path:path}")
async def hybrid_asset(identifier: str, rel_path: str, request: Request):
    """Serve assets inside a job's hybrid Mesh + 3DGS bundle safely."""
    state = request.app.state
    job = state.jobs.get(identifier)
    _touch_finished_job(job)
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job.get("phase") == "error":
        raise HTTPException(404, "Hybrid bundle unavailable.")
    base_dir = (state.storage / f"{identifier}_hybrid").resolve()
    return _serve_hybrid_file(base_dir, rel_path)


@app.get("/api/jobs/{identifier}/source")
async def job_source_file(identifier: str, request: Request):
    """Serve the saved source image for an imported autosave job."""
    from splat_studio.autosave import source_media_type

    state = request.app.state
    job = state.jobs.get(identifier)
    _touch_finished_job(job)
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job.get("phase") == "error":
        raise HTTPException(404, "This source image is unavailable.")
    matches = sorted(state.storage.glob(f"{identifier}.source.*"))
    src = next((p for p in matches if p.is_file()), None)
    if src is None:
        raise HTTPException(404, "This source image is unavailable.")
    return FileResponse(
        src,
        media_type=source_media_type(src),
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/jobs/{identifier}/mask")
async def mask_file(identifier: str, request: Request):
    """Serve the 8-bit grayscale subject mask PNG for a job."""
    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    mask_path = state.storage / f"{identifier}.mask.png"
    if job is None or job.get("phase") == "error" or not mask_path.is_file():
        raise HTTPException(404, "This mask is unavailable.")
    return FileResponse(
        mask_path,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )


@dataclass(frozen=True)
class _ReconstructPayload:
    mode: str | None = None
    edge_grow: int = 0
    edge_feather: int = 1
    inpaint_bg: bool = True
    quality: str | None = None
    auto_objects: bool = False
    export_meshes: bool = False
    object_preset: str = "vehicles"
    mask_bytes: bytes | None = None


def _parse_int_field(value: object, name: str, default: int) -> int:
    """Parse an integer form/JSON field, rejecting booleans and non-ints."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise HTTPException(400, f"{name} must be an integer.")
    if isinstance(value, float) and not value.is_integer():
        raise HTTPException(400, f"{name} must be an integer.")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"{name} must be an integer.") from exc


def _parse_bool_field(value: object, name: str, default: bool) -> bool:
    """Parse a boolean form/JSON field."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1"}:
            return True
        if norm in {"false", "0"}:
            return False
    raise HTTPException(400, f"{name} must be a boolean.")


async def _parse_reconstruct_multipart(
    request: Request,
) -> _ReconstructPayload:
    """Parse multipart/form-data payload for POST /reconstruct."""
    form = await request.form()
    raw_mode = form.get("mode")
    req_mode = str(raw_mode) if raw_mode is not None else None
    edge_grow = _parse_int_field(form.get("edge_grow"), "edge_grow", 0)
    edge_feather = _parse_int_field(form.get("edge_feather"), "edge_feather", 1)
    inpaint_bg = _parse_bool_field(form.get("inpaint_bg"), "inpaint_bg", True)
    mask_upload = form.get("mask")
    mask_bytes: bytes | None = None
    if mask_upload is not None and hasattr(mask_upload, "read"):
        data = await mask_upload.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Mask file exceeds 20 MB.")
        if data:
            mask_bytes = data
    return _ReconstructPayload(
        mode=req_mode,
        edge_grow=edge_grow,
        edge_feather=edge_feather,
        inpaint_bg=inpaint_bg,
        mask_bytes=mask_bytes,
    )


async def _parse_reconstruct_body(request: Request) -> _ReconstructPayload:
    """Parse multipart or JSON payload for POST /reconstruct."""
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        return await _parse_reconstruct_multipart(request)

    raw_body = await request.body()
    if not raw_body:
        return _ReconstructPayload()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "JSON payload must be an object.")
    raw_mode = payload.get("mode")
    req_mode = str(raw_mode) if raw_mode is not None else None
    raw_quality = payload.get("quality")
    req_quality = str(raw_quality) if raw_quality is not None else None
    raw_preset = payload.get("object_preset")
    req_preset = (
        str(raw_preset).strip().lower()
        if raw_preset is not None
        else "vehicles"
    )
    return _ReconstructPayload(
        mode=req_mode,
        edge_grow=_parse_int_field(payload.get("edge_grow"), "edge_grow", 0),
        edge_feather=_parse_int_field(
            payload.get("edge_feather"), "edge_feather", 1
        ),
        inpaint_bg=_parse_bool_field(
            payload.get("inpaint_bg"), "inpaint_bg", True
        ),
        quality=req_quality,
        auto_objects=_parse_bool_field(
            payload.get("auto_objects"), "auto_objects", False
        ),
        export_meshes=_parse_bool_field(
            payload.get("export_meshes"), "export_meshes", False
        ),
        object_preset=req_preset,
    )


@dataclass(frozen=True)
class _FocusImagePayload:
    defocus_strength: float = 0.5
    edge_grow: int = 0
    edge_feather: int = 1
    mask_bytes: bytes | None = None


def _parse_float_field(value: object, name: str, default: float) -> float:
    """Parse a finite float form/JSON field, rejecting booleans and NaN/Inf."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise HTTPException(400, f"{name} must be a number.")
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"{name} must be a number.") from exc
    if not math.isfinite(parsed):
        raise HTTPException(400, f"{name} must be a finite number.")
    return parsed


def _parse_defocus_strength(value: object) -> float:
    """Parse and validate defocus_strength in [0.0, 1.0]."""
    parsed = _parse_float_field(value, "defocus_strength", 0.5)
    if parsed < 0.0 or parsed > 1.0:
        raise HTTPException(400, "defocus_strength must be between 0 and 1.")
    return parsed


def _safe_download_stem(filename: str | None) -> str:
    """Sanitize an uploaded filename stem for Content-Disposition headers."""
    raw = Path(filename).stem if filename else ""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._")
    return cleaned[:64] or "photo"


async def _parse_focus_image_multipart(
    request: Request,
) -> _FocusImagePayload:
    """Parse multipart/form-data payload for POST /focus-image."""
    form = await request.form()
    strength = _parse_defocus_strength(form.get("defocus_strength"))
    edge_grow = _parse_int_field(form.get("edge_grow"), "edge_grow", 0)
    edge_feather = _parse_int_field(form.get("edge_feather"), "edge_feather", 1)
    mask_upload = form.get("mask")
    mask_bytes: bytes | None = None
    if mask_upload is not None and hasattr(mask_upload, "read"):
        data = await mask_upload.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Mask file exceeds 20 MB.")
        if data:
            mask_bytes = data
    return _FocusImagePayload(
        defocus_strength=strength,
        edge_grow=edge_grow,
        edge_feather=edge_feather,
        mask_bytes=mask_bytes,
    )


async def _parse_focus_image_body(request: Request) -> _FocusImagePayload:
    """Parse multipart or JSON payload for POST /focus-image."""
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        return await _parse_focus_image_multipart(request)

    raw_body = await request.body()
    if not raw_body:
        return _FocusImagePayload()
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "JSON payload must be an object.")
    return _FocusImagePayload(
        defocus_strength=_parse_defocus_strength(
            payload.get("defocus_strength")
        ),
        edge_grow=_parse_int_field(payload.get("edge_grow"), "edge_grow", 0),
        edge_feather=_parse_int_field(
            payload.get("edge_feather"), "edge_feather", 1
        ),
    )


def _require_awaiting_mask_job(state, identifier: str) -> tuple[dict, Path]:
    """Touch, prune, validate awaiting_mask job, and return (job, source)."""
    job = state.jobs.get(identifier)
    if job is not None and job.get("phase") == "awaiting_mask":
        job["_paused_at"] = time.monotonic()
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(
            404, "This job has expired. Upload the image again."
        )
    if job.get("phase") != "awaiting_mask":
        raise HTTPException(409, "Job is not awaiting mask confirmation.")
    source = state.storage / f"{identifier}.upload"
    if not source.is_file():
        raise HTTPException(404, "Uploaded source image is missing.")
    return job, source


def _run_sam_call(state: object, fn, *args):
    """Unload warm point-cloud weights on the pool thread before SAM 3."""
    _unload_point_cloud(state)
    return fn(*args)


async def _read_point_cloud_upload(request: Request) -> bytes:
    """Read raw body or multipart ``file`` upload within upload limits."""
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        raw_length = request.headers.get("content-length")
        if raw_length is not None:
            try:
                declared_len = int(raw_length)
            except ValueError:
                declared_len = -1
            if declared_len > MAX_UPLOAD + 64 * 1024:
                raise HTTPException(413, "Choose an image under 20 MB.")
        form = await request.form()
        try:
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(
                    400, "Choose an image file field named 'file'."
                )
            data = await upload.read(MAX_UPLOAD + 1)
        finally:
            await form.close()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Choose an image under 20 MB.")
        if not data:
            raise HTTPException(400, "Choose an image to upload.")
        return bytes(data)

    buf = bytearray()
    async with asyncio.timeout(90):
        async for chunk in request.stream():
            buf.extend(chunk)
            if len(buf) > MAX_UPLOAD:
                raise HTTPException(413, "Choose an image under 20 MB.")
    if not buf:
        raise HTTPException(400, "Choose an image to upload.")
    return bytes(buf)


@app.post("/api/pointcloud/moge3")
async def pointcloud_moge3_endpoint(
    request: Request,
    max_edge: int = 1024,
    moge_version: int = 3,
    filename: str | None = None,
):
    """Extract a single-pass MoGe-3/MoGe-2 ``MGP1`` point cloud."""
    from splat_studio.point_cloud import clamp_max_edge

    del filename
    if moge_version not in (2, 3):
        raise HTTPException(400, "moge_version must be 2 or 3.")
    image_bytes = await _read_point_cloud_upload(request)
    clamped_edge = clamp_max_edge(max_edge)
    state = request.app.state
    extractor = getattr(state, "point_cloud_extractor", None)
    if extractor is None:
        raise HTTPException(503, "Point-cloud extractor is unavailable.")

    loop = asyncio.get_running_loop()
    try:
        blob = await loop.run_in_executor(
            state.pool,
            functools.partial(
                extractor.extract,
                image_bytes,
                max_edge=clamped_edge,
                moge_version=moge_version,
            ),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


@app.post("/api/jobs/{identifier}/sam-points")
async def sam_points_endpoint(identifier: str, request: Request):
    """Run SAM 3 multi-point mask refinement with cached image embeddings."""
    from splat_studio.layered.sam3_refine import Sam3AuthError, SamPointPrompt
    from splat_studio.model import device_for

    state = request.app.state
    job, source = _require_awaiting_mask_job(state, identifier)
    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "JSON payload must be an object.")

    raw_points = payload.get("points")
    raw_labels = payload.get("labels")
    if not isinstance(raw_points, list) or not isinstance(raw_labels, list):
        raise HTTPException(400, "points and labels must be lists.")

    points: list[tuple[float, float]] = []
    for item in raw_points:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise HTTPException(400, "Each point must be an [x, y] pair.")
        x = _parse_float_field(item[0], "point.x", 0.0)
        y = _parse_float_field(item[1], "point.y", 0.0)
        points.append((x, y))

    labels = [_parse_int_field(lbl, "label", -1) for lbl in raw_labels]
    try:
        prompt = SamPointPrompt(points=tuple(points), labels=tuple(labels))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            state.pool,
            functools.partial(
                _run_sam_call,
                state,
                state.sam3_refiner.predict_points,
                identifier,
                source,
                prompt,
                device_for(),
            ),
        )
    except Sam3AuthError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    job["_paused_at"] = time.monotonic()
    return Response(
        content=result.mask_png,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Sam3-Iou": f"{result.iou_score:.4f}",
        },
    )


@app.post("/api/jobs/{identifier}/sam-text")
async def sam_text_endpoint(identifier: str, request: Request):
    """Run SAM 3 text/concept instance segmentation on a paused job photo."""
    from splat_studio.layered.sam3_refine import (
        DEFAULT_TEXT_THRESHOLD,
        Sam3AuthError,
    )
    from splat_studio.model import device_for

    state = request.app.state
    job, source = _require_awaiting_mask_job(state, identifier)
    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(400, "JSON payload must be an object.")

    raw_text = payload.get("text")
    if not isinstance(raw_text, str):
        raise HTTPException(400, "text must be a string.")
    trimmed_text = raw_text.strip()
    if not trimmed_text or len(trimmed_text) > 120:
        raise HTTPException(
            400, "Text prompt must be between 1 and 120 characters."
        )
    threshold = _parse_float_field(
        payload.get("threshold"), "threshold", DEFAULT_TEXT_THRESHOLD
    )
    if threshold < 0.05 or threshold > 0.95:
        raise HTTPException(400, "threshold must be between 0.05 and 0.95.")

    loop = asyncio.get_running_loop()
    try:
        instances = await loop.run_in_executor(
            state.pool,
            functools.partial(
                _run_sam_call,
                state,
                state.sam3_refiner.predict_text,
                source,
                trimmed_text,
                threshold,
                device_for(),
            ),
        )
    except Sam3AuthError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    version = uuid.uuid4().hex[:8]
    job["_sam_instances"] = [inst.mask_png for inst in instances]
    job["_paused_at"] = time.monotonic()
    return {
        "prompt": raw_text.strip(),
        "instances": [
            {
                "index": inst.index,
                "score": round(inst.score, 4),
                "bbox": list(inst.bbox),
                "area_fraction": round(inst.area_fraction, 4),
                "mask_url": (
                    f"/api/jobs/{identifier}/sam-instances/{inst.index}"
                    f"?v={version}"
                ),
            }
            for inst in instances
        ],
    }


@app.get("/api/jobs/{identifier}/sam-instances/{index}")
async def sam_instance_mask_endpoint(
    identifier: str, index: int, request: Request
):
    """Serve the cached grayscale PNG mask for a SAM 3 text instance."""
    state = request.app.state
    job = state.jobs.get(identifier)
    if job is not None and job.get("phase") == "awaiting_mask":
        job["_paused_at"] = time.monotonic()
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(404, "This instance mask is unavailable.")
    cached = job.get("_sam_instances")
    if not isinstance(cached, list) or index < 0 or index >= len(cached):
        raise HTTPException(404, "This instance mask is unavailable.")
    return Response(
        content=cached[index],
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )


def _run_birefnet_refine(
    state, source: Path, mask_source: Path | bytes
) -> bytes:
    """Unload SAM 3, rerun BiRefNet tightly on the mask, and return PNG."""
    import io

    import numpy as np
    from PIL import Image, UnidentifiedImageError

    from splat_studio.layered.matting import refine_mask_with_birefnet
    from splat_studio.model import device_for, read_image

    sam3_refiner = getattr(state, "sam3_refiner", None)
    if sam3_refiner is not None:
        sam3_refiner.unload()
    _unload_point_cloud(state)

    rgb, _ = read_image(source)
    height, width = rgb.shape[:2]
    mask_input: Path | io.BytesIO = (
        mask_source
        if isinstance(mask_source, Path)
        else io.BytesIO(mask_source)
    )
    try:
        with Image.open(mask_input) as img:
            gray = img.convert("L")
            if gray.size != (width, height):
                gray = gray.resize((width, height), Image.Resampling.BILINEAR)
            mask = np.asarray(gray, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid mask PNG image.") from exc

    refined = refine_mask_with_birefnet(
        rgb, mask, state.layered_runner.matting, device_for()
    )
    buf = io.BytesIO()
    Image.fromarray(refined, mode="L").save(buf, format="PNG")
    return buf.getvalue()


@app.post("/api/jobs/{identifier}/refine-birefnet")
async def refine_birefnet_endpoint(identifier: str, request: Request):
    """Rerun BiRefNet tightly on the current subject mask for fine edges."""
    state = request.app.state
    job, source = _require_awaiting_mask_job(state, identifier)

    content_type = request.headers.get("content-type", "")
    mask_bytes: bytes | None = None
    if "multipart/form-data" in content_type:
        form = await request.form()
        mask_upload = form.get("mask")
        if mask_upload is not None and hasattr(mask_upload, "read"):
            data = await mask_upload.read()
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "Mask file exceeds 20 MB.")
            if data:
                mask_bytes = data

    mask_source: Path | bytes
    if mask_bytes is not None:
        mask_source = mask_bytes
    else:
        mask_path = state.storage / f"{identifier}.mask.png"
        if not mask_path.is_file():
            raise HTTPException(404, "Mask file is missing.")
        mask_source = mask_path

    loop = asyncio.get_running_loop()
    try:
        png_bytes = await loop.run_in_executor(
            state.pool,
            functools.partial(_run_birefnet_refine, state, source, mask_source),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    job["_paused_at"] = time.monotonic()
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )


@app.post("/api/jobs/{identifier}/focus-image")
async def focus_image_endpoint(identifier: str, request: Request):
    """Render and download a full-resolution subject-in-focus PNG."""
    from splat_studio.layered.defocus import (
        DefocusSettings,
        render_focus_png_bytes,
    )

    state = request.app.state
    job = state.jobs.get(identifier)
    if job is not None and job.get("phase") == "awaiting_mask":
        job["_paused_at"] = time.monotonic()
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(
            404, "This job has expired. Upload the image again."
        )
    if job.get("phase") != "awaiting_mask":
        raise HTTPException(409, "Job is not awaiting mask confirmation.")

    parsed = await _parse_focus_image_body(request)
    source = state.storage / f"{identifier}.upload"
    if not source.is_file():
        raise HTTPException(404, "Uploaded source image is missing.")

    mask_source: Path | bytes
    if parsed.mask_bytes is not None:
        mask_source = parsed.mask_bytes
    else:
        mask_path = state.storage / f"{identifier}.mask.png"
        if not mask_path.is_file():
            raise HTTPException(404, "Mask file is missing.")
        mask_source = mask_path

    settings = DefocusSettings(
        strength=parsed.defocus_strength,
        edge_grow=parsed.edge_grow,
        edge_feather=parsed.edge_feather,
    )
    try:
        png_bytes = await asyncio.to_thread(
            render_focus_png_bytes, source, mask_source, settings
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    job["_paused_at"] = time.monotonic()
    stem = _safe_download_stem(job.get("_filename"))
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'attachment; filename="{stem}-focus.png"',
        },
    )


@app.post("/api/jobs/{identifier}/reconstruct", status_code=202)
async def reconstruct_endpoint(identifier: str, request: Request):
    """Resume a paused job into Phase 2 layered or full-scene mode."""
    from splat_studio.layered.matting import MaskSettings

    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(
            404, "This job has expired. Upload the image again."
        )
    if job.get("phase") != "awaiting_mask":
        raise HTTPException(409, "Job is not awaiting mask confirmation.")
    if _active_count(state.jobs) >= MAX_ACTIVE:
        raise HTTPException(
            429, "The processor is busy. Try again when a job completes."
        )

    parsed = await _parse_reconstruct_body(request)
    raw_mode = job.get("mode") if parsed.mode is None else parsed.mode
    resolved_mode = resolve_mode(raw_mode)
    resolved_quality = resolve_full_quality(parsed.quality)
    preset = parsed.object_preset.strip().lower()
    if resolved_mode == "full" and preset not in {"vehicles", "street", "all"}:
        raise HTTPException(
            400, "object_preset must be vehicles, street, or all."
        )
    source = state.storage / f"{identifier}.upload"
    if not source.is_file():
        raise HTTPException(404, "Uploaded source image is missing.")
    mask_path = state.storage / f"{identifier}.mask.png"
    needs_mask = resolved_mode == "layered"
    if needs_mask and parsed.mask_bytes is not None:
        mask_path.write_bytes(parsed.mask_bytes)
    if needs_mask and not mask_path.is_file():
        raise HTTPException(404, "Mask file is missing.")

    job.pop("_paused_at", None)
    job.pop("_sam_instances", None)
    if hasattr(state, "sam3_refiner"):
        state.sam3_refiner.clear_job_cache(identifier)
    advance(job, "queue", time.monotonic())
    job.update(phase="queued", progress=12, mode=resolved_mode)
    if resolved_mode == "full":
        mask_path.unlink(missing_ok=True)
        coro = process_full_job(
            state,
            job,
            source,
            quality=resolved_quality,
            auto_objects=parsed.auto_objects,
            export_meshes=parsed.export_meshes,
            object_preset=preset,
        )
    else:
        settings = MaskSettings(
            edge_grow=parsed.edge_grow,
            edge_feather=parsed.edge_feather,
            inpaint_bg=parsed.inpaint_bg,
        )
        coro = reconstruct_job(
            _ReconstructTask(state, job, source, mask_path, settings)
        )

    task = asyncio.create_task(coro)
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return public(job)


@app.delete("/api/jobs/{identifier}")
async def delete_job(identifier: str, request: Request):
    """Cancel or remove a paused or finished job and delete its files."""
    state = request.app.state
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(
            404, "This job does not exist or has already expired."
        )
    if job.get("phase") not in {"awaiting_mask", "ready", "error"}:
        raise HTTPException(409, "Cannot delete an actively running job.")
    job.pop("_sam_instances", None)
    if hasattr(state, "sam3_refiner"):
        state.sam3_refiner.clear_job_cache(identifier)
    delete_scene_files(state.storage / f"{identifier}.splat")
    del state.jobs[identifier]
    return {"deleted": True, "id": identifier}


@app.get("/api/jobs/{identifier}")
async def job_status(identifier: str, request: Request):
    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(
            404, "This job has expired. Upload the image again."
        )
    return public(job)


@app.get("/api/jobs/{identifier}/scene")
async def scene_file(identifier: str, request: Request):
    state = request.app.state
    job = state.jobs.get(identifier)
    if job is None or job["phase"] != "ready":
        raise HTTPException(404, "This scene is unavailable.")
    _touch_finished_job(job)
    return FileResponse(
        state.storage / f"{identifier}.splat",
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


async def _stream_import_upload(request: Request, dest: Path) -> None:
    """Stream an exported splat upload up to MAX_IMPORT_BYTES."""
    size = 0
    with dest.open("wb") as file:
        async with asyncio.timeout(300):
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_IMPORT_BYTES:
                    raise HTTPException(
                        413, "Choose a splat file under 1.5 GB."
                    )
                file.write(chunk)
    if not size:
        raise HTTPException(400, "Choose a splat file to import.")


def _run_scene_import(
    suffix: str, base: Path, identifier: str
) -> dict[str, object]:
    """Convert or inspect an imported splat file in the executor thread."""
    from splat_studio.viewer_pack import (
        import_ply_to_spv1,
        inspect_splat_file,
        inspect_spv1_file,
    )

    if suffix == ".ply":
        meta = import_ply_to_spv1(
            base.with_suffix(".ply"), base.with_suffix(".spv1"), limit=LIMIT
        )
        meta["viewer_url"] = f"/api/jobs/{identifier}/viewer"
        meta["ply_url"] = f"/api/jobs/{identifier}/scene.ply"
        return meta
    if suffix == ".splat":
        meta = inspect_splat_file(base)
        meta["url"] = f"/api/jobs/{identifier}/scene"
        return meta
    meta = inspect_spv1_file(base.with_suffix(".spv1"))
    meta["viewer_url"] = f"/api/jobs/{identifier}/viewer"
    return meta


@app.post("/api/scenes/import")
async def import_scene(request: Request, filename: str = "scene.ply"):
    """Import an already exported ``.ply``, ``.splat``, or ``.spv1`` scene."""
    suffix = Path(filename).suffix.lower()
    if suffix not in IMPORT_SUFFIXES:
        raise HTTPException(400, "Choose a .ply, .splat, or .spv1 splat file.")
    state = request.app.state
    prune(state)
    identifier = uuid.uuid4().hex
    base = state.storage / f"{identifier}.splat"
    dest = base if suffix == ".splat" else base.with_suffix(suffix)
    t_start = time.monotonic()
    try:
        await _stream_import_upload(request, dest)
        scene = await asyncio.get_running_loop().run_in_executor(
            state.pool, _run_scene_import, suffix, base, identifier
        )
    except ValueError as exc:
        delete_scene_files(base)
        raise HTTPException(400, str(exc)) from exc
    except BaseException:
        delete_scene_files(base)
        raise

    now = time.monotonic()
    job = {
        "id": identifier,
        "phase": "ready",
        "progress": 100,
        "mode": "import",
        "scene": scene,
        "finished": now,
        "_step": None,
        "_since": now,
        "_seconds": {"pack": round(now - t_start, 3)},
    }
    state.jobs[identifier] = job
    prune(state)
    return public(job)


@app.get("/api/jobs/{identifier}/viewer")
async def viewer_file(identifier: str, request: Request):
    state = request.app.state
    job = state.jobs.get(identifier)
    path = state.storage / f"{identifier}.spv1"
    if job is None or job["phase"] != "ready" or not path.is_file():
        raise HTTPException(404, "This viewer scene is unavailable.")
    _touch_finished_job(job)
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


def ply_job(request: Request, identifier: str):
    state = request.app.state
    _touch_finished_job(state.jobs.get(identifier))
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job["phase"] != "ready":
        raise HTTPException(
            404,
            "This PLY export has expired. Upload the photo again to export it.",
        )
    return state, job, state.storage / f"{identifier}.ply"


async def prepare_ply(state, job, destination: Path):
    from splat_studio.model import export_retained_ply

    scene = job["scene"]
    source = state.storage / f"{job['id']}.pt"
    try:
        await asyncio.get_running_loop().run_in_executor(
            state.pool,
            functools.partial(
                export_retained_ply,
                source,
                destination,
                scene["focal"],
                scene["height"],
                scene["width"],
            ),
        )
        return True
    except Exception:
        LOG.exception("PLY export failed")
        return False
    finally:
        tasks = job.get("_export_tasks")
        if isinstance(tasks, dict):
            tasks.pop("all", None)
        job["finished"] = time.monotonic()


@app.post("/api/jobs/{identifier}/scene.ply")
async def request_ply(identifier: str, request: Request):
    state, job, destination = ply_job(request, identifier)
    if not destination.is_file():
        export_tasks = job.setdefault("_export_tasks", {})
        task = export_tasks.get("all")
        if task is None:
            task = asyncio.create_task(prepare_ply(state, job, destination))
            export_tasks["all"] = task
            state.tasks.add(task)
            task.add_done_callback(state.tasks.discard)
        if not await asyncio.shield(task):
            raise HTTPException(
                500, "Could not export the PLY. Try downloading it again."
            )
    return {"url": job["scene"]["ply_url"]}


@app.get("/api/jobs/{identifier}/scene.ply")
async def ply_file(identifier: str, request: Request):
    _, _, destination = ply_job(request, identifier)
    if not destination.is_file():
        raise HTTPException(409, "Prepare the PLY before downloading.")
    return FileResponse(
        destination,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


@app.post("/api/video/mp4")
async def convert_video_mp4(request: Request):
    from splat_studio.layered.video import (
        MAX_VIDEO_BYTES,
        FfmpegUnavailableError,
        VideoTranscodeError,
        transcode_to_mp4,
    )

    payload = await request.body()
    if not payload:
        raise HTTPException(400, "Video payload is empty.")
    if len(payload) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video payload exceeds the 256 MB limit.")
    try:
        mp4_bytes = await asyncio.to_thread(transcode_to_mp4, payload)
    except FfmpegUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except VideoTranscodeError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"Cache-Control": "private, no-store"},
    )


def _get_video_sessions():
    from splat_studio.layered.video import VideoSessionManager

    manager = getattr(app.state, "video_sessions", None)
    if manager is None:
        manager = VideoSessionManager()
        app.state.video_sessions = manager
    return manager


@app.post("/api/video/sessions")
async def create_video_session(request: Request):
    from splat_studio.layered.video import (
        FfmpegUnavailableError,
        VideoTranscodeError,
    )

    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected JSON object.")
    try:
        session_id = _get_video_sessions().create_session(
            width=int(body.get("width", 0)),
            height=int(body.get("height", 0)),
            fps=int(body.get("fps", 30)),
            crf=int(body.get("crf", 14)),
            preset=str(body.get("preset", "slow")),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FfmpegUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except VideoTranscodeError as exc:
        raise HTTPException(429, str(exc)) from exc
    return {"session_id": session_id}


@app.put("/api/video/sessions/{session_id}/frames/{frame_index}")
async def upload_video_frame(
    session_id: str, frame_index: int, request: Request
):
    from splat_studio.layered.video import MAX_FRAME_BYTES

    payload = await request.body()
    if not payload:
        raise HTTPException(400, "Frame payload is empty.")
    if len(payload) > MAX_FRAME_BYTES:
        raise HTTPException(413, "Frame payload exceeds the 32 MB limit.")
    try:
        await asyncio.to_thread(
            _get_video_sessions().add_frame, session_id, frame_index, payload
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True, "index": frame_index}


@app.post("/api/video/sessions/{session_id}/finalize")
async def finalize_video_session(session_id: str):
    from splat_studio.layered.video import (
        FfmpegUnavailableError,
        VideoTranscodeError,
    )

    try:
        mp4_bytes = await asyncio.to_thread(
            _get_video_sessions().finalize_session, session_id
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FfmpegUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except VideoTranscodeError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"Cache-Control": "private, no-store"},
    )


@app.delete("/api/video/sessions/{session_id}")
async def cancel_video_session(session_id: str):
    _get_video_sessions().cancel_session(session_id)
    return {"ok": True}


def _resolve_autosave_request_dir(folder: str) -> Path:
    """Resolve an autosave folder from an HTTP request or raise 400/404."""
    from splat_studio.autosave import (
        resolve_autosave_dir,
        resolve_autosave_folder,
    )

    autosave_root = resolve_autosave_dir(ROOT)
    if autosave_root is None:
        raise HTTPException(404, "Autosave directory is disabled.")
    try:
        return resolve_autosave_folder(autosave_root, folder)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


async def _write_autosave_import_files(
    form, storage_dir: Path, identifier: str
) -> int:
    """Persist validated multipart autosave folder files within size limits."""
    from splat_studio.autosave import (
        map_import_relpath_to_job_path,
        normalize_autosave_relpath,
    )

    raw_paths = form.getlist("paths")
    raw_files = form.getlist("files")
    if not raw_paths or len(raw_paths) != len(raw_files):
        raise HTTPException(
            400, "Provide matching paths and files for the autosave folder."
        )
    total_bytes = 0
    written = 0
    for raw_path, upload in zip(raw_paths, raw_files, strict=True):
        rel = normalize_autosave_relpath(str(raw_path))
        if rel is None or not hasattr(upload, "read"):
            continue
        dest = map_import_relpath_to_job_path(rel, storage_dir, identifier)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_IMPORT_BYTES:
                    raise HTTPException(
                        413, "Choose an autosave folder under 1.5 GB."
                    )
                handle.write(chunk)
        written += 1
    return written


@app.get("/api/autosaves")
async def get_autosaves():
    """List autosaved generation folders available for instant loading."""
    from splat_studio.autosave import list_autosaves, resolve_autosave_dir

    autosave_root = resolve_autosave_dir(ROOT)
    if autosave_root is None:
        return {"enabled": False, "items": []}
    items = await asyncio.to_thread(list_autosaves, autosave_root)
    return {"enabled": True, "items": items}


@app.post("/api/autosaves/import")
async def import_autosave_folder(request: Request, folder: str = "autosave"):
    """Import an external autosave folder structure into a live viewer job."""
    from splat_studio.autosave import (
        autosave_paths_from_job,
        build_loaded_scene_descriptor,
    )

    state = request.app.state
    prune(state)
    identifier = uuid.uuid4().hex
    base = state.storage / f"{identifier}.splat"
    t_start = time.monotonic()
    try:
        form = await request.form()
        written = await _write_autosave_import_files(
            form, state.storage, identifier
        )
        if written == 0:
            raise HTTPException(
                400, "No recognized autosave files were uploaded."
            )
        paths = autosave_paths_from_job(state.storage, identifier, folder)
        descriptor = await asyncio.get_running_loop().run_in_executor(
            state.pool, build_loaded_scene_descriptor, paths, LIMIT
        )
    except ValueError as exc:
        delete_scene_files(base)
        raise HTTPException(400, str(exc)) from exc
    except BaseException:
        delete_scene_files(base)
        raise

    now = time.monotonic()
    raw_workflow = descriptor.get("workflow")
    seconds = (
        dict(raw_workflow.get("seconds", {}))
        if isinstance(raw_workflow, dict)
        and isinstance(raw_workflow.get("seconds"), dict)
        else {}
    )
    seconds.setdefault("upload", max(0.0, now - t_start))
    descriptor["id"] = identifier
    descriptor["workflow"] = {"current": None, "seconds": seconds}
    state.jobs[identifier] = {
        "id": identifier,
        "phase": "ready",
        "progress": 100,
        "mode": descriptor["mode"],
        "scene": descriptor["scene"],
        "finished": now,
        "_step": None,
        "_since": now,
        "_seconds": seconds,
    }
    prune(state)
    return descriptor


@app.get("/api/autosaves/{folder}")
async def load_autosave(folder: str, request: Request):
    """Return a full scene descriptor for one autosaved folder."""
    from splat_studio.autosave import (
        autosave_paths_from_folder,
        build_loaded_scene_descriptor,
    )

    folder_path = _resolve_autosave_request_dir(folder)
    state = request.app.state
    paths = autosave_paths_from_folder(folder_path, folder, state.storage)
    try:
        return await asyncio.get_running_loop().run_in_executor(
            state.pool, build_loaded_scene_descriptor, paths, LIMIT
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/autosaves/{folder}/source")
async def autosave_source_file(folder: str):
    """Serve the saved source image from an autosave folder."""
    from splat_studio.autosave import find_autosave_source, source_media_type

    folder_path = _resolve_autosave_request_dir(folder)
    source = find_autosave_source(folder_path)
    if source is None:
        raise HTTPException(404, "Saved source image is unavailable.")
    return FileResponse(
        source,
        media_type=source_media_type(source),
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.get("/api/autosaves/{folder}/mask")
async def autosave_mask_file(folder: str):
    """Serve the saved mask PNG from an autosave folder."""
    folder_path = _resolve_autosave_request_dir(folder)
    mask = folder_path / "mask.png"
    if not mask.is_file():
        raise HTTPException(404, "Saved mask is unavailable.")
    return FileResponse(
        mask,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.get("/api/autosaves/{folder}/viewer")
async def autosave_viewer_file(folder: str, request: Request):
    """Serve the saved or cached SPV1 payload for an autosave folder."""
    from splat_studio.autosave import autosave_spv1_cache_path

    folder_path = _resolve_autosave_request_dir(folder)
    spv1 = folder_path / "scene.spv1"
    if not spv1.is_file():
        spv1 = autosave_spv1_cache_path(request.app.state.storage, folder)
    if not spv1.is_file():
        raise HTTPException(404, "Saved viewer scene is unavailable.")
    return FileResponse(
        spv1,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/autosaves/{folder}/scene")
async def autosave_scene_file(folder: str):
    """Serve ``scene.splat`` from an autosave folder."""
    folder_path = _resolve_autosave_request_dir(folder)
    splat = folder_path / "scene.splat"
    if not splat.is_file():
        raise HTTPException(404, "Saved splat scene is unavailable.")
    return FileResponse(
        splat,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/autosaves/{folder}/scene.ply")
async def autosave_ply_file(folder: str):
    """Serve ``scene.ply`` from an autosave folder."""
    folder_path = _resolve_autosave_request_dir(folder)
    ply = folder_path / "scene.ply"
    if not ply.is_file():
        raise HTTPException(404, "Saved PLY scene is unavailable.")
    return FileResponse(
        ply,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/autosaves/{folder}/hybrid/{rel_path:path}")
async def autosave_hybrid_asset(folder: str, rel_path: str):
    """Serve files inside an autosave folder's ``hybrid/`` bundle safely."""
    folder_path = _resolve_autosave_request_dir(folder)
    base_dir = (folder_path / "hybrid").resolve()
    return _serve_hybrid_file(base_dir, rel_path)


from splat_studio.scene_effects.routes import router as effects_router

app.include_router(effects_router)
app.mount("/", StaticFiles(directory=WEB, html=True), name="studio")
