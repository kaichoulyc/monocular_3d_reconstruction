"""FastAPI server for Splat Studio monocular 3D reconstruction."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import mimetypes
import os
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
TTL = 3600
PAUSED_TTL = 1800
LOG = logging.getLogger("splat_studio")

# Windows registry can map .js to text/plain, breaking ES module imports.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

if LIMIT < 1:
    raise ValueError("Choose a positive splat limit.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch

    from splat_studio.layered.pipeline import LayeredRunner

    cpu_threads = os.environ.get("SPLAT_CPU_THREADS")
    if cpu_threads:
        torch.set_num_threads(max(1, int(cpu_threads)))

    with tempfile.TemporaryDirectory(
        prefix="splat-studio-", ignore_cleanup_errors=True
    ) as storage:
        app.state.storage = Path(storage)
        app.state.pool = ThreadPoolExecutor(max_workers=1)
        app.state.layered_runner = LayeredRunner()
        app.state.jobs = {}
        app.state.tasks = set()
        try:
            yield
        finally:
            if app.state.tasks:
                await asyncio.gather(*app.state.tasks, return_exceptions=True)
            app.state.pool.shutdown()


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
            delete_scene_files(state.storage / f"{key}.splat")
            del state.jobs[key]


def delete_scene_files(target: Path):
    target.unlink(missing_ok=True)
    target.with_suffix(".spv1").unlink(missing_ok=True)
    target.with_suffix(".ply").unlink(missing_ok=True)
    target.with_suffix(".subject.ply").unlink(missing_ok=True)
    target.with_suffix(".pt").unlink(missing_ok=True)
    target.with_suffix(".upload").unlink(missing_ok=True)
    target.with_suffix(".mask.png").unlink(missing_ok=True)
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
    """Resolve reconstruction mode ('layered', 'subject360', or 'full')."""
    if raw_mode is None:
        return "layered"
    if raw_mode not in {"layered", "subject360", "full"}:
        raise HTTPException(400, "Mode must be layered, subject360, or full.")
    return raw_mode


def resolve_subject360_engine(raw_engine: str | None) -> str:
    """Resolve Subject 360° engine ('lhmpp', 'body', or 'objects')."""
    if raw_engine is None:
        from splat_studio.layered.lhmpp import lhmpp_status
        from splat_studio.layered.sam3d_body import sam3d_body_status

        lhmpp_ok, _ = lhmpp_status()
        if lhmpp_ok:
            return "lhmpp"
        body_ok, _ = sam3d_body_status()
        return "body" if body_ok else "objects"
    if raw_engine not in {"lhmpp", "body", "objects"}:
        raise HTTPException(400, "Engine must be lhmpp, body, or objects.")
    return raw_engine


def resolve_full_quality(raw_quality: str | None) -> str:
    """Resolve Full Scene quality preset ('fast', 'high', or 'full')."""
    if raw_quality is None:
        return "high"
    key = raw_quality.strip().lower()
    if key not in {"fast", "high", "full"}:
        raise HTTPException(400, "Quality must be fast, high, or full.")
    return key


def resolve_ply_layer(raw_layer: str | None) -> str:
    """Resolve PLY export layer ('all' or 'subject')."""
    if raw_layer is None:
        return "all"
    if raw_layer not in {"all", "subject"}:
        raise HTTPException(400, "Layer must be all or subject.")
    return raw_layer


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

    quality, auto_objects, export_meshes, object_preset = opts
    hybrid_dir = (
        target.parent / f"{target.stem}_hybrid"
        if (auto_objects and export_meshes)
        else None
    )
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
            scene["hybrid_url"] = (
                f"/hybrid.html?scene=/api/jobs/{job['id']}/hybrid/scene.json"
            )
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
    """Bundled arguments for Phase 2 layered or Subject 360° job."""

    state: object
    job: dict
    source: Path
    mask_path: Path
    settings: object
    mode: str = "layered"
    engine: str = "objects"


def _run_reconstruct(task: _ReconstructTask, publish, step):
    """Execute Phase 2 layered or Subject 360° in the worker thread."""
    from splat_studio.layered.pipeline import ReconstructRequest
    from splat_studio.model import device_for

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
        subject360_engine=task.engine,
    )
    if task.mode == "subject360":
        return task.state.layered_runner.reconstruct_subject360(req)
    return task.state.layered_runner.reconstruct(req)


async def reconstruct_job(task: _ReconstructTask) -> None:
    """Run Phase 2 reconstruction to produce .splat and .pt."""
    loop, publish, step = _make_job_callbacks(task.job)
    target = task.state.storage / f"{task.job['id']}.splat"
    try:
        scene = await loop.run_in_executor(
            task.state.pool, _run_reconstruct, task, publish, step
        )
        retained_subject = scene.pop("retained_subject_splats", None)
        if retained_subject is not None:
            task.job["_retained_subject_splats"] = int(retained_subject)
        scene["url"] = f"/api/jobs/{task.job['id']}/scene"
        if target.with_suffix(".spv1").is_file():
            scene["viewer_url"] = f"/api/jobs/{task.job['id']}/viewer"
        scene["ply_url"] = f"/api/jobs/{task.job['id']}/scene.ply"
        scene["prepare_ply_url"] = scene["ply_url"]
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
    from splat_studio.layered.lhmpp import lhmpp_status
    from splat_studio.layered.sam3d import sam3d_status
    from splat_studio.layered.sam3d_body import sam3d_body_status

    gs_refine_available, gs_refine_detail = gs_refine_status()
    lhmpp_available, lhmpp_detail = lhmpp_status()
    sam3d_available, sam3d_detail = sam3d_status()
    sam3d_body_available, sam3d_body_detail = sam3d_body_status()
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
        "lhmpp_available": lhmpp_available,
        "lhmpp_detail": lhmpp_detail,
        "sam3d_available": sam3d_available,
        "sam3d_detail": sam3d_detail,
        "sam3d_body_available": sam3d_body_available,
        "sam3d_body_detail": sam3d_body_detail,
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
    if (
        resolved_mode in {"layered", "subject360"}
        and _paused_count(state.jobs) >= MAX_PAUSED
    ):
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
        if resolved_mode in {"layered", "subject360"}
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


@app.get("/api/jobs/{identifier}/hybrid/{rel_path:path}")
async def hybrid_asset(identifier: str, rel_path: str, request: Request):
    """Serve assets inside a job's hybrid Mesh + 3DGS bundle safely."""
    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job.get("phase") == "error":
        raise HTTPException(404, "Hybrid bundle unavailable.")
    base_dir = (state.storage / f"{identifier}_hybrid").resolve()
    target = (base_dir / rel_path).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        raise HTTPException(404, "Hybrid asset not found.")
    mime_map = {
        ".json": "application/json",
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".png": "image/png",
        ".ply": "application/octet-stream",
    }
    media_type = mime_map.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(
        target,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=300"},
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
    engine: str | None = None
    edge_grow: int = 0
    edge_feather: int = 1
    inpaint_bg: bool = True
    quality: str | None = None
    auto_objects: bool = False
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
    raw_engine = form.get("engine")
    req_engine = str(raw_engine) if raw_engine is not None else None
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
        engine=req_engine,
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
    raw_engine = payload.get("engine")
    req_engine = str(raw_engine) if raw_engine is not None else None
    raw_quality = payload.get("quality")
    req_quality = str(raw_quality) if raw_quality is not None else None
    return _ReconstructPayload(
        mode=req_mode,
        engine=req_engine,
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
    resolved_engine = (
        resolve_subject360_engine(parsed.engine)
        if resolved_mode == "subject360"
        else "objects"
    )
    source = state.storage / f"{identifier}.upload"
    if not source.is_file():
        raise HTTPException(404, "Uploaded source image is missing.")
    mask_path = state.storage / f"{identifier}.mask.png"
    needs_mask = resolved_mode in {"layered", "subject360"}
    if needs_mask and parsed.mask_bytes is not None:
        mask_path.write_bytes(parsed.mask_bytes)
    if needs_mask and not mask_path.is_file():
        raise HTTPException(404, "Mask file is missing.")

    job.pop("_paused_at", None)
    advance(job, "queue", time.monotonic())
    job.update(phase="queued", progress=12, mode=resolved_mode)
    if resolved_mode == "full":
        mask_path.unlink(missing_ok=True)
        coro = process_full_job(
            state,
            job,
            source,
            quality=resolve_full_quality(parsed.quality),
            auto_objects=parsed.auto_objects,
        )
    else:
        settings = MaskSettings(
            edge_grow=parsed.edge_grow,
            edge_feather=parsed.edge_feather,
            inpaint_bg=parsed.inpaint_bg,
        )
        coro = reconstruct_job(
            _ReconstructTask(
                state,
                job,
                source,
                mask_path,
                settings,
                mode=resolved_mode,
                engine=resolved_engine,
            )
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
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )


def ply_job(request: Request, identifier: str, layer: str = "all"):
    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job["phase"] != "ready":
        raise HTTPException(
            404,
            "This PLY export has expired. Upload the photo again to export it.",
        )
    if layer == "subject" and job["scene"].get("mode") != "subject360":
        raise HTTPException(
            400, "Subject layer export requires a Subject 360° scene."
        )
    suffix = ".subject.ply" if layer == "subject" else ".ply"
    return state, job, state.storage / f"{identifier}{suffix}"


async def prepare_ply(state, job, destination: Path, layer: str = "all"):
    from splat_studio.model import export_retained_ply

    scene = job["scene"]
    source = state.storage / f"{job['id']}.pt"
    is_subject360 = scene.get("mode") == "subject360"
    slice_end = (
        job.get("_retained_subject_splats", scene.get("subject_splats"))
        if layer == "subject"
        else None
    )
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
                slice_end=slice_end,
                keep_source=is_subject360,
            ),
        )
        return True
    except Exception:
        LOG.exception("PLY export failed")
        return False
    finally:
        tasks = job.get("_export_tasks")
        if isinstance(tasks, dict):
            tasks.pop(layer, None)
        job["finished"] = time.monotonic()


@app.post("/api/jobs/{identifier}/scene.ply")
async def request_ply(
    identifier: str, request: Request, layer: str | None = None
):
    resolved_layer = resolve_ply_layer(layer)
    state, job, destination = ply_job(request, identifier, resolved_layer)
    if not destination.is_file():
        export_tasks = job.setdefault("_export_tasks", {})
        task = export_tasks.get(resolved_layer)
        if task is None:
            task = asyncio.create_task(
                prepare_ply(state, job, destination, resolved_layer)
            )
            export_tasks[resolved_layer] = task
            state.tasks.add(task)
            task.add_done_callback(state.tasks.discard)
        if not await asyncio.shield(task):
            raise HTTPException(
                500, "Could not export the PLY. Try downloading it again."
            )
    url = job["scene"]["ply_url"]
    if resolved_layer == "subject":
        url = f"{url}?layer=subject"
    return {"url": url}


@app.get("/api/jobs/{identifier}/scene.ply")
async def ply_file(identifier: str, request: Request, layer: str | None = None):
    resolved_layer = resolve_ply_layer(layer)
    _, _, destination = ply_job(request, identifier, resolved_layer)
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
        raise HTTPException(413, "Video payload exceeds the 64 MB limit.")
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


app.mount("/", StaticFiles(directory=WEB, html=True), name="studio")
