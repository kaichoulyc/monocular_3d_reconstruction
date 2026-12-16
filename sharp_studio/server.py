from __future__ import annotations

import asyncio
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
CHECKPOINT = Path(os.environ.get("SHARP_CHECKPOINT", ROOT / "models/sharp_2572gikvuh.pt"))
BUNDLE = Path(os.environ.get("SHARP_RKNN_BUNDLE", ROOT / "models/rknn"))
BACKEND = os.environ.get("SHARP_BACKEND", "torch")
CORE = os.environ.get("SHARP_NPU_CORE", "all")
DECODER_MODE = os.environ.get("SHARP_DECODER_MODE", "channels_last" if BACKEND == "rknn" else "torch")
LIMIT = int(os.environ.get("SHARP_VIEW_SPLATS", 1_000_000))
MAX_UPLOAD = 20 * 1024 * 1024
MAX_ACTIVE = 3
MAX_PAUSED = 8
MAX_FINISHED = 8
TTL = 3600
PAUSED_TTL = 1800
LOG = logging.getLogger("sharp")

# Windows registry can map .js to text/plain, breaking ES module imports.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

if BACKEND not in {"torch", "rknn"}:
    raise ValueError("SHARP_BACKEND must be torch or rknn.")
if DECODER_MODE not in {"torch", "channels_last"}:
    raise ValueError("SHARP_DECODER_MODE must be torch or channels_last.")
if LIMIT < 1 or CORE not in {"all", "auto", "0", "1", "2", "parallel"}:
    raise ValueError("Choose a positive splat limit and a valid RK3588 core mask.")


def availability():
    if not CHECKPOINT.is_file():
        return "The SHARP checkpoint is missing. Follow Quick start in the README."
    if BACKEND == "rknn" and not (BUNDLE / "manifest.json").is_file():
        return "The RKNN model bundle is missing. Compile both encoders first."
    return None


def _outpaint_full_scene(image, focal: float, device):
    """Extend image borders with LaMa for full-scene viewer tilt coverage."""
    if BACKEND != "torch":
        return image, (image.shape[1], image.shape[0])

    from sharp_studio.layered.inpaint import (
        LAMA_CHECKPOINT,
        BackgroundInpainter,
        compute_tilt_border_pad,
        pad_for_outpaint,
    )

    if not LAMA_CHECKPOINT.is_file():
        return image, (image.shape[1], image.shape[0])

    height, width = image.shape[:2]
    pad = compute_tilt_border_pad(width, height, focal)
    if pad <= 0:
        return image, (width, height)

    import numpy as np

    zero_mask = np.zeros((height, width), dtype=np.uint8)
    work_rgb, work_mask = pad_for_outpaint(image, zero_mask, pad)
    inpainter = BackgroundInpainter()
    try:
        outpainted = inpainter.inpaint(work_rgb, work_mask, device)
    finally:
        inpainter.unload()
    return outpainted, (outpainted.shape[1], outpainted.shape[0])


class Runner:
    predictor = None
    device = None

    def ensure_predictor(self, publish, step):
        """Load and cache the SHARP predictor and target device if needed."""
        if self.predictor is not None:
            if self.device is not None and hasattr(self.predictor, "to"):
                self.predictor.to(self.device)
            return self.predictor, self.device
        import torch

        from sharp_studio.model import device_for, load_predictor

        step("load")
        publish("loading", 24)
        device = device_for(BACKEND)
        predictor = load_predictor(
            CHECKPOINT,
            device,
            BUNDLE if BACKEND == "rknn" else None,
            CORE,
        )
        if DECODER_MODE != "torch" and device.type == "cpu":
            torch.nn.utils.convert_conv2d_weight_memory_format(
                predictor, torch.channels_last
            )
        self.predictor, self.device = predictor, device
        return predictor, device

    def process(self, source: Path, destination: Path, publish, step=lambda _: None):
        import torch

        from sharp_studio.model import (
            input_tensor,
            pack_scene,
            read_image,
            retain_gaussians,
        )

        timings = {}
        if self.predictor is None:
            start = time.perf_counter()
            self.ensure_predictor(publish, step)
            timings["load"] = round(time.perf_counter() - start, 3)
        elif self.device is not None and hasattr(self.predictor, "to"):
            self.predictor.to(self.device)

        step("prepare")
        try:
            image, focal = read_image(source)
        except (OSError, ValueError, SyntaxError) as exc:
            raise ValueError("Choose a readable JPEG, PNG, or WebP under 32 megapixels.") from exc
        height, width = image.shape[:2]
        pred_image, (pred_w, pred_h) = _outpaint_full_scene(
            image, focal, self.device
        )

        step("prepare")
        publish("predicting", 44)
        start = time.perf_counter()
        encoder = None
        if BACKEND == "rknn":
            encoder = self.predictor.monodepth_model.monodepth_predictor.encoder
            def patch_progress(done, total):
                publish("predicting", 44 + round(28 * done / total))
                if done == total:
                    step("assemble")

            def start_image():
                step("image")
                publish("predicting", 73)

            def finish_image(*_):
                step("decode")
                publish("decoding", 76)

            encoder.patch_encoder.on_start = lambda: step("patch")
            encoder.patch_encoder.on_tile = patch_progress
            encoder.image_encoder.on_start = start_image
            encoder.image_encoder.on_tile = finish_image
        try:
            with torch.inference_mode():
                tensor = input_tensor(pred_image, self.device)
                if DECODER_MODE != "torch" and self.device.type == "cpu":
                    tensor = tensor.contiguous(memory_format=torch.channels_last)
                factor = torch.tensor([focal / pred_w], dtype=torch.float32, device=self.device)
                if encoder is None:
                    step("predict")
                result = self.predictor(tensor, factor)
                if self.device.type == "mps":
                    torch.mps.synchronize()
                elif self.device.type == "cuda":
                    torch.cuda.synchronize()
        finally:
            if encoder is not None:
                encoder.patch_encoder.on_start = None
                encoder.patch_encoder.on_tile = None
                encoder.image_encoder.on_start = None
                encoder.image_encoder.on_tile = None
        if (pred_w, pred_h) != (width, height) and hasattr(
            result, "mean_vectors"
        ):
            from sharp_studio.layered.merge import rescale_ndc_gaussians

            result = rescale_ndc_gaussians(result, pred_w / width, pred_h / height)
        timings["predict"] = round(time.perf_counter() - start, 3)
        if encoder is not None:
            timings["rknn"] = round(encoder.patch_encoder.last_elapsed + encoder.image_encoder.last_elapsed, 3)

        step("pack")
        publish("packing", 82)
        start = time.perf_counter()
        metadata = pack_scene(result, destination, LIMIT, (width / (2 * focal), height / (2 * focal)))
        retain_gaussians(result, destination.with_suffix(".pt"))
        timings["pack"] = round(time.perf_counter() - start, 3)
        return {
            **metadata,
            "width": width, "height": height, "focal": focal,
            "backend": "rk3588-hybrid" if BACKEND == "rknn" else self.device.type,
            "timings": timings,
            "decoder_mode": DECODER_MODE if self.device.type == "cpu" else "torch",
            "npu_core": CORE if encoder is not None else None,
        }


@asynccontextmanager
async def lifespan(app):
    from sharp_studio.layered.pipeline import LayeredRunner

    with tempfile.TemporaryDirectory(
        prefix="sharp-studio-", ignore_cleanup_errors=True
    ) as storage:
        app.state.storage = Path(storage)
        app.state.pool = ThreadPoolExecutor(max_workers=1)
        app.state.runner = Runner()
        app.state.layered_runner = LayeredRunner()
        app.state.jobs = {}
        app.state.tasks = set()
        try:
            yield
        finally:
            if app.state.tasks:
                await asyncio.gather(*app.state.tasks, return_exceptions=True)
            app.state.pool.shutdown()


app = FastAPI(title="SHARP Studio", lifespan=lifespan, docs_url=None, redoc_url=None)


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
        seconds[active] = seconds.get(active, 0.0) + time.monotonic() - job["_since"]
    return {
        **{key: value for key, value in job.items() if not key.startswith("_") and key != "finished"},
        "workflow": {
            "current": active,
            "seconds": {name: round(elapsed, 3) for name, elapsed in seconds.items()},
        },
    }


def prune(state):
    now = time.monotonic()
    finished = [(key, job["finished"]) for key, job in state.jobs.items() if "finished" in job]
    for index, (key, timestamp) in enumerate(sorted(finished, key=lambda item: item[1], reverse=True)):
        if state.jobs[key].get("_export_task") is not None:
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
    target.with_suffix(".ply").unlink(missing_ok=True)
    target.with_suffix(".pt").unlink(missing_ok=True)
    target.with_suffix(".layers.pt").unlink(missing_ok=True)
    target.with_suffix(".upload").unlink(missing_ok=True)
    target.with_suffix(".mask.png").unlink(missing_ok=True)


def _active_count(jobs: dict) -> int:
    """Count jobs currently queued or executing (excluding paused/finished)."""
    return sum(
        "finished" not in job and job.get("phase") != "awaiting_mask"
        for job in jobs.values()
    )


def _paused_count(jobs: dict) -> int:
    """Count jobs paused at awaiting_mask."""
    return sum(
        job.get("phase") == "awaiting_mask" for job in jobs.values()
    )


def resolve_mode(raw_mode: str | None) -> str:
    """Resolve reconstruction mode, forcing full on RKNN."""
    if BACKEND == "rknn":
        return "full"
    if raw_mode is None:
        return "layered"
    if raw_mode not in {"layered", "full"}:
        raise HTTPException(400, "Mode must be layered or full.")
    return raw_mode


async def process_job(state, job, source):
    loop = asyncio.get_running_loop()
    target = state.storage / f"{job['id']}.splat"

    # Schedule mutations on the same event loop that serves status requests.
    def publish(phase, percent):
        loop.call_soon_threadsafe(job.update, {"phase": phase, "progress": percent})

    def step(name):
        loop.call_soon_threadsafe(advance, job, name, time.monotonic())

    try:
        scene = await loop.run_in_executor(state.pool, state.runner.process, source, target, publish, step)
        scene["url"] = f"/api/jobs/{job['id']}/scene"
        scene["ply_url"] = f"/api/jobs/{job['id']}/scene.ply"
        scene["prepare_ply_url"] = scene["ply_url"]
        job.update(phase="ready", progress=100, scene=scene)
    except ValueError as exc:
        delete_scene_files(target)
        job.update(phase="error", detail=str(exc))
    except Exception:
        LOG.exception("SHARP inference failed")
        delete_scene_files(target)
        job.update(phase="error", detail="SHARP could not process this image. Check the server log.")
    finally:
        source.unlink(missing_ok=True)
        source.with_suffix(".mask.png").unlink(missing_ok=True)
        job["finished"] = time.monotonic()
        advance(job, None, job["finished"])
        prune(state)


def _make_job_callbacks(job: dict):
    """Build thread-safe publish and step callbacks for an executor job."""
    loop = asyncio.get_running_loop()

    def publish(phase, percent):
        loop.call_soon_threadsafe(job.update, {"phase": phase, "progress": percent})

    def step(name):
        loop.call_soon_threadsafe(advance, job, name, time.monotonic())

    return loop, publish, step


def _fail_job(job: dict, target: Path, detail: str) -> None:
    """Clean up artifacts and transition a job into the error state."""
    delete_scene_files(target)
    job.update(phase="error", detail=detail)
    job["finished"] = time.monotonic()
    advance(job, None, job["finished"])


def _run_segment(state, source: Path, mask_path: Path, publish, step):
    """Execute Phase 1 BiRefNet segmentation in the worker thread."""
    from sharp_studio.model import device_for

    step("segment")
    publish("segmenting", 20)
    device = device_for(BACKEND)
    return state.layered_runner.segment(source, mask_path, device)


async def segment_job(state, job, source: Path) -> None:
    """Run Phase 1 segmentation and pause the job at awaiting_mask."""
    loop, publish, step = _make_job_callbacks(job)
    target = state.storage / f"{job['id']}.splat"
    mask_path = state.storage / f"{job['id']}.mask.png"
    try:
        meta = await loop.run_in_executor(
            state.pool, _run_segment, state, source, mask_path, publish, step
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
        _fail_job(job, target, "Subject segmentation failed. Check the server log.")
    finally:
        prune(state)


@dataclass(frozen=True)
class _ReconstructTask:
    """Bundled arguments for Phase 2 layered reconstruction."""

    state: object
    job: dict
    source: Path
    mask_path: Path
    settings: object


def _run_reconstruct(task: _ReconstructTask, publish, step):
    """Execute Phase 2 layered reconstruction in the worker thread."""
    from sharp_studio.layered.pipeline import ReconstructRequest
    from sharp_studio.model import device_for

    target = task.state.storage / f"{task.job['id']}.splat"
    req = ReconstructRequest(
        source=task.source,
        mask_path=task.mask_path,
        splat_out=target,
        settings=task.settings,
        predictor_loader=lambda: task.state.runner.ensure_predictor(publish, step),
        device=device_for(BACKEND),
        limit=LIMIT,
        publish=publish,
        step=step,
    )
    return task.state.layered_runner.reconstruct(req)


async def reconstruct_job(task: _ReconstructTask) -> None:
    """Run Phase 2 layered reconstruction to produce .splat and .pt."""
    loop, publish, step = _make_job_callbacks(task.job)
    target = task.state.storage / f"{task.job['id']}.splat"
    try:
        scene = await loop.run_in_executor(
            task.state.pool, _run_reconstruct, task, publish, step
        )
        scene["url"] = f"/api/jobs/{task.job['id']}/scene"
        scene["ply_url"] = f"/api/jobs/{task.job['id']}/scene.ply"
        scene["prepare_ply_url"] = scene["ply_url"]
        scene["bg_depth_url"] = f"/api/jobs/{task.job['id']}/bg-depth"
        task.job.update(phase="ready", progress=100, scene=scene)
    except ValueError as exc:
        delete_scene_files(target)
        task.job.update(phase="error", detail=str(exc))
    except Exception:
        LOG.exception("Layered reconstruction failed")
        delete_scene_files(target)
        task.job.update(
            phase="error",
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
    if BACKEND == "rknn":
        return "npu"
    from sharp_studio.model import device_for

    return device_for(BACKEND).type


@app.get("/api/status")
async def status():
    error = availability()
    return {
        "ready": error is None,
        "backend": BACKEND,
        "device": runtime_device(),
        "detail": error,
        "npu_core": CORE if BACKEND == "rknn" else None,
        "decoder_mode": DECODER_MODE,
        "example": (WEB / "assets/example.json").is_file(),
        "max_bytes": MAX_UPLOAD,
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
async def create_job(request: Request, mode: str | None = None):
    if error := availability():
        raise HTTPException(503, error)
    resolved_mode = resolve_mode(mode)
    state = request.app.state
    prune(state)
    if _active_count(state.jobs) >= MAX_ACTIVE:
        raise HTTPException(429, "The processor is busy. Try again when a job completes.")
    if resolved_mode == "layered" and _paused_count(state.jobs) >= MAX_PAUSED:
        raise HTTPException(
            429, "Too many paused jobs awaiting mask review. Finish or cancel one first."
        )

    identifier = uuid.uuid4().hex
    job = {
        "id": identifier, "phase": "uploading", "progress": 0, "mode": resolved_mode,
        "_step": "upload", "_since": time.monotonic(), "_seconds": {},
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
        else process_job(state, job, source)
    )
    task = asyncio.create_task(coro)
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return public(job)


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
    push_bg_behind: bool = True
    bg_model: str = "moge"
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


def _parse_bg_model(value: object) -> str:
    """Parse background model selector ('moge' or 'sharp')."""
    if value is None:
        return "moge"
    if isinstance(value, str) and value.strip().lower() in {"moge", "sharp"}:
        return value.strip().lower()
    raise HTTPException(400, "bg_model must be 'moge' or 'sharp'.")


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
    push_bg_behind = _parse_bool_field(
        form.get("push_bg_behind"), "push_bg_behind", True
    )
    bg_model = _parse_bg_model(form.get("bg_model"))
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
        push_bg_behind=push_bg_behind,
        bg_model=bg_model,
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
    return _ReconstructPayload(
        mode=req_mode,
        edge_grow=_parse_int_field(payload.get("edge_grow"), "edge_grow", 0),
        edge_feather=_parse_int_field(
            payload.get("edge_feather"), "edge_feather", 1
        ),
        inpaint_bg=_parse_bool_field(
            payload.get("inpaint_bg"), "inpaint_bg", True
        ),
        push_bg_behind=_parse_bool_field(
            payload.get("push_bg_behind"), "push_bg_behind", True
        ),
        bg_model=_parse_bg_model(payload.get("bg_model")),
    )


@app.post("/api/jobs/{identifier}/reconstruct", status_code=202)
async def reconstruct_endpoint(identifier: str, request: Request):
    """Resume a paused job into Phase 2 layered or full-scene reconstruction."""
    from sharp_studio.layered.matting import MaskSettings

    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(404, "This job has expired. Upload the image again.")
    if job.get("phase") != "awaiting_mask":
        raise HTTPException(409, "Job is not awaiting mask confirmation.")
    if _active_count(state.jobs) >= MAX_ACTIVE:
        raise HTTPException(429, "The processor is busy. Try again when a job completes.")

    parsed = await _parse_reconstruct_body(request)
    resolved_mode = resolve_mode(parsed.mode)
    source = state.storage / f"{identifier}.upload"
    if not source.is_file():
        raise HTTPException(404, "Uploaded source image is missing.")
    mask_path = state.storage / f"{identifier}.mask.png"
    if resolved_mode == "layered" and parsed.mask_bytes is not None:
        mask_path.write_bytes(parsed.mask_bytes)
    if resolved_mode == "layered" and not mask_path.is_file():
        raise HTTPException(404, "Mask file is missing.")

    job.pop("_paused_at", None)
    advance(job, "queue", time.monotonic())
    job.update(phase="queued", progress=12, mode=resolved_mode)
    if resolved_mode == "full":
        mask_path.unlink(missing_ok=True)
        coro = process_job(state, job, source)
    else:
        settings = MaskSettings(
            edge_grow=parsed.edge_grow,
            edge_feather=parsed.edge_feather,
            inpaint_bg=parsed.inpaint_bg,
            push_bg_behind=parsed.push_bg_behind,
            bg_model=parsed.bg_model,
        )
        coro = reconstruct_job(
            _ReconstructTask(state, job, source, mask_path, settings)
        )

    task = asyncio.create_task(coro)
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return public(job)


@app.post("/api/jobs/{identifier}/bg-depth")
async def update_bg_depth(identifier: str, request: Request):
    """Repack a ready layered scene with updated push_bg_behind setting."""
    from sharp_studio.layered.merge import RepackConfig, repack_layered_scene

    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(404, "This job has expired. Upload the image again.")
    if job.get("phase") != "ready":
        raise HTTPException(409, "Scene is not ready yet.")
    layers_path = state.storage / f"{identifier}.layers.pt"
    if not layers_path.is_file():
        raise HTTPException(404, "Layered state is unavailable for this scene.")

    raw_body = await request.body()
    try:
        payload = json.loads(raw_body) if raw_body else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(payload, dict) or "push_bg_behind" not in payload:
        raise HTTPException(400, "push_bg_behind is required.")
    push_bg = _parse_bool_field(
        payload.get("push_bg_behind"), "push_bg_behind", True
    )

    scene = job["scene"]
    splat_out = state.storage / f"{identifier}.splat"
    cfg = RepackConfig(
        dims=(int(scene["width"]), int(scene["height"]), float(scene["focal"])),
        limit=LIMIT,
        push_bg_behind=push_bg,
    )
    meta = await asyncio.get_running_loop().run_in_executor(
        state.pool, repack_layered_scene, layers_path, splat_out, cfg
    )
    updated = {
        **scene,
        **meta,
        "url": f"/api/jobs/{identifier}/scene?v={time.monotonic_ns()}",
    }
    job["scene"] = updated
    return {"scene": updated}


@app.delete("/api/jobs/{identifier}")
async def delete_job(identifier: str, request: Request):
    """Cancel or remove a paused or finished job and delete its files."""
    state = request.app.state
    job = state.jobs.get(identifier)
    if job is None:
        raise HTTPException(404, "This job does not exist or has already expired.")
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
        raise HTTPException(404, "This job has expired. Upload the image again.")
    return public(job)


@app.get("/api/jobs/{identifier}/scene")
async def scene_file(identifier: str, request: Request):
    state = request.app.state
    job = state.jobs.get(identifier)
    if job is None or job["phase"] != "ready":
        raise HTTPException(404, "This scene is unavailable.")
    return FileResponse(state.storage / f"{identifier}.splat", media_type="application/octet-stream",
                        headers={"Cache-Control": "private, no-store"})


def ply_job(request: Request, identifier: str):
    state = request.app.state
    prune(state)
    job = state.jobs.get(identifier)
    if job is None or job["phase"] != "ready":
        raise HTTPException(404, "This PLY export has expired. Upload the photo again to export it.")
    return state, job, state.storage / f"{identifier}.ply"


async def prepare_ply(state, job, destination: Path):
    from sharp_studio.model import export_retained_ply

    scene = job["scene"]
    try:
        await asyncio.get_running_loop().run_in_executor(
            state.pool, export_retained_ply, destination.with_suffix(".pt"), destination,
            scene["focal"], scene["height"], scene["width"],
        )
        return True
    except Exception:
        LOG.exception("SHARP PLY export failed")
        return False
    finally:
        job.pop("_export_task", None)
        job["finished"] = time.monotonic()


@app.post("/api/jobs/{identifier}/scene.ply")
async def request_ply(identifier: str, request: Request):
    state, job, destination = ply_job(request, identifier)
    if not destination.is_file():
        task = job.get("_export_task")
        if task is None:
            task = asyncio.create_task(prepare_ply(state, job, destination))
            job["_export_task"] = task
            state.tasks.add(task)
            task.add_done_callback(state.tasks.discard)
        if not await asyncio.shield(task):
            raise HTTPException(500, "Could not export the PLY. Try downloading it again.")
    return {"url": job["scene"]["ply_url"]}


@app.get("/api/jobs/{identifier}/scene.ply")
async def ply_file(identifier: str, request: Request):
    _, _, destination = ply_job(request, identifier)
    if not destination.is_file():
        raise HTTPException(409, "Prepare the PLY before downloading.")
    return FileResponse(destination, media_type="application/octet-stream",
                        headers={"Cache-Control": "private, no-store"})


@app.post("/api/video/mp4")
async def convert_video_mp4(request: Request):
    from sharp_studio.layered.video import (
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
