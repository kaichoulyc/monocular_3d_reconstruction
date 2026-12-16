from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CHECKPOINT = Path(os.environ.get("SHARP_CHECKPOINT", ROOT / "models/sharp_2572gikvuh.pt"))
BUNDLE = Path(os.environ.get("SHARP_RKNN_BUNDLE", ROOT / "models/rknn"))
BACKEND = os.environ.get("SHARP_BACKEND", "torch")
CORE = os.environ.get("SHARP_NPU_CORE", "all")
DECODER_MODE = os.environ.get("SHARP_DECODER_MODE", "channels_last" if BACKEND == "rknn" else "torch")
LIMIT = int(os.environ.get("SHARP_VIEW_SPLATS", 600_000))
MAX_UPLOAD = 20 * 1024 * 1024
MAX_ACTIVE = 3
MAX_FINISHED = 8
TTL = 3600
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


class Runner:
    predictor = None
    device = None

    def process(self, source: Path, destination: Path, publish, step=lambda _: None):
        if self.predictor is None:
            step("load")
            publish("loading", 24)
        import torch

        from sharp_studio.model import device_for, input_tensor, load_predictor, pack_scene, read_image, retain_gaussians

        step("prepare")
        try:
            image, focal = read_image(source)
        except (OSError, ValueError, SyntaxError) as exc:
            raise ValueError("Choose a readable JPEG, PNG, or WebP under 32 megapixels.") from exc
        height, width = image.shape[:2]
        timings = {}
        if self.predictor is None:
            step("load")
            publish("loading", 24)
            start = time.perf_counter()
            device = device_for(BACKEND)
            predictor = load_predictor(CHECKPOINT, device, BUNDLE if BACKEND == "rknn" else None, CORE)
            if DECODER_MODE != "torch" and device.type == "cpu":
                torch.nn.utils.convert_conv2d_weight_memory_format(predictor, torch.channels_last)
            self.predictor, self.device = predictor, device
            timings["load"] = round(time.perf_counter() - start, 3)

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
                tensor = input_tensor(image, self.device)
                if DECODER_MODE != "torch" and self.device.type == "cpu":
                    tensor = tensor.contiguous(memory_format=torch.channels_last)
                factor = torch.tensor([focal / width], dtype=torch.float32, device=self.device)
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
    with tempfile.TemporaryDirectory(
        prefix="sharp-studio-", ignore_cleanup_errors=True
    ) as storage:
        app.state.storage = Path(storage)
        app.state.pool = ThreadPoolExecutor(max_workers=1)
        app.state.runner = Runner()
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


def delete_scene_files(target: Path):
    target.unlink(missing_ok=True)
    target.with_suffix(".ply").unlink(missing_ok=True)
    target.with_suffix(".pt").unlink(missing_ok=True)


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
        job["finished"] = time.monotonic()
        advance(job, None, job["finished"])
        prune(state)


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


@app.post("/api/jobs", status_code=202)
async def create_job(request: Request):
    if error := availability():
        raise HTTPException(503, error)
    state = request.app.state
    prune(state)
    if sum("finished" not in job for job in state.jobs.values()) >= MAX_ACTIVE:
        raise HTTPException(429, "The processor is busy. Try again when a job completes.")

    identifier = uuid.uuid4().hex
    job = {
        "id": identifier, "phase": "uploading", "progress": 0,
        "_step": "upload", "_since": time.monotonic(), "_seconds": {},
    }
    state.jobs[identifier] = job
    source = state.storage / f"{identifier}.upload"
    size = 0
    try:
        with source.open("wb") as file:
            async with asyncio.timeout(90):
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "Choose an image under 20 MB.")
                    file.write(chunk)
        if not size:
            raise HTTPException(400, "Choose an image to upload.")
    except BaseException:
        source.unlink(missing_ok=True)
        del state.jobs[identifier]
        raise

    advance(job, "queue", time.monotonic())
    job.update(phase="queued", progress=12)
    task = asyncio.create_task(process_job(state, job, source))
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
    return public(job)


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


app.mount("/", StaticFiles(directory=WEB, html=True), name="studio")
