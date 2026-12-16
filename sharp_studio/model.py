from __future__ import annotations

import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/sharp_2572gikvuh.pt"
UPSTREAM = ROOT / "third_party/ml-sharp/src"
SIZE = 1536
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 32_000_000


def read_image(path: Path) -> tuple[np.ndarray, float]:
    with Image.open(path) as image:
        if image.format not in SUPPORTED_FORMATS:
            raise ValueError("Choose a JPEG, PNG, or WebP image.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Choose an image under 32 megapixels.")
        exif = image.getexif()
        photo = exif.get_ifd(0x8769)
        focal_35 = float(photo.get(41989, exif.get(41989, 0)) or 0)
        if not math.isfinite(focal_35) or focal_35 < 1:
            focal_35 = float(photo.get(37386, exif.get(37386, 30)) or 30)
            if not math.isfinite(focal_35) or focal_35 <= 0:
                focal_35 = 30.0
            if focal_35 < 10:
                focal_35 *= 8.4
        corrected = ImageOps.exif_transpose(image).convert("RGB")
        width, height = corrected.size
        focal = focal_35 * math.hypot(width, height) / math.hypot(36, 24)
        return np.array(corrected), focal


def input_tensor(image: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    rgb = torch.from_numpy(image).to(device=device, dtype=torch.float32)
    return F.interpolate(
        rgb.permute(2, 0, 1).unsqueeze(0) / 255,
        size=(SIZE, SIZE), mode="bilinear", align_corners=True,
    )


@contextmanager
def model_sources():
    import sys

    if not UPSTREAM.is_dir():
        raise RuntimeError("The bundled ML-SHARP source is missing. Restore third_party/ml-sharp from the repository.")
    sys.path.insert(0, str(UPSTREAM))
    try:
        yield
    finally:
        sys.path.remove(str(UPSTREAM))


@contextmanager
def empty_weights():
    class CpuSchedule(TorchFunctionMode):
        # timm 1.0.20 reads the values of a tiny drop-path schedule during construction.
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.linspace:
                kwargs = {**kwargs, "device": torch.device("cpu")}
            return func(*args, **kwargs)

    with torch.device("meta"), CpuSchedule():
        yield


def device_for(backend: str) -> torch.device:
    requested = os.environ.get("SHARP_TORCH_DEVICE", "auto")
    if backend == "torch" and requested != "auto":
        return torch.device(requested)
    if backend == "torch":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _load_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    """Load checkpoint weights with mmap, falling back if mmap fails."""
    try:
        return torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=True
        )
    except (OSError, RuntimeError):
        return torch.load(
            checkpoint, map_location="cpu", mmap=False, weights_only=True
        )


def load_predictor(checkpoint: Path, device: torch.device, bundle: Path | None = None,
                   core: str = "all"):
    torch.set_num_threads(int(os.environ.get("SHARP_CPU_THREADS", min(4, os.cpu_count() or 1))))
    with model_sources():
        from sharp.models import PredictorParams, create_predictor

        # Construct without allocating the original parameters, then assign mmap-backed weights.
        with empty_weights():
            predictor = create_predictor(PredictorParams())
        weights = _load_weights(checkpoint)
        if bundle is None:
            predictor.load_state_dict(weights, assign=True)
        else:
            from sharp_studio.rknn import RuntimeEncoder

            encoder = predictor.monodepth_model.monodepth_predictor.encoder
            prefix = "monodepth_model.monodepth_predictor.encoder."
            encoder.patch_encoder = RuntimeEncoder(bundle, "patch", core)
            encoder.image_encoder = RuntimeEncoder(bundle, "image", core)
            weights = {key: value for key, value in weights.items()
                       if not key.startswith((prefix + "patch_encoder.", prefix + "image_encoder."))}
            predictor.load_state_dict(weights, assign=True)
        return predictor.eval().to(device)


def retain_gaussians(gaussians, path: Path):
    torch.save(tuple(value.detach().cpu().contiguous() for value in gaussians), path)


def export_retained_ply(source: Path, destination: Path, focal: float, height: int, width: int):
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

    data = torch.load(source, map_location="cpu", weights_only=True)
    partial = destination.with_suffix(".ply.tmp")
    try:
        export_ply(Gaussians3D(*data), partial, focal, height, width)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    source.unlink(missing_ok=True)


@torch.inference_mode()
def export_ply(gaussians, output: Path, focal: float, height: int, width: int):
    with model_sources():
        from sharp.utils.gaussians import save_ply, unproject_gaussians

    device = gaussians.mean_vectors.device
    intrinsics = torch.tensor([
        [focal, 0, width / 2, 0],
        [0, focal, height / 2, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=torch.float32, device=device)
    intrinsics[0] *= SIZE / width
    intrinsics[1] *= SIZE / height
    metric_scene = unproject_gaussians(gaussians, torch.eye(4, device=device), intrinsics, (SIZE, SIZE))
    save_ply(metric_scene, focal, (height, width), output)


def pack_scene(gaussians, output: Path, limit: int, camera_xy: tuple[float, float]) -> dict:
    pos, scales, quaternion, colors, opacity = (
        value[0].detach().float().cpu().numpy() for value in gaussians
    )
    opacity = opacity.reshape(-1)
    count = len(pos)
    valid = (np.isfinite(pos).all(axis=1) & np.isfinite(scales).all(axis=1)
             & np.isfinite(quaternion).all(axis=1) & np.isfinite(colors).all(axis=1)
             & np.isfinite(opacity) & (pos[:, 2] > 0) & (scales > 0).all(axis=1)
             & (opacity >= 1 / 255))
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError("SHARP returned an empty scene.")
    if len(indices) > limit:
        # Retain the strongest contributors instead of selecting by output order.
        alpha = opacity[indices]
        indices = indices[np.argpartition(alpha, -limit)[-limit:]]
    # Distance from the optical center is invariant as the viewer turns.
    centers = pos[indices]
    scale_x, scale_y = camera_xy
    distance_squared = (centers[:, 0] * scale_x) ** 2 + (centers[:, 1] * scale_y) ** 2 + centers[:, 2] ** 2
    indices = indices[np.argsort(-distance_squared, kind="stable")]
    pos = pos[indices]
    depth = float(np.median(pos[:, 2]))
    rgb = np.clip(colors[indices], 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    rgba = np.column_stack((rgb, opacity[indices].clip(0, 1)))
    packed = np.empty((len(indices), 32), dtype=np.uint8)
    packed[:, :24].view("<f4").reshape(-1, 6)[:] = np.column_stack((pos, scales[indices]))
    packed[:, 24:28] = np.rint(rgba * 255).astype(np.uint8)
    packed[:, 28:32] = np.rint(quaternion[indices] * 127 + 128).clip(1, 255).astype(np.uint8)
    packed.tofile(output)
    return {"splats": len(indices), "predicted": count, "depth": depth}
