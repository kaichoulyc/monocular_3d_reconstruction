"""Image loading, device selection, .splat packing, and PLY export."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image, ImageOps

from splat_studio.gaussians import Gaussians3D, save_ply, unproject_gaussians

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 32_000_000


def read_image(path: Path) -> tuple[npt.NDArray[np.uint8], float]:
    """Load an EXIF-oriented RGB image and estimate focal length in pixels."""
    with Image.open(path) as image:
        if image.format not in SUPPORTED_FORMATS:
            raise ValueError("Choose a JPEG, PNG, or WebP image.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Choose an image under 32 megapixels.")
        exif = image.getexif()
        photo = exif.get_ifd(0x8769)
        focal_35 = float(photo.get(41989, exif.get(41989, 0)) or 0)
        if not math.isfinite(focal_35) or focal_35 < 1.0:
            focal_35 = float(photo.get(37386, exif.get(37386, 30)) or 30)
            if not math.isfinite(focal_35) or focal_35 <= 0.0:
                focal_35 = 30.0
            if focal_35 < 10.0:
                focal_35 *= 8.4
        corrected = ImageOps.exif_transpose(image).convert("RGB")
        width, height = corrected.size
        focal = focal_35 * math.hypot(width, height) / math.hypot(36, 24)
        return np.asarray(corrected, dtype=np.uint8), focal


def device_for() -> torch.device:
    """Select the target PyTorch device honoring ``SPLAT_TORCH_DEVICE``."""
    requested = os.environ.get("SPLAT_TORCH_DEVICE", "auto").strip().lower()
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def retain_gaussians(gaussians: Gaussians3D, path: Path) -> None:
    """Persist CPU Gaussian tensors to ``path`` for deferred PLY export."""
    torch.save(
        tuple(value.detach().cpu().contiguous() for value in gaussians), path
    )


@torch.inference_mode()
def export_ply(
    gaussians: Gaussians3D,
    output: Path,
    focal: float,
    height: int,
    width: int,
) -> None:
    """Unproject NDC-scaled Gaussians to metric XYZ and write binary ``.ply``."""
    device = gaussians.mean_vectors.device
    intrinsics = torch.tensor(
        [
            [focal, 0.0, width * 0.5, 0.0],
            [0.0, focal, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    metric_scene = unproject_gaussians(
        gaussians, torch.eye(4, device=device), intrinsics, (width, height)
    )
    save_ply(metric_scene, focal, (height, width), output)


def export_retained_ply(
    source: Path,
    destination: Path,
    focal: float,
    height: int,
    width: int,
    *,
    slice_end: int | None = None,
    keep_source: bool = False,
) -> None:
    """Export a retained ``.pt`` Gaussian bundle to ``.ply``.

    Args:
        source: Path to the retained ``.pt`` Gaussian tensor tuple.
        destination: Output ``.ply`` file path.
        focal: Camera focal length in pixels.
        height: Reference image height in pixels.
        width: Reference image width in pixels.
        slice_end: Optional upper bound on retained splats to export.
        keep_source: When ``True``, preserve ``source`` after export.
    """
    raw = cast(
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        torch.load(source, map_location="cpu", weights_only=True),
    )
    if slice_end is not None:
        raw = cast(
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
            tuple(tensor[:, :slice_end] for tensor in raw),
        )
    partial = destination.with_suffix(".ply.tmp")
    try:
        export_ply(Gaussians3D(*raw), partial, focal, height, width)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    if not keep_source:
        source.unlink(missing_ok=True)


def pack_scene(
    gaussians: Gaussians3D,
    output: Path,
    limit: int,
    camera_xy: tuple[float, float],
) -> dict[str, int | float]:
    """Filter, budget, distance-sort, and serialize 32-byte ``.splat`` data."""
    pos, scales, quaternion, colors, opacity_t = (
        value[0].detach().float().cpu().numpy() for value in gaussians
    )
    opacity = np.asarray(opacity_t, dtype=np.float32).reshape(-1)
    count = len(pos)
    valid = (
        np.isfinite(pos).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quaternion).all(axis=1)
        & np.isfinite(colors).all(axis=1)
        & np.isfinite(opacity)
        & (pos[:, 2] > 0.0)
        & (scales > 0.0).all(axis=1)
        & (opacity >= 1.0 / 255.0)
    )
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise ValueError("Reconstruction returned an empty scene.")
    if len(indices) > limit:
        alpha = opacity[indices]
        indices = indices[np.argpartition(alpha, -limit)[-limit:]]

    centers = pos[indices]
    scale_x, scale_y = camera_xy
    dist_sq = (
        (centers[:, 0] * scale_x) ** 2
        + (centers[:, 1] * scale_y) ** 2
        + centers[:, 2] ** 2
    )
    indices = indices[np.argsort(-dist_sq, kind="stable")]
    sel_pos = pos[indices]
    rgb = np.clip(colors[indices], 0.0, 1.0)
    srgb = np.where(
        rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1.0 / 2.4) - 0.055
    )
    rgba = np.column_stack((srgb, opacity[indices].clip(0.0, 1.0)))
    packed = np.empty((len(indices), 32), dtype=np.uint8)
    packed[:, :24].view("<f4").reshape(-1, 6)[:] = np.column_stack(
        (sel_pos, scales[indices])
    )
    packed[:, 24:28] = np.rint(rgba * 255.0).astype(np.uint8)
    packed[:, 28:32] = (
        np.rint(quaternion[indices] * 127.0 + 128.0)
        .clip(1, 255)
        .astype(np.uint8)
    )
    packed.tofile(output)
    return {
        "splats": len(indices),
        "predicted": count,
        "depth": float(np.median(sel_pos[:, 2])),
    }
