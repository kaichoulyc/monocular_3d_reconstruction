"""EXIF-aware image loading, focal estimation, and 8px-aligned resizing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import SupportsFloat

import numpy as np
from PIL import Image, ImageOps

from gs_refine.config import PreparedImage

SUPPORTED_FORMATS = frozenset({"JPEG", "MPO", "PNG", "WEBP"})
MAX_PIXELS = 32_000_000
_FALLBACK_FOCAL_MM = 30.0
_CROP_FACTOR = 8.4
_FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)


def _safe_exif_float(value: object) -> float | None:
    if not isinstance(value, SupportsFloat):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extract_focal_35mm(image: Image.Image, focal_mm: float | None) -> float:
    if focal_mm is not None:
        return float(focal_mm)
    exif = image.getexif()
    photo = exif.get_ifd(0x8769)
    tag_41989 = _safe_exif_float(photo.get(41989, exif.get(41989)))
    if tag_41989 is not None and tag_41989 >= 1.0:
        return tag_41989
    tag_37386 = _safe_exif_float(photo.get(37386, exif.get(37386)))
    if tag_37386 is None or tag_37386 <= 0.0:
        return _FALLBACK_FOCAL_MM
    if tag_37386 < 10.0:
        return tag_37386 * _CROP_FACTOR
    return tag_37386


def _validate_inputs(max_edge: int, focal_mm: float | None) -> None:
    if max_edge < 8:
        raise ValueError("max_edge must be at least 8 pixels.")
    if focal_mm is not None and (
        not math.isfinite(focal_mm) or focal_mm <= 0.0
    ):
        raise ValueError("focal_mm must be finite and strictly positive.")


def _resize_and_crop_mult8(
    image: Image.Image, max_edge: int
) -> tuple[Image.Image, float]:
    orig_w, orig_h = image.size
    long_edge = max(orig_w, orig_h)
    scale = min(1.0, max_edge / long_edge)
    scaled_w = max(8, round(orig_w * scale))
    scaled_h = max(8, round(orig_h * scale))
    if (scaled_w, scaled_h) != (orig_w, orig_h):
        image = image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    actual_scale = max(scaled_w, scaled_h) / long_edge
    target_w = (scaled_w // 8) * 8
    target_h = (scaled_h // 8) * 8
    if (target_w, target_h) == (scaled_w, scaled_h):
        return image, actual_scale
    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    cropped = image.crop((left, top, left + target_w, top + target_h))
    return cropped, actual_scale


def load_and_prepare_image(
    path: Path, max_edge: int, focal_mm: float | None = None
) -> PreparedImage:
    """Load an EXIF-oriented RGB image, scale to ``max_edge``, and align to 8px.

    Args:
        path: Path to a JPEG, PNG, or WebP input image under 32 megapixels.
        max_edge: Maximum working long edge in pixels (must be >= 8).
        focal_mm: Optional positive 35mm-equivalent focal length override.

    Returns:
        Prepared RGB uint8 image, proportionally scaled ``focal_px``, and
        EXIF-transposed ``(height, width)`` before resizing.

    Raises:
        ValueError: If ``focal_mm`` is non-positive or non-finite,
            ``max_edge < 8``, format is unsupported, or pixels exceed 32 MP.
    """
    _validate_inputs(max_edge, focal_mm)
    with Image.open(path) as image:
        if image.format not in SUPPORTED_FORMATS:
            raise ValueError("Choose a JPEG, PNG, or WebP image.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Choose an image under 32 megapixels.")
        focal_35 = _extract_focal_35mm(image, focal_mm)
        transposed = ImageOps.exif_transpose(image).convert("RGB")
    orig_w, orig_h = transposed.size
    orig_focal_px = focal_35 * math.hypot(orig_w, orig_h) / _FULL_FRAME_DIAG_MM
    prepared_img, scale = _resize_and_crop_mult8(transposed, max_edge)
    rgb = np.asarray(prepared_img, dtype=np.uint8)
    return PreparedImage(
        rgb=rgb,
        focal_px=orig_focal_px * scale,
        orig_hw=(orig_h, orig_w),
    )
