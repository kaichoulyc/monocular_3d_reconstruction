"""Halo-free background defocus rendering for Subject Focus exports."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image

from splat_studio.layered.matting import (
    MAX_EDGE_FEATHER,
    MaskSettings,
    postprocess_mask,
)
from splat_studio.model import read_image

MAX_SIGMA_FRACTION: float = 0.025
STRENGTH_GAMMA: float = 1.35
FAST_BLUR_SIGMA_CAP: float = 8.0
_MIN_WORK_EDGE: int = 16
_FG_WEIGHT_SUPPRESS: float = 1.5
_FALLBACK_EPS: float = 1e-3
_SAFE_DEN_MIN: float = 1e-4


def _clamp_float(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass(frozen=True)
class DefocusSettings:
    """User-adjustable background defocus and mask edge parameters.

    Attributes:
        strength: Blur strength in ``[0.0, 1.0]`` (clamped). Must be finite.
        edge_grow: Morphological dilation (>0) or erosion (<0) in pixels,
            clamped to ``[-10, 10]``.
        edge_feather: Gaussian feather radius in pixels, clamped to ``[0, 30]``.
    """

    strength: float = 0.5
    edge_grow: int = 0
    edge_feather: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength):
            raise ValueError("Defocus strength must be a finite number.")
        object.__setattr__(
            self, "strength", _clamp_float(float(self.strength), 0.0, 1.0)
        )
        object.__setattr__(
            self, "edge_grow", _clamp_int(self.edge_grow, -10, 10)
        )
        object.__setattr__(
            self,
            "edge_feather",
            _clamp_int(self.edge_feather, 0, MAX_EDGE_FEATHER),
        )


def compute_defocus_sigma(width: int, height: int, strength: float) -> float:
    """Compute resolution-independent Gaussian blur sigma in pixels.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        strength: Defocus strength in ``[0.0, 1.0]``.

    Returns:
        Gaussian sigma in pixels (``0.0`` when disabled or empty image).
    """
    if width <= 0 or height <= 0 or strength <= 0.0:
        return 0.0
    clamped = _clamp_float(strength, 0.0, 1.0)
    raw = max(width, height) * MAX_SIGMA_FRACTION * (clamped**STRENGTH_GAMMA)
    return max(0.5, float(raw))


def _gaussian_blur_direct(
    image: npt.NDArray[np.float32], sigma: float
) -> npt.NDArray[np.float32]:
    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    return np.asarray(blurred, dtype=np.float32)


def _gaussian_blur_fast(
    image: npt.NDArray[np.float32], sigma: float
) -> npt.NDArray[np.float32]:
    if sigma <= 0.0:
        return image
    if sigma <= FAST_BLUR_SIGMA_CAP:
        return _gaussian_blur_direct(image, sigma)

    height, width = image.shape[:2]
    scale = FAST_BLUR_SIGMA_CAP / sigma
    work_w = max(_MIN_WORK_EDGE, min(width, round(width * scale)))
    work_h = max(_MIN_WORK_EDGE, min(height, round(height * scale)))
    if work_w == width and work_h == height:
        return _gaussian_blur_direct(image, sigma)

    downscaled = np.asarray(
        cv2.resize(image, (work_w, work_h), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )
    eff_scale = math.sqrt((work_w / width) * (work_h / height))
    sigma_work = max(0.5, sigma * eff_scale)
    blurred_small = _gaussian_blur_direct(downscaled, sigma_work)
    upscaled = cv2.resize(
        blurred_small, (width, height), interpolation=cv2.INTER_LINEAR
    )
    return np.asarray(upscaled, dtype=np.float32)


def _resize_mask_to(
    mask: npt.NDArray[np.generic], height: int, width: int
) -> npt.NDArray[np.generic]:
    if mask.shape[:2] == (height, width):
        return mask
    resized = cv2.resize(
        np.asarray(mask, dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.asarray(resized, dtype=np.float32)


def _normalized_background_blur(
    rgb_f: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    sigma: float,
) -> npt.NDArray[np.float32]:
    bg_weight = np.clip(1.0 - alpha * _FG_WEIGHT_SUPPRESS, 0.0, 1.0).astype(
        np.float32
    )
    blur_num = _gaussian_blur_fast(rgb_f * bg_weight[..., None], sigma)
    blur_den = _gaussian_blur_fast(bg_weight, sigma)
    safe_den = np.maximum(blur_den, _SAFE_DEN_MIN)
    norm_bg = blur_num / safe_den[..., None]
    mix = np.clip(blur_den / _FALLBACK_EPS, 0.0, 1.0)[..., None]
    return np.asarray(norm_bg * mix + rgb_f * (1.0 - mix), dtype=np.float32)


def apply_background_defocus(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.generic],
    settings: DefocusSettings,
) -> npt.NDArray[np.uint8]:
    """Composite a sharp subject over a halo-free defocused background.

    Uses normalized convolution over background-only pixels so foreground
    subject colors do not bleed into the blurred background silhouette.

    Args:
        rgb: Input RGB uint8 image of shape ``(H, W, 3)``.
        mask: 2D subject alpha mask (uint8 ``[0, 255]`` or float ``[0, 1]``).
        settings: Clamped defocus strength and mask edge settings.

    Returns:
        RGB uint8 image of shape ``(H, W, 3)``.

    Raises:
        ValueError: If ``rgb`` does not have shape ``(H, W, 3)`` or ``mask``
            is not 2D.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB image must have shape (H, W, 3).")
    if mask.ndim != 2:
        raise ValueError("Mask array must be 2D.")
    if settings.strength <= 0.0:
        return rgb.copy()

    height, width = rgb.shape[:2]
    sigma = compute_defocus_sigma(width, height, settings.strength)
    sized_mask = _resize_mask_to(mask, height, width)
    alpha = postprocess_mask(
        sized_mask,
        MaskSettings(
            edge_grow=settings.edge_grow,
            edge_feather=settings.edge_feather,
            inpaint_bg=False,
        ),
    )
    rgb_f = rgb.astype(np.float32)
    blurred_bg = _normalized_background_blur(rgb_f, alpha, sigma)
    alpha_3 = alpha[..., None]
    composed = rgb_f * alpha_3 + blurred_bg * (1.0 - alpha_3)
    return np.clip(np.rint(composed), 0.0, 255.0).astype(np.uint8)


def _load_mask_array(mask_source: Path | bytes) -> npt.NDArray[np.uint8]:
    try:
        if isinstance(mask_source, bytes):
            with Image.open(io.BytesIO(mask_source)) as img:
                return np.asarray(img.convert("L"), dtype=np.uint8)
        with Image.open(mask_source) as img:
            return np.asarray(img.convert("L"), dtype=np.uint8)
    except (OSError, ValueError) as exc:
        raise ValueError("Invalid mask PNG image.") from exc


def render_focus_png_bytes(
    source: Path,
    mask_source: Path | bytes,
    settings: DefocusSettings,
) -> bytes:
    """Render a full-resolution subject-in-focus PNG from disk source and mask.

    Args:
        source: Path to the original uploaded photograph.
        mask_source: Path to a grayscale mask file or raw mask PNG bytes.
        settings: Defocus strength and mask edge settings.

    Returns:
        Lossless RGB PNG bytes at the full EXIF-transposed source resolution.

    Raises:
        ValueError: If the source image or mask image cannot be decoded.
    """
    rgb_raw, _ = read_image(source)
    rgb = np.asarray(rgb_raw, dtype=np.uint8)
    mask = _load_mask_array(mask_source)
    result = apply_background_defocus(rgb, mask, settings)
    buf = io.BytesIO()
    Image.fromarray(result, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
