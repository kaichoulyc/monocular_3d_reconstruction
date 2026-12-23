"""Sky dome synthesis and legacy near-sky clip metadata generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.layered.inpaint import BackgroundInpainter
from splat_studio.model import read_image
from splat_studio.scene_effects.schema import (
    SceneEffects,
    SkyEffect,
    load_effects,
    save_effects,
)

SKY_PROMPTS: tuple[str, ...] = ("sky", "night sky", "clouds")
_SKY_BAND_EXTEND = 0.25
_SKY_PAD_RATIO = 0.20
_SKY_MIN_RATIO = 0.01
_MAX_WORK_EDGE = 1536


@dataclass(frozen=True)
class SkyDomeRequest:
    """Bundled inputs for ``generate_sky_dome``."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    focal_px: float | None = None
    max_edge: int = _MAX_WORK_EDGE


def _resize_to_edge(
    rgb: npt.NDArray[np.uint8], max_edge: int
) -> tuple[npt.NDArray[np.uint8], float]:
    height, width = rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_edge:
        return rgb, 1.0
    scale = max_edge / float(long_edge)
    new_w = max(8, (round(width * scale) // 8) * 8)
    new_h = max(8, (round(height * scale) // 8) * 8)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8), new_w / float(width)


def _predict_moge_sky_and_depth(
    rgb: npt.NDArray[np.uint8],
    focal_px: float,
    device: torch.device,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        pts, _, valid = model.predict_with_mask(rgb, focal_px, device)
        z = np.asarray(pts[..., 2], dtype=np.float32)
        sky = (~valid) | ~np.isfinite(z)
        return sky, z
    finally:
        model.unload()


def _filter_upper_sky(
    raw_sky: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    height, width = raw_sky.shape[:2]
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_sky.astype(np.uint8), connectivity=8
    )
    top_cut = max(1, int(height * 0.45))
    min_area = max(16, int(height * width * 0.001))
    cleaned = np.zeros((height, width), dtype=bool)
    for lbl in range(1, num_lbl):
        top_y = int(stats[lbl, cv2.CC_STAT_TOP])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if top_y < top_cut and area >= min_area:
            cleaned[labels == lbl] = True
    return cleaned


def _sample_sky_colors(
    rgb: npt.NDArray[np.uint8], sky_mask: npt.NDArray[np.bool_]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    ys, xs = np.nonzero(sky_mask)
    if ys.size == 0:
        return (0.04, 0.08, 0.14), (0.08, 0.12, 0.18)
    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(1, y_max - y_min)
    top_sel = ys <= y_min + span * 0.25
    bot_sel = ys >= y_max - span * 0.25
    top_rgb = rgb[ys[top_sel], xs[top_sel]].astype(np.float32) / 255.0
    bot_rgb = rgb[ys[bot_sel], xs[bot_sel]].astype(np.float32) / 255.0
    z_med = np.median(top_rgb, axis=0) if top_rgb.size else np.zeros(3)
    h_med = np.median(bot_rgb, axis=0) if bot_rgb.size else z_med
    return (
        (
            round(float(z_med[0]), 4),
            round(float(z_med[1]), 4),
            round(float(z_med[2]), 4),
        ),
        (
            round(float(h_med[0]), 4),
            round(float(h_med[1]), 4),
            round(float(h_med[2]), 4),
        ),
    )


def _compute_clip_depth(
    depth_hw: npt.NDArray[np.float32], sky_mask: npt.NDArray[np.bool_]
) -> float:
    valid_sky = sky_mask & np.isfinite(depth_hw) & (depth_hw > 1e-3)
    if not np.any(valid_sky):
        return 120.0
    return round(float(np.percentile(depth_hw[valid_sky], 95)) * 1.15, 2)


def _build_sky_dome_image(
    rgb: npt.NDArray[np.uint8],
    sky_mask: npt.NDArray[np.bool_],
    device: torch.device,
) -> npt.NDArray[np.uint8]:
    """Synthesize a building-free continuous sky canvas using LaMa."""
    height, width = rgb.shape[:2]
    ys = np.nonzero(sky_mask)[0]
    lowest_y = int(ys.max()) if ys.size else int(height * 0.35)
    band_h = min(height, lowest_y + max(16, round(height * _SKY_BAND_EXTEND)))
    pad = max(16, round(max(height, width) * _SKY_PAD_RATIO))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:band_h] = rgb[:band_h]
    hole = np.ones((height, width), dtype=np.uint8) * 255
    hole[sky_mask] = 0
    padded_rgb = np.asarray(
        cv2.copyMakeBorder(canvas, pad, 0, pad, pad, cv2.BORDER_REPLICATE),
        dtype=np.uint8,
    )
    padded_hole = np.asarray(
        cv2.copyMakeBorder(
            hole, pad, 0, pad, pad, cv2.BORDER_CONSTANT, value=(255.0,)
        ),
        dtype=np.uint8,
    )
    inpainter = BackgroundInpainter()
    try:
        filled = inpainter.inpaint(padded_rgb, padded_hole, device)
    finally:
        inpainter.unload()
    # Crop back to source frame dimensions for exact perspective UV mapping.
    return np.asarray(
        filled[pad : pad + height, pad : pad + width], dtype=np.uint8
    )


def _sam3_sky_union(
    rgb: npt.NDArray[np.uint8], device: torch.device
) -> npt.NDArray[np.bool_] | None:
    try:
        from splat_studio.scene_objects.segmenter import Sam3ConceptSegmenter

        seg = Sam3ConceptSegmenter()
        try:
            union = np.zeros(rgb.shape[:2], dtype=bool)
            for prompt in SKY_PROMPTS:
                dets = seg.predict_prompt(
                    rgb, prompt, device, score_threshold=0.4
                )
                for det in dets:
                    union |= det.mask >= 128
            return union if np.any(union) else None
        finally:
            seg.unload()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def compute_sky_mask_and_depth(
    rgb: npt.NDArray[np.uint8],
    focal_px: float,
    device: torch.device,
    *,
    use_sam3: bool = True,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32]]:
    """Combine MoGe-3 infinity mask and optional SAM 3 sky concepts."""
    raw_sky, depth_hw = _predict_moge_sky_and_depth(rgb, focal_px, device)
    if use_sam3:
        sam_sky = _sam3_sky_union(rgb, device)
        if sam_sky is not None:
            raw_sky = raw_sky | sam_sky
    return _filter_upper_sky(raw_sky), depth_hw


def build_sky_effect_from_arrays(
    rgb: npt.NDArray[np.uint8],
    sky_mask: npt.NDArray[np.bool_],
    depth_hw: npt.NDArray[np.float32],
    dome_rgb: npt.NDArray[np.uint8],
    hybrid_dir: Path,
) -> SkyEffect:
    """Persist ``sky_dome.jpg`` and ``sky_mask.png`` and return ``SkyEffect``."""
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    dome_path = hybrid_dir / "sky_dome.jpg"
    mask_path = hybrid_dir / "sky_mask.png"
    Image.fromarray(dome_rgb, mode="RGB").save(
        dome_path, format="JPEG", quality=92
    )
    Image.fromarray((sky_mask.astype(np.uint8) * 255), mode="L").save(
        mask_path, format="PNG"
    )
    zenith_rgb, horizon_rgb = _sample_sky_colors(rgb, sky_mask)
    clip_depth = _compute_clip_depth(depth_hw, sky_mask)
    return SkyEffect(
        enabled=True,
        texture_file="sky_dome.jpg",
        mask_file="sky_mask.png",
        clip_enabled=True,
        clip_depth_m=clip_depth,
        horizon_blend=0.25,
        drift_speed=0.0,
        zenith_rgb=zenith_rgb,
        horizon_rgb=horizon_rgb,
    )


def generate_sky_dome(req: SkyDomeRequest) -> SceneEffects:
    """Detect sky, inpaint a building-free dome, and update ``effects.json``."""
    rgb_full, exif_focal = read_image(req.source_path)
    rgb, scale = _resize_to_edge(rgb_full, req.max_edge)
    focal_base = req.focal_px if req.focal_px is not None else exif_focal
    focal_work = float(focal_base) * scale
    sky_mask, depth_hw = compute_sky_mask_and_depth(
        rgb, focal_work, req.device, use_sam3=True
    )
    existing = load_effects(req.hybrid_dir)
    if float(np.mean(sky_mask)) < _SKY_MIN_RATIO:
        updated = replace(existing, sky=SkyEffect(enabled=False))
        save_effects(req.hybrid_dir, updated)
        return updated
    dome_rgb = _build_sky_dome_image(rgb, sky_mask, req.device)
    sky_fx = build_sky_effect_from_arrays(
        rgb, sky_mask, depth_hw, dome_rgb, req.hybrid_dir
    )
    updated = replace(existing, sky=sky_fx)
    save_effects(req.hybrid_dir, updated)
    return updated
