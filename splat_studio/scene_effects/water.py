"""Automatic water masking, slope-based flow maps, and dual-phase splats."""

from __future__ import annotations

import gc
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.model import read_image
from splat_studio.scene_effects.schema import (
    MistEffect,
    SceneEffects,
    WaterEffect,
    load_effects,
    save_effects,
)
from splat_studio.scene_objects.segmenter import Sam3ConceptSegmenter

WATER_PROMPTS: tuple[str, ...] = (
    "water",
    "river",
    "waterfall",
    "lake",
    "stream",
)
STATIC_EXCLUDE_PROMPTS: tuple[str, ...] = (
    "bird",
    "heron",
    "duck",
    "boat",
    "person",
    "rock",
    "stone",
    "pier",
    "dock",
)
_FLOW_MAX_EDGE = 1024


@dataclass(frozen=True)
class WaterDetectRequest:
    """Bundled inputs for ``detect_water_and_flow``."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    focal_px: float | None = None
    max_edge: int = _FLOW_MAX_EDGE


def _resize_work(
    rgb: npt.NDArray[np.uint8], max_edge: int = _FLOW_MAX_EDGE
) -> tuple[npt.NDArray[np.uint8], float]:
    h, w = rgb.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return rgb, 1.0
    scale = max_edge / float(long_edge)
    nw = max(8, (round(w * scale) // 8) * 8)
    nh = max(8, (round(h * scale) // 8) * 8)
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8), nw / float(w)


def _union_prompts(
    seg: Sam3ConceptSegmenter,
    rgb: npt.NDArray[np.uint8],
    prompts: tuple[str, ...],
    device: torch.device,
    *,
    score_threshold: float = 0.35,
) -> npt.NDArray[np.bool_]:
    union = np.zeros(rgb.shape[:2], dtype=bool)
    for prompt in prompts:
        dets = seg.predict_prompt(
            rgb, prompt, device, score_threshold=score_threshold
        )
        for det in dets:
            union |= det.mask >= 128
    return union


def _predict_points_and_normals(
    rgb: npt.NDArray[np.uint8], focal_px: float, device: torch.device
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        return model.predict(rgb, focal_px, device)
    finally:
        model.unload()


def subtract_static_subjects(
    water_raw: npt.NDArray[np.bool_],
    exclude_mask: npt.NDArray[np.bool_],
    dilate_px: int = 4,
    feather_sigma: float = 2.5,
) -> npt.NDArray[np.float32]:
    """Subtract dilated static foreground masks and feather shoreline edges."""
    if np.any(exclude_mask) and dilate_px > 0:
        ksize = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        exc_dil = cv2.dilate(exclude_mask.astype(np.uint8), kernel) > 0
    else:
        exc_dil = exclude_mask
    clean = (water_raw & ~exc_dil).astype(np.float32)
    if feather_sigma > 0.0:
        blurred = cv2.GaussianBlur(clean, (0, 0), sigmaX=feather_sigma)
        # Keep subtracted subject interiors strictly at 0.
        blurred = np.where(exc_dil, 0.0, blurred)
        return np.asarray(np.clip(blurred, 0.0, 1.0), dtype=np.float32)
    return clean


def encode_flow_rgba(
    vx: npt.NDArray[np.float32],
    vy: npt.NDArray[np.float32],
    turbulence: npt.NDArray[np.float32],
    mask: npt.NDArray[np.float32],
) -> npt.NDArray[np.uint8]:
    """Encode ``(vx, vy) in [-1, 1]``, ``turbulence``, and ``mask`` to RGBA."""
    r = np.clip(128.0 + vx * 127.0, 0.0, 255.0).round()
    g = np.clip(128.0 + vy * 127.0, 0.0, 255.0).round()
    b = np.clip(turbulence * 255.0, 0.0, 255.0).round()
    a = np.clip(mask * 255.0, 0.0, 255.0).round()
    return np.asarray(np.stack([r, g, b, a], axis=-1), dtype=np.uint8)


def classify_water_preset(
    rgb: npt.NDArray[np.uint8],
    normals: npt.NDArray[np.float32],
    mask: npt.NDArray[np.float32],
) -> tuple[str, bool]:
    """Classify scene water regime into preset name and mist suggestion."""
    water = mask > 0.25
    if not np.any(water):
        return "rippling_river", False
    # Steep camera-facing surfaces (waterfall/weir) have high |n_z|.
    steep = np.abs(normals[water, 2]) > 0.60
    steep_frac = float(np.mean(steep))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    texture_std = float(np.std(lap[water]))
    if steep_frac > 0.14 or texture_std > 0.08:
        return "waterfall_cascade", False
    # Check low-contrast misty band just above the water for calm lake detection.
    h = rgb.shape[0]
    upper_band = gray[: max(1, h // 2)]
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[: max(1, h // 2), :, 1] / 255.0
    misty = float(np.mean((upper_band > 0.25) & (sat < 0.22))) > 0.55
    if texture_std < 0.04 or misty:
        return "calm_lake", misty
    return "rippling_river", False


def build_slope_flow_map(
    rgb: npt.NDArray[np.uint8],
    normals: npt.NDArray[np.float32],
    water_mask: npt.NDArray[np.float32],
    preset: str,
) -> npt.NDArray[np.uint8]:
    """Build an initial RGBA flow map from surface slope and preset."""
    h, w = water_mask.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    if preset == "waterfall_cascade":
        steep = np.clip((np.abs(normals[..., 2]) - 0.35) / 0.5, 0.0, 1.0)
        foam = np.clip((gray - 0.58) / 0.35, 0.0, 1.0)
        vx = np.zeros((h, w), dtype=np.float32)
        vy = np.asarray(0.25 + 0.72 * steep, dtype=np.float32)
        turb = np.asarray(np.clip(0.25 + 0.75 * np.maximum(steep, foam), 0, 1))
    elif preset == "calm_lake":
        vx = np.full((h, w), 0.12, dtype=np.float32)
        vy = np.zeros((h, w), dtype=np.float32)
        turb = np.full((h, w), 0.08, dtype=np.float32)
    else:
        vx = np.full((h, w), 0.38, dtype=np.float32)
        vy = np.full((h, w), 0.04, dtype=np.float32)
        turb = np.full((h, w), 0.22, dtype=np.float32)
    active = water_mask > 0.02
    vx = np.where(active, vx, 0.0).astype(np.float32)
    vy = np.where(active, vy, 0.0).astype(np.float32)
    turb = np.where(active, turb, 0.0).astype(np.float32)
    return encode_flow_rgba(vx, vy, turb, water_mask)


def extract_water_phase_b_ply(
    street_ply: Path,
    out_ply: Path,
    mask: npt.NDArray[np.float32],
    cam_spec: tuple[float, tuple[int, int]],
) -> int:
    """Extract water-region splats into ``water_splats_b.ply`` for advection."""
    if not street_ply.is_file():
        return 0
    focal_px, (img_h, img_w) = cam_spec
    ply = PlyData.read(str(street_ply))
    verts = ply["vertex"].data
    x = np.asarray(verts["x"], dtype=np.float32)
    y = np.asarray(verts["y"], dtype=np.float32)
    z = np.maximum(np.asarray(verts["z"], dtype=np.float32), 1e-4)
    mh, mw = mask.shape[:2]
    u = (x / z) * (focal_px / max(float(img_w), 1.0)) + 0.5
    v = (y / z) * (focal_px / max(float(img_h), 1.0)) + 0.5
    in_b = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    ux = np.clip((u * (mw - 1)).round().astype(np.int32), 0, mw - 1)
    vy = np.clip((v * (mh - 1)).round().astype(np.int32), 0, mh - 1)
    keep = in_b & (mask[vy, ux] > 0.05)
    count = int(np.count_nonzero(keep))
    if count == 0:
        return 0
    sub_el = PlyElement.describe(verts[keep], "vertex")
    tmp = out_ply.with_suffix(".ply.tmp")
    PlyData([sub_el], byte_order="<").write(str(tmp))
    tmp.replace(out_ply)
    return count


def detect_water_and_flow(req: WaterDetectRequest) -> SceneEffects:
    """Auto-segment water, build slope flow map, and update ``effects.json``."""
    rgb_full, exif_focal = read_image(req.source_path)
    full_h, full_w = rgb_full.shape[:2]
    focal_full = float(req.focal_px or exif_focal)
    rgb, scale = _resize_work(rgb_full, req.max_edge)
    focal_work = focal_full * scale
    seg = Sam3ConceptSegmenter()
    try:
        water_raw = _union_prompts(
            seg, rgb, WATER_PROMPTS, req.device, score_threshold=0.35
        )
        exclude = _union_prompts(
            seg, rgb, STATIC_EXCLUDE_PROMPTS, req.device, score_threshold=0.40
        )
    finally:
        seg.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    existing = load_effects(req.hybrid_dir)
    if float(np.mean(water_raw)) < 0.005:
        updated = replace(existing, water=WaterEffect(enabled=False))
        save_effects(req.hybrid_dir, updated)
        return updated

    pts, normals = _predict_points_and_normals(rgb, focal_work, req.device)
    water_mask = subtract_static_subjects(water_raw, exclude)
    preset, suggest_mist = classify_water_preset(rgb, normals, water_mask)
    flow_rgba = build_slope_flow_map(rgb, normals, water_mask, preset)

    req.hybrid_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        (np.clip(water_mask, 0.0, 1.0) * 255.0).round().astype(np.uint8),
        mode="L",
    ).save(req.hybrid_dir / "water_mask.png", format="PNG")
    Image.fromarray(flow_rgba, mode="RGBA").save(
        req.hybrid_dir / "flow_map.png", format="PNG"
    )

    street_ply = req.hybrid_dir / "street_3dgs.ply"
    phase_b = req.hybrid_dir / "water_splats_b.ply"
    b_count = extract_water_phase_b_ply(
        street_ply, phase_b, water_mask, (focal_full, (full_h, full_w))
    )

    z_water = pts[..., 2][water_mask > 0.25]
    z_water = z_water[np.isfinite(z_water) & (z_water > 1.0)]
    z_near = float(np.percentile(z_water, 15)) if z_water.size else 15.0
    z_far = float(np.percentile(z_water, 85)) if z_water.size else 90.0

    water_fx = WaterEffect(
        enabled=True,
        preset=preset,
        flow_map_file="flow_map.png",
        mask_file="water_mask.png",
        phase_b_ply="water_splats_b.ply" if b_count > 0 else None,
        speed=1.0,
        amplitude=0.6 if preset == "waterfall_cascade" else 0.45,
        advection_blend=0.8 if preset == "waterfall_cascade" else 0.35,
        shimmer=0.35,
        flow_source="slope",
    )
    mist_fx = (
        MistEffect(
            enabled=True,
            density=0.35,
            speed=1.0,
            height_offset_m=0.0,
            depth_near_m=round(z_near, 2),
            depth_far_m=round(max(z_near + 5.0, z_far), 2),
        )
        if suggest_mist
        else existing.mist
    )
    updated = replace(existing, water=water_fx, mist=mist_fx)
    save_effects(req.hybrid_dir, updated)
    return updated
