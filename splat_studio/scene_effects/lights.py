"""Automatic 3D light-emitter detection for real-time scene animation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.model import read_image
from splat_studio.scene_effects.schema import (
    LightEmitter,
    SceneEffects,
    load_effects,
    save_effects,
)
from splat_studio.scene_objects.segmenter import Sam3ConceptSegmenter

MAX_LIGHTS = 48
_MAX_WORK_EDGE = 1600
_DEDUP_DIST_M = 0.6

LIGHT_PROMPT_SPECS: tuple[tuple[str, str], ...] = (
    ("car headlight", "headlight"),
    ("car taillight", "taillight"),
    ("red paper lantern", "lantern"),
    ("street light", "streetlight"),
    ("traffic light", "traffic_light"),
)


@dataclass(frozen=True)
class LightPresetDefaults:
    """Default animation settings assigned per detected emitter category."""

    preset: str
    amplitude: float
    speed: float
    halo_size: float
    cone: bool
    cone_length_m: float = 6.0
    intensity: float = 1.2
    cone_angle_rad: float = 0.40
    ray_intensity: float = 1.0
    ray_speed: float = 1.0


_KIND_DEFAULTS: dict[str, LightPresetDefaults] = {
    "headlight": LightPresetDefaults(
        preset="headlight_flare",
        amplitude=0.32,
        speed=2.0,
        halo_size=3.2,
        cone=True,
        cone_length_m=11.0,
        intensity=1.25,
        cone_angle_rad=0.42,
        ray_intensity=1.25,
    ),
    "taillight": LightPresetDefaults(
        preset="taillight_glow",
        amplitude=0.28,
        speed=1.0,
        halo_size=2.6,
        cone=False,
        intensity=1.25,
    ),
    "lantern": LightPresetDefaults(
        preset="lantern_flicker",
        amplitude=0.38,
        speed=2.0,
        halo_size=3.0,
        cone=False,
        intensity=1.30,
    ),
    "streetlight": LightPresetDefaults(
        preset="streetlight_shimmer",
        amplitude=0.22,
        speed=1.0,
        halo_size=3.4,
        cone=True,
        cone_length_m=10.0,
        intensity=1.25,
        cone_angle_rad=0.45,
        ray_intensity=1.0,
    ),
    "traffic_light": LightPresetDefaults(
        preset="traffic_blink",
        amplitude=0.45,
        speed=1.0,
        halo_size=2.4,
        cone=False,
        intensity=1.30,
    ),
}


@dataclass(frozen=True)
class LightDetectRequest:
    """Bundled inputs for ``detect_scene_lights``."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    focal_px: float | None = None
    max_lights: int = MAX_LIGHTS


def _resize_work(
    rgb: npt.NDArray[np.uint8], max_edge: int = _MAX_WORK_EDGE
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


def _predict_depth_map(
    rgb: npt.NDArray[np.uint8], focal_px: float, device: torch.device
) -> npt.NDArray[np.float32]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        pts, _ = model.predict(rgb, focal_px, device)
        return np.asarray(pts[..., 2], dtype=np.float32)
    finally:
        model.unload()


def _unproject_px(
    cx: float, cy: float, z: float, shape_hw: tuple[int, int], focal_px: float
) -> tuple[float, float, float]:
    h, w = shape_hw
    f_safe = max(float(focal_px), 1e-3)
    x_cv = (cx - w * 0.5) * z / f_safe
    y_cv = (cy - h * 0.5) * z / f_safe
    return (round(float(x_cv), 4), round(float(y_cv), 4), round(float(z), 4))


def _sample_emitter_color(
    rgb: npt.NDArray[np.uint8], mask: npt.NDArray[np.bool_], kind: str
) -> tuple[float, float, float]:
    pixels = rgb[mask].astype(np.float32) / 255.0
    if pixels.size == 0:
        return (1.0, 0.45, 0.2) if kind == "lantern" else (1.0, 0.96, 0.9)
    med = np.percentile(pixels, 80, axis=0)
    peak = max(float(med.max()), 1e-3)
    norm = np.clip(med / peak, 0.0, 1.0)
    if kind == "lantern":
        norm = np.array(
            [max(norm[0], 0.95), min(norm[1], 0.35), min(norm[2], 0.18)],
            dtype=np.float32,
        )
    return (
        round(float(norm[0]), 3),
        round(float(norm[1]), 3),
        round(float(norm[2]), 3),
    )


def _bright_core_mask(
    rgb: npt.NDArray[np.uint8], kind: str
) -> npt.NDArray[np.bool_]:
    rgb_f = rgb.astype(np.float32) / 255.0
    lum = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    if kind in ("lantern", "taillight"):
        red_dom = rgb_f[..., 0] - np.maximum(rgb_f[..., 1], rgb_f[..., 2])
        return np.asarray((lum > 0.35) & (red_dom > 0.18), dtype=bool)
    return np.asarray(lum > 0.72, dtype=bool)


def extract_peaks_from_masks(
    rgb: npt.NDArray[np.uint8],
    depth_hw: npt.NDArray[np.float32],
    kind_masks: dict[str, npt.NDArray[np.bool_]],
    focal_px: float,
    max_lights: int = MAX_LIGHTS,
) -> list[LightEmitter]:
    """Cluster bright cores inside semantic masks into 3D ``LightEmitter``s."""
    h, w = rgb.shape[:2]
    candidates: list[tuple[float, LightEmitter]] = []
    idx = 0
    for kind, region in kind_masks.items():
        if not np.any(region):
            continue
        cores = region & _bright_core_mask(rgb, kind)
        if not np.any(cores):
            cores = region
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(
            cores.astype(np.uint8), connectivity=8
        )
        defaults = _KIND_DEFAULTS.get(kind, _KIND_DEFAULTS["lantern"])
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 6:
                continue
            comp = labels == lbl
            valid_z = depth_hw[comp]
            valid_z = valid_z[np.isfinite(valid_z) & (valid_z > 0.5)]
            if valid_z.size == 0:
                continue
            z_med = float(np.median(valid_z))
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            pos_cv = _unproject_px(cx, cy, z_med, (h, w), focal_px)
            px_rad = max(2.0, math.sqrt(area / math.pi))
            radius_m = max(
                0.35, min(6.0, px_rad * z_med / max(focal_px, 1.0) * 3.5)
            )
            color = _sample_emitter_color(rgb, comp, kind)
            phase = round((idx * 1.6180339) % (2.0 * math.pi), 4)
            emitter = LightEmitter(
                id=f"{kind}_{idx:02d}",
                kind=kind,
                preset=defaults.preset,
                position_cv=pos_cv,
                color_rgb=color,
                radius_m=round(radius_m, 3),
                intensity=defaults.intensity,
                amplitude=defaults.amplitude,
                speed=defaults.speed,
                phase=phase,
                halo_size=defaults.halo_size,
                cone=defaults.cone,
                cone_length_m=defaults.cone_length_m,
                cone_angle_rad=defaults.cone_angle_rad,
                ray_intensity=defaults.ray_intensity,
                ray_speed=defaults.ray_speed,
                source_label=f"auto:{kind}",
            )
            score = area / max(z_med, 1.0)
            candidates.append((score, emitter))
            idx += 1
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return _deduplicate_emitters(
        [item for _, item in candidates], max_lights=max_lights
    )


def _deduplicate_emitters(
    emitters: list[LightEmitter], max_lights: int = MAX_LIGHTS
) -> list[LightEmitter]:
    kept: list[LightEmitter] = []
    for cand in emitters:
        if len(kept) >= max_lights:
            break
        px, py, pz = cand.position_cv
        too_close = False
        for prev in kept:
            qx, qy, qz = prev.position_cv
            dist = math.sqrt((px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2)
            if dist < _DEDUP_DIST_M and prev.kind == cand.kind:
                too_close = True
                break
        if not too_close:
            kept.append(cand)
    return kept


def _fallback_headlight_peaks(
    rgb: npt.NDArray[np.uint8],
) -> dict[str, npt.NDArray[np.bool_]]:
    """Luminance/color heuristic fallback when SAM 3 detects no emitters."""
    rgb_f = rgb.astype(np.float32) / 255.0
    lum = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    red = (
        (rgb_f[..., 0] > 0.72) & (rgb_f[..., 1] < 0.35) & (rgb_f[..., 2] < 0.35)
    )
    bright = lum > 0.90
    return {"headlight": bright & ~red, "lantern": red}


def _segment_light_kinds(
    rgb: npt.NDArray[np.uint8], device: torch.device
) -> dict[str, npt.NDArray[np.bool_]]:
    masks: dict[str, npt.NDArray[np.bool_]] = {}
    seg = Sam3ConceptSegmenter()
    try:
        for prompt, kind in LIGHT_PROMPT_SPECS:
            dets = seg.predict_tiled_prompts(
                rgb,
                (prompt,),
                device,
                tile_size=1024,
                overlap=0.2,
                score_threshold=0.35,
            )
            union = np.zeros(rgb.shape[:2], dtype=bool)
            for det in dets:
                union |= det.mask >= 128
            if np.any(union):
                masks[kind] = union
    except (ImportError, OSError, RuntimeError, ValueError):
        return _fallback_headlight_peaks(rgb)
    finally:
        seg.unload()
    return masks if masks else _fallback_headlight_peaks(rgb)


def detect_scene_lights(req: LightDetectRequest) -> SceneEffects:
    """Detect 3D light emitters, merge with manual lights, save effects.json."""
    rgb_full, exif_focal = read_image(req.source_path)
    rgb, scale = _resize_work(rgb_full)
    focal_work = float(req.focal_px or exif_focal) * scale
    depth_hw = _predict_depth_map(rgb, focal_work, req.device)
    kind_masks = _segment_light_kinds(rgb, req.device)
    auto_lights = extract_peaks_from_masks(
        rgb, depth_hw, kind_masks, focal_work, max_lights=req.max_lights
    )
    existing = load_effects(req.hybrid_dir)
    manual = tuple(
        l for l in existing.lights if not l.source_label.startswith("auto:")
    )
    combined = (*manual, *auto_lights)[: req.max_lights]
    updated = replace(existing, lights=combined)
    save_effects(req.hybrid_dir, updated)
    return updated
