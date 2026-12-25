"""Multi-prompt SAM 3D prop extraction, instancing, and manifest control."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.layered.sam3d import (
    Sam3DObjectRequest,
    Sam3DObjectsModel,
    Sam3DPrediction,
)
from splat_studio.model import device_for, read_image
from splat_studio.scene_effects.schema import (
    LightEmitter,
    load_effects,
    save_effects,
)
from splat_studio.scene_objects.align import (
    apply_aniso_se3,
    compute_silhouette_alignment_pose,
    subsample_gaussians_by_importance,
    transform_sam3d_to_opencv,
)
from splat_studio.scene_objects.mesh_bake import PhotoBakeSource
from splat_studio.scene_objects.mesh_export import (
    MeshExportConfig,
    bake_and_export_mesh,
)
from splat_studio.scene_objects.prop_inpaint import (
    CutoutInpaintRequest,
    CutoutInpaintResult,
    apply_prop_cutout_inpaint,
    save_metric_gaussians_ply,
)
from splat_studio.scene_objects.segmenter import (
    DetectedObject,
    Sam3ConceptSegmenter,
)

DEFAULT_LANTERN_PROMPTS: tuple[str, ...] = (
    "red paper lantern",
    "japanese lantern",
)
VALID_RECON_MODES: tuple[str, ...] = ("unique", "instanced")
VALID_DISPLAY_MODES: tuple[str, ...] = ("mesh", "splat", "off")
_LIGHT_KEYWORDS: tuple[str, ...] = (
    "lantern",
    "lamp",
    "light",
    "neon",
    "candle",
    "torch",
    "bulb",
    "chandelier",
    "glow",
    "headlight",
    "taillight",
)
_HANGING_SWAY_KEYWORDS: tuple[str, ...] = (
    "lantern",
    "lamp",
    "flag",
    "banner",
    "curtain",
    "hanging",
    "pendant",
    "chime",
    "streamer",
    "tassel",
    "garland",
)
_GROUND_SWAY_KEYWORDS: tuple[str, ...] = (
    "tree",
    "plant",
    "bush",
    "foliage",
    "leaf",
    "leaves",
    "branch",
    "flower",
    "grass",
    "palm",
    "shrub",
    "vine",
)
_SWAY_KEYWORDS: tuple[str, ...] = (
    *_HANGING_SWAY_KEYWORDS,
    *_GROUND_SWAY_KEYWORDS,
)
_MIN_PROP_BBOX_PX = 14
_MIN_PROP_AREA_RATIO = 0.000015
_LIGHT_DEDUP_M = 0.6
_MAX_INSTANCES_PER_PROMPT = 48
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SPLIT_RE = re.compile(r"[\r\n,]+")


@dataclass(frozen=True)
class PropExtractRequest:
    """Bundled inputs for multi-prompt prop extraction."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    prompts: tuple[str, ...] = DEFAULT_LANTERN_PROMPTS
    recon_mode: str = "instanced"
    num_heroes: int = 2
    max_per_prompt: int = 8
    focal_px: float | None = None
    score_threshold: float = 0.30
    mesh_tex_size: int = 2048
    max_mesh_faces: int = 24_000
    seed: int = 42
    cutout_inpaint: bool = False
    replace_existing: bool = False


@dataclass(frozen=True)
class PropPlacement:
    """Metric 3D placement metadata extracted for one detected prop."""

    det: DetectedObject
    center_cv: tuple[float, float, float]
    width_m: float
    height_m: float
    depth_m: float
    aspect: float
    tint_rgb: tuple[float, float, float]
    prominence: float


@dataclass(frozen=True)
class PropExtractResult:
    """Summary returned by ``extract_props_bundle``."""

    objects_added: tuple[dict[str, object], ...]
    instances_added: tuple[dict[str, object], ...]
    total_prompt_items: int
    cutout_result: CutoutInpaintResult | None = None


@dataclass(frozen=True)
class _CategoryPlan:
    prompt: str
    slug: str
    placements: list[PropPlacement]
    selected_targets: list[PropPlacement]


@dataclass(frozen=True)
class _SceneWorkCtx:
    rgb: npt.NDArray[np.uint8]
    points_3d: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    focal_work: float


@dataclass(frozen=True)
class _InstanceBuildOpts:
    prefix: str = "lantern"
    vertical_anchor: str = "top"
    prompt: str | None = None
    prompt_slug: str | None = None
    sway_enabled: bool = True
    mask_files: dict[int, str] | None = None


def parse_prompts(raw: str | Sequence[str]) -> tuple[str, ...]:
    """Split comma/newline prompts, strip whitespace, and deduplicate."""
    parts = (
        _SPLIT_RE.split(raw)
        if isinstance(raw, str)
        else [tok for item in raw for tok in _SPLIT_RE.split(str(item))]
    )
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        cleaned = part.strip()
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return tuple(out)


def slugify_prompt(prompt: str) -> str:
    """Convert a free-text prompt into a deterministic filesystem slug."""
    slug = _SLUG_RE.sub("_", prompt.strip().lower()).strip("_")[:32]
    return slug or "prop"


def prompt_is_light_source(prompt: str) -> bool:
    """Return True if a prompt should receive auto-detected glow emitters."""
    low = prompt.lower()
    return any(tok in low for tok in _LIGHT_KEYWORDS)


def prompt_is_hanging_sway(prompt: str) -> bool:
    """Return True if a prompt should sway from a top-center pivot."""
    low = prompt.lower()
    return any(tok in low for tok in _HANGING_SWAY_KEYWORDS)


def prompt_supports_sway(prompt: str) -> bool:
    """Return True if a prompt represents a hanging or foliage swaying prop."""
    low = prompt.lower()
    return any(tok in low for tok in _SWAY_KEYWORDS)


def _pad4(data: bytes, fill: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def _collect_glb_position_slices(
    gltf: dict[str, Any], bin_data: bytearray
) -> tuple[list[npt.NDArray[np.float32]], list[dict[str, Any]]]:
    slices: list[npt.NDArray[np.float32]] = []
    accs: list[dict[str, Any]] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_idx = prim.get("attributes", {}).get("POSITION")
            if acc_idx is None:
                continue
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            count = int(acc["count"])
            arr = np.frombuffer(
                bin_data, dtype="<f4", count=count * 3, offset=start
            ).reshape(count, 3)
            slices.append(arr)
            accs.append(acc)
    return slices, accs


def normalize_glb_to_pivot(
    raw: bytes, *, vertical_anchor: str = "top"
) -> tuple[bytes, tuple[float, float, float], tuple[float, float, float]]:
    """Center a GLB mesh at X/Z=0 and top/bottom Y=0.

    Returns ``(new_glb_bytes, pivot_gltf, bbox_size_xyz)``.
    """
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError("Invalid GLB magic header.")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing GLB JSON chunk.")
    gltf: dict[str, Any] = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    b_off = 20 + json_len
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    if b_type != 0x004E4942:
        raise ValueError("Missing GLB BIN chunk.")
    bin_data = bytearray(raw[b_off + 8 : b_off + 8 + b_len])
    slices, accs = _collect_glb_position_slices(gltf, bin_data)
    if not slices:
        return raw, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    all_pts = np.concatenate(slices, axis=0)
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    y_anchor = float(mins[1]) if vertical_anchor == "bottom" else float(maxs[1])
    pivot = np.array(
        [0.5 * (mins[0] + maxs[0]), y_anchor, 0.5 * (mins[2] + maxs[2])],
        dtype=np.float32,
    )
    sizes = np.maximum(maxs - mins, 1e-4)
    for arr, acc in zip(slices, accs, strict=True):
        arr -= pivot
        acc["min"] = [float(v) for v in arr.min(axis=0)]
        acc["max"] = [float(v) for v in arr.max(axis=0)]
    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" "
    )
    bin_bytes = _pad4(bytes(bin_data), b"\x00")
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = (
        struct.pack("<III", magic, version, total)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )
    return (
        out,
        (float(pivot[0]), float(pivot[1]), float(pivot[2])),
        (float(sizes[0]), float(sizes[1]), float(sizes[2])),
    )


def normalize_glb_to_top_pivot(
    raw: bytes,
) -> tuple[bytes, tuple[float, float, float], tuple[float, float, float]]:
    """Center a GLB mesh at X/Z=0 and top Y=0 for pendulum wind sway."""
    return normalize_glb_to_pivot(raw, vertical_anchor="top")


def _mask_iou(
    a_bin: npt.NDArray[np.bool_], b_bin: npt.NDArray[np.bool_]
) -> float:
    inter = int(np.count_nonzero(a_bin & b_bin))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a_bin | b_bin))
    return float(inter) / float(max(union, 1))


def dedup_cross_prompt_detections(
    dets: Sequence[DetectedObject], iou_thresh: float = 0.55
) -> list[DetectedObject]:
    """Suppress lower-scoring overlapping detections across prompt classes."""
    ordered = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[DetectedObject] = []
    kept_bins: list[npt.NDArray[np.bool_]] = []
    for det in ordered:
        cand = det.mask >= 128
        dup = any(_mask_iou(cand, prev) >= iou_thresh for prev in kept_bins)
        if dup:
            continue
        kept.append(det)
        kept_bins.append(cand)
    return kept


def _resize_work(
    rgb: npt.NDArray[np.uint8], max_edge: int = 2560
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


def _predict_points_and_normals(
    rgb: npt.NDArray[np.uint8], focal_px: float, device: torch.device
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        return model.predict(rgb, focal_px, device)
    finally:
        model.unload()


def _sample_prop_tint(
    rgb: npt.NDArray[np.uint8], binary: npt.NDArray[np.bool_]
) -> tuple[float, float, float]:
    pixels = rgb[binary].astype(np.float32) / 255.0
    med = np.median(pixels, axis=0) if pixels.size else np.ones(3)
    return (
        round(float(np.clip(med[0] * 1.1, 0.5, 1.0)), 3),
        round(float(np.clip(med[1] * 1.1, 0.3, 1.0)), 3),
        round(float(np.clip(med[2] * 1.1, 0.2, 1.0)), 3),
    )


def compute_prop_placements(
    dets: list[DetectedObject],
    rgb: npt.NDArray[np.uint8],
    points_3d: npt.NDArray[np.float32],
    focal_px: float,
) -> list[PropPlacement]:
    """Filter tiny noise and estimate metric 3D placement per detection."""
    h, w = rgb.shape[:2]
    min_area = max(32, int(h * w * _MIN_PROP_AREA_RATIO))
    z_map = points_3d[..., 2]
    f_safe = max(float(focal_px), 1e-3)
    placements: list[PropPlacement] = []
    for det in dets:
        x0, y0, x1, y1 = det.bbox_xyxy
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) < _MIN_PROP_BBOX_PX or det.area_px < min_area:
            continue
        binary = det.mask >= 128
        valid_z = z_map[binary]
        valid_z = valid_z[np.isfinite(valid_z) & (valid_z > 0.5)]
        if valid_z.size < 8:
            continue
        z_med = float(np.median(valid_z))
        x_cv = (0.5 * (x0 + x1) - w * 0.5) * z_med / f_safe
        y_cv = (0.5 * (y0 + y1) - h * 0.5) * z_med / f_safe
        placements.append(
            PropPlacement(
                det=det,
                center_cv=(float(x_cv), float(y_cv), z_med),
                width_m=float(max(0.08, bw * z_med / f_safe)),
                height_m=float(max(0.08, bh * z_med / f_safe)),
                depth_m=z_med,
                aspect=float(bh) / max(float(bw), 1.0),
                tint_rgb=_sample_prop_tint(rgb, binary),
                prominence=float((det.area_px * det.score) / max(z_med, 1.0)),
            )
        )
    placements.sort(key=lambda p: p.prominence, reverse=True)
    return placements


def select_heroes(
    placements: list[PropPlacement], num_heroes: int
) -> list[PropPlacement]:
    """Select up to ``num_heroes`` sharpest foreground prop detections."""
    return placements[: max(1, min(num_heroes, len(placements)))]


def _save_prop_mask(
    hybrid_dir: Path, item_id: str, mask: npt.NDArray[np.uint8]
) -> str:
    mask_dir = hybrid_dir / "prop_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    rel = f"prop_masks/{item_id}.png"
    bin_u8 = np.asarray((mask >= 128).astype(np.uint8) * 255, dtype=np.uint8)
    Image.fromarray(bin_u8, mode="L").save(hybrid_dir / rel, format="PNG")
    return rel


def _bake_single_prediction(
    placement: PropPlacement,
    pred: Sam3DPrediction,
    ctx: _SceneWorkCtx,
    out_glb: Path,
    req: PropExtractRequest,
) -> tuple[int, Any]:
    if pred.mesh_local is None:
        return 0, None
    alpha = (placement.det.mask >= 128).astype(np.float32)
    gs_cv = transform_sam3d_to_opencv(pred)
    pose = compute_silhouette_alignment_pose(
        gs_cv, ctx.points_3d, alpha, ctx.focal_work
    )
    aligned = gs_cv if pose is None else apply_aniso_se3(gs_cv, *pose)
    sub_gs = subsample_gaussians_by_importance(aligned, 40_000)
    photo_src = PhotoBakeSource(
        rgb_full=ctx.rgb,
        alpha_full=alpha,
        focal_full_px=ctx.focal_work,
        occluder_full=np.zeros(alpha.shape, dtype=bool),
    )
    png_path = out_glb.with_name(f"{out_glb.stem}_albedo.png")
    cfg = MeshExportConfig(
        out_glb_path=out_glb,
        max_faces=req.max_mesh_faces,
        tex_size=req.mesh_tex_size,
        save_png_path=png_path,
    )
    faces, _ = bake_and_export_mesh(
        pred.mesh_local, pred, pose, sub_gs, (photo_src, cfg)
    )
    return faces, sub_gs


def build_instance_records(
    placements: list[PropPlacement],
    heroes_info: list[tuple[str, float, tuple[float, float, float]]],
    prefix: str = "lantern",
    opts: _InstanceBuildOpts | None = None,
) -> list[dict[str, object]]:
    """Map all detected placements onto the closest hero GLB asset."""
    if not heroes_info:
        return []
    cfg = opts or _InstanceBuildOpts(prefix=prefix)
    records: list[dict[str, object]] = []
    for idx, p in enumerate(placements):
        hero_rel, _, hero_sizes = min(
            heroes_info, key=lambda h: abs(h[1] - p.aspect)
        )
        cx, cy, cz = p.center_cv
        y_off = (
            -0.5 * p.height_m
            if cfg.vertical_anchor == "bottom"
            else 0.5 * p.height_m
        )
        sx = p.width_m / max(hero_sizes[0], 1e-3)
        sy = p.height_m / max(hero_sizes[1], 1e-3)
        item_id = f"{cfg.prefix}_{idx:03d}"
        sway_amp = (
            round(0.035 + 0.02 * ((idx * 37) % 10) / 10.0, 4)
            if cfg.sway_enabled
            else 0.0
        )
        mask_rel = cfg.mask_files.get(idx) if cfg.mask_files else None
        records.append(
            {
                "id": item_id,
                "label": p.det.label,
                "prompt": cfg.prompt or p.det.label,
                "prompt_slug": cfg.prompt_slug or slugify_prompt(p.det.label),
                "source": "prompt",
                "recon_mode": "instanced",
                "hero_glb": hero_rel,
                "mask_file": mask_rel,
                "position_gltf": [
                    round(cx, 4),
                    round(-cy + y_off, 4),
                    round(-cz, 4),
                ],
                "scale": [
                    round(max(0.2, min(4.0, sx)), 4),
                    round(max(0.2, min(4.0, sy)), 4),
                    round(max(0.2, min(4.0, sx)), 4),
                ],
                "rotation_y": round((idx * 0.7) % (2.0 * math.pi), 4),
                "tint_rgb": list(p.tint_rgb),
                "depth_m": round(p.depth_m, 3),
                "sway_phase": round((idx * 1.6180339) % (2.0 * math.pi), 4),
                "sway_amp": sway_amp,
                "visible": True,
                "display": "mesh",
                "cutout_applied": False,
            }
        )
    return records


def _entry_prompt_slug(entry: dict[str, Any]) -> str:
    raw = entry.get("prompt_slug") or entry.get("prompt") or entry.get("label")
    return slugify_prompt(str(raw or "prop"))


def _read_manifest_json(hybrid_dir: Path) -> dict[str, Any]:
    scene_path = hybrid_dir / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing hybrid manifest: {scene_path}")
    with scene_path.open("r", encoding="utf-8") as handle:
        raw: object = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid manifest JSON: {scene_path}")
    return raw


def _write_manifest_json(hybrid_dir: Path, manifest: dict[str, Any]) -> Path:
    scene_path = hybrid_dir / "scene.json"
    tmp = scene_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    tmp.replace(scene_path)
    return scene_path


def merge_props_into_manifest(
    hybrid_dir: Path,
    new_objects: Sequence[dict[str, object]],
    new_instances: Sequence[dict[str, object]],
    *,
    replaced_slugs: set[str],
    replace_existing: bool = False,
) -> Path:
    """Merge prompt-extracted objects/instances while preserving cars."""
    manifest = _read_manifest_json(hybrid_dir)
    kept_objs: list[dict[str, Any]] = []
    for raw_obj in manifest.get("objects", []):
        if not isinstance(raw_obj, dict):
            continue
        if raw_obj.get("source") != "prompt":
            kept_objs.append(raw_obj)
            continue
        if not replace_existing and _entry_prompt_slug(raw_obj) not in (
            replaced_slugs
        ):
            kept_objs.append(raw_obj)

    kept_inst: list[dict[str, Any]] = []
    for raw_inst in manifest.get("instances", []):
        if not isinstance(raw_inst, dict):
            continue
        if not replace_existing and _entry_prompt_slug(raw_inst) not in (
            replaced_slugs
        ):
            kept_inst.append(raw_inst)

    kept_objs.extend(new_objects)
    kept_inst.extend(new_instances)
    manifest["objects"] = kept_objs
    manifest["instances"] = kept_inst
    return _write_manifest_json(hybrid_dir, manifest)


def append_instances_to_manifest(
    hybrid_dir: Path, instances: list[dict[str, object]]
) -> Path:
    """Additively merge ``instances`` into ``hybrid/scene.json``."""
    slugs = {
        _entry_prompt_slug(item) for item in instances if isinstance(item, dict)
    }
    return merge_props_into_manifest(
        hybrid_dir, (), instances, replaced_slugs=slugs, replace_existing=False
    )


def update_manifest_visibility(
    hybrid_dir: Path, updates: dict[str, str]
) -> int:
    """Persist per-item ``mesh | splat | off`` display state in ``scene.json``."""
    manifest = _read_manifest_json(hybrid_dir)
    changed = 0
    for key in ("objects", "instances"):
        items = manifest.get(key)
        if not isinstance(items, list):
            continue
        for entry in items:
            if not isinstance(entry, dict):
                continue
            item_id = str(entry.get("id", ""))
            if item_id not in updates:
                continue
            mode = updates[item_id]
            if mode not in VALID_DISPLAY_MODES:
                continue
            entry["display"] = mode
            entry["visible"] = mode != "off"
            changed += 1
    if changed > 0:
        _write_manifest_json(hybrid_dir, manifest)
    return changed


def _unlink_removed_masks(hybrid_dir: Path, mask_rels: Sequence[str]) -> None:
    for rel in mask_rels:
        target = (hybrid_dir / rel).resolve()
        base = (hybrid_dir / "prop_masks").resolve()
        if target.is_relative_to(base) and target.is_file():
            target.unlink(missing_ok=True)


def remove_manifest_props(
    hybrid_dir: Path,
    *,
    prompt: str | None = None,
    ids: Sequence[str] = (),
) -> dict[str, object]:
    """Remove prompt-extracted items by category slug or explicit IDs."""
    target_slug = slugify_prompt(prompt) if prompt and prompt.strip() else None
    id_set = set(ids)
    manifest = _read_manifest_json(hybrid_dir)
    removed_ids: list[str] = []
    removed_slugs: set[str] = set()
    removed_masks: list[str] = []
    for key in ("objects", "instances"):
        kept: list[dict[str, Any]] = []
        for entry in manifest.get(key, []):
            if not isinstance(entry, dict):
                continue
            item_id = str(entry.get("id", ""))
            is_prompt = entry.get("source") == "prompt" or key == "instances"
            slug = _entry_prompt_slug(entry)
            match_id = item_id in id_set
            match_slug = bool(is_prompt and target_slug and slug == target_slug)
            if match_id or match_slug:
                removed_ids.append(item_id)
                removed_slugs.add(slug)
                if entry.get("mask_file"):
                    removed_masks.append(str(entry["mask_file"]))
                continue
            kept.append(entry)
        manifest[key] = kept
    _write_manifest_json(hybrid_dir, manifest)
    _unlink_removed_masks(hybrid_dir, removed_masks)
    if removed_slugs:
        fx = load_effects(hybrid_dir)
        drop_labels = {f"auto_prop:{s}" for s in removed_slugs}
        kept_lights = tuple(
            e for e in fx.lights if e.source_label not in drop_labels
        )
        if len(kept_lights) != len(fx.lights):
            save_effects(hybrid_dir, replace(fx, lights=kept_lights))
    return {
        "removed_count": len(removed_ids),
        "removed_ids": removed_ids,
        "removed_slugs": sorted(removed_slugs),
    }


def _append_prop_lights(
    hybrid_dir: Path,
    plans: Sequence[_CategoryPlan],
    replaced_slugs: set[str],
    replace_existing: bool,
) -> None:
    fx = load_effects(hybrid_dir)
    drop_labels = {f"auto_prop:{s}" for s in replaced_slugs}
    existing = [
        e
        for e in fx.lights
        if (
            not (replace_existing and e.source_label.startswith("auto_prop:"))
            and e.source_label not in drop_labels
        )
    ]
    for plan in plans:
        if not prompt_is_light_source(plan.prompt):
            continue
        src_lbl = f"auto_prop:{plan.slug}"
        for idx, p in enumerate(plan.placements):
            px, py, pz = p.center_cv
            dup = any(
                math.sqrt(
                    (px - e.position_cv[0]) ** 2
                    + (py - e.position_cv[1]) ** 2
                    + (pz - e.position_cv[2]) ** 2
                )
                < _LIGHT_DEDUP_M
                for e in existing
            )
            if dup or len(existing) >= 48:
                continue
            existing.append(
                LightEmitter(
                    id=f"{plan.slug}_{idx:02d}",
                    kind="lantern",
                    preset="lantern_flicker",
                    position_cv=(round(px, 4), round(py, 4), round(pz, 4)),
                    color_rgb=(1.0, 0.38, 0.14),
                    radius_m=round(max(0.45, p.width_m * 2.2), 3),
                    intensity=1.30,
                    amplitude=0.38,
                    speed=2.0,
                    phase=round((idx * 1.6180339) % (2.0 * math.pi), 4),
                    halo_size=3.0,
                    cone=False,
                    source_label=src_lbl,
                )
            )
    save_effects(hybrid_dir, replace(fx, lights=tuple(existing)))


def _detect_category_plans(
    rgb: npt.NDArray[np.uint8],
    points_3d: npt.NDArray[np.float32],
    focal_work: float,
    req: PropExtractRequest,
) -> list[_CategoryPlan]:
    prompts = parse_prompts(req.prompts) or DEFAULT_LANTERN_PROMPTS
    seg = Sam3ConceptSegmenter()
    raw_dets: list[DetectedObject] = []
    try:
        for prompt in prompts:
            dets = seg.predict_tiled_prompts(
                rgb,
                (prompt,),
                req.device,
                tile_size=1024,
                overlap=0.25,
                score_threshold=req.score_threshold,
            )
            raw_dets.extend(
                replace(d, label=prompt.strip().lower()) for d in dets
            )
    finally:
        seg.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    deduped = dedup_cross_prompt_detections(raw_dets)
    grouped: dict[str, list[DetectedObject]] = {}
    for det in deduped:
        grouped.setdefault(slugify_prompt(det.label), []).append(det)
    plans: list[_CategoryPlan] = []
    for prompt in prompts:
        slug = slugify_prompt(prompt)
        dets = grouped.get(slug, [])
        if not dets:
            continue
        placements = compute_prop_placements(dets, rgb, points_3d, focal_work)
        if not placements:
            continue
        if req.recon_mode == "unique":
            cap = max(1, req.max_per_prompt)
            capped = placements[:cap]
            plans.append(_CategoryPlan(prompt, slug, capped, capped))
        else:
            capped = placements[:_MAX_INSTANCES_PER_PROMPT]
            heroes = select_heroes(capped, req.num_heroes)
            plans.append(_CategoryPlan(prompt, slug, capped, heroes))
    return plans


def _run_sam3d_batch(
    plans: Sequence[_CategoryPlan],
    ctx: _SceneWorkCtx,
    req: PropExtractRequest,
) -> list[Sam3DPrediction]:
    batch_reqs: list[Sam3DObjectRequest] = []
    for plan in plans:
        for idx, target in enumerate(plan.selected_targets):
            tag = "prop" if req.recon_mode == "unique" else "hero"
            batch_reqs.append(
                Sam3DObjectRequest(
                    rgb=ctx.rgb,
                    mask=target.det.mask,
                    pointmap=ctx.points_3d,
                    focal_px=ctx.focal_work,
                    object_id=f"{tag}_{plan.slug}_{idx:03d}",
                )
            )
    model = Sam3DObjectsModel()
    try:
        return model.predict_batch(batch_reqs, req.device, decode_meshes=True)
    finally:
        model.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _finalize_unique_plan(
    plan: _CategoryPlan,
    preds: Sequence[Sam3DPrediction],
    ctx: _SceneWorkCtx,
    req: PropExtractRequest,
) -> list[dict[str, object]]:
    obj_dir = req.hybrid_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)
    sway_ok = prompt_supports_sway(plan.prompt)
    out: list[dict[str, object]] = []
    for idx, (place, pred) in enumerate(
        zip(plan.selected_targets, preds, strict=True)
    ):
        item_id = f"prop_{plan.slug}_{idx:03d}"
        out_glb = obj_dir / f"{item_id}.glb"
        faces, sub_gs = _bake_single_prediction(place, pred, ctx, out_glb, req)
        if faces <= 0 or not out_glb.is_file():
            continue
        splat_rel: str | None = None
        if sub_gs is not None:
            splat_rel = f"objects/{item_id}_splat.ply"
            save_metric_gaussians_ply(sub_gs, req.hybrid_dir / splat_rel)
        mask_rel = _save_prop_mask(req.hybrid_dir, item_id, place.det.mask)
        png_path = obj_dir / f"{item_id}_albedo.png"
        sway_amp = (
            round(0.035 + 0.02 * ((idx * 37) % 10) / 10.0, 4)
            if sway_ok
            else 0.0
        )
        out.append(
            {
                "id": item_id,
                "label": place.det.label,
                "prompt": plan.prompt,
                "prompt_slug": plan.slug,
                "source": "prompt",
                "recon_mode": "unique",
                "score": round(place.det.score, 4),
                "glb_file": f"objects/{item_id}.glb",
                "splat_file": splat_rel,
                "mask_file": mask_rel,
                "texture_file": (
                    f"objects/{item_id}_albedo.png"
                    if png_path.is_file()
                    else None
                ),
                "texture_size": req.mesh_tex_size,
                "depth_m": round(place.depth_m, 3),
                "sway_phase": round((idx * 1.6180339) % (2.0 * math.pi), 4),
                "sway_amp": sway_amp,
                "visible": True,
                "display": "mesh",
                "cutout_applied": False,
            }
        )
    return out


def _finalize_instanced_plan(
    plan: _CategoryPlan,
    preds: Sequence[Sam3DPrediction],
    ctx: _SceneWorkCtx,
    req: PropExtractRequest,
) -> list[dict[str, object]]:
    obj_dir = req.hybrid_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)
    sway_ok = prompt_supports_sway(plan.prompt)
    anchor = "top" if prompt_is_hanging_sway(plan.prompt) else "bottom"
    heroes_info: list[tuple[str, float, tuple[float, float, float]]] = []
    for hidx, (hero, pred) in enumerate(
        zip(plan.selected_targets, preds, strict=True)
    ):
        hero_name = f"hero_{plan.slug}_{hidx:02d}.glb"
        out_glb = obj_dir / hero_name
        faces, _ = _bake_single_prediction(hero, pred, ctx, out_glb, req)
        if faces <= 0 or not out_glb.is_file():
            continue
        norm_bytes, _, sizes = normalize_glb_to_pivot(
            out_glb.read_bytes(), vertical_anchor=anchor
        )
        tmp = out_glb.with_suffix(".glb.tmp")
        tmp.write_bytes(norm_bytes)
        tmp.replace(out_glb)
        heroes_info.append((f"objects/{hero_name}", hero.aspect, sizes))
    if not heroes_info:
        return []
    prefix = f"prop_{plan.slug}"
    mask_files = {
        idx: _save_prop_mask(req.hybrid_dir, f"{prefix}_{idx:03d}", p.det.mask)
        for idx, p in enumerate(plan.placements)
    }
    return build_instance_records(
        plan.placements,
        heroes_info,
        prefix=prefix,
        opts=_InstanceBuildOpts(
            prefix=prefix,
            vertical_anchor=anchor,
            prompt=plan.prompt,
            prompt_slug=plan.slug,
            sway_enabled=sway_ok,
            mask_files=mask_files,
        ),
    )


def extract_props_bundle(req: PropExtractRequest) -> PropExtractResult:
    """Run multi-prompt SAM 3 + SAM 3D extraction and merge into manifest."""
    if req.recon_mode not in VALID_RECON_MODES:
        raise ValueError(
            f"recon_mode must be one of {VALID_RECON_MODES}, "
            f"got {req.recon_mode!r}"
        )
    rgb_full, exif_focal = read_image(req.source_path)
    rgb, scale = _resize_work(rgb_full)
    focal_work = float(req.focal_px or exif_focal) * scale
    points_3d, normals = _predict_points_and_normals(
        rgb, focal_work, req.device
    )
    plans = _detect_category_plans(rgb, points_3d, focal_work, req)
    if not plans:
        return PropExtractResult((), (), 0, None)
    ctx = _SceneWorkCtx(rgb, points_3d, normals, focal_work)
    preds = _run_sam3d_batch(plans, ctx, req)
    new_objs: list[dict[str, object]] = []
    new_inst: list[dict[str, object]] = []
    offset = 0
    for plan in plans:
        count = len(plan.selected_targets)
        chunk = preds[offset : offset + count]
        offset += count
        if req.recon_mode == "unique":
            new_objs.extend(_finalize_unique_plan(plan, chunk, ctx, req))
        else:
            new_inst.extend(_finalize_instanced_plan(plan, chunk, ctx, req))
    replaced = {p.slug for p in plans}
    merge_props_into_manifest(
        req.hybrid_dir,
        new_objs,
        new_inst,
        replaced_slugs=replaced,
        replace_existing=req.replace_existing,
    )
    _append_prop_lights(req.hybrid_dir, plans, replaced, req.replace_existing)
    cutout_res: CutoutInpaintResult | None = None
    if req.cutout_inpaint and (new_objs or new_inst):
        cutout_res = apply_prop_cutout_inpaint(
            CutoutInpaintRequest(
                source_path=req.source_path,
                hybrid_dir=req.hybrid_dir,
                device=req.device,
                focal_px=req.focal_px,
                precomputed_fg=(points_3d, normals),
            )
        )
    return PropExtractResult(
        objects_added=tuple(new_objs),
        instances_added=tuple(new_inst),
        total_prompt_items=len(new_objs) + len(new_inst),
        cutout_result=cutout_res,
    )


def extract_instanced_props(req: PropExtractRequest) -> list[dict[str, object]]:
    """Backwards-compatible wrapper returning newly added prop records."""
    res = extract_props_bundle(req)
    return [*res.objects_added, *res.instances_added]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to add multi-prompt 3D props onto a hybrid scene."""
    parser = argparse.ArgumentParser(
        prog="splat_studio.scene_objects.lantern_assets",
        description="Extract multi-prompt SAM 3D props into a hybrid scene.",
    )
    parser.add_argument(
        "scene_dir", type=Path, help="Autosave/scene directory."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="red paper lantern,japanese lantern",
        help="Comma- or newline-separated SAM 3 concept prompts.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_RECON_MODES,
        default="instanced",
        help="Unique per-item 3D meshes or shared hero instances per prompt.",
    )
    parser.add_argument("--heroes", type=int, default=2)
    parser.add_argument("--max-per-prompt", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.30)
    parser.add_argument("--cutout-inpaint", action="store_true")
    parser.add_argument("--replace-existing", action="store_true")
    ns = parser.parse_args(argv)
    hybrid_dir = ns.scene_dir / "hybrid"
    sources = list(ns.scene_dir.glob("source.*"))
    if not sources or not (hybrid_dir / "scene.json").is_file():
        print(
            "Error: Missing source image or hybrid/scene.json.", file=sys.stderr
        )
        return 1
    prompts = parse_prompts(str(ns.prompt)) or DEFAULT_LANTERN_PROMPTS
    res = extract_props_bundle(
        PropExtractRequest(
            source_path=sources[0],
            hybrid_dir=hybrid_dir,
            device=device_for(),
            prompts=prompts,
            recon_mode=str(ns.mode),
            num_heroes=max(1, min(3, int(ns.heroes))),
            max_per_prompt=max(1, min(24, int(ns.max_per_prompt))),
            score_threshold=float(ns.score_threshold),
            cutout_inpaint=bool(ns.cutout_inpaint),
            replace_existing=bool(ns.replace_existing),
        )
    )
    print(
        f"Added {res.total_prompt_items} prop(s) into "
        f"{hybrid_dir / 'scene.json'}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
