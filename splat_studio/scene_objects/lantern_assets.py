"""Hero SAM 3D prop reconstruction + metric-depth 3D instancing CLI/API."""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.layered.sam3d import Sam3DObjectRequest, Sam3DObjectsModel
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
from splat_studio.scene_objects.segmenter import (
    DetectedObject,
    Sam3ConceptSegmenter,
)

DEFAULT_LANTERN_PROMPTS: tuple[str, ...] = (
    "red paper lantern",
    "japanese lantern",
)
_MIN_PROP_BBOX_PX = 14
_MIN_PROP_AREA_RATIO = 0.000015
_LIGHT_DEDUP_M = 0.6


@dataclass(frozen=True)
class PropExtractRequest:
    """Bundled inputs for ``extract_instanced_props``."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    prompts: tuple[str, ...] = DEFAULT_LANTERN_PROMPTS
    num_heroes: int = 2
    focal_px: float | None = None
    score_threshold: float = 0.30
    mesh_tex_size: int = 2048
    max_mesh_faces: int = 24_000
    seed: int = 42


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


def _pad4(data: bytes, fill: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def normalize_glb_to_top_pivot(
    raw: bytes,
) -> tuple[bytes, tuple[float, float, float], tuple[float, float, float]]:
    """Center a GLB mesh at X/Z=0 and top Y=0 for pendulum wind sway.

    Returns ``(new_glb_bytes, pivot_gltf, bbox_size_xyz)``.
    """
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError("Invalid GLB magic header.")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing GLB JSON chunk.")
    j_start = 20
    gltf = json.loads(raw[j_start : j_start + json_len].decode("utf-8"))
    b_off = j_start + json_len
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    if b_type != 0x004E4942:
        raise ValueError("Missing GLB BIN chunk.")
    bin_data = bytearray(raw[b_off + 8 : b_off + 8 + b_len])
    slices: list[npt.NDArray[np.float32]] = []
    accs: list[dict[str, object]] = []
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
    if not slices:
        return raw, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    all_pts = np.concatenate(slices, axis=0)
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    pivot = np.array(
        [
            0.5 * (mins[0] + maxs[0]),
            float(maxs[1]),  # top hook / hanging point in glTF Y-up
            0.5 * (mins[2] + maxs[2]),
        ],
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


def _predict_points(
    rgb: npt.NDArray[np.uint8], focal_px: float, device: torch.device
) -> npt.NDArray[np.float32]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        pts, _ = model.predict(rgb, focal_px, device)
        return pts
    finally:
        model.unload()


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
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        f_safe = max(float(focal_px), 1e-3)
        x_cv = (cx - w * 0.5) * z_med / f_safe
        y_cv = (cy - h * 0.5) * z_med / f_safe
        w_m = max(0.08, bw * z_med / f_safe)
        h_m = max(0.08, bh * z_med / f_safe)
        pixels = rgb[binary].astype(np.float32) / 255.0
        med_rgb = np.median(pixels, axis=0) if pixels.size else np.ones(3)
        tint = (
            round(float(np.clip(med_rgb[0] * 1.1, 0.5, 1.0)), 3),
            round(float(np.clip(med_rgb[1] * 1.1, 0.3, 1.0)), 3),
            round(float(np.clip(med_rgb[2] * 1.1, 0.2, 1.0)), 3),
        )
        prom = (det.area_px * det.score) / max(z_med, 1.0)
        placements.append(
            PropPlacement(
                det=det,
                center_cv=(float(x_cv), float(y_cv), float(z_med)),
                width_m=float(w_m),
                height_m=float(h_m),
                depth_m=float(z_med),
                aspect=float(bh) / max(float(bw), 1.0),
                tint_rgb=tint,
                prominence=float(prom),
            )
        )
    placements.sort(key=lambda p: p.prominence, reverse=True)
    return placements


def select_heroes(
    placements: list[PropPlacement], num_heroes: int
) -> list[PropPlacement]:
    """Select up to ``num_heroes`` sharpest foreground prop detections."""
    return placements[: max(1, min(num_heroes, len(placements)))]


def _reconstruct_heroes(
    heroes: list[PropPlacement],
    ctx: tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32], float],
    req: PropExtractRequest,
) -> list[tuple[str, float, tuple[float, float, float]]]:
    rgb, points_3d, focal_work = ctx
    obj_dir = req.hybrid_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)
    model = Sam3DObjectsModel()
    reqs = [
        Sam3DObjectRequest(
            rgb=rgb,
            mask=h.det.mask,
            pointmap=points_3d,
            focal_px=focal_work,
            object_id=f"hero_lantern_{idx:02d}",
        )
        for idx, h in enumerate(heroes)
    ]
    results: list[tuple[str, float, tuple[float, float, float]]] = []
    try:
        preds = model.predict_batch(reqs, req.device, decode_meshes=True)
    finally:
        model.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for idx, (hero, pred) in enumerate(zip(heroes, preds, strict=True)):
        if pred.mesh_local is None:
            continue
        alpha = (hero.det.mask >= 128).astype(np.float32)
        gs_cv = transform_sam3d_to_opencv(pred)
        pose = compute_silhouette_alignment_pose(
            gs_cv,
            points_3d,
            alpha,
            focal_work,
        )
        aligned = gs_cv if pose is None else apply_aniso_se3(gs_cv, *pose)
        sub_gs = subsample_gaussians_by_importance(aligned, 40_000)
        hero_name = f"hero_lantern_{idx:02d}.glb"
        out_glb = obj_dir / hero_name
        photo_src = PhotoBakeSource(
            rgb_full=rgb,
            alpha_full=alpha,
            focal_full_px=focal_work,
            occluder_full=np.zeros(alpha.shape, dtype=bool),
        )
        cfg = MeshExportConfig(
            out_glb_path=out_glb,
            max_faces=req.max_mesh_faces,
            tex_size=req.mesh_tex_size,
            save_png_path=obj_dir / f"hero_lantern_{idx:02d}_albedo.png",
        )
        faces, _ = bake_and_export_mesh(
            pred.mesh_local, pred, pose, sub_gs, (photo_src, cfg)
        )
        if faces <= 0 or not out_glb.is_file():
            continue
        norm_bytes, _, sizes = normalize_glb_to_top_pivot(out_glb.read_bytes())
        tmp = out_glb.with_suffix(".glb.tmp")
        tmp.write_bytes(norm_bytes)
        tmp.replace(out_glb)
        results.append((f"objects/{hero_name}", hero.aspect, sizes))
    return results


def build_instance_records(
    placements: list[PropPlacement],
    heroes_info: list[tuple[str, float, tuple[float, float, float]]],
    prefix: str = "lantern",
) -> list[dict[str, object]]:
    """Map all detected placements onto the closest hero GLB asset."""
    if not heroes_info:
        return []
    records: list[dict[str, object]] = []
    for idx, p in enumerate(placements):
        hero_rel, _, hero_sizes = min(
            heroes_info, key=lambda h: abs(h[1] - p.aspect)
        )
        cx, cy, cz = p.center_cv
        # Anchor top of lantern in glTF Y-up space: y_top = -cy + height/2
        pos_gltf = [
            round(cx, 4),
            round(-cy + 0.5 * p.height_m, 4),
            round(-cz, 4),
        ]
        sx = p.width_m / max(hero_sizes[0], 1e-3)
        sy = p.height_m / max(hero_sizes[1], 1e-3)
        sz = sx
        records.append(
            {
                "id": f"{prefix}_{idx:03d}",
                "label": p.det.label,
                "hero_glb": hero_rel,
                "position_gltf": pos_gltf,
                "scale": [
                    round(max(0.2, min(4.0, sx)), 4),
                    round(max(0.2, min(4.0, sy)), 4),
                    round(max(0.2, min(4.0, sz)), 4),
                ],
                "rotation_y": round((idx * 0.7) % (2.0 * math.pi), 4),
                "tint_rgb": list(p.tint_rgb),
                "depth_m": round(p.depth_m, 3),
                "sway_phase": round((idx * 1.6180339) % (2.0 * math.pi), 4),
                "sway_amp": round(0.035 + 0.02 * ((idx * 37) % 10) / 10.0, 4),
                "visible": True,
            }
        )
    return records


def append_instances_to_manifest(
    hybrid_dir: Path, instances: list[dict[str, object]]
) -> Path:
    """Append ``instances`` into ``hybrid/scene.json`` preserving objects."""
    scene_path = hybrid_dir / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing hybrid manifest: {scene_path}")
    manifest = json.loads(scene_path.read_text(encoding="utf-8"))
    manifest["instances"] = instances
    tmp = scene_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(scene_path)
    return scene_path


def _append_lantern_lights(
    hybrid_dir: Path, placements: list[PropPlacement]
) -> None:
    fx = load_effects(hybrid_dir)
    existing = list(fx.lights)
    for idx, p in enumerate(placements):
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
                id=f"lantern_inst_{idx:02d}",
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
                source_label="auto:lantern",
            )
        )
    save_effects(hybrid_dir, replace(fx, lights=tuple(existing)))


def extract_instanced_props(req: PropExtractRequest) -> list[dict[str, object]]:
    """Run tiled SAM 3 + SAM 3D hero baking + 3D instancing for props."""
    rgb_full, exif_focal = read_image(req.source_path)
    rgb, scale = _resize_work(rgb_full)
    focal_work = float(req.focal_px or exif_focal) * scale
    seg = Sam3ConceptSegmenter()
    try:
        dets = seg.predict_tiled_prompts(
            rgb,
            req.prompts,
            req.device,
            tile_size=1024,
            overlap=0.25,
            score_threshold=req.score_threshold,
        )
    finally:
        seg.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not dets:
        return []
    points_3d = _predict_points(rgb, focal_work, req.device)
    placements = compute_prop_placements(dets, rgb, points_3d, focal_work)
    if not placements:
        return []
    heroes = select_heroes(placements, req.num_heroes)
    heroes_info = _reconstruct_heroes(heroes, (rgb, points_3d, focal_work), req)
    if not heroes_info:
        return []
    instances = build_instance_records(placements, heroes_info)
    append_instances_to_manifest(req.hybrid_dir, instances)
    _append_lantern_lights(req.hybrid_dir, placements)
    return instances


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to add hero + instanced 3D props onto a hybrid scene."""
    parser = argparse.ArgumentParser(
        prog="splat_studio.scene_objects.lantern_assets",
        description="Extract hero SAM 3D prop GLBs and instanced placements.",
    )
    parser.add_argument(
        "scene_dir", type=Path, help="Autosave/scene directory."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="red paper lantern,japanese lantern",
        help="Comma-separated SAM 3 concept prompts.",
    )
    parser.add_argument("--heroes", type=int, default=2)
    parser.add_argument("--score-threshold", type=float, default=0.30)
    ns = parser.parse_args(argv)
    hybrid_dir = ns.scene_dir / "hybrid"
    sources = list(ns.scene_dir.glob("source.*"))
    if not sources or not (hybrid_dir / "scene.json").is_file():
        print(
            "Error: Missing source image or hybrid/scene.json.", file=sys.stderr
        )
        return 1
    prompts = tuple(p.strip() for p in str(ns.prompt).split(",") if p.strip())
    dev = device_for()
    items = extract_instanced_props(
        PropExtractRequest(
            source_path=sources[0],
            hybrid_dir=hybrid_dir,
            device=dev,
            prompts=prompts or DEFAULT_LANTERN_PROMPTS,
            num_heroes=max(1, min(3, int(ns.heroes))),
            score_threshold=float(ns.score_threshold),
        )
    )
    print(f"Instanced {len(items)} prop(s) into {hybrid_dir / 'scene.json'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
