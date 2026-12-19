"""CLI entrypoint for multi-object SAM 3D scene extraction."""

from __future__ import annotations

import argparse
import gc
import math
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.layered.sam3d import (
    Sam3DAuthError,
    Sam3DObjectRequest,
    Sam3DObjectsModel,
    Sam3DPrediction,
)
from splat_studio.layered.subject360_adapt import (
    _apply_aniso_se3,
    compute_silhouette_alignment_pose,
    densify_and_retexture_front_gaussians,
    subsample_gaussians_by_importance,
)
from splat_studio.layered.subject360_fuse import transform_sam3d_to_opencv
from splat_studio.model import device_for, read_image
from splat_studio.scene_objects.bundle import (
    BUNDLE_SCHEMA_VERSION,
    ObjectBundleEntry,
    SceneObjectsManifest,
    save_mask_png,
    save_object_splats,
    save_preview_masks,
    write_bundle_manifest,
)
from splat_studio.scene_objects.mesh_bake import PhotoBakeSource
from splat_studio.scene_objects.mesh_export import (
    LongitudinalStretch,
    MeshExportConfig,
    apply_stretch_to_gaussians,
    bake_and_export_mesh,
    compute_front_anchored_stretch,
)
from splat_studio.scene_objects.segmenter import (
    CLASS_PRESETS,
    DEFAULT_VEHICLE_CLASSES,
    DetectedObject,
    Mask2FormerSegmenter,
    SegmentConfig,
    classes_for_preset,
    filter_and_order_objects,
    load_custom_masks,
)


@dataclass(frozen=True)
class ExtractorConfig:
    """Bundled CLI configuration for multi-object scene extraction."""

    output_dir: Path
    masks_only: bool = False
    masks_dir: Path | None = None
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    splats_per_object: int = 60_000
    ss_steps: int | None = None
    slat_steps: int | None = None
    focal_mm: float | None = None
    moge_version: int = 3
    max_edge: int = 1600
    seed: int = 42
    tiled: bool = False
    tile_size: int = 1024
    tile_overlap: float = 0.25
    export_meshes: bool = False
    max_mesh_faces: int = 50_000
    mesh_tex_size: int = 2048
    save_texture_png: bool = True
    apply_class_length_priors: bool = True


def _add_io_and_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input_image", type=Path, help="Input scene photo.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for objects bundle.",
    )
    parser.add_argument(
        "--masks-only",
        action="store_true",
        help="Export masks and preview_masks.png without running SAM 3D.",
    )
    parser.add_argument(
        "--masks-dir",
        type=Path,
        default=None,
        help="Optional directory of curated binary PNG masks.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=",".join(DEFAULT_VEHICLE_CLASSES),
        help="Comma-separated COCO class names to segment.",
    )
    parser.add_argument(
        "--class-preset",
        type=str,
        choices=tuple(CLASS_PRESETS.keys()),
        default=None,
        help="Preset class list: vehicles, street (+people/lights), or all.",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=None,
        help="Max objects to reconstruct (default: 8, or 12 when --tiled).",
    )
    parser.add_argument(
        "--max-occlusion-ratio",
        type=float,
        default=0.35,
        help="Skip vehicle slivers hidden past this ratio (default: 0.35).",
    )
    parser.add_argument(
        "--keep-partial-objects",
        action="store_true",
        help="Keep heavily occluded partial vehicle slivers.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.55,
        help="Minimum instance detector confidence (default: 0.55).",
    )
    parser.add_argument(
        "--min-bbox-px",
        type=int,
        default=48,
        help="Minimum long-side object bbox in working px (default: 48).",
    )


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--splats-per-object",
        type=int,
        default=60_000,
        help="Maximum splats retained per reconstructed object.",
    )
    parser.add_argument("--ss-steps", type=int, default=None)
    parser.add_argument("--slat-steps", type=int, default=None)
    parser.add_argument("--focal-mm", type=float, default=None)
    parser.add_argument("--moge-version", type=int, choices=(2, 3), default=3)
    parser.add_argument("--max-edge", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="Run global + overlapping tiled Mask2Former instance detection.",
    )
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument(
        "--export-meshes",
        action="store_true",
        help="Decode FlexiCubes .glb meshes with UV-mapped PNG textures.",
    )
    parser.add_argument(
        "--max-mesh-faces",
        type=int,
        default=50_000,
        help="Target decimated face count per exported mesh (default: 50000).",
    )
    parser.add_argument(
        "--mesh-tex-size",
        type=int,
        choices=(512, 1024, 2048, 4096),
        default=2048,
        help="UV PNG albedo atlas resolution (default: 2048).",
    )
    parser.add_argument(
        "--no-save-texture-png",
        action="store_true",
        help="Embed PNG inside .glb only without saving *_albedo.png.",
    )
    parser.add_argument(
        "--no-class-length-priors",
        action="store_true",
        help="Disable front-anchored bus/truck/car length priors.",
    )


def _parse_classes(raw: str) -> tuple[str, ...]:
    items = tuple(tok.strip().lower() for tok in raw.split(",") if tok.strip())
    return items or DEFAULT_VEHICLE_CLASSES


def _parse_args(argv: list[str] | None) -> tuple[Path, ExtractorConfig]:
    parser = argparse.ArgumentParser(
        prog="splat_studio.scene_objects",
        description=(
            "Segment vehicles/assets in a photo and reconstruct 3D Gaussian "
            "objects with stage-batched SAM 3D Objects."
        ),
    )
    _add_io_and_filter_args(parser)
    _add_model_args(parser)
    ns = parser.parse_args(argv)
    tiled = bool(ns.tiled)
    max_objects = (
        int(ns.max_objects)
        if ns.max_objects is not None
        else (12 if tiled else 8)
    )
    if max_objects < 1:
        parser.error("--max-objects must be >= 1.")
    if ns.splats_per_object < 1:
        parser.error("--splats-per-object must be >= 1.")
    classes = (
        classes_for_preset(str(ns.class_preset))
        if ns.class_preset
        else _parse_classes(ns.classes)
    )
    seg = SegmentConfig(
        classes=classes,
        min_score=float(ns.min_score),
        min_bbox_px=int(ns.min_bbox_px),
        max_objects=max_objects,
        max_occlusion_ratio=float(ns.max_occlusion_ratio),
        skip_partial_slivers=not bool(ns.keep_partial_objects),
    )
    max_edge = (
        int(ns.max_edge)
        if ns.max_edge is not None
        else (2560 if tiled else 1600)
    )
    cfg = ExtractorConfig(
        output_dir=ns.output_dir,
        masks_only=bool(ns.masks_only),
        masks_dir=ns.masks_dir,
        segment=seg,
        splats_per_object=int(ns.splats_per_object),
        ss_steps=ns.ss_steps,
        slat_steps=ns.slat_steps,
        focal_mm=ns.focal_mm,
        moge_version=int(ns.moge_version),
        max_edge=max_edge,
        seed=int(ns.seed),
        tiled=tiled,
        tile_size=int(ns.tile_size),
        tile_overlap=float(ns.tile_overlap),
        export_meshes=bool(ns.export_meshes),
        max_mesh_faces=int(ns.max_mesh_faces),
        mesh_tex_size=int(ns.mesh_tex_size),
        save_texture_png=not bool(ns.no_save_texture_png),
        apply_class_length_priors=not bool(ns.no_class_length_priors),
    )
    return ns.input_image, cfg


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class _SceneContext:
    """Working image, MoGe points, native full photo, and extraction cfg."""

    rgb: npt.NDArray[np.uint8]
    points_3d: npt.NDArray[np.float32]
    focal_px: float
    cfg: ExtractorConfig
    rgb_full: npt.NDArray[np.uint8]
    focal_full_px: float


def _prepare_working_image(
    input_path: Path, max_edge: int, focal_mm: float | None
) -> tuple[npt.NDArray[np.uint8], float, npt.NDArray[np.uint8], float]:
    rgb_full, focal_full_px = read_image(input_path)
    height, width = rgb_full.shape[:2]
    if focal_mm is not None and math.isfinite(focal_mm) and focal_mm > 0.0:
        focal_full_px = (
            focal_mm * math.hypot(width, height) / math.hypot(36, 24)
        )
    rgb = rgb_full
    focal_px = float(focal_full_px)
    long_edge = max(height, width)
    if max_edge > 0 and long_edge > max_edge:
        scale = max_edge / float(long_edge)
        new_w = max(8, (round(width * scale) // 2) * 2)
        new_h = max(8, (round(height * scale) // 2) * 2)
        rgb = np.asarray(
            cv2.resize(rgb_full, (new_w, new_h), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
        focal_px *= new_w / float(width)
    return rgb, float(focal_px), rgb_full, float(focal_full_px)


def _detect_raw_objects(
    rgb: npt.NDArray[np.uint8],
    cfg: ExtractorConfig,
    device: torch.device,
) -> tuple[list[DetectedObject], list[DetectedObject]]:
    if cfg.masks_dir is not None:
        return load_custom_masks(cfg.masks_dir, rgb.shape[:2]), []
    want_person_occ = (
        cfg.segment.include_person_occluders
        and "person" not in cfg.segment.classes
        and "*" not in cfg.segment.classes
    )
    query_cfg = (
        SegmentConfig(
            classes=(*cfg.segment.classes, "person"),
            min_score=cfg.segment.min_score,
            min_bbox_px=cfg.segment.min_bbox_px,
            max_objects=cfg.segment.max_objects,
            min_area_ratio=cfg.segment.min_area_ratio,
        )
        if want_person_occ
        else cfg.segment
    )
    seg = Mask2FormerSegmenter()
    try:
        if cfg.tiled and max(rgb.shape[:2]) > cfg.tile_size:
            raw = seg.predict_tiled(
                rgb,
                query_cfg,
                device,
                tile_size=cfg.tile_size,
                overlap=cfg.tile_overlap,
            )
        else:
            raw = seg.predict(rgb, query_cfg, device)
    finally:
        seg.unload()
    if not want_person_occ:
        return raw, []
    targets = [d for d in raw if d.label.lower() != "person"]
    persons = [d for d in raw if d.label.lower() == "person"]
    return targets, persons


def _predict_pointmap(
    rgb: npt.NDArray[np.uint8],
    focal_px: float,
    moge_version: int,
    device: torch.device,
) -> npt.NDArray[np.float32]:
    model = ForegroundGeometryModel(moge_version=moge_version)
    try:
        pts, _ = model.predict(rgb, focal_px, device)
        return pts
    finally:
        model.unload()


def _cap_front_back_budget(
    front_cam: Gaussians3D,
    back_cam: Gaussians3D,
    budget: int,
) -> tuple[Gaussians3D, Gaussians3D]:
    n_front = int(front_cam.mean_vectors.shape[1])
    n_back = int(back_cam.mean_vectors.shape[1])
    if n_front + n_back <= budget:
        return front_cam, back_cam
    min_back = min(n_back, round(budget * 0.4))
    front_cap = max(0, budget - min_back)
    front_out = subsample_gaussians_by_importance(front_cam, front_cap)
    back_cap = max(0, budget - int(front_out.mean_vectors.shape[1]))
    back_out = subsample_gaussians_by_importance(back_cam, back_cap)
    return front_out, back_out


def _build_mask_only_entries(
    objects: Sequence[DetectedObject],
) -> tuple[ObjectBundleEntry, ...]:
    entries: list[ObjectBundleEntry] = []
    for idx, obj in enumerate(objects):
        occ_ids = tuple(prev.object_id for prev in objects[:idx])
        entries.append(
            ObjectBundleEntry(
                id=obj.object_id,
                label=obj.label,
                score=obj.score,
                mask_file=f"masks/{obj.object_id}.png",
                splat_file=None,
                median_depth_m=obj.median_depth_m,
                bbox_xyxy=obj.bbox_xyxy,
                splat_count=0,
                front_splat_count=0,
                occluder_ids=occ_ids,
            )
        )
    return tuple(entries)


def _build_full_photo_source(
    scene_ctx: _SceneContext,
    alpha: npt.NDArray[np.float32],
    occ_mask: npt.NDArray[np.bool_],
) -> PhotoBakeSource:
    fh, fw = scene_ctx.rgb_full.shape[:2]
    if alpha.shape[:2] == (fh, fw):
        return PhotoBakeSource(
            rgb_full=scene_ctx.rgb_full,
            alpha_full=alpha,
            focal_full_px=scene_ctx.focal_full_px,
            occluder_full=occ_mask,
        )
    alpha_full = np.asarray(
        cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    occ_u8 = occ_mask.astype(np.uint8)
    occ_full = cv2.resize(occ_u8, (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
    return PhotoBakeSource(
        rgb_full=scene_ctx.rgb_full,
        alpha_full=alpha_full,
        focal_full_px=scene_ctx.focal_full_px,
        occluder_full=occ_full,
    )


def _export_optional_glb(
    obj: DetectedObject,
    pred: Sam3DPrediction,
    pose: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
    aligned_gs: Gaussians3D,
    bake_args: tuple[
        _SceneContext,
        npt.NDArray[np.float32],
        npt.NDArray[np.bool_],
        LongitudinalStretch | None,
    ],
) -> tuple[str | None, int, str | None, int]:
    scene_ctx, alpha, occ_mask, stretch = bake_args
    cfg = scene_ctx.cfg
    if not cfg.export_meshes or pred.mesh_local is None:
        return None, 0, None, 0
    mesh_rel = f"objects/{obj.object_id}.glb"
    tex_rel = (
        f"objects/{obj.object_id}_albedo.png" if cfg.save_texture_png else None
    )
    png_path = cfg.output_dir / tex_rel if tex_rel is not None else None
    photo_src = _build_full_photo_source(scene_ctx, alpha, occ_mask)
    export_cfg = MeshExportConfig(
        out_glb_path=cfg.output_dir / mesh_rel,
        max_faces=cfg.max_mesh_faces,
        tex_size=cfg.mesh_tex_size,
        save_png_path=png_path,
        unlit=True,
        stretch=stretch,
    )
    face_count, tex_size = bake_and_export_mesh(
        pred.mesh_local, pred, pose, aligned_gs, (photo_src, export_cfg)
    )
    if face_count <= 0:
        return None, 0, None, 0
    return mesh_rel, face_count, tex_rel, tex_size


def _save_reconstructed_object(
    obj: DetectedObject,
    pred: Sam3DPrediction,
    occ_mask: npt.NDArray[np.bool_],
    scene_ctx: _SceneContext,
    occ_ids: tuple[str, ...],
) -> ObjectBundleEntry:
    rgb, points_3d, focal_px, cfg = (
        scene_ctx.rgb,
        scene_ctx.points_3d,
        scene_ctx.focal_px,
        scene_ctx.cfg,
    )
    alpha = (obj.mask >= 128).astype(np.float32)
    sam3d_cam = transform_sam3d_to_opencv(pred)
    pose = compute_silhouette_alignment_pose(
        sam3d_cam, points_3d, alpha, focal_px, occluder_mask=occ_mask
    )
    aligned = sam3d_cam if pose is None else _apply_aniso_se3(sam3d_cam, *pose)
    stretch = (
        compute_front_anchored_stretch(
            aligned.mean_vectors[0].detach().cpu().numpy().astype(np.float32),
            obj.label,
        )
        if cfg.apply_class_length_priors
        else None
    )
    if stretch is not None:
        aligned = apply_stretch_to_gaussians(aligned, stretch)
    front_raw, back_raw = densify_and_retexture_front_gaussians(
        aligned,
        rgb,
        alpha,
        focal_px,
        cfg.splats_per_object,
        occluder_mask=occ_mask,
    )
    front_c, back_c = _cap_front_back_budget(
        front_raw, back_raw, cfg.splats_per_object
    )
    splat_rel = f"objects/{obj.object_id}.pt"
    total_n, front_n = save_object_splats(
        cfg.output_dir / splat_rel, front_c, back_c
    )
    mesh_rel, face_count, tex_rel, tex_size = _export_optional_glb(
        obj, pred, pose, aligned, (scene_ctx, alpha, occ_mask, stretch)
    )
    return ObjectBundleEntry(
        id=obj.object_id,
        label=obj.label,
        score=obj.score,
        mask_file=f"masks/{obj.object_id}.png",
        splat_file=splat_rel,
        median_depth_m=obj.median_depth_m,
        bbox_xyxy=obj.bbox_xyxy,
        splat_count=total_n,
        front_splat_count=front_n,
        occluder_ids=occ_ids,
        mesh_file=mesh_rel,
        mesh_face_count=face_count,
        texture_file=tex_rel,
        texture_size=tex_size,
    )


def _reconstruct_objects_batch(
    ordered: Sequence[DetectedObject],
    occluders: Sequence[npt.NDArray[np.bool_]],
    scene_ctx: _SceneContext,
    device: torch.device,
) -> tuple[ObjectBundleEntry, ...]:
    rgb, points_3d, focal_px, cfg = (
        scene_ctx.rgb,
        scene_ctx.points_3d,
        scene_ctx.focal_px,
        scene_ctx.cfg,
    )
    requests = [
        Sam3DObjectRequest(
            rgb=rgb,
            mask=obj.mask,
            pointmap=points_3d,
            focal_px=focal_px,
            object_id=obj.object_id,
        )
        for obj in ordered
    ]
    model = Sam3DObjectsModel(
        ss_steps=cfg.ss_steps,
        slat_steps=cfg.slat_steps,
        include_mesh=cfg.export_meshes,
    )
    try:
        preds = model.predict_batch(
            requests, device, decode_meshes=cfg.export_meshes
        )
    finally:
        model.unload()
        _clear_cuda()
    entries: list[ObjectBundleEntry] = []
    for idx, (obj, pred, occ_mask) in enumerate(
        zip(ordered, preds, occluders, strict=True)
    ):
        occ_ids = tuple(prev.object_id for prev in ordered[:idx])
        entries.append(
            _save_reconstructed_object(obj, pred, occ_mask, scene_ctx, occ_ids)
        )
    return tuple(entries)


def run_extraction(
    input_path: Path, cfg: ExtractorConfig
) -> SceneObjectsManifest:
    """Run segmentation, MoGe geometry, and stage-batched SAM 3D extraction."""
    t0 = time.perf_counter()
    _set_seeds(cfg.seed)
    device = device_for()
    rgb, focal_px, rgb_full, focal_full_px = _prepare_working_image(
        input_path, cfg.max_edge, cfg.focal_mm
    )
    raw, person_occs = _detect_raw_objects(rgb, cfg, device)
    _clear_cuda()
    points_3d = _predict_pointmap(rgb, focal_px, cfg.moge_version, device)
    _clear_cuda()
    ordered, occluders = filter_and_order_objects(
        raw, points_3d, cfg.segment, extra_occluders=person_occs
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for obj in ordered:
        save_mask_png(
            obj.mask, cfg.output_dir / "masks" / f"{obj.object_id}.png"
        )
    save_preview_masks(rgb, ordered, cfg.output_dir / "preview_masks.png")
    if cfg.masks_only or not ordered:
        entries = _build_mask_only_entries(ordered)
    else:
        scene_ctx = _SceneContext(
            rgb=rgb,
            points_3d=points_3d,
            focal_px=focal_px,
            cfg=cfg,
            rgb_full=rgb_full,
            focal_full_px=focal_full_px,
        )
        entries = _reconstruct_objects_batch(
            ordered, occluders, scene_ctx, device
        )
    manifest = SceneObjectsManifest(
        schema_version=BUNDLE_SCHEMA_VERSION,
        image_hw=(int(rgb.shape[0]), int(rgb.shape[1])),
        focal_px=focal_px,
        moge_version=cfg.moge_version,
        objects=entries,
    )
    write_bundle_manifest(cfg.output_dir, manifest)
    total_splats = sum(e.splat_count for e in entries)
    elapsed = time.perf_counter() - t0
    print(
        f"[scene-objects] Exported {len(entries)} objects "
        f"({total_splats} splats) to {cfg.output_dir} in {elapsed:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m splat_studio.scene_objects``."""
    input_path, cfg = _parse_args(argv)
    if not input_path.is_file():
        print(f"Error: Input image not found: {input_path}", file=sys.stderr)
        return 1
    try:
        run_extraction(input_path, cfg)
    except (Sam3DAuthError, OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = ["ExtractorConfig", "main", "run_extraction"]
