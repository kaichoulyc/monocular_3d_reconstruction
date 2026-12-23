"""Command-line interface and sequential 5-stage pipeline orchestrator."""

from __future__ import annotations

import argparse
import gc
import math
import random
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from gs_refine.cameras import compute_pivot_depth, generate_orbit_poses
from gs_refine.config import (
    DEFAULT_LAMA_CHECKPOINT,
    GaussianParams,
    GeometryData,
    NovelRender,
    RefineConfig,
    StageMetrics,
)
from gs_refine.difix import DifixRefiner
from gs_refine.export import (
    encode_turntable_stream,
    export_preview_artifacts,
    save_full_sh_ply,
)
from gs_refine.geom import (
    MogeGeometryModel,
    prepare_objects_bg_geometry,
    prepare_scene_geometry,
)
from gs_refine.image_io import load_and_prepare_image
from gs_refine.init import (
    build_sky_gaussians,
    concatenate_gaussians,
    initialize_gaussians,
)
from gs_refine.losses import ssim_loss
from gs_refine.objects import (
    HybridExportRequest,
    LoadedObjectsBundle,
    export_hybrid_scene_bundle,
    load_objects_gaussians,
    load_objects_masks,
    run_auto_objects_extractor,
)
from gs_refine.optimize import (
    DistillRoundRequest,
    RasterizeRequest,
    RenderViewsRequest,
    TiledRenderRequest,
    gsplat_rasterize,
    iter_novel_renders,
    render_novel_views,
    render_tiled_frame,
    run_distillation_round,
    run_warm_fit,
)
from gs_refine.seeding import SeedHoleRequest, seed_hole_gaussians
from gs_refine.tiling import (
    ParallaxContext,
    compute_tile_grid,
    refine_tiled_with_difix,
)


@dataclass(frozen=True)
class _MetricsInput:
    """Bundled inputs for building the final JSON-serializable summary."""

    input_path: Path
    output_ply: Path
    config: RefineConfig
    geom: GeometryData
    splat_count: int
    pivot_depth: float
    warm_psnr: float
    source_psnr: float
    source_ssim: float | None
    seeded_total: int
    stage_metrics: list[StageMetrics]
    total_elapsed_s: float
    objects_count: int = 0
    object_splats: int = 0
    objects_dir: Path | None = None
    hybrid_dir: Path | None = None
    street_splats: int = 0


@dataclass(frozen=True)
class _Stage4Ctx:
    """Bundled inputs for Stage 4 progressive Difix refinement."""

    geom: GeometryData
    pivot_depth: float
    config: RefineConfig
    stage_metrics: list[StageMetrics]
    protected_mask: torch.Tensor | None = None


def _add_io_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "input_image", type=Path, help="Input photo (JPEG, PNG, or WebP)."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .ply path (default: <input_stem>_3dgs.ply).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory for diagnostic renders, metrics, and MP4.",
    )
    parser.add_argument(
        "--lama-checkpoint",
        type=Path,
        default=DEFAULT_LAMA_CHECKPOINT,
        help="Path to TorchScript big-lama.pt checkpoint.",
    )
    parser.add_argument(
        "--focal-mm",
        type=float,
        default=None,
        help="Optional 35mm-equivalent focal length override in mm.",
    )


def _add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-difix",
        action="store_true",
        help="Skip Stage 4 nvidia/difix_ref refinement (defaults SH to 0).",
    )
    parser.add_argument(
        "--no-border-outpaint",
        action="store_true",
        help="Disable Stage 1 LaMa border outpainting.",
    )
    parser.add_argument(
        "--no-sky-fill",
        action="store_true",
        help="Disable Stage 1 MoGe sky-mask far-sphere sky synthesis.",
    )
    parser.add_argument(
        "--layered",
        action="store_true",
        help="Enable BiRefNet layered background inpainting in Stage 1.",
    )
    parser.add_argument(
        "--objects-dir",
        type=Path,
        default=None,
        help="Path to a splat_studio.scene_objects bundle directory.",
    )
    parser.add_argument(
        "--auto-objects",
        action="store_true",
        help="Automatically run splat_studio.scene_objects before Stage 1.",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=None,
        help="Max objects for --auto-objects (default: 8, or 12 if --tiled).",
    )
    parser.add_argument(
        "--object-classes",
        type=str,
        default="car,bus,truck,motorcycle,bicycle",
        help="Comma-separated COCO classes for --auto-objects.",
    )
    parser.add_argument(
        "--class-preset",
        type=str,
        choices=("vehicles", "street", "all"),
        default=None,
        help="Class preset for --auto-objects (overrides --object-classes).",
    )
    parser.add_argument(
        "--objects-compose-after",
        action="store_true",
        help="Composite SAM 3D objects right before export instead of jointly.",
    )
    parser.add_argument(
        "--hybrid-dir",
        type=Path,
        default=None,
        help=(
            "Export a hybrid Mesh+3DGS bundle (street_3dgs.ply, objects/*.glb,"
            " scene.json) alongside the fused splat-only .ply."
        ),
    )
    parser.add_argument(
        "--mesh-tex-size",
        type=int,
        choices=(512, 1024, 2048, 4096),
        default=2048,
        help="UV PNG albedo atlas size for hybrid meshes (default: 2048).",
    )
    parser.add_argument(
        "--max-mesh-faces",
        type=int,
        default=50_000,
        help="Target decimated face count for hybrid meshes (default: 50000).",
    )
    parser.add_argument(
        "--tiled",
        action="store_true",
        help=(
            "Enable full-frame MoGe geometry + tiled gsplat crop optimization"
            " + parallax-matched tiled Difix novel-view refinement."
        ),
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=1024,
        help="Tile window edge in px (multiple of 8, >= 256, default: 1024).",
    )
    parser.add_argument(
        "--tile-overlap",
        type=float,
        default=0.25,
        help="Fractional overlap between adjacent tiles in [0.1, 0.5].",
    )
    parser.add_argument(
        "--moge-version",
        type=int,
        choices=(2, 3),
        default=3,
        help="MoGe geometry model version (default: 3, or 2 fallback).",
    )
    parser.add_argument(
        "--moge-refine-steps",
        type=int,
        default=3,
        help="MoGe-3 sparse 3D refinement iterations in 0..3 (default: 3).",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=None,
        help="Max working long edge in px (default: 1024, or 2560 --tiled).",
    )
    parser.add_argument(
        "--max-tilt",
        type=float,
        default=20.0,
        help="Maximum novel-view orbit tilt angle in degrees.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )


def _add_opt_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rounds", type=int, default=2, help="Progressive Difix rounds."
    )
    parser.add_argument(
        "--views-per-round",
        type=int,
        default=12,
        help="Novel views rendered and refined per round.",
    )
    parser.add_argument(
        "--warm-steps",
        type=int,
        default=None,
        help="Stage 3 warm steps (default: 500, or 900 with --tiled).",
    )
    parser.add_argument(
        "--round-steps",
        type=int,
        default=None,
        help="Stage 4 round steps (default: 800, or 1200 with --tiled).",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        choices=(0, 1, 2, 3),
        default=None,
        help="SH degree 0..3 (default 3, or 0 with --no-difix).",
    )
    parser.add_argument(
        "--init-splats",
        type=int,
        default=None,
        help="Initial splats cap (default: min(300000, --max-splats)).",
    )
    parser.add_argument(
        "--max-splats",
        type=int,
        default=None,
        help=(
            "Hard max splats cap (default: 600000, or 1000000 with "
            "--objects-dir / --auto-objects)."
        ),
    )


def _add_preview_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--turntable-fps",
        type=int,
        default=30,
        help="Frame rate for preview turntable.mp4 (default: 30).",
    )
    parser.add_argument(
        "--turntable-frames",
        type=int,
        default=120,
        help="Number of orbit frames in turntable.mp4 (default: 120).",
    )
    parser.add_argument(
        "--preview-edge",
        type=int,
        default=1280,
        help="Long-edge resolution in px for preview renders (default: 1280).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gs-refine",
        description=(
            "Convert a single photo into anti-aliased full-SH 3D Gaussian "
            "Splats via MoGe-2, gsplat, and progressive Difix refinement."
        ),
    )
    _add_io_args(parser)
    _add_pipeline_args(parser)
    _add_opt_args(parser)
    _add_preview_args(parser)
    return parser


def _effective_max_splats(ns: argparse.Namespace) -> int:
    if ns.max_splats is not None:
        return int(ns.max_splats)
    has_objects = ns.objects_dir is not None or bool(ns.auto_objects)
    if bool(ns.tiled) and has_objects:
        return 2_000_000
    if bool(ns.tiled):
        return 1_500_000
    return 1_000_000 if has_objects else 600_000


def _validation_checks(ns: argparse.Namespace) -> list[tuple[bool, str]]:
    eff_max = _effective_max_splats(ns)
    return [
        (
            ns.max_edge is not None and ns.max_edge < 8,
            "--max-edge must be at least 8.",
        ),
        (
            ns.tile_size < 256 or ns.tile_size % 8 != 0,
            "--tile-size must be >= 256 and a multiple of 8.",
        ),
        (
            not math.isfinite(ns.tile_overlap)
            or ns.tile_overlap < 0.1
            or ns.tile_overlap > 0.5,
            "--tile-overlap must be finite and in [0.1, 0.5].",
        ),
        (
            ns.moge_refine_steps < 0 or ns.moge_refine_steps > 3,
            "--moge-refine-steps must be in 0..3.",
        ),
        (
            not math.isfinite(ns.max_tilt) or ns.max_tilt < 0.0,
            "--max-tilt must be finite and >= 0.",
        ),
        (ns.rounds < 0, "--rounds must be >= 0."),
        (ns.views_per_round < 1, "--views-per-round must be >= 1."),
        (
            ns.warm_steps is not None and ns.warm_steps < 0,
            "--warm-steps must be >= 0.",
        ),
        (
            ns.round_steps is not None and ns.round_steps < 0,
            "--round-steps must be >= 0.",
        ),
        (
            ns.init_splats is not None and ns.init_splats < 1,
            "--init-splats must be >= 1.",
        ),
        (
            ns.max_splats is not None and ns.max_splats < 1,
            "--max-splats must be >= 1.",
        ),
        (
            ns.init_splats is not None and ns.init_splats > eff_max,
            "--init-splats must be <= --max-splats.",
        ),
        (
            ns.max_objects is not None and ns.max_objects < 1,
            "--max-objects must be >= 1.",
        ),
        (
            ns.focal_mm is not None
            and (not math.isfinite(ns.focal_mm) or ns.focal_mm <= 0.0),
            "--focal-mm must be finite and > 0.",
        ),
        (ns.turntable_fps < 1, "--turntable-fps must be >= 1."),
        (ns.turntable_frames < 1, "--turntable-frames must be >= 1."),
        (ns.preview_edge < 64, "--preview-edge must be >= 64."),
    ]


def _validate_parsed_args(
    parser: argparse.ArgumentParser, ns: argparse.Namespace
) -> None:
    for invalid, msg in _validation_checks(ns):
        if invalid:
            parser.error(msg)


def _config_from_ns(ns: argparse.Namespace) -> RefineConfig:
    sh_degree = (
        int(ns.sh_degree)
        if ns.sh_degree is not None
        else (0 if ns.no_difix else 3)
    )
    tiled = bool(ns.tiled)
    max_splats = _effective_max_splats(ns)
    default_init = 800_000 if tiled else RefineConfig().init_splats
    init_splats = (
        int(ns.init_splats)
        if ns.init_splats is not None
        else min(default_init, max_splats)
    )
    max_edge = (
        int(ns.max_edge)
        if ns.max_edge is not None
        else (2560 if tiled else 1024)
    )
    warm_steps = (
        int(ns.warm_steps)
        if ns.warm_steps is not None
        else (900 if tiled else 500)
    )
    round_steps = (
        int(ns.round_steps)
        if ns.round_steps is not None
        else (1200 if tiled else 800)
    )
    return RefineConfig(
        max_edge=max_edge,
        max_tilt_deg=float(ns.max_tilt),
        rounds=int(ns.rounds),
        views_per_round=int(ns.views_per_round),
        warm_steps=warm_steps,
        round_steps=round_steps,
        sh_degree=sh_degree,
        init_splats=init_splats,
        max_splats=max_splats,
        use_difix=not bool(ns.no_difix),
        border_outpaint=not bool(ns.no_border_outpaint),
        layered=bool(ns.layered),
        focal_mm=None if ns.focal_mm is None else float(ns.focal_mm),
        lama_checkpoint=ns.lama_checkpoint,
        preview_dir=ns.preview_dir,
        turntable_fps=int(ns.turntable_fps),
        turntable_frames=int(ns.turntable_frames),
        preview_edge=int(ns.preview_edge),
        seed=int(ns.seed),
        objects_dir=ns.objects_dir,
        auto_objects=bool(ns.auto_objects),
        max_objects=(
            int(ns.max_objects)
            if ns.max_objects is not None
            else (12 if tiled else 8)
        ),
        object_classes=str(ns.object_classes),
        object_preset=None if ns.class_preset is None else str(ns.class_preset),
        objects_compose_after=bool(ns.objects_compose_after),
        tiled=tiled,
        tile_size=int(ns.tile_size),
        tile_overlap=float(ns.tile_overlap),
        moge_version=int(ns.moge_version),
        moge_refine_steps=int(ns.moge_refine_steps),
        hybrid_dir=ns.hybrid_dir,
        mesh_tex_size=int(ns.mesh_tex_size),
        max_mesh_faces=int(ns.max_mesh_faces),
        sky_fill=not bool(ns.no_sky_fill),
    )


def parse_args(
    argv: list[str] | None = None,
) -> tuple[Path, Path, RefineConfig]:
    """Parse CLI arguments into input path, output PLY path, and RefineConfig.

    Args:
        argv: Optional list of CLI strings (defaults to ``sys.argv[1:]``).

    Returns:
        Tuple ``(input_path, output_ply, config)``.
    """
    parser = _build_parser()
    ns = parser.parse_args(argv)
    _validate_parsed_args(parser, ns)
    input_path: Path = ns.input_image
    output_ply: Path = (
        ns.output
        if ns.output is not None
        else input_path.with_name(f"{input_path.stem}_3dgs.ply")
    )
    return input_path, output_ply, _config_from_ns(ns)


def _set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reset_cuda_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (
            1024.0 * 1024.0
        )
    return 0.0


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _record_stage(
    stage_metrics: list[StageMetrics],
    label: str,
    start_t: float,
    device: torch.device,
) -> None:
    elapsed = time.perf_counter() - start_t
    vram_mb = _peak_vram_mb(device)
    stage_metrics.append(
        StageMetrics(stage=label, elapsed_s=elapsed, peak_vram_mb=vram_mb)
    )
    print(
        f"[gs-refine] {label}: {elapsed:.2f}s | peak VRAM {vram_mb:.1f} MB",
        file=sys.stderr,
        flush=True,
    )


def _extract_inner_crop(
    geom: GeometryData,
) -> tuple[NDArray[np.uint8], int, int]:
    ext_h, ext_w = geom.rgb.shape[:2]
    pad = geom.pad
    inner_h = ext_h - 2 * pad
    inner_w = ext_w - 2 * pad
    return geom.rgb[pad : pad + inner_h, pad : pad + inner_w], inner_h, inner_w


def _compute_tiled_ssim(
    pred_bchw: torch.Tensor,
    target_bchw: torch.Tensor,
    tile_size: int,
) -> float:
    _, _, h, w = pred_bchw.shape
    windows = compute_tile_grid(h, w, tile_size, 0.0)
    total = 0.0
    for win in windows:
        p_t = pred_bchw[:, :, win.y0 : win.y1, win.x0 : win.x1]
        t_t = target_bchw[:, :, win.y0 : win.y1, win.x0 : win.x1]
        total += 1.0 - float(ssim_loss(p_t, t_t).item())
    return total / max(1, len(windows))


def _evaluate_source_metrics(
    params: GaussianParams, geom: GeometryData, config: RefineConfig
) -> tuple[float, float | None]:
    if not params.means.is_cuda:
        return 0.0, None
    src_rgb, inner_h, inner_w = _extract_inner_crop(geom)
    device = params.means.device
    eye = torch.eye(4, dtype=torch.float32, device=device)
    use_tiled = config.tiled and max(inner_h, inner_w) > config.tile_size
    with torch.no_grad():
        if use_tiled:
            rgb_hw3, _, _ = render_tiled_frame(
                TiledRenderRequest(
                    params=params,
                    world_to_cam=eye,
                    focal_px=geom.focal_px,
                    image_hw=(inner_h, inner_w),
                    spec=(config.sh_degree, config.tile_size),
                )
            )
        else:
            intrinsics = torch.tensor(
                [
                    [geom.focal_px, 0.0, inner_w * 0.5],
                    [0.0, geom.focal_px, inner_h * 0.5],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=device,
            )
            rgb_hw3, _, _ = gsplat_rasterize(
                RasterizeRequest(
                    params=params,
                    world_to_cam=eye,
                    intrinsics=intrinsics,
                    width=inner_w,
                    height=inner_h,
                    sh_degree=config.sh_degree,
                )
            )
        pred_bchw = rgb_hw3.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
        target_bchw = (
            torch.from_numpy(src_rgb.astype(np.float32) / 255.0)
            .to(device)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        mse = float(torch.mean((pred_bchw - target_bchw) ** 2).item())
        ssim = (
            _compute_tiled_ssim(pred_bchw, target_bchw, config.tile_size)
            if use_tiled
            else 1.0 - float(ssim_loss(pred_bchw, target_bchw).item())
        )
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
    return psnr, ssim


def _refine_single_render(
    render: NovelRender,
    source_rgb: NDArray[np.uint8],
    difix: DifixRefiner,
    config: RefineConfig,
    seed_and_focal: tuple[int, float],
) -> NovelRender:
    seed, focal_px = seed_and_focal
    if config.tiled and max(render.rgb.shape[:2]) > config.tile_size:
        parallax = ParallaxContext(
            depth_hw=render.depth,
            world_to_cam=render.pose.world_to_cam,
            focal_px=focal_px,
        )
        fixed = refine_tiled_with_difix(
            render.rgb,
            source_rgb,
            difix,
            (config.tile_size, config.tile_overlap, seed),
            parallax=parallax,
        )
    else:
        fixed = difix.refine(render.rgb, source_rgb, seed=seed)
    return replace(render, fixed_rgb=fixed)


def _refine_with_difix(
    renders: list[NovelRender],
    source_rgb: NDArray[np.uint8],
    config: RefineConfig,
    round_and_focal: tuple[int, float],
    device: torch.device,
) -> list[NovelRender]:
    round_idx, focal_px = round_and_focal
    difix = DifixRefiner()
    difix.load(device)
    try:
        return [
            _refine_single_render(
                render,
                source_rgb,
                difix,
                config,
                (config.seed + round_idx * 100 + view_idx, focal_px),
            )
            for view_idx, render in enumerate(renders)
        ]
    finally:
        difix.unload()
        _release_cuda_cache()


def _render_and_refine_views(
    params: GaussianParams,
    geom: GeometryData,
    pivot_depth: float,
    config: RefineConfig,
    round_idx: int,
) -> list[NovelRender]:
    source_rgb, inner_h, inner_w = _extract_inner_crop(geom)
    angle_deg = config.max_tilt_deg * (round_idx / float(config.rounds))
    poses = generate_orbit_poses(
        pivot_depth=pivot_depth,
        angle_deg=angle_deg,
        num_views=config.views_per_round,
        round_idx=round_idx,
    )
    renders = render_novel_views(
        RenderViewsRequest(
            params=params,
            poses=poses,
            focal_px=geom.focal_px,
            image_hw=(inner_h, inner_w),
            sh_degree=config.sh_degree,
            tile_size=config.tile_size if config.tiled else None,
        )
    )
    _release_cuda_cache()
    return _refine_with_difix(
        renders,
        source_rgb,
        config,
        (round_idx, geom.focal_px),
        params.means.device,
    )


def _run_stage4_round(
    params: GaussianParams,
    ctx: _Stage4Ctx,
    round_idx: int,
) -> tuple[GaussianParams, float, int, list[NovelRender]]:
    device = params.means.device
    fixed_renders = _render_and_refine_views(
        params, ctx.geom, ctx.pivot_depth, ctx.config, round_idx
    )
    seeded_params, seeded_count = seed_hole_gaussians(
        SeedHoleRequest(
            renders=fixed_renders,
            params=params,
            focal_px=ctx.geom.focal_px,
            moge=MogeGeometryModel(
                moge_version=ctx.config.moge_version,
                refine_steps=ctx.config.moge_refine_steps,
            ),
            config=ctx.config,
            device=device,
        )
    )
    _release_cuda_cache()
    round_mask = _extend_protected_mask(
        ctx.protected_mask, int(seeded_params.means.shape[0]), device
    )
    distilled_params, round_psnr = run_distillation_round(
        DistillRoundRequest(
            params=seeded_params,
            geom=ctx.geom,
            novel_views=fixed_renders,
            config=ctx.config,
            round_idx=round_idx,
            protected_mask=round_mask,
        )
    )
    _release_cuda_cache()
    return distilled_params, round_psnr, seeded_count, fixed_renders


def _extend_protected_mask(
    mask: torch.Tensor | None,
    total_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    if mask is None:
        return None
    if mask.shape[0] == total_len:
        return mask
    pad_n = max(0, total_len - int(mask.shape[0]))
    if pad_n == 0:
        return mask[:total_len]
    extra = torch.zeros((pad_n,), dtype=torch.bool, device=device)
    return torch.cat([mask.to(device), extra], dim=0)


def _build_metrics_dict(bundle: _MetricsInput) -> dict[str, object]:
    _, inner_h, inner_w = _extract_inner_crop(bundle.geom)
    peak_mb = max((s.peak_vram_mb for s in bundle.stage_metrics), default=0.0)
    return {
        "input_image": str(bundle.input_path),
        "output_ply": str(bundle.output_ply),
        "splat_count": bundle.splat_count,
        "sh_degree": bundle.config.sh_degree,
        "use_difix": bundle.config.use_difix,
        "border_outpaint": bundle.config.border_outpaint,
        "layered": bundle.config.layered,
        "tiled": bundle.config.tiled,
        "tile_size": bundle.config.tile_size,
        "tile_overlap": bundle.config.tile_overlap,
        "moge_version": bundle.config.moge_version,
        "moge_refine_steps": bundle.config.moge_refine_steps,
        "image_hw": [inner_h, inner_w],
        "pad_px": bundle.geom.pad,
        "focal_px": round(float(bundle.geom.focal_px), 3),
        "pivot_depth_m": round(float(bundle.pivot_depth), 4),
        "warm_psnr_db": round(float(bundle.warm_psnr), 3),
        "source_psnr_db": round(float(bundle.source_psnr), 3),
        "source_ssim": (
            round(float(bundle.source_ssim), 5)
            if bundle.source_ssim is not None
            else None
        ),
        "seeded_hole_splats": bundle.seeded_total,
        "objects_count": bundle.objects_count,
        "object_splats": bundle.object_splats,
        "objects_dir": (
            str(bundle.objects_dir) if bundle.objects_dir is not None else None
        ),
        "hybrid_dir": (
            str(bundle.hybrid_dir) if bundle.hybrid_dir is not None else None
        ),
        "street_splats": bundle.street_splats,
        "peak_vram_mb": round(peak_mb, 2),
        "total_elapsed_s": round(bundle.total_elapsed_s, 3),
        "stages": [
            {
                "stage": item.stage,
                "elapsed_s": round(item.elapsed_s, 3),
                "peak_vram_mb": round(item.peak_vram_mb, 2),
            }
            for item in bundle.stage_metrics
        ],
    }


def _run_stage4_loop(
    params: GaussianParams,
    ctx: _Stage4Ctx,
) -> tuple[GaussianParams, float, int, list[NovelRender] | None]:
    device = params.means.device
    last_psnr = 0.0
    seeded_total = 0
    last_difix_renders: list[NovelRender] | None = None
    if not (ctx.config.use_difix and ctx.config.rounds > 0):
        return params, last_psnr, seeded_total, last_difix_renders
    cur_mask = ctx.protected_mask
    for round_idx in range(1, ctx.config.rounds + 1):
        _reset_cuda_peak(device)
        t0 = time.perf_counter()
        round_ctx = replace(ctx, protected_mask=cur_mask)
        params, last_psnr, added, last_difix_renders = _run_stage4_round(
            params, round_ctx, round_idx
        )
        cur_mask = _extend_protected_mask(
            cur_mask, int(params.means.shape[0]), device
        )
        seeded_total += added
        _record_stage(ctx.stage_metrics, f"stage4_round{round_idx}", t0, device)
    return params, last_psnr, seeded_total, last_difix_renders


def _preview_render_spec(
    inner_hw: tuple[int, int],
    preview_edge: int,
    focal_px: float,
) -> tuple[int, int, float]:
    inner_h, inner_w = inner_hw
    scale = preview_edge / float(max(inner_h, inner_w))
    prev_w = max(2, (round(inner_w * scale) // 2) * 2)
    prev_h = max(2, (round(inner_h * scale) // 2) * 2)
    prev_focal = focal_px * (prev_w / float(inner_w))
    return prev_h, prev_w, prev_focal


def _keyframe_indices(total_frames: int, target_count: int) -> set[int]:
    count = min(total_frames, max(1, target_count))
    return {
        int(idx)
        for idx in np.linspace(0, total_frames - 1, num=count, dtype=np.int64)
    }


def _stream_preview_frames(
    renders: Iterable[NovelRender],
    key_ids: set[int],
    captured: list[NovelRender],
) -> Iterator[NDArray[np.uint8]]:
    for idx, render in enumerate(renders):
        if idx in key_ids:
            captured.append(render)
        yield render.rgb


def _stream_and_encode_preview(
    renders_iter: Iterable[NovelRender],
    key_ids: set[int],
    size_wh: tuple[int, int],
    config: RefineConfig,
) -> list[NovelRender]:
    assert config.preview_dir is not None
    keyframe_renders: list[NovelRender] = []
    streamed = _stream_preview_frames(renders_iter, key_ids, keyframe_renders)
    encoded = encode_turntable_stream(
        config.preview_dir,
        streamed,
        size_wh=size_wh,
        fps=config.turntable_fps,
    )
    if not encoded:
        for _ in streamed:
            pass
    return keyframe_renders


def _export_preview_if_requested(
    params: GaussianParams,
    geom: GeometryData,
    pivot_depth: float,
    config: RefineConfig,
    preview_bundle: tuple[dict[str, object], list[NovelRender] | None],
) -> None:
    if config.preview_dir is None:
        return
    metrics, last_difix_renders = preview_bundle
    _, inner_h, inner_w = _extract_inner_crop(geom)
    prev_h, prev_w, prev_focal = _preview_render_spec(
        (inner_h, inner_w), config.preview_edge, geom.focal_px
    )
    poses = generate_orbit_poses(
        pivot_depth=pivot_depth,
        angle_deg=config.max_tilt_deg,
        num_views=config.turntable_frames,
        round_idx=0,
    )
    renders_iter = iter_novel_renders(
        RenderViewsRequest(
            params=params,
            poses=poses,
            focal_px=prev_focal,
            image_hw=(prev_h, prev_w),
            sh_degree=config.sh_degree,
        )
    )
    keyframe_renders = _stream_and_encode_preview(
        renders_iter,
        _keyframe_indices(len(poses), config.views_per_round),
        (prev_w, prev_h),
        config,
    )
    export_preview_artifacts(
        config.preview_dir,
        keyframe_renders,
        metrics,
        compare_renders=last_difix_renders,
        encode_mp4=False,
    )


def _resolve_bundle_dir(
    output_ply: Path,
    config: RefineConfig,
) -> Path | None:
    if config.objects_dir is not None:
        return config.objects_dir
    if not config.auto_objects:
        return None
    if config.preview_dir is not None:
        return config.preview_dir / "objects_bundle"
    return output_ply.parent / f"{output_ply.stem}_objects"


def _run_stage0_objects(
    input_path: Path,
    output_ply: Path,
    config: RefineConfig,
    stage_metrics: list[StageMetrics],
) -> Path | None:
    bundle_dir = _resolve_bundle_dir(output_ply, config)
    if bundle_dir is None:
        return None
    if not config.auto_objects:
        return bundle_dir
    t0 = time.perf_counter()
    run_auto_objects_extractor(input_path, bundle_dir, config)
    stage_metrics.append(
        StageMetrics(
            stage="stage0_objects",
            elapsed_s=time.perf_counter() - t0,
            peak_vram_mb=0.0,
        )
    )
    return bundle_dir


def _run_stage1_geometry(
    input_path: Path,
    config: RefineConfig,
    device: torch.device,
    stage_metrics: list[StageMetrics],
    bundle_dir: Path | None = None,
) -> GeometryData:
    _reset_cuda_peak(device)
    t0 = time.perf_counter()
    prepared = load_and_prepare_image(
        input_path, max_edge=config.max_edge, focal_mm=config.focal_mm
    )
    if bundle_dir is not None:
        h_in, w_in = prepared.rgb.shape[:2]
        ext_mask = load_objects_masks(bundle_dir, (int(h_in), int(w_in)))
        geom = prepare_objects_bg_geometry(prepared, config, device, ext_mask)
    else:
        geom = prepare_scene_geometry(prepared, config, device)
    _release_cuda_cache()
    _record_stage(stage_metrics, "stage1_geometry", t0, device)
    return geom


def _trim_bg_for_budget(
    bg_params: GaussianParams, max_bg: int
) -> GaussianParams:
    count = int(bg_params.means.shape[0])
    if max_bg <= 0:
        return GaussianParams(
            means=bg_params.means[:0],
            quats=bg_params.quats[:0],
            log_scales=bg_params.log_scales[:0],
            opacity_logits=bg_params.opacity_logits[:0],
            sh0=bg_params.sh0[:0],
            sh_n=bg_params.sh_n[:0],
        )
    if count <= max_bg:
        return bg_params
    opac = torch.sigmoid(bg_params.opacity_logits.detach().flatten())
    keep = torch.topk(opac, max_bg, largest=True, sorted=False).indices
    keep = torch.sort(keep).values
    return GaussianParams(
        means=bg_params.means[keep],
        quats=bg_params.quats[keep],
        log_scales=bg_params.log_scales[keep],
        opacity_logits=bg_params.opacity_logits[keep],
        sh0=bg_params.sh0[keep],
        sh_n=bg_params.sh_n[keep],
    )


def _load_bundle_if_active(
    bundle_dir: Path | None,
    geom: GeometryData,
    config: RefineConfig,
    device: torch.device,
) -> LoadedObjectsBundle | None:
    if bundle_dir is None:
        return None
    _, inner_h, inner_w = _extract_inner_crop(geom)
    return load_objects_gaussians(
        bundle_dir, geom.object_depth_ref, (inner_h, inner_w), config, device
    )


def _attach_back_objects(
    params: GaussianParams,
    bundle: LoadedObjectsBundle | None,
    config: RefineConfig,
) -> tuple[GaussianParams, torch.Tensor | None]:
    if bundle is None or config.objects_compose_after:
        return params, None
    n_back = int(bundle.back_params.means.shape[0])
    if n_back == 0:
        return params, None
    max_existing = max(0, config.max_splats - n_back)
    trimmed = _trim_bg_for_budget(params, max_existing)
    combined = concatenate_gaussians(trimmed, bundle.back_params)
    n_lead = int(trimmed.means.shape[0])
    dev = combined.means.device
    prot = torch.cat(
        [
            torch.zeros((n_lead,), dtype=torch.bool, device=dev),
            torch.ones((n_back,), dtype=torch.bool, device=dev),
        ],
        dim=0,
    )
    return combined, prot


def _run_stage2_init(
    geom: GeometryData,
    config: RefineConfig,
    device: torch.device,
    stage_metrics: list[StageMetrics],
) -> GaussianParams:
    _reset_cuda_peak(device)
    t0 = time.perf_counter()
    params = initialize_gaussians(geom, config, device)
    _release_cuda_cache()
    _record_stage(stage_metrics, "stage2_init", t0, device)
    return params


def _run_stage3_warm(
    params: GaussianParams,
    geom: GeometryData,
    config: RefineConfig,
    stage_metrics: list[StageMetrics],
    *,
    preserve_indices: bool = False,
) -> tuple[GaussianParams, float]:
    device = params.means.device
    _reset_cuda_peak(device)
    t0 = time.perf_counter()
    if preserve_indices:
        updated, warm_psnr = run_warm_fit(
            params, geom, config, preserve_indices=True
        )
    else:
        updated, warm_psnr = run_warm_fit(params, geom, config)
    _release_cuda_cache()
    _record_stage(stage_metrics, "stage3_warm_fit", t0, device)
    return updated, warm_psnr


def _run_stage5_export(
    params: GaussianParams,
    geom: GeometryData,
    output_ply: Path,
    config: RefineConfig,
    stage_metrics: list[StageMetrics],
) -> tuple[int, float, float | None]:
    device = params.means.device
    _reset_cuda_peak(device)
    t0 = time.perf_counter()
    eval_psnr, source_ssim = _evaluate_source_metrics(params, geom, config)
    splat_count = save_full_sh_ply(params, output_ply, config.sh_degree)
    _release_cuda_cache()
    _record_stage(stage_metrics, "stage5_export", t0, device)
    return splat_count, eval_psnr, source_ssim


def _resolve_source_psnr(
    eval_psnr: float,
    source_ssim: float | None,
    round_psnr: float,
    warm_psnr: float,
    config: RefineConfig,
) -> float:
    if source_ssim is not None or eval_psnr > 0.0:
        return eval_psnr
    return round_psnr if config.use_difix and config.rounds > 0 else warm_psnr


def _prepare_warm_params(
    bg_params: GaussianParams,
    bundle: LoadedObjectsBundle | None,
    config: RefineConfig,
) -> GaussianParams:
    if bundle is None or config.objects_compose_after:
        return bg_params
    n_front = int(bundle.front_params.means.shape[0])
    n_back = int(bundle.back_params.means.shape[0])
    bg_cap = max(0, config.max_splats - n_front - n_back)
    return concatenate_gaussians(
        _trim_bg_for_budget(bg_params, bg_cap), bundle.front_params
    )


def _compose_after_if_requested(
    params: GaussianParams,
    bundle: LoadedObjectsBundle | None,
    config: RefineConfig,
) -> GaussianParams:
    if bundle is None or not config.objects_compose_after:
        return params
    return concatenate_gaussians(
        concatenate_gaussians(params, bundle.front_params), bundle.back_params
    )


def _slice_gaussian_params(
    params: GaussianParams, mask: torch.Tensor
) -> GaussianParams:
    return GaussianParams(
        means=params.means[mask],
        quats=params.quats[mask],
        log_scales=params.log_scales[mask],
        opacity_logits=params.opacity_logits[mask],
        sh0=params.sh0[mask],
        sh_n=params.sh_n[mask],
    )


def _extend_obj_owner(
    owner: torch.Tensor | None,
    total_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    if owner is None:
        return None
    if owner.shape[0] == total_len:
        return owner
    pad_n = max(0, total_len - int(owner.shape[0]))
    if pad_n == 0:
        return owner[:total_len]
    extra = torch.full((pad_n,), -1, dtype=torch.int16, device=device)
    return torch.cat([owner.to(device), extra], dim=0)


def _export_hybrid_if_requested(
    params: GaussianParams,
    obj_owner: torch.Tensor | None,
    bundle: LoadedObjectsBundle | None,
    ctx: tuple[Path, GeometryData, RefineConfig, float],
) -> int:
    output_ply, geom, config, pivot_depth = ctx
    if config.hybrid_dir is None:
        return 0
    obj_params_by_id: dict[str, GaussianParams] = {}
    if bundle is not None and obj_owner is not None:
        padded = _extend_obj_owner(
            obj_owner, int(params.means.shape[0]), params.means.device
        )
        assert padded is not None
        street_params = _slice_gaussian_params(params, padded < 0)
        for entry in bundle.object_mesh_entries:
            obj_params_by_id[entry.id] = _slice_gaussian_params(
                params, padded == entry.bundle_idx
            )
    else:
        street_params = params
    export_hybrid_scene_bundle(
        HybridExportRequest(
            hybrid_dir=config.hybrid_dir,
            street_params=street_params,
            fused_ply=output_ply,
            bundle=bundle,
            geom=geom,
            config=config,
            pivot_depth_m=pivot_depth,
            obj_params_by_id=obj_params_by_id,
        )
    )
    return int(street_params.means.shape[0])


def _build_initial_obj_owner(
    bg_count: int,
    bundle: LoadedObjectsBundle | None,
    config: RefineConfig,
    device: torch.device,
) -> torch.Tensor | None:
    if bundle is None or config.hybrid_dir is None:
        return None
    bg_ids = torch.full((bg_count,), -1, dtype=torch.int16, device=device)
    if config.objects_compose_after:
        return bg_ids
    f_ids = bundle.front_obj_ids
    if f_ids is None:
        n_front = int(bundle.front_params.means.shape[0])
        f_ids = torch.zeros((n_front,), dtype=torch.int16, device=device)
    return torch.cat([bg_ids, f_ids.to(device)], dim=0)


def _append_back_obj_owner(
    owner: torch.Tensor | None,
    ids_to_add: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    if owner is None or ids_to_add is None or ids_to_add.numel() == 0:
        return owner
    return torch.cat([owner, ids_to_add.to(device)], dim=0)


def _attach_sky_gaussians(
    params: GaussianParams,
    geom: GeometryData,
    config: RefineConfig,
    prot_mask: torch.Tensor | None,
) -> tuple[GaussianParams, torch.Tensor | None]:
    sky_g = build_sky_gaussians(geom, config, params.means.device)
    if sky_g is None:
        return params, prot_mask
    n_lead = int(params.means.shape[0])
    n_sky = int(sky_g.means.shape[0])
    dev = params.means.device
    lead_mask = (
        prot_mask.to(device=dev, dtype=torch.bool)
        if prot_mask is not None
        else torch.zeros((n_lead,), dtype=torch.bool, device=dev)
    )
    sky_prot = torch.ones((n_sky,), dtype=torch.bool, device=dev)
    return concatenate_gaussians(params, sky_g), torch.cat(
        [lead_mask, sky_prot], dim=0
    )


def _run_stages_and_collect(
    input_path: Path,
    output_ply: Path,
    config: RefineConfig,
    device: torch.device,
) -> tuple[
    GaussianParams, GeometryData, float, _MetricsInput, list[NovelRender] | None
]:
    stage_metrics: list[StageMetrics] = []
    start_t = time.perf_counter()
    bundle_dir = _run_stage0_objects(
        input_path, output_ply, config, stage_metrics
    )
    geom = _run_stage1_geometry(
        input_path, config, device, stage_metrics, bundle_dir
    )
    bg_params = _run_stage2_init(geom, config, device, stage_metrics)
    bundle = _load_bundle_if_active(bundle_dir, geom, config, device)
    warm_in = _prepare_warm_params(bg_params, bundle, config)
    preserve_obj = bundle is not None and config.hybrid_dir is not None
    n_bg_kept = (
        int(warm_in.means.shape[0])
        if (bundle is None or config.objects_compose_after)
        else int(warm_in.means.shape[0])
        - int(bundle.front_params.means.shape[0])
    )
    obj_owner = _build_initial_obj_owner(n_bg_kept, bundle, config, device)
    params, warm_psnr = _run_stage3_warm(
        warm_in, geom, config, stage_metrics, preserve_indices=preserve_obj
    )
    params, prot_mask = _attach_back_objects(params, bundle, config)
    if prot_mask is not None and bundle is not None:
        obj_owner = _append_back_obj_owner(
            obj_owner, bundle.back_obj_ids, device
        )
    params, prot_mask = _attach_sky_gaussians(params, geom, config, prot_mask)
    pivot_depth = compute_pivot_depth(geom.points_3d, geom.valid_mask)
    s4_ctx = _Stage4Ctx(geom, pivot_depth, config, stage_metrics, prot_mask)
    params, round_psnr, seeded, last_difix = _run_stage4_loop(params, s4_ctx)
    if config.objects_compose_after and bundle is not None:
        obj_owner = _extend_obj_owner(
            obj_owner, int(params.means.shape[0]), device
        )
        obj_owner = _append_back_obj_owner(
            obj_owner, bundle.front_obj_ids, device
        )
        obj_owner = _append_back_obj_owner(
            obj_owner, bundle.back_obj_ids, device
        )
    params = _compose_after_if_requested(params, bundle, config)
    splats, eval_psnr, ssim = _run_stage5_export(
        params, geom, output_ply, config, stage_metrics
    )
    street_splats = _export_hybrid_if_requested(
        params, obj_owner, bundle, (output_ply, geom, config, pivot_depth)
    )
    psnr = _resolve_source_psnr(eval_psnr, ssim, round_psnr, warm_psnr, config)
    obj_count = 0 if bundle is None else bundle.object_count
    obj_splats = (
        0
        if bundle is None
        else int(bundle.front_params.means.shape[0])
        + int(bundle.back_params.means.shape[0])
    )
    summary = _MetricsInput(
        input_path,
        output_ply,
        config,
        geom,
        splats,
        pivot_depth,
        warm_psnr,
        psnr,
        ssim,
        seeded,
        stage_metrics,
        time.perf_counter() - start_t,
        objects_count=obj_count,
        object_splats=obj_splats,
        objects_dir=bundle_dir,
        hybrid_dir=config.hybrid_dir,
        street_splats=street_splats,
    )
    return params, geom, pivot_depth, summary, last_difix


def run_pipeline(
    input_path: Path, output_ply: Path, config: RefineConfig
) -> dict[str, object]:
    """Execute Stages 1-5 sequentially and return run metrics.

    Args:
        input_path: Path to the input JPEG, PNG, or WebP photograph.
        output_ply: Destination path for the binary full-SH ``.ply`` file.
        config: Pipeline configuration and hyperparameters.

    Returns:
        Dictionary of summary metrics, splat counts, and per-stage timings.
    """
    _set_global_seeds(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params, geom, pivot_depth, summary, last_difix = _run_stages_and_collect(
        input_path, output_ply, config, device
    )
    metrics = _build_metrics_dict(summary)
    _export_preview_if_requested(
        params, geom, pivot_depth, config, (metrics, last_difix)
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``gs-refine`` and ``python -m gs_refine``.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit status code (``0`` on success, non-zero on validation/CUDA error).
    """
    input_path, output_ply, config = parse_args(argv)
    if not input_path.is_file():
        print(
            f"Error: Input image not found: {input_path}",
            file=sys.stderr,
        )
        return 1
    if not torch.cuda.is_available():
        print(
            "Error: CUDA GPU is required for gs-refine optimization, "
            "but torch.cuda.is_available() returned False.",
            file=sys.stderr,
        )
        return 1
    try:
        metrics = run_pipeline(input_path, output_ply, config)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"[gs-refine] Exported {metrics['splat_count']} splats to "
        f"{output_ply} (PSNR {metrics['source_psnr_db']} dB, "
        f"peak VRAM {metrics['peak_vram_mb']} MB, "
        f"total {metrics['total_elapsed_s']}s)",
        file=sys.stderr,
        flush=True,
    )
    return 0
