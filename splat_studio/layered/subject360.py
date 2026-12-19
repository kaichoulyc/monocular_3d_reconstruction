"""Sequential Subject 360° orchestrator (LaMa hole-only, MoGe-3, SAM 3D)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.bg_align import (
    MogeBgAlignInput,
    align_moge_background,
)
from splat_studio.layered.foreground import (
    ForegroundLiftInput,
    clean_foreground_edge_depth,
    decontaminate_edge_colors,
)
from splat_studio.layered.hunyuan3d import Hunyuan3DPrediction
from splat_studio.layered.hunyuan3d_fuse import (
    Hunyuan3DFuseInput,
    fuse_moge_and_hunyuan3d,
)
from splat_studio.layered.lhmpp import LhmppPrediction
from splat_studio.layered.lhmpp_fuse import (
    LhmppFuseInput,
    fuse_moge_and_lhmpp,
)
from splat_studio.layered.matting import dilate_inpaint_mask, postprocess_mask
from splat_studio.layered.merge import (
    merge_gaussians,
    pack_subject360_scene,
    push_in_hole_bg_behind_fg,
)
from splat_studio.layered.person360_fuse import (
    Person360FuseInput,
    fuse_moge_and_mhr,
)
from splat_studio.layered.pipeline import (
    _blackout_subject,
    _lift_moge_background,
    _load_mask,
    _SceneInputs,
)
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.sam3d_body import Sam3DBodyPrediction
from splat_studio.layered.subject360_fuse import (
    Subject360FuseInput,
    Subject360FuseResult,
    fuse_moge_and_sam3d,
)
from splat_studio.model import read_image, retain_gaussians
from splat_studio.viewer_pack import Spv1PackOptions, pack_gaussians_to_spv1

if TYPE_CHECKING:
    from splat_studio.layered.pipeline import LayeredRunner, ReconstructRequest


@dataclass(frozen=True)
class _MogeGeometry:
    """Bundled unpadded MoGe-3 background/foreground geometry and edges."""

    bg_rgb: npt.NDArray[np.uint8]
    bg_alpha: npt.NDArray[np.float32]
    bg_pts: npt.NDArray[np.float32]
    bg_nrm: npt.NDArray[np.float32]
    fg_rgb: npt.NDArray[np.uint8]
    clean_pts: npt.NDArray[np.float32]
    clean_nrm: npt.NDArray[np.float32]
    hole_mask: npt.NDArray[np.uint8]
    t_bg: float
    t_fg: float


def _run_hole_inpaint(
    runner: LayeredRunner,
    scene: _SceneInputs,
    hole_mask: npt.NDArray[np.uint8],
    request: ReconstructRequest,
) -> tuple[npt.NDArray[np.uint8], float]:
    """Inpaint only the occluded hole behind the subject (pad=0)."""
    if not request.settings.inpaint_bg:
        bg_rgb, _ = _blackout_subject(scene.rgb, scene.alpha)
        return bg_rgb, 0.0

    request.step("inpaint")
    request.publish("inpainting", 12)
    start = time.perf_counter()
    try:
        bg_rgb = runner.inpainter.inpaint(scene.rgb, hole_mask, request.device)
    finally:
        runner.inpainter.unload()
    return bg_rgb, round(time.perf_counter() - start, 3)


def _predict_moge_inpainted(
    runner: LayeredRunner,
    scene: _SceneInputs,
    bg_rgb: npt.NDArray[np.uint8],
    hole_mask: npt.NDArray[np.uint8],
    request: ReconstructRequest,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
    float,
]:
    """Run two-pass unpadded MoGe-3 on hole-inpainted BG and original FG."""
    request.step("predict_bg")
    request.publish("predicting_bg", 28)
    t_bg0 = time.perf_counter()
    bg_pts_raw, _ = runner.foreground.predict(
        bg_rgb, scene.focal, request.device
    )
    t_bg = round(time.perf_counter() - t_bg0, 3)

    request.step("predict_fg")
    request.publish("predicting_fg", 45)
    t_fg0 = time.perf_counter()
    fg_pts, fg_nrm = runner.foreground.predict(
        scene.rgb, scene.focal, request.device
    )
    t_fg = round(time.perf_counter() - t_fg0, 3)

    bg_pts, bg_nrm = align_moge_background(
        MogeBgAlignInput(
            bg_pts=bg_pts_raw,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            hole_mask=hole_mask,
            focal_px=scene.focal,
            pad=0,
        )
    )
    return bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg, t_fg


def _predict_moge_cutout(
    runner: LayeredRunner,
    scene: _SceneInputs,
    request: ReconstructRequest,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
    float,
]:
    """Run single-pass MoGe-3 when background hole inpainting is disabled."""
    request.step("predict_bg")
    request.publish("predicting_bg", 28)
    t0 = time.perf_counter()
    fg_pts, fg_nrm = runner.foreground.predict(
        scene.rgb, scene.focal, request.device
    )
    t_bg = round(time.perf_counter() - t0, 3)
    request.step("predict_fg")
    request.publish("predicting_fg", 45)
    return fg_pts, fg_nrm, fg_pts, fg_nrm, t_bg, 0.0


def _predict_moge_geometry(
    runner: LayeredRunner,
    scene: _SceneInputs,
    bg_rgb: npt.NDArray[np.uint8],
    hole_mask: npt.NDArray[np.uint8],
    request: ReconstructRequest,
) -> _MogeGeometry:
    """Predict MoGe-3 BG/FG geometry, unload MoGe-3, and clean FG edges."""
    try:
        if request.settings.inpaint_bg:
            bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg, t_fg = (
                _predict_moge_inpainted(
                    runner, scene, bg_rgb, hole_mask, request
                )
            )
            bg_alpha = np.ones(scene.rgb.shape[:2], dtype=np.float32)
        else:
            bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg, t_fg = _predict_moge_cutout(
                runner, scene, request
            )
            bg_alpha = (scene.alpha <= 0.5).astype(np.float32)
    finally:
        runner.foreground.unload()

    clean_pts, clean_nrm = clean_foreground_edge_depth(
        fg_pts, fg_nrm, scene.alpha
    )
    fg_rgb = decontaminate_edge_colors(scene.rgb, scene.alpha)
    return _MogeGeometry(
        bg_rgb=bg_rgb,
        bg_alpha=bg_alpha,
        bg_pts=bg_pts,
        bg_nrm=bg_nrm,
        fg_rgb=fg_rgb,
        clean_pts=clean_pts,
        clean_nrm=clean_nrm,
        hole_mask=hole_mask,
        t_bg=t_bg,
        t_fg=t_fg,
    )


def _run_sam3d_completion(
    runner: LayeredRunner,
    scene: _SceneInputs,
    clean_pts: npt.NDArray[np.float32],
    request: ReconstructRequest,
) -> tuple[Sam3DPrediction, float]:
    """Run sequential SAM 3D 3DGS prediction and immediately unload."""
    request.step("complete_360")
    request.publish("completing_360", 60)
    binary_mask = ((scene.alpha >= 0.5).astype(np.uint8) * 255).astype(np.uint8)
    start = time.perf_counter()
    try:
        prediction = runner.sam3d.predict(
            scene.rgb, binary_mask, clean_pts, scene.focal, request.device
        )
    finally:
        runner.sam3d.unload()
    return prediction, round(time.perf_counter() - start, 3)


def _run_sam3d_body_completion(
    runner: LayeredRunner,
    scene: _SceneInputs,
    request: ReconstructRequest,
) -> tuple[Sam3DBodyPrediction, float]:
    """Run sequential SAM 3D Body (MHR) prediction and unload weights."""
    request.step("complete_360")
    request.publish("completing_360", 60)
    binary_mask = ((scene.alpha >= 0.5).astype(np.uint8) * 255).astype(np.uint8)
    start = time.perf_counter()
    try:
        prediction = runner.sam3d_body.predict(
            scene.rgb, binary_mask, scene.focal, request.device
        )
    finally:
        runner.sam3d_body.unload()
    return prediction, round(time.perf_counter() - start, 3)


def _run_lhmpp_completion(
    runner: LayeredRunner,
    scene: _SceneInputs,
    request: ReconstructRequest,
) -> tuple[LhmppPrediction, float]:
    """Run sequential pure-PyTorch LHM++ prediction and unload weights."""
    request.step("complete_360")
    request.publish("completing_360", 60)
    binary_mask = ((scene.alpha >= 0.5).astype(np.uint8) * 255).astype(np.uint8)
    start = time.perf_counter()
    try:
        prediction = runner.lhmpp.predict(
            scene.rgb, binary_mask, scene.focal, request.device
        )
    finally:
        runner.lhmpp.unload()
    return prediction, round(time.perf_counter() - start, 3)


def _run_hunyuan3d_completion(
    runner: LayeredRunner,
    scene: _SceneInputs,
    request: ReconstructRequest,
) -> tuple[Hunyuan3DPrediction, float]:
    """Run sequential pure-PyTorch Hunyuan3D shape+paint and unload."""
    request.step("complete_360")
    request.publish("completing_360", 60)
    binary_mask = ((scene.alpha >= 0.5).astype(np.uint8) * 255).astype(np.uint8)
    start = time.perf_counter()
    try:
        prediction = runner.hunyuan3d.predict(
            scene.rgb, binary_mask, scene.focal, request.device
        )
    finally:
        runner.hunyuan3d.unload()
    return prediction, round(time.perf_counter() - start, 3)


def _empty_gaussians(device: torch.device) -> Gaussians3D:
    """Return an empty ``Gaussians3D`` container on ``device``."""
    return Gaussians3D(
        mean_vectors=torch.empty((1, 0, 3), dtype=torch.float32, device=device),
        singular_values=torch.empty(
            (1, 0, 3), dtype=torch.float32, device=device
        ),
        quaternions=torch.empty((1, 0, 4), dtype=torch.float32, device=device),
        colors=torch.empty((1, 0, 3), dtype=torch.float32, device=device),
        opacities=torch.empty((1, 0), dtype=torch.float32, device=device),
    )


def _lift_optional_bg(
    runner: LayeredRunner,
    scene: _SceneInputs,
    geom: _MogeGeometry,
    bg_budget: int,
) -> Gaussians3D | None:
    """Lift MoGe background when visible BG pixels exist."""
    if not np.any(geom.bg_alpha >= 0.5):
        return None
    height, width = scene.rgb.shape[:2]
    bg_lift = ForegroundLiftInput(
        geom.bg_rgb,
        geom.bg_alpha,
        geom.bg_pts,
        geom.bg_nrm,
        scene.focal,
        runner.fg_config,
        ndc_size=(float(width), float(height)),
    )
    return _lift_moge_background(bg_lift, bg_budget)


_CompletionPred = (
    Sam3DPrediction
    | Sam3DBodyPrediction
    | LhmppPrediction
    | Hunyuan3DPrediction
)


def _fuse_and_push_bg(
    runner: LayeredRunner,
    scene: _SceneInputs,
    geom: _MogeGeometry,
    completion: _CompletionPred,
    request: ReconstructRequest,
) -> tuple[Subject360FuseResult, Gaussians3D, float]:
    """Align/fuse MoGe-3 front + 360° back and push in-hole BG behind 360°."""
    request.step("fuse")
    request.publish("fusing", 80)
    start = time.perf_counter()
    height, width = scene.rgb.shape[:2]
    bg_budget = min(200_000, max(0, round(request.limit * 0.25)))
    raw_bg_g = _lift_optional_bg(runner, scene, geom, bg_budget)
    bg_count = 0 if raw_bg_g is None else int(raw_bg_g.mean_vectors.shape[1])
    subject_budget = max(1, request.limit - min(bg_budget, bg_count))
    if isinstance(completion, Hunyuan3DPrediction):
        fused = fuse_moge_and_hunyuan3d(
            Hunyuan3DFuseInput(
                fg_rgb=geom.fg_rgb,
                alpha=scene.alpha,
                clean_pts=geom.clean_pts,
                focal_px=scene.focal,
                pred=completion,
                subject_budget=subject_budget,
                device=request.device,
            )
        )
    elif isinstance(completion, LhmppPrediction):
        fused = fuse_moge_and_lhmpp(
            LhmppFuseInput(
                fg_rgb=geom.fg_rgb,
                alpha=scene.alpha,
                clean_pts=geom.clean_pts,
                focal_px=scene.focal,
                lhmpp_pred=completion,
                subject_budget=subject_budget,
                device=request.device,
            )
        )
    elif isinstance(completion, Sam3DBodyPrediction):
        fused = fuse_moge_and_mhr(
            Person360FuseInput(
                fg_rgb=geom.fg_rgb,
                alpha=scene.alpha,
                clean_pts=geom.clean_pts,
                clean_nrm=geom.clean_nrm,
                focal_px=scene.focal,
                body_pred=completion,
                fg_config=runner.fg_config,
                subject_budget=subject_budget,
            )
        )
    else:
        fused = fuse_moge_and_sam3d(
            Subject360FuseInput(
                geom.fg_rgb,
                scene.alpha,
                geom.clean_pts,
                geom.clean_nrm,
                scene.focal,
                completion,
                runner.fg_config,
                subject_budget,
            )
        )
    if raw_bg_g is None:
        raw_bg_g = _empty_gaussians(fused.subject_ndc.mean_vectors.device)
    camera_xy = (width / (2.0 * scene.focal), height / (2.0 * scene.focal))
    bg_g = (
        push_in_hole_bg_behind_fg(
            raw_bg_g, fused.subject_ndc, geom.hole_mask, camera_xy
        )
        if request.settings.inpaint_bg
        else raw_bg_g
    )
    return fused, bg_g, round(time.perf_counter() - start, 3)


def _pack_and_retain(
    fused: Subject360FuseResult,
    bg_g: Gaussians3D,
    dims: tuple[int, int, float],
    request: ReconstructRequest,
) -> tuple[dict[str, int | float], int, float]:
    """Retain unbudgeted merged Gaussians for PLY and pack contiguous .splat."""
    width, height, focal = dims
    request.step("pack")
    request.publish("packing", 92)
    start = time.perf_counter()
    merged = merge_gaussians(fused.subject_ndc, bg_g)
    retain_gaussians(merged, request.splat_out.with_suffix(".pt"))
    retained_subject_splats = int(fused.subject_ndc.mean_vectors.shape[1])
    camera_xy = (width / (2.0 * focal), height / (2.0 * focal))
    pack_meta = pack_subject360_scene(
        fused.subject_ndc,
        bg_g,
        request.splat_out,
        min(request.limit, 1_000_000),
        camera_xy,
    )
    spv1_meta = pack_gaussians_to_spv1(
        merged,
        request.splat_out.with_suffix(".spv1"),
        (focal, (height, width)),
        options=Spv1PackOptions(
            limit=request.limit,
            ewa_filter=0.15,
            antialiased=True,
            subject_splats=retained_subject_splats,
        ),
    )
    pack_meta["splats"] = int(spv1_meta["splats"])
    pack_meta["subject_splats"] = int(spv1_meta["subject_splats"])
    pack_meta["sh_degree"] = 0
    pack_meta["antialiased"] = True
    pack_meta["ewa_filter"] = 0.15
    return (
        pack_meta,
        retained_subject_splats,
        round(time.perf_counter() - start, 3),
    )


def reconstruct_subject360(
    runner: LayeredRunner,
    request: ReconstructRequest,
) -> dict[str, Any]:
    """Run Subject 360° reconstruction with hole-only LaMa, MoGe-3, and SAM 3D.

    Args:
        runner: Configured ``LayeredRunner`` holding stage model instances.
        request: Reconstruction paths, mask settings, device, and callbacks.

    Returns:
        Scene metadata dict with ``orbit_mode="360"``, ``focus_center``,
        ``subject_splats``, ``retained_subject_splats``, and per-stage timings.
    """
    rgb_raw, focal = read_image(request.source)
    rgb = np.asarray(rgb_raw, dtype=np.uint8)
    height, width = rgb.shape[:2]
    alpha = postprocess_mask(
        _load_mask(request.mask_path, (height, width)), request.settings
    )
    hole_mask = dilate_inpaint_mask(alpha)
    scene = _SceneInputs(rgb=rgb, alpha=alpha, focal=focal)

    bg_rgb, t_inpaint = _run_hole_inpaint(runner, scene, hole_mask, request)
    geom = _predict_moge_geometry(runner, scene, bg_rgb, hole_mask, request)
    engine = request.subject360_engine
    completion: _CompletionPred
    if engine == "hunyuan3d":
        completion, t_complete = _run_hunyuan3d_completion(
            runner, scene, request
        )
    elif engine == "lhmpp":
        completion, t_complete = _run_lhmpp_completion(runner, scene, request)
    elif engine == "body":
        completion, t_complete = _run_sam3d_body_completion(
            runner, scene, request
        )
    elif engine == "objects":
        completion, t_complete = _run_sam3d_completion(
            runner, scene, geom.clean_pts, request
        )
    else:
        raise ValueError(
            f"Unknown subject360_engine: {engine!r} "
            "(expected 'hunyuan3d', 'lhmpp', 'body', or 'objects')."
        )
    fused, bg_g, t_fuse = _fuse_and_push_bg(
        runner, scene, geom, completion, request
    )
    pack_meta, retained_subject, t_pack = _pack_and_retain(
        fused, bg_g, (width, height, focal), request
    )
    return {
        **pack_meta,
        "engine": engine,
        "retained_subject_splats": retained_subject,
        "width": width,
        "height": height,
        "focal": focal,
        "backend": request.device.type,
        "mode": "subject360",
        "orbit_mode": "360",
        "focus_center": [float(v) for v in fused.focus_center],
        "timings": {
            "inpaint": t_inpaint,
            "predict_bg": geom.t_bg,
            "predict_fg": geom.t_fg,
            "complete_360": t_complete,
            "fuse": t_fuse,
            "pack": t_pack,
        },
    }
