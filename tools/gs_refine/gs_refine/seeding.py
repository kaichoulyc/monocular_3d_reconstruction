"""Inter-round MoGe-2 depth-lifted disocclusion hole seeding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gs_refine.config import GaussianParams, NovelRender, RefineConfig
from gs_refine.geom import MogeGeometryModel
from gs_refine.init import PointLiftInput, build_gaussians_from_points

__all__ = [
    "SeedHoleRequest",
    "align_inverse_depth",
    "detect_hole_mask",
    "seed_hole_gaussians",
]

_HOLE_ALPHA_THRESH = 0.5
_MIN_HOLE_RATIO = 0.005
_CONFIDENT_ALPHA_THRESH = 0.85
_MIN_CONFIDENT_RATIO = 0.05
_MIN_DEPTH = 1e-4
_SEED_OPACITY = 0.8
_SEED_OPACITY_LOGIT = math.log(_SEED_OPACITY / (1.0 - _SEED_OPACITY))
_HUBER_ITERS = 8
_MAX_SH_DEGREE = 3


@dataclass(frozen=True)
class SeedHoleRequest:
    """Input bundle for inter-round disocclusion hole Gaussian seeding.

    Attributes:
        renders: Novel-view renders with optional Difix ``fixed_rgb`` images.
        params: Existing world-space ``GaussianParams`` state.
        focal_px: Isotropic pinhole focal length in pixels.
        moge: ``MogeGeometryModel`` used once across qualifying views.
        config: Pipeline configuration (``sh_degree``, ``max_splats``).
        device: Target PyTorch device for MoGe-2 inference.
    """

    renders: list[NovelRender]
    params: GaussianParams
    focal_px: float
    moge: MogeGeometryModel
    config: RefineConfig
    device: torch.device


@dataclass(frozen=True)
class _SeedContext:
    """Internal parameter bundle for per-view hole Gaussian lifting."""

    focal_px: float
    sh_degree: int
    moge_device: torch.device
    target_device: torch.device


def detect_hole_mask(
    alpha: NDArray[np.float32],
    threshold: float = _HOLE_ALPHA_THRESH,
) -> NDArray[np.bool_]:
    """Detect low-alpha disocclusion hole pixels in a novel render.

    Args:
        alpha: Accumulated opacity map of shape ``(H, W)`` in ``[0, 1]``.
        threshold: Opacity cutoff below which pixels count as holes.

    Returns:
        Boolean mask of shape ``(H, W)`` where finite ``alpha < threshold``.

    Raises:
        ValueError: If ``alpha`` is not 2D or ``threshold`` is non-finite.
    """
    if alpha.ndim != 2:
        raise ValueError("alpha must be a 2D (H, W) array.")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite.")
    return np.asarray(np.isfinite(alpha) & (alpha < threshold), dtype=bool)


def _solve_weighted_affine(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, float] | None:
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return None
    x_mean = float(np.sum(weights * x) / w_sum)
    y_mean = float(np.sum(weights * y) / w_sum)
    dx = x - x_mean
    dy = y - y_mean
    denom = float(np.sum(weights * dx * dx))
    if denom <= 1e-18:
        return None
    slope = float(np.sum(weights * dx * dy) / denom)
    shift = y_mean - slope * x_mean
    return slope, shift


def _huber_step(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    fit: tuple[float, float],
    y_scale: float,
) -> tuple[tuple[float, float] | None, bool]:
    slope, shift = fit
    res = y - (slope * x + shift)
    abs_res = np.abs(res)
    mad = float(np.median(np.abs(res - np.median(res))))
    delta = max(1.4826 * mad, 1e-4 * y_scale)
    weights = np.where(
        abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-12)
    )
    next_fit = _solve_weighted_affine(x, y, weights)
    if next_fit is None:
        return None, True
    converged = (
        abs(next_fit[0] - slope) < 1e-7 and abs(next_fit[1] - shift) < 1e-7
    )
    return next_fit, converged


def _fit_affine_huber(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float] | None:
    if float(np.std(x)) < 1e-7:
        x_med = float(np.median(x))
        y_med = float(np.median(y))
        if x_med <= 0.0 or y_med <= 0.0:
            return None
        return y_med / x_med, 0.0

    fit = _solve_weighted_affine(x, y, np.ones_like(x))
    if fit is None:
        return None
    y_scale = max(float(np.median(np.abs(y))), 1e-6)
    for _ in range(_HUBER_ITERS):
        next_fit, converged = _huber_step(x, y, fit, y_scale)
        if next_fit is None:
            break
        fit = next_fit
        if converged:
            break
    slope, shift = fit
    valid = math.isfinite(slope) and math.isfinite(shift) and slope > 0.0
    return fit if valid else None


def _apply_clamped_alignment(
    moge_z: NDArray[np.float32],
    fit: tuple[float, float],
    bounds: tuple[float, float],
) -> NDArray[np.float32]:
    slope, shift = fit
    z_low, z_high = bounds
    aligned = np.full(moge_z.shape, np.nan, dtype=np.float32)
    valid_moge = np.isfinite(moge_z) & (moge_z > _MIN_DEPTH)
    if not np.any(valid_moge):
        return aligned
    inv_moge = 1.0 / moge_z[valid_moge].astype(np.float64)
    inv_aligned = np.clip(slope * inv_moge + shift, 1.0 / z_high, 1.0 / z_low)
    z_clamped = np.clip(
        (1.0 / inv_aligned).astype(np.float32),
        np.float32(z_low),
        np.float32(z_high),
    )
    aligned[valid_moge] = z_clamped
    return aligned


def _valid_confident_mask(
    moge_z: NDArray[np.float32],
    rendered_z: NDArray[np.float32],
    confident_mask: NDArray[np.bool_],
) -> NDArray[np.bool_] | None:
    if (
        moge_z.ndim != 2
        or rendered_z.shape != moge_z.shape
        or confident_mask.shape != moge_z.shape
    ):
        raise ValueError(
            "moge_z, rendered_z, and confident_mask shapes must match 2D."
        )
    if moge_z.size == 0:
        return None
    valid_conf = (
        confident_mask.astype(bool, copy=False)
        & np.isfinite(moge_z)
        & (moge_z > _MIN_DEPTH)
        & np.isfinite(rendered_z)
        & (rendered_z > _MIN_DEPTH)
    )
    if float(np.count_nonzero(valid_conf)) / float(moge_z.size) < (
        _MIN_CONFIDENT_RATIO
    ):
        return None
    return np.asarray(valid_conf, dtype=bool)


def align_inverse_depth(
    moge_z: NDArray[np.float32],
    rendered_z: NDArray[np.float32],
    confident_mask: NDArray[np.bool_],
) -> NDArray[np.float32] | None:
    """Align MoGe-2 inverse depth to confident rendered expected depth.

    Fits a robust Huber affine relation ``1/z_aligned = a * (1/z_moge) + b``
    with ``a > 0`` on confident pixels (``>= 5%`` valid) and clamps depth to
    ``[0.5 * min_conf_z, 2.0 * max_conf_z]``.

    Args:
        moge_z: Predicted MoGe-2 depth map of shape ``(H, W)``.
        rendered_z: Rendered expected depth map of shape ``(H, W)``.
        confident_mask: Boolean mask ``(H, W)`` of confident rendered pixels.

    Returns:
        Aligned float32 depth map ``(H, W)`` or ``None`` if alignment fails.
    """
    valid_conf = _valid_confident_mask(moge_z, rendered_z, confident_mask)
    if valid_conf is None:
        return None
    inv_moge_conf = 1.0 / moge_z[valid_conf].astype(np.float64)
    inv_rend_conf = 1.0 / rendered_z[valid_conf].astype(np.float64)
    fit = _fit_affine_huber(inv_moge_conf, inv_rend_conf)
    if fit is None:
        return None
    z_conf = rendered_z[valid_conf].astype(np.float64)
    z_low = max(_MIN_DEPTH, 0.5 * float(np.min(z_conf)))
    z_high = max(z_low, 2.0 * float(np.max(z_conf)))
    return _apply_clamped_alignment(moge_z, fit, (z_low, z_high))


def _validate_seed_inputs(
    params: GaussianParams,
    focal_px: float,
    config: RefineConfig,
) -> None:
    if not math.isfinite(focal_px) or focal_px <= 0.0:
        raise ValueError(f"focal_px must be finite and > 0, got {focal_px}.")
    if config.sh_degree < 0 or config.sh_degree > _MAX_SH_DEGREE:
        raise ValueError(f"sh_degree must be in 0..3, got {config.sh_degree}.")
    if config.max_splats < 0:
        raise ValueError("max_splats must be non-negative.")
    k_rest = (config.sh_degree + 1) ** 2 - 1
    n_pts = params.means.shape[0]
    valid_shapes = (
        params.means.shape == (n_pts, 3),
        params.quats.shape == (n_pts, 4),
        params.log_scales.shape == (n_pts, 3),
        params.opacity_logits.shape == (n_pts,),
        params.sh0.shape == (n_pts, 1, 3),
        params.sh_n.shape == (n_pts, k_rest, 3),
    )
    if not all(valid_shapes):
        raise ValueError("GaussianParams tensor shapes are inconsistent.")


def _select_qualifying_views(
    renders: list[NovelRender],
) -> list[tuple[NovelRender, NDArray[np.bool_]]]:
    qualifying: list[tuple[NovelRender, NDArray[np.bool_]]] = []
    for render in renders:
        if render.alpha.ndim != 2 or render.depth.shape != render.alpha.shape:
            raise ValueError(
                "render.alpha and render.depth must have matching 2D shape."
            )
        if render.pose.world_to_cam.shape != (4, 4):
            raise ValueError("pose.world_to_cam must have shape (4, 4).")
        if render.fixed_rgb is None or render.alpha.size == 0:
            continue
        if (
            render.fixed_rgb.shape != (*render.alpha.shape, 3)
            or render.fixed_rgb.dtype != np.uint8
        ):
            raise ValueError(
                "render.fixed_rgb must be uint8 with shape (H, W, 3)."
            )
        hole_mask = detect_hole_mask(render.alpha, threshold=_HOLE_ALPHA_THRESH)
        hole_ratio = float(np.count_nonzero(hole_mask)) / float(hole_mask.size)
        if hole_ratio >= _MIN_HOLE_RATIO:
            qualifying.append((render, hole_mask))
    return qualifying


def _cam_to_world_transform(
    world_to_cam: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    if not np.isfinite(world_to_cam).all():
        raise ValueError("pose.world_to_cam must be finite.")
    try:
        cam_to_world = np.linalg.inv(world_to_cam.astype(np.float64))
    except np.linalg.LinAlgError as exc:
        raise ValueError("pose.world_to_cam must be invertible.") from exc
    rot_mat = cam_to_world[:3, :3]
    if float(np.linalg.det(rot_mat)) <= 0.0:
        raise ValueError("pose.world_to_cam rotation must be right-handed.")
    quat_xyzw = Rotation.from_matrix(rot_mat).as_quat().astype(np.float32)
    quat_wxyz = np.asarray(quat_xyzw[[3, 0, 1, 2]], dtype=np.float32)
    return (
        np.asarray(rot_mat, dtype=np.float32),
        np.asarray(cam_to_world[:3, 3], dtype=np.float32),
        quat_wxyz,
    )


def _quat_mul_wxyz(q_left: torch.Tensor, q_right: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q_left.unbind(dim=-1)
    w2, x2, y2, z2 = q_right.unbind(dim=-1)
    out = torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )
    norms = torch.linalg.norm(out, dim=-1, keepdim=True).clamp_min(1e-8)
    return cast(torch.Tensor, out / norms)


def _unproject_hole_pixels(
    valid_hole: NDArray[np.bool_],
    aligned_z: NDArray[np.float32],
    focal_px: float,
) -> tuple[NDArray[np.float32], NDArray[np.intp], NDArray[np.intp]]:
    height, width = aligned_z.shape
    ys, xs = np.nonzero(valid_hole)
    ray_x = (xs.astype(np.float32) + 0.5 - width * 0.5) / focal_px
    ray_y = (ys.astype(np.float32) + 0.5 - height * 0.5) / focal_px
    z_hole = aligned_z[ys, xs].astype(np.float32)
    pts_cam = np.stack(
        [ray_x * z_hole, ray_y * z_hole, z_hole], axis=-1
    ).astype(np.float32)
    return pts_cam, ys, xs


def _lift_view_holes(
    render: NovelRender,
    hole_mask: NDArray[np.bool_],
    aligned_z: NDArray[np.float32],
    moge_nrm: NDArray[np.float32],
    ctx: _SeedContext,
) -> GaussianParams | None:
    assert render.fixed_rgb is not None
    valid_hole = hole_mask & np.isfinite(aligned_z) & (aligned_z > _MIN_DEPTH)
    if not np.any(valid_hole):
        return None
    pts_cam, ys, xs = _unproject_hole_pixels(
        valid_hole, aligned_z, ctx.focal_px
    )
    batch = PointLiftInput(
        points_3d=pts_cam,
        normals=moge_nrm[ys, xs].astype(np.float32),
        rgb=render.fixed_rgb[ys, xs],
        focal_px=ctx.focal_px,
        sh_degree=ctx.sh_degree,
        radius_scale=1.0,
    )
    cam_g = build_gaussians_from_points(batch, ctx.target_device)
    r_c2w, t_c2w, q_c2w = _cam_to_world_transform(render.pose.world_to_cam)
    r_t = torch.from_numpy(r_c2w).to(ctx.target_device)
    t_t = torch.from_numpy(t_c2w).to(ctx.target_device)
    q_t = torch.from_numpy(q_c2w).to(ctx.target_device).unsqueeze(0)
    return GaussianParams(
        means=cam_g.means @ r_t.T + t_t,
        quats=_quat_mul_wxyz(q_t, cam_g.quats),
        log_scales=cam_g.log_scales,
        opacity_logits=torch.full(
            (pts_cam.shape[0],),
            _SEED_OPACITY_LOGIT,
            dtype=torch.float32,
            device=ctx.target_device,
        ),
        sh0=cam_g.sh0,
        sh_n=cam_g.sh_n,
    )


def _process_single_view(
    render: NovelRender,
    hole_mask: NDArray[np.bool_],
    moge: MogeGeometryModel,
    ctx: _SeedContext,
) -> GaussianParams | None:
    assert render.fixed_rgb is not None
    moge_pts, moge_nrm = moge.predict(
        render.fixed_rgb, ctx.focal_px, ctx.moge_device
    )
    expected_shape = (*render.alpha.shape, 3)
    if moge_pts.shape != expected_shape or moge_nrm.shape != expected_shape:
        raise ValueError("MoGe output shape does not match render size.")
    confident = np.isfinite(render.alpha) & (
        render.alpha >= _CONFIDENT_ALPHA_THRESH
    )
    aligned_z = align_inverse_depth(moge_pts[..., 2], render.depth, confident)
    if aligned_z is None:
        return None
    return _lift_view_holes(render, hole_mask, aligned_z, moge_nrm, ctx)


def _collect_candidates_inner(
    qualifying: list[tuple[NovelRender, NDArray[np.bool_]]],
    moge: MogeGeometryModel,
    ctx: _SeedContext,
) -> list[GaussianParams]:
    chunks: list[GaussianParams] = []
    for render, hole_mask in qualifying:
        chunk = _process_single_view(render, hole_mask, moge, ctx)
        if chunk is not None:
            chunks.append(chunk)
    return chunks


def _collect_view_candidates(
    qualifying: list[tuple[NovelRender, NDArray[np.bool_]]],
    moge: MogeGeometryModel,
    ctx: _SeedContext,
) -> list[GaussianParams]:
    try:
        return _collect_candidates_inner(qualifying, moge, ctx)
    finally:
        moge.unload()


def _concat_gaussians(
    chunks: list[GaussianParams],
    grad_template: GaussianParams | None = None,
) -> GaussianParams:
    with torch.no_grad():
        merged = GaussianParams(
            means=torch.cat([c.means for c in chunks], dim=0),
            quats=torch.cat([c.quats for c in chunks], dim=0),
            log_scales=torch.cat([c.log_scales for c in chunks], dim=0),
            opacity_logits=torch.cat([c.opacity_logits for c in chunks], dim=0),
            sh0=torch.cat([c.sh0 for c in chunks], dim=0),
            sh_n=torch.cat([c.sh_n for c in chunks], dim=0),
        )
    if grad_template is not None:
        merged.means.requires_grad_(grad_template.means.requires_grad)
        merged.quats.requires_grad_(grad_template.quats.requires_grad)
        merged.log_scales.requires_grad_(grad_template.log_scales.requires_grad)
        merged.opacity_logits.requires_grad_(
            grad_template.opacity_logits.requires_grad
        )
        merged.sh0.requires_grad_(grad_template.sh0.requires_grad)
        merged.sh_n.requires_grad_(grad_template.sh_n.requires_grad)
    return merged


def _subsample_gaussians(
    candidates: GaussianParams, limit: int
) -> GaussianParams:
    total = int(candidates.means.shape[0])
    if total <= limit:
        return candidates
    idx_np = np.linspace(0, total - 1, limit, dtype=np.int64)
    idx = torch.from_numpy(idx_np).to(
        device=candidates.means.device, dtype=torch.long
    )
    return GaussianParams(
        means=candidates.means[idx],
        quats=candidates.quats[idx],
        log_scales=candidates.log_scales[idx],
        opacity_logits=candidates.opacity_logits[idx],
        sh0=candidates.sh0[idx],
        sh_n=candidates.sh_n[idx],
    )


def seed_hole_gaussians(request: SeedHoleRequest) -> tuple[GaussianParams, int]:
    """Seed world-space Gaussians into disocclusion holes of novel renders.

    Args:
        request: Bundled renders, current Gaussians, camera focal length,
            MoGe-2 wrapper, pipeline config, and inference device.

    Returns:
        Tuple ``(updated_params, num_added)`` with seeded splats appended.
    """
    _validate_seed_inputs(request.params, request.focal_px, request.config)
    headroom = request.config.max_splats - int(request.params.means.shape[0])
    qualifying = (
        _select_qualifying_views(request.renders)
        if headroom > 0 and request.renders
        else []
    )
    if not qualifying:
        return request.params, 0
    ctx = _SeedContext(
        focal_px=request.focal_px,
        sh_degree=request.config.sh_degree,
        moge_device=request.device,
        target_device=request.params.means.device,
    )
    chunks = _collect_view_candidates(qualifying, request.moge, ctx)
    if not chunks:
        return request.params, 0
    candidates = _subsample_gaussians(_concat_gaussians(chunks), headroom)
    updated = _concat_gaussians(
        [request.params, candidates], grad_template=request.params
    )
    return updated, int(candidates.means.shape[0])
