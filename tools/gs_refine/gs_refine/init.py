"""Stage 2 metric OpenCV camera-space Gaussian warm-start."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gs_refine.config import GaussianParams, GeometryData, RefineConfig

_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_FOOTPRINT_FACTOR = 1.25
_NORMAL_THICKNESS_RATIO = 0.15
_MAX_GRAZING_STRETCH = 4.0
_MIN_RADIUS = 1e-6
_MAX_RADIUS = 10.0
_INIT_OPACITY = 0.9
_INIT_OPACITY_LOGIT = math.log(_INIT_OPACITY / (1.0 - _INIT_OPACITY))
_MAX_SH_DEGREE = 3
_DEFAULT_NORMAL = np.array([0.0, 0.0, -1.0], dtype=np.float32)
_DEFAULT_VIEW = np.array([0.0, 0.0, 1.0], dtype=np.float32)


@dataclass(frozen=True)
class PointLiftInput:
    """Flattened valid 3D points, normals, colors, and lifting parameters.

    Attributes:
        points_3d: Camera-space 3D points of shape ``(N, 3)``.
        normals: Surface normals of shape ``(N, 3)``.
        rgb: sRGB uint8 colors of shape ``(N, 3)``.
        focal_px: Isotropic camera focal length in pixels.
        sh_degree: Maximum spherical harmonics degree in ``0..3``.
        radius_scale: Footprint multiplier (e.g. from subsampling).
    """

    points_3d: NDArray[np.float32]
    normals: NDArray[np.float32]
    rgb: NDArray[np.uint8]
    focal_px: float
    sh_degree: int = 3
    radius_scale: float = 1.0


def rgb_to_sh0(srgb_01: torch.Tensor) -> torch.Tensor:
    """Convert sRGB colors in ``[0, 1]`` to degree-0 SH coefficients.

    Args:
        srgb_01: Floating-point sRGB tensor with values in ``[0, 1]``.

    Returns:
        Degree-0 spherical harmonic coefficients matching ``srgb_01`` shape.
    """
    return (srgb_01 - 0.5) / _SH_C0


def _validate_sh_degree(sh_degree: int) -> int:
    if sh_degree < 0 or sh_degree > _MAX_SH_DEGREE:
        raise ValueError(f"sh_degree must be in 0..3, got {sh_degree}.")
    return (sh_degree + 1) ** 2 - 1


def _validate_focal(focal_px: float) -> None:
    if not math.isfinite(focal_px) or focal_px <= 0.0:
        raise ValueError(f"focal_px must be finite and > 0, got {focal_px}.")


def _normalize_rows(
    vectors: NDArray[np.float32],
    fallback: NDArray[np.float32],
) -> NDArray[np.float32]:
    finite = np.isfinite(vectors).all(axis=-1, keepdims=True)
    safe = np.where(finite, vectors, fallback)
    norms = np.linalg.norm(safe, axis=-1, keepdims=True)
    valid = finite & (norms > 1e-6)
    unit = np.where(valid, safe / np.maximum(norms, 1e-6), fallback)
    return np.asarray(unit, dtype=np.float32)


def _orient_normals(
    unit_normals: NDArray[np.float32],
    unit_views: NDArray[np.float32],
) -> NDArray[np.float32]:
    dots = np.sum(unit_normals * unit_views, axis=-1, keepdims=True)
    oriented = np.where(dots > 0.0, -unit_normals, unit_normals)
    return np.asarray(oriented, dtype=np.float32)


def _tangent_basis_from_normals(
    unit_normals: NDArray[np.float32],
    unit_views: NDArray[np.float32],
) -> NDArray[np.float32]:
    dots = np.sum(unit_normals * unit_views, axis=-1, keepdims=True)
    v_tan = unit_views - dots * unit_normals
    tan_norms = np.linalg.norm(v_tan, axis=-1, keepdims=True)
    use_x = np.abs(unit_normals[:, :1]) < 0.9
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ref = np.where(use_x, x_axis, y_axis)
    fb = _normalize_rows(
        (
            ref
            - np.sum(ref * unit_normals, axis=-1, keepdims=True) * unit_normals
        ).astype(np.float32),
        x_axis,
    )
    t1_raw = np.where(tan_norms > 1e-5, v_tan / np.maximum(tan_norms, 1e-6), fb)
    t2 = _normalize_rows(
        np.cross(unit_normals, t1_raw).astype(np.float32), y_axis
    )
    t1 = _normalize_rows(np.cross(t2, unit_normals).astype(np.float32), x_axis)
    return np.asarray(
        np.stack([t1, t2, unit_normals], axis=-1), dtype=np.float32
    )


def normals_to_quaternions(
    normals: NDArray[np.float32],
    view_dirs: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Build unit ``(w, x, y, z)`` quaternions from normals and view rays.

    Args:
        normals: Surface normals of shape ``(N, 3)``.
        view_dirs: Optional viewing rays from camera to points ``(N, 3)``.
            Defaults to ``[0, 0, 1]`` when omitted.

    Returns:
        Unit quaternions of shape ``(N, 4)`` in ``(w, x, y, z)`` order.
    """
    n_pts = normals.shape[0]
    if n_pts == 0:
        return np.zeros((0, 4), dtype=np.float32)
    raw_views = (
        np.broadcast_to(_DEFAULT_VIEW, (n_pts, 3)).copy()
        if view_dirs is None
        else view_dirs
    )
    unit_v = _normalize_rows(raw_views, _DEFAULT_VIEW)
    unit_n = _orient_normals(_normalize_rows(normals, _DEFAULT_NORMAL), unit_v)
    rot_mats = _tangent_basis_from_normals(unit_n, unit_v)
    quats_xyzw = Rotation.from_matrix(rot_mats).as_quat().astype(np.float32)
    quats_wxyz = np.asarray(quats_xyzw[:, [3, 0, 1, 2]], dtype=np.float32)
    norms = np.maximum(np.linalg.norm(quats_wxyz, axis=-1, keepdims=True), 1e-8)
    return np.asarray(quats_wxyz / norms, dtype=np.float32)


def _compute_log_scales(
    batch: PointLiftInput,
    unit_views: NDArray[np.float32],
) -> NDArray[np.float32]:
    unit_n = _normalize_rows(batch.normals, _DEFAULT_NORMAL)
    cos_theta = np.abs(np.sum(unit_n * unit_views, axis=-1))
    stretch = 1.0 / np.clip(cos_theta, 1.0 / _MAX_GRAZING_STRETCH, 1.0)
    z = np.maximum(batch.points_3d[:, 2], 1e-4)
    r_xy = (z / (2.0 * batch.focal_px)) * _FOOTPRINT_FACTOR * batch.radius_scale
    radii = np.stack(
        [r_xy * stretch, r_xy, _NORMAL_THICKNESS_RATIO * r_xy], axis=-1
    )
    return np.asarray(
        np.log(np.clip(radii, _MIN_RADIUS, _MAX_RADIUS)), dtype=np.float32
    )


def _empty_gaussians(k_rest: int, device: torch.device) -> GaussianParams:
    return GaussianParams(
        means=torch.zeros((0, 3), dtype=torch.float32, device=device),
        quats=torch.zeros((0, 4), dtype=torch.float32, device=device),
        log_scales=torch.zeros((0, 3), dtype=torch.float32, device=device),
        opacity_logits=torch.zeros((0,), dtype=torch.float32, device=device),
        sh0=torch.zeros((0, 1, 3), dtype=torch.float32, device=device),
        sh_n=torch.zeros((0, k_rest, 3), dtype=torch.float32, device=device),
    )


def build_gaussians_from_points(
    batch: PointLiftInput,
    device: torch.device,
) -> GaussianParams:
    """Lift flattened metric 3D points and normals into ``GaussianParams``.

    Args:
        batch: Validated 3D points, normals, sRGB colors, and lifting config.
        device: Target PyTorch device for output tensors.

    Returns:
        Initialized ``GaussianParams`` on ``device``.

    Raises:
        ValueError: If ``sh_degree`` is outside ``0..3`` or ``focal_px <= 0``.
    """
    k_rest = _validate_sh_degree(batch.sh_degree)
    _validate_focal(batch.focal_px)
    n_pts = batch.points_3d.shape[0]
    if n_pts == 0:
        return _empty_gaussians(k_rest, device)
    unit_views = _normalize_rows(batch.points_3d, _DEFAULT_VIEW)
    quats_np = normals_to_quaternions(batch.normals, unit_views)
    log_scales_np = _compute_log_scales(batch, unit_views)
    rgb_01 = torch.from_numpy(batch.rgb.astype(np.float32) / 255.0).to(device)
    sh0 = rgb_to_sh0(rgb_01).unsqueeze(1)
    return GaussianParams(
        means=torch.from_numpy(batch.points_3d.astype(np.float32)).to(device),
        quats=torch.from_numpy(quats_np).to(device),
        log_scales=torch.from_numpy(log_scales_np).to(device),
        opacity_logits=torch.full(
            (n_pts,), _INIT_OPACITY_LOGIT, dtype=torch.float32, device=device
        ),
        sh0=sh0,
        sh_n=torch.zeros(
            (n_pts, k_rest, 3), dtype=torch.float32, device=device
        ),
    )


def _extract_extra_layer(
    geom: GeometryData,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]] | None:
    if (
        geom.extra_points is None
        or geom.extra_normals is None
        or geom.extra_rgb is None
    ):
        return None
    pts = geom.extra_points
    nrm = geom.extra_normals
    rgb = geom.extra_rgb
    if pts.ndim < 2 or pts.shape[-1] != 3:
        raise ValueError("geom.extra_points must have trailing dimension 3.")
    if nrm.shape != pts.shape or rgb.shape != pts.shape:
        raise ValueError("GeometryData extra layer shapes are inconsistent.")
    pts_flat = pts.reshape(-1, 3).astype(np.float32, copy=False)
    nrm_flat = nrm.reshape(-1, 3).astype(np.float32, copy=False)
    rgb_flat = rgb.reshape(-1, 3)
    valid = (
        np.isfinite(pts_flat).all(axis=-1)
        & (pts_flat[:, 2] > 0.0)
        & np.isfinite(nrm_flat).all(axis=-1)
    )
    if not np.any(valid):
        return None
    return pts_flat[valid], nrm_flat[valid], rgb_flat[valid]


def _append_extra_layer(
    pts: NDArray[np.float32],
    nrm: NDArray[np.float32],
    rgb: NDArray[np.uint8],
    geom: GeometryData,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8]]:
    extra = _extract_extra_layer(geom)
    if extra is None:
        return pts, nrm, rgb
    return (
        np.concatenate([pts, extra[0]], axis=0),
        np.concatenate([nrm, extra[1]], axis=0),
        np.concatenate([rgb, extra[2]], axis=0),
    )


def _extract_valid_batch(
    geom: GeometryData,
    config: RefineConfig,
) -> PointLiftInput:
    if config.init_splats <= 0:
        raise ValueError(
            f"init_splats must be positive, got {config.init_splats}."
        )
    mask = (
        geom.valid_mask
        & np.isfinite(geom.points_3d).all(axis=-1)
        & (geom.points_3d[..., 2] > 0.0)
        & np.isfinite(geom.normals).all(axis=-1)
    )
    pts = geom.points_3d[mask].astype(np.float32, copy=False)
    nrm = geom.normals[mask].astype(np.float32, copy=False)
    rgb_src = geom.bg_init_rgb if geom.bg_init_rgb is not None else geom.rgb
    rgb = rgb_src[mask]
    pts, nrm, rgb = _append_extra_layer(pts, nrm, rgb, geom)
    n_valid = pts.shape[0]
    radius_scale = 1.0
    if n_valid > config.init_splats:
        rng = np.random.default_rng(config.seed)
        idx = np.sort(
            rng.choice(n_valid, size=config.init_splats, replace=False)
        )
        pts = pts[idx]
        nrm = nrm[idx]
        rgb = rgb[idx]
        radius_scale = math.sqrt(n_valid / float(config.init_splats))
    return PointLiftInput(
        points_3d=pts,
        normals=nrm,
        rgb=rgb,
        focal_px=geom.focal_px,
        sh_degree=config.sh_degree,
        radius_scale=radius_scale,
    )


def initialize_gaussians(
    geom: GeometryData,
    config: RefineConfig,
    device: torch.device,
) -> GaussianParams:
    """Warm-start metric OpenCV 3D Gaussians from Stage 1 geometry.

    Args:
        geom: Metric OpenCV camera-space scene geometry from Stage 1.
        config: Pipeline configuration specifying ``sh_degree`` and
            ``init_splats`` budget.
        device: Target PyTorch device for initialized tensors.

    Returns:
        Lifted ``GaussianParams`` subsampled to at most ``config.init_splats``.

    Raises:
        ValueError: If ``sh_degree``, ``init_splats``, or ``focal_px`` is
            invalid.
    """
    _validate_sh_degree(config.sh_degree)
    _validate_focal(geom.focal_px)
    batch = _extract_valid_batch(geom, config)
    return build_gaussians_from_points(batch, device)


def build_sky_gaussians(
    geom: GeometryData,
    config: RefineConfig,
    device: torch.device,
) -> GaussianParams | None:
    """Lift far-sphere protected sky Gaussians from ``GeometryData``.

    Returns ``None`` when no sky shell was synthesized.
    """
    if (
        geom.sky_points is None
        or geom.sky_normals is None
        or geom.sky_rgb is None
        or geom.sky_points.size == 0
    ):
        return None
    pts = geom.sky_points.reshape(-1, 3).astype(np.float32, copy=False)
    nrm = geom.sky_normals.reshape(-1, 3).astype(np.float32, copy=False)
    rgb = geom.sky_rgb.reshape(-1, 3)
    valid = (
        np.isfinite(pts).all(axis=-1)
        & (pts[:, 2] > 0.0)
        & np.isfinite(nrm).all(axis=-1)
    )
    pts, nrm, rgb = pts[valid], nrm[valid], rgb[valid]
    if pts.shape[0] == 0:
        return None
    sky_cap = max(1, min(80_000, config.init_splats // 6))
    radius_scale = 1.6
    if pts.shape[0] > sky_cap:
        rng = np.random.default_rng(config.seed + 7)
        idx = np.sort(rng.choice(pts.shape[0], size=sky_cap, replace=False))
        pts, nrm, rgb = pts[idx], nrm[idx], rgb[idx]
        radius_scale *= math.sqrt(valid.sum() / float(sky_cap))
    batch = PointLiftInput(
        points_3d=pts,
        normals=nrm,
        rgb=rgb,
        focal_px=geom.focal_px,
        sh_degree=config.sh_degree,
        radius_scale=radius_scale,
    )
    sky_g = build_gaussians_from_points(batch, device)
    logit = math.log(0.98 / 0.02)
    return GaussianParams(
        means=sky_g.means,
        quats=sky_g.quats,
        log_scales=sky_g.log_scales,
        opacity_logits=torch.full_like(sky_g.opacity_logits, logit),
        sh0=sky_g.sh0,
        sh_n=sky_g.sh_n,
    )


def concatenate_gaussians(
    first: GaussianParams, second: GaussianParams
) -> GaussianParams:
    """Concatenate two compatible ``GaussianParams`` bundles along dim 0.

    Args:
        first: Leading Gaussian parameter bundle.
        second: Trailing Gaussian parameter bundle on the same device and SH
            band count.

    Returns:
        Combined ``GaussianParams``.

    Raises:
        ValueError: If SH band counts or devices do not match.
    """
    if first.sh_n.shape[1] != second.sh_n.shape[1]:
        raise ValueError("Cannot concatenate Gaussians with different SH dims.")
    if first.means.device != second.means.device:
        raise ValueError("Cannot concatenate Gaussians on different devices.")
    return GaussianParams(
        means=torch.cat([first.means, second.means], dim=0),
        quats=torch.cat([first.quats, second.quats], dim=0),
        log_scales=torch.cat([first.log_scales, second.log_scales], dim=0),
        opacity_logits=torch.cat(
            [first.opacity_logits, second.opacity_logits], dim=0
        ),
        sh0=torch.cat([first.sh0, second.sh0], dim=0),
        sh_n=torch.cat([first.sh_n, second.sh_n], dim=0),
    )
