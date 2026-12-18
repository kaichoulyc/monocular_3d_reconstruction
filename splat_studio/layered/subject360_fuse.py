"""Metric alignment polish, front-shell culling, and Subject 360° fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import Gaussians3D, apply_transform
from splat_studio.layered.foreground import (
    ForegroundConfig,
    ForegroundLiftInput,
    lift_foreground_gaussians,
)
from splat_studio.layered.merge import merge_gaussians
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.sam3d_sparse import transform_gaussians_se3

_MIN_DEPTH = 1e-4
_MIN_OPACITY = 1.0 / 255.0
_SCALE_BOUNDS = (0.85, 1.18)
_MAX_ROT_RAD = math.radians(8.0)


@dataclass(frozen=True)
class Subject360FuseInput:
    """Inputs for fusing MoGe-3 front shell with SAM 3D 360° completion.

    Attributes:
        rgb: Edge-decontaminated ``(H, W, 3)`` uint8 RGB image.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        fg_pts: Metric OpenCV ``(H, W, 3)`` MoGe-3 foreground points.
        fg_nrm: Metric ``(H, W, 3)`` MoGe-3 surface normals.
        focal_px: Camera focal length in pixels.
        sam3d: Raw SAM 3D local Gaussians and PyTorch3D layout transform.
        fg_config: Foreground Gaussian lifting configuration.
        subject_budget: Maximum total splat budget allocated to the subject.
    """

    rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    fg_pts: npt.NDArray[np.float32]
    fg_nrm: npt.NDArray[np.float32]
    focal_px: float
    sam3d: Sam3DPrediction
    fg_config: ForegroundConfig
    subject_budget: int


@dataclass(frozen=True)
class Subject360FuseResult:
    """Output of Subject 360° metric alignment and front-shell fusion.

    Attributes:
        subject_ndc: Fused ``[moge_fg, sam3d_back]`` in NDC-scaled space.
        focus_center: Trimmed metric 3D centroid ``(cx, cy, cz)`` for orbit.
        moge_count: Number of lifted MoGe-3 front-shell Gaussians.
        sam3d_count: Number of surviving SAM 3D side/back Gaussians.
    """

    subject_ndc: Gaussians3D
    focus_center: tuple[float, float, float]
    moge_count: int
    sam3d_count: int


@dataclass(frozen=True)
class _SimilarityPose:
    """Bounded similarity transform around a fixed 3D pivot."""

    scale: float
    rotation: npt.NDArray[np.float64]
    translation: npt.NDArray[np.float64]
    pivot: npt.NDArray[np.float64]


@dataclass(frozen=True)
class _BinGridSpec:
    """2D subject-bbox binning geometry on the camera plane."""

    u0: float
    v0: float
    u_span: float
    v_span: float
    bw: int
    bh: int
    focal: float
    hw: tuple[int, int]


@dataclass(frozen=True)
class _FrontBins:
    """Matched visible-front point sets from image-plane bin aggregation."""

    src: npt.NDArray[np.float64]
    dst: npt.NDArray[np.float64]
    front_sam: npt.NDArray[np.float64]
    moge_pts: npt.NDArray[np.float64]


@dataclass(frozen=True)
class _CullContext:
    """Precomputed MoGe-3 depth, silhouette distance, and normal fields."""

    z_moge: npt.NDArray[np.float32]
    abs_nz: npt.NDArray[np.float32]
    d_rim: npt.NDArray[np.float32]
    sil_mask: npt.NDArray[np.bool_]
    eps_z: float
    rim_hi: float


def _valid_gaussian_mask(gaussians: Gaussians3D) -> torch.Tensor:
    """Return 1D boolean mask of valid finite, positive-depth/scale splats."""
    pos = gaussians.mean_vectors[0]
    scales = gaussians.singular_values[0]
    quats = gaussians.quaternions[0]
    colors = gaussians.colors[0]
    opac = gaussians.opacities[0].reshape(-1)
    return (
        torch.isfinite(pos).all(dim=-1)
        & torch.isfinite(scales).all(dim=-1)
        & torch.isfinite(quats).all(dim=-1)
        & torch.isfinite(colors).all(dim=-1)
        & torch.isfinite(opac)
        & (pos[:, 2] > _MIN_DEPTH)
        & (scales > 0.0).all(dim=-1)
        & (opac >= _MIN_OPACITY)
    )


def _mask_gaussians(gaussians: Gaussians3D, keep: torch.Tensor) -> Gaussians3D:
    """Slice all ``Gaussians3D`` tensors by a 1D boolean mask."""
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, keep],
        singular_values=gaussians.singular_values[:, keep],
        quaternions=gaussians.quaternions[:, keep],
        colors=gaussians.colors[:, keep],
        opacities=gaussians.opacities.reshape(1, -1)[:, keep],
    )


def transform_sam3d_to_opencv(sam3d: Sam3DPrediction) -> Gaussians3D:
    """Transform canonical SAM 3D Gaussians into metric OpenCV camera space.

    Args:
        sam3d: SAM 3D local Gaussians and PyTorch3D row-vector layout pose.

    Returns:
        Filtered ``Gaussians3D`` in metric OpenCV ``(+X right, +Y down, +Z)``.

    Raises:
        ValueError: If zero valid finite, positive-depth splats remain.
    """
    dev = sam3d.gaussians_local.mean_vectors.device
    dtype = sam3d.gaussians_local.mean_vectors.dtype
    flip = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=dev, dtype=dtype))
    rot_p3d = torch.as_tensor(
        np.asarray(sam3d.rotation, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(3, 3)
    trans_p3d = torch.as_tensor(
        np.asarray(sam3d.translation, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(3)
    scale_cv = torch.as_tensor(
        np.asarray(sam3d.scale, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(-1)
    transformed = transform_gaussians_se3(
        sam3d.gaussians_local, flip @ rot_p3d.T, flip @ trans_p3d, scale_cv
    )
    keep = _valid_gaussian_mask(transformed)
    if int(keep.sum().item()) == 0:
        raise ValueError("No valid SAM 3D Gaussians remain after filtering.")
    return _mask_gaussians(transformed, keep)


def _bin_coords(
    u: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    spec: _BinGridSpec,
) -> npt.NDArray[np.intp]:
    """Map continuous pixel coordinates into flattened subject-bbox bin IDs."""
    bu = np.clip(
        np.floor((u - spec.u0) / spec.u_span * (spec.bw - 1e-4)).astype(
            np.intp
        ),
        0,
        spec.bw - 1,
    )
    bv = np.clip(
        np.floor((v - spec.v0) / spec.v_span * (spec.bh - 1e-4)).astype(
            np.intp
        ),
        0,
        spec.bh - 1,
    )
    return bv * spec.bw + bu


def _group_moge_bins(
    moge_pts: npt.NDArray[np.float64],
    m_bid: npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Compute median MoGe-3 XYZ point per occupied bin ID."""
    order = np.argsort(m_bid)
    sorted_id = m_bid[order]
    unique_id, splits = np.unique(sorted_id, return_index=True)
    groups = np.split(moge_pts[order], splits[1:])
    medians = np.stack([np.median(g, axis=0) for g in groups], axis=0)
    return unique_id, medians


def _group_sam_front_bins(
    sam_pts: npt.NDArray[np.float64],
    s_bid: npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Select the 10th-percentile frontmost SAM 3D point per occupied bin."""
    order = np.argsort(s_bid)
    sorted_id = s_bid[order]
    unique_id, splits = np.unique(sorted_id, return_index=True)
    groups = np.split(sam_pts[order], splits[1:])
    picked = []
    for grp in groups:
        q10 = float(np.percentile(grp[:, 2], 10))
        picked.append(grp[int(np.argmin(np.abs(grp[:, 2] - q10)))])
    return unique_id, np.stack(picked, axis=0)


def _filter_front_pairs(
    m_ids: npt.NDArray[np.intp],
    m_med: npt.NDArray[np.float64],
    s_ids: npt.NDArray[np.intp],
    s_front: npt.NDArray[np.float64],
    moge_pts: npt.NDArray[np.float64],
) -> _FrontBins | None:
    """Intersect MoGe and SAM 3D bins and reject back-surface hits."""
    _, m_idx, s_idx = np.intersect1d(m_ids, s_ids, return_indices=True)
    if len(m_idx) < 8:
        return None
    src0, dst0 = s_front[s_idx], m_med[m_idx]
    dz = dst0[:, 2] - src0[:, 2]
    med_dz = float(np.median(dz))
    mad_dz = float(np.median(np.abs(dz - med_dz))) * 1.4826
    keep = np.abs(dz - med_dz) <= max(0.15, 3.0 * mad_dz)
    if int(np.count_nonzero(keep)) < 8:
        return None

    z_span = float(np.percentile(moge_pts[:, 2], 95) - moge_pts[:, 2].min())
    z_ceil = float(np.percentile(moge_pts[:, 2], 95)) + 0.15 * max(z_span, 0.2)
    front_env = (s_front[:, 2] + med_dz) <= z_ceil
    front_sam = s_front[front_env] if np.any(front_env) else src0[keep]
    return _FrontBins(
        src=src0[keep], dst=dst0[keep], front_sam=front_sam, moge_pts=moge_pts
    )


def _pair_front_bins(
    pos_sam: npt.NDArray[np.float64],
    fg_pts: npt.NDArray[np.float32],
    fg_valid: npt.NDArray[np.bool_],
    focal_px: float,
) -> _FrontBins | None:
    """Build matched front-surface bin pairs and front-envelope points."""
    ys, xs = np.nonzero(fg_valid)
    height, width = fg_valid.shape[:2]
    grid = min(128, max(8, round(math.sqrt(len(pos_sam) / 3.0))))
    u0, u1 = float(xs.min()), float(xs.max())
    v0, v1 = float(ys.min()), float(ys.max())
    spec = _BinGridSpec(
        u0=u0,
        v0=v0,
        u_span=max(u1 - u0 + 1.0, 1.0),
        v_span=max(v1 - v0 + 1.0, 1.0),
        bw=min(grid, max(1, int(u1 - u0) + 1)),
        bh=min(grid, max(1, int(v1 - v0) + 1)),
        focal=max(focal_px, 1e-3),
        hw=(height, width),
    )
    moge_pts = fg_pts[ys, xs].astype(np.float64)
    m_bid = _bin_coords(xs.astype(np.float64), ys.astype(np.float64), spec)
    m_ids, m_med = _group_moge_bins(moge_pts, m_bid)

    z_s = pos_sam[:, 2]
    us = spec.focal * pos_sam[:, 0] / z_s + width * 0.5
    vs = spec.focal * pos_sam[:, 1] / z_s + height * 0.5
    in_b = (us >= u0 - 2.0) & (us <= u1 + 2.0) & (vs >= v0 - 2.0)
    in_b &= vs <= v1 + 2.0
    if int(np.count_nonzero(in_b)) < 8:
        return None
    s_bid = _bin_coords(us[in_b], vs[in_b], spec)
    s_ids, s_front = _group_sam_front_bins(pos_sam[in_b], s_bid)
    return _filter_front_pairs(m_ids, m_med, s_ids, s_front, moge_pts)


def _clamp_rotation_and_scale(
    rot: npt.NDArray[np.float64], scale: float
) -> tuple[npt.NDArray[np.float64], float]:
    """Clamp rotation angle to ``<= 8 deg`` and scale to ``[0.85, 1.18]``."""
    rotvec = Rotation.from_matrix(rot).as_rotvec()
    ang = float(np.linalg.norm(rotvec))
    if ang > _MAX_ROT_RAD and ang > 1e-8:
        rot = Rotation.from_rotvec(rotvec * (_MAX_ROT_RAD / ang)).as_matrix()
    clamped_s = max(_SCALE_BOUNDS[0], min(_SCALE_BOUNDS[1], float(scale)))
    return rot, clamped_s


def _solve_weighted_similarity(
    src: npt.NDArray[np.float64],
    dst: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    pivot: npt.NDArray[np.float64],
) -> _SimilarityPose | None:
    """Solve one bounded Huber-weighted Umeyama step around ``pivot``."""
    w_sum = float(np.sum(weights))
    if not math.isfinite(w_sum) or w_sum <= 1e-9:
        return None
    wn = weights / w_sum
    mu_s = np.sum(wn[:, None] * src, axis=0)
    mu_d = np.sum(wn[:, None] * dst, axis=0)
    ds = src - mu_s
    dd = dst - mu_d
    var_s = float(np.sum(wn * np.sum(ds * ds, axis=1)))
    if not math.isfinite(var_s) or var_s <= 1e-9:
        return None

    cov = (ds * wn[:, None]).T @ dd + (1e-6 * var_s) * np.eye(3)
    if not np.isfinite(cov).all():
        return None
    u_mat, _, vt_mat = np.linalg.svd(cov)
    sign = 1.0 if float(np.linalg.det(vt_mat.T @ u_mat.T)) >= 0.0 else -1.0
    rot = vt_mat.T @ np.diag([1.0, 1.0, sign]) @ u_mat.T
    rot, _ = _clamp_rotation_and_scale(rot, 1.0)
    scale = float(np.sum(wn * np.sum(dd * (ds @ rot.T), axis=1)) / var_s)
    rot, scale = _clamp_rotation_and_scale(rot, scale)
    trans = mu_d - pivot - scale * (rot @ (mu_s - pivot))
    if not (np.isfinite(rot).all() and np.isfinite(trans).all()):
        return None
    return _SimilarityPose(
        scale=scale, rotation=rot, translation=trans, pivot=pivot
    )


def _fit_huber_irls(
    src: npt.NDArray[np.float64],
    dst: npt.NDArray[np.float64],
    init: _SimilarityPose,
    iters: int,
) -> _SimilarityPose | None:
    """Run Huber IRLS iterations over fixed 3D correspondences."""
    pose: _SimilarityPose | None = init
    for _ in range(iters):
        assert pose is not None
        pred = (
            pose.scale * ((src - pose.pivot) @ pose.rotation.T)
            + pose.pivot
            + pose.translation
        )
        res = np.linalg.norm(pred - dst, axis=1)
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med))) * 1.4826
        delta = max(0.015, min(0.15, 1.5 * max(mad, 0.01)))
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-8))
        w = np.where(res > 3.5 * delta, w * 0.05, w)
        next_pose = _solve_weighted_similarity(src, dst, w, pose.pivot)
        if next_pose is None:
            return pose
        pose = next_pose
    return pose


def _refine_similarity_icp(
    bins: _FrontBins, init: _SimilarityPose
) -> _SimilarityPose:
    """Refine initial bin pose via 3D nearest-neighbor Huber ICP."""
    pose = init
    tree = cKDTree(bins.moge_pts)
    for _ in range(4):
        cur = (
            pose.scale * ((bins.front_sam - pose.pivot) @ pose.rotation.T)
            + pose.pivot
            + pose.translation
        )
        dist, nn_idx = tree.query(cur)
        med_d = float(np.median(dist))
        inlier = dist <= max(0.05, 2.5 * med_d)
        if int(np.count_nonzero(inlier)) < 8:
            break
        updated = _fit_huber_irls(
            bins.front_sam[inlier], bins.moge_pts[nn_idx[inlier]], pose, iters=4
        )
        if updated is None:
            break
        pose = updated
    return pose


def _apply_similarity_pose(
    sam3d_cam: Gaussians3D, pose: _SimilarityPose
) -> Gaussians3D:
    """Apply bounded similarity pose around ``pose.pivot`` to Gaussians."""
    t_eff = (
        pose.pivot
        + pose.translation
        - pose.scale * (pose.rotation @ pose.pivot)
    )
    dev = sam3d_cam.mean_vectors.device
    dtype = sam3d_cam.mean_vectors.dtype
    rot_t = torch.from_numpy(pose.rotation.astype(np.float32)).to(dev, dtype)
    trans_t = torch.from_numpy(t_eff.astype(np.float32)).to(dev, dtype)
    scale_t = torch.full((3,), pose.scale, device=dev, dtype=dtype)
    return transform_gaussians_se3(sam3d_cam, rot_t, trans_t, scale_t)


def polish_sam3d_alignment(
    sam3d_cam: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> Gaussians3D:
    """Refine SAM 3D alignment against MoGe-3 reliable interior points."""
    valid_sam = _valid_gaussian_mask(sam3d_cam)
    fg_valid = (
        (alpha >= 0.85)
        & np.isfinite(fg_pts).all(axis=-1)
        & (fg_pts[..., 2] > _MIN_DEPTH)
    )
    if int(valid_sam.sum().item()) < 8 or int(np.count_nonzero(fg_valid)) < 8:
        return sam3d_cam

    pos_all = (
        sam3d_cam.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    )
    bins = _pair_front_bins(
        pos_all[valid_sam.cpu().numpy()], fg_pts, fg_valid, focal_px
    )
    if bins is None:
        return sam3d_cam

    init = _SimilarityPose(
        scale=1.0,
        rotation=np.eye(3, dtype=np.float64),
        translation=np.median(bins.dst - bins.src, axis=0),
        pivot=np.median(bins.src, axis=0),
    )
    pose = _fit_huber_irls(bins.src, bins.dst, init, iters=6)
    if pose is None:
        return sam3d_cam
    return _apply_similarity_pose(sam3d_cam, _refine_similarity_icp(bins, pose))


def _build_cull_context(
    fg_pts: npt.NDArray[np.float32],
    fg_nrm: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
) -> _CullContext | None:
    """Precompute front-shell depth clearance and silhouette distance ramps."""
    sil_mask = np.asarray(alpha >= 0.5, dtype=np.bool_)
    fg_valid = (
        sil_mask
        & np.isfinite(fg_pts).all(axis=-1)
        & (fg_pts[..., 2] > _MIN_DEPTH)
    )
    if not np.any(fg_valid):
        return None
    z_vals = fg_pts[fg_valid, 2]
    d_span = float(np.percentile(z_vals, 95) - np.percentile(z_vals, 5))
    eps_z = max(0.025, 0.08 * max(d_span, 0.1))
    d_rim = np.asarray(distance_transform_edt(sil_mask), dtype=np.float32)
    ys, xs = np.nonzero(sil_mask)
    bbox_short = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    rim_hi = max(1.0, min(6.0, 0.03 * float(bbox_short)))
    nrm_ok = np.isfinite(fg_nrm).all(axis=-1)
    abs_nz = np.where(nrm_ok, np.abs(fg_nrm[..., 2]), 1.0).astype(np.float32)
    z_moge = np.where(fg_valid, fg_pts[..., 2], np.inf).astype(np.float32)
    return _CullContext(
        z_moge=z_moge,
        abs_nz=abs_nz,
        d_rim=d_rim,
        sil_mask=sil_mask,
        eps_z=eps_z,
        rim_hi=rim_hi,
    )


def _project_to_pixels(
    gaussians: Gaussians3D,
    shape_hw: tuple[int, int],
    focal_px: float,
) -> tuple[
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
]:
    """Project Gaussian centers onto clamped ``(ui, vi)`` pixel indices."""
    height, width = shape_hw
    pos = gaussians.mean_vectors[0].detach().cpu().numpy()
    z = pos[:, 2].astype(np.float32)
    safe_z = np.maximum(z, _MIN_DEPTH)
    u = np.rint(focal_px * pos[:, 0] / safe_z + width * 0.5)
    v = np.rint(focal_px * pos[:, 1] / safe_z + height * 0.5)
    in_b = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z > _MIN_DEPTH)
    ui = np.clip(u, 0, width - 1).astype(np.intp)
    vi = np.clip(v, 0, height - 1).astype(np.intp)
    return ui, vi, np.asarray(in_b, dtype=np.bool_), z


def _apply_rim_color_match(
    gaussians: Gaussians3D,
    fg_rgb: npt.NDArray[np.uint8],
    ctx: _CullContext,
    focal_px: float,
) -> Gaussians3D:
    """Scale surviving SAM 3D linear RGB by clamped [0.9, 1.1] rim ratio."""
    ui, vi, in_b, z = _project_to_pixels(gaussians, fg_rgb.shape[:2], focal_px)
    rim_px = ctx.sil_mask & (
        (ctx.d_rim <= ctx.rim_hi * 1.5) | (ctx.abs_nz <= 0.55)
    )
    rim_splat = (
        in_b
        & rim_px[vi, ui]
        & np.isfinite(ctx.z_moge[vi, ui])
        & (z <= ctx.z_moge[vi, ui] + 2.0 * ctx.eps_z)
    )
    if int(np.count_nonzero(rim_splat)) < 16 or not np.any(rim_px):
        return gaussians

    srgb = fg_rgb[rim_px].astype(np.float32) / 255.0
    moge_lin = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    sam_lin = gaussians.colors[0].detach().cpu().numpy()[rim_splat]
    med_m, med_s = np.median(moge_lin, axis=0), np.median(sam_lin, axis=0)
    if not (np.all(med_m > 0.02) and np.all(med_s > 0.02)):
        return gaussians

    ratio = np.clip(med_m / np.maximum(med_s, 1e-4), 0.9, 1.1).astype(
        np.float32
    )
    ratio_t = torch.from_numpy(ratio).to(
        gaussians.colors.device, gaussians.colors.dtype
    )
    scaled = (gaussians.colors * ratio_t.view(1, 1, 3)).clamp(0.0, 1.0)
    return gaussians._replace(colors=scaled)


def _attenuate_front_opacities(
    sam3d_cam: Gaussians3D,
    ctx: _CullContext,
    shape_hw: tuple[int, int],
    focal_px: float,
) -> Gaussians3D:
    """Attenuate front-interior opacities and drop below ``1/255``."""
    ui, vi, in_b, z = _project_to_pixels(sam3d_cam, shape_hw, focal_px)
    inside_front = (
        in_b
        & ctx.sil_mask[vi, ui]
        & np.isfinite(ctx.z_moge[vi, ui])
        & (z <= ctx.z_moge[vi, ui] + ctx.eps_z)
    )
    r_rim = np.clip(ctx.d_rim[vi, ui] / ctx.rim_hi, 0.0, 1.0)
    r_nrm = np.clip((ctx.abs_nz[vi, ui] - 0.20) / 0.22, 0.0, 1.0)
    w_front = np.where(inside_front, r_rim * r_nrm, 0.0).astype(np.float32)

    opac_np = sam3d_cam.opacities[0].reshape(-1).detach().cpu().numpy()
    new_opac = opac_np * (1.0 - w_front)
    keep = torch.from_numpy(new_opac >= _MIN_OPACITY).to(
        sam3d_cam.opacities.device
    )
    opac_t = (
        torch.from_numpy(new_opac)
        .to(sam3d_cam.opacities.device, sam3d_cam.opacities.dtype)
        .unsqueeze(0)
    )
    return _mask_gaussians(sam3d_cam._replace(opacities=opac_t), keep)


def cull_front_sam3d(
    sam3d_cam: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    fg_nrm: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    fg_rgb: npt.NDArray[np.uint8],
) -> Gaussians3D:
    """Attenuate and cull SAM 3D splats occluded by MoGe-3's visible front."""
    if sam3d_cam.mean_vectors.shape[1] == 0:
        return sam3d_cam
    ctx = _build_cull_context(fg_pts, fg_nrm, alpha)
    if ctx is None:
        return sam3d_cam
    surviving = _attenuate_front_opacities(
        sam3d_cam, ctx, alpha.shape[:2], focal_px
    )
    if surviving.mean_vectors.shape[1] == 0:
        return surviving
    return _apply_rim_color_match(surviving, fg_rgb, ctx, focal_px)


def _budget_subject_fg_config(
    cfg: ForegroundConfig,
    alpha: npt.NDArray[np.float32],
    fg_budget: int,
) -> ForegroundConfig:
    """Size MoGe-3 front lifting resolution to fit remaining subject budget."""
    height, width = alpha.shape[:2]
    native_long = max(height, width)
    fg_px = int(np.count_nonzero(alpha >= cfg.alpha_threshold))
    if fg_px <= fg_budget or fg_budget <= 0:
        return replace(
            cfg, max_long_edge=max(1, min(native_long, cfg.max_long_edge))
        )
    target_px = max(1, int(fg_budget * 0.97))
    scale = math.sqrt(target_px / fg_px)
    scaled_edge = min(native_long, max(16, math.floor(native_long * scale)))
    return replace(cfg, max_long_edge=min(cfg.max_long_edge, scaled_edge))


def _to_ndc_gaussians(
    gaussians_cam: Gaussians3D,
    width: int,
    height: int,
    focal_px: float,
) -> Gaussians3D:
    """Convert metric OpenCV ``Gaussians3D`` to NDC-scaled space."""
    if gaussians_cam.mean_vectors.shape[1] == 0:
        return gaussians_cam
    dev = gaussians_cam.mean_vectors.device
    dtype = gaussians_cam.mean_vectors.dtype
    scale_vec = torch.tensor(
        [2.0 * focal_px / width, 2.0 * focal_px / height, 1.0, 1.0],
        device=dev,
        dtype=dtype,
    )
    return apply_transform(gaussians_cam, torch.diag(scale_vec)[:3])


def _trimmed_metric_median(
    pts: npt.NDArray[np.float32],
) -> tuple[float, float, float]:
    """Compute outlier-trimmed ``[p05, p95]`` median 3D point."""
    low = np.percentile(pts, 5, axis=0)
    high = np.percentile(pts, 95, axis=0)
    core = np.all((pts >= low) & (pts <= high), axis=1)
    med = np.median(pts[core] if np.any(core) else pts, axis=0)
    return float(med[0]), float(med[1]), float(med[2])


def _compute_focus_center(
    sam3d_aligned: Gaussians3D,
    moge_ndc: Gaussians3D,
    sam3d_ndc: Gaussians3D,
    dims: tuple[int, int, float],
) -> tuple[float, float, float]:
    """Compute outlier-trimmed metric 3D centroid ``(cx, cy, cz)``."""
    width, height, focal_px = dims
    unproj = np.array(
        [width / (2.0 * focal_px), height / (2.0 * focal_px), 1.0],
        dtype=np.float32,
    )
    moge_m = moge_ndc.mean_vectors[0].detach().cpu().numpy() * unproj
    sam_cull_m = sam3d_ndc.mean_vectors[0].detach().cpu().numpy() * unproj
    if len(sam_cull_m) == 0:
        return _trimmed_metric_median(moge_m)
    sam_full_m = sam3d_aligned.mean_vectors[0].detach().cpu().numpy()
    if len(moge_m) == 0 or (
        float(np.percentile(sam_full_m[:, 2], 15))
        <= float(np.median(moge_m[:, 2])) + 0.1
    ):
        return _trimmed_metric_median(sam_full_m)
    n_eq = min(len(moge_m), len(sam_cull_m))
    m_sub = moge_m[np.linspace(0, len(moge_m) - 1, num=n_eq, dtype=np.intp)]
    s_sub = sam_cull_m[
        np.linspace(0, len(sam_cull_m) - 1, num=n_eq, dtype=np.intp)
    ]
    return _trimmed_metric_median(np.concatenate([m_sub, s_sub], axis=0))


def _lift_moge_front(
    inputs: Subject360FuseInput, sam3d_count: int
) -> Gaussians3D:
    """Lift MoGe-3 front shell within remaining subject splat budget."""
    moge_budget = max(1, inputs.subject_budget - sam3d_count)
    moge_cfg = _budget_subject_fg_config(
        inputs.fg_config, inputs.alpha, moge_budget
    )
    return lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=inputs.rgb,
            alpha=inputs.alpha,
            points_3d=inputs.fg_pts,
            normals=inputs.fg_nrm,
            focal_px=inputs.focal_px,
            config=moge_cfg,
        )
    )


def fuse_moge_and_sam3d(inputs: Subject360FuseInput) -> Subject360FuseResult:
    """Align SAM 3D to MoGe-3, cull front interior, and fuse in NDC space."""
    sam3d_cam = transform_sam3d_to_opencv(inputs.sam3d)
    sam3d_aligned = polish_sam3d_alignment(
        sam3d_cam, inputs.fg_pts, inputs.alpha, inputs.focal_px
    )
    sam3d_cull = cull_front_sam3d(
        sam3d_aligned,
        inputs.fg_pts,
        inputs.fg_nrm,
        inputs.alpha,
        inputs.focal_px,
        inputs.rgb,
    )
    height, width = inputs.rgb.shape[:2]
    sam3d_ndc = _to_ndc_gaussians(sam3d_cull, width, height, inputs.focal_px)
    sam3d_count = int(sam3d_ndc.mean_vectors.shape[1])
    moge_fg_ndc = _lift_moge_front(inputs, sam3d_count)
    moge_count = int(moge_fg_ndc.mean_vectors.shape[1])
    if moge_count + sam3d_count == 0:
        raise ValueError("Fused 360° subject contains zero valid Gaussians.")

    subject_ndc = merge_gaussians(moge_fg_ndc, sam3d_ndc)
    focus_center = _compute_focus_center(
        sam3d_aligned, moge_fg_ndc, sam3d_ndc, (width, height, inputs.focal_px)
    )
    return Subject360FuseResult(
        subject_ndc=subject_ndc,
        focus_center=focus_center,
        moge_count=moge_count,
        sam3d_count=sam3d_count,
    )
