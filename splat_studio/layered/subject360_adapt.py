"""Silhouette alignment, non-rigid dimension warp, and photo texture transfer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
import torch
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    minimum_filter,
)
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import (
    Gaussians3D,
    rotation_matrices_from_quaternions,
)
from splat_studio.layered.sam3d_sparse import transform_gaussians_se3

_MIN_DEPTH = 1e-4
_MIN_OPACITY = 1.0 / 255.0
_OPT_LONG_EDGE = 320.0
_SCALE_BOUNDS = (1.0 / 1.80, 1.80)
_LOG_SCALE_MAX = math.log(1.80)
_MAX_ANISO_LOG = math.log(1.25)
_MAX_ROT_RAD = math.radians(25.0)
_MIN_VALID_COUNT = 8


@dataclass(frozen=True)
class _WorkingGrid:
    """Downsampled camera-plane working grid for silhouette optimization."""

    width: int
    height: int
    focal: float
    sil: npt.NDArray[np.bool_]
    dt_out: npt.NDArray[np.float64]
    occ_mask: npt.NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class _AlignObjectiveCtx:
    """Precomputed context passed to the 9-DoF silhouette objective."""

    pts_sub: npt.NDArray[np.float64]
    pivot: npt.NDArray[np.float64]
    grid: _WorkingGrid
    target_xy: npt.NDArray[np.float64]
    m_z_med: float


@dataclass(frozen=True)
class _ContourAnchors:
    """Bidirectional 2D silhouette boundary correspondences for TPS warping."""

    src_xy: npt.NDArray[np.float64]
    disp_xy: npt.NDArray[np.float64]
    max_disp: float


@dataclass(frozen=True)
class _CoarseDepthGrid:
    """Coarse pixel-cell grid geometry for depth buffering and anchoring."""

    cell: float
    grid_w: int
    grid_h: int
    focal: float
    shape_hw: tuple[int, int]


@dataclass(frozen=True)
class _SubdivSpec:
    """Tangent-plane subdivision schedule selected for the splat budget."""

    offs: tuple[float, ...]
    tangent_scale: float
    normal_scale: float


@dataclass(frozen=True)
class _FrontTextureState:
    """Precomputed visibility, exposure-corrected colors, and photo samples."""

    w_vis: npt.NDArray[np.float32]
    sam_corr: npt.NDArray[np.float32]
    photo_lin: npt.NDArray[np.float32]


@dataclass(frozen=True)
class _PhotoSurface:
    """Target photo RGB, foreground silhouette mask, and camera focal."""

    rgb: npt.NDArray[np.uint8]
    sil: npt.NDArray[np.bool_]
    focal: float


def _valid_gaussian_mask(gaussians: Gaussians3D) -> torch.Tensor:
    """Return 1D boolean mask of finite, positive-depth/scale splats."""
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


def _fg_valid_mask(
    fg_pts: npt.NDArray[np.float32], alpha: npt.NDArray[np.float32]
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of valid positive-depth MoGe foreground pixels."""
    return np.asarray(
        (alpha >= 0.5)
        & np.isfinite(fg_pts).all(axis=-1)
        & (fg_pts[..., 2] > _MIN_DEPTH),
        dtype=np.bool_,
    )


def _build_working_grid(
    sil: npt.NDArray[np.bool_],
    focal_px: float,
    occluder_mask: npt.NDArray[np.bool_] | None = None,
) -> _WorkingGrid:
    """Build downsampled silhouette grid and occlusion-aware distance field."""
    height, width = sil.shape[:2]
    scale_opt = min(1.0, _OPT_LONG_EDGE / float(max(height, width)))
    w_out = max(8, round(width * scale_opt))
    h_out = max(8, round(height * scale_opt))
    sil_o = (
        cv2.resize(
            sil.astype(np.uint8),
            (w_out, h_out),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    dt_out = np.asarray(distance_transform_edt(~sil_o), dtype=np.float64)
    occ_o: npt.NDArray[np.bool_] | None = None
    if occluder_mask is not None and np.any(occluder_mask):
        occ_o = (
            cv2.resize(
                occluder_mask.astype(np.uint8),
                (w_out, h_out),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        dt_out = np.where(occ_o, 0.0, dt_out)
    return _WorkingGrid(
        width=w_out,
        height=h_out,
        focal=max(focal_px, 1e-3) * scale_opt,
        sil=sil_o,
        dt_out=dt_out,
        occ_mask=occ_o,
    )


def _sample_target_xy(
    sil_o: npt.NDArray[np.bool_],
    rng: np.random.Generator,
    occ_o: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.float64]:
    """Sample balanced boundary and interior pixels from working silhouette."""
    dt_in = np.asarray(distance_transform_edt(sil_o), dtype=np.float64)
    edge_cand = sil_o & (dt_in <= 1.5)
    if occ_o is not None:
        dt_occ = np.asarray(distance_transform_edt(~occ_o), dtype=np.float64)
        free_edge = edge_cand & (dt_occ > 1.5)
        if np.any(free_edge):
            edge_cand = free_edge
    ey, ex = np.nonzero(edge_cand)
    sy, sx = np.nonzero(sil_o)
    n_edge = min(250, len(ex))
    n_int = min(250, len(sx))
    e_idx = rng.choice(len(ex), size=n_edge, replace=False)
    i_idx = rng.choice(len(sx), size=n_int, replace=False)
    edge_xy = np.stack([ex[e_idx], ey[e_idx]], axis=1)
    int_xy = np.stack([sx[i_idx], sy[i_idx]], axis=1)
    return np.concatenate([edge_xy, int_xy], axis=0).astype(np.float64)


def _project_points_xy(
    pts: npt.NDArray[np.float64],
    width: float,
    height: float,
    focal: float,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Project 3D OpenCV points onto continuous pinhole image coordinates."""
    z = np.maximum(pts[:, 2], _MIN_DEPTH)
    u = focal * pts[:, 0] / z + width * 0.5
    v = focal * pts[:, 1] / z + height * 0.5
    return u, v, z


def _clamp_aniso_pose(
    params: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Clamp 9-DoF parameters to bounded anisotropic scale and rotation."""
    trans = np.asarray(params[:3], dtype=np.float64)
    log_s = np.clip(params[3:6], -_LOG_SCALE_MAX, _LOG_SCALE_MAX)
    ls_mean = float(np.mean(log_s))
    half_aniso = 0.5 * _MAX_ANISO_LOG
    log_s = np.clip(log_s, ls_mean - half_aniso, ls_mean + half_aniso)
    log_s = np.clip(log_s, -_LOG_SCALE_MAX, _LOG_SCALE_MAX)
    rvec = np.asarray(params[6:9], dtype=np.float64)
    ang = float(np.linalg.norm(rvec))
    if ang > _MAX_ROT_RAD and ang > 1e-8:
        rvec = rvec * (_MAX_ROT_RAD / ang)
    rot = Rotation.from_rotvec(rvec).as_matrix()
    return trans, np.exp(log_s), rot, log_s, rvec


def _align_objective(
    params: npt.NDArray[np.float64], ctx: _AlignObjectiveCtx
) -> float:
    """Evaluate 9-DoF silhouette Chamfer + metric depth alignment objective."""
    trans, scale, rot, log_s, rvec = _clamp_aniso_pose(params)
    pts = ((ctx.pts_sub * scale) @ rot.T) + ctx.pivot + trans
    grid = ctx.grid
    u, v, z = _project_points_xy(pts, grid.width, grid.height, grid.focal)
    ui = np.clip(np.rint(u).astype(np.intp), 0, grid.width - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, grid.height - 1)
    oob = (
        np.maximum(0.0, -u)
        + np.maximum(0.0, u - (grid.width - 1))
        + np.maximum(0.0, -v)
        + np.maximum(0.0, v - (grid.height - 1))
    )
    loss_out = float(np.mean((grid.dt_out[vi, ui] + oob) ** 2))
    d_cov, _ = cKDTree(np.stack([u, v], axis=1)).query(ctx.target_xy)
    loss_cov = float(np.mean(d_cov**2))
    loss_z = ((float(np.percentile(z, 15)) - ctx.m_z_med) / 0.04) ** 2
    ls_mean = 0.5 * (log_s[0] + log_s[1])
    loss_reg = 4.0 * float(np.sum(rvec * rvec)) + 12.0 * float(
        (log_s[0] - log_s[1]) ** 2 + (log_s[2] - ls_mean) ** 2
    )
    return loss_out + 2.5 * loss_cov + loss_z + loss_reg


def _initial_align_guess(
    pos_valid: npt.NDArray[np.float64],
    ctx: _AlignObjectiveCtx,
) -> npt.NDArray[np.float64]:
    """Choose the lower-loss seed between bbox-matched pose and identity."""
    grid = ctx.grid
    u_r, v_r, _ = _project_points_xy(
        pos_valid, grid.width, grid.height, grid.focal
    )
    sy, sx = np.nonzero(grid.sil)
    u0_m, u1_m = float(sx.min()), float(sx.max())
    v0_m, v1_m = float(sy.min()), float(sy.max())
    u0_s, u1_s = float(np.percentile(u_r, 0.5)), float(np.percentile(u_r, 99.5))
    v0_s, v1_s = float(np.percentile(v_r, 0.5)), float(np.percentile(v_r, 99.5))
    sx_r = (u1_m - u0_m) / max(u1_s - u0_s, 1.0)
    sy_r = (v1_m - v0_m) / max(v1_s - v0_s, 1.0)
    s_init = float(
        np.clip(0.5 * (sx_r + sy_r), _SCALE_BOUNDS[0], _SCALE_BOUNDS[1])
    )
    du = 0.5 * (u0_m + u1_m) - 0.5 * (u0_s + u1_s)
    dv = 0.5 * (v0_m + v1_m) - 0.5 * (v0_s + v1_s)
    tz = ctx.m_z_med - float(np.percentile(pos_valid[:, 2], 15))
    tx = du * ctx.m_z_med / grid.focal
    ty = dv * ctx.m_z_med / grid.focal
    ls = math.log(s_init)
    x_bbox = np.array([tx, ty, tz, ls, ls, ls, 0.0, 0.0, 0.0], dtype=np.float64)
    x_zero = np.zeros(9, dtype=np.float64)
    return (
        x_bbox
        if _align_objective(x_bbox, ctx) < _align_objective(x_zero, ctx)
        else x_zero
    )


def _apply_aniso_se3(
    gaussians: Gaussians3D,
    params: npt.NDArray[np.float64],
    pivot: npt.NDArray[np.float64],
) -> Gaussians3D:
    """Apply bounded 9-DoF similarity transform around ``pivot``."""
    trans, scale, rot, _, _ = _clamp_aniso_pose(params)
    t_eff = pivot + trans - rot @ (scale * pivot)
    dev = gaussians.mean_vectors.device
    dtype = gaussians.mean_vectors.dtype
    rot_t = torch.from_numpy(rot.astype(np.float32)).to(dev, dtype)
    trans_t = torch.from_numpy(t_eff.astype(np.float32)).to(dev, dtype)
    scale_t = torch.from_numpy(scale.astype(np.float32)).to(dev, dtype)
    out = transform_gaussians_se3(gaussians, rot_t, trans_t, scale_t)
    z_ok = bool((out.mean_vectors[0, :, 2] > _MIN_DEPTH).all().item())
    fin_ok = bool(torch.isfinite(out.mean_vectors).all().item())
    return out if (z_ok and fin_ok) else gaussians


def _optimize_pose(ctx: _AlignObjectiveCtx) -> npt.NDArray[np.float64]:
    """Run bounded Powell optimization from the better bbox/identity seed."""
    x0 = _initial_align_guess(ctx.pts_sub + ctx.pivot, ctx)
    res = minimize(
        _align_objective,
        x0,
        args=(ctx,),
        method="Powell",
        options={"maxiter": 40, "ftol": 1e-3},
    )
    best = res.x if np.isfinite(res.x).all() else x0
    return np.asarray(best, dtype=np.float64)


def _build_align_context(
    pos_valid: npt.NDArray[np.float64],
    fg_pts: npt.NDArray[np.float32],
    fg_valid: npt.NDArray[np.bool_],
    grid: _WorkingGrid,
) -> _AlignObjectiveCtx:
    """Assemble subsampled alignment context centered around ``pivot``."""
    pivot = np.median(pos_valid, axis=0)
    rng = np.random.default_rng(42)
    p_idx = rng.choice(
        len(pos_valid), size=min(4000, len(pos_valid)), replace=False
    )
    return _AlignObjectiveCtx(
        pts_sub=pos_valid[p_idx] - pivot,
        pivot=pivot,
        grid=grid,
        target_xy=_sample_target_xy(grid.sil, rng, grid.occ_mask),
        m_z_med=float(np.median(fg_pts[fg_valid, 2])),
    )


def apply_aniso_se3_points(
    points: npt.NDArray[np.float32],
    params: npt.NDArray[np.float64],
    pivot: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    """Transform ``(N, 3)`` points by a bounded 9-DoF pose around pivot."""
    trans, scale, rot, _, _ = _clamp_aniso_pose(params)
    t_eff = pivot + trans - rot @ (scale * pivot)
    pts64 = np.asarray(points, dtype=np.float64)
    out = ((pts64 * scale) @ rot.T) + t_eff
    return np.asarray(out, dtype=np.float32)


def compute_silhouette_alignment_pose(
    gaussians: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    *,
    occluder_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Compute bounded 9-DoF silhouette/depth pose ``(params, pivot)``."""
    valid_sam = _valid_gaussian_mask(gaussians)
    fg_valid = _fg_valid_mask(fg_pts, alpha)
    n_sam = int(valid_sam.sum().item())
    if (
        n_sam < _MIN_VALID_COUNT
        or int(np.count_nonzero(fg_valid)) < _MIN_VALID_COUNT
    ):
        return None
    grid = _build_working_grid(
        np.asarray(alpha >= 0.5, dtype=np.bool_), focal_px, occluder_mask
    )
    sy, sx = np.nonzero(grid.sil)
    if (
        len(sx) < _MIN_VALID_COUNT
        or sx.max() == sx.min()
        or sy.max() == sy.min()
    ):
        return None
    pos_all = (
        gaussians.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    )
    ctx = _build_align_context(
        pos_all[valid_sam.cpu().numpy()], fg_pts, fg_valid, grid
    )
    return _optimize_pose(ctx), ctx.pivot


def align_gaussians_to_silhouette(
    gaussians: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    *,
    occluder_mask: npt.NDArray[np.bool_] | None = None,
) -> Gaussians3D:
    """Align 3D Gaussians to silhouette and metric depth (9-DoF bounded)."""
    pose = compute_silhouette_alignment_pose(
        gaussians, fg_pts, alpha, focal_px, occluder_mask=occluder_mask
    )
    if pose is None:
        return gaussians
    return _apply_aniso_se3(gaussians, pose[0], pose[1])


def _rasterize_closed_mask(
    u: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    grid_w: int,
    grid_h: int,
) -> npt.NDArray[np.bool_]:
    """Rasterize projected points into a hole-filled binary mask."""
    ui = np.rint(u).astype(np.intp)
    vi = np.rint(v).astype(np.intp)
    ok = (ui >= 0) & (ui < grid_w) & (vi >= 0) & (vi < grid_h)
    mask = np.zeros((grid_h, grid_w), dtype=np.bool_)
    mask[vi[ok], ui[ok]] = True
    if not np.any(mask):
        return mask
    closed = binary_closing(mask, iterations=2)
    return np.asarray(binary_fill_holes(closed), dtype=np.bool_)


def _mask_iou(a: npt.NDArray[np.bool_], b: npt.NDArray[np.bool_]) -> float:
    """Compute IoU between two boolean masks of identical shape."""
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(a & b)) / float(union)


def _dedup_contour_anchors(
    src_xy: npt.NDArray[np.float64],
    disp_xy: npt.NDArray[np.float64],
    max_disp: float,
) -> _ContourAnchors | None:
    """Average contour displacements onto 4px grid cells to avoid singular TPS."""
    if len(src_xy) < 16:
        return None
    grid_key = np.floor(src_xy / 4.0).astype(np.int64)
    uniq, inv = np.unique(grid_key, axis=0, return_inverse=True)
    if len(uniq) < 16:
        return None
    counts = np.bincount(inv).astype(np.float64)[:, None]
    avg_src = np.zeros((len(uniq), 2), dtype=np.float64)
    avg_disp = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(avg_src, inv, src_xy)
    np.add.at(avg_disp, inv, disp_xy)
    return _ContourAnchors(
        src_xy=avg_src / counts,
        disp_xy=avg_disp / counts,
        max_disp=max_disp,
    )


def _extract_contour_anchors(
    sam_mask_o: npt.NDArray[np.bool_], sil_o: npt.NDArray[np.bool_]
) -> _ContourAnchors | None:
    """Extract bidirectional contour anchor pairs between SAM and target masks."""
    sy, sx = np.nonzero(sil_o)
    if len(sx) == 0 or not np.any(sam_mask_o):
        return None
    sam_dt = np.asarray(distance_transform_edt(sam_mask_o), dtype=np.float64)
    sil_dt = np.asarray(distance_transform_edt(sil_o), dtype=np.float64)
    sey, sex = np.nonzero(sam_mask_o & (sam_dt <= 1.5))
    mey, mex = np.nonzero(sil_o & (sil_dt <= 1.5))
    if len(sex) < 16 or len(mex) < 16:
        return None
    sam_xy = np.stack([sex, sey], axis=1).astype(np.float64)
    mask_xy = np.stack([mex, mey], axis=1).astype(np.float64)
    bbox_short = min(float(sx.max() - sx.min()), float(sy.max() - sy.min()))
    max_disp = max(2.0, 0.14 * bbox_short)

    src_b = sam_xy[:: max(1, len(sam_xy) // 180)]
    d_sm, i_sm = cKDTree(mask_xy).query(src_b)
    v_sm = d_sm <= max_disp
    src_list = [src_b[v_sm]]
    disp_list = [mask_xy[i_sm[v_sm]] - src_b[v_sm]]

    dst_b = mask_xy[:: max(1, len(mask_xy) // 180)]
    d_ms, i_ms = cKDTree(sam_xy).query(dst_b)
    v_ms = (d_ms <= max_disp) & (d_ms > 1.5)
    if np.any(v_ms):
        rev_src = sam_xy[i_ms[v_ms]]
        src_list.append(rev_src)
        disp_list.append(dst_b[v_ms] - rev_src)
    return _dedup_contour_anchors(
        np.concatenate(src_list, axis=0),
        np.concatenate(disp_list, axis=0),
        max_disp,
    )


def _fit_tps_displacements(
    anchors: _ContourAnchors,
    u_o: npt.NDArray[np.float64],
    v_o: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    """Fit bounded TPS 2D contour displacements on the working grid."""
    try:
        rbf = RBFInterpolator(
            anchors.src_xy,
            anchors.disp_xy,
            kernel="thin_plate_spline",
            smoothing=float(len(anchors.src_xy)) * 1.5,
        )
        duv = np.asarray(rbf(np.stack([u_o, v_o], axis=1)), dtype=np.float64)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(duv).all():
        return None
    norm = np.linalg.norm(duv, axis=1, keepdims=True)
    cap = anchors.max_disp / np.maximum(norm, 1e-6)
    return np.where(norm > anchors.max_disp, duv * cap, duv)


def _apply_tps_xy_warp(
    pos: npt.NDArray[np.float64],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> npt.NDArray[np.float64]:
    """Warp 3D positions smoothly in XY along camera rays to match silhouette."""
    grid = _build_working_grid(
        np.asarray(alpha >= 0.5, dtype=np.bool_), focal_px
    )
    u_o, v_o, _ = _project_points_xy(pos, grid.width, grid.height, grid.focal)
    sam_mask_o = _rasterize_closed_mask(u_o, v_o, grid.width, grid.height)
    anchors = _extract_contour_anchors(sam_mask_o, grid.sil)
    if anchors is None:
        return pos
    duv = _fit_tps_displacements(anchors, u_o, v_o)
    if duv is None:
        return pos
    warped_mask = _rasterize_closed_mask(
        u_o + duv[:, 0], v_o + duv[:, 1], grid.width, grid.height
    )
    if _mask_iou(warped_mask, grid.sil) < _mask_iou(sam_mask_o, grid.sil):
        return pos
    out = pos.copy()
    out[:, 0] += duv[:, 0] * out[:, 2] / grid.focal
    out[:, 1] += duv[:, 1] * out[:, 2] / grid.focal
    return out


def _coarse_grid_for_bbox(
    sil: npt.NDArray[np.bool_],
    focal_px: float,
    *,
    divisor: float,
    min_cell: float,
) -> _CoarseDepthGrid | None:
    """Construct coarse pixel-binning grid covering the foreground bbox."""
    ys, xs = np.nonzero(sil)
    if len(xs) == 0:
        return None
    height, width = sil.shape[:2]
    bbox_long = float(
        max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    )
    cell = max(min_cell, min(20.0, bbox_long / divisor))
    return _CoarseDepthGrid(
        cell=cell,
        grid_w=max(2, math.ceil(width / cell)),
        grid_h=max(2, math.ceil(height / cell)),
        focal=max(focal_px, 1e-3),
        shape_hw=(height, width),
    )


def _compute_smooth_dz(
    pos: npt.NDArray[np.float64],
    fg_pts: npt.NDArray[np.float32],
    fg_valid: npt.NDArray[np.bool_],
    cgrid: _CoarseDepthGrid,
) -> npt.NDArray[np.float64] | None:
    """Compute low-frequency MoGe-to-SAM front depth offset on coarse grid."""
    height, width = cgrid.shape_hw
    u, v, z = _project_points_xy(pos, width, height, cgrid.focal)
    uz = np.clip((u / cgrid.cell).astype(np.intp), 0, cgrid.grid_w - 1)
    vz = np.clip((v / cgrid.cell).astype(np.intp), 0, cgrid.grid_h - 1)
    in_b = (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    sam_zmin = np.full((cgrid.grid_h, cgrid.grid_w), np.inf, dtype=np.float64)
    np.minimum.at(sam_zmin, (vz[in_b], uz[in_b]), z[in_b])

    my, mx = np.nonzero(fg_valid)
    muz = np.clip((mx / cgrid.cell).astype(np.intp), 0, cgrid.grid_w - 1)
    mvz = np.clip((my / cgrid.cell).astype(np.intp), 0, cgrid.grid_h - 1)
    m_sum = np.zeros((cgrid.grid_h, cgrid.grid_w), dtype=np.float64)
    m_cnt = np.zeros((cgrid.grid_h, cgrid.grid_w), dtype=np.float64)
    np.add.at(m_sum, (mvz, muz), fg_pts[my, mx, 2])
    np.add.at(m_cnt, (mvz, muz), 1.0)
    both = (m_cnt >= 4.0) & np.isfinite(sam_zmin)
    if not np.any(both):
        return None

    dz_raw = np.where(both, m_sum / np.maximum(m_cnt, 1.0) - sam_zmin, 0.0)
    vals = dz_raw[both]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    inlier = both & (np.abs(dz_raw - med) <= max(0.25, 3.0 * mad))
    weight = (inlier if np.any(inlier) else both).astype(np.float64)
    num_s = np.asarray(
        gaussian_filter(dz_raw * weight, sigma=3.5), dtype=np.float64
    )
    den_s = np.asarray(gaussian_filter(weight, sigma=3.5), dtype=np.float64)
    return np.where(den_s > 1e-4, num_s / np.maximum(den_s, 1e-4), med)


def _apply_ray_depth_anchor(
    pos_warped: npt.NDArray[np.float64],
    scales_np: npt.NDArray[np.float64],
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Shift Gaussians along camera rays by smoothed coarse MoGe depth offset."""
    sil = np.asarray(alpha >= 0.5, dtype=np.bool_)
    fg_valid = _fg_valid_mask(fg_pts, alpha)
    cgrid = _coarse_grid_for_bbox(sil, focal_px, divisor=48.0, min_cell=8.0)
    if cgrid is None:
        return pos_warped, scales_np
    dz_grid = _compute_smooth_dz(pos_warped, fg_pts, fg_valid, cgrid)
    if dz_grid is None:
        return pos_warped, scales_np
    height, width = cgrid.shape_hw
    u, v, z = _project_points_xy(pos_warped, width, height, cgrid.focal)
    uz = np.clip((u / cgrid.cell).astype(np.intp), 0, cgrid.grid_w - 1)
    vz = np.clip((v / cgrid.cell).astype(np.intp), 0, cgrid.grid_h - 1)
    z_new = np.maximum(pos_warped[:, 2] + dz_grid[vz, uz], 0.05)
    ray_scale = (z_new / np.maximum(z, _MIN_DEPTH))[:, None]
    return pos_warped * ray_scale, scales_np * ray_scale


def warp_gaussians_to_moge(
    gaussians: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> Gaussians3D:
    """Warp aligned Gaussians onto MoGe silhouette and smooth front depth."""
    valid = _valid_gaussian_mask(gaussians)
    fg_valid = _fg_valid_mask(fg_pts, alpha)
    n_sam = int(valid.sum().item())
    if (
        n_sam < _MIN_VALID_COUNT
        or int(np.count_nonzero(fg_valid)) < _MIN_VALID_COUNT
    ):
        return gaussians
    dev = gaussians.mean_vectors.device
    dtype = gaussians.mean_vectors.dtype
    pos = gaussians.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    scales_np = (
        gaussians.singular_values[0].detach().cpu().numpy().astype(np.float64)
    )
    pos_warped, scales_warped = _apply_ray_depth_anchor(
        _apply_tps_xy_warp(pos, alpha, focal_px),
        scales_np,
        fg_pts,
        alpha,
        focal_px,
    )
    pos_t = torch.from_numpy(pos_warped.astype(np.float32)).to(dev, dtype)
    sc_t = torch.from_numpy(scales_warped.astype(np.float32)).to(dev, dtype)
    return gaussians._replace(
        mean_vectors=pos_t.unsqueeze(0), singular_values=sc_t.unsqueeze(0)
    )


def _srgb_to_linear(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    """Convert uint8 sRGB image pixels to linear RGB in ``[0.0, 1.0]``."""
    srgb = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)


def _front_visibility_weights(
    pos: npt.NDArray[np.float64],
    sil: npt.NDArray[np.bool_],
    cgrid: _CoarseDepthGrid,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Compute smooth front-surface visibility weights using a coarse Z-buffer."""
    height, width = cgrid.shape_hw
    u, v, z = _project_points_xy(pos, width, height, cgrid.focal)
    ua = np.clip(np.rint(u).astype(np.intp), 0, width - 1)
    va = np.clip(np.rint(v).astype(np.intp), 0, height - 1)
    in_b = (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)

    uz = np.clip((u / cgrid.cell).astype(np.intp), 0, cgrid.grid_w - 1)
    vz = np.clip((v / cgrid.cell).astype(np.intp), 0, cgrid.grid_h - 1)
    z_min = np.full((cgrid.grid_h, cgrid.grid_w), np.inf, dtype=np.float64)
    z_max = np.full((cgrid.grid_h, cgrid.grid_w), -np.inf, dtype=np.float64)
    np.minimum.at(z_min, (vz[in_b], uz[in_b]), z[in_b])
    np.maximum.at(z_max, (vz[in_b], uz[in_b]), z[in_b])

    z_nbr = np.asarray(minimum_filter(z_min, size=3), dtype=np.float64)
    same_layer = np.isfinite(z_min) & (z_min <= z_nbr + 0.10)
    z_clean = np.where(same_layer, z_min, z_nbr)
    z_front = z_clean[vz, uz]
    thick = np.maximum(z_max[vz, uz] - z_front, 0.04)
    tol = np.minimum(0.038, 0.28 * thick)
    dz = z - z_front
    ramp = np.clip(
        1.0 - (dz - 0.50 * tol) / np.maximum(0.50 * tol, 1e-3), 0.0, 1.0
    )
    w_vis = np.where(in_b & sil[va, ua], ramp, 0.0).astype(np.float32)
    return w_vis, ua, va


def _exposure_ratio(
    photo_lin: npt.NDArray[np.float32],
    sam_lin: npt.NDArray[np.float32],
    w_vis: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Estimate bounded linear RGB exposure ratio from front-visible splats."""
    ratio = np.ones((3,), dtype=np.float32)
    front_hi = w_vis > 0.5
    if int(np.count_nonzero(front_hi)) < 16:
        return ratio
    med_p = np.median(photo_lin[front_hi], axis=0)
    med_s = np.median(sam_lin[front_hi], axis=0)
    if np.all(med_p > 0.02) and np.all(med_s > 0.02):
        ratio = np.clip(med_p / np.maximum(med_s, 1e-4), 0.85, 1.18).astype(
            np.float32
        )
    return ratio


def retexture_front_gaussians(
    gaussians: Gaussians3D,
    fg_rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> Gaussians3D:
    """Project photo RGB onto front-visible Gaussians without back-side bleed."""
    sil = np.asarray(alpha >= 0.5, dtype=np.bool_)
    cgrid = _coarse_grid_for_bbox(sil, focal_px, divisor=140.0, min_cell=2.0)
    if cgrid is None or gaussians.mean_vectors.shape[1] == 0:
        return gaussians
    pos = gaussians.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    w_vis, ua, va = _front_visibility_weights(pos, sil, cgrid)
    photo_lin = _srgb_to_linear(fg_rgb[va, ua])
    sam_lin = gaussians.colors[0].detach().cpu().numpy().astype(np.float32)
    ratio = _exposure_ratio(photo_lin, sam_lin, w_vis)
    blended = np.clip(
        (sam_lin * ratio[None, :]) * (1.0 - w_vis[:, None])
        + photo_lin * w_vis[:, None],
        0.0,
        1.0,
    ).astype(np.float32)
    dev, dtype = gaussians.colors.device, gaussians.colors.dtype
    return gaussians._replace(
        colors=torch.from_numpy(blended).to(dev, dtype).unsqueeze(0)
    )


def _slice_gaussians(
    gaussians: Gaussians3D,
    idx: npt.NDArray[np.intp],
    colors_np: npt.NDArray[np.float32],
) -> Gaussians3D:
    """Slice ``Gaussians3D`` at ``idx`` and assign linear ``colors_np``."""
    idx_t = torch.from_numpy(idx).to(gaussians.mean_vectors.device)
    col_t = torch.from_numpy(colors_np.astype(np.float32)).to(
        device=gaussians.colors.device, dtype=gaussians.colors.dtype
    )
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, idx_t],
        singular_values=gaussians.singular_values[:, idx_t],
        quaternions=gaussians.quaternions[:, idx_t],
        colors=col_t.unsqueeze(0),
        opacities=gaussians.opacities.reshape(1, -1)[:, idx_t],
    )


def _empty_gaussians_like(ref: Gaussians3D) -> Gaussians3D:
    """Return empty ``Gaussians3D`` matching ``ref`` device and dtypes."""
    dev = ref.mean_vectors.device
    p_dt = ref.mean_vectors.dtype
    c_dt = ref.colors.dtype
    return Gaussians3D(
        mean_vectors=torch.empty((1, 0, 3), device=dev, dtype=p_dt),
        singular_values=torch.empty((1, 0, 3), device=dev, dtype=p_dt),
        quaternions=torch.empty((1, 0, 4), device=dev, dtype=p_dt),
        colors=torch.empty((1, 0, 3), device=dev, dtype=c_dt),
        opacities=torch.empty((1, 0), device=dev, dtype=p_dt),
    )


def _pick_subdiv_spec(n_front: int, n_back: int, budget: int) -> _SubdivSpec:
    """Pick 3x3, 2x2, or 1x1 front subdivision staying inside budget."""
    if 9 * n_front + n_back <= budget:
        return _SubdivSpec(
            offs=(-0.65, 0.0, 0.65), tangent_scale=0.58, normal_scale=0.75
        )
    if 4 * n_front + n_back <= budget:
        return _SubdivSpec(
            offs=(-0.45, 0.45), tangent_scale=0.70, normal_scale=0.80
        )
    return _SubdivSpec(offs=(0.0,), tangent_scale=1.0, normal_scale=1.0)


def _prepare_front_texture_state(
    gaussians: Gaussians3D,
    fg_rgb: npt.NDArray[np.uint8],
    sil: npt.NDArray[np.bool_],
    cgrid: _CoarseDepthGrid,
) -> _FrontTextureState:
    """Compute front weights, photo RGB samples, and exposure-calibrated colors."""
    pos = gaussians.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    w_vis, ua, va = _front_visibility_weights(pos, sil, cgrid)
    photo_lin = _srgb_to_linear(fg_rgb[va, ua])
    sam_lin = gaussians.colors[0].detach().cpu().numpy().astype(np.float32)
    ratio = _exposure_ratio(photo_lin, sam_lin, w_vis)
    sam_corr = np.clip(sam_lin * ratio[None, :], 0.0, 1.0).astype(np.float32)
    return _FrontTextureState(
        w_vis=w_vis, sam_corr=sam_corr, photo_lin=photo_lin
    )


def _subdivide_front_arrays(
    front: Gaussians3D, spec: _SubdivSpec
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Generate tiled child positions, scales, quaternions, and opacities."""
    pos_f = front.mean_vectors[0].detach().cpu().numpy().astype(np.float64)
    sc_f = front.singular_values[0].detach().cpu().numpy().astype(np.float32)
    quats_f = front.quaternions[0].detach().cpu().numpy().astype(np.float32)
    opac_f = (
        front.opacities[0].reshape(-1).detach().cpu().numpy().astype(np.float32)
    )
    n_rep = len(spec.offs) ** 2
    if n_rep == 1:
        return pos_f, sc_f, quats_f, opac_f

    rmat = rotation_matrices_from_quaternions(torch.from_numpy(quats_f)).numpy()
    order = np.argsort(-sc_f, axis=1)
    row_i = np.arange(len(sc_f))[:, None]
    ax0 = rmat[row_i, :, order[:, 0:1]].squeeze(1) * sc_f[row_i, order[:, 0:1]]
    ax1 = rmat[row_i, :, order[:, 1:2]].squeeze(1) * sc_f[row_i, order[:, 1:2]]
    c_pos = np.concatenate(
        [pos_f + du * ax0 + dv * ax1 for du in spec.offs for dv in spec.offs],
        axis=0,
    )
    axis_mult = np.full_like(sc_f, spec.tangent_scale)
    axis_mult[row_i[:, 0], order[:, 2]] = spec.normal_scale
    return (
        c_pos,
        np.tile(sc_f * axis_mult, (n_rep, 1)),
        np.tile(quats_f, (n_rep, 1)),
        np.tile(opac_f, (n_rep,)),
    )


def _sample_child_colors(
    c_pos: npt.NDArray[np.float64],
    front_sam: npt.NDArray[np.float32],
    w_front: npt.NDArray[np.float32],
    surface: _PhotoSurface,
) -> npt.NDArray[np.float32]:
    """Sample crisp photo RGB at child centers inside the silhouette."""
    height, width = surface.sil.shape[:2]
    n_rep = len(c_pos) // max(len(front_sam), 1)
    z_c = np.maximum(c_pos[:, 2], _MIN_DEPTH)
    u_c = np.clip(
        np.rint(surface.focal * c_pos[:, 0] / z_c + width * 0.5).astype(
            np.intp
        ),
        0,
        width - 1,
    )
    v_c = np.clip(
        np.rint(surface.focal * c_pos[:, 1] / z_c + height * 0.5).astype(
            np.intp
        ),
        0,
        height - 1,
    )
    w_c = surface.sil[v_c, u_c].astype(np.float32) * np.tile(w_front, (n_rep,))
    c_sam = np.tile(front_sam, (n_rep, 1))
    c_photo = _srgb_to_linear(surface.rgb[v_c, u_c])
    return np.asarray(
        np.clip(
            c_sam * (1.0 - w_c[:, None]) + c_photo * w_c[:, None], 0.0, 1.0
        ),
        dtype=np.float32,
    )


def _pack_front_gaussians(
    ref: Gaussians3D,
    arrays: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
    ],
    c_col: npt.NDArray[np.float32],
) -> Gaussians3D:
    """Convert subdivided numpy arrays into device-matched ``Gaussians3D``."""
    c_pos, c_sc, c_q, c_op = arrays
    dev = ref.mean_vectors.device
    p_dt, c_dt = ref.mean_vectors.dtype, ref.colors.dtype
    return Gaussians3D(
        mean_vectors=torch.from_numpy(c_pos.astype(np.float32))
        .to(dev, p_dt)
        .unsqueeze(0),
        singular_values=torch.from_numpy(c_sc).to(dev, p_dt).unsqueeze(0),
        quaternions=torch.from_numpy(c_q).to(dev, p_dt).unsqueeze(0),
        colors=torch.from_numpy(c_col).to(dev, c_dt).unsqueeze(0),
        opacities=torch.from_numpy(c_op).to(dev, p_dt).unsqueeze(0),
    )


def densify_and_retexture_front_gaussians(
    gaussians: Gaussians3D,
    fg_rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    subject_budget: int,
    *,
    occluder_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[Gaussians3D, Gaussians3D]:
    """Subdivide front-visible Gaussians on tangent planes with photo RGB."""
    sil = np.asarray(alpha >= 0.5, dtype=np.bool_)
    if occluder_mask is not None and np.any(occluder_mask):
        sil = sil & ~np.asarray(occluder_mask, dtype=np.bool_)
    cgrid = _coarse_grid_for_bbox(sil, focal_px, divisor=140.0, min_cell=2.0)
    if cgrid is None or gaussians.mean_vectors.shape[1] == 0:
        return _empty_gaussians_like(gaussians), gaussians

    tex = _prepare_front_texture_state(gaussians, fg_rgb, sil, cgrid)
    idx_f = np.nonzero(tex.w_vis > 0.5)[0]
    idx_b = np.nonzero(tex.w_vis <= 0.5)[0]
    wb = tex.w_vis[idx_b, None]
    back_col = np.clip(
        tex.sam_corr[idx_b] * (1.0 - wb) + tex.photo_lin[idx_b] * wb, 0.0, 1.0
    ).astype(np.float32)
    back_g = _slice_gaussians(gaussians, idx_b, back_col)
    if len(idx_f) == 0:
        return _empty_gaussians_like(gaussians), back_g

    front_base = _slice_gaussians(gaussians, idx_f, tex.sam_corr[idx_f])
    spec = _pick_subdiv_spec(len(idx_f), len(idx_b), subject_budget)
    arrays = _subdivide_front_arrays(front_base, spec)
    c_col = _sample_child_colors(
        arrays[0],
        tex.sam_corr[idx_f],
        tex.w_vis[idx_f],
        _PhotoSurface(rgb=fg_rgb, sil=sil, focal=cgrid.focal),
    )
    return _pack_front_gaussians(gaussians, arrays, c_col), back_g


def subsample_gaussians_by_importance(
    gaussians: Gaussians3D, max_splats: int
) -> Gaussians3D:
    """Keep top ``max_splats`` Gaussians ranked by ``opacity * mean_scale``."""
    count = int(gaussians.mean_vectors.shape[1])
    if max_splats <= 0:
        return _empty_gaussians_like(gaussians)
    if count <= max_splats:
        return gaussians
    opac = gaussians.opacities.reshape(1, -1)[0]
    mean_scale = gaussians.singular_values[0].mean(dim=-1)
    scores = opac * mean_scale
    keep = torch.topk(scores, max_splats, largest=True, sorted=False).indices
    keep = torch.sort(keep).values
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, keep],
        singular_values=gaussians.singular_values[:, keep],
        quaternions=gaussians.quaternions[:, keep],
        colors=gaussians.colors[:, keep],
        opacities=gaussians.opacities.reshape(1, -1)[:, keep],
    )


__all__ = [
    "align_gaussians_to_silhouette",
    "apply_aniso_se3_points",
    "compute_silhouette_alignment_pose",
    "densify_and_retexture_front_gaussians",
    "retexture_front_gaussians",
    "subsample_gaussians_by_importance",
    "warp_gaussians_to_moge",
]
