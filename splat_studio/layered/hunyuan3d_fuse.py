"""Isotropic 7-DoF alignment, surface-tangent 3DGS lifting, and front fusion."""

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
)
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.foreground import normals_to_quaternions
from splat_studio.layered.hunyuan3d import Hunyuan3DPrediction
from splat_studio.layered.hunyuan3d_bust import BustCropRegion
from splat_studio.layered.hunyuan3d_raster import (
    DEFAULT_PAINT_WEIGHTS,
    CanonicalPaintMesh,
    PaintCamera,
    get_paint_view_matrix,
    project_points_visibility,
    rasterize_depth_zbuffer,
    rasterize_mesh_buffers,
)
from splat_studio.layered.lhmpp_fuse import srgb_to_linear
from splat_studio.layered.subject360_fuse import (
    Subject360FuseResult,
    _mask_gaussians,
    _to_ndc_gaussians,
    _trimmed_metric_median,
    _valid_gaussian_mask,
)

_MIN_DEPTH = 1e-4
_OPT_LONG_EDGE = 320.0
_MAX_ROT_RAD = math.radians(25.0)
_MAX_SURFACE_SPLATS = 420_000
_SURFACE_OPACITY = 0.92
_RADIUS_FACTOR = 1.45
_NORMAL_THICKNESS_RATIO = 0.15


@dataclass(frozen=True)
class Hunyuan3DFuseInput:
    """Inputs for fusing sculpted Hunyuan3D geometry with the real photo."""

    fg_rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    clean_pts: npt.NDArray[np.float32]
    focal_px: float
    pred: Hunyuan3DPrediction
    subject_budget: int
    device: torch.device | None = None


@dataclass(frozen=True)
class IsotropicSimilarity:
    """Pure 7-DoF rigid+uniform-scale transform (zero Z-anisotropy)."""

    rotation: npt.NDArray[np.float32]
    scale: float
    translation: npt.NDArray[np.float32]
    pivot: npt.NDArray[np.float32]

    def apply_points(
        self, pts: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """Transform points from canonical Paint space to metric OpenCV."""
        centered = pts - self.pivot[None, :]
        return (
            (centered * self.scale) @ self.rotation.T
            + self.translation[None, :]
        ).astype(np.float32)

    def apply_normals(
        self, normals: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """Rotate unit normals into metric OpenCV camera space."""
        rot_n = normals @ self.rotation.T
        lens = np.linalg.norm(rot_n, axis=-1, keepdims=True)
        return np.where(
            lens > 1e-8, rot_n / np.maximum(lens, 1e-8), rot_n
        ).astype(np.float32)


@dataclass(frozen=True)
class SculptedMesh:
    """Metric OpenCV mesh vertices/normals after silhouette & depth sculpt."""

    verts_cv: npt.NDArray[np.float32]
    vnrm_cv: npt.NDArray[np.float32]
    scale: float


@dataclass(frozen=True)
class _SampledSurface:
    pts_cano: npt.NDArray[np.float32]
    nrm_cano: npt.NDArray[np.float32]
    pts_cv: npt.NDArray[np.float32]
    nrm_cv: npt.NDArray[np.float32]
    radii_tan: npt.NDArray[np.float32]


@dataclass(frozen=True)
class _SilCtx:
    pts_sub: npt.NDArray[np.float64]
    pivot: npt.NDArray[np.float64]
    dt_out: npt.NDArray[np.float64]
    target_xy: npt.NDArray[np.float64]
    grid_w: int
    grid_h: int
    focal: float
    target_z: float


def canonical_to_opencv_base_rotation() -> npt.NDArray[np.float32]:
    """Base rotation mapping Paint canonical axes to OpenCV camera space."""
    w2c_front = get_paint_view_matrix(PaintCamera(0.0, 0.0))
    # Canonical mesh places head at -Z_c / feet at +Z_c, so w2c_front maps
    # head to -Y_cam (top) and feet to +Y_cam (bottom) = OpenCV +Y down.
    # Flipping only Z restores right-handed OpenCV coordinates (+X, +Y, +Z).
    flip = np.diag(np.array([1.0, 1.0, -1.0], dtype=np.float32))
    return (flip @ w2c_front[:3, :3]).astype(np.float32)


def _clamp_7dof(
    params: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    trans = np.asarray(params[:3], dtype=np.float64)
    scale = float(np.exp(np.clip(params[3], -1.2, 1.2)))
    rvec = np.asarray(params[4:7], dtype=np.float64)
    ang = float(np.linalg.norm(rvec))
    if ang > _MAX_ROT_RAD and ang > 1e-8:
        rvec = rvec * (_MAX_ROT_RAD / ang)
    rot = Rotation.from_rotvec(rvec).as_matrix()
    return trans, scale, rot


def _align_objective(params: npt.NDArray[np.float64], ctx: _SilCtx) -> float:
    trans, scale, rot = _clamp_7dof(params)
    pts = ((ctx.pts_sub * scale) @ rot.T) + ctx.pivot + trans
    z = np.maximum(pts[:, 2], _MIN_DEPTH)
    u = ctx.focal * pts[:, 0] / z + ctx.grid_w * 0.5
    v = ctx.focal * pts[:, 1] / z + ctx.grid_h * 0.5
    ui = np.clip(np.rint(u).astype(np.intp), 0, ctx.grid_w - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, ctx.grid_h - 1)
    oob = (
        np.maximum(0.0, -u)
        + np.maximum(0.0, u - (ctx.grid_w - 1))
        + np.maximum(0.0, -v)
        + np.maximum(0.0, v - (ctx.grid_h - 1))
    )
    loss_out = float(np.mean((ctx.dt_out[vi, ui] + oob) ** 2))
    d_cov, _ = cKDTree(np.stack([u, v], axis=1)).query(ctx.target_xy)
    loss_cov = float(np.mean(d_cov**2))
    loss_z = ((float(np.percentile(z, 15)) - ctx.target_z) / 0.05) ** 2
    rvec = np.asarray(params[4:7], dtype=np.float64)
    return loss_out + 2.5 * loss_cov + loss_z + 3.0 * float(np.sum(rvec * rvec))


def _sample_target_xy(
    sil: npt.NDArray[np.bool_], rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    dt_in = np.asarray(distance_transform_edt(sil), dtype=np.float64)
    ey, ex = np.nonzero(sil & (dt_in <= 1.5))
    sy, sx = np.nonzero(sil)
    e_sel = rng.choice(len(ex), size=min(250, len(ex)), replace=False)
    i_sel = rng.choice(len(sx), size=min(250, len(sx)), replace=False)
    return np.concatenate(
        [
            np.stack([ex[e_sel], ey[e_sel]], axis=1),
            np.stack([sx[i_sel], sy[i_sel]], axis=1),
        ],
        axis=0,
    ).astype(np.float64)


def _build_sil_ctx(
    pts_init: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    target_z: float,
) -> _SilCtx:
    h, w = alpha.shape[:2]
    scale_opt = min(1.0, _OPT_LONG_EDGE / float(max(h, w)))
    gw, gh = max(8, round(w * scale_opt)), max(8, round(h * scale_opt))
    mask_u8 = (alpha >= 0.5).astype(np.uint8)
    sil = cv2.resize(mask_u8, (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
    dt_out = np.asarray(distance_transform_edt(~sil), dtype=np.float64)
    rng = np.random.default_rng(42)
    tgt_xy = _sample_target_xy(sil, rng)
    pivot = np.median(pts_init.astype(np.float64), axis=0)
    p_sel = rng.choice(
        len(pts_init), size=min(4000, len(pts_init)), replace=False
    )
    return _SilCtx(
        pts_sub=pts_init[p_sel].astype(np.float64) - pivot,
        pivot=pivot,
        dt_out=dt_out,
        target_xy=tgt_xy,
        grid_w=gw,
        grid_h=gh,
        focal=max(focal_px, 1e-3) * scale_opt,
        target_z=target_z,
    )


def _init_isotropic_pose(
    v_rot: npt.NDArray[np.float32], moge_pts: npt.NDArray[np.float32]
) -> tuple[float, npt.NDArray[np.float32]]:
    m_lo, m_hi = np.percentile(moge_pts, [2, 98], axis=0)
    p_lo, p_hi = np.percentile(v_rot, [2, 98], axis=0)
    init_s = float(m_hi[1] - m_lo[1]) / max(float(p_hi[1] - p_lo[1]), 1e-3)
    init_t = (0.5 * (m_lo + m_hi)).astype(np.float32)
    return init_s, init_t


def align_mesh_to_silhouette_isotropic(
    cano_mesh: CanonicalPaintMesh,
    clean_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> IsotropicSimilarity:
    """Fit pure 7-DoF isotropic similarity transform preserving Z depth."""
    z_ok = np.isfinite(clean_pts[..., 2]) & (clean_pts[..., 2] > _MIN_DEPTH)
    moge_pts = clean_pts[(alpha >= 0.5) & z_ok]
    if len(moge_pts) < 8:
        raise ValueError("Insufficient valid MoGe-3 foreground pixels.")
    base_rot = canonical_to_opencv_base_rotation()
    v_cano = cano_mesh.vertices
    pivot = np.median(v_cano, axis=0).astype(np.float32)
    v_rot = ((v_cano - pivot[None, :]) @ base_rot.T).astype(np.float32)
    init_s, init_t = _init_isotropic_pose(v_rot, moge_pts)
    pts_init = (v_rot * init_s + init_t[None, :]).astype(np.float32)
    ctx = _build_sil_ctx(
        pts_init, alpha, focal_px, float(np.median(moge_pts[:, 2]))
    )
    x0 = np.zeros(7, dtype=np.float64)
    res = minimize(
        _align_objective,
        x0,
        args=(ctx,),
        method="Powell",
        options={"maxiter": 40, "ftol": 1e-3},
    )
    d_t, d_s, d_r = _clamp_7dof(res.x if np.isfinite(res.x).all() else x0)
    rot_final = (d_r @ base_rot.astype(np.float64)).astype(np.float32)
    t_final = (
        d_r @ (d_s * (init_t.astype(np.float64) - ctx.pivot)) + ctx.pivot + d_t
    ).astype(np.float32)
    return IsotropicSimilarity(
        rotation=rot_final,
        scale=float(init_s * d_s),
        translation=t_final,
        pivot=pivot,
    )


def _compute_outward_normals_cv(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.float32]:
    """Compute area-weighted unit vertex normals oriented strictly outward."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    acc = np.zeros_like(verts, dtype=np.float32)
    np.add.at(acc, faces[:, 0], fn)
    np.add.at(acc, faces[:, 1], fn)
    np.add.at(acc, faces[:, 2], fn)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    nrm = np.where(norms > 1e-8, acc / np.maximum(norms, 1e-8), 0.0)
    center = np.mean(verts.astype(np.float64), axis=0)
    c0, c1, c2 = (
        v0.astype(np.float64) - center,
        v1.astype(np.float64) - center,
        v2.astype(np.float64) - center,
    )
    vol = float(np.sum(np.einsum("ij,ij->i", c0, np.cross(c1, c2))) / 6.0)
    return (-nrm if vol < 0.0 else nrm).astype(np.float32)


def _sample_tps_correspondences(
    mesh_sil: npt.NDArray[np.bool_], tgt_sil: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    dt_m = np.asarray(distance_transform_edt(mesh_sil), dtype=np.float64)
    dt_t = np.asarray(distance_transform_edt(tgt_sil), dtype=np.float64)
    my, mx = np.nonzero(mesh_sil & (dt_m <= 1.5))
    ty, tx = np.nonzero(tgt_sil & (dt_t <= 1.5))
    if len(mx) < 8 or len(tx) < 8:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty, 0.0
    m_xy = np.stack((mx, my), axis=1).astype(np.float64)
    t_xy = np.stack((tx, ty), axis=1).astype(np.float64)
    _, nn_mt = cKDTree(t_xy).query(m_xy)
    disp = t_xy[nn_mt] - m_xy
    _, xs = np.nonzero(tgt_sil)
    subj_w = float(max(int(xs.max() - xs.min()) + 1, 1))
    max_shift = max(4.0, min(18.0, 0.045 * subj_w))
    d_mag = np.linalg.norm(disp, axis=1, keepdims=True)
    disp = disp * np.minimum(1.0, max_shift / np.maximum(d_mag, 1e-6))
    step = max(1, len(m_xy) // 180)
    src_xy, dst_disp = m_xy[::step], disp[::step]
    iy, ix = np.nonzero(mesh_sil & (dt_m >= max(4.0, 0.14 * subj_w)))
    if len(ix) >= 8:
        istep = max(1, len(ix) // 60)
        pin_xy = np.stack((ix[::istep], iy[::istep]), axis=1).astype(np.float64)
        src_xy = np.concatenate((src_xy, pin_xy), axis=0)
        dst_disp = np.concatenate((dst_disp, np.zeros_like(pin_xy)), axis=0)
    return src_xy, dst_disp, max_shift


def _apply_tps_xy(
    verts_cv: npt.NDArray[np.float32],
    src_dst: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float],
    grid_hw: tuple[int, int],
    focal_s: tuple[float, float],
) -> npt.NDArray[np.float32]:
    src_xy, dst_disp, max_shift = src_dst
    hg, wg = grid_hw
    focal_px, s = focal_s
    rbf = RBFInterpolator(
        src_xy,
        dst_disp,
        kernel="thin_plate_spline",
        smoothing=3.0 * len(src_xy),
    )
    fg = max(focal_px, 1e-3) * s
    z = np.maximum(verts_cv[:, 2].astype(np.float64), _MIN_DEPTH)
    uv = np.stack(
        (
            fg * verts_cv[:, 0] / z + wg * 0.5,
            fg * verts_cv[:, 1] / z + hg * 0.5,
        ),
        axis=1,
    )
    lim = max_shift / max(s, 1e-6)
    v_disp = np.clip(rbf(uv) / max(s, 1e-6), -lim, lim)
    out = verts_cv.copy()
    ray = verts_cv[:, 2] / max(focal_px, 1e-3)
    out[:, 0] += (v_disp[:, 0] * ray).astype(np.float32)
    out[:, 1] += (v_disp[:, 1] * ray).astype(np.float32)
    return out


def _snap_silhouette_xy(
    verts_cv: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> npt.NDArray[np.float32]:
    """Gently warp outer contour along rays to match BiRefNet silhouette."""
    sil_full = alpha >= 0.5
    if not np.any(sil_full):
        return verts_cv
    z_buf, s = _rasterize_opencv_depth(
        verts_cv, faces, alpha.shape[:2], focal_px, max_edge=320.0
    )
    mesh_sil = binary_fill_holes(
        binary_closing(np.isfinite(z_buf), structure=np.ones((3, 3), bool))
    )
    hg, wg = mesh_sil.shape
    tgt_sil = (
        cv2.resize(
            sil_full.astype(np.uint8), (wg, hg), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    if not (np.any(mesh_sil) and np.any(tgt_sil)):
        return verts_cv
    src_dst = _sample_tps_correspondences(mesh_sil, tgt_sil)
    if len(src_dst[0]) < 8:
        return verts_cv
    return _apply_tps_xy(verts_cv, src_dst, (hg, wg), (focal_px, s))


def _build_mesh_laplacian(
    num_verts: int, faces: npt.NDArray[np.int32]
) -> csr_matrix:
    """Build sparse symmetric positive-semidefinite combinatorial Laplacian."""
    e01, e12, e20 = faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]
    edges = np.concatenate(
        (e01, e12, e20, e01[:, [1, 0]], e12[:, [1, 0]], e20[:, [1, 0]]), axis=0
    )
    adj = coo_matrix(
        (np.ones(len(edges), dtype=np.float64), (edges[:, 0], edges[:, 1])),
        shape=(num_verts, num_verts),
    ).tocsr()
    adj.data.fill(1.0)
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    return (diags(deg) - adj).tocsr()


def _solve_laplacian_dz(
    faces: npt.NDArray[np.int32],
    w_front: npt.NDArray[np.float64],
    w_back: npt.NDArray[np.float64],
    dz_target: npt.NDArray[np.float64],
    lam: float = 0.65,
) -> npt.NDArray[np.float32] | None:
    """Solve SPD screened Laplacian system via Jacobi-preconditioned CG."""
    lap = _build_mesh_laplacian(len(dz_target), faces)
    mat = (lam * lap + diags(w_front + w_back + 1e-4)).tocsr()
    diag_inv = 1.0 / np.maximum(mat.diagonal(), 1e-8)
    precond = LinearOperator(mat.shape, matvec=lambda x: x * diag_inv)
    sol, _ = cg(mat, w_front * dz_target, rtol=1e-4, maxiter=300, M=precond)
    if not np.isfinite(sol).all():
        return None
    return np.asarray(sol, dtype=np.float32)


def _fit_affine_relief_target(
    verts_cv: npt.NDArray[np.float32],
    z_moge: npt.NDArray[np.float32],
    anchor: npt.NDArray[np.bool_],
    z_span: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]] | None:
    """Restrict sculpting to high-correlation head region with affine fit."""
    y_min = float(np.percentile(verts_cv[:, 1], 1))
    y_max = float(np.percentile(verts_cv[:, 1], 99))
    y_cut = y_min + 0.18 * max(y_max - y_min, 1e-3)
    head_anc = anchor & (verts_cv[:, 1] <= y_cut)
    # Fall back to full anchor only on non-standing/compact shapes (e.g. unit).
    use_anc = head_anc if int(np.count_nonzero(head_anc)) >= 32 else anchor
    if int(np.count_nonzero(use_anc)) < 16:
        return None
    zm = z_moge[use_anc].astype(np.float64)
    zv = verts_cv[use_anc, 2].astype(np.float64)
    if float(np.std(zm)) < 1e-5 or float(np.std(zv)) < 1e-5:
        return None
    corr = float(np.corrcoef(zv, zm)[0, 1])
    if not np.isfinite(corr) or corr < 0.60:
        return None
    zm_med, zv_med = float(np.median(zm)), float(np.median(zv))
    scale_z = float(np.dot(zv - zv_med, zm - zm_med)) / max(
        float(np.dot(zm - zm_med, zm - zm_med)), 1e-8
    )
    scale_z = float(np.clip(scale_z, 0.8, 2.5))
    dz_fit = (zv_med + scale_z * (zm - zm_med)) - zv
    tol = min(0.035, max(0.015, 0.08 * max(z_span, 0.1)))
    dz_target = np.zeros(len(verts_cv), dtype=np.float64)
    dz_target[use_anc] = np.clip(dz_fit, -tol, tol)
    return dz_target, use_anc


def _front_anchor_mask(
    verts_cv: npt.NDArray[np.float32],
    vnrm_cv: npt.NDArray[np.float32],
    zbuf_scale: tuple[npt.NDArray[np.float32], float],
    inputs: Hunyuan3DFuseInput,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float32], float]:
    h, w = inputs.alpha.shape[:2]
    zbuf, scale = zbuf_scale
    gh, gw = zbuf.shape
    z = np.maximum(verts_cv[:, 2], _MIN_DEPTH)
    u = (inputs.focal_px * verts_cv[:, 0] / z + w * 0.5).astype(np.float32)
    v = (inputs.focal_px * verts_cv[:, 1] / z + h * 0.5).astype(np.float32)
    in_b = (u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
    ub = np.clip(np.rint(u * scale).astype(np.intp), 0, gw - 1)
    vb = np.clip(np.rint(v * scale).astype(np.intp), 0, gh - 1)
    z_span = float(
        np.percentile(verts_cv[:, 2], 95) - np.percentile(verts_cv[:, 2], 5)
    )
    eps_z = max(0.008, 0.018 * max(z_span, 0.1))
    dt_in = np.asarray(distance_transform_edt(inputs.alpha >= 0.5), np.float32)
    a_v = _bilinear_sample_rgb(inputs.alpha[..., None], u, v)[:, 0]
    dt_v = _bilinear_sample_rgb(dt_in[..., None], u, v)[:, 0]
    z_moge = _bilinear_sample_rgb(inputs.clean_pts[..., 2:3], u, v)[:, 0]
    anc = (
        in_b
        & np.isfinite(zbuf[vb, ub])
        & (z <= zbuf[vb, ub] + eps_z)
        & (vnrm_cv[:, 2] < -0.25)
        & (dt_v >= 2.0)
        & (a_v >= 0.85)
        & np.isfinite(z_moge)
        & (z_moge > _MIN_DEPTH)
    )
    return anc, z_moge, z_span


def _sculpt_front_depth_laplacian(
    verts_cv: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    vnrm_cv: npt.NDArray[np.float32],
    inputs: Hunyuan3DFuseInput,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Anchor visible front relief via affine-matched MoGe-3 head sculpting."""
    zbuf_scale = _rasterize_opencv_depth(
        verts_cv, faces, inputs.alpha.shape[:2], inputs.focal_px, max_edge=512.0
    )
    anchor, z_moge, z_span = _front_anchor_mask(
        verts_cv, vnrm_cv, zbuf_scale, inputs
    )
    fit = _fit_affine_relief_target(verts_cv, z_moge, anchor, z_span)
    if fit is None:
        return verts_cv, vnrm_cv
    dz_target, use_anc = fit
    w_front = np.where(
        use_anc, 1.4 * _smoothstep(0.25, 0.65, -vnrm_cv[:, 2]), 0.0
    ).astype(np.float64)
    w_back = (0.35 * _smoothstep(0.05, 0.35, vnrm_cv[:, 2])).astype(np.float64)
    dz = _solve_laplacian_dz(faces, w_front, w_back, dz_target, lam=0.80)
    if dz is None:
        return verts_cv, vnrm_cv
    sculpted = verts_cv.copy()
    s_ray = (sculpted[:, 2] + dz) / np.maximum(sculpted[:, 2], _MIN_DEPTH)
    sculpted[:, 0] *= s_ray
    sculpted[:, 1] *= s_ray
    sculpted[:, 2] += dz
    return sculpted, _compute_outward_normals_cv(sculpted, faces)


def sculpt_mesh_front_to_moge(
    cano_mesh: CanonicalPaintMesh,
    sim: IsotropicSimilarity,
    inputs: Hunyuan3DFuseInput,
) -> SculptedMesh:
    """Snap outer silhouette and sculpt visible front relief to MoGe-3."""
    verts_cv = sim.apply_points(cano_mesh.vertices)
    verts_snapped = _snap_silhouette_xy(
        verts_cv, cano_mesh.faces, inputs.alpha, inputs.focal_px
    )
    vnrm_cv = _compute_outward_normals_cv(verts_snapped, cano_mesh.faces)
    sculpted_v, sculpted_n = _sculpt_front_depth_laplacian(
        verts_snapped, cano_mesh.faces, vnrm_cv, inputs
    )
    return SculptedMesh(sculpted_v, sculpted_n, sim.scale)


def _triangle_sample_counts(
    areas: npt.NDArray[np.float64],
    front_mask: npt.NDArray[np.bool_],
    total_budget: int,
) -> npt.NDArray[np.int64]:
    n_f = len(areas)
    front_budget = round(total_budget * 0.60)
    back_budget = max(1, total_budget - front_budget)
    counts = np.zeros(n_f, dtype=np.int64)
    for mask, sub_budget in (
        (front_mask, front_budget),
        (~front_mask, back_budget),
    ):
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        sub_a = np.maximum(areas[idx], 1e-12)
        raw = sub_a / float(sub_a.sum()) * float(sub_budget)
        alloc = np.floor(raw).astype(np.int64)
        rem = max(0, sub_budget - int(alloc.sum()))
        if rem > 0:
            frac_order = np.argsort(-(raw - alloc))[: min(rem, idx.size)]
            alloc[frac_order] += 1
        counts[idx] = alloc
    return counts


def _bary_interp(
    verts: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    tri: npt.NDArray[np.int32],
    weights: tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
    ],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    b0, b1, b2 = weights
    pts = (
        b0 * verts[tri[:, 0]] + b1 * verts[tri[:, 1]] + b2 * verts[tri[:, 2]]
    ).astype(np.float32)
    n_raw = (
        b0 * normals[tri[:, 0]]
        + b1 * normals[tri[:, 1]]
        + b2 * normals[tri[:, 2]]
    )
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    return pts, (n_raw / np.maximum(n_len, 1e-8)).astype(np.float32)


def _sample_radii(
    areas_m: npt.NDArray[np.float64],
    counts: npt.NDArray[np.int64],
    f_ids: npt.NDArray[np.int64],
) -> npt.NDArray[np.float32]:
    per_a = areas_m[f_ids] / np.maximum(counts[f_ids].astype(np.float64), 1.0)
    radii = (_RADIUS_FACTOR * np.sqrt(per_a / math.pi)).astype(np.float32)
    lo, hi = (
        float(np.percentile(radii, 2)) * 0.5,
        float(np.percentile(radii, 98)) * 2.5,
    )
    return np.clip(radii, max(lo, 1e-5), max(hi, 1e-4))


def _stratified_face_ids(
    v_cv: npt.NDArray[np.float32],
    n_cv: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    budget: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    v0, v1, v2 = v_cv[faces[:, 0]], v_cv[faces[:, 1]], v_cv[faces[:, 2]]
    areas_m = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).astype(
        np.float64
    )
    fn_cv = n_cv[faces[:, 0]] + n_cv[faces[:, 1]] + n_cv[faces[:, 2]]
    fn_z = fn_cv[:, 2] / np.maximum(np.linalg.norm(fn_cv, axis=1), 1e-8)
    counts = _triangle_sample_counts(areas_m, fn_z < -0.15, budget)
    f_ids = np.repeat(np.arange(len(faces), dtype=np.int64), counts)
    return f_ids, _sample_radii(areas_m, counts, f_ids)


def sample_surface_gaussians(
    cano_mesh: CanonicalPaintMesh,
    sim: IsotropicSimilarity,
    budget: int,
    sculpted: SculptedMesh | None = None,
) -> _SampledSurface:
    """Sample stratified barycentric surface-tangent Gaussians on mesh."""
    total_budget = max(64, min(budget, _MAX_SURFACE_SPLATS))
    v_cv = (
        sculpted.verts_cv
        if sculpted is not None
        else sim.apply_points(cano_mesh.vertices)
    )
    n_cv = (
        sculpted.vnrm_cv
        if sculpted is not None
        else sim.apply_normals(cano_mesh.outward_normals)
    )
    f_ids, radii = _stratified_face_ids(
        v_cv, n_cv, cano_mesh.faces, total_budget
    )
    rng = np.random.default_rng(7)
    r1 = np.sqrt(rng.random(len(f_ids), dtype=np.float32))
    r2 = rng.random(len(f_ids), dtype=np.float32)
    one = np.float32(1.0)
    b_w = ((one - r1)[:, None], (r1 * (one - r2))[:, None], (r1 * r2)[:, None])
    tri = cano_mesh.faces[f_ids]
    pts_c, n_c = _bary_interp(
        cano_mesh.vertices, cano_mesh.outward_normals, tri, b_w
    )
    pts_cv, nrm_cv = _bary_interp(v_cv, n_cv, tri, b_w)
    return _SampledSurface(pts_c, n_c, pts_cv, nrm_cv, radii)


def _bilinear_sample_rgb(
    img: npt.NDArray[np.float32],
    u: npt.NDArray[np.float32],
    v: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    h, w = img.shape[:2]
    uc = np.clip(u, 0.0, float(w - 1))
    vc = np.clip(v, 0.0, float(h - 1))
    x0 = np.floor(uc).astype(np.intp)
    y0 = np.floor(vc).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (uc - x0)[:, None]
    fy = (vc - y0)[:, None]
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    return np.asarray(top * (1.0 - fy) + bot * fy, dtype=np.float32)


def _dilate_view_fg(
    view: npt.NDArray[np.uint8], valid_mask: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float32]:
    view_f = view.astype(np.float32) / 255.0
    if not np.any(valid_mask):
        return view_f
    _, nn_idx = distance_transform_edt(~valid_mask, return_indices=True)
    return np.asarray(view_f[nn_idx[0], nn_idx[1]], dtype=np.float32)


def _bake_paint_colors(
    surf: _SampledSurface,
    cano_mesh: CanonicalPaintMesh,
    paint_views: tuple[npt.NDArray[np.uint8], ...],
    paint_cams: tuple[PaintCamera, ...],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    n_pts = len(surf.pts_cano)
    acc = np.zeros((n_pts, 3), dtype=np.float32)
    w_sum = np.zeros(n_pts, dtype=np.float32)
    for idx, (view, cam) in enumerate(
        zip(paint_views, paint_cams, strict=True)
    ):
        buf = rasterize_mesh_buffers(cano_mesh, cam)
        u, v, vis, w = project_points_visibility(
            surf.pts_cano, surf.nrm_cano, buf.depth, cam, eps_z=0.02
        )
        if not np.any(vis):
            continue
        v_wt = float(
            DEFAULT_PAINT_WEIGHTS[idx]
            if idx < len(DEFAULT_PAINT_WEIGHTS)
            else 0.3
        )
        rgb_s = _bilinear_sample_rgb(
            _dilate_view_fg(view, buf.valid_mask), u[vis], v[vis]
        )
        ww = (w[vis] * v_wt).astype(np.float32)
        acc[vis] += rgb_s * ww[:, None]
        w_sum[vis] += ww
    colored = w_sum > 1e-6
    out = np.full((n_pts, 3), 0.5, dtype=np.float32)
    if np.any(colored):
        out[colored] = acc[colored] / w_sum[colored, None]
    if np.any(~colored) and np.any(colored):
        _, nn = cKDTree(surf.pts_cano[colored]).query(
            surf.pts_cano[~colored], k=1
        )
        out[~colored] = out[colored][nn]
    return np.clip(out, 0.0, 1.0), colored


def _rasterize_opencv_depth(
    verts_cv: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    shape_hw: tuple[int, int],
    focal_px: float,
    max_edge: float = 512.0,
) -> tuple[npt.NDArray[np.float32], float]:
    """Rasterize exact perspective triangle depth buffer in photo camera."""
    h, w = shape_hw
    scale = min(1.0, max_edge / float(max(h, w)))
    gw, gh = max(16, round(w * scale)), max(16, round(h * scale))
    f_g = focal_px * scale
    z = np.maximum(verts_cv[:, 2], _MIN_DEPTH).astype(np.float32)
    u = (f_g * verts_cv[:, 0] / z + gw * 0.5).astype(np.float32)
    v = (f_g * verts_cv[:, 1] / z + gh * 0.5).astype(np.float32)
    return rasterize_depth_zbuffer(faces, u, v, z, (gh, gw)), scale


def _smoothstep(
    lo: float, hi: float, x: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float32)


def _rim_erosion_factor(
    alpha: npt.NDArray[np.float32],
    u: npt.NDArray[np.float32],
    v: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    sil = alpha >= 0.5
    dt_in = np.asarray(distance_transform_edt(sil), dtype=np.float32)
    ys, xs = np.nonzero(sil)
    subj_span = float(
        max(
            int(ys.max() - ys.min()) if ys.size else 1,
            int(xs.max() - xs.min()) if xs.size else 1,
        )
    )
    rim_hi = max(3.5, min(8.0, 0.003 * subj_span))
    a_s = _bilinear_sample_rgb(alpha[..., None], u, v)[:, 0]
    dt_s = _bilinear_sample_rgb(dt_in[..., None], u, v)[:, 0]
    return a_s, _smoothstep(1.5, rim_hi, dt_s)


def _compute_front_blend_weights(
    surf: _SampledSurface,
    alpha: npt.NDArray[np.float32],
    zbuf: npt.NDArray[np.float32],
    focal_px: float,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    h, w = alpha.shape[:2]
    z = np.maximum(surf.pts_cv[:, 2], _MIN_DEPTH)
    u = (focal_px * surf.pts_cv[:, 0] / z + w * 0.5).astype(np.float32)
    v = (focal_px * surf.pts_cv[:, 1] / z + h * 0.5).astype(np.float32)
    in_b = (u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
    gh, gw = zbuf.shape
    zb = zbuf[
        np.clip(np.rint(v * (gh / h)).astype(np.intp), 0, gh - 1),
        np.clip(np.rint(u * (gw / w)).astype(np.intp), 0, gw - 1),
    ]
    z_span = float(
        np.percentile(surf.pts_cv[:, 2], 95)
        - np.percentile(surf.pts_cv[:, 2], 5)
    )
    eps_z = max(0.008, 0.018 * max(z_span, 0.1))
    a_s, rim_w = _rim_erosion_factor(alpha, u, v)
    vis = in_b & np.isfinite(zb) & (z <= zb + eps_z)
    vis &= (surf.nrm_cv[:, 2] < -0.30) & (a_s >= 0.50)
    w_f = (
        _smoothstep(0.35, 0.65, -surf.nrm_cv[:, 2])
        * _smoothstep(0.50, 0.90, a_s)
        * rim_w
    )
    return u, v, vis, a_s, np.where(vis, w_f, 0.0).astype(np.float32)


def _exposure_match_paint(
    paint_srgb: npt.NDArray[np.float32],
    photo_s: npt.NDArray[np.float32],
    calib_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    if int(np.count_nonzero(calib_mask)) < 32:
        return paint_srgb
    med_p = np.median(photo_s[calib_mask], axis=0)
    med_m = np.median(paint_srgb[calib_mask], axis=0)
    if not (np.all(med_m > 0.04) and np.all(med_p > 0.04)):
        return paint_srgb
    gain = np.clip(med_p / med_m, 0.80, 1.25).astype(np.float32)
    return np.asarray(
        np.clip(paint_srgb * gain[None, :], 0.0, 1.0), dtype=np.float32
    )


def _blend_real_photo_front(
    surf: _SampledSurface,
    paint_srgb: npt.NDArray[np.float32],
    inputs: Hunyuan3DFuseInput,
    mesh_cv: tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]],
) -> npt.NDArray[np.float32]:
    h, w = inputs.fg_rgb.shape[:2]
    zbuf, _ = _rasterize_opencv_depth(
        mesh_cv[0], mesh_cv[1], (h, w), inputs.focal_px
    )
    u, v, front_vis, a_s, w_front = _compute_front_blend_weights(
        surf, inputs.alpha, zbuf, inputs.focal_px
    )
    photo_s = _bilinear_sample_rgb(
        inputs.fg_rgb.astype(np.float32) / 255.0, u, v
    )
    calib = front_vis & (surf.nrm_cv[:, 2] < -0.55) & (a_s >= 0.90)
    paint_srgb = _exposure_match_paint(paint_srgb, photo_s, calib)
    blended = photo_s * w_front[:, None] + paint_srgb * (1.0 - w_front[:, None])
    return np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)


@dataclass(frozen=True)
class _BustAlignCtx:
    sil_ctx: _SilCtx
    anchor_sub: npt.NDArray[np.float64]
    body_tree: cKDTree


def _bust_align_objective(
    params: npt.NDArray[np.float64], ctx: _BustAlignCtx
) -> float:
    trans, scale, rot = _clamp_7dof(params)
    s = ctx.sil_ctx
    pts = ((s.pts_sub * scale) @ rot.T) + s.pivot + trans
    z = np.maximum(pts[:, 2], _MIN_DEPTH)
    u = s.focal * pts[:, 0] / z + s.grid_w * 0.5
    v = s.focal * pts[:, 1] / z + s.grid_h * 0.5
    ui = np.clip(np.rint(u).astype(np.intp), 0, s.grid_w - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, s.grid_h - 1)
    oob = (
        np.maximum(0.0, -u)
        + np.maximum(0.0, u - (s.grid_w - 1))
        + np.maximum(0.0, -v)
        + np.maximum(0.0, v - (s.grid_h - 1))
    )
    loss_out = float(np.mean((s.dt_out[vi, ui] + oob) ** 2))
    d_cov, _ = cKDTree(np.stack([u, v], axis=1)).query(s.target_xy)
    loss_cov = float(np.mean(d_cov**2))
    anc_pts = ((ctx.anchor_sub * scale) @ rot.T) + s.pivot + trans
    d3, _ = ctx.body_tree.query(anc_pts)
    loss_3d = float(np.mean(d3**2))
    rvec = np.asarray(params[4:7], dtype=np.float64)
    return (
        loss_out
        + 2.5 * loss_cov
        + 40.0 * loss_3d
        + 3.0 * float(np.sum(rvec**2))
    )


def _bust_initial_pose(
    v_rot: npt.NDArray[np.float32],
    full_verts_cv: npt.NDArray[np.float32],
    bust_region: BustCropRegion,
    focal_px: float,
) -> tuple[float, npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    h = bust_region.full_bust_mask.shape[0]
    z_f = np.maximum(full_verts_cv[:, 2], _MIN_DEPTH)
    v_f = focal_px * full_verts_cv[:, 1] / z_f + h * 0.5
    band = full_verts_cv[v_f <= bust_region.y_cut_px + 20]
    if len(band) < 16:
        band = full_verts_cv
    b_lo, b_hi = np.percentile(band, [2, 98], axis=0)
    p_lo, p_hi = np.percentile(v_rot, [2, 98], axis=0)
    init_s = float(b_hi[1] - b_lo[1]) / max(float(p_hi[1] - p_lo[1]), 1e-3)
    init_t = (0.5 * (b_lo + b_hi)).astype(np.float32)
    return init_s, init_t, band


def _build_bust_align_ctx(
    pts_init: npt.NDArray[np.float32],
    full_verts_cv: npt.NDArray[np.float32],
    bust_region: BustCropRegion,
    focal_px: float,
) -> _BustAlignCtx:
    h = bust_region.full_bust_mask.shape[0]
    z_f = np.maximum(full_verts_cv[:, 2], _MIN_DEPTH)
    v_f = focal_px * full_verts_cv[:, 1] / z_f + h * 0.5
    body_band = full_verts_cv[
        (v_f >= bust_region.y_neck_px - 10) & (v_f <= bust_region.y_cut_px + 20)
    ]
    if len(body_band) < 16:
        body_band = full_verts_cv
    sil_ctx = _build_sil_ctx(
        pts_init,
        bust_region.full_bust_mask.astype(np.float32),
        focal_px,
        float(np.median(body_band[:, 2])),
    )
    y_lo, y_hi = float(pts_init[:, 1].min()), float(pts_init[:, 1].max())
    y_rel = (pts_init[:, 1] - y_lo) / max(y_hi - y_lo, 1e-4)
    anc_idx = np.flatnonzero((y_rel >= 0.55) & (y_rel <= 0.88))
    if anc_idx.size < 16:
        anc_idx = np.arange(len(pts_init))
    rng = np.random.default_rng(11)
    pick = rng.choice(anc_idx, size=min(1500, anc_idx.size), replace=False)
    anc_sub = pts_init[pick].astype(np.float64) - sil_ctx.pivot
    return _BustAlignCtx(sil_ctx, anc_sub, cKDTree(body_band))


def align_bust_to_body_and_silhouette(
    bust_cano: CanonicalPaintMesh,
    full_verts_cv: npt.NDArray[np.float32],
    bust_region: BustCropRegion,
    focal_px: float,
) -> IsotropicSimilarity:
    """Align high-res bust mesh jointly to photo silhouette and torso depth."""
    base_rot = canonical_to_opencv_base_rotation()
    v_cano = bust_cano.vertices
    pivot = np.median(v_cano, axis=0).astype(np.float32)
    v_rot = ((v_cano - pivot[None, :]) @ base_rot.T).astype(np.float32)
    init_s, init_t, _ = _bust_initial_pose(
        v_rot, full_verts_cv, bust_region, focal_px
    )
    pts_init = (v_rot * init_s + init_t[None, :]).astype(np.float32)
    ctx = _build_bust_align_ctx(pts_init, full_verts_cv, bust_region, focal_px)
    x0 = np.zeros(7, dtype=np.float64)
    res = minimize(
        _bust_align_objective,
        x0,
        args=(ctx,),
        method="Powell",
        options={"maxiter": 45, "ftol": 1e-3},
    )
    d_t, d_s, d_r = _clamp_7dof(res.x if np.isfinite(res.x).all() else x0)
    rot_final = (d_r @ base_rot.astype(np.float64)).astype(np.float32)
    t_final = (
        d_r @ (d_s * (init_t.astype(np.float64) - ctx.sil_ctx.pivot))
        + ctx.sil_ctx.pivot
        + d_t
    ).astype(np.float32)
    return IsotropicSimilarity(
        rotation=rot_final,
        scale=float(init_s * d_s),
        translation=t_final,
        pivot=pivot,
    )


def _blend_bust_seam_to_body(
    bust_verts_cv: npt.NDArray[np.float32],
    full_verts_cv: npt.NDArray[np.float32],
    y_neck_m: float,
    y_seam_m: float,
) -> npt.NDArray[np.float32]:
    """Ramp lower bust collar/shoulder vertices flush onto full-body mesh."""
    out = bust_verts_cv.copy()
    mask = out[:, 1] > y_neck_m
    if not np.any(mask):
        return out
    body_band = full_verts_cv[
        (full_verts_cv[:, 1] >= y_neck_m - 0.05)
        & (full_verts_cv[:, 1] <= y_seam_m + 0.15)
    ]
    if len(body_band) < 8:
        return out
    _, nn = cKDTree(body_band).query(out[mask], k=1)
    delta = body_band[nn] - out[mask]
    mag = np.linalg.norm(delta, axis=1, keepdims=True)
    delta = delta * np.minimum(1.0, 0.05 / np.maximum(mag, 1e-6))
    t = _smoothstep(y_neck_m, max(y_seam_m, y_neck_m + 1e-3), out[mask, 1])
    out[mask] += (t[:, None] * delta).astype(np.float32)
    return out


def _filter_mesh_faces(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    keep_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int32]:
    del verts
    return np.ascontiguousarray(faces[keep_mask], dtype=np.int32)


def _sample_subset_surface(
    cano_mesh: CanonicalPaintMesh,
    sculpted: SculptedMesh,
    faces_sub: npt.NDArray[np.int32],
    budget: int,
) -> _SampledSurface:
    sub_cano = CanonicalPaintMesh(
        vertices=cano_mesh.vertices,
        faces=faces_sub,
        vertex_normals=cano_mesh.vertex_normals,
        outward_normals=cano_mesh.outward_normals,
        center=cano_mesh.center,
        norm_scale=cano_mesh.norm_scale,
        scale_factor=cano_mesh.scale_factor,
    )
    identity = IsotropicSimilarity(
        rotation=np.eye(3, dtype=np.float32),
        scale=sculpted.scale,
        translation=np.zeros(3, dtype=np.float32),
        pivot=np.zeros(3, dtype=np.float32),
    )
    return sample_surface_gaussians(sub_cano, identity, budget, sculpted)


def _concat_surfaces(a: _SampledSurface, b: _SampledSurface) -> _SampledSurface:
    return _SampledSurface(
        pts_cano=np.concatenate([a.pts_cano, b.pts_cano], axis=0),
        nrm_cano=np.concatenate([a.nrm_cano, b.nrm_cano], axis=0),
        pts_cv=np.concatenate([a.pts_cv, b.pts_cv], axis=0),
        nrm_cv=np.concatenate([a.nrm_cv, b.nrm_cv], axis=0),
        radii_tan=np.concatenate([a.radii_tan, b.radii_tan], axis=0),
    )


def _build_surface_gaussians(
    surf: _SampledSurface, final_srgb: npt.NDArray[np.float32]
) -> Gaussians3D:
    linear_rgb = srgb_to_linear(final_srgb)
    quats = normals_to_quaternions(surf.nrm_cv)
    s_n = np.maximum(surf.radii_tan * _NORMAL_THICKNESS_RATIO, 1e-5)
    scales = np.stack([surf.radii_tan, surf.radii_tan, s_n], axis=-1).astype(
        np.float32
    )
    opac = np.full(len(surf.pts_cv), _SURFACE_OPACITY, dtype=np.float32)
    subject_metric = Gaussians3D(
        mean_vectors=torch.from_numpy(surf.pts_cv).unsqueeze(0),
        singular_values=torch.from_numpy(scales).unsqueeze(0),
        quaternions=torch.from_numpy(quats).unsqueeze(0),
        colors=torch.from_numpy(linear_rgb).unsqueeze(0),
        opacities=torch.from_numpy(opac).unsqueeze(0),
    )
    return _mask_gaussians(subject_metric, _valid_gaussian_mask(subject_metric))


def _finalize_fuse_result(
    surf: _SampledSurface,
    final_srgb: npt.NDArray[np.float32],
    shape_hw: tuple[int, int],
    focal_px: float,
) -> Subject360FuseResult:
    subject_metric = _build_surface_gaussians(surf, final_srgb)
    total = int(subject_metric.mean_vectors.shape[1])
    if total == 0:
        raise ValueError("Fused Hunyuan3D subject contains zero valid splats.")
    height, width = shape_hw
    focus_pts = subject_metric.mean_vectors[0].detach().float().cpu().numpy()
    subject_ndc = _to_ndc_gaussians(subject_metric, width, height, focal_px)
    front_count = int(np.count_nonzero(surf.nrm_cv[:, 2] < -0.15))
    return Subject360FuseResult(
        subject_ndc=subject_ndc,
        focus_center=_trimmed_metric_median(focus_pts),
        moge_count=min(front_count, total),
        sam3d_count=max(0, total - front_count),
    )


@dataclass(frozen=True)
class _GraftedBatch:
    surf: _SampledSurface
    paint_srgb: npt.NDArray[np.float32]
    n_bust: int
    comb_v: npt.NDArray[np.float32]
    comb_f: npt.NDArray[np.int32]


def _prepare_grafted_geometry(
    inputs: Hunyuan3DFuseInput,
    full_verts_cv: npt.NDArray[np.float32],
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    float,
]:
    pred = inputs.pred
    assert pred.bust_cano is not None and pred.bust_region is not None
    region = pred.bust_region
    sim_b = align_bust_to_body_and_silhouette(
        pred.bust_cano, full_verts_cv, region, inputs.focal_px
    )
    bust_raw_v = sim_b.apply_points(pred.bust_cano.vertices)
    h = inputs.fg_rgb.shape[0]
    z_neck = float(np.median(bust_raw_v[:, 2]))
    y_neck_m = (region.y_neck_px - h * 0.5) * z_neck / inputs.focal_px
    y_seam_m = (region.y_seam_px - h * 0.5) * z_neck / inputs.focal_px
    bust_v = _blend_bust_seam_to_body(
        bust_raw_v, full_verts_cv, y_neck_m, y_seam_m
    )
    bust_n = _compute_outward_normals_cv(bust_v, pred.bust_cano.faces)
    b_cy = bust_v[pred.bust_cano.faces, 1].mean(axis=1)
    f_cy = full_verts_cv[pred.cano_mesh.faces, 1].mean(axis=1)
    b_faces = _filter_mesh_faces(bust_v, pred.bust_cano.faces, b_cy <= y_seam_m)
    f_faces = _filter_mesh_faces(
        full_verts_cv, pred.cano_mesh.faces, f_cy > y_seam_m - 0.012
    )
    return bust_v, bust_n, b_faces, f_faces, sim_b.scale


def _graft_bust_meshes(
    inputs: Hunyuan3DFuseInput, full_verts_cv: npt.NDArray[np.float32]
) -> _GraftedBatch:
    pred = inputs.pred
    b_cano, b_views, b_cams = (
        pred.bust_cano,
        pred.bust_paint_views,
        pred.bust_paint_cameras,
    )
    assert b_cano is not None and b_views is not None and b_cams is not None
    bv, bn, bf, ff, bs = _prepare_grafted_geometry(inputs, full_verts_cv)
    fn = _compute_outward_normals_cv(full_verts_cv, pred.cano_mesh.faces)
    b_bud = max(64, round(inputs.subject_budget * 0.40))
    f_bud = max(64, inputs.subject_budget - b_bud)
    sb = _sample_subset_surface(b_cano, SculptedMesh(bv, bn, bs), bf, b_bud)
    sf = _sample_subset_surface(
        pred.cano_mesh, SculptedMesh(full_verts_cv, fn, 1.0), ff, f_bud
    )
    pb, _ = _bake_paint_colors(sb, b_cano, b_views, b_cams)
    pf, _ = _bake_paint_colors(
        sf, pred.cano_mesh, pred.paint_views, pred.paint_cameras
    )
    comb_v = np.concatenate([bv, full_verts_cv], axis=0)
    comb_f = np.concatenate([bf, ff + len(bv)], axis=0)
    return _GraftedBatch(
        _concat_surfaces(sb, sf),
        np.concatenate([pb, pf], axis=0),
        len(sb.pts_cano),
        comb_v,
        comb_f,
    )


def _feather_bust_back_seam_color(
    p_out: npt.NDArray[np.float32],
    pts_cv: npt.NDArray[np.float32],
    nrm_cv: npt.NDArray[np.float32],
    n_bust: int,
    y_seam_m: float,
) -> npt.NDArray[np.float32]:
    """Blend lower back-of-bust jacket tones smoothly to match the body."""
    y_b, z_b = pts_cv[:n_bust, 1], nrm_cv[:n_bust, 2]
    y_f, z_f = pts_cv[n_bust:, 1], nrm_cv[n_bust:, 2]
    band_b = (y_b >= y_seam_m - 0.05) & (y_b <= y_seam_m) & (z_b > -0.1)
    band_f = (y_f >= y_seam_m) & (y_f <= y_seam_m + 0.06) & (z_f > -0.1)
    if int(band_b.sum()) < 24 or int(band_f.sum()) < 24:
        return p_out
    med_b = np.median(p_out[:n_bust][band_b], axis=0)
    med_f = np.median(p_out[n_bust:][band_f], axis=0)
    ratio = np.clip(med_f / np.maximum(med_b, 0.04), 0.78, 1.28).astype(
        np.float32
    )
    w_y = _smoothstep(y_seam_m - 0.08, y_seam_m, y_b)
    w_back = _smoothstep(-0.15, 0.25, z_b)
    wt = (w_y * w_back)[:, None]
    out = p_out.copy()
    shifted = np.clip(out[:n_bust] * ratio[None, :], 0.0, 1.0)
    out[:n_bust] = out[:n_bust] * (1.0 - wt) + shifted * wt
    return out


def _fuse_with_bust(
    inputs: Hunyuan3DFuseInput,
    sim_full: IsotropicSimilarity,
) -> Subject360FuseResult:
    full_v = sim_full.apply_points(inputs.pred.cano_mesh.vertices)
    batch = _graft_bust_meshes(inputs, full_v)
    h, w = inputs.fg_rgb.shape[:2]
    zbuf, _ = _rasterize_opencv_depth(
        batch.comb_v, batch.comb_f, (h, w), inputs.focal_px
    )
    u, v, front_vis, a_s, w_front = _compute_front_blend_weights(
        batch.surf, inputs.alpha, zbuf, inputs.focal_px
    )
    photo_s = _bilinear_sample_rgb(
        inputs.fg_rgb.astype(np.float32) / 255.0, u, v
    )
    calib = front_vis & (batch.surf.nrm_cv[:, 2] < -0.55) & (a_s >= 0.90)
    p_out = batch.paint_srgb.copy()
    nb = batch.n_bust
    p_out[:nb] = _exposure_match_paint(p_out[:nb], photo_s[:nb], calib[:nb])
    p_out[nb:] = _exposure_match_paint(p_out[nb:], photo_s[nb:], calib[nb:])
    region = inputs.pred.bust_region
    assert region is not None
    z_n = float(np.median(batch.surf.pts_cv[:nb, 2]))
    y_seam_m = (region.y_seam_px - h * 0.5) * z_n / inputs.focal_px
    p_out = _feather_bust_back_seam_color(
        p_out, batch.surf.pts_cv, batch.surf.nrm_cv, nb, y_seam_m
    )
    blended = photo_s * w_front[:, None] + p_out * (1.0 - w_front[:, None])
    final_srgb = np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)
    return _finalize_fuse_result(
        batch.surf, final_srgb, (h, w), inputs.focal_px
    )


def fuse_moge_and_hunyuan3d(
    inputs: Hunyuan3DFuseInput,
) -> Subject360FuseResult:
    """Align sculpted Hunyuan3D mesh isotropically and lift surface 3DGS."""
    cano = inputs.pred.cano_mesh
    sim = align_mesh_to_silhouette_isotropic(
        cano, inputs.clean_pts, inputs.alpha, inputs.focal_px
    )
    if (
        inputs.pred.bust_cano is not None
        and inputs.pred.bust_region is not None
        and inputs.pred.bust_paint_views is not None
        and inputs.pred.bust_paint_cameras is not None
    ):
        return _fuse_with_bust(inputs, sim)
    sculpted = sculpt_mesh_front_to_moge(cano, sim, inputs)
    surf = sample_surface_gaussians(
        cano, sim, inputs.subject_budget, sculpted=sculpted
    )
    paint_srgb, _ = _bake_paint_colors(
        surf, cano, inputs.pred.paint_views, inputs.pred.paint_cameras
    )
    final_srgb = _blend_real_photo_front(
        surf, paint_srgb, inputs, (sculpted.verts_cv, cano.faces)
    )
    return _finalize_fuse_result(
        surf, final_srgb, inputs.fg_rgb.shape[:2], inputs.focal_px
    )
