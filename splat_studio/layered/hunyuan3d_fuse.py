"""Isotropic 7-DoF alignment, surface-tangent 3DGS lifting, and front fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
import torch
from scipy.ndimage import distance_transform_edt, minimum_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.foreground import normals_to_quaternions
from splat_studio.layered.hunyuan3d import Hunyuan3DPrediction
from splat_studio.layered.hunyuan3d_raster import (
    DEFAULT_PAINT_WEIGHTS,
    CanonicalPaintMesh,
    PaintCamera,
    get_paint_view_matrix,
    project_points_visibility,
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


def _bary_sample_triangles(
    cano_mesh: CanonicalPaintMesh, f_ids: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    rng = np.random.default_rng(7)
    r1 = np.sqrt(rng.random(len(f_ids), dtype=np.float32))
    r2 = rng.random(len(f_ids), dtype=np.float32)
    b0, b1, b2 = (
        (1.0 - r1)[:, None],
        (r1 * (1.0 - r2))[:, None],
        (r1 * r2)[:, None],
    )
    tri = cano_mesh.faces[f_ids]
    v, n = cano_mesh.vertices, cano_mesh.outward_normals
    pts_c = (b0 * v[tri[:, 0]] + b1 * v[tri[:, 1]] + b2 * v[tri[:, 2]]).astype(
        np.float32
    )
    n_raw = b0 * n[tri[:, 0]] + b1 * n[tri[:, 1]] + b2 * n[tri[:, 2]]
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    return pts_c, (n_raw / np.maximum(n_len, 1e-8)).astype(np.float32)


def sample_surface_gaussians(
    cano_mesh: CanonicalPaintMesh,
    sim: IsotropicSimilarity,
    budget: int,
) -> _SampledSurface:
    """Sample stratified barycentric surface-tangent Gaussians on mesh."""
    total_budget = max(64, min(budget, _MAX_SURFACE_SPLATS))
    v, faces = cano_mesh.vertices, cano_mesh.faces
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    areas_c = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).astype(
        np.float64
    )
    areas_m = areas_c * (sim.scale * sim.scale)
    vn_cv = sim.apply_normals(cano_mesh.outward_normals)
    fn_cv = vn_cv[faces[:, 0]] + vn_cv[faces[:, 1]] + vn_cv[faces[:, 2]]
    fn_cv = fn_cv / np.maximum(
        np.linalg.norm(fn_cv, axis=1, keepdims=True), 1e-8
    )
    counts = _triangle_sample_counts(areas_m, fn_cv[:, 2] < -0.15, total_budget)
    f_ids = np.repeat(np.arange(len(faces), dtype=np.int64), counts)
    pts_c, n_c = _bary_sample_triangles(cano_mesh, f_ids)
    per_tri_a = areas_m[f_ids] / np.maximum(
        counts[f_ids].astype(np.float64), 1.0
    )
    radii = (_RADIUS_FACTOR * np.sqrt(per_tri_a / math.pi)).astype(np.float32)
    lo, hi = (
        float(np.percentile(radii, 2)) * 0.5,
        float(np.percentile(radii, 98)) * 2.5,
    )
    radii = np.clip(radii, max(lo, 1e-5), max(hi, 1e-4))
    return _SampledSurface(
        pts_c, n_c, sim.apply_points(pts_c), sim.apply_normals(n_c), radii
    )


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
        v_wt = float(
            DEFAULT_PAINT_WEIGHTS[idx]
            if idx < len(DEFAULT_PAINT_WEIGHTS)
            else 0.3
        )
        if not np.any(vis):
            continue
        view_f = view.astype(np.float32) / 255.0
        if np.any(buf.valid_mask):
            _, nn_idx = distance_transform_edt(
                ~buf.valid_mask, return_indices=True
            )
            view_clean = view_f[nn_idx[0], nn_idx[1]]
        else:
            view_clean = view_f
        rgb_s = _bilinear_sample_rgb(view_clean, u[vis], v[vis])
        ww = (w[vis] * v_wt).astype(np.float32)
        acc[vis] += rgb_s * ww[:, None]
        w_sum[vis] += ww
    colored = w_sum > 1e-6
    out = np.full((n_pts, 3), 0.5, dtype=np.float32)
    if np.any(colored):
        out[colored] = acc[colored] / w_sum[colored, None]
    if np.any(~colored) and np.any(colored):
        tree = cKDTree(surf.pts_cano[colored])
        _, nn = tree.query(surf.pts_cano[~colored], k=1)
        out[~colored] = out[colored][nn]
    return np.clip(out, 0.0, 1.0), colored


def _rasterize_opencv_depth(
    verts_cv: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    shape_hw: tuple[int, int],
    focal_px: float,
) -> npt.NDArray[np.float32]:
    """Compute coarse Z-buffer depth map in the real 0-degree photo camera."""
    h, w = shape_hw
    scale = min(1.0, 512.0 / float(max(h, w)))
    gw, gh = max(16, round(w * scale)), max(16, round(h * scale))
    f_g = focal_px * scale
    z = np.maximum(verts_cv[:, 2], _MIN_DEPTH)
    u = f_g * verts_cv[:, 0] / z + gw * 0.5
    v = f_g * verts_cv[:, 1] / z + gh * 0.5
    # Splat vertices, edge midpoints, and centroids into coarse Z-buffer.
    zbuf = np.full((gh, gw), np.inf, dtype=np.float32)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    all_u = np.concatenate(
        [
            u,
            (u[f0] + u[f1] + u[f2]) / 3.0,
            (u[f0] + u[f1]) * 0.5,
            (u[f1] + u[f2]) * 0.5,
            (u[f2] + u[f0]) * 0.5,
        ]
    )
    all_v = np.concatenate(
        [
            v,
            (v[f0] + v[f1] + v[f2]) / 3.0,
            (v[f0] + v[f1]) * 0.5,
            (v[f1] + v[f2]) * 0.5,
            (v[f2] + v[f0]) * 0.5,
        ]
    )
    all_z = np.concatenate(
        [
            z,
            (z[f0] + z[f1] + z[f2]) / 3.0,
            (z[f0] + z[f1]) * 0.5,
            (z[f1] + z[f2]) * 0.5,
            (z[f2] + z[f0]) * 0.5,
        ]
    )
    ui = np.rint(all_u).astype(np.intp)
    vi = np.rint(all_v).astype(np.intp)
    ok = (ui >= 0) & (ui < gw) & (vi >= 0) & (vi < gh)
    np.minimum.at(zbuf, (vi[ok], ui[ok]), all_z[ok])
    return np.asarray(minimum_filter(zbuf, size=3), dtype=np.float32)


def _smoothstep(
    lo: float, hi: float, x: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return np.asarray(t * t * (3.0 - 2.0 * t), dtype=np.float32)


def _blend_real_photo_front(
    surf: _SampledSurface,
    paint_srgb: npt.NDArray[np.float32],
    inputs: Hunyuan3DFuseInput,
    sim: IsotropicSimilarity,
) -> npt.NDArray[np.float32]:
    h, w = inputs.fg_rgb.shape[:2]
    z = np.maximum(surf.pts_cv[:, 2], _MIN_DEPTH)
    u = (inputs.focal_px * surf.pts_cv[:, 0] / z + w * 0.5).astype(np.float32)
    v = (inputs.focal_px * surf.pts_cv[:, 1] / z + h * 0.5).astype(np.float32)
    in_b = (u >= 0.0) & (u <= w - 1) & (v >= 0.0) & (v <= h - 1)
    verts_cv = sim.apply_points(inputs.pred.cano_mesh.vertices)
    zbuf = _rasterize_opencv_depth(
        verts_cv, inputs.pred.cano_mesh.faces, (h, w), inputs.focal_px
    )
    gh, gw = zbuf.shape
    ub = np.clip(np.rint(u * (gw / w)).astype(np.intp), 0, gw - 1)
    vb = np.clip(np.rint(v * (gh / h)).astype(np.intp), 0, gh - 1)
    z_span = float(
        np.percentile(surf.pts_cv[:, 2], 95)
        - np.percentile(surf.pts_cv[:, 2], 5)
    )
    eps_z = max(0.03, 0.08 * max(z_span, 0.1))
    front_vis = in_b & (z <= zbuf[vb, ub] + eps_z) & (surf.nrm_cv[:, 2] < -0.10)
    a_s = _bilinear_sample_rgb(inputs.alpha[..., None], u, v)[:, 0]
    front_vis &= a_s >= 0.50
    photo_f = inputs.fg_rgb.astype(np.float32) / 255.0
    photo_s = _bilinear_sample_rgb(photo_f, u, v)
    # Exposure-match synthesized paint views to real photo on clear front.
    calib_mask = front_vis & (surf.nrm_cv[:, 2] < -0.50) & (a_s >= 0.90)
    if int(np.count_nonzero(calib_mask)) >= 32:
        med_p = np.median(photo_s[calib_mask], axis=0)
        med_m = np.median(paint_srgb[calib_mask], axis=0)
        if np.all(med_m > 0.04) and np.all(med_p > 0.04):
            gain = np.clip(med_p / med_m, 0.80, 1.25).astype(np.float32)
            paint_srgb = np.clip(paint_srgb * gain[None, :], 0.0, 1.0)
    w_front = _smoothstep(0.15, 0.42, -surf.nrm_cv[:, 2]) * _smoothstep(
        0.50, 0.90, a_s
    )
    w_front = np.where(front_vis, w_front, 0.0).astype(np.float32)
    blended = photo_s * w_front[:, None] + paint_srgb * (1.0 - w_front[:, None])
    return np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)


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


def fuse_moge_and_hunyuan3d(
    inputs: Hunyuan3DFuseInput,
) -> Subject360FuseResult:
    """Align sculpted Hunyuan3D mesh isotropically and lift surface 3DGS."""
    cano = inputs.pred.cano_mesh
    sim = align_mesh_to_silhouette_isotropic(
        cano, inputs.clean_pts, inputs.alpha, inputs.focal_px
    )
    surf = sample_surface_gaussians(cano, sim, inputs.subject_budget)
    paint_srgb, _ = _bake_paint_colors(
        surf, cano, inputs.pred.paint_views, inputs.pred.paint_cameras
    )
    final_srgb = _blend_real_photo_front(surf, paint_srgb, inputs, sim)
    subject_metric = _build_surface_gaussians(surf, final_srgb)
    total = int(subject_metric.mean_vectors.shape[1])
    if total == 0:
        raise ValueError("Fused Hunyuan3D subject contains zero valid splats.")
    height, width = inputs.fg_rgb.shape[:2]
    focus_pts = subject_metric.mean_vectors[0].detach().float().cpu().numpy()
    subject_ndc = _to_ndc_gaussians(
        subject_metric, width, height, inputs.focal_px
    )
    front_count = int(np.count_nonzero(surf.nrm_cv[:, 2] < -0.15))
    return Subject360FuseResult(
        subject_ndc=subject_ndc,
        focus_center=_trimmed_metric_median(focus_pts),
        moge_count=min(front_count, total),
        sam3d_count=max(0, total - front_count),
    )
