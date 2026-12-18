"""MoGe-3 front preservation, Laplacian MHR sculpting, and back texturing."""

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
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.foreground import (
    ForegroundConfig,
    ForegroundLiftInput,
    lift_foreground_gaussians,
    normals_to_quaternions,
)
from splat_studio.layered.merge import merge_gaussians
from splat_studio.layered.pipeline import _budget_fg_config
from splat_studio.layered.sam3d_body import Sam3DBodyPrediction
from splat_studio.layered.subject360_fuse import (
    Subject360FuseResult,
    _to_ndc_gaussians,
    _trimmed_metric_median,
)

_MIN_DEPTH = 1e-4
_OPT_LONG_EDGE = 320.0
_ZBUF_LONG_EDGE = 420.0


@dataclass(frozen=True)
class Person360FuseInput:
    """Inputs for MoGe-3 front + sculpted MHR 360° person fusion.

    Attributes:
        fg_rgb: Edge-decontaminated ``(H, W, 3)`` uint8 RGB image.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        clean_pts: Metric OpenCV ``(H, W, 3)`` MoGe-3 foreground points.
        clean_nrm: Metric ``(H, W, 3)`` MoGe-3 surface normals.
        focal_px: Camera focal length in pixels.
        body_pred: Raw SAM 3D Body MHR mesh and keypoints prediction.
        fg_config: Foreground Gaussian lifting configuration.
        subject_budget: Maximum total splat budget allocated to the subject.
    """

    fg_rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    clean_pts: npt.NDArray[np.float32]
    clean_nrm: npt.NDArray[np.float32]
    focal_px: float
    body_pred: Sam3DBodyPrediction
    fg_config: ForegroundConfig
    subject_budget: int


@dataclass(frozen=True)
class _WorkingSil:
    """Downsampled foreground silhouette and outside distance transform."""

    width: int
    height: int
    focal: float
    sil: npt.NDArray[np.bool_]
    dt_out: npt.NDArray[np.float64]


@dataclass(frozen=True)
class _AlignCtx:
    """Objective context for 7-DoF MHR similarity alignment."""

    verts_sub: npt.NDArray[np.float64]
    pivot: npt.NDArray[np.float64]
    grid: _WorkingSil
    target_xy: npt.NDArray[np.float64]
    target_z: float


@dataclass(frozen=True)
class SculptedMHRMesh:
    """Aligned and MoGe-3-sculpted MHR mesh with outward vertex normals."""

    vertices: npt.NDArray[np.float32]
    faces: npt.NDArray[np.int32]
    keypoints_3d: npt.NDArray[np.float32]
    joint_coords: npt.NDArray[np.float32]
    vertex_normals: npt.NDArray[np.float32]
    front_visible: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class _LandmarkBoxes:
    """Projected 2D anatomical anchors computed from sculpted MHR keypoints."""

    nose: npt.NDArray[np.float32]
    eye_mid: npt.NDArray[np.float32]
    ear_span_px: float
    neck: npt.NDArray[np.float32]
    sh_y: float
    hip_y: float


@dataclass(frozen=True)
class _FlankBands:
    """Per-band left/right/median linear RGB garment profiles for torso/head."""

    y_edges: npt.NDArray[np.float32]
    left_rgb: npt.NDArray[np.float32]
    right_rgb: npt.NDArray[np.float32]
    u_min: npt.NDArray[np.float32]
    u_max: npt.NDArray[np.float32]


def _srgb_to_linear(rgb_u8: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    srgb = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    return np.asarray(np.clip(lin, 0.0, 1.0), dtype=np.float32)


def _ensure_outward_faces(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.int32]:
    """Ensure triangle winding produces outward-pointing right-hand normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0)
    center = verts.mean(axis=0, keepdims=True)
    tri_c = (v0 + v1 + v2) / 3.0
    signed = float(np.sum(np.sum((tri_c - center) * tri_n, axis=1)))
    if signed < 0.0:
        return np.asarray(faces[:, [0, 2, 1]], dtype=np.int32)
    return np.asarray(faces, dtype=np.int32)


def _compute_vertex_normals(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.float32]:
    """Compute area-weighted unit outward vertex normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    acc = np.zeros_like(verts, dtype=np.float32)
    np.add.at(acc, faces[:, 0], tri_n)
    np.add.at(acc, faces[:, 1], tri_n)
    np.add.at(acc, faces[:, 2], tri_n)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = np.where(
        norms > 1e-8, acc / np.maximum(norms, 1e-8), [0.0, 0.0, -1.0]
    )
    return np.asarray(safe, dtype=np.float32)


def _build_working_sil(
    sil: npt.NDArray[np.bool_], focal_px: float, max_edge: float
) -> _WorkingSil:
    h, w = sil.shape[:2]
    scale = min(1.0, max_edge / float(max(h, w)))
    w_o = max(12, round(w * scale))
    h_o = max(12, round(h * scale))
    sil_o = (
        cv2.resize(
            sil.astype(np.uint8), (w_o, h_o), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    dt_out = np.asarray(distance_transform_edt(~sil_o), dtype=np.float64)
    return _WorkingSil(w_o, h_o, max(focal_px, 1e-3) * scale, sil_o, dt_out)


def _sample_sil_targets(
    sil_o: npt.NDArray[np.bool_], rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    dt_in = np.asarray(distance_transform_edt(sil_o), dtype=np.float64)
    ey, ex = np.nonzero(sil_o & (dt_in <= 1.5))
    sy, sx = np.nonzero(sil_o)
    e_n = min(300, len(ex))
    i_n = min(300, len(sx))
    e_idx = rng.choice(len(ex), size=e_n, replace=False)
    i_idx = rng.choice(len(sx), size=i_n, replace=False)
    return np.concatenate(
        (
            np.stack((ex[e_idx], ey[e_idx]), axis=1),
            np.stack((sx[i_idx], sy[i_idx]), axis=1),
        ),
        axis=0,
    ).astype(np.float64)


def _project_xy(
    pts: npt.NDArray[np.float64], width: float, height: float, focal: float
) -> tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    z = np.maximum(pts[:, 2], _MIN_DEPTH)
    u = focal * pts[:, 0] / z + width * 0.5
    v = focal * pts[:, 1] / z + height * 0.5
    return u, v, z


def _clamp_sim_params(
    params: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    float,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    trans = np.asarray(params[:3], dtype=np.float64)
    scale = float(np.exp(np.clip(params[3], -0.8, 0.8)))
    rvec = np.asarray(params[4:7], dtype=np.float64)
    ang = float(np.linalg.norm(rvec))
    max_rad = math.radians(16.0)
    if ang > max_rad and ang > 1e-8:
        rvec = rvec * (max_rad / ang)
    rot = Rotation.from_rotvec(rvec).as_matrix()
    return trans, scale, rot, rvec


def _align_objective(params: npt.NDArray[np.float64], ctx: _AlignCtx) -> float:
    trans, scale, rot, rvec = _clamp_sim_params(params)
    pts = (ctx.verts_sub * scale) @ rot.T + ctx.pivot + trans
    grid = ctx.grid
    u, v, z = _project_xy(pts, grid.width, grid.height, grid.focal)
    ui = np.clip(np.rint(u).astype(np.intp), 0, grid.width - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, grid.height - 1)
    oob = (
        np.maximum(0.0, -u)
        + np.maximum(0.0, u - (grid.width - 1))
        + np.maximum(0.0, -v)
        + np.maximum(0.0, v - (grid.height - 1))
    )
    loss_out = float(np.mean((grid.dt_out[vi, ui] + oob) ** 2))
    d_cov, _ = cKDTree(np.stack((u, v), axis=1)).query(ctx.target_xy)
    loss_cov = float(np.mean(d_cov * d_cov))
    loss_z = ((float(np.percentile(z, 25)) - ctx.target_z) / 0.05) ** 2
    loss_reg = 6.0 * float(np.sum(rvec * rvec))
    return loss_out + 2.2 * loss_cov + loss_z + loss_reg


def _initial_depth_ratio_guess(
    verts: npt.NDArray[np.float64],
    pivot: npt.NDArray[np.float64],
    clean_pts: npt.NDArray[np.float32],
    sil: npt.NDArray[np.bool_],
    focal: float,
) -> tuple[npt.NDArray[np.float64], float]:
    valid = (
        sil
        & np.isfinite(clean_pts).all(axis=-1)
        & (clean_pts[..., 2] > _MIN_DEPTH)
    )
    target_z = (
        float(np.median(clean_pts[valid, 2]))
        if np.any(valid)
        else float(pivot[2])
    )
    m_z = max(float(np.median(verts[:, 2])), _MIN_DEPTH)
    ys, xs = np.nonzero(sil)
    h_img, w_img = sil.shape[:2]
    ray_scale = target_z / m_z
    guess = np.zeros(7, dtype=np.float64)
    guess[3] = math.log(np.clip(ray_scale, 0.45, 2.2))
    if len(xs) > 0:
        cx_sil = (float(xs.mean()) - w_img * 0.5) * target_z / focal
        cy_sil = (float(ys.mean()) - h_img * 0.5) * target_z / focal
        proj_c = (pivot[:2] / m_z) * target_z
        guess[0] = cx_sil - float(proj_c[0])
        guess[1] = cy_sil - float(proj_c[1])
    guess[2] = target_z - float(pivot[2])
    return guess, target_z


def align_mhr_to_moge(
    body_pred: Sam3DBodyPrediction,
    clean_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
]:
    """Align MHR mesh, 3D keypoints, and joints to BiRefNet + MoGe-3."""
    verts = np.asarray(body_pred.vertices, dtype=np.float64)
    kps = np.asarray(body_pred.keypoints_3d, dtype=np.float64)
    joints = np.asarray(body_pred.joint_coords, dtype=np.float64)
    faces = _ensure_outward_faces(
        body_pred.vertices, np.asarray(body_pred.faces, dtype=np.int32)
    )
    sil = np.asarray(alpha >= 0.5, dtype=np.bool_)
    if not np.any(sil):
        return (
            verts.astype(np.float32),
            kps.astype(np.float32),
            joints.astype(np.float32),
            faces,
        )
    rng = np.random.default_rng(42)
    grid = _build_working_sil(sil, focal_px, _OPT_LONG_EDGE)
    target_xy = _sample_sil_targets(grid.sil, rng)
    pivot = np.median(verts, axis=0)
    idx = rng.choice(len(verts), size=min(1800, len(verts)), replace=False)
    guess, target_z = _initial_depth_ratio_guess(
        verts, pivot, clean_pts, sil, focal_px
    )
    ctx = _AlignCtx(verts[idx] - pivot, pivot, grid, target_xy, target_z)
    res = minimize(
        _align_objective,
        guess,
        args=(ctx,),
        method="Powell",
        options={"maxiter": 320, "ftol": 1e-4, "xtol": 1e-4},
    )
    trans, scale, rot, _ = _clamp_sim_params(res.x)
    v_out = ((verts - pivot) * scale) @ rot.T + pivot + trans
    k_out = ((kps - pivot) * scale) @ rot.T + pivot + trans
    j_out = ((joints - pivot) * scale) @ rot.T + pivot + trans
    return (
        v_out.astype(np.float32),
        k_out.astype(np.float32),
        j_out.astype(np.float32),
        faces,
    )


def _expand_tri_bboxes(
    umin: npt.NDArray[np.int32],
    umax: npt.NDArray[np.int32],
    vmin: npt.NDArray[np.int32],
    vmax: npt.NDArray[np.int32],
    idxs: npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.intp]]:
    """Vectorized expansion of triangle bounding boxes to pixel lists."""
    u0 = umin[idxs]
    v0 = vmin[idxs]
    bw = umax[idxs] - u0 + 1
    bh = vmax[idxs] - v0 + 1
    areas = bw * bh
    tot = int(np.sum(areas))
    if tot == 0:
        empty_i = np.empty((0,), dtype=np.int32)
        return empty_i, empty_i, np.empty((0,), dtype=np.intp)
    tk = np.repeat(idxs, areas)
    u0_r = np.repeat(u0, areas)
    v0_r = np.repeat(v0, areas)
    bw_r = np.repeat(bw, areas)
    starts = np.cumsum(areas) - areas
    local = np.arange(tot, dtype=np.int32) - np.repeat(starts, areas)
    return u0_r + (local % bw_r), v0_r + (local // bw_r), tk


def _rasterize_mesh_zbuffer(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    shape_hw: tuple[int, int],
    focal_px: float,
) -> tuple[npt.NDArray[np.float32], float]:
    """Compute vectorized triangle Z-buffer at ``_ZBUF_LONG_EDGE`` resolution."""
    h, w = shape_hw
    s = min(1.0, _ZBUF_LONG_EDGE / float(max(h, w)))
    wg, hg = max(16, round(w * s)), max(16, round(h * s))
    fg = max(focal_px, 1e-3) * s
    u, v, z = _project_xy(verts.astype(np.float64), wg, hg, fg)
    z_buf = np.full((hg, wg), np.inf, dtype=np.float32)

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    u0, u1, u2 = u[i0], u[i1], u[i2]
    v0, v1, v2 = v[i0], v[i1], v[i2]
    z0, z1, z2 = z[i0], z[i1], z[i2]
    denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
    valid_tri = np.abs(denom) > 1e-5

    umin = np.clip(
        np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32), 0, wg - 1
    )
    umax = np.clip(
        np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32), 0, wg - 1
    )
    vmin = np.clip(
        np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32), 0, hg - 1
    )
    vmax = np.clip(
        np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32), 0, hg - 1
    )
    bw = np.maximum(0, umax - umin + 1)
    bh = np.maximum(0, vmax - vmin + 1)
    area = bw * bh
    keep = (
        valid_tri
        & (area > 0)
        & (area <= 1600)
        & (np.minimum(np.minimum(z0, z1), z2) > _MIN_DEPTH)
    )
    idxs = np.nonzero(keep)[0]
    if len(idxs) == 0:
        return z_buf, s

    all_x, all_y, tk = _expand_tri_bboxes(umin, umax, vmin, vmax, idxs)
    if len(tk) == 0:
        return z_buf, s
    pu = all_x.astype(np.float64)
    pv = all_y.astype(np.float64)
    w0 = (
        (v1[tk] - v2[tk]) * (pu - u2[tk]) + (u2[tk] - u1[tk]) * (pv - v2[tk])
    ) / denom[tk]
    w1 = (
        (v2[tk] - v0[tk]) * (pu - u2[tk]) + (u0[tk] - u2[tk]) * (pv - v2[tk])
    ) / denom[tk]
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
    z_p = (
        w0[inside] * z0[tk[inside]]
        + w1[inside] * z1[tk[inside]]
        + w2[inside] * z2[tk[inside]]
    ).astype(np.float32)
    flat = all_y[inside].astype(np.intp) * wg + all_x[inside].astype(np.intp)
    np.minimum.at(z_buf.ravel(), flat, z_p)
    return z_buf, s


def classify_front_vertices(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    vnrm: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> npt.NDArray[np.bool_]:
    """Identify front-facing, unoccluded MHR vertices inside foreground mask."""
    z_buf, s = _rasterize_mesh_zbuffer(verts, faces, alpha.shape[:2], focal_px)
    hg, wg = z_buf.shape
    u_g, v_g, z_g = _project_xy(
        verts.astype(np.float64), wg, hg, max(focal_px, 1e-3) * s
    )
    ui_g = np.clip(np.rint(u_g).astype(np.intp), 0, wg - 1)
    vi_g = np.clip(np.rint(v_g).astype(np.intp), 0, hg - 1)
    z_surf = z_buf[vi_g, ui_g]
    d_span = float(
        np.percentile(verts[:, 2], 95) - np.percentile(verts[:, 2], 5)
    )
    tol = max(0.015, 0.04 * max(d_span, 0.1))
    view_dir = verts / np.maximum(
        np.linalg.norm(verts, axis=1, keepdims=True), 1e-6
    )
    facing = np.sum(vnrm * (-view_dir), axis=1) > 0.08
    h, w = alpha.shape[:2]
    u_f, v_f, _ = _project_xy(verts.astype(np.float64), w, h, focal_px)
    ui_f = np.clip(np.rint(u_f).astype(np.intp), 0, w - 1)
    vi_f = np.clip(np.rint(v_f).astype(np.intp), 0, h - 1)
    in_b = (u_f >= 0) & (u_f < w) & (v_f >= 0) & (v_f < h)
    in_sil = in_b & (alpha[vi_f, ui_f] >= 0.4)
    unoccluded = np.isfinite(z_surf) & (z_g <= z_surf + tol)
    return np.asarray(facing & unoccluded & in_sil, dtype=np.bool_)


def _mhr_raster_silhouette(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    shape_hw: tuple[int, int],
    focal_px: float,
) -> tuple[npt.NDArray[np.bool_], float]:
    z_buf, s = _rasterize_mesh_zbuffer(verts, faces, shape_hw, focal_px)
    sil = np.isfinite(z_buf)
    sil = binary_closing(sil, structure=np.ones((3, 3), dtype=np.bool_))
    sil = binary_fill_holes(sil)
    return np.asarray(sil, dtype=np.bool_), s


def _expand_silhouette_xy(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> tuple[npt.NDArray[np.float32], float, npt.NDArray[np.float32]]:
    """Expand MHR 3D XY slightly along camera rays to wrap BiRefNet outline."""
    sil_full = np.asarray(alpha >= 0.5, dtype=np.bool_)
    h, w = sil_full.shape
    if not np.any(sil_full):
        return verts, 0.0, np.zeros((0,), dtype=np.float32)
    mhr_sil, s = _mhr_raster_silhouette(verts, faces, (h, w), focal_px)
    hg, wg = mhr_sil.shape
    tgt_sil = (
        cv2.resize(
            sil_full.astype(np.uint8), (wg, hg), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    if not (np.any(mhr_sil) and np.any(tgt_sil)):
        return verts, 0.0, np.zeros((0,), dtype=np.float32)

    dt_m = np.asarray(distance_transform_edt(mhr_sil), dtype=np.float64)
    dt_t = np.asarray(distance_transform_edt(tgt_sil), dtype=np.float64)
    my, mx = np.nonzero(mhr_sil & (dt_m <= 1.5))
    ty, tx = np.nonzero(tgt_sil & (dt_t <= 1.5))
    m_xy = np.stack((mx, my), axis=1).astype(np.float64)
    t_xy = np.stack((tx, ty), axis=1).astype(np.float64)
    _, nn_mt = cKDTree(t_xy).query(m_xy)
    disp = t_xy[nn_mt] - m_xy
    _ys, xs = np.nonzero(tgt_sil)
    max_shift = max(6.0, 0.07 * float(max(int(xs.max() - xs.min()) + 1, 1)))
    d_mag = np.linalg.norm(disp, axis=1, keepdims=True)
    disp = disp * np.minimum(1.0, max_shift / np.maximum(d_mag, 1e-6))
    step = max(1, len(m_xy) // 180)
    src_xy, dst_disp = m_xy[::step], disp[::step]
    if len(src_xy) < 8:
        return verts, 0.0, np.zeros((0,), dtype=np.float32)

    # Pin inner core slightly so boundary expansion never shears nose/eyes.
    iy, ix = np.nonzero(
        mhr_sil & (dt_m >= max(4.0, 0.14 * float(xs.max() - xs.min() + 1)))
    )
    if len(ix) >= 8:
        istep = max(1, len(ix) // 60)
        pin_xy = np.stack((ix[::istep], iy[::istep]), axis=1).astype(np.float64)
        src_xy = np.concatenate((src_xy, pin_xy), axis=0)
        dst_disp = np.concatenate((dst_disp, np.zeros_like(pin_xy)), axis=0)

    rbf = RBFInterpolator(
        src_xy,
        dst_disp,
        kernel="thin_plate_spline",
        smoothing=3.0 * len(src_xy),
    )
    fg = max(focal_px, 1e-3) * s
    uvz = _project_xy(verts.astype(np.float64), wg, hg, fg)
    v_disp = rbf(np.stack((uvz[0], uvz[1]), axis=1)) / max(s, 1e-6)
    v_disp = np.clip(
        v_disp, -max_shift / max(s, 1e-6), max_shift / max(s, 1e-6)
    )
    out = verts.copy()
    out[:, 0] += (v_disp[:, 0] * verts[:, 2] / max(focal_px, 1e-3)).astype(
        np.float32
    )
    out[:, 1] += (v_disp[:, 1] * verts[:, 2] / max(focal_px, 1e-3)).astype(
        np.float32
    )
    return out, s, np.zeros((0,), dtype=np.float32)


def _mesh_laplacian(num_verts: int, faces: npt.NDArray[np.int32]) -> coo_matrix:
    """Build sparse symmetric positive-semidefinite combinatorial Laplacian."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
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
    return (diags(deg) - adj).tocsc()


def _sculpt_depth_laplacian(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    vnrm: npt.NDArray[np.float32],
    inputs: Person360FuseInput,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], float]:
    """Solve sparse Laplacian depth anchor pulling front MHR flush to MoGe-3."""
    front_vis = classify_front_vertices(
        verts, faces, vnrm, inputs.alpha, inputs.focal_px
    )
    h, w = inputs.alpha.shape[:2]
    u, v, _z = _project_xy(verts.astype(np.float64), w, h, inputs.focal_px)
    ui = np.clip(np.rint(u).astype(np.intp), 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, h - 1)
    z_moge = inputs.clean_pts[vi, ui, 2]
    anchor = (
        front_vis
        & np.isfinite(z_moge)
        & (z_moge > _MIN_DEPTH)
        & (inputs.alpha[vi, ui] >= 0.6)
    )
    if int(np.count_nonzero(anchor)) < 16:
        return verts, front_vis, 0.0

    dz_raw = z_moge[anchor] - verts[anchor, 2]
    med_dz = float(np.median(dz_raw))
    iqr = float(np.percentile(dz_raw, 75) - np.percentile(dz_raw, 25))
    tol = max(0.08 * max(float(np.median(z_moge[anchor])), 0.1), 2.5 * iqr)
    dz_target = np.zeros(len(verts), dtype=np.float64)
    dz_target[anchor] = np.clip(dz_raw, med_dz - tol, med_dz + tol)

    view_dir = verts / np.maximum(
        np.linalg.norm(verts, axis=1, keepdims=True), 1e-6
    )
    cos_inc = np.clip(np.sum(vnrm * (-view_dir), axis=1), 0.0, 1.0)
    w_anc = np.where(anchor, 0.25 + 0.75 * cos_inc, 0.0)
    lap = _mesh_laplacian(len(verts), faces)
    mat = 0.45 * lap + diags(w_anc + 1e-4)
    dz = np.asarray(spsolve(mat.tocsc(), w_anc * dz_target), dtype=np.float32)

    sculpted = verts.copy()
    scale_ray = (sculpted[:, 2] + dz) / np.maximum(sculpted[:, 2], _MIN_DEPTH)
    sculpted[:, 0] *= scale_ray
    sculpted[:, 1] *= scale_ray
    sculpted[:, 2] += dz
    return sculpted, front_vis, float(np.mean(dz[anchor]))


def sculpt_mhr_to_moge(inputs: Person360FuseInput) -> SculptedMHRMesh:
    """Align MHR mesh, expand silhouette in XY, and sculpt depth to MoGe-3."""
    verts, kps, joints, faces = align_mhr_to_moge(
        inputs.body_pred, inputs.clean_pts, inputs.alpha, inputs.focal_px
    )
    verts_xy, _, _ = _expand_silhouette_xy(
        verts, faces, inputs.alpha, inputs.focal_px
    )
    vnrm_xy = _compute_vertex_normals(verts_xy, faces)
    sculpted, front_vis, mean_dz = _sculpt_depth_laplacian(
        verts_xy, faces, vnrm_xy, inputs
    )
    kps_s = kps.copy()
    joints_s = joints.copy()
    if mean_dz != 0.0:
        for arr in (kps_s, joints_s):
            sr = (arr[:, 2] + mean_dz) / np.maximum(arr[:, 2], _MIN_DEPTH)
            arr[:, 0] *= sr
            arr[:, 1] *= sr
            arr[:, 2] += mean_dz
    vnrm_final = _compute_vertex_normals(sculpted, faces)
    return SculptedMHRMesh(
        vertices=sculpted,
        faces=faces,
        keypoints_3d=kps_s,
        joint_coords=joints_s,
        vertex_normals=vnrm_final,
        front_visible=front_vis,
    )


def _point_to_segments_dist(
    pts: npt.NDArray[np.float32],
    a: npt.NDArray[np.float32],
    b: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Minimum distance from each point in ``pts (N,3)`` to segments ``a->b``."""
    ab = b - a
    len_sq = np.sum(ab * ab, axis=1, keepdims=True)
    diff = pts[:, None, :] - a[None, :, :]
    t = np.sum(diff * ab[None, :, :], axis=2) / np.maximum(len_sq.T, 1e-8)
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    dist = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    return np.asarray(dist.min(axis=1), dtype=np.float32)


def _assign_anatomical_parts(
    verts: npt.NDArray[np.float32], kps: npt.NDArray[np.float32]
) -> npt.NDArray[np.int32]:
    """Classify each MHR vertex: 0=head, 1=torso, 2=l_arm, 3=r_arm, 4=l_leg, 5=r_leg."""
    sh_mid = 0.5 * (kps[5] + kps[6])
    hip_mid = 0.5 * (kps[9] + kps[10])
    head_pts = kps[[0, 1, 2, 3, 4]]
    d_head = np.min(
        np.linalg.norm(verts[:, None, :] - head_pts[None, :, :], axis=2), axis=1
    )
    d_torso = _point_to_segments_dist(
        verts,
        np.stack((kps[69], sh_mid, kps[5], kps[9]), axis=0),
        np.stack((sh_mid, hip_mid, kps[6], kps[10]), axis=0),
    )
    d_larm = _point_to_segments_dist(
        verts,
        np.stack((kps[5], kps[7], kps[62])),
        np.stack((kps[7], kps[62], kps[50])),
    )
    d_rarm = _point_to_segments_dist(
        verts,
        np.stack((kps[6], kps[8], kps[41])),
        np.stack((kps[8], kps[41], kps[29])),
    )
    d_lleg = _point_to_segments_dist(
        verts,
        np.stack((kps[9], kps[11], kps[13])),
        np.stack((kps[11], kps[13], kps[15])),
    )
    d_rleg = _point_to_segments_dist(
        verts,
        np.stack((kps[10], kps[12], kps[14])),
        np.stack((kps[12], kps[14], kps[18])),
    )
    stacked = np.stack(
        (d_head, d_torso, d_larm, d_rarm, d_lleg, d_rleg), axis=1
    )
    # Bias head slightly below neck joint so shoulders/collars stay torso.
    head_y_cut = 0.5 * (float(kps[69, 1]) + float(sh_mid[1]))
    stacked[verts[:, 1] > head_y_cut, 0] += 0.15
    return np.asarray(np.argmin(stacked, axis=1), dtype=np.int32)


def _landmark_boxes(
    kps: npt.NDArray[np.float32], shape_hw: tuple[int, int], focal_px: float
) -> _LandmarkBoxes:
    h, w = shape_hw
    u, v, _ = _project_xy(kps.astype(np.float64), w, h, focal_px)
    kp_uv = np.stack((u, v), axis=1).astype(np.float32)
    eye_mid = 0.5 * (kp_uv[1] + kp_uv[2])
    ear_span = float(np.linalg.norm(kp_uv[3] - kp_uv[4]))
    sh_y = float(0.5 * (kp_uv[5, 1] + kp_uv[6, 1]))
    hip_y = float(0.5 * (kp_uv[9, 1] + kp_uv[10, 1]))
    return _LandmarkBoxes(
        nose=kp_uv[0],
        eye_mid=eye_mid,
        ear_span_px=max(ear_span, 16.0),
        neck=kp_uv[69],
        sh_y=sh_y,
        hip_y=hip_y,
    )


def _head_hair_color(
    verts: npt.NDArray[np.float32],
    parts: npt.NDArray[np.int32],
    fg_lin: npt.NDArray[np.float32],
    eroded_sil: npt.NDArray[np.bool_],
    lm: _LandmarkBoxes,
    focal_px: float,
) -> npt.NDArray[np.float32]:
    """Sample hair color strictly from upper crown/bun above the forehead."""
    head_mask = parts == 0
    if not np.any(head_mask):
        return np.array([0.15, 0.12, 0.10], dtype=np.float32)
    h, w = eroded_sil.shape[:2]
    uh, vh, _ = _project_xy(verts[head_mask].astype(np.float64), w, h, focal_px)
    ymin = max(0, int(np.floor(vh.min())) - round(0.35 * lm.ear_span_px))
    ymax = min(h, int(np.ceil(lm.eye_mid[1])))
    xmin = max(0, int(np.floor(uh.min())) - 6)
    xmax = min(w, int(np.ceil(uh.max())) + 6)
    if ymax <= ymin or xmax <= xmin:
        return np.array([0.15, 0.12, 0.10], dtype=np.float32)

    gy, gx = np.nonzero(eroded_sil[ymin:ymax, xmin:xmax])
    if len(gx) == 0:
        return np.array([0.15, 0.12, 0.10], dtype=np.float32)
    px = gx.astype(np.float32) + xmin
    py = gy.astype(np.float32) + ymin
    crown_top = float(py.min())
    hair_cut = crown_top + 0.42 * max(4.0, lm.eye_mid[1] - crown_top)
    sel = py <= hair_cut
    if np.count_nonzero(sel) < 12:
        sel = py <= crown_top + 0.55 * max(4.0, lm.eye_mid[1] - crown_top)
    if np.count_nonzero(sel) == 0:
        return np.array([0.15, 0.12, 0.10], dtype=np.float32)
    colors = fg_lin[py[sel].astype(np.intp), px[sel].astype(np.intp)]
    return np.asarray(np.median(colors, axis=0), dtype=np.float32)


def _extract_torso_flanks(
    verts: npt.NDArray[np.float32],
    parts: npt.NDArray[np.int32],
    fg_lin: npt.NDArray[np.float32],
    eroded_sil: npt.NDArray[np.bool_],
    focal_px: float,
) -> _FlankBands | None:
    """Extract outer left/right garment flank colors per vertical torso band."""
    torso_mask = parts == 1
    if not np.any(torso_mask):
        return None
    h, w = eroded_sil.shape[:2]
    ut, vt, _ = _project_xy(
        verts[torso_mask].astype(np.float64), w, h, focal_px
    )
    vmin, vmax = float(vt.min()), float(vt.max())
    if vmax <= vmin + 2.0:
        return None
    n_bands = 20
    y_edges = np.linspace(vmin, vmax, n_bands + 1, dtype=np.float32)
    left_rgb = np.zeros((n_bands, 3), dtype=np.float32)
    right_rgb = np.zeros((n_bands, 3), dtype=np.float32)
    u_min = np.zeros((n_bands,), dtype=np.float32)
    u_max = np.zeros((n_bands,), dtype=np.float32)
    ok = np.zeros((n_bands,), dtype=np.bool_)

    xmin = max(0, int(np.floor(ut.min())) - 8)
    xmax = min(w, int(np.ceil(ut.max())) + 8)
    for b in range(n_bands):
        y0 = max(0, math.floor(float(y_edges[b])))
        y1 = min(h, max(y0 + 1, math.ceil(float(y_edges[b + 1]))))
        ry, rx = np.nonzero(eroded_sil[y0:y1, xmin:xmax])
        if len(rx) < 12:
            continue
        xs = rx.astype(np.float32) + xmin
        ys = ry.astype(np.intp) + y0
        p04, p22 = float(np.percentile(xs, 4)), float(np.percentile(xs, 22))
        p78, p96 = float(np.percentile(xs, 78)), float(np.percentile(xs, 96))
        l_sel = (xs >= p04) & (xs <= max(p04 + 1.0, p22))
        r_sel = (xs >= min(p96 - 1.0, p78)) & (xs <= p96)
        l_idx = l_sel if np.any(l_sel) else (xs <= p22)
        r_idx = r_sel if np.any(r_sel) else (xs >= p78)
        left_rgb[b] = np.median(
            fg_lin[ys[l_idx], xs[l_idx].astype(np.intp)], axis=0
        )
        right_rgb[b] = np.median(
            fg_lin[ys[r_idx], xs[r_idx].astype(np.intp)], axis=0
        )
        u_min[b], u_max[b], ok[b] = float(xs.min()), float(xs.max()), True

    if not np.any(ok):
        return None
    valid_b = np.nonzero(ok)[0]
    for b in range(n_bands):
        if ok[b]:
            continue
        nb = int(valid_b[np.argmin(np.abs(valid_b - b))])
        left_rgb[b], right_rgb[b] = left_rgb[nb], right_rgb[nb]
        u_min[b], u_max[b] = u_min[nb], u_max[nb]
    return _FlankBands(y_edges, left_rgb, right_rgb, u_min, u_max)


def _limb_vertex_colors(
    verts: npt.NDArray[np.float32],
    parts: npt.NDArray[np.int32],
    front_colors: npt.NDArray[np.float32],
    front_vis: npt.NDArray[np.bool_],
    mesh_colors: npt.NDArray[np.float32],
) -> None:
    """Propagate visible limb colors to back of the same limb in 2D (X, Y)."""
    for part_id in (2, 3, 4, 5):
        pm = parts == part_id
        if not np.any(pm):
            continue
        fv = pm & front_vis
        if not np.any(fv):
            fv = pm
        xy_src = verts[fv, :2]
        _, nn = cKDTree(xy_src).query(verts[pm, :2])
        mesh_colors[pm] = front_colors[fv][nn]


def color_back_mesh_anatomical(
    mesh: SculptedMHRMesh,
    inputs: Person360FuseInput,
) -> npt.NDArray[np.float32]:
    """Compute Option A anatomical keypoint-guided linear RGB per vertex."""
    h, w = inputs.fg_rgb.shape[:2]
    fg_lin = _srgb_to_linear(inputs.fg_rgb)
    sil_raw = np.asarray(inputs.alpha >= 0.75, dtype=np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(sil_raw, ker, iterations=1) > 0
    if not np.any(eroded):
        eroded = inputs.alpha >= 0.5

    u, v, _ = _project_xy(
        mesh.vertices.astype(np.float64), w, h, inputs.focal_px
    )
    ui = np.clip(np.rint(u).astype(np.intp), 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.intp), 0, h - 1)
    # Snap eroded sampling slightly inward if projected near rim.
    _, edt_idx = distance_transform_edt(~eroded, return_indices=True)
    su = np.where(eroded[vi, ui], ui, edt_idx[1, vi, ui])
    sv = np.where(eroded[vi, ui], vi, edt_idx[0, vi, ui])
    front_rgb = fg_lin[sv, su].copy()

    parts = _assign_anatomical_parts(mesh.vertices, mesh.keypoints_3d)
    lm = _landmark_boxes(mesh.keypoints_3d, (h, w), inputs.focal_px)
    hair_rgb = _head_hair_color(
        mesh.vertices, parts, fg_lin, eroded, lm, inputs.focal_px
    )
    flanks = _extract_torso_flanks(
        mesh.vertices, parts, fg_lin, eroded, inputs.focal_px
    )

    back_rgb = front_rgb.copy()
    _limb_vertex_colors(
        mesh.vertices, parts, front_rgb, mesh.front_visible, back_rgb
    )
    back_rgb[parts == 0] = hair_rgb
    if flanks is not None:
        t_idx = np.nonzero(parts == 1)[0]
        n_b = len(flanks.left_rgb)
        bi = np.clip(
            np.searchsorted(flanks.y_edges[1:-1], v[t_idx]), 0, n_b - 1
        )
        span = np.maximum(flanks.u_max[bi] - flanks.u_min[bi], 1.0)
        frac = np.clip((u[t_idx] - flanks.u_min[bi]) / span, 0.0, 1.0)[:, None]
        back_rgb[t_idx] = (1.0 - frac) * flanks.left_rgb[
            bi
        ] + frac * flanks.right_rgb[bi]

    # Smooth cheek/ear rim into photo color; keep crown/back-of-head strictly hair.
    view_dir = mesh.vertices / np.maximum(
        np.linalg.norm(mesh.vertices, axis=1, keepdims=True), 1e-6
    )
    ndv = np.sum(mesh.vertex_normals * (-view_dir), axis=1)
    head_rim = (parts == 0) & (ndv > -0.25) & (v > lm.eye_mid[1] - 6.0)
    rim_blend = np.where(
        head_rim, np.clip((ndv + 0.25) / 0.45, 0.0, 0.85), 0.0
    ).astype(np.float32)
    back_rgb = (
        rim_blend[:, None] * front_rgb + (1.0 - rim_blend[:, None]) * back_rgb
    )

    # Subtle 3D shading on back/side surfaces; smoothly blend to photo near front rim.
    light = np.array([0.15, -0.55, -0.82], dtype=np.float32)
    light /= np.linalg.norm(light)
    lambert = np.clip(
        np.sum(mesh.vertex_normals * light[None, :], axis=1), 0.0, 1.0
    )
    shade = np.clip(
        0.84 + 0.16 * lambert - 0.06 * mesh.vertex_normals[:, 1], 0.74, 1.04
    )
    back_shaded = np.clip(back_rgb * shade[:, None], 0.0, 1.0)
    w_front = np.clip(
        (ndv + 0.16) / 0.36, 0.0, 1.0
    ) * mesh.front_visible.astype(np.float32)
    blended = (
        w_front[:, None] * front_rgb + (1.0 - w_front[:, None]) * back_shaded
    )
    return np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)


def _sample_mhr_back_gaussians(
    mesh: SculptedMHRMesh,
    vertex_colors: npt.NDArray[np.float32],
    back_budget: int,
    device: torch.device,
) -> Gaussians3D:
    """Sample watertight tangent-plane Gaussians on sculpted MHR side & back."""
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    tri_n = cross / np.maximum(2.0 * area[:, None], 1e-10)
    f_vis = (
        mesh.front_visible[mesh.faces[:, 0]]
        & mesh.front_visible[mesh.faces[:, 1]]
        & mesh.front_visible[mesh.faces[:, 2]]
    )
    # Keep back faces + side/grazing rim triangles wrapping cleanly behind MoGe front.
    tri_mask = (area > 1e-9) & ((tri_n[:, 2] >= -0.35) | (~f_vis))
    sel_faces = mesh.faces[tri_mask]
    sel_areas = area[tri_mask]
    sel_nz = tri_n[tri_mask, 2]
    if len(sel_faces) == 0 or back_budget <= 0:
        return Gaussians3D(
            mean_vectors=torch.empty(
                (1, 0, 3), dtype=torch.float32, device=device
            ),
            singular_values=torch.empty(
                (1, 0, 3), dtype=torch.float32, device=device
            ),
            quaternions=torch.empty(
                (1, 0, 4), dtype=torch.float32, device=device
            ),
            colors=torch.empty((1, 0, 3), dtype=torch.float32, device=device),
            opacities=torch.empty((1, 0), dtype=torch.float32, device=device),
        )

    tot_area = float(np.sum(sel_areas))
    target_n = min(back_budget, max(len(sel_faces), 220_000))
    counts = np.maximum(
        1, np.rint(target_n * (sel_areas / max(tot_area, 1e-10)))
    ).astype(np.intp)
    while int(np.sum(counts)) > back_budget:
        over = int(np.sum(counts)) - back_budget
        big = np.nonzero(counts > 1)[0]
        if len(big) == 0:
            # Exceeds budget even at 1 sample/tri -> subsample largest triangles.
            keep_idx = np.argsort(sel_areas)[-back_budget:]
            sel_faces = sel_faces[keep_idx]
            sel_areas = sel_areas[keep_idx]
            sel_nz = sel_nz[keep_idx]
            counts = np.ones(len(sel_faces), dtype=np.intp)
            break
        dec = min(over, len(big))
        counts[big[:dec]] -= 1

    rng = np.random.default_rng(7)
    tri_rep = np.repeat(np.arange(len(sel_faces)), counts)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=len(tri_rep))).astype(np.float32)
    r2 = rng.uniform(0.0, 1.0, size=len(tri_rep)).astype(np.float32)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    f_sel = sel_faces[tri_rep]
    pos = (
        w0[:, None] * mesh.vertices[f_sel[:, 0]]
        + w1[:, None] * mesh.vertices[f_sel[:, 1]]
        + w2[:, None] * mesh.vertices[f_sel[:, 2]]
    ).astype(np.float32)
    nrm = (
        w0[:, None] * mesh.vertex_normals[f_sel[:, 0]]
        + w1[:, None] * mesh.vertex_normals[f_sel[:, 1]]
        + w2[:, None] * mesh.vertex_normals[f_sel[:, 2]]
    ).astype(np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    col = (
        w0[:, None] * vertex_colors[f_sel[:, 0]]
        + w1[:, None] * vertex_colors[f_sel[:, 1]]
        + w2[:, None] * vertex_colors[f_sel[:, 2]]
    ).astype(np.float32)

    # Tuck overlap strip slightly behind MoGe-3 front to avoid 0-deg Z-fighting.
    d_span = float(
        np.percentile(mesh.vertices[:, 2], 95)
        - np.percentile(mesh.vertices[:, 2], 5)
    )
    tuck_amt = max(0.003, 0.012 * max(d_span, 0.1))
    nz_rep = sel_nz[tri_rep]
    tuck = np.where(
        nz_rep < 0.05, tuck_amt * np.clip((0.05 - nz_rep) / 0.40, 0.0, 1.0), 0.0
    )
    pos[:, 2] += tuck.astype(np.float32)

    per_sample_area = sel_areas[tri_rep] / np.maximum(counts[tri_rep], 1)
    r_tan = np.clip(
        1.45 * np.sqrt(per_sample_area / math.pi), 0.001, 0.014
    ).astype(np.float32)
    r_nrm = (0.14 * r_tan).astype(np.float32)
    scales = np.stack((r_tan, r_tan, r_nrm), axis=1).astype(np.float32)
    quats = normals_to_quaternions(nrm)
    opac = np.full((len(pos),), 0.985, dtype=np.float32)
    return Gaussians3D(
        mean_vectors=torch.from_numpy(pos).unsqueeze(0).to(device),
        singular_values=torch.from_numpy(scales).unsqueeze(0).to(device),
        quaternions=torch.from_numpy(quats).unsqueeze(0).to(device),
        colors=torch.from_numpy(col).unsqueeze(0).to(device),
        opacities=torch.from_numpy(opac).unsqueeze(0).to(device),
    )


def _gate_moge_outliers(
    alpha: npt.NDArray[np.float32],
    clean_pts: npt.NDArray[np.float32],
    verts: npt.NDArray[np.float32],
    focal_px: float = 1000.0,
) -> npt.NDArray[np.float32]:
    """Drop flying background-depth MoGe-3 gap pixels outside MHR Z span."""
    h, w = alpha.shape[:2]
    z_mhr = verts[:, 2]
    span = max(float(np.percentile(z_mhr, 99) - np.percentile(z_mhr, 1)), 0.15)
    z_lo = float(np.percentile(z_mhr, 1)) - 0.35 * span - 0.08
    z_hi = float(np.percentile(z_mhr, 95)) + 0.02
    # Also enforce per-band local MHR max depth + margin to kill slit streaks.
    _u, v_mhr, _z = _project_xy(verts.astype(np.float64), w, h, focal_px)
    n_bins = 32
    y_bins = np.clip(
        (v_mhr / max(h, 1) * n_bins).astype(np.intp), 0, n_bins - 1
    )
    band_max = np.full((n_bins,), z_hi, dtype=np.float32)
    for b in range(n_bins):
        in_b = y_bins == b
        if np.any(in_b):
            band_max[b] = float(np.max(z_mhr[in_b])) + 0.02
    row_bins = np.clip(
        (np.arange(h, dtype=np.float32) / max(h, 1) * n_bins).astype(np.intp),
        0,
        n_bins - 1,
    )
    row_hi = np.minimum(z_hi, band_max[row_bins])[:, None]
    z_px = clean_pts[..., 2]
    in_range = np.isfinite(z_px) & (z_px >= z_lo) & (z_px <= row_hi)
    return np.where(in_range, alpha, 0.0).astype(np.float32)


def fuse_moge_and_mhr(inputs: Person360FuseInput) -> Subject360FuseResult:
    """Sculpt MHR mesh to MoGe-3, color back anatomically, and fuse to NDC."""
    sculpted = sculpt_mhr_to_moge(inputs)
    vertex_colors = color_back_mesh_anatomical(sculpted, inputs)
    alpha_clean = _gate_moge_outliers(
        inputs.alpha, inputs.clean_pts, sculpted.vertices, inputs.focal_px
    )
    if not np.any(alpha_clean >= inputs.fg_config.alpha_threshold):
        alpha_clean = inputs.alpha

    front_target = max(1, round(inputs.subject_budget * 0.65))
    fg_cfg = _budget_fg_config(inputs.fg_config, alpha_clean, front_target)
    h, w = inputs.fg_rgb.shape[:2]
    front_ndc = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=inputs.fg_rgb,
            alpha=alpha_clean,
            points_3d=inputs.clean_pts,
            normals=inputs.clean_nrm,
            focal_px=inputs.focal_px,
            config=fg_cfg,
            ndc_size=(float(w), float(h)),
        )
    )
    moge_count = int(front_ndc.mean_vectors.shape[1])
    back_budget = max(1, inputs.subject_budget - moge_count)
    back_cam = _sample_mhr_back_gaussians(
        sculpted, vertex_colors, back_budget, front_ndc.mean_vectors.device
    )
    back_ndc = _to_ndc_gaussians(back_cam, w, h, inputs.focal_px)
    sam3d_count = int(back_ndc.mean_vectors.shape[1])
    if moge_count + sam3d_count == 0:
        raise ValueError(
            "Fused MHR 360° subject contains zero valid Gaussians."
        )
    return Subject360FuseResult(
        subject_ndc=merge_gaussians(front_ndc, back_ndc),
        focus_center=_trimmed_metric_median(sculpted.vertices),
        moge_count=moge_count,
        sam3d_count=sam3d_count,
    )
