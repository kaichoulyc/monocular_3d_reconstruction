"""Hybrid inverse-depth alignment for MoGe-2 inpainted backgrounds."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

_MIN_DEPTH = 1e-4
_MAX_POISSON_EDGE = 256
_POISSON_GUIDANCE_WEIGHT = 0.5
_SCALE_MIN = 0.25
_SCALE_MAX = 4.0


@dataclass(frozen=True)
class MogeBgAlignInput:
    """Inputs for two-pass MoGe-2 background alignment and border extension.

    Attributes:
        bg_pts: Pass 1 MoGe-2 ``(H, W, 3)`` points on unpadded inpainted RGB.
        fg_pts: Pass 2 MoGe-2 ``(H, W, 3)`` points on original RGB.
        fg_nrm: Pass 2 MoGe-2 ``(H, W, 3)`` normals on original RGB.
        hole_mask: Binary ``(H, W)`` uint8 mask where ``> 0`` was inpainted.
        focal_px: Camera focal length in pixels.
        pad: Symmetric border outpaint padding in pixels around ``(H, W)``.
    """

    bg_pts: npt.NDArray[np.float32]
    fg_pts: npt.NDArray[np.float32]
    fg_nrm: npt.NDArray[np.float32]
    hole_mask: npt.NDArray[np.uint8]
    focal_px: float
    pad: int = 0


def _safe_inv_depth(z: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Convert positive Z depth map to finite inverse depth ``1 / Z``."""
    valid = np.isfinite(z) & (z > _MIN_DEPTH)
    fill = float(np.median(z[valid])) if np.any(valid) else 2.0
    safe_z = np.where(valid, z, fill)
    return (1.0 / np.maximum(safe_z, _MIN_DEPTH)).astype(np.float32)


def _boundary_inv_depth_scale(
    fg_inv: npt.NDArray[np.float32],
    bg_inv: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> float:
    """Compute scalar Pass-1-to-Pass-2 inverse-depth scale on border ring."""
    height, width = hole_mask.shape[:2]
    radius = max(4, round(max(height, width) * 0.03))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    ring = (cv2.dilate(hole_mask, kernel, iterations=1) > 0) & (hole_mask == 0)
    valid = (
        np.isfinite(fg_inv) & (fg_inv > 0) & np.isfinite(bg_inv) & (bg_inv > 0)
    )
    ref = ring & valid
    if int(np.count_nonzero(ref)) < 16:
        ref = (hole_mask == 0) & valid
    if not np.any(ref):
        return 1.0
    raw = float(np.median(fg_inv[ref] / bg_inv[ref]))
    return max(_SCALE_MIN, min(_SCALE_MAX, raw))


def _poisson_neighbor_terms(
    idx_map: npt.NDArray[np.int32],
    fg_inv: npt.NDArray[np.float32],
    guide_inv: npt.NDArray[np.float32],
    offset: tuple[int, int],
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Build sparse off-diagonal indices and RHS contributions for one offset."""
    height, width = idx_map.shape[:2]
    dy, dx = offset
    sy = slice(max(0, -dy), height - max(0, dy))
    sx = slice(max(0, -dx), width - max(0, dx))
    ny = slice(max(0, dy), height - max(0, -dy))
    nx = slice(max(0, dx), width - max(0, -dx))

    src = idx_map[sy, sx]
    nbr = idx_map[ny, nx]
    active = src >= 0
    src_ids = src[active]
    nbr_ids = nbr[active]
    in_hole = nbr_ids >= 0
    g_diff = guide_inv[sy, sx][active] - guide_inv[ny, nx][active]
    rhs_delta = np.asarray(_POISSON_GUIDANCE_WEIGHT * g_diff, dtype=np.float64)
    rhs_delta[~in_hole] += fg_inv[ny, nx][active][~in_hole]
    return (
        src_ids,
        src_ids[in_hole],
        nbr_ids[in_hole],
        rhs_delta,
        np.ones(len(src_ids), dtype=np.float64),
    )


def _solve_poisson_inv_depth(
    fg_inv: npt.NDArray[np.float32],
    guide_inv: npt.NDArray[np.float32],
    hole_bool: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    """Solve 5-point 2D Poisson equation in inverse depth inside hole_bool."""
    if not np.any(hole_bool) or not np.any(~hole_bool):
        return fg_inv.copy()

    height, width = hole_bool.shape[:2]
    idx_map = np.full((height, width), -1, dtype=np.int32)
    num_unknowns = int(np.count_nonzero(hole_bool))
    idx_map[hole_bool] = np.arange(num_unknowns, dtype=np.int32)

    diag = np.zeros(num_unknowns, dtype=np.float64)
    rhs = np.zeros(num_unknowns, dtype=np.float64)
    rows: list[npt.NDArray[np.int32]] = []
    cols: list[npt.NDArray[np.int32]] = []

    for offset in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src_ids, r_in, c_in, rhs_d, d_inc = _poisson_neighbor_terms(
            idx_map, fg_inv, guide_inv, offset
        )
        np.add.at(diag, src_ids, d_inc)
        np.add.at(rhs, src_ids, rhs_d)
        rows.append(r_in)
        cols.append(c_in)

    diag_idx = np.arange(num_unknowns, dtype=np.int32)
    all_rows = np.concatenate([diag_idx, *rows])
    all_cols = np.concatenate([diag_idx, *cols])
    vals = np.concatenate(
        [diag, np.full(sum(len(r) for r in rows), -1.0, dtype=np.float64)]
    )
    mat = coo_matrix((vals, (all_rows, all_cols)), shape=(num_unknowns,) * 2)
    sol = np.asarray(spsolve(mat.tocsc(), rhs), dtype=np.float32)

    out = fg_inv.copy()
    out[hole_bool] = sol
    return out


def _hole_inv_bounds(
    fg_inv: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> tuple[float, float]:
    """Return min/max inverse-depth bounds from surrounding real pixels."""
    height, width = hole_mask.shape[:2]
    radius = max(4, round(max(height, width) * 0.03))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    ring = (cv2.dilate(hole_mask, kernel, iterations=1) > 0) & (hole_mask == 0)
    if np.any(ring):
        samples = fg_inv[ring]
    elif np.any(hole_mask == 0):
        samples = fg_inv[hole_mask == 0]
    else:
        samples = fg_inv.ravel()
    low = max(_MIN_DEPTH, float(np.min(samples)))
    high = max(low, float(np.max(samples)))
    return low, high


def _fill_hole_inv_depth(
    fg_z: npt.NDArray[np.float32],
    bg_z: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> npt.NDArray[np.float32]:
    """Stitch Pass 1 gradients into Pass 2 inverse depth inside hole_mask."""
    height, width = hole_mask.shape[:2]
    fg_inv = _safe_inv_depth(fg_z)
    bg_inv = _safe_inv_depth(bg_z)
    guide_inv = bg_inv * _boundary_inv_depth_scale(fg_inv, bg_inv, hole_mask)

    long_edge = max(height, width)
    if long_edge > _MAX_POISSON_EDGE:
        scale = _MAX_POISSON_EDGE / float(long_edge)
        size = (max(2, round(width * scale)), max(2, round(height * scale)))
        fg_w = np.asarray(
            cv2.resize(fg_inv, size, interpolation=cv2.INTER_AREA),
            dtype=np.float32,
        )
        guide_w = np.asarray(
            cv2.resize(guide_inv, size, interpolation=cv2.INTER_AREA),
            dtype=np.float32,
        )
        hole_w = (
            cv2.resize(hole_mask, size, interpolation=cv2.INTER_NEAREST) > 0
        )
        solved_w = _solve_poisson_inv_depth(fg_w, guide_w, hole_w)
        solved = np.asarray(
            cv2.resize(
                solved_w, (width, height), interpolation=cv2.INTER_LINEAR
            ),
            dtype=np.float32,
        )
    else:
        solved = _solve_poisson_inv_depth(fg_inv, guide_inv, hole_mask > 0)

    low, high = _hole_inv_bounds(fg_inv, hole_mask)
    clamped = np.clip(solved, low, high).astype(np.float32)
    return np.where(hole_mask > 0, clamped, fg_inv).astype(np.float32)


def _smooth_and_clamp_slope(
    slope: npt.NDArray[np.float32],
    max_slope: float,
) -> npt.NDArray[np.float32]:
    """Blur 1D edge slope vertically and clamp to avoid streaking."""
    blurred = np.asarray(
        cv2.GaussianBlur(slope[:, None], (1, 9), sigmaX=0.0, sigmaY=2.0),
        dtype=np.float32,
    )
    return np.asarray(
        np.clip(blurred[:, 0], -max_slope, max_slope), dtype=np.float32
    )


def _extrapolate_1d_edges(
    inv_depth: npt.NDArray[np.float32],
    pad: int,
    bounds: tuple[float, float],
) -> npt.NDArray[np.float32]:
    """Extrapolate damped 1/Z edge slopes horizontally by ``pad`` columns."""
    width = inv_depth.shape[1]
    strip = max(2, min(8, max(2, width // 8)))
    denom = float(max(strip - 1, 1))
    d_floor, d_ceil = bounds
    max_slope = max(1e-5, (d_ceil - d_floor) / max(width * 0.25, 4.0))

    s_left = _smooth_and_clamp_slope(
        (inv_depth[:, 0] - inv_depth[:, strip - 1]) / denom, max_slope
    )
    s_right = _smooth_and_clamp_slope(
        (inv_depth[:, -1] - inv_depth[:, -strip]) / denom, max_slope
    )
    tau = max(pad * 0.6, 8.0)
    k = np.arange(1, pad + 1, dtype=np.float32)
    step = tau * (1.0 - np.exp(-k / tau))

    left_ext = np.clip(
        inv_depth[:, :1] + s_left[:, None] * step[::-1][None, :],
        d_floor,
        d_ceil,
    )
    right_ext = np.clip(
        inv_depth[:, -1:] + s_right[:, None] * step[None, :], d_floor, d_ceil
    )
    return np.concatenate([left_ext, inv_depth, right_ext], axis=1).astype(
        np.float32
    )


def extrapolate_border_inv_depth(
    inv_depth: npt.NDArray[np.float32],
    pad: int,
) -> npt.NDArray[np.float32]:
    """Continue inverse depth outward across all four ``pad`` borders."""
    if pad <= 0:
        return inv_depth
    d_floor = max(_MIN_DEPTH, float(np.percentile(inv_depth, 1)) * 0.5)
    d_ceil = max(d_floor, float(np.percentile(inv_depth, 99)) * 1.5)
    horiz = _extrapolate_1d_edges(inv_depth, pad, (d_floor, d_ceil))
    return _extrapolate_1d_edges(horiz.T, pad, (d_floor, d_ceil)).T.astype(
        np.float32
    )


def _points_from_depth(
    z_ext: npt.NDArray[np.float32],
    focal_px: float,
) -> npt.NDArray[np.float32]:
    """Reconstruct pinhole 3D points ``(H, W, 3)`` from metric depth."""
    ext_h, ext_w = z_ext.shape[:2]
    f_safe = max(focal_px, 1e-3)
    u = (np.arange(ext_w, dtype=np.float32) + 0.5 - ext_w * 0.5) / f_safe
    v = (np.arange(ext_h, dtype=np.float32) + 0.5 - ext_h * 0.5) / f_safe
    gx, gy = np.meshgrid(u, v)
    return np.stack([gx * z_ext, gy * z_ext, z_ext], axis=-1).astype(np.float32)


def _normals_from_points(
    pts: npt.NDArray[np.float32],
    z_sign: float,
) -> npt.NDArray[np.float32]:
    """Estimate smooth unit surface normals from a 3D point grid."""
    du = np.gradient(pts, axis=1)
    dv = np.gradient(pts, axis=0)
    raw = np.cross(du, dv)
    sign = np.where(raw[..., 2] * z_sign < 0, -1.0, 1.0)[..., None]
    oriented = raw * sign
    norm = np.linalg.norm(oriented, axis=-1, keepdims=True)
    fallback = np.array([0.0, 0.0, z_sign], dtype=np.float32)
    return np.where(
        norm > 1e-6, oriented / np.maximum(norm, 1e-6), fallback
    ).astype(np.float32)


def _normal_z_sign(
    fg_nrm: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> float:
    """Infer MoGe-2 surface normal Z orientation from unmasked pixels."""
    valid = (hole_mask == 0) & np.isfinite(fg_nrm).all(axis=-1)
    if not np.any(valid):
        valid = np.isfinite(fg_nrm).all(axis=-1)
    if not np.any(valid):
        return -1.0
    return -1.0 if float(np.median(fg_nrm[valid, 2])) < 0.0 else 1.0


def _composite_interior(
    ext_arr: npt.NDArray[np.float32],
    fg_arr: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    pad: int,
) -> npt.NDArray[np.float32]:
    """Overwrite valid unmasked interior pixels with exact Pass 2 values."""
    height, width = valid_mask.shape[:2]
    sub = ext_arr[pad : pad + height, pad : pad + width]
    ext_arr[pad : pad + height, pad : pad + width] = np.where(
        valid_mask[..., None], fg_arr, sub
    )
    return ext_arr


def align_moge_background(
    inp: MogeBgAlignInput,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Align MoGe-2 hole and border depth/normals seamlessly to real FG pass.

    Uses damped Poisson ``1 / Z`` stitching inside ``hole_mask``, damped
    ``1 / Z`` edge-slope extrapolation on the four ``pad`` borders, surface
    normal recomputation in filled zones, and exact Pass 2 geometry/normals
    on all unmasked real background pixels.

    Args:
        inp: Bundled Pass 1/Pass 2 points, Pass 2 normals, hole mask, focal
            length, and border padding.

    Returns:
        Tuple ``(points_3d, normals)`` of shape ``(H + 2*pad, W + 2*pad, 3)``.
    """
    pad = max(0, inp.pad)
    inner_inv = _fill_hole_inv_depth(
        inp.fg_pts[..., 2], inp.bg_pts[..., 2], inp.hole_mask
    )
    ext_inv = extrapolate_border_inv_depth(inner_inv, pad)
    z_ext = (1.0 / np.maximum(ext_inv, _MIN_DEPTH)).astype(np.float32)

    pts_ext = _points_from_depth(z_ext, inp.focal_px)
    z_sign = _normal_z_sign(inp.fg_nrm, inp.hole_mask)
    nrm_ext = _normals_from_points(pts_ext, z_sign)

    valid_fg_pts = (
        (inp.hole_mask == 0)
        & np.isfinite(inp.fg_pts).all(axis=-1)
        & (inp.fg_pts[..., 2] > _MIN_DEPTH)
    )
    valid_fg_nrm = (inp.hole_mask == 0) & np.isfinite(inp.fg_nrm).all(axis=-1)
    _composite_interior(pts_ext, inp.fg_pts, valid_fg_pts, pad)
    _composite_interior(nrm_ext, inp.fg_nrm, valid_fg_nrm, pad)
    return pts_ext, nrm_ext
