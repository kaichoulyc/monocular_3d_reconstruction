"""Multi-view sparse CG color distillation for aligned LHM++ 3DGS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from splat_studio.gaussians import (
    Gaussians3D,
    rotation_matrices_from_quaternions,
)
from splat_studio.layered.subject360_fuse import _trimmed_metric_median

_MIN_DEPTH = 0.05
_MIN_OPACITY = 0.006
_SIGMA_CUTOFF = 2.8
_MAX_BOX_PX = 64.0
_SUBDIV_OFFSETS = (-0.42, 0.42)
_SUBDIV_TAN_SCALE = 0.65
_SUBDIV_NRM_SCALE = 0.85
_SUBDIV_OPACITY_POWER = 0.55
_TRANS_STOP = 0.01


@dataclass(frozen=True)
class DistillCamera:
    """Camera viewport parameters matching ``web/viewer.js`` orbit math."""

    out_hw: tuple[int, int]
    yaw_deg: float = 0.0
    zoom: float = 1.0
    shift_xy: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class DistillConfig:
    """Hyperparameters for energy-preserving subdivision and sparse CG."""

    full_hw: tuple[int, int] = (750, 500)
    face_hw: tuple[int, int] = (576, 576)
    orbit_hw: tuple[int, int] = (480, 320)
    orbit_yaws: tuple[float, ...] = (
        -135.0,
        -90.0,
        -55.0,
        55.0,
        90.0,
        135.0,
        180.0,
    )
    lam: float = 0.25
    wt_full: float = 3.0
    wt_face: float = 5.0
    wt_orbit: float = 1.0
    cg_iters: int = 35
    vis_threshold: float = 0.25
    alpha_interior_min: float = 0.90
    trans_interior_max: float = 0.15
    w_thresh: float = 0.004
    tile_size: int = 48
    chunk_size: int = 192
    eps2d: float = 0.1
    bg_rgb: tuple[float, float, float] = (0.10, 0.10, 0.11)


@dataclass(frozen=True)
class DistillInput:
    """Inputs for distilling photo and orbit colors onto LHM++ Gaussians.

    Attributes:
        gaussians: Silhouette-aligned, trimmed metric ``Gaussians3D`` with
            linear RGB colors.
        fg_rgb: Edge-decontaminated ``(H, W, 3)`` uint8 RGB foreground image.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        focal_px: Camera focal length in pixels for ``fg_rgb``.
        subject_budget: Maximum total splat count after subdivision.
        device: Optional target device for rasterization and CG solve.
    """

    gaussians: Gaussians3D
    fg_rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    focal_px: float
    subject_budget: int
    device: torch.device | None = None


@dataclass(frozen=True)
class _ProjectedView:
    idx: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    inv_a: torch.Tensor
    inv_b: torch.Tensor
    inv_d: torch.Tensor
    op: torch.Tensor
    rad_box: torch.Tensor
    vh: int
    vw: int


@dataclass(frozen=True)
class _TileOpts:
    build_sparse: bool
    alpha_mask: torch.Tensor | None
    w_thresh: float
    vis_out: torch.Tensor | None
    chunk_size: int


@dataclass(frozen=True)
class _SparseBuffers:
    p_rows: list[torch.Tensor]
    s_cols: list[torch.Tensor]
    w_vals: list[torch.Tensor]


@dataclass(frozen=True)
class _TileBounds:
    y0: int
    y1: int
    x0: int
    x1: int
    vw: int


@dataclass(frozen=True)
class _TileSplats:
    u: torch.Tensor
    v: torch.Tensor
    inv_a: torch.Tensor
    inv_b: torch.Tensor
    inv_d: torch.Tensor
    op: torch.Tensor
    col: torch.Tensor
    idx: torch.Tensor


@dataclass(frozen=True)
class _SparseSystemView:
    w_coo: torch.Tensor
    wt_coo: torch.Tensor
    rhs_v: torch.Tensor
    weight: float


@dataclass(frozen=True)
class _ViewSpec:
    proj: _ProjectedView
    target: torch.Tensor
    alpha_tgt: torch.Tensor | None
    weight: float


def _linear_to_srgb_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB tensor in ``[0, 1]`` to sRGB."""
    clamped = rgb.clamp(0.0, 1.0)
    high = 1.055 * clamped.clamp(min=1e-6).pow(1.0 / 2.4) - 0.055
    return torch.where(clamped <= 0.0031308, clamped * 12.92, high)


def _srgb_to_linear_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in ``[0, 1]`` to linear RGB."""
    clamped = rgb.clamp(0.0, 1.0)
    high = ((clamped + 0.055) / 1.055).pow(2.4)
    return torch.where(clamped <= 0.04045, clamped / 12.92, high)


def _move_gaussians(gaussians: Gaussians3D, dev: torch.device) -> Gaussians3D:
    """Return a copy of ``gaussians`` with all tensors moved to ``dev``."""
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors.to(dev),
        singular_values=gaussians.singular_values.to(dev),
        quaternions=gaussians.quaternions.to(dev),
        colors=gaussians.colors.to(dev),
        opacities=gaussians.opacities.to(dev),
    )


def _warp_photo_to_view(
    fg_rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
    cam: DistillCamera,
    bg_rgb: tuple[float, float, float],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Warp foreground photo and alpha matte into ``cam`` viewport."""
    src_h, src_w = fg_rgb.shape[:2]
    vh, vw = cam.out_hw
    scale = min(vw / src_w, vh / src_h) * cam.zoom
    tx = vw * 0.5 + cam.shift_xy[0] - (src_w * 0.5) * scale
    ty = vh * 0.5 + cam.shift_xy[1] - (src_h * 0.5) * scale
    mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    rgb_w = cv2.warpAffine(
        fg_rgb.astype(np.float32) / 255.0,
        mat,
        (vw, vh),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    a_w = cv2.warpAffine(
        alpha.astype(np.float32),
        mat,
        (vw, vh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    a_clip = np.clip(a_w, 0.0, 1.0).astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    comp = np.clip(
        rgb_w * a_clip[..., None] + bg * (1.0 - a_clip[..., None]), 0.0, 1.0
    ).astype(np.float32)
    return comp, a_clip


def _compute_cov_inverse(
    pt: torch.Tensor,
    sc: torch.Tensor,
    rmat: torch.Tensor,
    f_px: float,
    eps2d: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute inverse 2D covariance terms and 2.8-sigma bounding box size."""
    proj = f_px / pt[:, 2]
    zeros = torch.zeros_like(proj)
    dx = torch.stack([proj, zeros, -proj * pt[:, 0] / pt[:, 2]], dim=-1)
    dy = torch.stack([zeros, proj, -proj * pt[:, 1] / pt[:, 2]], dim=-1)
    px = torch.einsum("ni,nij->nj", dx, rmat) * sc
    py = torch.einsum("ni,nij->nj", dy, rmat) * sc
    a = (px * px).sum(-1) + eps2d
    b = (px * py).sum(-1)
    d = (py * py).sum(-1) + eps2d
    det = (a * d - b * b).clamp(min=1e-6)
    half_t = 0.5 * (a + d)
    rad_e = torch.sqrt(((0.5 * (a - d)) ** 2 + b * b).clamp(min=0.0))
    major_px = torch.sqrt((half_t + rad_e).clamp(min=0.1))
    rad_box = (_SIGMA_CUTOFF * major_px).clamp(max=_MAX_BOX_PX)
    return d / det, -b / det, a / det, rad_box


def _project_view(
    gaussians: Gaussians3D,
    focus: torch.Tensor,
    src_wh: tuple[int, int],
    focal_src: float,
    cam: DistillCamera,
    eps2d: float = 0.1,
) -> _ProjectedView:
    """Project 3D Gaussians using exact ``web/viewer.js`` orbit math."""
    pos_m = gaussians.mean_vectors[0]
    sc_m = gaussians.singular_values[0]
    q_m = gaussians.quaternions[0]
    op_m = gaussians.opacities[0].reshape(-1)
    vh, vw = cam.out_hw
    f_px = focal_src * min(vw / src_wh[0], vh / src_wh[1]) * cam.zoom
    ang = math.radians(cam.yaw_deg)
    cy, sy = math.cos(ang), math.sin(ang)
    w2c = torch.tensor(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=torch.float32,
        device=pos_m.device,
    )
    pt = (pos_m - focus) @ w2c.T + focus
    valid = (pt[:, 2] > _MIN_DEPTH) & (op_m > _MIN_OPACITY)
    idx_orig = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if idx_orig.numel() == 0:
        empty = torch.empty((0,), dtype=torch.float32, device=pos_m.device)
        e_idx = torch.empty((0,), dtype=torch.long, device=pos_m.device)
        return _ProjectedView(
            e_idx, empty, empty, empty, empty, empty, empty, empty, vh, vw
        )
    pt_v, sc_v, op_v = pt[idx_orig], sc_m[idx_orig], op_m[idx_orig]
    q_v = F.normalize(q_m[idx_orig], dim=-1)
    rmat = w2c.unsqueeze(0) @ rotation_matrices_from_quaternions(q_v)
    proj = f_px / pt_v[:, 2]
    u = pt_v[:, 0] * proj + vw * 0.5 + cam.shift_xy[0]
    v = pt_v[:, 1] * proj + vh * 0.5 + cam.shift_xy[1]
    inv_a, inv_b, inv_d, rad_box = _compute_cov_inverse(
        pt_v, sc_v, rmat, f_px, eps2d
    )
    in_scr = (
        (u + rad_box >= 0)
        & (u - rad_box < vw)
        & (v + rad_box >= 0)
        & (v - rad_box < vh)
    )
    keep = torch.nonzero(in_scr, as_tuple=False).squeeze(-1)
    sel = keep[torch.argsort(pt_v[keep, 2])]
    return _ProjectedView(
        idx=idx_orig[sel],
        u=u[sel],
        v=v[sel],
        inv_a=inv_a[sel],
        inv_b=inv_b[sel],
        inv_d=inv_d[sel],
        op=op_v[sel],
        rad_box=rad_box[sel],
        vh=vh,
        vw=vw,
    )


def _compute_auto_face_camera(
    proj_0: _ProjectedView,
    src_wh: tuple[int, int],
    face_hw: tuple[int, int],
) -> DistillCamera:
    """Frame upper body and head automatically from ``0°`` projected bbox."""
    if proj_0.u.numel() == 0:
        return DistillCamera(out_hw=face_hw)
    src_w, src_h = src_wh
    fit_0 = min(proj_0.vw / src_w, proj_0.vh / src_h)
    fit_f = min(face_hw[1] / src_w, face_hw[0] / src_h)
    u_src = (proj_0.u - proj_0.vw * 0.5) / fit_0 + src_w * 0.5
    v_src = (proj_0.v - proj_0.vh * 0.5) / fit_0 + src_h * 0.5
    v_top = float(torch.quantile(v_src, 0.01))
    v_bot = float(torch.quantile(v_src, 0.99))
    h_subj = max(v_bot - v_top, 1.0)
    u_head = float(torch.median(u_src))
    v_head = v_top + 0.18 * h_subj
    h_subj_face_z1 = h_subj * fit_f
    zoom_face = float(
        np.clip(0.65 * face_hw[0] / max(0.30 * h_subj_face_z1, 1.0), 1.8, 3.6)
    )
    scale_f = fit_f * zoom_face
    shift_x = -(u_head - src_w * 0.5) * scale_f
    shift_y = -(v_head - src_h * 0.5) * scale_f
    return DistillCamera(
        out_hw=face_hw, zoom=zoom_face, shift_xy=(shift_x, shift_y)
    )


def _record_sparse_chunk(
    w_k: torch.Tensor,
    idx_chunk: torch.Tensor,
    py_grid: torch.Tensor,
    buf: _SparseBuffers,
    w_thresh: float,
) -> None:
    """Append nonzero transmittance weights exceeding ``w_thresh``."""
    nz = torch.nonzero(w_k > w_thresh, as_tuple=False)
    if nz.numel() == 0:
        return
    buf.p_rows.append(py_grid[nz[:, 1]].to(torch.int32))
    buf.s_cols.append(idx_chunk[nz[:, 0]].to(torch.int32))
    buf.w_vals.append(w_k[nz[:, 0], nz[:, 1]])


def _rasterize_tile(
    splats: _TileSplats,
    bounds: _TileBounds,
    gx: torch.Tensor,
    gy: torch.Tensor,
    opts: _TileOpts,
    buf: _SparseBuffers,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite depth-sorted splats across a single screen tile."""
    th, tw = bounds.y1 - bounds.y0, bounds.x1 - bounds.x0
    dev = splats.u.device
    acc = torch.zeros((th * tw, 3), device=dev, dtype=torch.float32)
    trans = torch.ones((th, tw), device=dev, dtype=torch.float32)
    py_grid = (
        torch.arange(bounds.y0, bounds.y1, device=dev)[:, None] * bounds.vw
        + torch.arange(bounds.x0, bounds.x1, device=dev)[None, :]
    ).reshape(-1)
    cutoff_sq = _SIGMA_CUTOFF * _SIGMA_CUTOFF
    count = int(splats.u.shape[0])
    for start in range(0, count, opts.chunk_size):
        if float(trans.max()) < _TRANS_STOP:
            break
        end = min(count, start + opts.chunk_size)
        dx = gx[None] - splats.u[start:end, None, None]
        dy = gy[None] - splats.v[start:end, None, None]
        qf = (
            splats.inv_a[start:end, None, None] * dx * dx
            + 2.0 * splats.inv_b[start:end, None, None] * dx * dy
            + splats.inv_d[start:end, None, None] * dy * dy
        )
        raw_a = splats.op[start:end, None, None] * torch.exp(-0.5 * qf)
        a_k = torch.where(
            (qf <= cutoff_sq) & (raw_a >= _MIN_OPACITY),
            raw_a.clamp(max=0.999),
            torch.zeros_like(raw_a),
        )
        cum_t = torch.cumprod(1.0 - a_k, dim=0)
        t_bef = (
            torch.cat([torch.ones_like(cum_t[:1]), cum_t[:-1]], dim=0)
            * trans[None]
        )
        w_k = (t_bef * a_k).reshape(end - start, th * tw)
        acc.add_(w_k.T @ splats.col[start:end])
        trans = trans * cum_t[-1]
        idx_chunk = splats.idx[start:end]
        if opts.vis_out is not None:
            opts.vis_out.index_add_(0, idx_chunk, w_k.sum(dim=1))
        if opts.build_sparse:
            _record_sparse_chunk(w_k, idx_chunk, py_grid, buf, opts.w_thresh)
    return acc.reshape(th, tw, 3), trans


def _build_coo(
    buf: _SparseBuffers,
    num_pixels: int,
    num_splats: int,
    dev: torch.device,
) -> torch.Tensor:
    """Assemble coalesced sparse COO matrix ``(num_pixels, num_splats)``."""
    if not buf.p_rows:
        empty_idx = torch.empty((2, 0), dtype=torch.long, device=dev)
        empty_val = torch.empty((0,), dtype=torch.float32, device=dev)
        return torch.sparse_coo_tensor(
            empty_idx, empty_val, size=(num_pixels, num_splats), device=dev
        ).coalesce()
    indices = torch.stack(
        [torch.cat(buf.p_rows).long(), torch.cat(buf.s_cols).long()], dim=0
    )
    vals = torch.cat(buf.w_vals)
    return torch.sparse_coo_tensor(
        indices, vals, size=(num_pixels, num_splats), device=dev
    ).coalesce()


def _slice_splats(
    proj: _ProjectedView, col_srgb: torch.Tensor, mask: torch.Tensor
) -> _TileSplats:
    """Gather projected splat attributes matching boolean ``mask``."""
    idx_m = proj.idx[mask]
    return _TileSplats(
        u=proj.u[mask],
        v=proj.v[mask],
        inv_a=proj.inv_a[mask],
        inv_b=proj.inv_b[mask],
        inv_d=proj.inv_d[mask],
        op=proj.op[mask],
        col=col_srgb[idx_m],
        idx=idx_m,
    )


def _rasterize_view(
    proj: _ProjectedView,
    col_srgb: torch.Tensor,
    cfg: DistillConfig,
    opts: _TileOpts,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Rasterize a projected view with optional sparse matrix capture."""
    vh, vw = proj.vh, proj.vw
    dev = col_srgb.device
    img = torch.zeros((vh, vw, 3), device=dev, dtype=torch.float32)
    trans_full = torch.ones((vh, vw), device=dev, dtype=torch.float32)
    ys_all = torch.arange(vh, device=dev, dtype=torch.float32)
    xs_all = torch.arange(vw, device=dev, dtype=torch.float32)
    buf = _SparseBuffers([], [], [])
    tile = cfg.tile_size
    for y0 in range(0, vh, tile):
        y1 = min(vh, y0 + tile)
        if _skip_tile_band(opts, y0, y1):
            continue
        m_y = (proj.v + proj.rad_box >= y0) & (proj.v - proj.rad_box < y1)
        if not bool(m_y.any()):
            continue
        for x0 in range(0, vw, tile):
            x1 = min(vw, x0 + tile)
            if _skip_tile_box(opts, y0, y1, x0, x1):
                continue
            m_xy = (
                m_y
                & (proj.u + proj.rad_box >= x0)
                & (proj.u - proj.rad_box < x1)
            )
            if not bool(m_xy.any()):
                continue
            acc, trans = _rasterize_tile(
                _slice_splats(proj, col_srgb, m_xy),
                _TileBounds(y0, y1, x0, x1, vw),
                xs_all[None, x0:x1],
                ys_all[y0:y1, None],
                opts,
                buf,
            )
            img[y0:y1, x0:x1] = acc
            trans_full[y0:y1, x0:x1] = trans
    bg_t = torch.tensor(cfg.bg_rgb, device=dev, dtype=torch.float32)
    comp = (img + trans_full[..., None] * bg_t[None, None, :]).clamp(0.0, 1.0)
    if not opts.build_sparse:
        return comp, trans_full, None
    return comp, trans_full, _build_coo(buf, vh * vw, col_srgb.shape[0], dev)


def _skip_tile_band(opts: _TileOpts, y0: int, y1: int) -> bool:
    """Return True when a horizontal tile band has no active alpha pixels."""
    return (
        opts.build_sparse
        and opts.alpha_mask is not None
        and not bool(opts.alpha_mask[y0:y1].any())
    )


def _skip_tile_box(opts: _TileOpts, y0: int, y1: int, x0: int, x1: int) -> bool:
    """Return True when a tile box has no active alpha pixels."""
    return (
        opts.build_sparse
        and opts.alpha_mask is not None
        and not bool(opts.alpha_mask[y0:y1, x0:x1].any())
    )


def _select_subdiv_indices(
    gaussians: Gaussians3D, vis_mask: torch.Tensor, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select visible indices capped so ``2x2`` split stays within budget."""
    total = int(gaussians.mean_vectors.shape[1])
    idx_f = torch.nonzero(vis_mask, as_tuple=False).squeeze(-1)
    max_split = max(0, (budget - total) // 3)
    if max_split == 0 or idx_f.numel() == 0:
        empty = torch.empty(
            (0,), dtype=torch.long, device=gaussians.mean_vectors.device
        )
        all_idx = torch.arange(total, device=gaussians.mean_vectors.device)
        return empty, all_idx
    if int(idx_f.numel()) > max_split:
        sc_f = gaussians.singular_values[0, idx_f]
        op_f = gaussians.opacities[0, idx_f].reshape(-1)
        priority = sc_f.max(dim=1).values * op_f
        top_k = torch.topk(priority, k=max_split).indices
        idx_f = idx_f[top_k]
    keep_mask = torch.ones(
        total, dtype=torch.bool, device=gaussians.mean_vectors.device
    )
    keep_mask[idx_f] = False
    idx_b = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    return idx_f, idx_b


def subdivide_front_energy_preserving(
    gaussians: Gaussians3D,
    vis_mask: torch.Tensor,
    budget: int,
) -> tuple[Gaussians3D, int]:
    """Subdivide front-visible splats ``2x2`` without hardening opacity.

    Each subdivided parent becomes four children along its two largest local
    axes while scaling opacity via ``1 - (1 - alpha)^0.55`` so soft overlapping
    head/skin splats remain smooth instead of creating hard opaque blotches.

    Args:
        gaussians: Single-batch ``Gaussians3D`` tensor container.
        vis_mask: Boolean mask of shape ``(N,)`` selecting visible splats.
        budget: Hard maximum total splat count after subdivision.

    Returns:
        Tuple of ``(subdivided_gaussians, front_child_count)`` with child
        splats appended after untouched splats.
    """
    idx_f, idx_b = _select_subdiv_indices(gaussians, vis_mask, budget)
    if idx_f.numel() == 0:
        return gaussians, 0
    pos, sc = gaussians.mean_vectors[0], gaussians.singular_values[0]
    quat, col = gaussians.quaternions[0], gaussians.colors[0]
    op = gaussians.opacities[0].reshape(-1)
    p_f, s_f, q_f, o_f, c_f = (
        pos[idx_f],
        sc[idx_f],
        quat[idx_f],
        op[idx_f],
        col[idx_f],
    )
    rmat = rotation_matrices_from_quaternions(F.normalize(q_f, dim=-1))
    order = torch.argsort(s_f, dim=1, descending=True)
    row = torch.arange(s_f.shape[0], device=pos.device)
    ax0 = rmat[row, :, order[:, 0]] * s_f[row, order[:, 0]].unsqueeze(-1)
    ax1 = rmat[row, :, order[:, 1]] * s_f[row, order[:, 1]].unsqueeze(-1)
    c_pos = torch.cat(
        [
            p_f + du * ax0 + dv * ax1
            for du in _SUBDIV_OFFSETS
            for dv in _SUBDIV_OFFSETS
        ],
        dim=0,
    )
    mult = torch.full_like(s_f, _SUBDIV_TAN_SCALE)
    mult[row, order[:, 2]] = _SUBDIV_NRM_SCALE
    c_op = (
        1.0 - (1.0 - o_f).clamp(min=1e-4).pow(_SUBDIV_OPACITY_POWER)
    ).repeat(4)
    out = Gaussians3D(
        mean_vectors=torch.cat([pos[idx_b], c_pos], dim=0).unsqueeze(0),
        singular_values=torch.cat(
            [sc[idx_b], (s_f * mult).repeat(4, 1)], dim=0
        ).unsqueeze(0),
        quaternions=torch.cat([quat[idx_b], q_f.repeat(4, 1)], dim=0).unsqueeze(
            0
        ),
        colors=torch.cat([col[idx_b], c_f.repeat(4, 1)], dim=0).unsqueeze(0),
        opacities=torch.cat([op[idx_b], c_op], dim=0).unsqueeze(0),
    )
    return out, int(c_pos.shape[0])


def _filter_sparse_rows(
    w_coo: torch.Tensor, row_mask: torch.Tensor
) -> torch.Tensor:
    """Keep only sparse COO rows where ``row_mask`` is True."""
    indices = w_coo.indices()
    values = w_coo.values()
    keep = row_mask[indices[0]]
    return torch.sparse_coo_tensor(
        indices[:, keep],
        values[keep],
        size=w_coo.size(),
        device=w_coo.device,
    ).coalesce()


def _sparse_matvec(
    views: list[_SparseSystemView], x_vec: torch.Tensor, lam: float
) -> torch.Tensor:
    """Compute ``(sum w_v W_v^T W_v + lam I) @ x_vec``."""
    out = lam * x_vec
    for view in views:
        wx = torch.sparse.mm(view.w_coo, x_vec)
        out.add_(torch.sparse.mm(view.wt_coo, wx), alpha=view.weight)
    return out


def _solve_cg(
    views: list[_SparseSystemView], col_init: torch.Tensor, cfg: DistillConfig
) -> torch.Tensor:
    """Solve regularized multi-view least squares via Jacobi-preconditioned CG."""
    dev = col_init.device
    rhs_b = cfg.lam * col_init.clone()
    diag_a = torch.full(
        (col_init.shape[0],), cfg.lam, device=dev, dtype=torch.float32
    )
    for view in views:
        rhs_b.add_(torch.sparse.mm(view.wt_coo, view.rhs_v), alpha=view.weight)
        w_sq = torch.sparse_coo_tensor(
            view.wt_coo.indices(),
            view.wt_coo.values() ** 2,
            size=view.wt_coo.size(),
            device=dev,
        )
        diag_a.add_(torch.sparse.sum(w_sq, dim=1).to_dense(), alpha=view.weight)
    x = col_init.clone()
    r = rhs_b - _sparse_matvec(views, x, cfg.lam)
    z = r / diag_a[:, None]
    p = z.clone()
    rz_old = (r * z).sum(dim=0)
    for _ in range(cfg.cg_iters):
        ap = _sparse_matvec(views, p, cfg.lam)
        alpha_cg = rz_old / (p * ap).sum(dim=0).clamp(min=1e-8)
        x.add_(p * alpha_cg[None, :])
        r.sub_(ap * alpha_cg[None, :])
        z = r / diag_a[:, None]
        rz_new = (r * z).sum(dim=0)
        p = z + p * (rz_new / rz_old.clamp(min=1e-12))[None, :]
        rz_old = rz_new
    return x.clamp(0.0, 1.0)


def _assemble_sparse_views(
    specs: list[_ViewSpec], col_init: torch.Tensor, cfg: DistillConfig
) -> list[_SparseSystemView]:
    """Build sparse transmittance systems with interior-only photo masking."""
    bg_t = torch.tensor(cfg.bg_rgb, device=col_init.device, dtype=torch.float32)
    systems: list[_SparseSystemView] = []
    for spec in specs:
        a_mask = (
            spec.alpha_tgt >= cfg.alpha_interior_min
            if spec.alpha_tgt is not None
            else None
        )
        opts = _TileOpts(True, a_mask, cfg.w_thresh, None, cfg.chunk_size)
        _, trans_v, w_coo = _rasterize_view(spec.proj, col_init, cfg, opts)
        if w_coo is None:
            continue
        rhs_v = (
            spec.target - trans_v[..., None] * bg_t[None, None, :]
        ).reshape(-1, 3)
        if spec.alpha_tgt is not None:
            interior = (
                (spec.alpha_tgt >= cfg.alpha_interior_min)
                & (trans_v <= cfg.trans_interior_max)
            ).reshape(-1)
            w_coo = _filter_sparse_rows(w_coo, interior)
            rhs_v = torch.where(
                interior[:, None], rhs_v, torch.zeros_like(rhs_v)
            )
        wt_coo = w_coo.transpose(0, 1).coalesce()
        systems.append(_SparseSystemView(w_coo, wt_coo, rhs_v, spec.weight))
    return systems


def _render_orbit_targets(
    raw_g: Gaussians3D,
    col_raw: torch.Tensor,
    focus: torch.Tensor,
    inputs: DistillInput,
    cfg: DistillConfig,
) -> list[torch.Tensor]:
    """Render clean untouched LHM++ orbit targets before subdivision."""
    src_h, src_w = inputs.fg_rgb.shape[:2]
    opts = _TileOpts(False, None, cfg.w_thresh, None, cfg.chunk_size)
    targets: list[torch.Tensor] = []
    for yaw in cfg.orbit_yaws:
        cam = DistillCamera(out_hw=cfg.orbit_hw, yaw_deg=yaw)
        proj = _project_view(
            raw_g, focus, (src_w, src_h), inputs.focal_px, cam, cfg.eps2d
        )
        im_o, _, _ = _rasterize_view(proj, col_raw, cfg, opts)
        targets.append(im_o)
    return targets


def _prepare_view_specs(
    sub_g: Gaussians3D,
    focus: torch.Tensor,
    inputs: DistillInput,
    face_cam: DistillCamera,
    orbit_targets: list[torch.Tensor],
    cfg: DistillConfig,
) -> list[_ViewSpec]:
    """Project subdivided splats and pair with photo and orbit targets."""
    dev = sub_g.mean_vectors.device
    src_h, src_w = inputs.fg_rgb.shape[:2]
    full_cam = DistillCamera(out_hw=cfg.full_hw)
    t0_np, a0_np = _warp_photo_to_view(
        inputs.fg_rgb, inputs.alpha, full_cam, cfg.bg_rgb
    )
    tf_np, af_np = _warp_photo_to_view(
        inputs.fg_rgb, inputs.alpha, face_cam, cfg.bg_rgb
    )
    specs = [
        _ViewSpec(
            _project_view(
                sub_g,
                focus,
                (src_w, src_h),
                inputs.focal_px,
                full_cam,
                cfg.eps2d,
            ),
            torch.from_numpy(t0_np).to(dev),
            torch.from_numpy(a0_np).to(dev),
            cfg.wt_full,
        ),
        _ViewSpec(
            _project_view(
                sub_g,
                focus,
                (src_w, src_h),
                inputs.focal_px,
                face_cam,
                cfg.eps2d,
            ),
            torch.from_numpy(tf_np).to(dev),
            torch.from_numpy(af_np).to(dev),
            cfg.wt_face,
        ),
    ]
    for yaw, target_o in zip(cfg.orbit_yaws, orbit_targets, strict=True):
        cam = DistillCamera(out_hw=cfg.orbit_hw, yaw_deg=yaw)
        proj = _project_view(
            sub_g, focus, (src_w, src_h), inputs.focal_px, cam, cfg.eps2d
        )
        specs.append(_ViewSpec(proj, target_o, None, cfg.wt_orbit))
    return specs


@torch.no_grad()
def distill_lhmpp_multiview(
    inputs: DistillInput,
    config: DistillConfig | None = None,
) -> tuple[Gaussians3D, int]:
    """Distill crisp ``0°`` photo and clean orbit colors onto LHM++ splats.

    Subdivides front-visible splats ``2x2`` with energy-preserving opacity,
    builds a single-pass sparse transmittance system across the interior-masked
    ``0°`` photo, an auto-framed closeup crop, and untouched orbit views, then
    solves global multi-view colors via Jacobi-preconditioned Conjugate Gradient.

    Args:
        inputs: Aligned metric Gaussians (linear RGB), foreground RGB, matte,
            focal length, budget, and optional compute device.
        config: Optional distillation hyperparameter overrides.

    Returns:
        Tuple of ``(distilled_gaussians_cpu, front_child_count)`` with linear
        RGB colors on CPU.
    """
    cfg = config if config is not None else DistillConfig()
    dev = inputs.device if inputs.device is not None else torch.device("cpu")
    raw_g = _move_gaussians(inputs.gaussians, dev)
    col_raw = _linear_to_srgb_torch(raw_g.colors[0])
    focus_np = _trimmed_metric_median(
        raw_g.mean_vectors[0].detach().cpu().numpy()
    )
    focus = torch.tensor(focus_np, dtype=torch.float32, device=dev)
    src_h, src_w = inputs.fg_rgb.shape[:2]

    p0_raw = _project_view(
        raw_g,
        focus,
        (src_w, src_h),
        inputs.focal_px,
        DistillCamera(out_hw=cfg.full_hw),
        cfg.eps2d,
    )
    face_cam = _compute_auto_face_camera(p0_raw, (src_w, src_h), cfg.face_hw)
    pf_raw = _project_view(
        raw_g, focus, (src_w, src_h), inputs.focal_px, face_cam, cfg.eps2d
    )
    vis = torch.zeros(raw_g.mean_vectors.shape[1], device=dev)
    vis_opts = _TileOpts(False, None, cfg.w_thresh, vis, cfg.chunk_size)
    _rasterize_view(p0_raw, col_raw, cfg, vis_opts)
    _rasterize_view(pf_raw, col_raw, cfg, vis_opts)
    orbit_targets = _render_orbit_targets(raw_g, col_raw, focus, inputs, cfg)

    sub_g, front_count = subdivide_front_energy_preserving(
        raw_g, vis > cfg.vis_threshold, inputs.subject_budget
    )
    col_init = _linear_to_srgb_torch(sub_g.colors[0])
    specs = _prepare_view_specs(
        sub_g, focus, inputs, face_cam, orbit_targets, cfg
    )
    systems = _assemble_sparse_views(specs, col_init, cfg)
    col_final = _solve_cg(systems, col_init, cfg)
    out_g = sub_g._replace(colors=_srgb_to_linear_torch(col_final).unsqueeze(0))
    out_cpu = _move_gaussians(out_g, torch.device("cpu"))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_cpu, front_count


__all__ = [
    "DistillCamera",
    "DistillConfig",
    "DistillInput",
    "distill_lhmpp_multiview",
    "subdivide_front_energy_preserving",
]
