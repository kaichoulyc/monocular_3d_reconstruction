"""Forward-only pure-PyTorch tiled 3DGS renderer for UV texture baking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from splat_studio.gaussians import (
    Gaussians3D,
    rotation_matrices_from_quaternions,
)

_MIN_DEPTH = 0.05
_MIN_OPACITY = 0.006
_SIGMA_CUTOFF = 2.8
_MAX_BOX_PX = 64.0
_TRANS_STOP = 0.01
_DEFAULT_EPS2D = 0.15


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


@dataclass(frozen=True)
class OrbitCamera:
    """OpenCV perspective camera looking at a target object.

    Transform is ``p_cam = p_world @ w2c_rot.T + w2c_trans`` where camera axes
    are ``+X`` right, ``+Y`` down, and ``+Z`` forward.
    """

    w2c_rot: torch.Tensor
    w2c_trans: torch.Tensor
    focal_px: float
    size: int


@dataclass(frozen=True)
class RenderedView:
    """De-premultiplied linear RGB render and accumulated opacity matte."""

    rgb_lin: torch.Tensor
    alpha: torch.Tensor


@dataclass(frozen=True)
class _ProjectedSplats:
    u: torch.Tensor
    v: torch.Tensor
    inv_a: torch.Tensor
    inv_b: torch.Tensor
    inv_d: torch.Tensor
    op: torch.Tensor
    col: torch.Tensor
    rad: torch.Tensor


@dataclass(frozen=True)
class _TileRect:
    y0: int
    y1: int
    x0: int
    x1: int


def _look_at_opencv(
    cam_pos: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    focal_px: float,
    size: int,
    device: torch.device,
) -> OrbitCamera:
    fwd = target - cam_pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / r_norm
    down = np.cross(fwd, right)
    down = down / max(float(np.linalg.norm(down)), 1e-8)
    w2c_np = np.stack((right, down, fwd), axis=0).astype(np.float32)
    t_np = (-w2c_np @ cam_pos.astype(np.float32)).astype(np.float32)
    return OrbitCamera(
        w2c_rot=torch.from_numpy(w2c_np).to(device=device),
        w2c_trans=torch.from_numpy(t_np).to(device=device),
        focal_px=float(focal_px),
        size=int(size),
    )


def _orbit_angles(num_ring: int, num_high: int) -> list[tuple[float, float]]:
    angles: list[tuple[float, float]] = []
    for idx in range(num_ring):
        angles.append((360.0 * idx / max(num_ring, 1), 12.0))
    for idx in range(num_high):
        angles.append((360.0 * idx / max(num_high, 1) + 15.0, 42.0))
    angles.append((0.0, -6.0))
    return angles


def build_orbit_cameras(
    center: npt.NDArray[np.float32],
    radius: float,
    *,
    size: int = 384,
    num_ring: int = 10,
    num_high: int = 5,
    device: torch.device | None = None,
) -> list[OrbitCamera]:
    """Build surrounding OpenCV cameras around an object bounding sphere."""
    dev = device or torch.device("cpu")
    target = np.asarray(center, dtype=np.float64)
    dist = max(float(radius), 1e-3) * 2.8
    focal = float(size) * 1.15
    cams: list[OrbitCamera] = []
    for az_deg, el_deg in _orbit_angles(num_ring, num_high):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        direction = np.array(
            [
                math.cos(el) * math.sin(az),
                -math.sin(el),
                -math.cos(el) * math.cos(az),
            ],
            dtype=np.float64,
        )
        cam_pos = target + dist * direction
        cams.append(_look_at_opencv(cam_pos, target, focal, size, dev))
    return cams


def _empty_projected(device: torch.device) -> _ProjectedSplats:
    e1 = torch.empty((0,), dtype=torch.float32, device=device)
    e3 = torch.empty((0, 3), dtype=torch.float32, device=device)
    return _ProjectedSplats(e1, e1, e1, e1, e1, e1, e3, e1)


def _project_splats_for_cam(
    gaussians: Gaussians3D, cam: OrbitCamera, device: torch.device
) -> _ProjectedSplats:
    pos = gaussians.mean_vectors[0].to(device=device, dtype=torch.float32)
    sc = gaussians.singular_values[0].to(device=device, dtype=torch.float32)
    q = gaussians.quaternions[0].to(device=device, dtype=torch.float32)
    op = (
        gaussians.opacities[0]
        .reshape(-1)
        .to(device=device, dtype=torch.float32)
    )
    col = gaussians.colors[0].to(device=device, dtype=torch.float32)
    rot = cam.w2c_rot.to(device=device, dtype=torch.float32)
    trans = cam.w2c_trans.to(device=device, dtype=torch.float32)
    pt = pos @ rot.T + trans
    valid = (pt[:, 2] > _MIN_DEPTH) & (op > _MIN_OPACITY)
    if not bool(valid.any().item()):
        return _empty_projected(device)
    pt_v, sc_v, op_v, col_v = pt[valid], sc[valid], op[valid], col[valid]
    rmat = rot.unsqueeze(0) @ rotation_matrices_from_quaternions(
        F.normalize(q[valid], dim=-1)
    )
    inv_a, inv_b, inv_d, rad = _compute_cov_inverse(
        pt_v, sc_v, rmat, cam.focal_px, _DEFAULT_EPS2D
    )
    half = float(cam.size) * 0.5
    u = pt_v[:, 0] * (cam.focal_px / pt_v[:, 2]) + half
    v = pt_v[:, 1] * (cam.focal_px / pt_v[:, 2]) + half
    in_b = (
        (u + rad >= 0.0)
        & (u - rad < float(cam.size))
        & (v + rad >= 0.0)
        & (v - rad < float(cam.size))
    )
    keep = torch.nonzero(in_b, as_tuple=False).squeeze(-1)
    if keep.numel() == 0:
        return _empty_projected(device)
    sel = keep[torch.argsort(pt_v[keep, 2])]
    return _ProjectedSplats(
        u=u[sel],
        v=v[sel],
        inv_a=inv_a[sel],
        inv_b=inv_b[sel],
        inv_d=inv_d[sel],
        op=op_v[sel],
        col=col_v[sel].clamp(0.0, 1.0),
        rad=rad[sel],
    )


def _rasterize_tile_color(
    proj: _ProjectedSplats,
    sel: torch.Tensor,
    rect: _TileRect,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = proj.u.device
    th, tw = rect.y1 - rect.y0, rect.x1 - rect.x0
    ys = torch.arange(rect.y0, rect.y1, device=device, dtype=torch.float32)
    xs = torch.arange(rect.x0, rect.x1, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys + 0.5, xs + 0.5, indexing="ij")
    px = gx.reshape(-1)
    py = gy.reshape(-1)
    n_pix = px.shape[0]
    trans = torch.ones((n_pix,), dtype=torch.float32, device=device)
    rgb = torch.zeros((n_pix, 3), dtype=torch.float32, device=device)
    n_sel = int(sel.shape[0])
    for start in range(0, n_sel, chunk_size):
        if float(trans.max().item()) < _TRANS_STOP:
            break
        cid = sel[start : start + chunk_size]
        du = px.unsqueeze(0) - proj.u[cid].unsqueeze(1)
        dv = py.unsqueeze(0) - proj.v[cid].unsqueeze(1)
        power = -0.5 * (
            proj.inv_a[cid].unsqueeze(1) * du * du
            + 2.0 * proj.inv_b[cid].unsqueeze(1) * du * dv
            + proj.inv_d[cid].unsqueeze(1) * dv * dv
        )
        alpha = (
            proj.op[cid].unsqueeze(1) * torch.exp(power.clamp(max=0.0))
        ).clamp(max=0.99)
        alpha = torch.where(power >= -3.92, alpha, torch.zeros_like(alpha))
        ones = torch.ones((1, n_pix), dtype=torch.float32, device=device)
        t_seq = torch.cumprod(1.0 - alpha, dim=0)
        t_before = torch.cat((ones, t_seq[:-1]), dim=0)
        w = (alpha * t_before) * trans.unsqueeze(0)
        rgb = rgb + w.T @ proj.col[cid]
        trans = trans * t_seq[-1]
    out_alpha = (1.0 - trans).reshape(th, tw)
    return rgb.reshape(th, tw, 3), out_alpha


@torch.inference_mode()
def render_gaussians_orbit_view(
    gaussians: Gaussians3D,
    cam: OrbitCamera,
    *,
    tile_size: int = 32,
    chunk_size: int = 128,
) -> RenderedView:
    """Render an aligned 3DGS object from an ``OrbitCamera`` view.

    Args:
        gaussians: Metric OpenCV ``Gaussians3D`` with linear RGB colors.
        cam: Target perspective camera parameters.
        tile_size: Screen-space tile edge length in pixels.
        chunk_size: Front-to-back splat chunk size per tile pass.

    Returns:
        ``RenderedView`` with de-premultiplied linear RGB and alpha in
        ``[0, 1]``.
    """
    device = cam.w2c_rot.device
    size = cam.size
    proj = _project_splats_for_cam(gaussians, cam, device)
    rgb_pre = torch.zeros((size, size, 3), dtype=torch.float32, device=device)
    alpha_img = torch.zeros((size, size), dtype=torch.float32, device=device)
    if proj.u.numel() == 0:
        return RenderedView(rgb_lin=rgb_pre, alpha=alpha_img)
    for y0 in range(0, size, tile_size):
        y1 = min(y0 + tile_size, size)
        y_hit = (proj.v + proj.rad >= float(y0)) & (
            proj.v - proj.rad < float(y1)
        )
        if not bool(y_hit.any().item()):
            continue
        for x0 in range(0, size, tile_size):
            x1 = min(x0 + tile_size, size)
            hit = (
                y_hit
                & (proj.u + proj.rad >= float(x0))
                & (proj.u - proj.rad < float(x1))
            )
            sel = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            t_rgb, t_a = _rasterize_tile_color(
                proj, sel, _TileRect(y0, y1, x0, x1), chunk_size
            )
            rgb_pre[y0:y1, x0:x1] = t_rgb
            alpha_img[y0:y1, x0:x1] = t_a
    rgb_lin = (rgb_pre / alpha_img.unsqueeze(-1).clamp(min=1e-4)).clamp(
        0.0, 1.0
    )
    return RenderedView(rgb_lin=rgb_lin, alpha=alpha_img)


__all__ = [
    "OrbitCamera",
    "RenderedView",
    "_look_at_opencv",
    "build_orbit_cameras",
    "render_gaussians_orbit_view",
]
