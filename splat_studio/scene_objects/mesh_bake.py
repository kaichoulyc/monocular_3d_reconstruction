"""GPU UV-mapped PNG texture baking from multi-view 3DGS and native photo."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d_mesh import Mesh3D
from splat_studio.scene_objects.gs_render import (
    OrbitCamera,
    build_orbit_cameras,
    render_gaussians_orbit_view,
)

_MIN_DEPTH = 1e-4
_TRI_EPS = -1e-4
_UV_SMALL_BOX = 16
_UV_MED_BOX = 64
_UV_CHUNK_SMALL = 2048
_UV_CHUNK_MED = 256
_Z_CHUNK_SMALL = 4096
_Z_CHUNK_MED = 512


@dataclass(frozen=True)
class UvBakeConfig:
    """Configuration for UV G-buffer rasterization and texture baking."""

    tex_size: int = 2048
    orbit_render_size: int = 384
    gutter_px: int = 16
    photo_mask_erode_px: int = 2
    device: torch.device | None = None


@dataclass(frozen=True)
class PhotoBakeSource:
    """Native full-resolution source photo, soft matte, focal, and occluder."""

    rgb_full: npt.NDArray[np.uint8]
    alpha_full: npt.NDArray[np.float32]
    focal_full_px: float
    occluder_full: npt.NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class UvGBuffer:
    """Rasterized UV atlas validity mask plus valid texel 3D pos/normal."""

    valid_mask: torch.Tensor
    pos_3d: torch.Tensor
    normal_3d: torch.Tensor


@dataclass(frozen=True)
class _Tri2DData:
    p0: torch.Tensor
    p1: torch.Tensor
    p2: torch.Tensor
    area: torch.Tensor
    bx0: torch.Tensor
    by0: torch.Tensor
    bw: torch.Tensor
    bh: torch.Tensor


@dataclass(frozen=True)
class _UvAccum:
    face_id: torch.Tensor
    w0: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    size: int


def _linear_to_srgb_np(lin: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    clamped = np.clip(lin, 0.0, 1.0)
    low = clamped * 12.92
    high = 1.055 * np.power(np.maximum(clamped, 1e-8), 1.0 / 2.4) - 0.055
    return np.asarray(
        np.clip(np.where(clamped <= 0.0031308, low, high), 0.0, 1.0),
        dtype=np.float32,
    )


def _srgb_to_linear_torch(srgb: torch.Tensor) -> torch.Tensor:
    clamped = srgb.clamp(0.0, 1.0)
    low = clamped / 12.92
    high = torch.pow((clamped + 0.055) / 1.055, 2.4)
    return torch.where(clamped <= 0.04045, low, high).clamp(0.0, 1.0)


def _edge_fn(
    ax: torch.Tensor,
    ay: torch.Tensor,
    bx: torch.Tensor,
    by: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
) -> torch.Tensor:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _prepare_tri_2d(
    xy: torch.Tensor,
    faces: torch.Tensor,
    out_hw: tuple[int, int],
) -> _Tri2DData:
    out_h, out_w = out_hw
    p0 = xy[faces[:, 0]]
    p1 = xy[faces[:, 1]]
    p2 = xy[faces[:, 2]]
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    min_x = torch.minimum(torch.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
    max_x = torch.maximum(torch.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])
    min_y = torch.minimum(torch.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
    max_y = torch.maximum(torch.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])
    bx0 = torch.floor(min_x).to(torch.int64).clamp(0, out_w - 1)
    bx1 = torch.ceil(max_x).to(torch.int64).clamp(0, out_w - 1)
    by0 = torch.floor(min_y).to(torch.int64).clamp(0, out_h - 1)
    by1 = torch.ceil(max_y).to(torch.int64).clamp(0, out_h - 1)
    valid = (
        (area.abs() > 1e-6)
        & (max_x >= 0.0)
        & (min_x < float(out_w))
        & (max_y >= 0.0)
        & (min_y < float(out_h))
    )
    bw = torch.where(valid, bx1 - bx0 + 1, torch.zeros_like(bx0))
    bh = torch.where(valid, by1 - by0 + 1, torch.zeros_like(by0))
    return _Tri2DData(p0, p1, p2, area, bx0, by0, bw, bh)


def _write_uv_samples(
    acc: _UvAccum,
    pix_idx: torch.Tensor,
    tri_idx: torch.Tensor,
    bary: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    w0, w1, w2 = bary
    acc.face_id[pix_idx] = tri_idx.to(torch.int32)
    acc.w0[pix_idx] = w0
    acc.w1[pix_idx] = w1
    acc.w2[pix_idx] = w2


def _raster_uv_bucket(
    tri: _Tri2DData,
    tids: torch.Tensor,
    acc: _UvAccum,
    chunk_size: int,
) -> None:
    if tids.numel() == 0:
        return
    device = tri.p0.device
    size = acc.size
    for start in range(0, int(tids.numel()), chunk_size):
        cid = tids[start : start + chunk_size]
        max_w = int(tri.bw[cid].max().item())
        max_h = int(tri.bh[cid].max().item())
        gy, gx = torch.meshgrid(
            torch.arange(max_h, device=device, dtype=torch.int64),
            torch.arange(max_w, device=device, dtype=torch.int64),
            indexing="ij",
        )
        px_i = tri.bx0[cid].unsqueeze(1) + gx.reshape(1, -1)
        py_i = tri.by0[cid].unsqueeze(1) + gy.reshape(1, -1)
        px = px_i.float() + 0.5
        py = py_i.float() + 0.5
        in_box = (px_i < size) & (py_i < size)
        inv_a = 1.0 / tri.area[cid].unsqueeze(1)
        p0, p1, p2 = tri.p0[cid], tri.p1[cid], tri.p2[cid]
        w0 = (
            _edge_fn(p1[:, 0:1], p1[:, 1:2], p2[:, 0:1], p2[:, 1:2], px, py)
            * inv_a
        )
        w1 = (
            _edge_fn(p2[:, 0:1], p2[:, 1:2], p0[:, 0:1], p0[:, 1:2], px, py)
            * inv_a
        )
        w2 = 1.0 - w0 - w1
        inside = in_box & (w0 >= _TRI_EPS) & (w1 >= _TRI_EPS) & (w2 >= _TRI_EPS)
        hit = torch.nonzero(inside, as_tuple=False)
        if hit.numel() == 0:
            continue
        ri, ci = hit[:, 0], hit[:, 1]
        flat = py_i[ri, ci] * size + px_i[ri, ci]
        _write_uv_samples(
            acc, flat, cid[ri], (w0[ri, ci], w1[ri, ci], w2[ri, ci])
        )


def _raster_uv_large_one(tri: _Tri2DData, tid: int, acc: _UvAccum) -> None:
    device = tri.p0.device
    size = acc.size
    x0 = int(tri.bx0[tid].item())
    y0 = int(tri.by0[tid].item())
    w = int(tri.bw[tid].item())
    h = int(tri.bh[tid].item())
    x1 = min(x0 + w, size)
    y1 = min(y0 + h, size)
    gy, gx = torch.meshgrid(
        torch.arange(y0, y1, device=device, dtype=torch.int64),
        torch.arange(x0, x1, device=device, dtype=torch.int64),
        indexing="ij",
    )
    px = gx.float() + 0.5
    py = gy.float() + 0.5
    inv_a = 1.0 / tri.area[tid]
    p0, p1, p2 = tri.p0[tid], tri.p1[tid], tri.p2[tid]
    w0 = _edge_fn(p1[0], p1[1], p2[0], p2[1], px, py) * inv_a
    w1 = _edge_fn(p2[0], p2[1], p0[0], p0[1], px, py) * inv_a
    w2 = 1.0 - w0 - w1
    inside = (w0 >= _TRI_EPS) & (w1 >= _TRI_EPS) & (w2 >= _TRI_EPS)
    if not bool(inside.any().item()):
        return
    flat = (gy[inside] * size + gx[inside]).reshape(-1)
    t_fill = torch.full_like(flat, tid)
    _write_uv_samples(acc, flat, t_fill, (w0[inside], w1[inside], w2[inside]))


def rasterize_uv_gbuffer(
    mesh_cam: Mesh3D,
    tex_size: int,
    device: torch.device,
) -> UvGBuffer:
    """Rasterize 3D positions and unit normals into UV atlas texel centers.

    Uses OpenGL bottom-left UV origin matching ``trimesh`` (``v = 1.0`` maps
    to image row ``0``).
    """
    if mesh_cam.uvs is None or mesh_cam.vertex_normals is None:
        raise ValueError("Mesh3D requires uvs and vertex_normals for baking.")
    verts_t = torch.from_numpy(mesh_cam.vertices).to(device, torch.float32)
    faces_t = torch.from_numpy(mesh_cam.faces).to(device, torch.int64)
    nrms_t = torch.from_numpy(mesh_cam.vertex_normals).to(device, torch.float32)
    uv_np = np.asarray(mesh_cam.uvs, dtype=np.float32)
    uv_px_np = np.stack(
        (uv_np[:, 0] * float(tex_size), (1.0 - uv_np[:, 1]) * float(tex_size)),
        axis=1,
    )
    uv_px = torch.from_numpy(uv_px_np).to(device, torch.float32)
    tri = _prepare_tri_2d(uv_px, faces_t, (tex_size, tex_size))
    n_pix = tex_size * tex_size
    acc = _UvAccum(
        face_id=torch.full((n_pix,), -1, dtype=torch.int32, device=device),
        w0=torch.zeros((n_pix,), dtype=torch.float32, device=device),
        w1=torch.zeros((n_pix,), dtype=torch.float32, device=device),
        w2=torch.zeros((n_pix,), dtype=torch.float32, device=device),
        size=tex_size,
    )
    dim_max = torch.maximum(tri.bw, tri.bh)
    small = torch.nonzero(
        (dim_max > 0) & (dim_max <= _UV_SMALL_BOX), as_tuple=False
    ).squeeze(-1)
    med = torch.nonzero(
        (dim_max > _UV_SMALL_BOX) & (dim_max <= _UV_MED_BOX), as_tuple=False
    ).squeeze(-1)
    large = torch.nonzero(dim_max > _UV_MED_BOX, as_tuple=False).squeeze(-1)
    _raster_uv_bucket(tri, small, acc, _UV_CHUNK_SMALL)
    _raster_uv_bucket(tri, med, acc, _UV_CHUNK_MED)
    for tid in large.tolist():
        _raster_uv_large_one(tri, int(tid), acc)
    valid_flat = acc.face_id >= 0
    if not bool(valid_flat.any().item()):
        empty = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return UvGBuffer(
            valid_mask=torch.zeros(
                (tex_size, tex_size), dtype=torch.bool, device=device
            ),
            pos_3d=empty,
            normal_3d=empty,
        )
    f_sel = faces_t[acc.face_id[valid_flat].long()]
    b0 = acc.w0[valid_flat].unsqueeze(1)
    b1 = acc.w1[valid_flat].unsqueeze(1)
    b2 = acc.w2[valid_flat].unsqueeze(1)
    pos = (
        b0 * verts_t[f_sel[:, 0]]
        + b1 * verts_t[f_sel[:, 1]]
        + b2 * verts_t[f_sel[:, 2]]
    )
    nrm = (
        b0 * nrms_t[f_sel[:, 0]]
        + b1 * nrms_t[f_sel[:, 1]]
        + b2 * nrms_t[f_sel[:, 2]]
    )
    nrm = F.normalize(nrm, dim=-1, eps=1e-6)
    return UvGBuffer(
        valid_mask=valid_flat.reshape(tex_size, tex_size),
        pos_3d=pos,
        normal_3d=nrm,
    )


def _raster_z_bucket(
    tri: _Tri2DData,
    tri_z: torch.Tensor,
    tids: torch.Tensor,
    z_buf: torch.Tensor,
    chunk_size: int,
) -> None:
    if tids.numel() == 0:
        return
    device = tri.p0.device
    out_h, out_w = z_buf.shape
    flat_z = z_buf.reshape(-1)
    for start in range(0, int(tids.numel()), chunk_size):
        cid = tids[start : start + chunk_size]
        max_w = int(tri.bw[cid].max().item())
        max_h = int(tri.bh[cid].max().item())
        gy, gx = torch.meshgrid(
            torch.arange(max_h, device=device, dtype=torch.int64),
            torch.arange(max_w, device=device, dtype=torch.int64),
            indexing="ij",
        )
        px_i = tri.bx0[cid].unsqueeze(1) + gx.reshape(1, -1)
        py_i = tri.by0[cid].unsqueeze(1) + gy.reshape(1, -1)
        px = px_i.float() + 0.5
        py = py_i.float() + 0.5
        in_box = (px_i < out_w) & (py_i < out_h)
        inv_a = 1.0 / tri.area[cid].unsqueeze(1)
        p0, p1, p2 = tri.p0[cid], tri.p1[cid], tri.p2[cid]
        w0 = (
            _edge_fn(p1[:, 0:1], p1[:, 1:2], p2[:, 0:1], p2[:, 1:2], px, py)
            * inv_a
        )
        w1 = (
            _edge_fn(p2[:, 0:1], p2[:, 1:2], p0[:, 0:1], p0[:, 1:2], px, py)
            * inv_a
        )
        w2 = 1.0 - w0 - w1
        inside = in_box & (w0 >= _TRI_EPS) & (w1 >= _TRI_EPS) & (w2 >= _TRI_EPS)
        hit = torch.nonzero(inside, as_tuple=False)
        if hit.numel() == 0:
            continue
        ri, ci = hit[:, 0], hit[:, 1]
        z_vals = (
            w0[ri, ci] * tri_z[cid[ri], 0]
            + w1[ri, ci] * tri_z[cid[ri], 1]
            + w2[ri, ci] * tri_z[cid[ri], 2]
        )
        pix = py_i[ri, ci] * out_w + px_i[ri, ci]
        flat_z.scatter_reduce_(0, pix, z_vals, reduce="amin", include_self=True)


def _raster_z_large_one(
    tri: _Tri2DData,
    tri_z_one: torch.Tensor,
    tid: int,
    z_buf: torch.Tensor,
) -> None:
    device = tri.p0.device
    out_h, out_w = z_buf.shape
    x0 = int(tri.bx0[tid].item())
    y0 = int(tri.by0[tid].item())
    x1 = min(x0 + int(tri.bw[tid].item()), out_w)
    y1 = min(y0 + int(tri.bh[tid].item()), out_h)
    gy, gx = torch.meshgrid(
        torch.arange(y0, y1, device=device, dtype=torch.int64),
        torch.arange(x0, x1, device=device, dtype=torch.int64),
        indexing="ij",
    )
    px = gx.float() + 0.5
    py = gy.float() + 0.5
    inv_a = 1.0 / tri.area[tid]
    p0, p1, p2 = tri.p0[tid], tri.p1[tid], tri.p2[tid]
    w0 = _edge_fn(p1[0], p1[1], p2[0], p2[1], px, py) * inv_a
    w1 = _edge_fn(p2[0], p2[1], p0[0], p0[1], px, py) * inv_a
    w2 = 1.0 - w0 - w1
    inside = (w0 >= _TRI_EPS) & (w1 >= _TRI_EPS) & (w2 >= _TRI_EPS)
    if not bool(inside.any().item()):
        return
    z_vals = (
        w0[inside] * tri_z_one[0]
        + w1[inside] * tri_z_one[1]
        + w2[inside] * tri_z_one[2]
    )
    sub = z_buf[y0:y1, x0:x1]
    sub[inside] = torch.minimum(sub[inside], z_vals)


def rasterize_camera_zbuffer(
    faces_t: torch.Tensor,
    proj_uvz: torch.Tensor,
    out_hw: tuple[int, int],
) -> torch.Tensor:
    """Rasterize per-pixel minimum camera depth ``z`` for triangle occlusion."""
    device = proj_uvz.device
    out_h, out_w = out_hw
    z_buf = torch.full(
        (out_h, out_w), float("inf"), dtype=torch.float32, device=device
    )
    tri_z = proj_uvz[faces_t, 2]
    front_ok = (tri_z > _MIN_DEPTH).all(dim=1)
    if not bool(front_ok.any().item()):
        return z_buf
    f_ok = faces_t[front_ok]
    tz_ok = tri_z[front_ok]
    tri = _prepare_tri_2d(proj_uvz[:, :2], f_ok, out_hw)
    dim_max = torch.maximum(tri.bw, tri.bh)
    small = torch.nonzero(
        (dim_max > 0) & (dim_max <= _UV_SMALL_BOX), as_tuple=False
    ).squeeze(-1)
    med = torch.nonzero(
        (dim_max > _UV_SMALL_BOX) & (dim_max <= _UV_MED_BOX), as_tuple=False
    ).squeeze(-1)
    large = torch.nonzero(dim_max > _UV_MED_BOX, as_tuple=False).squeeze(-1)
    _raster_z_bucket(tri, tz_ok, small, z_buf, _Z_CHUNK_SMALL)
    _raster_z_bucket(tri, tz_ok, med, z_buf, _Z_CHUNK_MED)
    for tid in large.tolist():
        _raster_z_large_one(tri, tz_ok[int(tid)], int(tid), z_buf)
    return z_buf


def _project_points_orbit(pts: torch.Tensor, cam: OrbitCamera) -> torch.Tensor:
    pc = pts @ cam.w2c_rot.T + cam.w2c_trans
    z = pc[:, 2].clamp(min=_MIN_DEPTH)
    half = float(cam.size) * 0.5
    u = cam.focal_px * pc[:, 0] / z + half
    v = cam.focal_px * pc[:, 1] / z + half
    return torch.stack((u, v, pc[:, 2]), dim=1)


def _sample_bilinear_hwc(
    img_hwc: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    height, width = img_hwc.shape[:2]
    uc = u - 0.5
    vc = v - 0.5
    grid_x = (2.0 * uc / max(width - 1, 1)) - 1.0
    grid_y = (2.0 * vc / max(height - 1, 1)) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, -1, 2)
    nchw = img_hwc.permute(2, 0, 1).unsqueeze(0)
    sampled = F.grid_sample(
        nchw, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.squeeze(0).squeeze(1).T


def _sample_nearest_2d(
    arr_hw: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    height, width = arr_hw.shape
    ui = torch.floor(u).to(torch.int64).clamp(0, width - 1)
    vi = torch.floor(v).to(torch.int64).clamp(0, height - 1)
    return arr_hw[vi, ui]


def _accumulate_orbit_view(
    gbuf: UvGBuffer,
    cam: OrbitCamera,
    view_rgb: torch.Tensor,
    view_alpha: torch.Tensor,
    z_buf: torch.Tensor,
    tol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    uvz = _project_points_orbit(gbuf.pos_3d, cam)
    u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
    sz = float(cam.size)
    in_b = (z > _MIN_DEPTH) & (u >= 0.0) & (u < sz) & (v >= 0.0) & (v < sz)
    z_front = _sample_nearest_2d(z_buf, u, v)
    vis = in_b & (z <= z_front + tol)
    cam_pos = -(cam.w2c_rot.T @ cam.w2c_trans)
    vdir = F.normalize(cam_pos.unsqueeze(0) - gbuf.pos_3d, dim=-1, eps=1e-6)
    cos_t = (gbuf.normal_3d * vdir).sum(dim=-1).abs()
    a_s = _sample_bilinear_hwc(view_alpha.unsqueeze(-1), u, v).squeeze(-1)
    ok = vis & (cos_t > 0.15) & (a_s > 0.5)
    weight = torch.where(ok, (cos_t.clamp(min=0.0) ** 2) * a_s, 0.0)
    rgb_s = _sample_bilinear_hwc(view_rgb, u, v)
    return rgb_s * weight.unsqueeze(1), weight


def _fallback_gs_knn(
    pos_miss: torch.Tensor, aligned_gs: Gaussians3D
) -> torch.Tensor:
    device = pos_miss.device
    gs_pts = (
        aligned_gs.mean_vectors[0].detach().cpu().numpy().astype(np.float32)
    )
    gs_col = aligned_gs.colors[0].detach().cpu().numpy().astype(np.float32)
    gs_op = (
        aligned_gs.opacities[0]
        .reshape(-1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    if gs_pts.shape[0] == 0 or pos_miss.shape[0] == 0:
        return torch.full(
            (pos_miss.shape[0], 3), 0.25, dtype=torch.float32, device=device
        )
    k = min(8, int(gs_pts.shape[0]))
    tree = cKDTree(gs_pts)
    dists, idx = tree.query(pos_miss.detach().cpu().numpy(), k=k)
    if k == 1:
        return torch.from_numpy(np.clip(gs_col[idx], 0.0, 1.0)).to(device)
    weights = np.maximum(gs_op[idx], 0.01) / np.maximum(dists, 1e-4)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    blended = np.sum(gs_col[idx] * weights[..., None], axis=1).astype(
        np.float32
    )
    return torch.from_numpy(np.clip(blended, 0.0, 1.0)).to(device)


def _mesh_sphere(
    verts: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], float]:
    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    center = (0.5 * (v_min + v_max)).astype(np.float32)
    radius = max(float(np.linalg.norm(v_max - v_min)) * 0.5, 1e-3)
    return center, radius


def bake_multiview_gs_to_uv(
    gbuf: UvGBuffer,
    mesh_cam: Mesh3D,
    aligned_gs: Gaussians3D,
    cfg: UvBakeConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake 20 orbital 3DGS renders onto valid UV texels with kNN fallback."""
    device = gbuf.pos_3d.device
    n_val = int(gbuf.pos_3d.shape[0])
    if n_val == 0:
        return (
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.bool, device=device),
        )
    center, radius = _mesh_sphere(mesh_cam.vertices)
    cams = build_orbit_cameras(
        center, radius, size=cfg.orbit_render_size, device=device
    )
    verts_t = torch.from_numpy(mesh_cam.vertices).to(device, torch.float32)
    faces_t = torch.from_numpy(mesh_cam.faces).to(device, torch.int64)
    col_acc = torch.zeros((n_val, 3), dtype=torch.float32, device=device)
    w_acc = torch.zeros((n_val,), dtype=torch.float32, device=device)
    tol = 0.02 * radius
    for cam in cams:
        rendered = render_gaussians_orbit_view(aligned_gs, cam)
        v_uvz = _project_points_orbit(verts_t, cam)
        z_buf = rasterize_camera_zbuffer(faces_t, v_uvz, (cam.size, cam.size))
        c_v, w_v = _accumulate_orbit_view(
            gbuf, cam, rendered.rgb_lin, rendered.alpha, z_buf, tol
        )
        col_acc = col_acc + c_v
        w_acc = w_acc + w_v
    hit = w_acc > 1e-4
    gs_lin = col_acc / w_acc.unsqueeze(1).clamp(min=1e-4)
    if not bool(hit.any().item()):
        gs_lin = _fallback_gs_knn(gbuf.pos_3d, aligned_gs)
    return gs_lin.clamp(0.0, 1.0), hit


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / max(edge1 - edge0, 1e-6)).clamp(0.0, 1.0)
    out: torch.Tensor = t * t * (3.0 - 2.0 * t)
    return out


def _crop_native_mask(
    photo_src: PhotoBakeSource,
    bounds: tuple[int, int, int, int],
    erode_px: int,
) -> npt.NDArray[np.bool_]:
    y0, y1, x0, x1 = bounds
    sil = np.asarray(photo_src.alpha_full[y0:y1, x0:x1] >= 0.5, dtype=np.uint8)
    if erode_px > 0:
        k = 2 * erode_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        sil = np.asarray(cv2.erode(sil, kernel, iterations=1), dtype=np.uint8)
    mask = sil > 0
    if photo_src.occluder_full is not None:
        mask = mask & ~np.asarray(
            photo_src.occluder_full[y0:y1, x0:x1], dtype=np.bool_
        )
    return mask


def project_native_photo_to_uv(
    gbuf: UvGBuffer,
    mesh_cam: Mesh3D,
    photo_src: PhotoBakeSource,
    cfg: UvBakeConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project unscaled native source photo onto unoccluded front UV texels."""
    device = gbuf.pos_3d.device
    n_val = int(gbuf.pos_3d.shape[0])
    if n_val == 0:
        return (
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
        )
    fh, fw = photo_src.rgb_full.shape[:2]
    f_px = float(photo_src.focal_full_px)
    verts_t = torch.from_numpy(mesh_cam.vertices).to(device, torch.float32)
    faces_t = torch.from_numpy(mesh_cam.faces).to(device, torch.int64)
    vz = verts_t[:, 2].clamp(min=_MIN_DEPTH)
    vu = f_px * verts_t[:, 0] / vz + fw * 0.5
    vv = f_px * verts_t[:, 1] / vz + fh * 0.5
    x0 = max(0, math.floor(float(vu.min().item())) - 8)
    x1 = min(fw, math.ceil(float(vu.max().item())) + 8)
    y0 = max(0, math.floor(float(vv.min().item())) - 8)
    y1 = min(fh, math.ceil(float(vv.max().item())) + 8)
    if x1 <= x0 or y1 <= y0:
        return (
            torch.zeros((n_val, 3), dtype=torch.float32, device=device),
            torch.zeros((n_val,), dtype=torch.float32, device=device),
        )
    crop_hw = (y1 - y0, x1 - x0)
    proj_v = torch.stack((vu - float(x0), vv - float(y0), verts_t[:, 2]), dim=1)
    z_buf = rasterize_camera_zbuffer(faces_t, proj_v, crop_hw)
    erode_sc = max(
        1 if cfg.photo_mask_erode_px > 0 else 0,
        round(cfg.photo_mask_erode_px * max(fh, fw) / 2560.0),
    )
    mask_np = _crop_native_mask(photo_src, (y0, y1, x0, x1), erode_sc)
    mask_t = torch.from_numpy(mask_np).to(device)
    rgb_crop = (
        torch.from_numpy(
            np.ascontiguousarray(photo_src.rgb_full[y0:y1, x0:x1]).copy()
        ).to(device=device, dtype=torch.float32)
        / 255.0
    )
    rgb_lin_crop = _srgb_to_linear_torch(rgb_crop)
    pz = gbuf.pos_3d[:, 2].clamp(min=_MIN_DEPTH)
    pu = f_px * gbuf.pos_3d[:, 0] / pz + fw * 0.5 - float(x0)
    pv = f_px * gbuf.pos_3d[:, 1] / pz + fh * 0.5 - float(y0)
    in_b = (
        (gbuf.pos_3d[:, 2] > _MIN_DEPTH)
        & (pu >= 0.0)
        & (pu < float(crop_hw[1]))
        & (pv >= 0.0)
        & (pv < float(crop_hw[0]))
    )
    z_front = _sample_nearest_2d(z_buf, pu, pv)
    m_hit = _sample_nearest_2d(mask_t, pu, pv)
    span = max(
        0.05,
        float(torch.quantile(vz, 0.95) - torch.quantile(vz, 0.05)),
    )
    tol = max(0.03, 0.025 * span)
    dz = gbuf.pos_3d[:, 2] - z_front
    w_depth = (1.0 - (dz - 0.25 * tol) / max(tol, 1e-4)).clamp(0.0, 1.0)
    vdir = F.normalize(-gbuf.pos_3d, dim=-1, eps=1e-6)
    w_nrm = _smoothstep(0.12, 0.42, (gbuf.normal_3d * vdir).sum(dim=-1).abs())
    w_photo = torch.where(in_b & m_hit, w_depth * w_nrm, 0.0)
    photo_lin = _sample_bilinear_hwc(rgb_lin_crop, pu, pv)
    return photo_lin.clamp(0.0, 1.0), w_photo


def match_exposure_and_blend(
    gs_lin: torch.Tensor,
    photo_lin: torch.Tensor,
    w_photo: torch.Tensor,
) -> torch.Tensor:
    """Match 3DGS median linear RGB to front photo and blend smoothly."""
    hi = w_photo > 0.65
    gs_adj = gs_lin
    if int(hi.sum().item()) >= 64:
        med_p = torch.median(photo_lin[hi], dim=0).values
        med_g = torch.median(gs_lin[hi], dim=0).values
        if bool((med_p > 0.02).all()) and bool((med_g > 0.02).all()):
            ratio = (med_p / med_g.clamp(min=1e-4)).clamp(0.6, 1.6)
            gs_adj = (gs_lin * ratio.unsqueeze(0)).clamp(0.0, 1.0)
    w = w_photo.unsqueeze(1)
    blended: torch.Tensor = (gs_adj * (1.0 - w) + photo_lin * w).clamp(0.0, 1.0)
    return blended


def dilate_uv_gutters(
    albedo_srgb: npt.NDArray[np.uint8],
    valid_mask_np: npt.NDArray[np.bool_],
    gutter_px: int = 16,
) -> npt.NDArray[np.uint8]:
    """Bleed nearest valid UV texel colors into empty atlas gutters."""
    del gutter_px
    if not np.any(valid_mask_np) or np.all(valid_mask_np):
        return albedo_srgb
    _, indices = distance_transform_edt(
        ~valid_mask_np, return_distances=True, return_indices=True
    )
    filled = albedo_srgb[indices[0], indices[1]]
    return np.asarray(filled, dtype=np.uint8)


@torch.inference_mode()
def bake_uv_albedo_png(
    mesh_cam: Mesh3D,
    aligned_gs: Gaussians3D,
    photo_src: PhotoBakeSource,
    cfg: UvBakeConfig,
) -> npt.NDArray[np.uint8]:
    """Bake a lossless ``(tex_size, tex_size, 3)`` sRGB PNG albedo atlas."""
    device = cfg.device or (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    gbuf = rasterize_uv_gbuffer(mesh_cam, cfg.tex_size, device)
    out = np.zeros((cfg.tex_size, cfg.tex_size, 3), dtype=np.uint8)
    if gbuf.pos_3d.shape[0] == 0:
        return out
    gs_lin, gs_hit = bake_multiview_gs_to_uv(gbuf, mesh_cam, aligned_gs, cfg)
    photo_lin, w_photo = project_native_photo_to_uv(
        gbuf, mesh_cam, photo_src, cfg
    )
    blended_lin = match_exposure_and_blend(gs_lin, photo_lin, w_photo)
    srgb_f = _linear_to_srgb_np(blended_lin.detach().cpu().numpy())
    srgb_u8 = np.asarray(np.rint(srgb_f * 255.0), dtype=np.uint8)
    valid_np = gbuf.valid_mask.detach().cpu().numpy()
    baked_ok = (gs_hit | (w_photo > 0.1)).detach().cpu().numpy()
    if np.any(baked_ok):
        fill_mask = valid_np.copy()
        fill_mask[valid_np] = baked_ok
        out[fill_mask] = srgb_u8[baked_ok]
    else:
        fill_mask = valid_np
        out[valid_np] = srgb_u8
    return dilate_uv_gutters(out, fill_mask, gutter_px=cfg.gutter_px)


__all__ = [
    "PhotoBakeSource",
    "UvBakeConfig",
    "UvGBuffer",
    "bake_multiview_gs_to_uv",
    "bake_uv_albedo_png",
    "dilate_uv_gutters",
    "match_exposure_and_blend",
    "project_native_photo_to_uv",
    "rasterize_camera_zbuffer",
    "rasterize_uv_gbuffer",
]
