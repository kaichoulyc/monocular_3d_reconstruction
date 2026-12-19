"""Pure-PyTorch/NumPy orthographic mesh rasterizer for Hunyuan3D-Paint."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.hunyuan3d_shape import HunyuanShapeMesh

DEFAULT_PAINT_AZIMS: tuple[int, ...] = (0, 90, 180, 270, 0, 180)
DEFAULT_PAINT_ELEVS: tuple[int, ...] = (0, 0, 0, 0, 90, -90)
DEFAULT_PAINT_WEIGHTS: tuple[float, ...] = (1.0, 0.4, 0.8, 0.4, 0.15, 0.15)
_ELEV_DIV = {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}
_ELEV_OFF = {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}
_SCALE_FACTOR = 1.15
_ORTHO_SCALE = 1.2
_CAMERA_DIST = 1.45


@dataclass(frozen=True)
class PaintCamera:
    """Canonical Hunyuan3D-Paint-v2-0 orthographic camera view."""

    azimuth_deg: float
    elevation_deg: float
    distance: float = _CAMERA_DIST
    ortho_scale: float = _ORTHO_SCALE
    resolution: int = 512
    camera_index: int = 0


@dataclass(frozen=True)
class RasterBuffers:
    """Rasterized depth, canonical normal, position, and visibility maps."""

    depth: npt.NDArray[np.float32]
    normal_rgb: npt.NDArray[np.uint8]
    position_rgb: npt.NDArray[np.uint8]
    valid_mask: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class CanonicalPaintMesh:
    """Mesh transformed into Hunyuan3D-Paint canonical frame."""

    vertices: npt.NDArray[np.float32]
    faces: npt.NDArray[np.int32]
    vertex_normals: npt.NDArray[np.float32]
    outward_normals: npt.NDArray[np.float32]
    center: npt.NDArray[np.float32]
    norm_scale: float
    scale_factor: float = _SCALE_FACTOR


def paint_camera_index(azimuth_deg: int, elevation_deg: int) -> int:
    """Compute upstream discrete camera embedding index for Paint-v2-0."""
    return (((azimuth_deg // 30) + 9) % 12) // _ELEV_DIV[
        elevation_deg
    ] + _ELEV_OFF[elevation_deg]


def default_paint_cameras(resolution: int = 512) -> tuple[PaintCamera, ...]:
    """Return the 6 canonical Hunyuan3D-Paint-v2-0 camera views."""
    cams: list[PaintCamera] = []
    for azim, elev in zip(
        DEFAULT_PAINT_AZIMS, DEFAULT_PAINT_ELEVS, strict=True
    ):
        cams.append(
            PaintCamera(
                azimuth_deg=float(azim),
                elevation_deg=float(elev),
                resolution=resolution,
                camera_index=paint_camera_index(azim, elev),
            )
        )
    return tuple(cams)


def _mean_vertex_normals(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.float32]:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_norm > 1e-8, fn / np.maximum(fn_norm, 1e-8), 0.0)
    acc = np.zeros_like(verts, dtype=np.float32)
    np.add.at(acc, faces[:, 0], fn_unit)
    np.add.at(acc, faces[:, 1], fn_unit)
    np.add.at(acc, faces[:, 2], fn_unit)
    an = np.linalg.norm(acc, axis=1, keepdims=True)
    fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.where(an > 1e-8, acc / np.maximum(an, 1e-8), fallback)


def _orient_outward_normals(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    normals: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Flip vertex normals outward when signed mesh volume is negative."""
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    return (-normals if vol < 0.0 else normals).astype(np.float32)


def canonicalize_mesh_for_paint(
    mesh: HunyuanShapeMesh, scale_factor: float = _SCALE_FACTOR
) -> CanonicalPaintMesh:
    """Apply upstream ``MeshRender.set_mesh`` axis swap and normalization."""
    v = np.asarray(mesh.vertices, dtype=np.float32).copy()
    v[:, [0, 1]] = -v[:, [0, 1]]
    v[:, [1, 2]] = v[:, [2, 1]]
    v_min, v_max = v.min(axis=0), v.max(axis=0)
    center = (0.5 * (v_min + v_max)).astype(np.float32)
    diam = float(np.linalg.norm(v - center, axis=1).max() * 2.0)
    norm_scale = scale_factor / max(diam, 1e-6)
    v_norm = ((v - center) * norm_scale).astype(np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    v_nrm = _mean_vertex_normals(v_norm, faces)
    v_out = _orient_outward_normals(v_norm, faces, v_nrm)
    return CanonicalPaintMesh(
        vertices=v_norm,
        faces=faces,
        vertex_normals=v_nrm,
        outward_normals=v_out,
        center=center,
        norm_scale=norm_scale,
        scale_factor=scale_factor,
    )


def get_paint_view_matrix(cam: PaintCamera) -> npt.NDArray[np.float32]:
    """Compute exact upstream ``get_mv_matrix`` world-to-camera 4x4 matrix."""
    elev_r = math.radians(-cam.elevation_deg)
    azim_r = math.radians(cam.azimuth_deg + 90.0)
    pos = np.array(
        [
            cam.distance * math.cos(elev_r) * math.cos(azim_r),
            cam.distance * math.cos(elev_r) * math.sin(azim_r),
            cam.distance * math.sin(elev_r),
        ],
        dtype=np.float64,
    )
    lookat = -pos / max(float(np.linalg.norm(pos)), 1e-12)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(lookat, up_ref)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, lookat)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    rot_c2w = np.stack([right, up, -lookat], axis=-1)
    rot_w2c = rot_c2w.T
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rot_w2c
    w2c[:3, 3] = -(rot_w2c @ pos)
    return w2c.astype(np.float32)


def _project_ortho(
    pts_cano: npt.NDArray[np.float32], cam: PaintCamera
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Project canonical 3D points to Paint pixel coords and camera depth."""
    w2c = get_paint_view_matrix(cam)
    p_cam = pts_cano @ w2c[:3, :3].T + w2c[:3, 3]
    half = 0.5 * cam.ortho_scale
    res_m1 = float(cam.resolution - 1)
    px = (p_cam[:, 0] / half * 0.5 + 0.5) * res_m1
    # Upstream custom_rasterizer + elev negation maps +Y_cam to bottom row.
    py = (p_cam[:, 1] / half * 0.5 + 0.5) * res_m1
    # Depth distance away from camera along view ray (positive forward).
    depth = -p_cam[:, 2]
    view_dir = -w2c[2, :3]
    return px, py, depth, view_dir.astype(np.float32)


@dataclass(frozen=True)
class _RasterState:
    depth_buf: npt.NDArray[np.float32]
    face_buf: npt.NDArray[np.int32]
    b0_buf: npt.NDArray[np.float32]
    b1_buf: npt.NDArray[np.float32]
    b2_buf: npt.NDArray[np.float32]


def _empty_raster_state(res: int) -> _RasterState:
    return _RasterState(
        np.full((res, res), np.inf, dtype=np.float32),
        np.full((res, res), -1, dtype=np.int32),
        np.zeros((res, res), dtype=np.float32),
        np.zeros((res, res), dtype=np.float32),
        np.zeros((res, res), dtype=np.float32),
    )


@dataclass(frozen=True)
class _TriSpec:
    box: tuple[int, int, int, int]
    xy: npt.NDArray[np.float32]
    tz: npt.NDArray[np.float32]
    area: float
    fid: int


def _rasterize_tri_batch(
    state: _RasterState,
    tri_xy: npt.NDArray[np.float32],
    tri_z: npt.NDArray[np.float32],
    face_ids: npt.NDArray[np.int32],
    res: int,
) -> None:
    """Rasterize a batch of screen-space triangles into Z/bary buffers."""
    x0, y0 = tri_xy[:, 0, 0], tri_xy[:, 0, 1]
    x1, y1 = tri_xy[:, 1, 0], tri_xy[:, 1, 1]
    x2, y2 = tri_xy[:, 2, 0], tri_xy[:, 2, 1]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    valid_a = np.abs(area) > 1e-6
    x_lo = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)), 0, res - 1)
    x_hi = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)), 0, res - 1)
    y_lo = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)), 0, res - 1)
    y_hi = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)), 0, res - 1)
    for i in np.flatnonzero(valid_a):
        spec = _TriSpec(
            (int(x_lo[i]), int(x_hi[i]), int(y_lo[i]), int(y_hi[i])),
            tri_xy[i],
            tri_z[i],
            float(area[i]),
            int(face_ids[i]),
        )
        _rasterize_one_tri(state, spec)


def _rasterize_one_tri(state: _RasterState, spec: _TriSpec) -> None:
    x0, x1, y0, y1 = spec.box
    if x1 < x0 or y1 < y0:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
    inv_a = 1.0 / spec.area
    xy = spec.xy
    w0 = (
        (xy[1, 0] - xs) * (xy[2, 1] - ys) - (xy[2, 0] - xs) * (xy[1, 1] - ys)
    ) * inv_a
    w1 = (
        (xy[2, 0] - xs) * (xy[0, 1] - ys) - (xy[0, 0] - xs) * (xy[2, 1] - ys)
    ) * inv_a
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
    if not np.any(inside):
        return
    z_sub = w0 * spec.tz[0] + w1 * spec.tz[1] + w2 * spec.tz[2]
    d_view = state.depth_buf[y0 : y1 + 1, x0 : x1 + 1]
    hit = inside & (z_sub < d_view) & (z_sub > 0.05)
    if not np.any(hit):
        return
    d_view[hit] = z_sub[hit]
    state.face_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = spec.fid
    state.b0_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = w0[hit]
    state.b1_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = w1[hit]
    state.b2_buf[y0 : y1 + 1, x0 : x1 + 1][hit] = w2[hit]


def _interp_attr_image(
    state: _RasterState,
    faces: npt.NDArray[np.int32],
    attr: npt.NDArray[np.float32],
    bg_val: float = 1.0,
) -> npt.NDArray[np.uint8]:
    valid = state.face_buf >= 0
    out = np.full((*state.face_buf.shape, 3), bg_val, dtype=np.float32)
    if not np.any(valid):
        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
    fids = state.face_buf[valid]
    tri = faces[fids]
    val = (
        state.b0_buf[valid, None] * attr[tri[:, 0]]
        + state.b1_buf[valid, None] * attr[tri[:, 1]]
        + state.b2_buf[valid, None] * attr[tri[:, 2]]
    )
    out[valid] = np.clip(val, 0.0, 1.0)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


@dataclass(frozen=True)
class _CudaRasterBatch:
    t_xy: torch.Tensor
    t_z: torch.Tensor
    area: torch.Tensor
    x0: torch.Tensor
    y0: torch.Tensor
    bw: torch.Tensor
    bh: torch.Tensor
    res: int


def _rasterize_cuda_fast(
    mesh: CanonicalPaintMesh,
    px: npt.NDArray[np.float32],
    py: npt.NDArray[np.float32],
    depth: npt.NDArray[np.float32],
    res: int,
) -> _RasterState:
    """Fast GPU/vectorized bounding-box Z-buffer using packed int64 min."""
    dev = torch.device("cuda")
    faces_t = torch.from_numpy(mesh.faces).to(dev, torch.long)
    xy_t = torch.stack([torch.from_numpy(px), torch.from_numpy(py)], dim=-1).to(
        dev, torch.float32
    )
    t_xy = xy_t[faces_t]
    t_z = torch.from_numpy(depth).to(dev, torch.float32)[faces_t]
    x0 = t_xy[:, :, 0].min(dim=1).values.floor().clamp(0, res - 1).long()
    x1 = t_xy[:, :, 0].max(dim=1).values.ceil().clamp(0, res - 1).long()
    y0 = t_xy[:, :, 1].min(dim=1).values.floor().clamp(0, res - 1).long()
    y1 = t_xy[:, :, 1].max(dim=1).values.ceil().clamp(0, res - 1).long()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    area = (t_xy[:, 1, 0] - t_xy[:, 0, 0]) * (t_xy[:, 2, 1] - t_xy[:, 0, 1]) - (
        t_xy[:, 2, 0] - t_xy[:, 0, 0]
    ) * (t_xy[:, 1, 1] - t_xy[:, 0, 1])
    f_ok = torch.nonzero(
        (area.abs() > 1e-6) & (t_z.min(dim=1).values > 0.05), as_tuple=False
    ).squeeze(-1)
    max_w = int(bw[f_ok].max().item()) if f_ok.numel() > 0 else 1
    max_h = int(bh[f_ok].max().item()) if f_ok.numel() > 0 else 1
    if max_w > 64 or max_h > 64 or f_ok.numel() == 0:
        state = _empty_raster_state(res)
        tri_xy = np.stack([px, py], axis=-1)[mesh.faces]
        fids = np.arange(len(mesh.faces), dtype=np.int32)
        _rasterize_tri_batch(state, tri_xy, depth[mesh.faces], fids, res)
        return state
    batch = _CudaRasterBatch(t_xy, t_z, area, x0, y0, bw, bh, res)
    return _scatter_min_depth_cuda(batch, f_ok)


def _bary_grid_cuda(
    xy: torch.Tensor, xf: torch.Tensor, yf: torch.Tensor, inv_a: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w0 = (
        (xy[:, 1:2, 0:1] - xf) * (xy[:, 2:3, 1:2] - yf)
        - (xy[:, 2:3, 0:1] - xf) * (xy[:, 1:2, 1:2] - yf)
    ) * inv_a
    w1 = (
        (xy[:, 2:3, 0:1] - xf) * (xy[:, 0:1, 1:2] - yf)
        - (xy[:, 0:1, 0:1] - xf) * (xy[:, 2:3, 1:2] - yf)
    ) * inv_a
    return w0, w1, 1.0 - w0 - w1


def _scatter_chunk_cuda(
    packed: torch.Tensor, batch: _CudaRasterBatch, ids: torch.Tensor
) -> None:
    dev = batch.t_xy.device
    mw, mh = int(batch.bw[ids].max().item()), int(batch.bh[ids].max().item())
    gy, gx = torch.meshgrid(
        torch.arange(mh, device=dev, dtype=torch.long),
        torch.arange(mw, device=dev, dtype=torch.long),
        indexing="ij",
    )
    xs = batch.x0[ids, None, None] + gx[None]
    ys = batch.y0[ids, None, None] + gy[None]
    in_b = (gx[None] < batch.bw[ids, None, None]) & (
        gy[None] < batch.bh[ids, None, None]
    )
    w0, w1, w2 = _bary_grid_cuda(
        batch.t_xy[ids],
        xs.float(),
        ys.float(),
        1.0 / batch.area[ids, None, None],
    )
    hit = in_b & (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
    if not bool(hit.any()):
        return
    z_v = (
        w0 * batch.t_z[ids, 0:1, None]
        + w1 * batch.t_z[ids, 1:2, None]
        + w2 * batch.t_z[ids, 2:3, None]
    )
    hit = hit & (z_v > 0.05)
    f_rep = ids[:, None, None].expand_as(xs)[hit]
    pidx = (ys[hit] * batch.res + xs[hit]).long()
    z_int = (z_v[hit].clamp(0.0, 20.0) * 1e6).long()
    key = (z_int << 22) | (f_rep & ((1 << 22) - 1))
    packed.scatter_reduce_(0, pidx, key, reduce="amin", include_self=True)


def _scatter_min_depth_cuda(
    batch: _CudaRasterBatch, f_ok: torch.Tensor
) -> _RasterState:
    packed = torch.full(
        (batch.res * batch.res,),
        (1 << 62) - 1,
        dtype=torch.int64,
        device=batch.t_xy.device,
    )
    for s in range(0, int(f_ok.numel()), 8192):
        _scatter_chunk_cuda(packed, batch, f_ok[s : s + 8192])
    return _decode_packed_zbuf(packed, batch.t_xy, batch.area, batch.res)


def _decode_packed_zbuf(
    packed: torch.Tensor,
    t_xy: torch.Tensor,
    area: torch.Tensor,
    res: int,
) -> _RasterState:
    empty = packed == ((1 << 62) - 1)
    fids = (
        torch.where(empty, -1, packed & ((1 << 22) - 1)).long().view(res, res)
    )
    z_out = torch.where(
        empty, float("inf"), (packed >> 22).float() * 1e-6
    ).view(res, res)
    b0, b1, b2 = (np.zeros((res, res), dtype=np.float32) for _ in range(3))
    ys, xs = torch.nonzero(~empty.view(res, res), as_tuple=True)
    if ys.numel() > 0:
        fv = fids[ys, xs]
        xy, inv_a = t_xy[fv], 1.0 / area[fv]
        xf, yf = xs.float(), ys.float()
        w0 = (
            (xy[:, 1, 0] - xf) * (xy[:, 2, 1] - yf)
            - (xy[:, 2, 0] - xf) * (xy[:, 1, 1] - yf)
        ) * inv_a
        w1 = (
            (xy[:, 2, 0] - xf) * (xy[:, 0, 1] - yf)
            - (xy[:, 0, 0] - xf) * (xy[:, 2, 1] - yf)
        ) * inv_a
        yn, xn = ys.cpu().numpy(), xs.cpu().numpy()
        b0[yn, xn] = w0.cpu().numpy()
        b1[yn, xn] = w1.cpu().numpy()
        b2[yn, xn] = (1.0 - w0 - w1).cpu().numpy()
    return _RasterState(
        z_out.cpu().numpy().astype(np.float32),
        fids.cpu().numpy().astype(np.int32),
        b0,
        b1,
        b2,
    )


@dataclass(frozen=True)
class _DepthRasterBatch:
    t_xy: torch.Tensor
    t_z: torch.Tensor
    area: torch.Tensor
    x0: torch.Tensor
    y0: torch.Tensor
    bw: torch.Tensor
    bh: torch.Tensor
    size_hw: tuple[int, int]
    z_range: tuple[float, float]


def _scatter_depth_chunk_cuda(
    packed: torch.Tensor, batch: _DepthRasterBatch, ids: torch.Tensor
) -> None:
    dev = batch.t_xy.device
    mw, mh = int(batch.bw[ids].max().item()), int(batch.bh[ids].max().item())
    ox = torch.arange(mw, device=dev, dtype=torch.long)
    oy = torch.arange(mh, device=dev, dtype=torch.long)
    gy, gx = torch.meshgrid(oy, ox, indexing="ij")
    xs = batch.x0[ids, None, None] + gx[None]
    ys = batch.y0[ids, None, None] + gy[None]
    in_b = (gx[None] < batch.bw[ids, None, None]) & (
        gy[None] < batch.bh[ids, None, None]
    )
    xy, inv_a = batch.t_xy[ids], 1.0 / batch.area[ids, None, None]
    xf, yf = xs.float(), ys.float()
    w0 = (
        (xy[:, 1:2, 0:1] - xf) * (xy[:, 2:3, 1:2] - yf)
        - (xy[:, 2:3, 0:1] - xf) * (xy[:, 1:2, 1:2] - yf)
    ) * inv_a
    w1 = (
        (xy[:, 2:3, 0:1] - xf) * (xy[:, 0:1, 1:2] - yf)
        - (xy[:, 0:1, 0:1] - xf) * (xy[:, 2:3, 1:2] - yf)
    ) * inv_a
    w2 = 1.0 - w0 - w1
    hit = in_b & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not bool(hit.any()):
        return
    z_v = (
        w0 * batch.t_z[ids, 0:1, None]
        + w1 * batch.t_z[ids, 1:2, None]
        + w2 * batch.t_z[ids, 2:3, None]
    )
    z_lo, z_span = batch.z_range
    hit = hit & (z_v > 1e-4)
    if not bool(hit.any()):
        return
    pidx = (ys[hit] * batch.size_hw[1] + xs[hit]).long()
    z_norm = ((z_v[hit] - z_lo) / max(z_span, 1e-6)).clamp(0.0, 1.0)
    z_int = (z_norm * float((1 << 40) - 1)).long()
    packed.scatter_reduce_(0, pidx, z_int, reduce="amin", include_self=True)


def _raster_tri_depth_cpu(
    z_buf: npt.NDArray[np.float32],
    xy: npt.NDArray[np.float32],
    tz: npt.NDArray[np.float32],
) -> None:
    gh, gw = z_buf.shape
    area = float(
        (xy[1, 0] - xy[0, 0]) * (xy[2, 1] - xy[0, 1])
        - (xy[2, 0] - xy[0, 0]) * (xy[1, 1] - xy[0, 1])
    )
    if abs(area) <= 1e-6 or float(tz.min()) <= 1e-4:
        return
    x0, x1 = (
        max(0, math.floor(float(xy[:, 0].min()))),
        min(gw - 1, math.ceil(float(xy[:, 0].max()))),
    )
    y0, y1 = (
        max(0, math.floor(float(xy[:, 1].min()))),
        min(gh - 1, math.ceil(float(xy[:, 1].max()))),
    )
    if x1 < x0 or y1 < y0:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
    inv_a = 1.0 / area
    w0 = (
        (xy[1, 0] - xs) * (xy[2, 1] - ys) - (xy[2, 0] - xs) * (xy[1, 1] - ys)
    ) * inv_a
    w1 = (
        (xy[2, 0] - xs) * (xy[0, 1] - ys) - (xy[0, 0] - xs) * (xy[2, 1] - ys)
    ) * inv_a
    w2 = 1.0 - w0 - w1
    z_s = w0 * tz[0] + w1 * tz[1] + w2 * tz[2]
    view = z_buf[y0 : y1 + 1, x0 : x1 + 1]
    hit = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (z_s > 1e-4)
    view[hit] = np.minimum(view[hit], z_s[hit])


def _rasterize_depth_cpu(
    faces: npt.NDArray[np.int32],
    px: npt.NDArray[np.float32],
    py: npt.NDArray[np.float32],
    depth: npt.NDArray[np.float32],
    size_hw: tuple[int, int],
) -> npt.NDArray[np.float32]:
    z_buf = np.full(size_hw, np.inf, dtype=np.float32)
    tri_xy = np.stack([px, py], axis=-1)[faces]
    tri_z = depth[faces]
    for i in range(len(faces)):
        _raster_tri_depth_cpu(z_buf, tri_xy[i], tri_z[i])
    return z_buf


def _prep_depth_batch_cuda(
    faces: npt.NDArray[np.int32],
    px: npt.NDArray[np.float32],
    py: npt.NDArray[np.float32],
    depth: npt.NDArray[np.float32],
    size_hw: tuple[int, int],
) -> tuple[_DepthRasterBatch, torch.Tensor] | None:
    gh, gw = size_hw
    dev = torch.device("cuda")
    faces_t = torch.from_numpy(faces).to(dev, torch.long)
    xy_t = torch.stack([torch.from_numpy(px), torch.from_numpy(py)], dim=-1).to(
        dev, torch.float32
    )
    t_xy = xy_t[faces_t]
    t_z = torch.from_numpy(depth).to(dev, torch.float32)[faces_t]
    x0 = t_xy[:, :, 0].min(dim=1).values.floor().clamp(0, gw - 1).long()
    x1 = t_xy[:, :, 0].max(dim=1).values.ceil().clamp(0, gw - 1).long()
    y0 = t_xy[:, :, 1].min(dim=1).values.floor().clamp(0, gh - 1).long()
    y1 = t_xy[:, :, 1].max(dim=1).values.ceil().clamp(0, gh - 1).long()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    area = (t_xy[:, 1, 0] - t_xy[:, 0, 0]) * (t_xy[:, 2, 1] - t_xy[:, 0, 1]) - (
        t_xy[:, 2, 0] - t_xy[:, 0, 0]
    ) * (t_xy[:, 1, 1] - t_xy[:, 0, 1])
    ok = (
        (area.abs() > 1e-6)
        & (t_z.min(dim=1).values > 1e-4)
        & torch.isfinite(t_z).all(dim=1)
        & torch.isfinite(t_xy).all(dim=(1, 2))
    )
    f_ok = torch.nonzero(ok, as_tuple=False).squeeze(-1)
    if f_ok.numel() == 0:
        return None
    z_lo = float(t_z[f_ok].min().item())
    z_span = max(float(t_z[f_ok].max().item()) - z_lo, 1e-4)
    batch = _DepthRasterBatch(
        t_xy, t_z, area, x0, y0, bw, bh, size_hw, (z_lo, z_span)
    )
    return batch, f_ok


def rasterize_depth_zbuffer(
    faces: npt.NDArray[np.int32],
    px: npt.NDArray[np.float32],
    py: npt.NDArray[np.float32],
    depth: npt.NDArray[np.float32],
    size_hw: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """Rasterize exact perspective triangle depth buffer at ``size_hw``."""
    gh, gw = size_hw
    if len(faces) == 0 or not torch.cuda.is_available():
        return _rasterize_depth_cpu(faces, px, py, depth, size_hw)
    prepped = _prep_depth_batch_cuda(faces, px, py, depth, size_hw)
    if prepped is None:
        return np.full((gh, gw), np.inf, dtype=np.float32)
    batch, f_ok = prepped
    max_b = max(
        int(batch.bw[f_ok].max().item()), int(batch.bh[f_ok].max().item())
    )
    if max_b > 96:
        return _rasterize_depth_cpu(faces, px, py, depth, size_hw)
    sentinel = (1 << 41) - 1
    packed = torch.full(
        (gh * gw,), sentinel, dtype=torch.int64, device=batch.t_xy.device
    )
    for s in range(0, int(f_ok.numel()), 8192):
        _scatter_depth_chunk_cuda(packed, batch, f_ok[s : s + 8192])
    z_lo, z_span = batch.z_range
    z_dec = z_lo + (packed.double() / float((1 << 40) - 1)) * z_span
    z_out = torch.where(packed == sentinel, float("inf"), z_dec.float())
    return np.asarray(z_out.view(gh, gw).cpu().numpy(), dtype=np.float32)


def rasterize_mesh_buffers(
    mesh: CanonicalPaintMesh, cam: PaintCamera
) -> RasterBuffers:
    """Rasterize depth, canonical normal, and position maps for ``cam``."""
    px, py, depth, _ = _project_ortho(mesh.vertices, cam)
    res = cam.resolution
    if torch.cuda.is_available():
        state = _rasterize_cuda_fast(mesh, px, py, depth, res)
    else:
        state = _RasterState(
            np.full((res, res), np.inf, dtype=np.float32),
            np.full((res, res), -1, dtype=np.int32),
            np.zeros((res, res), dtype=np.float32),
            np.zeros((res, res), dtype=np.float32),
            np.zeros((res, res), dtype=np.float32),
        )
        tri_xy = np.stack([px, py], axis=-1)[mesh.faces]
        fids = np.arange(len(mesh.faces), dtype=np.int32)
        _rasterize_tri_batch(state, tri_xy, depth[mesh.faces], fids, res)
    nrm_attr = ((mesh.vertex_normals + 1.0) * 0.5).astype(np.float32)
    pos_attr = (0.5 - mesh.vertices / mesh.scale_factor).astype(np.float32)
    normal_rgb = _interp_attr_image(state, mesh.faces, nrm_attr, bg_val=1.0)
    position_rgb = _interp_attr_image(state, mesh.faces, pos_attr, bg_val=1.0)
    return RasterBuffers(
        depth=state.depth_buf,
        normal_rgb=normal_rgb,
        position_rgb=position_rgb,
        valid_mask=state.face_buf >= 0,
    )


def project_points_visibility(
    pts_cano: npt.NDArray[np.float32],
    normals_cano: npt.NDArray[np.float32],
    depth_buf: npt.NDArray[np.float32],
    cam: PaintCamera,
    eps_z: float = 0.025,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
]:
    """Project canonical points into ``cam`` with Z-buffer occlusion test."""
    px, py, z_pt, view_dir = _project_ortho(pts_cano, cam)
    res = cam.resolution
    ui = np.clip(np.rint(px).astype(np.intp), 0, res - 1)
    vi = np.clip(np.rint(py).astype(np.intp), 0, res - 1)
    in_b = (px >= 0.0) & (px <= res - 1) & (py >= 0.0) & (py <= res - 1)
    z_buf = depth_buf[vi, ui]
    # Outward normals point toward the camera (opposite view_dir).
    cos_v = np.sum(normals_cano * (-view_dir[None, :]), axis=-1)
    visible = (
        in_b & np.isfinite(z_buf) & (z_pt <= z_buf + eps_z) & (cos_v > 0.12)
    )
    weight = np.where(visible, np.maximum(cos_v, 0.0) ** 4, 0.0).astype(
        np.float32
    )
    return px.astype(np.float32), py.astype(np.float32), visible, weight
