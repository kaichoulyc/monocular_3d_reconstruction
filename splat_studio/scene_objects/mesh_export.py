"""Mesh cleanup, xatlas UV unwrapping, PNG baking, and unlit GLB export."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fast_simplification
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import torch
import trimesh
import xatlas
from PIL import Image

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.sam3d_mesh import Mesh3D
from splat_studio.layered.subject360_adapt import apply_aniso_se3_points
from splat_studio.scene_objects.gs_render import (
    OrbitCamera,
    _look_at_opencv,
    build_orbit_cameras,
)
from splat_studio.scene_objects.mesh_bake import (
    PhotoBakeSource,
    UvBakeConfig,
    _project_points_orbit,
    bake_uv_albedo_png,
    rasterize_camera_zbuffer,
)

_GLB_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_TAUBIN_LAMBDA = 0.5
_TAUBIN_MU = -0.53


@dataclass(frozen=True)
class MeshExportConfig:
    """Target geometry, UV atlas resolution, and GLB export settings."""

    out_glb_path: Path
    max_faces: int = 50_000
    tex_size: int = 2048
    smooth_iters: int = 4
    save_png_path: Path | None = None
    unlit: bool = True


def transform_mesh_to_opencv(
    mesh_local: Mesh3D, pred: Sam3DPrediction
) -> Mesh3D:
    """Transform canonical SAM 3D mesh into metric OpenCV camera space."""
    if mesh_local.vertices.shape[0] == 0:
        return mesh_local
    flip = np.diag(np.array([-1.0, -1.0, 1.0], dtype=np.float64))
    rot_p3d = np.asarray(pred.rotation, dtype=np.float64).reshape(3, 3)
    trans_p3d = np.asarray(pred.translation, dtype=np.float64).reshape(3)
    scale_cv = np.asarray(pred.scale, dtype=np.float64).reshape(-1)
    rot_cv = flip @ rot_p3d.T
    t_cv = flip @ trans_p3d
    verts = np.asarray(mesh_local.vertices, dtype=np.float64)
    verts_cv = ((verts * scale_cv) @ rot_cv.T) + t_cv
    return Mesh3D(
        vertices=np.asarray(verts_cv, dtype=np.float32),
        faces=mesh_local.faces.copy(),
    )


def align_mesh_with_pose(
    mesh_cam: Mesh3D,
    pose: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
) -> Mesh3D:
    """Apply the shared 9-DoF silhouette pose ``(params, pivot)`` to a mesh."""
    if pose is None or mesh_cam.vertices.shape[0] == 0:
        return mesh_cam
    verts = apply_aniso_se3_points(mesh_cam.vertices, pose[0], pose[1])
    return Mesh3D(vertices=verts, faces=mesh_cam.faces.copy())


def _keep_major_components(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    comps = tm.split(only_watertight=False)
    if len(comps) <= 1:
        return tm
    sizes = [int(c.faces.shape[0]) for c in comps]
    min_keep = max(50, int(0.01 * max(sizes)))
    kept = [c for c, sz in zip(comps, sizes, strict=True) if sz >= min_keep]
    if not kept:
        kept = [comps[int(np.argmax(sizes))]]
    if len(kept) == 1:
        return kept[0]
    concat_fn: Any = trimesh.util.concatenate  # untyped trimesh helper.
    merged: trimesh.Trimesh = concat_fn(kept)
    return merged


def _taubin_smooth(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    iters: int,
) -> npt.NDArray[np.float32]:
    if iters <= 0 or verts.shape[0] == 0 or faces.shape[0] == 0:
        return verts
    n_v = int(verts.shape[0])
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    edges = np.concatenate((e01, e12, e20), axis=0)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    data = np.ones(rows.shape[0], dtype=np.float64)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n_v, n_v)).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1e-8), 0.0)
    norm_adj = sp.diags(inv_deg) @ adj
    pos = np.asarray(verts, dtype=np.float64)
    for _ in range(iters):
        avg = norm_adj @ pos
        pos = pos + _TAUBIN_LAMBDA * (avg - pos)
        avg2 = norm_adj @ pos
        pos = pos + _TAUBIN_MU * (avg2 - pos)
    return np.asarray(pos, dtype=np.float32)


def clean_and_decimate_mesh(
    mesh_local: Mesh3D,
    *,
    target_faces: int = 50_000,
    smooth_iters: int = 4,
) -> Mesh3D:
    """Drop dust islands, decimate, repair pinholes, and Taubin smooth."""
    if mesh_local.vertices.shape[0] == 0 or mesh_local.faces.shape[0] == 0:
        return mesh_local
    tm = trimesh.Trimesh(
        vertices=mesh_local.vertices,
        faces=mesh_local.faces,
        process=True,
    )
    tm = _keep_major_components(tm)
    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.int32)
    if target_faces > 0 and faces.shape[0] > target_faces:
        v_dec, f_dec = fast_simplification.simplify(
            verts, faces, target_count=int(target_faces)
        )
        verts = np.asarray(v_dec, dtype=np.float32)
        faces = np.asarray(f_dec, dtype=np.int32)
    tm_dec = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    repair_fn: Any = trimesh.repair.fill_holes  # untyped trimesh helper.
    repair_fn(tm_dec)
    verts = np.asarray(tm_dec.vertices, dtype=np.float32)
    faces = np.asarray(tm_dec.faces, dtype=np.int32)
    verts = _taubin_smooth(verts, faces, smooth_iters)
    if faces.shape[0] > 0:
        ctr = verts.mean(axis=0)
        fn = np.cross(
            verts[faces[:, 1]] - verts[faces[:, 0]],
            verts[faces[:, 2]] - verts[faces[:, 0]],
        )
        fc = (
            verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]
        ) / 3.0 - ctr
        if float(np.mean(np.sum(fn * fc, axis=1) > 0.0)) < 0.5:
            faces = faces[:, [0, 2, 1]].copy()
    return Mesh3D(vertices=verts, faces=faces)


def _build_cull_cameras(
    center: npt.NDArray[np.float32],
    radius: float,
    size: int,
    device: torch.device,
) -> list[OrbitCamera]:
    cams = build_orbit_cameras(
        center, radius, size=size, num_ring=10, num_high=5, device=device
    )
    target = np.asarray(center, dtype=np.float64)
    dist = max(float(radius), 1e-3) * 2.8
    focal = float(size) * 1.15
    for el_deg in (85.0, -85.0):
        el = math.radians(el_deg)
        direction = np.array(
            [0.0, -math.sin(el), -math.cos(el)], dtype=np.float64
        )
        cams.append(
            _look_at_opencv(
                target + dist * direction, target, focal, size, device
            )
        )
    return cams


def _compact_mesh(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
) -> Mesh3D:
    used_v, inv = np.unique(faces.reshape(-1), return_inverse=True)
    return Mesh3D(
        vertices=np.asarray(verts[used_v], dtype=np.float32),
        faces=np.asarray(inv.reshape(-1, 3), dtype=np.int32),
    )


@torch.inference_mode()
def cull_interior_faces(
    mesh_cam: Mesh3D, device: torch.device | None = None
) -> Mesh3D:
    """Drop hidden interior double-wall faces unseen from 18 exterior views."""
    if mesh_cam.vertices.shape[0] == 0 or mesh_cam.faces.shape[0] == 0:
        return mesh_cam
    dev = device or (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    size = 256
    v_min = mesh_cam.vertices.min(axis=0)
    v_max = mesh_cam.vertices.max(axis=0)
    center = (0.5 * (v_min + v_max)).astype(np.float32)
    radius = max(float(np.linalg.norm(v_max - v_min)) * 0.5, 1e-3)
    cams = _build_cull_cameras(center, radius, size, dev)
    verts_t = torch.from_numpy(mesh_cam.vertices).to(dev, torch.float32)
    faces_t = torch.from_numpy(mesh_cam.faces).to(dev, torch.int64)
    centroids_t = (
        verts_t[faces_t[:, 0]] + verts_t[faces_t[:, 1]] + verts_t[faces_t[:, 2]]
    ) / 3.0
    vis_face = torch.zeros((faces_t.shape[0],), dtype=torch.bool, device=dev)
    tol = 0.035 * radius
    for cam in cams:
        v_uvz = _project_points_orbit(verts_t, cam)
        z_buf = rasterize_camera_zbuffer(faces_t, v_uvz, (size, size))
        c_uvz = _project_points_orbit(centroids_t, cam)
        for pts_uvz, is_vert in ((c_uvz, False), (v_uvz, True)):
            ui = torch.floor(pts_uvz[:, 0]).to(torch.int64).clamp(0, size - 1)
            vi = torch.floor(pts_uvz[:, 1]).to(torch.int64).clamp(0, size - 1)
            in_b = (
                (pts_uvz[:, 2] > 1e-4)
                & (pts_uvz[:, 0] >= 0.0)
                & (pts_uvz[:, 0] < float(size))
                & (pts_uvz[:, 1] >= 0.0)
                & (pts_uvz[:, 1] < float(size))
            )
            hit = in_b & (pts_uvz[:, 2] <= z_buf[vi, ui] + tol)
            if is_vert:
                vis_face |= (
                    hit[faces_t[:, 0]] | hit[faces_t[:, 1]] | hit[faces_t[:, 2]]
                )
            else:
                vis_face |= hit
    keep_np = vis_face.detach().cpu().numpy()
    if int(np.count_nonzero(keep_np)) < max(
        1, int(0.2 * mesh_cam.faces.shape[0])
    ):
        return mesh_cam
    return _compact_mesh(mesh_cam.vertices, mesh_cam.faces[keep_np])


def compute_vertex_normals(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.float32]:
    """Compute area-weighted unit vertex normals for a triangle mesh."""
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        return np.zeros_like(verts)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, vn / np.maximum(norms, 1e-8), 0.0)
    return np.asarray(safe, dtype=np.float32)


def unwrap_mesh_uvs(mesh_cam: Mesh3D, tex_size: int = 2048) -> Mesh3D:
    """Parametrize a mesh with non-overlapping ``xatlas`` UV charts."""
    if mesh_cam.vertices.shape[0] == 0 or mesh_cam.faces.shape[0] == 0:
        return mesh_cam
    atlas: Any = xatlas.Atlas()  # untyped pybind extension.
    verts_f = np.ascontiguousarray(mesh_cam.vertices, dtype=np.float32)
    faces_u = np.ascontiguousarray(mesh_cam.faces, dtype=np.uint32)
    atlas.add_mesh(verts_f, faces_u)
    chart_opts: Any = xatlas.ChartOptions()
    pack_opts: Any = xatlas.PackOptions()
    pack_opts.resolution = int(tex_size)
    pack_opts.padding = 4
    pack_opts.bilinear = True
    pack_opts.blockAlign = True
    atlas.generate(chart_opts, pack_opts)
    vmapping, indices, uvs = atlas[0]
    new_v = np.asarray(verts_f[vmapping], dtype=np.float32)
    new_f = np.asarray(indices, dtype=np.int32)
    new_uv = np.asarray(np.clip(uvs, 0.0, 1.0), dtype=np.float32)
    normals = compute_vertex_normals(new_v, new_f)
    return Mesh3D(
        vertices=new_v,
        faces=new_f,
        uvs=new_uv,
        vertex_normals=normals,
    )


def _pad4(data: bytes, fill: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def _patch_glb_unlit(raw: bytes) -> bytes:
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC:
        raise ValueError("Invalid GLB header magic.")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != _JSON_CHUNK:
        raise ValueError("Missing GLB JSON chunk.")
    json_start = 20
    gltf = json.loads(raw[json_start : json_start + json_len].decode("utf-8"))
    bin_off = json_start + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != _BIN_CHUNK:
        raise ValueError("Missing GLB BIN chunk.")
    bin_bytes = _pad4(raw[bin_off + 8 : bin_off + 8 + bin_len], b"\x00")
    ext_used = gltf.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in ext_used:
        ext_used.append("KHR_materials_unlit")
    for mat in gltf.get("materials", []):
        mat.setdefault("extensions", {})["KHR_materials_unlit"] = {}
    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" "
    )
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", magic, version, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), _JSON_CHUNK)
    b_hdr = struct.pack("<II", len(bin_bytes), _BIN_CHUNK)
    return header + j_hdr + json_bytes + b_hdr + bin_bytes


def export_textured_mesh_glb(
    mesh_cam: Mesh3D,
    out_path: Path,
    *,
    unlit: bool = True,
    save_png_path: Path | None = None,
) -> int:
    """Export UV-mapped ``Mesh3D`` with embedded lossless PNG to ``.glb``."""
    if mesh_cam.uvs is None or mesh_cam.albedo_png is None:
        raise ValueError("Mesh3D requires uvs and albedo_png for GLB export.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Rx(180 deg): OpenCV (x right, y down, z fwd) -> glTF Y-up (-y, -z).
    v_gltf = mesh_cam.vertices.copy()
    v_gltf[:, 1] = -v_gltf[:, 1]
    v_gltf[:, 2] = -v_gltf[:, 2]
    nrm_src = (
        mesh_cam.vertex_normals
        if mesh_cam.vertex_normals is not None
        else compute_vertex_normals(mesh_cam.vertices, mesh_cam.faces)
    )
    n_gltf = nrm_src.copy()
    n_gltf[:, 1] = -n_gltf[:, 1]
    n_gltf[:, 2] = -n_gltf[:, 2]
    pil_img = Image.fromarray(mesh_cam.albedo_png, mode="RGB")
    mat_cls: Any = trimesh.visual.material.PBRMaterial  # untyped trimesh API.
    vis_cls: Any = trimesh.visual.TextureVisuals  # untyped trimesh API.
    visual = vis_cls(
        uv=mesh_cam.uvs,
        material=mat_cls(
            baseColorTexture=pil_img,
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        ),
    )
    tm = trimesh.Trimesh(
        vertices=v_gltf,
        faces=mesh_cam.faces,
        vertex_normals=n_gltf,
        visual=visual,
        process=False,
    )
    raw = tm.export(file_type="glb")
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"Unexpected GLB export type: {type(raw).__name__}")
    glb_bytes = _patch_glb_unlit(bytes(raw)) if unlit else bytes(raw)
    tmp_glb = out_path.with_suffix(".glb.tmp")
    tmp_glb.write_bytes(glb_bytes)
    tmp_glb.replace(out_path)
    if save_png_path is not None:
        save_png_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_png = save_png_path.with_suffix(".png.tmp")
        pil_img.save(tmp_png, format="PNG")
        tmp_png.replace(save_png_path)
    return int(mesh_cam.faces.shape[0])


def bake_and_export_mesh(
    mesh_local: Mesh3D,
    pred: Sam3DPrediction,
    pose: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
    aligned_gs: Gaussians3D,
    ctx: tuple[PhotoBakeSource, MeshExportConfig],
) -> tuple[int, int]:
    """Clean, unwrap, bake lossless PNG texture, and export ``.glb``."""
    photo_src, export_cfg = ctx
    cleaned = clean_and_decimate_mesh(
        mesh_local,
        target_faces=export_cfg.max_faces,
        smooth_iters=export_cfg.smooth_iters,
    )
    mesh_cv = transform_mesh_to_opencv(cleaned, pred)
    mesh_aligned = align_mesh_with_pose(mesh_cv, pose)
    mesh_ext = cull_interior_faces(mesh_aligned)
    mesh_uv = unwrap_mesh_uvs(mesh_ext, tex_size=export_cfg.tex_size)
    if mesh_uv.vertices.shape[0] == 0 or mesh_uv.faces.shape[0] == 0:
        return 0, 0
    bake_cfg = UvBakeConfig(tex_size=export_cfg.tex_size)
    albedo = bake_uv_albedo_png(mesh_uv, aligned_gs, photo_src, bake_cfg)
    textured = Mesh3D(
        vertices=mesh_uv.vertices,
        faces=mesh_uv.faces,
        uvs=mesh_uv.uvs,
        vertex_normals=mesh_uv.vertex_normals,
        albedo_png=albedo,
    )
    faces = export_textured_mesh_glb(
        textured,
        export_cfg.out_glb_path,
        unlit=export_cfg.unlit,
        save_png_path=export_cfg.save_png_path,
    )
    return faces, int(export_cfg.tex_size)


__all__ = [
    "Mesh3D",
    "MeshExportConfig",
    "align_mesh_with_pose",
    "bake_and_export_mesh",
    "clean_and_decimate_mesh",
    "compute_vertex_normals",
    "cull_interior_faces",
    "export_textured_mesh_glb",
    "transform_mesh_to_opencv",
    "unwrap_mesh_uvs",
]
