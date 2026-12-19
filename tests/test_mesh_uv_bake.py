"""Unit tests for UV-mapped PNG texture baking, cleanup, and GLB export."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from PIL import Image

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d_mesh import Mesh3D
from splat_studio.scene_objects.gs_render import (
    OrbitCamera,
    render_gaussians_orbit_view,
)
from splat_studio.scene_objects.mesh_bake import (
    PhotoBakeSource,
    UvBakeConfig,
    bake_uv_albedo_png,
    dilate_uv_gutters,
    match_exposure_and_blend,
    project_native_photo_to_uv,
    rasterize_uv_gbuffer,
)
from splat_studio.scene_objects.mesh_export import (
    clean_and_decimate_mesh,
    compute_vertex_normals,
    cull_interior_faces,
    export_textured_mesh_glb,
    unwrap_mesh_uvs,
)


def _make_single_gauss(
    xyz: tuple[float, float, float], rgb_lin: tuple[float, float, float]
) -> Gaussians3D:
    return Gaussians3D(
        mean_vectors=torch.tensor([[xyz]], dtype=torch.float32),
        singular_values=torch.tensor(
            [[[0.25, 0.25, 0.25]]], dtype=torch.float32
        ),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32),
        opacities=torch.tensor([[[0.98]]], dtype=torch.float32),
        colors=torch.tensor([[rgb_lin]], dtype=torch.float32),
    )


def _make_front_quad_mesh(z_depth: float = 5.0) -> Mesh3D:
    # Front-facing quad in OpenCV space (normal = [0, 0, -1] toward camera).
    # Top row in OpenCV (-Y) maps to v=1.0 (OpenGL top row = image row 0).
    verts = np.array(
        [
            [-1.0, -1.0, z_depth],
            [1.0, -1.0, z_depth],
            [1.0, 1.0, z_depth],
            [-1.0, 1.0, z_depth],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    uvs = np.array(
        [[0.05, 0.95], [0.95, 0.95], [0.95, 0.05], [0.05, 0.05]],
        dtype=np.float32,
    )
    nrms = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (4, 1))
    return Mesh3D(vertices=verts, faces=faces, uvs=uvs, vertex_normals=nrms)


def test_clean_and_decimate_drops_dust_and_reduces_faces() -> None:
    """Cleanup removes tiny islands, decimates to target, and stays finite."""
    sphere = trimesh.creation.icosphere(subdivisions=3)
    dust = trimesh.creation.icosphere(subdivisions=0)
    dust.vertices = dust.vertices * 0.02 + np.array([3.0, 3.0, 3.0])
    combined: Any = trimesh.util.concatenate([sphere, dust])
    raw = Mesh3D(
        vertices=np.asarray(combined.vertices, dtype=np.float32),
        faces=np.asarray(combined.faces, dtype=np.int32),
    )
    cleaned = clean_and_decimate_mesh(raw, target_faces=300, smooth_iters=2)
    assert cleaned.faces.shape[0] <= 320
    assert np.isfinite(cleaned.vertices).all()
    # Dust island far away at (3, 3, 3) should have been removed.
    assert float(cleaned.vertices.max()) < 2.0


def test_unwrap_mesh_uvs_produces_valid_atlas_coords() -> None:
    """xatlas produces non-empty [0, 1] UVs and unit vertex normals."""
    box = trimesh.creation.box(extents=(1.0, 1.5, 2.0))
    mesh = Mesh3D(
        vertices=np.asarray(box.vertices, dtype=np.float32),
        faces=np.asarray(box.faces, dtype=np.int32),
    )
    unwrapped = unwrap_mesh_uvs(mesh, tex_size=128)
    assert unwrapped.uvs is not None
    assert unwrapped.vertex_normals is not None
    assert unwrapped.uvs.shape == (unwrapped.vertices.shape[0], 2)
    assert float(unwrapped.uvs.min()) >= 0.0
    assert float(unwrapped.uvs.max()) <= 1.0
    n_len = np.linalg.norm(unwrapped.vertex_normals, axis=1)
    assert np.allclose(n_len, 1.0, atol=1e-4)


def test_render_gaussians_orbit_view_recovers_color() -> None:
    """Forward 3DGS renderer returns de-premultiplied linear RGB at center."""
    gs = _make_single_gauss((0.0, 0.0, 3.0), (0.8, 0.2, 0.1))
    cam = OrbitCamera(
        w2c_rot=torch.eye(3, dtype=torch.float32),
        w2c_trans=torch.zeros((3,), dtype=torch.float32),
        focal_px=64.0,
        size=64,
    )
    out = render_gaussians_orbit_view(gs, cam, tile_size=16, chunk_size=16)
    assert out.rgb_lin.shape == (64, 64, 3)
    assert float(out.alpha[32, 32]) > 0.8
    assert np.allclose(out.rgb_lin[32, 32].numpy(), [0.8, 0.2, 0.1], atol=0.03)


def test_uv_bake_top_bottom_orientation_and_occluder() -> None:
    """Native photo projection preserves top-vs-bottom UV rows and occlusion."""
    mesh = _make_front_quad_mesh(z_depth=5.0)
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[:64, :] = [255, 0, 0]  # Top half RED (OpenCV -Y -> UV v near 1.0)
    rgb[64:, :] = [0, 0, 255]  # Bottom half BLUE (OpenCV +Y -> UV v near 0.0)
    alpha = np.ones((128, 128), dtype=np.float32)
    occ = np.zeros((128, 128), dtype=bool)
    occ[20:40, 20:40] = True
    photo = PhotoBakeSource(
        rgb_full=rgb, alpha_full=alpha, focal_full_px=128.0, occluder_full=occ
    )
    device = torch.device("cpu")
    gbuf = rasterize_uv_gbuffer(mesh, tex_size=64, device=device)
    assert int(gbuf.valid_mask.sum().item()) > 2000
    cfg = UvBakeConfig(tex_size=64, photo_mask_erode_px=0, device=device)
    photo_lin, w_photo = project_native_photo_to_uv(gbuf, mesh, photo, cfg)
    valid_np = gbuf.valid_mask.numpy()
    top_img = np.zeros((64, 64, 3), dtype=np.float32)
    w_img = np.zeros((64, 64), dtype=np.float32)
    top_img[valid_np] = photo_lin.numpy()
    w_img[valid_np] = w_photo.numpy()
    # Top row inside quad (y=12, x=32) must be RED; bottom (y=52, x=32) BLUE.
    assert top_img[12, 32, 0] > 0.9 and top_img[12, 32, 2] < 0.05
    assert top_img[52, 32, 2] > 0.9 and top_img[52, 32, 0] < 0.05
    assert w_img[12, 32] > 0.8 and w_img[52, 32] > 0.8


def test_dilate_uv_gutters_eliminates_black_border() -> None:
    """Gutter dilation fills uncovered pixels with nearest valid UV color."""
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    valid = np.zeros((16, 16), dtype=bool)
    img[6:10, 6:10] = [42, 180, 99]
    valid[6:10, 6:10] = True
    filled = dilate_uv_gutters(img, valid, gutter_px=8)
    assert np.all(filled == np.array([42, 180, 99], dtype=np.uint8))


def test_match_exposure_and_blend_aligns_gs_to_photo() -> None:
    """Exposure match scales 3DGS median toward front photo before blending."""
    gs_lin = torch.full((100, 3), 0.2, dtype=torch.float32)
    photo_lin = torch.full((100, 3), 0.3, dtype=torch.float32)
    w_photo = torch.zeros((100,), dtype=torch.float32)
    w_photo[:80] = 1.0
    out = match_exposure_and_blend(gs_lin, photo_lin, w_photo)
    # Back texels (w_photo == 0) should have been scaled ~1.5x to ~0.3.
    assert np.allclose(out[90].numpy(), [0.3, 0.3, 0.3], atol=0.01)


def test_cull_interior_faces_drops_hidden_inner_box() -> None:
    """Interior box hidden inside an opaque outer shell is culled away."""
    outer = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    inner = trimesh.creation.box(extents=(0.5, 0.5, 0.5))
    combined: Any = trimesh.util.concatenate([outer, inner])
    mesh = Mesh3D(
        vertices=np.asarray(combined.vertices, dtype=np.float32),
        faces=np.asarray(combined.faces, dtype=np.int32),
    )
    culled = cull_interior_faces(mesh, device=torch.device("cpu"))
    assert culled.faces.shape[0] == 12
    assert float(np.abs(culled.vertices).min()) >= 0.99


def test_front_anchored_class_aspect_prior_stretches_short_bus() -> None:
    """Short head-on bus stretches backward to ~10m with front Z pinned."""
    from splat_studio.scene_objects.mesh_export import (
        apply_stretch_to_gaussians,
        apply_stretch_to_mesh,
        compute_front_anchored_stretch,
    )

    box = trimesh.creation.box(extents=(2.6, 3.0, 5.0)).subdivide()
    verts = np.asarray(box.vertices, dtype=np.float32) + np.array(
        [0.0, 0.0, 65.0], dtype=np.float32
    )
    mesh = Mesh3D(vertices=verts, faces=np.asarray(box.faces, dtype=np.int32))
    stretch = compute_front_anchored_stretch(mesh.vertices, "bus")
    assert stretch is not None
    stretched = apply_stretch_to_mesh(mesh, stretch)
    new_len = float(
        stretched.vertices[:, 2].max() - stretched.vertices[:, 2].min()
    )
    assert 9.5 <= new_len <= 11.0
    assert abs(float(stretched.vertices[:, 2].min()) - 62.5) < 0.25

    gs = _make_single_gauss((0.0, 0.0, 67.5), (0.2, 0.4, 0.2))
    gs_st = apply_stretch_to_gaussians(gs, stretch)
    assert float(gs_st.mean_vectors[0, 0, 2]) > 70.0
    assert float(gs_st.singular_values[0, 0, 2]) > 0.25

    # Shallow 1.8m head-on wide bus slab stretches cleanly without >10.8m blowup.
    slab = trimesh.creation.box(extents=(3.35, 2.0, 1.8)).subdivide()
    slab_v = np.asarray(slab.vertices, dtype=np.float32) + np.array(
        [0.0, 0.0, 65.0], dtype=np.float32
    )
    slab_mesh = Mesh3D(
        vertices=slab_v, faces=np.asarray(slab.faces, dtype=np.int32)
    )
    slab_st = compute_front_anchored_stretch(slab_mesh.vertices, "bus")
    assert slab_st is not None
    slab_out = apply_stretch_to_mesh(slab_mesh, slab_st)
    slab_len = float(
        slab_out.vertices[:, 2].max() - slab_out.vertices[:, 2].min()
    )
    assert 9.5 <= slab_len <= 10.8


def test_bake_and_export_textured_glb_unlit_and_png(tmp_path: Path) -> None:
    """GLB embeds lossless PNG, TEXCOORD_0, NORMAL, and KHR_materials_unlit."""
    mesh = _make_front_quad_mesh(z_depth=5.0)
    gs = _make_single_gauss((0.0, 0.0, 5.0), (0.3, 0.6, 0.9))
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[:32, :] = [240, 40, 40]
    rgb[32:, :] = [40, 80, 240]
    photo = PhotoBakeSource(
        rgb_full=rgb,
        alpha_full=np.ones((64, 64), dtype=np.float32),
        focal_full_px=64.0,
    )
    cfg = UvBakeConfig(
        tex_size=64,
        orbit_render_size=64,
        photo_mask_erode_px=0,
        device=torch.device("cpu"),
    )
    albedo = bake_uv_albedo_png(mesh, gs, photo, cfg)
    assert albedo.shape == (64, 64, 3)
    assert albedo.dtype == np.uint8
    # Confirm normal computation helper works as expected.
    nrms = compute_vertex_normals(mesh.vertices, mesh.faces)
    textured = Mesh3D(
        vertices=mesh.vertices,
        faces=mesh.faces,
        uvs=mesh.uvs,
        vertex_normals=nrms,
        albedo_png=albedo,
    )
    glb_path = tmp_path / "obj.glb"
    png_path = tmp_path / "obj_albedo.png"
    face_count = export_textured_mesh_glb(
        textured, glb_path, unlit=True, save_png_path=png_path
    )
    assert face_count == 2
    assert glb_path.is_file() and png_path.is_file()
    raw = glb_path.read_bytes()
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    assert "KHR_materials_unlit" in gltf.get("extensionsUsed", [])
    mat_ext = gltf["materials"][0].get("extensions", {})
    assert "KHR_materials_unlit" in mat_ext
    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    assert {"POSITION", "NORMAL", "TEXCOORD_0"}.issubset(attrs.keys())
    assert gltf["images"][0]["mimeType"] == "image/png"
    bin_base = 20 + jlen + 8
    ibv = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    png_bytes = raw[
        bin_base + ibv["byteOffset"] : bin_base
        + ibv["byteOffset"]
        + ibv["byteLength"]
    ]
    embedded = np.asarray(Image.open(io.BytesIO(png_bytes)))
    assert embedded.shape == (64, 64, 3)
    assert np.array_equal(embedded, albedo)
    # Verify glTF exported v flipped correctly: top vertex (y=+1 in glTF Y-up)
    # must have v_gltf near 0.0 (matching PNG top row 0 = RED).
    v_acc = gltf["accessors"][attrs["POSITION"]]
    uv_acc = gltf["accessors"][attrs["TEXCOORD_0"]]
    vbv = gltf["bufferViews"][v_acc["bufferView"]]
    ubv = gltf["bufferViews"][uv_acc["bufferView"]]
    pos_arr = np.frombuffer(
        raw, dtype="<f4", count=12, offset=bin_base + vbv.get("byteOffset", 0)
    ).reshape(4, 3)
    uv_arr = np.frombuffer(
        raw, dtype="<f4", count=8, offset=bin_base + ubv.get("byteOffset", 0)
    ).reshape(4, 2)
    top_idx = int(np.argmax(pos_arr[:, 1]))
    assert uv_arr[top_idx, 1] < 0.1
    assert embedded[6, 32, 0] > 200 and embedded[58, 32, 2] > 200
