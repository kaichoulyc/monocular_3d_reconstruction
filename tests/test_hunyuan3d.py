"""Unit tests for pure-PyTorch Hunyuan3D shape, raster, and paint modules."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from splat_studio.layered.hunyuan3d import (
    _all_present,
    _build_paths,
    hunyuan3d_status,
    resolve_hunyuan3d_checkpoints,
)
from splat_studio.layered.hunyuan3d_raster import (
    canonicalize_mesh_for_paint,
    default_paint_cameras,
    paint_camera_index,
    project_points_visibility,
    rasterize_mesh_buffers,
)
from splat_studio.layered.hunyuan3d_shape import (
    HunYuanDiTPlain,
    HunyuanShapeConfig,
    HunyuanShapeMesh,
    ShapeDecoderVAE,
    compute_vertex_normals,
    prepare_shape_image,
)


def _make_octahedron_mesh() -> HunyuanShapeMesh:
    verts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    normals = compute_vertex_normals(verts, faces)
    return HunyuanShapeMesh(verts, faces, normals)


def test_hunyuan3d_checkpoint_resolution_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPLAT_HUNYUAN3D_DIR override and missing-file reporting."""
    monkeypatch.setenv("SPLAT_HUNYUAN3D_DIR", str(tmp_path))
    with patch("torch.cuda.is_available", return_value=False):
        ok, msg = hunyuan3d_status()
    assert ok is False
    assert "CUDA" in msg

    with patch("torch.cuda.is_available", return_value=True):
        ok_miss, msg_miss = hunyuan3d_status()
    assert ok_miss is False
    assert "missing" in msg_miss.lower()

    with pytest.raises(FileNotFoundError):
        resolve_hunyuan3d_checkpoints(allow_download=False)

    ckpts = _build_paths(tmp_path)
    for req in (
        ckpts.shape_ckpt,
        ckpts.paint.unet_config,
        ckpts.paint.unet_weights,
        ckpts.paint.vae_config,
        ckpts.paint.vae_weights,
        ckpts.paint.scheduler_config,
    ):
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_bytes(b"ok")
    assert _all_present(ckpts) is True
    with patch("torch.cuda.is_available", return_value=True):
        ok_ready, _ = hunyuan3d_status()
    assert ok_ready is True


def test_prepare_shape_image_shape_and_range() -> None:
    """Verify centered DINOv2 preprocessing produces finite [1, 3, 518, 518]."""
    rgb = np.full((120, 80, 3), 200, dtype=np.uint8)
    mask = np.zeros((120, 80), dtype=np.uint8)
    mask[20:100, 15:65] = 255
    t = prepare_shape_image(rgb, mask)
    assert t.shape == (1, 3, 518, 518)
    assert torch.isfinite(t).all()


def test_tiny_shape_dit_and_vae_forward() -> None:
    """Verify tiny HunYuanDiTPlain and ShapeDecoderVAE forward shapes."""
    cfg = HunyuanShapeConfig(
        num_latents=8,
        in_channels=8,
        hidden_size=32,
        context_dim=16,
        depth=3,
        num_heads=4,
        num_moe_layers=1,
        num_experts=2,
        moe_top_k=1,
        vae_width=32,
        vae_heads=4,
        vae_decoder_layers=2,
        vae_num_freqs=2,
    )
    dit = HunYuanDiTPlain(cfg).eval()
    x = torch.randn(2, 8, 8)
    t = torch.tensor([0.2, 0.8])
    cond = torch.randn(2, 5, 16)
    with torch.no_grad():
        vel = dit(x, t, cond)
    assert vel.shape == (2, 8, 8)
    assert torch.isfinite(vel).all()

    vae = ShapeDecoderVAE(cfg).eval()
    with torch.no_grad():
        dec = vae.decode_latents(x[:1])
        queries = torch.randn(20, 3)
        sdf = vae.query_sdf(queries, dec, chunk_size=8)
    assert sdf.shape == (20,)
    assert torch.isfinite(sdf).all()


def test_paint_cameras_and_rasterizer_visibility() -> None:
    """Verify canonical camera indices, raster buffers, and Z occlusion."""
    cams = default_paint_cameras(resolution=64)
    assert len(cams) == 6
    assert paint_camera_index(0, 0) == 21
    assert paint_camera_index(0, 90) == 43
    assert paint_camera_index(180, -90) == 37

    cano = canonicalize_mesh_for_paint(_make_octahedron_mesh())
    buf = rasterize_mesh_buffers(cano, cams[0])
    assert buf.depth.shape == (64, 64)
    assert buf.normal_rgb.shape == (64, 64, 3)
    assert buf.position_rgb.shape == (64, 64, 3)
    assert int(np.count_nonzero(buf.valid_mask)) > 100

    # Octahedron normalized with scale_factor=1.15 extends to y = ±0.575.
    front_pt = np.array([[0.0, 0.575, 0.0]], dtype=np.float32)
    back_pt = np.array([[0.0, -0.575, 0.0]], dtype=np.float32)
    front_n = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    back_n = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)
    _, _, vis_f, wt_f = project_points_visibility(
        front_pt, front_n, buf.depth, cams[0]
    )
    _, _, vis_b, wt_b = project_points_visibility(
        back_pt, back_n, buf.depth, cams[0]
    )
    assert bool(vis_f[0]) is True and float(wt_f[0]) > 0.5
    assert bool(vis_b[0]) is False and float(wt_b[0]) == 0.0


def test_outward_normals_handle_inward_and_outward_winding() -> None:
    """Verify outward_normals always point away from centroid."""
    mesh = _make_octahedron_mesh()
    inv_faces = np.ascontiguousarray(mesh.faces[:, ::-1], dtype=np.int32)
    inv_mesh = HunyuanShapeMesh(
        mesh.vertices,
        inv_faces,
        compute_vertex_normals(mesh.vertices, inv_faces),
    )
    for m in (mesh, inv_mesh):
        cano = canonicalize_mesh_for_paint(m)
        dots = np.sum(cano.vertices * cano.outward_normals, axis=1)
        assert float(dots.min()) > 0.0
