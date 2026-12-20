"""Unit tests for pure-PyTorch SLatMeshDecoder, FlexiCubes, and GLB export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.sam3d_mesh import (
    Mesh3D,
    MeshDecoderConfig,
    SLatMeshDecoder,
    extract_mesh_from_sparse_features,
)
from splat_studio.layered.sam3d_sparse import SparseTensor
from splat_studio.scene_objects.mesh_export import (
    align_mesh_with_pose,
    transform_mesh_to_opencv,
)
from splat_studio.scene_objects.serve import build_hybrid_app


def _make_sphere_sparse_features(
    res: int = 8, radius: float = 2.4
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = torch.arange(res, dtype=torch.int32)
    xs, ys, zs = torch.meshgrid(grid, grid, grid, indexing="ij")
    xyz = torch.stack((xs, ys, zs), dim=-1).reshape(-1, 3)
    zeros = torch.zeros((xyz.shape[0], 1), dtype=torch.int32)
    coords = torch.cat((zeros, xyz), dim=1)
    offsets = torch.tensor(
        [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ],
        dtype=torch.float32,
    )
    center = float(res) * 0.5
    corners = xyz.float().unsqueeze(1) + offsets.unsqueeze(0)
    sdf = torch.linalg.norm(corners - center, dim=-1) - radius
    feats = torch.zeros((xyz.shape[0], 101), dtype=torch.float32)
    feats[:, 0:8] = sdf
    feats[:, 53:101] = 0.0
    return feats, coords


def test_slat_mesh_decoder_forward_shapes() -> None:
    """Verify tiny SLatMeshDecoder outputs (M*64, 101) features cleanly."""
    cfg = MeshDecoderConfig(
        resolution=4,
        model_channels=32,
        latent_channels=4,
        num_blocks=2,
        num_heads=4,
        mlp_ratio=2.0,
        window_size=4,
    )
    dec = SLatMeshDecoder(cfg)
    coords = torch.tensor([[0, 1, 1, 1], [0, 2, 1, 1]], dtype=torch.int32)
    feats = torch.randn((2, 4), dtype=torch.float32)
    sp = SparseTensor(feats=feats, coords=coords, spatial_shape=(4, 4, 4))
    out_feats, out_coords = dec.forward_features(sp)
    assert out_feats.shape == (128, 101)
    assert out_coords.shape == (128, 4)


def test_extract_mesh_from_synthetic_sphere_sdf() -> None:
    """Verify FlexiCubes dual contouring produces a valid closed sphere."""
    import trimesh

    feats, coords = _make_sphere_sparse_features(res=8, radius=2.4)
    mesh = extract_mesh_from_sparse_features(feats, coords, res=8)
    assert mesh.vertices.shape[0] > 20
    assert mesh.faces.shape[0] > 40
    assert mesh.vertex_colors is not None
    assert mesh.vertex_colors.shape == (mesh.vertices.shape[0], 3)
    assert np.isfinite(mesh.vertices).all()
    assert mesh.faces.min() >= 0
    assert mesh.faces.max() < mesh.vertices.shape[0]
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    _, cnt = np.unique(tm.edges_sorted, axis=0, return_counts=True)
    assert int((cnt == 1).sum()) == 0


def test_extract_mesh_closes_truncated_narrow_band_boundary() -> None:
    """Boundary corners (counts < 8) close cleanly with zero open edges."""
    import trimesh

    feats, coords = _make_sphere_sparse_features(res=8, radius=3.5)
    # Remove top slice so SDF cuts directly across the narrow-band border.
    keep = coords[:, 3] < 5
    mesh = extract_mesh_from_sparse_features(feats[keep], coords[keep], res=8)
    assert mesh.faces.shape[0] > 20
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)
    _, cnt = np.unique(tm.edges_sorted, axis=0, return_counts=True)
    assert int((cnt == 1).sum()) == 0


def test_mesh_transform_and_pose_alignment() -> None:
    """Verify OpenCV transform and shared 9-DoF pose alignment on Mesh3D."""
    verts = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    mesh = Mesh3D(vertices=verts, faces=faces)
    dummy_gs = Gaussians3D(
        mean_vectors=torch.zeros((1, 4, 3), dtype=torch.float32),
        singular_values=torch.full((1, 4, 3), 0.1, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0]] * 4], dtype=torch.float32
        ),
        colors=torch.full((1, 4, 3), 0.2, dtype=torch.float32),
        opacities=torch.full((1, 4), 0.9, dtype=torch.float32),
    )
    pred = Sam3DPrediction(
        gaussians_local=dummy_gs,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.array([0.0, 0.0, 5.0], dtype=np.float32),
        scale=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        mesh_local=mesh,
    )
    m_cv = transform_mesh_to_opencv(mesh, pred)
    assert np.allclose(m_cv.vertices[:, 2], 5.0)
    params = np.zeros((9,), dtype=np.float64)
    params[2] = 0.5  # +0.5m Z translation
    pivot = np.array([0.0, 0.0, 5.0], dtype=np.float64)
    m_aligned = align_mesh_with_pose(m_cv, (params, pivot))
    assert np.allclose(m_aligned.vertices[:, 2], 5.5, atol=1e-4)


def test_build_hybrid_app_mounts_scene_and_web(tmp_path: Path) -> None:
    """Verify FastAPI viewer app mounts /scene and web root cleanly."""
    hybrid = tmp_path / "hybrid"
    web = tmp_path / "web"
    hybrid.mkdir()
    web.mkdir()
    (hybrid / "scene.json").write_text("{}", encoding="utf-8")
    (web / "index.html").write_text("<html></html>", encoding="utf-8")
    (web / "hybrid.html").write_text("<html></html>", encoding="utf-8")
    app = build_hybrid_app(hybrid, web_dir=web)
    paths = {str(getattr(r, "path", "")) for r in app.routes}
    assert "/scene" in paths
    assert "" in paths or "/" in paths


def test_legacy_hybrid_html_redirects_to_unified_studio() -> None:
    """Verify web/hybrid.html redirects legacy ?scene= URLs to /?hybrid=."""
    hybrid_html = Path(__file__).resolve().parents[1] / "web" / "hybrid.html"
    text = hybrid_html.read_text(encoding="utf-8")
    assert "window.location.replace" in text
    assert "/?hybrid=" in text
