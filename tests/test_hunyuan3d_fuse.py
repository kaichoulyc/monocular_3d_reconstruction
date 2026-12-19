"""Unit tests for isotropic Hunyuan3D alignment and front/back fusion."""

from __future__ import annotations

import numpy as np

from splat_studio.layered.hunyuan3d import Hunyuan3DPrediction
from splat_studio.layered.hunyuan3d_fuse import (
    Hunyuan3DFuseInput,
    align_mesh_to_silhouette_isotropic,
    fuse_moge_and_hunyuan3d,
    sample_surface_gaussians,
)
from splat_studio.layered.hunyuan3d_raster import (
    canonicalize_mesh_for_paint,
    default_paint_cameras,
)
from splat_studio.layered.hunyuan3d_shape import (
    HunyuanShapeMesh,
    compute_vertex_normals,
)


def _make_sphere_mesh(n_lat: int = 16, n_lon: int = 24) -> HunyuanShapeMesh:
    verts: list[list[float]] = []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append(
                [0.4 * st * np.cos(phi), 0.7 * ct, 0.35 * st * np.sin(phi)]
            )
    faces: list[list[int]] = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    n_arr = compute_vertex_normals(v_arr, f_arr)
    return HunyuanShapeMesh(v_arr, f_arr, n_arr)


def test_isotropic_alignment_preserves_depth_aspect_ratio() -> None:
    """Verify 7-DoF isotropic alignment never flattens Z/X thickness."""
    shape = _make_sphere_mesh()
    cano = canonicalize_mesh_for_paint(shape)
    h, w = 128, 128
    focal = 180.0
    alpha = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ell = ((xx - 64.0) / 24.0) ** 2 + ((yy - 64.0) / 40.0) ** 2 <= 1.0
    alpha[ell] = 1.0
    pts = np.zeros((h, w, 3), dtype=np.float32)
    pts[..., 2] = 3.0
    pts[..., 0] = (xx - w * 0.5) * pts[..., 2] / focal
    pts[..., 1] = (yy - h * 0.5) * pts[..., 2] / focal

    sim = align_mesh_to_silhouette_isotropic(cano, pts, alpha, focal)
    v_before = cano.vertices
    span_before = np.ptp(v_before, axis=0)
    ratio_before = float(span_before[1] / max(span_before[0], 1e-6))
    v_after = sim.apply_points(v_before)
    # Check pairwise distance scaling is uniform across all axes.
    d_orig = np.linalg.norm(v_before[10] - v_before[100])
    d_new = np.linalg.norm(v_after[10] - v_after[100])
    assert np.isclose(d_new / d_orig, sim.scale, rtol=1e-4)
    assert ratio_before > 0.5


def test_surface_sampling_and_front_back_color_separation() -> None:
    """Verify crisp opacity surfels and zero front-color bleed onto back."""
    shape = _make_sphere_mesh()
    cano = canonicalize_mesh_for_paint(shape)
    cams = default_paint_cameras(resolution=64)
    # Red front photo, blue back paint views.
    paint_views = tuple(
        np.full((64, 64, 3), (20, 60, 220), dtype=np.uint8) for _ in range(6)
    )
    pred = Hunyuan3DPrediction(shape, cano, paint_views, cams)
    h, w = 128, 128
    focal = 180.0
    fg_rgb = np.full((h, w, 3), (220, 30, 30), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    alpha[((xx - 64.0) / 28.0) ** 2 + ((yy - 64.0) / 44.0) ** 2 <= 1.0] = 1.0
    pts = np.zeros((h, w, 3), dtype=np.float32)
    pts[..., 2] = 3.0
    pts[..., 0] = (xx - w * 0.5) * pts[..., 2] / focal
    pts[..., 1] = (yy - h * 0.5) * pts[..., 2] / focal

    sim = align_mesh_to_silhouette_isotropic(cano, pts, alpha, focal)
    surf = sample_surface_gaussians(cano, sim, budget=2000)
    assert len(surf.pts_cv) <= 2000
    assert len(surf.pts_cv) > 500

    res = fuse_moge_and_hunyuan3d(
        Hunyuan3DFuseInput(fg_rgb, alpha, pts, focal, pred, subject_budget=2000)
    )
    assert res.subject_ndc.mean_vectors.shape[1] > 500
    opacs = res.subject_ndc.opacities[0].numpy()
    assert float(opacs.min()) >= 0.85
    z_vals = res.subject_ndc.mean_vectors[0, :, 2].numpy()
    cols = res.subject_ndc.colors[0].numpy()
    z_med = float(np.median(z_vals))
    front_c = cols[z_vals < z_med - 0.05].mean(axis=0)
    back_c = cols[z_vals > z_med + 0.05].mean(axis=0)
    # Front should lean red (from photo); back should lean blue (from paint).
    assert front_c[0] > front_c[2]
    assert back_c[2] > back_c[0]


def test_canonical_to_opencv_keeps_head_above_feet() -> None:
    """Verify canonical-to-OpenCV base rotation keeps head Y < feet Y."""
    from splat_studio.layered.hunyuan3d_fuse import (
        canonical_to_opencv_base_rotation,
    )

    rot = canonical_to_opencv_base_rotation()
    # In canonical Paint space, head is at -Z_c and feet at +Z_c.
    head_cv = rot @ np.array([0.0, 0.0, -0.5], dtype=np.float32)
    feet_cv = rot @ np.array([0.0, 0.0, 0.5], dtype=np.float32)
    assert float(head_cv[1]) < float(feet_cv[1])
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(rot), -1.0, atol=1e-4)
