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


def test_rasterize_depth_zbuffer_metric_and_nonsquare() -> None:
    """Verify exact triangle Z-buffer supports metric ~12 m and non-square."""
    from splat_studio.layered.hunyuan3d_raster import rasterize_depth_zbuffer

    verts = np.array(
        [[10.0, 10.0], [50.0, 10.0], [30.0, 40.0]], dtype=np.float32
    )
    px = np.concatenate([verts[:, 0], verts[:, 0]])
    py = np.concatenate([verts[:, 1], verts[:, 1]])
    depth = np.array([12.0, 12.0, 12.0, 12.5, 12.5, 12.5], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    zbuf = rasterize_depth_zbuffer(faces, px, py, depth, (48, 64))
    assert zbuf.shape == (48, 64)
    assert np.isclose(float(zbuf[20, 30]), 12.0, atol=1e-3)
    assert np.isinf(float(zbuf[0, 0]))


def test_sculpt_mesh_front_pulls_relief_and_locks_back() -> None:
    """Verify MoGe-3 sculpting pulls front relief while locking the back."""
    from splat_studio.layered.hunyuan3d_fuse import sculpt_mesh_front_to_moge

    shape = _make_sphere_mesh(n_lat=20, n_lon=28)
    cano = canonicalize_mesh_for_paint(shape)
    cams = default_paint_cameras(resolution=64)
    paint_views = tuple(
        np.full((64, 64, 3), 180, dtype=np.uint8) for _ in range(6)
    )
    pred = Hunyuan3DPrediction(shape, cano, paint_views, cams)
    h, w = 128, 128
    focal = 180.0
    fg_rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ell = ((xx - 64.0) / 28.0) ** 2 + ((yy - 64.0) / 44.0) ** 2 <= 1.0
    alpha[ell] = 1.0
    pts = np.zeros((h, w, 3), dtype=np.float32)
    # Add a central nose-like bump closer to the camera (-0.08 m).
    bump = np.exp(-((xx - 64.0) ** 2 + (yy - 64.0) ** 2) / (2.0 * 10.0**2))
    pts[..., 2] = 3.0 - 0.08 * bump
    pts[..., 0] = (xx - w * 0.5) * pts[..., 2] / focal
    pts[..., 1] = (yy - h * 0.5) * pts[..., 2] / focal

    sim = align_mesh_to_silhouette_isotropic(cano, pts, alpha, focal)
    raw_v = sim.apply_points(cano.vertices)
    raw_n = sim.apply_normals(cano.outward_normals)
    inp = Hunyuan3DFuseInput(fg_rgb, alpha, pts, focal, pred, 2000)
    sculpted = sculpt_mesh_front_to_moge(cano, sim, inp)

    front = raw_n[:, 2] < -0.5
    back = raw_n[:, 2] > 0.5
    dz = sculpted.verts_cv[:, 2] - raw_v[:, 2]
    # Back vertices stay tightly locked around their rigid shift median.
    back_spread = float(np.std(dz[back]))
    assert back_spread < 0.015
    assert float(np.ptp(dz[front])) > 0.02
    span_before = np.ptp(raw_v, axis=0)
    span_after = np.ptp(sculpted.verts_cv, axis=0)
    zx_ratio = float(span_after[2] / max(span_after[0], 1e-6))
    assert zx_ratio > 0.7 * float(span_before[2] / max(span_before[0], 1e-6))


def test_detect_bust_crop_standing_vs_closeup() -> None:
    """Verify bust crop detects standing neck-pinch and skips close-ups."""
    from splat_studio.layered.hunyuan3d_bust import detect_bust_crop

    h, w = 512, 256
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Standing silhouette: head (wider), neck (narrower pinch), torso/legs.
    mask[40:100, 102:154] = 255  # head width 52
    mask[100:118, 118:138] = 255  # neck width 20 (pinch!)
    mask[118:460, 76:180] = 255  # shoulders/body width 104
    reg = detect_bust_crop(rgb, mask)
    assert reg is not None
    assert reg.y_neck_px < reg.y_seam_px < reg.y_cut_px
    assert reg.full_bust_mask.shape == (h, w)
    assert not bool(reg.full_bust_mask[reg.y_cut_px :, :].any())

    # Square non-human blob without neck pinch -> None.
    blob_mask = np.zeros((256, 256), dtype=np.uint8)
    blob_mask[40:210, 50:206] = 255
    assert (
        detect_bust_crop(np.full((256, 256, 3), 180, np.uint8), blob_mask)
        is None
    )


def test_fuse_with_bust_replaces_head_and_preserves_depth() -> None:
    """Verify dual-mesh bust grafting replaces head and preserves Z/X."""
    from splat_studio.layered.hunyuan3d_bust import BustCropRegion

    body = _make_sphere_mesh(n_lat=18, n_lon=24)
    bust = _make_sphere_mesh(n_lat=14, n_lon=20)
    body_cano = canonicalize_mesh_for_paint(body)
    bust_cano = canonicalize_mesh_for_paint(bust)
    cams = default_paint_cameras(resolution=64)
    body_views = tuple(
        np.full((64, 64, 3), (40, 120, 200), dtype=np.uint8) for _ in range(6)
    )
    bust_views = tuple(
        np.full((64, 64, 3), (220, 140, 120), dtype=np.uint8) for _ in range(6)
    )
    h, w = 256, 128
    focal = 280.0
    alpha = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    alpha[((xx - 64.0) / 30.0) ** 2 + ((yy - 128.0) / 90.0) ** 2 <= 1.0] = 1.0
    pts = np.zeros((h, w, 3), dtype=np.float32)
    pts[..., 2] = 4.0
    pts[..., 0] = (xx - w * 0.5) * pts[..., 2] / focal
    pts[..., 1] = (yy - h * 0.5) * pts[..., 2] / focal
    full_bust = (alpha >= 0.5).copy()
    full_bust[110:, :] = False
    region = BustCropRegion(
        crop_rgb=np.full((90, 90, 3), 200, dtype=np.uint8),
        crop_mask=np.full((90, 90), 255, dtype=np.uint8),
        full_bust_mask=full_bust,
        box_xyxy=(20, 20, 110, 110),
        face_box_xyxy=(45, 35, 85, 75),
        y_neck_px=78,
        y_seam_px=92,
        y_cut_px=110,
    )
    pred = Hunyuan3DPrediction(
        body,
        body_cano,
        body_views,
        cams,
        bust,
        bust_cano,
        bust_views,
        cams,
        region,
    )
    res = fuse_moge_and_hunyuan3d(
        Hunyuan3DFuseInput(
            np.full((h, w, 3), 180, dtype=np.uint8),
            alpha,
            pts,
            focal,
            pred,
            subject_budget=4000,
        )
    )
    pos_ndc = res.subject_ndc.mean_vectors[0].numpy()
    assert pos_ndc.shape[0] > 1000
    assert np.isfinite(pos_ndc).all()
    s_ndc = np.array([w / (2.0 * focal), h / (2.0 * focal), 1.0], np.float32)
    span = np.ptp(pos_ndc * s_ndc[None, :], axis=0)
    assert float(span[2] / max(span[0], 1e-6)) > 0.25
