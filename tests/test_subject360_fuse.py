"""Unit tests for Subject 360° metric alignment, front culling, and packing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import (
    Gaussians3D,
    compose_covariance_matrices,
)
from splat_studio.layered.foreground import ForegroundConfig
from splat_studio.layered.merge import (
    pack_subject360_scene,
    push_in_hole_bg_behind_fg,
)
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.subject360_adapt import (
    densify_and_retexture_front_gaussians,
    retexture_front_gaussians,
    warp_gaussians_to_moge,
)
from splat_studio.layered.subject360_fuse import (
    Subject360FuseInput,
    cull_front_sam3d,
    fuse_moge_and_sam3d,
    polish_sam3d_alignment,
    transform_sam3d_to_opencv,
)


def _make_sphere_points(
    center: tuple[float, float, float],
    radius: float,
    n: int = 800,
) -> npt.NDArray[np.float32]:
    """Generate uniform Fibonacci points on a 3D sphere."""
    idx = np.arange(n, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n))
    theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta) * radius + center[0]
    y = np.sin(phi) * np.sin(theta) * radius + center[1]
    z = np.cos(phi) * radius + center[2]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _make_sphere_gaussians(
    center: tuple[float, float, float],
    radius: float,
    n: int = 800,
    color: tuple[float, float, float] = (0.6, 0.4, 0.3),
    opacity: float = 0.9,
) -> Gaussians3D:
    """Create uniform Fibonacci sphere Gaussians in metric OpenCV space."""
    pts = _make_sphere_points(center, radius, n)
    scales = np.full((n, 3), 0.02, dtype=np.float32)
    quats = np.zeros((n, 4), dtype=np.float32)
    quats[:, 0] = 1.0
    colors = np.broadcast_to(np.asarray(color, dtype=np.float32), (n, 3)).copy()
    opac = np.full((n,), opacity, dtype=np.float32)
    return Gaussians3D(
        mean_vectors=torch.from_numpy(pts).unsqueeze(0),
        singular_values=torch.from_numpy(scales).unsqueeze(0),
        quaternions=torch.from_numpy(quats).unsqueeze(0),
        colors=torch.from_numpy(colors).unsqueeze(0),
        opacities=torch.from_numpy(opac).unsqueeze(0),
    )


def _make_moge_sphere_shell(
    center: tuple[float, float, float],
    radius: float,
    size: tuple[int, int],
    focal: float,
    color: tuple[int, int, int] = (180, 140, 120),
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.uint8],
]:
    """Render an exact front-hemisphere pinhole MoGe-3 sphere grid."""
    height, width = size
    ug, vg = np.meshgrid(np.arange(width), np.arange(height))
    rx = ((ug + 0.5 - width * 0.5) / focal).astype(np.float32)
    ry = ((vg + 0.5 - height * 0.5) / focal).astype(np.float32)
    cx, cy, cz = center
    a = rx * rx + ry * ry + 1.0
    b = -2.0 * (rx * cx + ry * cy + cz)
    c_val = cx * cx + cy * cy + cz * cz - radius * radius
    disc = b * b - 4.0 * a * c_val
    valid = disc > 0.0
    z_map = np.where(
        valid, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a), np.nan
    ).astype(np.float32)
    pts = np.stack([rx * z_map, ry * z_map, z_map], axis=-1).astype(np.float32)
    nrm = np.zeros((height, width, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    nrm[valid, 0] = (pts[valid, 0] - cx) / radius
    nrm[valid, 1] = (pts[valid, 1] - cy) / radius
    nrm[valid, 2] = (pts[valid, 2] - cz) / radius
    alpha = valid.astype(np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[valid] = color
    return pts, nrm, alpha, rgb


def test_transform_sam3d_to_opencv_converts_p3d_layout_and_filters() -> None:
    """Verify PyTorch3D->OpenCV SE(3) conversion and invalid splat filter."""
    local_pts = torch.tensor(
        [
            [0.2, -0.1, 0.3],
            [0.0, 0.0, -5.0],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            [float("nan"), 0.0, 0.0],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    scales = torch.tensor(
        [
            [0.02, 0.04, 0.06],
            [0.02, 0.02, 0.02],
            [0.0, 0.02, 0.02],
            [0.02, 0.02, 0.02],
            [0.02, 0.02, 0.02],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    q0 = Rotation.from_euler("x", 30.0, degrees=True).as_quat()
    q_wxyz = torch.tensor([q0[3], q0[0], q0[1], q0[2]], dtype=torch.float32)
    quats = q_wxyz.view(1, 1, 4).repeat(1, 5, 1)
    colors = torch.full((1, 5, 3), 0.5, dtype=torch.float32)
    opacs = torch.tensor([[0.9, 0.9, 0.9, 0.001, 0.9]], dtype=torch.float32)

    r_p3d = (
        Rotation.from_euler("y", 40.0, degrees=True)
        .as_matrix()
        .astype(np.float32)
    )
    t_p3d = np.array([0.3, -0.2, 2.0], dtype=np.float32)
    s_p3d = np.array([1.5, 1.5, 1.5], dtype=np.float32)
    pred = Sam3DPrediction(
        gaussians_local=Gaussians3D(local_pts, scales, quats, colors, opacs),
        rotation=r_p3d,
        translation=t_p3d,
        scale=s_p3d,
    )

    out = transform_sam3d_to_opencv(pred)
    assert out.mean_vectors.shape == (1, 1, 3)

    flip = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    p_p3d = (local_pts[0, 0].numpy() * s_p3d) @ r_p3d + t_p3d
    expected_pos = flip @ p_p3d
    np.testing.assert_allclose(
        out.mean_vectors[0, 0].numpy(), expected_pos, atol=1e-5
    )

    r_cv = torch.from_numpy(flip @ r_p3d.T)
    cov_local = compose_covariance_matrices(quats[:, :1], scales[:, :1])[0, 0]
    expected_cov = (r_cv * 1.5) @ cov_local @ (r_cv * 1.5).T
    actual_cov = compose_covariance_matrices(
        out.quaternions, out.singular_values
    )[0, 0]
    torch.testing.assert_close(actual_cov, expected_cov, atol=1e-5, rtol=1e-5)


def test_transform_sam3d_to_opencv_raises_when_empty() -> None:
    """Verify ValueError when all SAM 3D splats fail depth/opacity filters."""
    empty_g = Gaussians3D(
        mean_vectors=torch.tensor([[[0.0, 0.0, -2.0]]], dtype=torch.float32),
        singular_values=torch.tensor(
            [[[0.01, 0.01, 0.01]]], dtype=torch.float32
        ),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32),
        colors=torch.tensor([[[0.5, 0.5, 0.5]]], dtype=torch.float32),
        opacities=torch.tensor([[0.9]], dtype=torch.float32),
    )
    pred = Sam3DPrediction(
        gaussians_local=empty_g,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.zeros(3, dtype=np.float32),
        scale=np.ones(3, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        transform_sam3d_to_opencv(pred)


def test_polish_alignment_recovers_scale_and_shift() -> None:
    """Verify alignment polish recovers scale=1.10 and dt=(0.03,-0.02,0.08)."""
    target = (0.0, 0.0, 2.0)
    radius = 0.4
    fg_pts, _, alpha, _ = _make_moge_sphere_shell(
        target, radius, (128, 128), focal=120.0
    )
    base = _make_sphere_gaussians(target, radius, n=800)
    dt = torch.tensor([0.03, -0.02, 0.08], dtype=torch.float32)
    perturbed = Gaussians3D(
        mean_vectors=base.mean_vectors * 1.10 + dt,
        singular_values=base.singular_values * 1.10,
        quaternions=base.quaternions,
        colors=base.colors,
        opacities=base.opacities,
    )

    polished = polish_sam3d_alignment(perturbed, fg_pts, alpha, focal_px=120.0)
    pos = polished.mean_vectors[0].numpy()
    assert np.isfinite(pos).all()

    target_pts = _make_sphere_points(target, radius, n=800)
    front_target = target_pts[target_pts[:, 2] < 2.0]
    _, nn_idx = cKDTree(pos).query(front_target)
    med_z_err = float(np.median(np.abs(pos[nn_idx, 2] - front_target[:, 2])))
    assert med_z_err < 0.02


def test_polish_alignment_clamps_extreme_scale_and_rotation() -> None:
    """Verify polish clamps scale [1/1.8, 1.8], aniso <= 1.25, rot <= 25."""
    target = (0.0, 0.0, 2.0)
    fg_pts, _, alpha, _ = _make_moge_sphere_shell(
        target, 0.4, (128, 128), focal=120.0
    )
    base = _make_sphere_gaussians(target, 0.4, n=800)
    rot_big = torch.from_numpy(
        Rotation.from_euler("y", 45.0, degrees=True)
        .as_matrix()
        .astype(np.float32)
    )
    c_t = torch.tensor(target, dtype=torch.float32)
    perturbed = Gaussians3D(
        mean_vectors=((base.mean_vectors - c_t) * 3.0) @ rot_big.T + c_t,
        singular_values=base.singular_values * 3.0,
        quaternions=base.quaternions,
        colors=base.colors,
        opacities=base.opacities,
    )

    polished = polish_sam3d_alignment(perturbed, fg_pts, alpha, focal_px=120.0)
    assert torch.isfinite(polished.mean_vectors).all()
    src = perturbed.mean_vectors[0].numpy().astype(np.float64)
    dst = polished.mean_vectors[0].numpy().astype(np.float64)
    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)
    lin_t, _, _, _ = np.linalg.lstsq(src_c, dst_c, rcond=None)
    lin = lin_t.T
    u_m, sv, vt_m = np.linalg.svd(lin)
    rot_est = u_m @ np.diag([1.0, 1.0, np.linalg.det(u_m @ vt_m)]) @ vt_m
    ang_deg = math.degrees(
        float(np.linalg.norm(Rotation.from_matrix(rot_est).as_rotvec()))
    )
    assert (1.0 / 1.80) - 1e-3 <= float(sv.min())
    assert float(sv.max()) <= 1.80 + 1e-3
    assert float(sv.max() / sv.min()) <= 1.25 + 1e-3
    assert ang_deg <= 25.0 + 1e-2


def test_polish_alignment_recovers_telephoto_lateral_shift() -> None:
    """Verify telephoto shifted sphere recovers >0.90 mask IoU and center."""
    target = (0.0, 0.0, 11.5)
    radius = 0.45
    fg_pts, _, alpha, _ = _make_moge_sphere_shell(
        target, radius, (256, 256), focal=4000.0
    )
    shifted = _make_sphere_gaussians((0.08, -0.05, 11.5), radius, n=1200)
    polished = polish_sam3d_alignment(shifted, fg_pts, alpha, focal_px=4000.0)
    pos = polished.mean_vectors[0].numpy()
    assert abs(float(np.median(pos[:, 0])) - 0.0) < 0.015
    assert abs(float(np.median(pos[:, 1])) - 0.0) < 0.015

    ui = np.rint(4000.0 * pos[:, 0] / pos[:, 2] + 128.0).astype(np.intp)
    vi = np.rint(4000.0 * pos[:, 1] / pos[:, 2] + 128.0).astype(np.intp)
    ok = (ui >= 0) & (ui < 256) & (vi >= 0) & (vi < 256)
    sil = alpha >= 0.5
    assert float(np.mean(sil[vi[ok], ui[ok]])) > 0.90


def test_warp_gaussians_to_moge_improves_silhouette_and_preserves_thickness() -> (
    None
):
    """Verify TPS warp expands narrow silhouette while keeping 3D Z thickness."""
    target = (0.0, 0.0, 2.0)
    radius = 0.4
    fg_pts, _, alpha, _ = _make_moge_sphere_shell(
        target, radius, (128, 128), focal=120.0
    )
    base = _make_sphere_gaussians(target, radius, n=1600)
    pts_narrow = base.mean_vectors.clone()
    pts_narrow[..., 0] *= 0.84
    narrow = Gaussians3D(
        mean_vectors=pts_narrow,
        singular_values=base.singular_values,
        quaternions=base.quaternions,
        colors=base.colors,
        opacities=base.opacities,
    )
    warped = warp_gaussians_to_moge(narrow, fg_pts, alpha, focal_px=120.0)
    pos_in = narrow.mean_vectors[0].numpy()
    pos_out = warped.mean_vectors[0].numpy()
    z_span_in = float(pos_in[:, 2].max() - pos_in[:, 2].min())
    z_span_out = float(pos_out[:, 2].max() - pos_out[:, 2].min())
    assert z_span_out >= 0.85 * z_span_in
    x_span_in = float(pos_in[:, 0].max() - pos_in[:, 0].min())
    x_span_out = float(pos_out[:, 0].max() - pos_out[:, 0].min())
    assert x_span_out > x_span_in


def test_retexture_front_gaussians_paints_front_only_without_back_bleed() -> (
    None
):
    """Verify photo RGB paints only front hemisphere and leaves back untouched."""
    target = (0.0, 0.0, 2.0)
    radius = 0.4
    _, _, alpha, _ = _make_moge_sphere_shell(
        target, radius, (128, 128), focal=120.0
    )
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    sphere = _make_sphere_gaussians(
        target, radius, n=1200, color=(0.05, 0.1, 0.8)
    )
    retextured = retexture_front_gaussians(sphere, rgb, alpha, focal_px=120.0)
    pos = retextured.mean_vectors[0].numpy()
    cols = retextured.colors[0].numpy()
    front = pos[:, 2] < 2.0 - 0.5 * radius
    back = pos[:, 2] > 2.0 + 0.5 * radius
    assert float(cols[front, 0].mean()) > 0.80
    assert float(cols[back, 2].mean()) > 0.65
    assert float(cols[back, 0].mean()) < 0.15


def test_densify_and_retexture_front_subdivides_front_only_within_budget() -> (
    None
):
    """Verify front hemisphere subdivides per budget while back stays intact."""
    target = (0.0, 0.0, 2.0)
    radius = 0.4
    _, _, alpha, _ = _make_moge_sphere_shell(
        target, radius, (128, 128), focal=120.0
    )
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    sphere = _make_sphere_gaussians(
        target, radius, n=600, color=(0.05, 0.1, 0.8)
    )

    f9, b9 = densify_and_retexture_front_gaussians(
        sphere, rgb, alpha, focal_px=120.0, subject_budget=10_000
    )
    n_f = int(f9.mean_vectors.shape[1])
    n_b = int(b9.mean_vectors.shape[1])
    assert n_f % 9 == 0 and n_f > 0
    assert n_f // 9 + n_b == 600
    assert float(f9.colors[0, :, 0].mean()) > 0.85
    assert torch.isfinite(f9.singular_values).all()
    assert (f9.singular_values > 0.0).all()
    assert float(f9.singular_values[0, :, :2].max()) < 0.02

    b_pos = b9.mean_vectors[0].numpy()
    b_col = b9.colors[0].numpy()
    deep_back = b_pos[:, 2] > 2.0 + 0.5 * radius
    assert float(b_col[deep_back, 2].mean()) > 0.65
    assert float(b_col[deep_back, 0].mean()) < 0.15

    f4, b4 = densify_and_retexture_front_gaussians(
        sphere, rgb, alpha, focal_px=120.0, subject_budget=1600
    )
    assert int(f4.mean_vectors.shape[1]) == 4 * (n_f // 9)
    assert int(b4.mean_vectors.shape[1]) == n_b
    f1, b1 = densify_and_retexture_front_gaussians(
        sphere, rgb, alpha, focal_px=120.0, subject_budget=600
    )
    assert int(f1.mean_vectors.shape[1]) == n_f // 9
    assert int(b1.mean_vectors.shape[1]) == n_b


def test_polish_alignment_handles_sparse_overlap_without_nan() -> None:
    """Verify < 8 overlapping pixels returns finite unchanged Gaussians."""
    sam = _make_sphere_gaussians((0.0, 0.0, 2.0), 0.4, n=200)
    fg_pts = np.full((64, 64, 3), np.nan, dtype=np.float32)
    alpha = np.zeros((64, 64), dtype=np.float32)
    fg_pts[31:33, 30:33] = [0.0, 0.0, 1.6]
    alpha[31:33, 30:33] = 1.0

    polished = polish_sam3d_alignment(sam, fg_pts, alpha, focal_px=60.0)
    for out_t, in_t in zip(polished, sam, strict=True):
        assert torch.isfinite(out_t).all()
        torch.testing.assert_close(out_t, in_t)


def test_cull_front_removes_front_interior_and_keeps_back_hemisphere() -> None:
    """Verify front center (Z < 1.85) is >80% culled and back (>2.05) >90%."""
    sam = _make_sphere_gaussians((0.0, 0.0, 2.0), 0.4, n=800, opacity=0.9)
    fg_pts, fg_nrm, alpha, fg_rgb = _make_moge_sphere_shell(
        (0.0, 0.0, 2.0), 0.4, (256, 256), focal=240.0
    )

    culled = cull_front_sam3d(
        sam, fg_pts, fg_nrm, alpha, focal_px=240.0, fg_rgb=fg_rgb
    )
    orig_pos = sam.mean_vectors[0].numpy()
    surv_pos = culled.mean_vectors[0].numpy()

    orig_front = int(np.count_nonzero(orig_pos[:, 2] < 1.85))
    surv_front = int(np.count_nonzero(surv_pos[:, 2] < 1.85))
    orig_back = int(np.count_nonzero(orig_pos[:, 2] > 2.05))
    surv_back = int(np.count_nonzero(surv_pos[:, 2] > 2.05))

    assert orig_front > 0 and orig_back > 0
    assert (orig_front - surv_front) / orig_front > 0.80
    assert surv_back / orig_back > 0.90


def test_fuse_moge_and_sam3d_outputs_ndc_and_focus_center() -> None:
    """Verify full fusion outputs NDC Gaussians and 3D metric focus center."""
    center = (0.35, -0.25, 2.0)
    radius = 0.4
    fg_pts, fg_nrm, alpha, fg_rgb = _make_moge_sphere_shell(
        center, radius, (128, 128), focal=120.0
    )
    local = _make_sphere_gaussians((0.0, 0.0, 0.0), radius, n=800)
    sam_pred = Sam3DPrediction(
        gaussians_local=local,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.array([-0.35, 0.25, 2.0], dtype=np.float32),
        scale=np.ones(3, dtype=np.float32),
    )

    result = fuse_moge_and_sam3d(
        Subject360FuseInput(
            rgb=fg_rgb,
            alpha=alpha,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            focal_px=120.0,
            sam3d=sam_pred,
            fg_config=ForegroundConfig(max_long_edge=128, alpha_threshold=0.08),
            subject_budget=5000,
        )
    )
    assert result.moge_count > 0
    assert result.sam3d_count > 0
    assert (
        result.subject_ndc.mean_vectors.shape[1]
        == result.moge_count + result.sam3d_count
    )
    assert np.allclose(result.focus_center, center, atol=0.08)

    pos_ndc = result.subject_ndc.mean_vectors[0].numpy()
    assert abs(float(np.median(pos_ndc[:, 0])) - 0.35 * (240.0 / 128.0)) < 0.25


def test_push_in_hole_bg_uses_full_360_back_bounds() -> None:
    """Verify in-hole BG is pushed behind the full 360° back Z bound."""
    fg_pts = _make_sphere_points((0.0, 0.0, 2.0), 0.4, n=800)
    fg_pts[0] = np.array([0.0, 0.0, 2.4], dtype=np.float32)
    fg_ndc = Gaussians3D(
        mean_vectors=torch.from_numpy(fg_pts).unsqueeze(0),
        singular_values=torch.full((1, 800, 3), 0.01, dtype=torch.float32),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(1, 800, 1),
        colors=torch.full((1, 800, 3), 0.5, dtype=torch.float32),
        opacities=torch.full((1, 800), 0.9, dtype=torch.float32),
    )
    bg = Gaussians3D(
        mean_vectors=torch.tensor([[[0.0, 0.0, 2.1]]], dtype=torch.float32),
        singular_values=torch.tensor(
            [[[0.02, 0.02, 0.01]]], dtype=torch.float32
        ),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32),
        colors=torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32),
        opacities=torch.tensor([[0.95]], dtype=torch.float32),
    )
    hole_mask = np.zeros((32, 32), dtype=np.uint8)
    hole_mask[10:22, 10:22] = 255

    pushed = push_in_hole_bg_behind_fg(bg, fg_ndc, hole_mask, (1.0, 1.0))
    assert float(pushed.mean_vectors[0, 0, 2]) >= 2.4 * 1.05 - 1e-4


def test_polish_alignment_handles_outlier_spikes_and_degenerate_line() -> None:
    """Verify extreme depth spikes and collinear pixels do not yield NaNs."""
    fg_pts, _, alpha, _ = _make_moge_sphere_shell(
        (0.0, 0.0, 2.0), 0.4, (128, 128), focal=120.0
    )
    fg_pts[60:64, 60:64, 2] = 500.0
    base = _make_sphere_gaussians((0.0, 0.0, 2.0), 0.4, n=800)
    polished = polish_sam3d_alignment(base, fg_pts, alpha, focal_px=120.0)
    assert torch.isfinite(polished.mean_vectors).all()
    assert abs(float(polished.mean_vectors[0, :, 2].median()) - 2.0) < 0.05

    collinear_pts = np.full((64, 64, 3), np.nan, dtype=np.float32)
    collinear_alpha = np.zeros((64, 64), dtype=np.float32)
    collinear_pts[32, 16:48] = [0.0, 0.0, 2.0]
    collinear_alpha[32, 16:48] = 1.0
    deg = polish_sam3d_alignment(base, collinear_pts, collinear_alpha, 60.0)
    for out_t in deg:
        assert torch.isfinite(out_t).all()


def test_cull_front_clamps_rim_color_match_ratio() -> None:
    """Verify rim color matching scales linear RGB within [0.9, 1.1]."""
    sam = _make_sphere_gaussians(
        (0.0, 0.0, 2.0), 0.4, n=800, color=(0.2, 0.2, 0.2), opacity=0.9
    )
    fg_pts, fg_nrm, alpha, fg_rgb = _make_moge_sphere_shell(
        (0.0, 0.0, 2.0), 0.4, (256, 256), focal=240.0, color=(250, 250, 250)
    )
    culled = cull_front_sam3d(
        sam, fg_pts, fg_nrm, alpha, focal_px=240.0, fg_rgb=fg_rgb
    )
    assert culled.mean_vectors.shape[1] > 0
    assert torch.allclose(
        culled.colors[0], torch.full_like(culled.colors[0], 0.22), atol=1e-4
    )


def test_cull_front_preserves_splats_over_nan_depth_holes() -> None:
    """Verify front and back SAM 3D splats survive over invalid MoGe depths."""
    fg_pts, fg_nrm, alpha, fg_rgb = _make_moge_sphere_shell(
        (0.0, 0.0, 2.0), 0.4, (128, 128), focal=120.0
    )
    fg_pts[56:64, 56:72] = np.nan
    fg_pts[64:72, 56:72, 2] = -1.0
    alpha[56:72, 56:72] = 1.0

    # First 4 splats project into NaN/negative-depth hole (2 front, 2 back);
    # 5th splat projects onto valid finite MoGe front and should be culled.
    pts = torch.tensor(
        [
            [0.0, -0.04, 1.6],
            [0.0, 0.04, 1.6],
            [0.0, -0.04, 2.4],
            [0.0, 0.04, 2.4],
            [-0.20, 0.0, 1.65],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    sam = Gaussians3D(
        mean_vectors=pts,
        singular_values=torch.full((1, 5, 3), 0.02, dtype=torch.float32),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(1, 5, 1),
        colors=torch.full((1, 5, 3), 0.5, dtype=torch.float32),
        opacities=torch.full((1, 5), 0.9, dtype=torch.float32),
    )

    culled = cull_front_sam3d(
        sam, fg_pts, fg_nrm, alpha, focal_px=120.0, fg_rgb=fg_rgb
    )
    assert culled.mean_vectors.shape[1] == 4
    torch.testing.assert_close(culled.mean_vectors, pts[:, :4])
    torch.testing.assert_close(
        culled.opacities, torch.full((1, 4), 0.9, dtype=torch.float32)
    )


def test_pack_subject360_scene_handles_empty_bg(tmp_path: Path) -> None:
    """Verify zero-BG Subject 360° packing assigns full count to subject."""
    subject = _make_sphere_gaussians((0.0, 0.0, 2.0), 0.4, n=40)
    empty_bg = Gaussians3D(
        mean_vectors=torch.zeros((1, 0, 3), dtype=torch.float32),
        singular_values=torch.zeros((1, 0, 3), dtype=torch.float32),
        quaternions=torch.zeros((1, 0, 4), dtype=torch.float32),
        colors=torch.zeros((1, 0, 3), dtype=torch.float32),
        opacities=torch.zeros((1, 0), dtype=torch.float32),
    )
    out_path = tmp_path / "no_bg.splat"
    meta = pack_subject360_scene(subject, empty_bg, out_path, 100, (1.0, 1.0))
    assert meta["splats"] == 40
    assert meta["subject_splats"] == 40
    assert out_path.stat().st_size == 40 * 32


def test_pack_subject360_scene_writes_contiguous_subject_then_bg(
    tmp_path: Path,
) -> None:
    """Verify [subject_slice, bg_slice] contiguous layout and budgets."""
    sub_z = torch.linspace(1.5, 2.5, 120, dtype=torch.float32)
    subject = Gaussians3D(
        mean_vectors=torch.stack(
            [torch.zeros(120), torch.zeros(120), sub_z], dim=-1
        ).unsqueeze(0),
        singular_values=torch.full((1, 120, 3), 0.01, dtype=torch.float32),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(1, 120, 1),
        colors=torch.tensor([[[1.0, 0.0, 0.0]]]).repeat(1, 120, 1),
        opacities=torch.full((1, 120), 0.9, dtype=torch.float32),
    )
    bg_z = torch.linspace(3.0, 4.0, 80, dtype=torch.float32)
    bg = Gaussians3D(
        mean_vectors=torch.stack(
            [torch.zeros(80), torch.zeros(80), bg_z], dim=-1
        ).unsqueeze(0),
        singular_values=torch.full((1, 80, 3), 0.02, dtype=torch.float32),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(1, 80, 1),
        colors=torch.tensor([[[0.0, 0.0, 1.0]]]).repeat(1, 80, 1),
        opacities=torch.full((1, 80), 0.9, dtype=torch.float32),
    )

    out_path = tmp_path / "subject360.splat"
    meta = pack_subject360_scene(
        subject, bg, out_path, limit=150, camera_xy=(1.0, 1.0)
    )
    sub_count = int(meta["subject_splats"])
    total_count = int(meta["splats"])
    assert sub_count >= 112
    assert total_count == 150
    assert int(meta["predicted"]) == 200
    assert out_path.stat().st_size == total_count * 32

    raw = np.fromfile(out_path, dtype=np.uint8).reshape(-1, 32)
    xyz = raw[:, :24].view("<f4").reshape(-1, 6)[:, :3]
    rgba = raw[:, 24:28]

    sub_xyz = xyz[:sub_count]
    bg_xyz = xyz[sub_count:]
    assert np.all(rgba[:sub_count, 0] > 200)
    assert np.all(rgba[sub_count:, 2] > 200)
    assert np.all(np.diff(sub_xyz[:, 2]) <= 1e-6)
    assert np.all(np.diff(bg_xyz[:, 2]) <= 1e-6)
    assert float(sub_xyz[:, 2].max()) <= 2.5 + 1e-5
    assert float(bg_xyz[:, 2].min()) >= 3.0 - 1e-5
