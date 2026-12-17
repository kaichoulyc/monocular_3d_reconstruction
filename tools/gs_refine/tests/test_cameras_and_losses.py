"""Unit tests for orbit camera trajectories and pure-PyTorch 3DGS losses."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gs_refine.cameras import compute_pivot_depth, generate_orbit_poses
from gs_refine.losses import (
    depth_anchor_loss,
    photometric_loss,
    scale_anisotropy_loss,
    sh_regularization_loss,
    ssim_loss,
)


def test_compute_pivot_depth_uses_center_crop_and_clamps() -> None:
    pts = np.full((16, 16, 3), 5.0, dtype=np.float32)
    pts[4:12, 4:12, 2] = 1.4
    mask = np.ones((16, 16), dtype=bool)
    pts[6, 6, 2] = np.nan
    mask[6, 6] = False
    assert compute_pivot_depth(pts, mask) == pytest.approx(1.4, abs=1e-5)

    shallow = np.full((16, 16, 3), 0.02, dtype=np.float32)
    assert compute_pivot_depth(shallow, np.ones((16, 16), dtype=bool)) == (
        pytest.approx(0.1)
    )


def test_compute_pivot_depth_extreme_aspects_and_fallbacks() -> None:
    for shape in ((2, 128, 3), (128, 2, 3), (2, 2, 3)):
        pts = np.full(shape, 0.8, dtype=np.float32)
        mask = np.ones(shape[:2], dtype=bool)
        assert compute_pivot_depth(pts, mask) == pytest.approx(0.8, abs=1e-5)

    pts_outer = np.full((16, 16, 3), 2.5, dtype=np.float32)
    mask_outer = np.ones((16, 16), dtype=bool)
    mask_outer[4:12, 4:12] = False
    assert compute_pivot_depth(pts_outer, mask_outer) == pytest.approx(2.5)

    all_invalid = np.zeros((16, 16), dtype=bool)
    fallback = compute_pivot_depth(pts_outer, all_invalid)
    assert np.isfinite(fallback) and fallback >= 0.1

    with pytest.raises(ValueError):
        compute_pivot_depth(np.zeros((10, 3), dtype=np.float32), all_invalid)
    with pytest.raises(ValueError):
        compute_pivot_depth(pts_outer, np.zeros((8, 8), dtype=bool))


def test_orbit_poses_target_pivot_and_stay_in_front_of_scene() -> None:
    poses = generate_orbit_poses(
        pivot_depth=0.25, angle_deg=20.0, num_views=12, round_idx=1
    )
    assert len(poses) == 12
    pivot = np.array([0.0, 0.0, 0.25, 1.0], dtype=np.float32)
    for pose in poses:
        w2c = pose.world_to_cam
        assert w2c.shape == (4, 4)
        assert w2c.dtype == np.float32
        rot = w2c[:3, :3]
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-4)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-4)
        cam_pivot = w2c @ pivot
        assert cam_pivot[2] > 0.05
        assert abs(cam_pivot[0]) < 1e-4 and abs(cam_pivot[1]) < 1e-4
        assert 0.0 <= pose.angle_deg <= 20.5


def test_orbit_poses_shallow_pivot_extreme_angles_and_round_phase() -> None:
    shallow_poses = generate_orbit_poses(
        pivot_depth=0.01, angle_deg=85.0, num_views=8, round_idx=1
    )
    safe_pivot = np.array([0.0, 0.0, 0.1, 1.0], dtype=np.float32)
    for pose in shallow_poses:
        w2c = pose.world_to_cam
        assert np.isfinite(w2c).all()
        assert np.linalg.det(w2c[:3, :3]) == pytest.approx(1.0, abs=1e-4)
        cam_pivot = w2c @ safe_pivot
        assert cam_pivot[2] > 0.05
        assert abs(cam_pivot[0]) < 1e-4 and abs(cam_pivot[1]) < 1e-4

    round1 = generate_orbit_poses(2.0, 15.0, num_views=6, round_idx=1)
    round2 = generate_orbit_poses(2.0, 15.0, num_views=6, round_idx=2)
    assert not np.allclose(round1[0].world_to_cam, round2[0].world_to_cam)

    zero_tilt = generate_orbit_poses(2.0, 0.0, num_views=4, round_idx=1)
    assert all(p.angle_deg == pytest.approx(0.0, abs=1e-4) for p in zero_tilt)

    with pytest.raises(ValueError):
        generate_orbit_poses(1.0, 20.0, num_views=0, round_idx=1)
    with pytest.raises(ValueError):
        generate_orbit_poses(1.0, -5.0, num_views=4, round_idx=1)
    with pytest.raises(ValueError):
        generate_orbit_poses(float("nan"), 20.0, num_views=4, round_idx=1)


def test_ssim_and_photometric_losses_behave_correctly() -> None:
    torch.manual_seed(0)
    img = torch.rand(1, 3, 32, 32)
    assert float(ssim_loss(img, img)) == pytest.approx(0.0, abs=1e-5)

    pred = (img + 0.2).clamp(0.0, 1.0).requires_grad_(True)
    loss = photometric_loss(pred, img)
    assert float(loss) > 0.05
    loss.backward()  # type: ignore[no-untyped-call]
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    small = torch.rand(2, 3, 8, 8)
    assert float(ssim_loss(small, small)) == pytest.approx(0.0, abs=1e-5)


def test_photometric_loss_spatial_mask() -> None:
    torch.manual_seed(1)
    target = torch.rand(1, 3, 24, 24)
    pred = target.clone()
    pred[:, :, :4, :4] = 1.0 - target[:, :, :4, :4]

    tight_mask = torch.ones(1, 1, 24, 24)
    tight_mask[:, :, :4, :4] = 0.0
    l1_only = photometric_loss(pred, target, lambda_ssim=0.0, mask=tight_mask)
    assert float(l1_only) == pytest.approx(0.0, abs=1e-6)

    unmasked = photometric_loss(pred, target, lambda_ssim=0.2)
    masked_tight = photometric_loss(
        pred, target, lambda_ssim=0.2, mask=tight_mask
    )
    assert float(masked_tight) < float(unmasked)

    halo_mask = torch.ones(1, 1, 24, 24)
    halo_mask[:, :, :10, :10] = 0.0
    masked_halo = photometric_loss(
        pred, target, lambda_ssim=0.2, mask=halo_mask
    )
    assert float(masked_halo) == pytest.approx(0.0, abs=1e-5)

    zero_mask = torch.zeros(1, 1, 24, 24)
    zero_loss = photometric_loss(pred, target, mask=zero_mask)
    assert float(zero_loss) == pytest.approx(0.0)


def test_depth_anchor_loss_huber_and_masking() -> None:
    target = torch.full((8, 8), 2.0)
    target[0, 0] = float("nan")
    valid = torch.ones((8, 8), dtype=torch.bool)
    valid[0, 0] = False

    rendered = torch.full((8, 8), 2.0, requires_grad=True)
    assert float(depth_anchor_loss(rendered, target, valid)) == pytest.approx(
        0.0
    )

    perturbed = torch.full((8, 8), 2.0, requires_grad=True)
    with torch.no_grad():
        shifted = perturbed.clone()
        shifted[1, 1] = 10.0
    shifted.requires_grad_(True)
    loss = depth_anchor_loss(shifted, target, valid)
    loss.backward()  # type: ignore[no-untyped-call]
    assert float(loss) > 0.0
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()
    assert float(shifted.grad[1, 1]) == pytest.approx(1.0 / 63.0, rel=1e-4)

    no_valid = depth_anchor_loss(
        rendered, target, torch.zeros((8, 8), dtype=torch.bool)
    )
    assert float(no_valid) == pytest.approx(0.0)

    bad_rendered = torch.full((4, 4), 1.0)
    bad_rendered[0, 0] = float("nan")
    bad_rendered[0, 1] = float("inf")
    bad_rendered.requires_grad_(True)
    empty_loss = depth_anchor_loss(
        bad_rendered,
        torch.ones((4, 4)),
        torch.zeros((4, 4), dtype=torch.bool),
    )
    empty_loss.backward()  # type: ignore[no-untyped-call]
    assert float(empty_loss) == pytest.approx(0.0)
    assert bad_rendered.grad is not None
    assert torch.isfinite(bad_rendered.grad).all()
    assert torch.all(bad_rendered.grad == 0.0)


def test_scale_anisotropy_and_sh_reg_penalize_outliers() -> None:
    spiky = torch.tensor([[0.0, -5.0, -5.0]], requires_grad=True)
    loss = scale_anisotropy_loss(spiky, max_ratio=5.0, max_scale=0.5)
    loss.backward()  # type: ignore[no-untyped-call]
    assert float(loss) > 0.0 and spiky.grad is not None

    isotropic_small = torch.full((4, 3), -4.0)
    assert float(scale_anisotropy_loss(isotropic_small)) == pytest.approx(0.0)

    oversized = torch.zeros((4, 3))
    assert float(scale_anisotropy_loss(oversized, max_scale=0.5)) == (
        pytest.approx(0.5)
    )
    assert float(scale_anisotropy_loss(torch.empty((0, 3)))) == pytest.approx(
        0.0
    )

    sh_n = torch.ones((10, 15, 3))
    assert float(sh_regularization_loss(sh_n)) == pytest.approx(1.0)
    assert float(sh_regularization_loss(torch.empty((10, 0, 3)))) == (
        pytest.approx(0.0)
    )
