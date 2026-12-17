"""Unit tests for Stage 4 inter-round depth-lifted disocclusion hole seeding."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gs_refine.cameras import generate_orbit_poses
from gs_refine.config import (
    CameraPose,
    GaussianParams,
    NovelRender,
    RefineConfig,
)
from gs_refine.geom import MogeGeometryModel
from gs_refine.init import rgb_to_sh0
from gs_refine.seeding import (
    SeedHoleRequest,
    align_inverse_depth,
    detect_hole_mask,
    seed_hole_gaussians,
)


def _dummy_params(
    n: int = 10,
    sh_degree: int = 3,
    requires_grad: bool = False,
) -> GaussianParams:
    k_rest = (sh_degree + 1) ** 2 - 1
    means = torch.zeros((n, 3), dtype=torch.float32)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n, dtype=torch.float32)
    log_scales = torch.full((n, 3), -4.0, dtype=torch.float32)
    opacity_logits = torch.full((n,), 2.0, dtype=torch.float32)
    sh0 = torch.zeros((n, 1, 3), dtype=torch.float32)
    sh_n = torch.full((n, k_rest, 3), 0.25, dtype=torch.float32)
    if requires_grad:
        means.requires_grad_(True)
        quats.requires_grad_(True)
        log_scales.requires_grad_(True)
        opacity_logits.requires_grad_(True)
        sh0.requires_grad_(True)
        sh_n.requires_grad_(True)
    return GaussianParams(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacity_logits=opacity_logits,
        sh0=sh0,
        sh_n=sh_n,
    )


def _planar_points(
    height: int, width: int, z: float, focal_px: float
) -> NDArray[np.float32]:
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / focal_px
    v = (np.arange(height, dtype=np.float32) + 0.5 - height * 0.5) / focal_px
    gx, gy = np.meshgrid(u, v)
    z_map = np.full((height, width), z, dtype=np.float32)
    return np.asarray(
        np.stack([gx * z_map, gy * z_map, z_map], axis=-1), dtype=np.float32
    )


def _dummy_novel_render_with_hole(
    height: int = 32,
    width: int = 32,
    pose: CameraPose | None = None,
    with_fixed: bool = True,
) -> NovelRender:
    if pose is None:
        pose = CameraPose(
            world_to_cam=np.eye(4, dtype=np.float32),
            angle_deg=0.0,
            name="identity",
        )
    alpha = np.full((height, width), 0.95, dtype=np.float32)
    alpha[:4, :8] = 0.2  # 32 / 1024 = 3.125% >= 0.5% hole pixels
    depth = np.full((height, width), 2.5, dtype=np.float32)
    depth[:, width // 2 :] = 5.0
    rgb = np.full((height, width, 3), 100, dtype=np.uint8)
    fixed = None
    if with_fixed:
        fixed = np.full((height, width, 3), 64, dtype=np.uint8)
        fixed[:4, :8] = np.array([200, 120, 40], dtype=np.uint8)
    return NovelRender(
        pose=pose,
        rgb=rgb,
        depth=depth,
        alpha=alpha,
        fixed_rgb=fixed,
    )


class _FakeMoge(MogeGeometryModel):
    def __init__(
        self,
        affine_scale: float = 0.5,
        affine_shift: float = 0.1,
        raise_on_predict: bool = False,
    ) -> None:
        super().__init__()
        self.predict_calls = 0
        self.unloaded = False
        self._scale = affine_scale
        self._shift = affine_shift
        self._raise = raise_on_predict

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del device
        self.predict_calls += 1
        if self._raise:
            raise RuntimeError("MoGe inference failure")
        h, w = rgb.shape[:2]
        true_z = np.full((h, w), 2.5, dtype=np.float32)
        true_z[:, w // 2 :] = 5.0
        moge_z = 1.0 / (self._scale * (1.0 / true_z) + self._shift)
        pts = _planar_points(h, w, z=1.0, focal_px=focal_px)
        pts[..., 0] *= moge_z
        pts[..., 1] *= moge_z
        pts[..., 2] = moge_z
        nrm = np.broadcast_to(
            np.array([0.0, 0.0, -1.0], dtype=np.float32), (h, w, 3)
        ).copy()
        return pts, nrm

    def unload(self) -> None:
        self.unloaded = True


def test_detect_hole_mask_threshold_and_nonfinite() -> None:
    alpha = np.array(
        [[0.0, 0.49, 0.5], [0.51, 1.0, float("nan")]], dtype=np.float32
    )
    mask = detect_hole_mask(alpha, threshold=0.5)
    expected = np.array([[True, True, False], [False, False, False]])
    assert mask.dtype == bool
    assert np.array_equal(mask, expected)

    custom = detect_hole_mask(alpha, threshold=0.51)
    assert custom[0, 2] and not custom[1, 0]

    with pytest.raises(ValueError, match="2D"):
        detect_hole_mask(np.zeros((2, 2, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        detect_hole_mask(alpha, threshold=float("nan"))


def test_align_inverse_depth_recovers_affine_scale_shift() -> None:
    true_z = np.full((32, 32), 2.5, dtype=np.float32)
    true_z[:, 16:] = 5.0
    moge_z = 1.0 / (0.5 * (1.0 / true_z) + 0.1)
    conf = np.ones((32, 32), dtype=bool)
    aligned = align_inverse_depth(moge_z, true_z, conf)
    assert aligned is not None
    assert aligned.dtype == np.float32
    assert np.allclose(aligned, true_z, rtol=1e-2)


def test_align_inverse_depth_clamps_far_horizon_and_handles_outliers() -> None:
    rng = np.random.default_rng(7)
    true_z = np.full((32, 32), 2.0, dtype=np.float32)
    true_z[:, 16:] = 4.0
    moge_z = 1.0 / (0.5 * (1.0 / true_z) + 0.1)
    rendered_z = true_z.copy()
    # Corrupt ~8% of confident rendered depths with strong outliers.
    outlier_mask = rng.random((32, 32)) < 0.08
    rendered_z[outlier_mask] = 0.2
    conf = np.ones((32, 32), dtype=bool)
    # Mark one non-confident corner pixel as super-far in MoGe (inv_aligned<0).
    conf[0, 0] = False
    moge_z[0, 0] = 50.0
    aligned = align_inverse_depth(moge_z, rendered_z, conf)
    assert aligned is not None
    assert float(aligned[0, 0]) == pytest.approx(2.0 * 4.0, rel=1e-3)
    assert float(aligned[16, 4]) == pytest.approx(2.0, rel=2e-2)
    assert float(aligned[16, 24]) == pytest.approx(4.0, rel=2e-2)


def test_align_inverse_depth_constant_depth_and_nan_moge() -> None:
    rendered_z = np.full((16, 16), 3.0, dtype=np.float32)
    moge_z = np.full((16, 16), 6.0, dtype=np.float32)
    moge_z[0, 0] = np.nan
    conf = np.ones((16, 16), dtype=bool)
    conf[0, 0] = False
    aligned = align_inverse_depth(moge_z, rendered_z, conf)
    assert aligned is not None
    assert np.isnan(aligned[0, 0])
    assert np.allclose(aligned[1:, :], 3.0, rtol=1e-3)


def test_align_inverse_depth_returns_none_when_too_few_confident_pixels() -> (
    None
):
    z = np.ones((20, 20), dtype=np.float32)
    conf = np.zeros((20, 20), dtype=bool)
    conf[0, :5] = True  # 1.25% < 5%
    assert align_inverse_depth(z, z, conf) is None

    # >= 5% in mask, but invalid depths reduce valid confident ratio < 5%.
    conf_bad = np.ones((20, 20), dtype=bool)
    bad_z = np.full((20, 20), -1.0, dtype=np.float32)
    bad_z[0, :10] = 2.0  # 2.5% < 5%
    assert align_inverse_depth(z, bad_z, conf_bad) is None


def test_align_inverse_depth_returns_none_on_negative_slope() -> None:
    rendered_z = np.full((16, 16), 2.0, dtype=np.float32)
    rendered_z[:, 8:] = 4.0
    moge_z = np.full((16, 16), 4.0, dtype=np.float32)
    moge_z[:, 8:] = 2.0
    conf = np.ones((16, 16), dtype=bool)
    assert align_inverse_depth(moge_z, rendered_z, conf) is None


def test_seed_hole_gaussians_skips_small_holes_and_none_fixed_rgb() -> None:
    params = _dummy_params(n=20, sh_degree=3)
    cfg = RefineConfig(max_splats=200, sh_degree=3)
    moge = _FakeMoge()

    small_hole = _dummy_novel_render_with_hole(32, 32)
    small_alpha = np.full((32, 32), 0.95, dtype=np.float32)
    small_alpha[0, :4] = 0.1  # 4 / 1024 = 0.39% < 0.5%
    small_render = NovelRender(
        pose=small_hole.pose,
        rgb=small_hole.rgb,
        depth=small_hole.depth,
        alpha=small_alpha,
        fixed_rgb=small_hole.fixed_rgb,
    )
    no_fixed_render = _dummy_novel_render_with_hole(32, 32, with_fixed=False)

    updated, added = seed_hole_gaussians(
        SeedHoleRequest(
            renders=[small_render, no_fixed_render],
            params=params,
            focal_px=50.0,
            moge=moge,
            config=cfg,
            device=torch.device("cpu"),
        )
    )
    assert added == 0
    assert updated.means.shape[0] == 20
    assert moge.predict_calls == 0
    assert not moge.unloaded


def test_seed_hole_gaussians_respects_max_splats_headroom() -> None:
    params = _dummy_params(n=95, sh_degree=3)
    cfg = RefineConfig(max_splats=100, sh_degree=3)
    moge = _FakeMoge()
    cpu = torch.device("cpu")
    render = _dummy_novel_render_with_hole()
    updated, added = seed_hole_gaussians(
        SeedHoleRequest([render], params, 50.0, moge, cfg, cpu)
    )
    assert added == 5 and updated.means.shape[0] == 100
    assert updated.sh_n.shape == (100, 15, 3)
    assert torch.allclose(
        updated.sh_n[95:], torch.zeros((5, 15, 3), dtype=torch.float32)
    )
    assert torch.allclose(
        updated.opacity_logits[95:],
        torch.full((5,), math.log(0.8 / 0.2), dtype=torch.float32),
        atol=1e-5,
    )
    assert moge.unloaded

    moge_zero = _FakeMoge()
    same, added_zero = seed_hole_gaussians(
        SeedHoleRequest([render], updated, 50.0, moge_zero, cfg, cpu)
    )
    assert added_zero == 0 and same.means.shape[0] == 100
    assert moge_zero.predict_calls == 0


def test_seed_hole_gaussians_world_space_unprojection_non_identity_pose() -> (
    None
):
    pose = generate_orbit_poses(
        pivot_depth=3.0, angle_deg=20.0, num_views=4, round_idx=1
    )[0]
    render = _dummy_novel_render_with_hole(32, 32, pose=pose, with_fixed=True)
    params = _dummy_params(n=4, sh_degree=0, requires_grad=True)
    moge = _FakeMoge()
    updated, added = seed_hole_gaussians(
        SeedHoleRequest(
            renders=[render],
            params=params,
            focal_px=50.0,
            moge=moge,
            config=RefineConfig(max_splats=500, sh_degree=0),
            device=torch.device("cpu"),
        )
    )
    assert added == 32 and updated.means.shape == (36, 3)
    assert updated.sh_n.shape == (36, 0, 3)
    assert updated.means.requires_grad and updated.means.is_leaf
    assert moge.predict_calls == 1 and moge.unloaded

    seeded_means = updated.means[4:].detach().numpy()
    w2c = pose.world_to_cam
    pts_cam = (w2c[:3, :3] @ seeded_means.T).T + w2c[:3, 3]
    ys, xs = np.nonzero(render.alpha < 0.5)
    proj_x = 50.0 * (pts_cam[:, 0] / pts_cam[:, 2]) + 15.5
    proj_y = 50.0 * (pts_cam[:, 1] / pts_cam[:, 2]) + 15.5
    assert np.allclose(pts_cam[:, 2], 2.5, atol=1e-4)
    assert np.allclose(proj_x, xs, atol=1e-4)
    assert np.allclose(proj_y, ys, atol=1e-4)
    assert render.fixed_rgb is not None
    exp_rgb = torch.from_numpy(render.fixed_rgb[ys, xs].astype(np.float32))
    assert torch.allclose(
        updated.sh0[4:, 0, :], rgb_to_sh0(exp_rgb / 255.0), atol=1e-5
    )


def test_seed_hole_gaussians_world_space_quaternion_orientation() -> None:
    pose = generate_orbit_poses(
        pivot_depth=3.0, angle_deg=20.0, num_views=4, round_idx=1
    )[0]
    render = _dummy_novel_render_with_hole(32, 32, pose=pose, with_fixed=True)
    updated, added = seed_hole_gaussians(
        SeedHoleRequest(
            renders=[render],
            params=_dummy_params(n=2, sh_degree=3),
            focal_px=50.0,
            moge=_FakeMoge(),
            config=RefineConfig(max_splats=500, sh_degree=3),
            device=torch.device("cpu"),
        )
    )
    assert added == 32
    seeded_means = updated.means[2:].detach().numpy()
    seeded_quats = updated.quats[2:].detach().numpy()
    mats = Rotation.from_quat(seeded_quats[:, [1, 2, 3, 0]]).as_matrix()
    cam_pos = np.linalg.inv(pose.world_to_cam)[:3, 3]
    dots = np.sum(mats[:, :, 2] * (seeded_means - cam_pos[None, :]), axis=-1)
    assert np.all(dots < 0.0)


def test_seed_hole_gaussians_unloads_moge_when_alignment_fails() -> None:
    alpha = np.full((20, 20), 0.7, dtype=np.float32)
    alpha[:4, :] = 0.2  # 20% holes
    alpha[4, :5] = 0.9  # 1.25% confident < 5%
    render = NovelRender(
        pose=CameraPose(np.eye(4, dtype=np.float32), 0.0, "low_conf"),
        rgb=np.zeros((20, 20, 3), dtype=np.uint8),
        depth=np.ones((20, 20), dtype=np.float32),
        alpha=alpha,
        fixed_rgb=np.zeros((20, 20, 3), dtype=np.uint8),
    )
    moge = _FakeMoge()
    updated, added = seed_hole_gaussians(
        SeedHoleRequest(
            renders=[render],
            params=_dummy_params(n=5, sh_degree=1),
            focal_px=40.0,
            moge=moge,
            config=RefineConfig(max_splats=200, sh_degree=1),
            device=torch.device("cpu"),
        )
    )
    assert added == 0 and updated.means.shape[0] == 5
    assert moge.predict_calls == 1 and moge.unloaded


def test_seed_hole_gaussians_unloads_moge_when_predict_errors() -> None:
    moge_err = _FakeMoge(raise_on_predict=True)
    with pytest.raises(RuntimeError, match="MoGe inference failure"):
        seed_hole_gaussians(
            SeedHoleRequest(
                renders=[_dummy_novel_render_with_hole()],
                params=_dummy_params(n=5, sh_degree=1),
                focal_px=40.0,
                moge=moge_err,
                config=RefineConfig(max_splats=200, sh_degree=1),
                device=torch.device("cpu"),
            )
        )
    assert moge_err.unloaded


class _GrazingMoge(MogeGeometryModel):
    def __init__(self) -> None:
        super().__init__()
        self.unloaded = False

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del device
        h, w = rgb.shape[:2]
        pts = _planar_points(h, w, z=2.0, focal_px=focal_px)
        nrm = np.broadcast_to(
            np.array([0.995, 0.0, -0.1], dtype=np.float32), (h, w, 3)
        ).copy()
        return pts, nrm

    def unload(self) -> None:
        self.unloaded = True


def test_seed_hole_gaussians_grazing_stretch_in_novel_camera() -> None:
    pose_a = generate_orbit_poses(
        pivot_depth=2.0, angle_deg=25.0, num_views=2, round_idx=1
    )[0]
    render_a = _dummy_novel_render_with_hole(32, 32, pose=pose_a)
    moge_graz = _GrazingMoge()
    updated, added = seed_hole_gaussians(
        SeedHoleRequest(
            renders=[render_a],
            params=_dummy_params(n=2, sh_degree=2),
            focal_px=50.0,
            moge=moge_graz,
            config=RefineConfig(max_splats=200, sh_degree=2),
            device=torch.device("cpu"),
        )
    )
    assert added == 32 and moge_graz.unloaded
    scales = torch.exp(updated.log_scales[2:])
    assert torch.all(scales[:, 0] > scales[:, 1] * 2.0)


def test_seed_hole_gaussians_multiview_even_subsample_and_one_headroom() -> (
    None
):
    pose_a, pose_b = generate_orbit_poses(2.0, 25.0, 2, round_idx=1)
    render_a = _dummy_novel_render_with_hole(32, 32, pose=pose_a)
    render_b = _dummy_novel_render_with_hole(32, 32, pose=pose_b)
    assert render_a.fixed_rgb is not None and render_b.fixed_rgb is not None
    render_a.fixed_rgb[:4, :8] = np.array([255, 0, 0], dtype=np.uint8)
    render_b.fixed_rgb[:4, :8] = np.array([0, 0, 255], dtype=np.uint8)
    skipped = _dummy_novel_render_with_hole(32, 32, with_fixed=False)

    moge_multi = _FakeMoge()
    params_cap = _dummy_params(n=90, sh_degree=2)
    cpu = torch.device("cpu")
    sub_updated, sub_added = seed_hole_gaussians(
        SeedHoleRequest(
            [render_a, skipped, render_b],
            params_cap,
            50.0,
            moge_multi,
            RefineConfig(max_splats=100, sh_degree=2),
            cpu,
        )
    )
    assert moge_multi.predict_calls == 2 and moge_multi.unloaded
    assert sub_added == 10 and sub_updated.means.shape[0] == 100
    assert torch.any(sub_updated.sh0[90:, 0, 0] > 0.5)
    assert torch.any(sub_updated.sh0[90:, 0, 2] > 0.5)

    one_updated, one_added = seed_hole_gaussians(
        SeedHoleRequest(
            [render_a],
            params_cap,
            50.0,
            _FakeMoge(),
            RefineConfig(max_splats=91, sh_degree=2),
            cpu,
        )
    )
    assert one_added == 1 and one_updated.means.shape[0] == 91


def test_seed_hole_gaussians_validation_errors() -> None:
    params = _dummy_params(n=5, sh_degree=3)
    cfg = RefineConfig(max_splats=20, sh_degree=3)
    moge = _FakeMoge()
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="focal_px"):
        seed_hole_gaussians(SeedHoleRequest([], params, 0.0, moge, cfg, cpu))
    with pytest.raises(ValueError, match="sh_degree"):
        seed_hole_gaussians(
            SeedHoleRequest(
                [], params, 50.0, moge, RefineConfig(sh_degree=4), cpu
            )
        )
    with pytest.raises(ValueError, match="inconsistent"):
        seed_hole_gaussians(
            SeedHoleRequest(
                [], _dummy_params(n=5, sh_degree=1), 50.0, moge, cfg, cpu
            )
        )
    bad_pose = CameraPose(np.zeros((4, 4), dtype=np.float32), 0.0, "singular")
    bad_render = _dummy_novel_render_with_hole(32, 32, pose=bad_pose)
    with pytest.raises(ValueError, match="invertible"):
        seed_hole_gaussians(
            SeedHoleRequest([bad_render], params, 50.0, moge, cfg, cpu)
        )
    assert moge.unloaded
    with pytest.raises(ValueError, match="shape"):
        align_inverse_depth(
            np.ones((4, 4), dtype=np.float32),
            np.ones((4, 5), dtype=np.float32),
            np.ones((4, 4), dtype=bool),
        )
