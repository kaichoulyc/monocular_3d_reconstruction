"""Tests for MoGe-2 foreground geometry, depth alignment, and 3DGS lifting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import torch

from sharp_studio.layered.foreground import (
    ForegroundConfig,
    ForegroundGeometryModel,
    ForegroundLiftInput,
    align_foreground_depth,
    decontaminate_edge_colors,
    lift_foreground_gaussians,
    normals_to_quaternions,
)
from sharp_studio.model import model_sources


def _quat_rotate_z(quats: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Rotate +Z = (0, 0, 1) by (N, 4) (w, x, y, z) quaternions."""
    w = quats[:, 0]
    x = quats[:, 1]
    y = quats[:, 2]
    z = quats[:, 3]
    rx = 2.0 * (x * z + w * y)
    ry = 2.0 * (y * z - w * x)
    rz = 1.0 - 2.0 * (x * x + y * y)
    return np.stack([rx, ry, rz], axis=-1).astype(np.float32)


def test_align_foreground_depth_distant_sky_guard() -> None:
    """Verify 25th-percentile ring ratio and [0.5, 2.0] clamp guard against sky."""
    height, width = 64, 64
    fg_points = np.zeros((height, width, 3), dtype=np.float32)
    fg_points[..., 2] = 1.5

    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[20:44, 20:44] = 1.0

    bg_depth = np.full((height, width), 1.8, dtype=np.float32)
    bg_depth[: height // 2, :] = 40.0

    aligned = align_foreground_depth(fg_points, alpha, bg_depth)
    fg_z = aligned[alpha > 0.5, 2]

    # Scale must be driven by the lower-25th percentile (~1.8 / 1.5 = 1.2),
    # clamped within [0.5, 2.0], never pushed toward 40.0.
    assert float(np.median(fg_z)) <= 1.8 * 2.0
    assert np.all(fg_z <= 3.0)
    assert np.all(fg_z >= 0.75)


def test_align_foreground_depth_in_front_of_background() -> None:
    """Verify aligned foreground Z is strictly <= bg_depth_map at fg pixels."""
    height, width = 48, 48
    fg_points = np.zeros((height, width, 3), dtype=np.float32)
    fg_points[..., 0] = 0.2
    fg_points[..., 1] = -0.1
    fg_points[..., 2] = 2.0

    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[12:36, 12:36] = 1.0
    # Foreground boundary overlaps slightly behind bg_depth_map (2.0 > 1.7).
    bg_depth = np.full((height, width), 2.0, dtype=np.float32)
    bg_depth[12:18, 12:36] = 1.7

    aligned = align_foreground_depth(fg_points, alpha, bg_depth)
    fg_mask = alpha > 0.02
    assert np.all(aligned[fg_mask, 2] <= bg_depth[fg_mask])
    # Ray direction X/Z should be preserved where Z was clamped.
    orig_ray_x = fg_points[fg_mask, 0] / fg_points[fg_mask, 2]
    new_ray_x = aligned[fg_mask, 0] / aligned[fg_mask, 2]
    assert np.allclose(new_ray_x, orig_ray_x, atol=1e-5)


def test_normals_to_quaternions_unit_and_aligned() -> None:
    """Verify identity for +Z and unit quaternions rotating +Z to normals."""
    normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 2.0, 3.0],
            [-2.0, 1.0, -0.5],
        ],
        dtype=np.float32,
    )
    quats = normals_to_quaternions(normals)

    assert quats.shape == (6, 4)
    assert np.allclose(quats[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    norms = np.linalg.norm(quats, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    unit_normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    rotated_z = _quat_rotate_z(quats)
    assert np.allclose(rotated_z, unit_normals, atol=1e-5)


def test_lift_foreground_gaussians_ndc_and_color() -> None:
    """Verify Gaussians3D shapes, alpha filtering, linear RGB, and NDC coords."""
    height, width = 10, 20
    focal_px = 50.0
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[2, 4] = [255, 128, 0]
    rgb[5, 10] = [0, 255, 64]

    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[2, 4] = 0.8
    alpha[5, 10] = 0.5
    alpha[0, 0] = 0.01  # Below default alpha_threshold=0.02

    points_3d = np.zeros((height, width, 3), dtype=np.float32)
    points_3d[2, 4] = [0.3, -0.2, 2.0]
    points_3d[5, 10] = [-0.1, 0.4, 4.0]
    points_3d[0, 0] = [0.0, 0.0, 1.0]

    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 2] = 1.0

    config = ForegroundConfig(alpha_threshold=0.02)
    gaussians = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=rgb,
            alpha=alpha,
            points_3d=points_3d,
            normals=normals,
            focal_px=focal_px,
            config=config,
        )
    )

    n_valid = 2
    assert gaussians.mean_vectors.shape == (1, n_valid, 3)
    assert gaussians.singular_values.shape == (1, n_valid, 3)
    assert gaussians.quaternions.shape == (1, n_valid, 4)
    assert gaussians.colors.shape == (1, n_valid, 3)
    assert gaussians.opacities.shape == (1, n_valid)

    # Check NDC-scaled coordinates: (X*2*focal/W, Y*2*focal/H, Z)
    expected_pos = np.array(
        [
            [
                0.3 * 2.0 * focal_px / width,
                -0.2 * 2.0 * focal_px / height,
                2.0,
            ],
            [
                -0.1 * 2.0 * focal_px / width,
                0.4 * 2.0 * focal_px / height,
                4.0,
            ],
        ],
        dtype=np.float32,
    )
    assert np.allclose(
        gaussians.mean_vectors[0].numpy(), expected_pos, atol=1e-5
    )

    # Check linear RGB conversion for [255, 128, 0]
    srgb_val = 128.0 / 255.0
    expected_lin_g = ((srgb_val + 0.055) / 1.055) ** 2.4
    colors = gaussians.colors[0].numpy()
    assert np.isclose(colors[0, 0], 1.0, atol=1e-5)
    assert np.isclose(colors[0, 1], expected_lin_g, atol=1e-4)
    assert np.isclose(colors[0, 2], 0.0, atol=1e-6)
    assert np.all(gaussians.singular_values.numpy() > 0.0)


def test_decontaminate_edge_colors_preserves_solid_interior() -> None:
    """Verify solid interior pixels stay unchanged while edges are cleaned."""
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[4:12, 4:12] = [200, 100, 50]
    alpha = np.zeros((16, 16), dtype=np.float32)
    alpha[5:11, 5:11] = 1.0
    alpha[4, 4:12] = 0.4

    cleaned = decontaminate_edge_colors(rgb, alpha)
    assert cleaned.dtype == np.uint8
    assert cleaned.shape == rgb.shape
    assert np.array_equal(cleaned[5:11, 5:11], rgb[5:11, 5:11])


def test_foreground_geometry_model_predict_and_unload() -> None:
    """Verify ForegroundGeometryModel wraps MoGeModel.infer and unloads."""
    mock_moge = MagicMock()
    mock_moge.to.return_value = mock_moge
    mock_moge.eval.return_value = mock_moge
    mock_moge.infer.return_value = {
        "points": torch.zeros((8, 12, 3), dtype=torch.float32),
        "normal": torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(8, 12, 3),
    }

    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    model = ForegroundGeometryModel()
    with patch(
        "moge.model.v2.MoGeModel.from_pretrained", return_value=mock_moge
    ) as mock_load:
        points, normals = model.predict(
            rgb, focal_px=24.0, device=torch.device("cpu")
        )

    mock_load.assert_called_once_with("microsoft/moge-2-vitl-normal")
    assert points.shape == (8, 12, 3)
    assert normals.shape == (8, 12, 3)
    model.unload()


def test_lift_roundtrip_unproject_and_finite_ply(tmp_path: Path) -> None:
    """Verify unproject_gaussians recovers metric XYZ/scales and finite PLY."""
    height, width = 12, 24
    focal_px = 40.0
    rgb = np.full((height, width, 3), 200, dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[3, 5] = 1.0  # Test opaque alpha == 1.0 clamping for PLY export.

    points_3d = np.zeros((height, width, 3), dtype=np.float32)
    points_3d[3, 5] = [0.45, -0.25, 2.5]

    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[3, 5] = np.array([1.0, 1.0, 2.0], dtype=np.float32) / np.sqrt(6.0)

    cfg = ForegroundConfig(radius_factor=1.1, normal_thickness=0.15)
    gaussians_ndc = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=rgb,
            alpha=alpha,
            points_3d=points_3d,
            normals=normals,
            focal_px=focal_px,
            config=cfg,
        )
    )

    with model_sources():
        from sharp.utils.gaussians import save_ply, unproject_gaussians

    extrinsics = torch.eye(4, dtype=torch.float32)
    intrinsics = torch.tensor(
        [
            [focal_px, 0.0, width * 0.5, 0.0],
            [0.0, focal_px, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    unprojected = unproject_gaussians(
        gaussians_ndc, extrinsics, intrinsics, (width, height)
    )
    assert np.allclose(
        unprojected.mean_vectors[0, 0].numpy(), [0.45, -0.25, 2.5], atol=1e-4
    )
    r_xy = (2.5 / (2.0 * focal_px)) * cfg.radius_factor
    r_z = r_xy * cfg.normal_thickness
    expected_scales = np.array([r_xy, r_xy, r_z], dtype=np.float32)
    got_scales = np.sort(unprojected.singular_values[0, 0].numpy())[::-1]
    assert np.allclose(got_scales, expected_scales, rtol=1e-4)

    ply_path = tmp_path / "fg.ply"
    ply_data = save_ply(gaussians_ndc, focal_px, (height, width), ply_path)
    opacity_logits = np.asarray(ply_data["vertex"]["opacity"], dtype=np.float32)
    assert np.all(np.isfinite(opacity_logits))
