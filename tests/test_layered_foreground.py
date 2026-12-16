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
    clean_foreground_edge_depth,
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


def test_align_foreground_depth_stays_rigid_with_close_bg_outlier() -> None:
    """Verify close inpainted background spikes do not warp foreground Z."""
    height, width = 48, 48
    fg_points = np.zeros((height, width, 3), dtype=np.float32)
    fg_points[..., 0] = 0.2
    fg_points[..., 1] = -0.1
    fg_points[..., 2] = 2.0

    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[12:36, 12:36] = 1.0
    bg_depth = np.full((height, width), 2.4, dtype=np.float32)
    # Hallucinated close pillar inside foreground silhouette must not pull FG.
    bg_depth[16:28, 16:28] = 0.5

    aligned = align_foreground_depth(fg_points, alpha, bg_depth)
    fg_z = aligned[alpha > 0.02, 2]
    assert np.allclose(fg_z, fg_z[0], atol=1e-5)
    assert float(fg_z[0]) > 2.0


def test_clean_foreground_edge_depth_snaps_flying_rim_pixels() -> None:
    """Verify flying rim depths snap to nearest reliable interior FG depth."""
    height, width = 32, 32
    pts = np.zeros((height, width, 3), dtype=np.float32)
    pts[..., 0] = 0.2
    pts[..., 1] = -0.1
    pts[..., 2] = 10.0

    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[8:24, 8:24] = 1.0
    # Soft rim at y=7..8 and x=7..8 with flying background depth 25.0 m.
    alpha[7, 8:24] = 0.2
    pts[7:9, 8:24, 2] = 25.0
    pts[7:9, 8:24, 0] = 0.5
    pts[7:9, 8:24, 1] = -0.25

    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    normals[7:9, 8:24] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    clean_pts, clean_nrm = clean_foreground_edge_depth(pts, normals, alpha)
    # Rim pixels must snap back to 10.0 m while preserving ray (x/z, y/z).
    assert np.allclose(clean_pts[7:9, 8:24, 2], 10.0, atol=1e-4)
    assert np.allclose(
        clean_pts[7:9, 8:24, 0] / clean_pts[7:9, 8:24, 2],
        0.5 / 25.0,
        atol=1e-5,
    )
    assert np.allclose(clean_nrm[7:9, 8:24], [0.0, 0.0, 1.0], atol=1e-5)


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


def test_lift_foreground_gaussians_respects_custom_ndc_size() -> None:
    """Verify ndc_size lifts padded grids into original (W, H) NDC space."""
    orig_w, orig_h, pad = 20, 16, 4
    ext_w, ext_h = orig_w + 2 * pad, orig_h + 2 * pad
    focal_px = 40.0

    rgb = np.full((ext_h, ext_w, 3), 180, dtype=np.uint8)
    alpha = np.zeros((ext_h, ext_w), dtype=np.float32)
    # Interior right edge (x = pad + orig_w - 1) and outer right border.
    alpha[pad, pad + orig_w - 1] = 1.0
    alpha[pad, ext_w - 1] = 1.0

    points_3d = np.zeros((ext_h, ext_w, 3), dtype=np.float32)
    z = 2.0
    x_edge = 1.0 * z * orig_w / (2.0 * focal_px)
    x_border = 1.3 * z * orig_w / (2.0 * focal_px)
    points_3d[pad, pad + orig_w - 1] = [x_edge, 0.0, z]
    points_3d[pad, ext_w - 1] = [x_border, 0.0, z]

    normals = np.zeros((ext_h, ext_w, 3), dtype=np.float32)
    normals[..., 2] = 1.0

    gaussians_ndc = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=rgb,
            alpha=alpha,
            points_3d=points_3d,
            normals=normals,
            focal_px=focal_px,
            config=ForegroundConfig(alpha_threshold=0.5),
            ndc_size=(float(orig_w), float(orig_h)),
        )
    )
    pos = gaussians_ndc.mean_vectors[0].numpy()
    assert pos.shape == (2, 3)
    assert np.isclose(pos[0, 0] / pos[0, 2], 1.0, atol=1e-5)
    assert np.isclose(pos[1, 0] / pos[1, 2], 1.3, atol=1e-5)

    with model_sources():
        from sharp.utils.gaussians import unproject_gaussians

    intrinsics = torch.tensor(
        [
            [focal_px, 0.0, orig_w * 0.5, 0.0],
            [0.0, focal_px, orig_h * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    unproj = unproject_gaussians(
        gaussians_ndc,
        torch.eye(4, dtype=torch.float32),
        intrinsics,
        (orig_w, orig_h),
    )
    assert np.allclose(
        unproj.mean_vectors[0, 1].numpy(), [x_border, 0.0, z], atol=1e-4
    )


def test_lift_grazing_surface_stretches_disk_along_slope_only() -> None:
    """Verify grazing-angle disks stretch along slope while head-on stay 1x."""
    height, width = 8, 8
    focal_px = 40.0
    rgb = np.full((height, width, 3), 200, dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[2, 2] = 1.0  # Grazing floor pixel
    alpha[5, 5] = 1.0  # Head-on wall pixel

    points_3d = np.zeros((height, width, 3), dtype=np.float32)
    points_3d[2, 2] = [0.0, 0.5, 2.0]
    points_3d[5, 5] = [0.0, 0.0, 2.0]

    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[2, 2] = [0.0, -1.0, 0.0]
    normals[5, 5] = [0.0, 0.0, -1.0]

    cfg = ForegroundConfig(
        radius_factor=1.3,
        normal_thickness=0.15,
        max_grazing_stretch=4.0,
    )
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
        from sharp.utils.gaussians import unproject_gaussians

    intrinsics = torch.tensor(
        [
            [focal_px, 0.0, width * 0.5, 0.0],
            [0.0, focal_px, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    unproj = unproject_gaussians(
        gaussians_ndc,
        torch.eye(4, dtype=torch.float32),
        intrinsics,
        (width, height),
    )
    r_xy = (2.0 / (2.0 * focal_px)) * cfg.radius_factor
    r_z = r_xy * cfg.normal_thickness

    floor_scales = np.sort(unproj.singular_values[0, 0].numpy())[::-1]
    wall_scales = np.sort(unproj.singular_values[0, 1].numpy())[::-1]
    assert np.allclose(floor_scales, [4.0 * r_xy, r_xy, r_z], rtol=1e-4)
    assert np.allclose(wall_scales, [r_xy, r_xy, r_z], rtol=1e-4)


def test_lift_opacity_overlap_compensates_soft_edges_without_dimming_solid() -> (
    None
):
    """Verify opacity_overlap thins soft edges while keeping solid >= 0.95."""
    height, width = 8, 8
    rgb = np.full((height, width, 3), 200, dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[1, 1] = 0.25
    alpha[4, 4] = 1.0

    points_3d = np.zeros((height, width, 3), dtype=np.float32)
    points_3d[..., 2] = 2.0
    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    cfg = ForegroundConfig(opacity_overlap=2.5)
    gaussians = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=rgb,
            alpha=alpha,
            points_3d=points_3d,
            normals=normals,
            focal_px=40.0,
            config=cfg,
        )
    )
    opac = gaussians.opacities[0].numpy()
    expected_soft = 1.0 - (1.0 - 0.25) ** (1.0 / 2.5)
    assert np.isclose(opac[0], expected_soft, atol=1e-5)
    assert opac[0] < 0.25
    assert opac[1] > 0.95


def test_downsample_inputs_reconstructs_uniform_pinhole_grid() -> None:
    """Verify non-integer downsampling produces uniform projected spacing."""
    height, width = 293, 195
    focal_px = 600.0
    rgb = np.full((height, width, 3), 180, dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[80:220, 60:140] = 1.0

    x_ray = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / focal_px
    y_ray = (
        np.arange(height, dtype=np.float32) + 0.5 - height * 0.5
    ) / focal_px
    z_val = np.full((height, width), 2.0, dtype=np.float32)
    pts = np.stack(
        [z_val * x_ray[None, :], z_val * y_ray[:, None], z_val], axis=-1
    ).astype(np.float32)
    nrm = np.zeros((height, width, 3), dtype=np.float32)
    nrm[..., 2] = 1.0

    gaussians = lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=rgb,
            alpha=alpha,
            points_3d=pts,
            normals=nrm,
            focal_px=focal_px,
            config=ForegroundConfig(max_long_edge=153),
        )
    )
    pos = gaussians.mean_vectors[0].numpy()
    x_ndc = np.unique(np.round(pos[:, 0] / pos[:, 2], 5))
    y_ndc = np.unique(np.round(pos[:, 1] / pos[:, 2], 5))
    assert float(np.std(np.diff(x_ndc))) < 1e-4
    assert float(np.std(np.diff(y_ndc))) < 1e-4


def test_decontaminate_edge_colors_blends_by_alpha() -> None:
    """Verify edge decontamination weights color replacement by edge alpha."""
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[5:11, 5:11] = [200, 100, 50]
    alpha = np.zeros((16, 16), dtype=np.float32)
    alpha[5:11, 5:11] = 1.0
    alpha[4, 6:10] = 0.8
    alpha[3, 6:10] = 0.1

    cleaned = decontaminate_edge_colors(rgb, alpha)
    assert np.array_equal(cleaned[5:11, 5:11], rgb[5:11, 5:11])
    assert int(cleaned[4, 8, 0]) > 120
    assert int(cleaned[3, 8, 0]) < 40
