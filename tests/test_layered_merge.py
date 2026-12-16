"""Tests for layered Gaussian merging, budget packing, and pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from sharp_studio.layered.foreground import ForegroundConfig
from sharp_studio.layered.inpaint import compute_tilt_border_pad
from sharp_studio.layered.matting import MaskSettings
from sharp_studio.layered.merge import (
    RepackConfig,
    filter_bg_outside_mask,
    merge_gaussians,
    pack_budgeted_scene,
    pack_layered_scene,
    push_bg_behind_foreground,
    push_in_hole_bg_behind_fg,
    repack_layered_scene,
    rescale_ndc_gaussians,
    retain_layered_state,
)
from sharp_studio.layered.pipeline import (
    LayeredRunner,
    ReconstructRequest,
    _budget_fg_config,
    _estimate_bg_depth_map,
)
from sharp_studio.model import model_sources, read_image


def _make_gaussians(
    count: int,
    *,
    z_value: float = 2.0,
    scale_xy: float = 0.01,
    color_rgb: tuple[float, float, float] = (1.0, 0.0, 0.0),
    opacities: torch.Tensor | None = None,
) -> Any:
    """Create a synthetic Gaussians3D instance on CPU."""
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

    mean_vectors = torch.zeros((1, count, 3), dtype=torch.float32)
    mean_vectors[0, :, 0] = torch.linspace(-0.5, 0.5, count)
    mean_vectors[0, :, 2] = z_value

    singular_values = torch.full((1, count, 3), scale_xy, dtype=torch.float32)
    singular_values[0, :, 2] = scale_xy * 0.15

    quaternions = torch.zeros((1, count, 4), dtype=torch.float32)
    quaternions[0, :, 0] = 1.0

    colors = torch.zeros((1, count, 3), dtype=torch.float32)
    colors[0, :, 0] = color_rgb[0]
    colors[0, :, 1] = color_rgb[1]
    colors[0, :, 2] = color_rgb[2]

    if opacities is None:
        opacities_t = torch.full((1, count), 0.9, dtype=torch.float32)
    else:
        opacities_t = opacities.reshape(1, count).to(torch.float32)

    return Gaussians3D(
        mean_vectors=mean_vectors,
        singular_values=singular_values,
        quaternions=quaternions,
        colors=colors,
        opacities=opacities_t,
    )


def test_merge_gaussians_concatenates_for_ply() -> None:
    """Verify merge_gaussians concatenates all 5 Gaussians3D tensors."""
    fg = _make_gaussians(12, color_rgb=(1.0, 0.0, 0.0))
    bg = _make_gaussians(20, color_rgb=(0.0, 0.0, 1.0))

    merged = merge_gaussians(fg, bg)

    assert merged.mean_vectors.shape == (1, 32, 3)
    assert merged.singular_values.shape == (1, 32, 3)
    assert merged.quaternions.shape == (1, 32, 4)
    assert merged.colors.shape == (1, 32, 3)
    assert merged.opacities.shape == (1, 32)
    assert torch.allclose(merged.colors[0, :12], fg.colors[0])
    assert torch.allclose(merged.colors[0, 12:], bg.colors[0])


def test_pack_layered_scene_reserves_fg_budget_and_scales_radii(
    tmp_path: Path,
) -> None:
    """Verify 67% FG budget, spatial striding of hair splats, and scale."""
    fg_opacities = torch.full((1000,), 0.9, dtype=torch.float32)
    fg_opacities[:200] = 0.1
    fg = _make_gaussians(
        1000,
        z_value=1.5,
        scale_xy=0.01,
        color_rgb=(1.0, 0.0, 0.0),
        opacities=fg_opacities,
    )
    bg = _make_gaussians(
        1000,
        z_value=3.0,
        scale_xy=0.02,
        color_rgb=(0.0, 0.0, 1.0),
        opacities=torch.full((1000,), 0.95, dtype=torch.float32),
    )

    out_path = tmp_path / "scene.splat"
    meta = pack_layered_scene(
        fg,
        bg,
        out_path,
        limit=600,
        camera_xy=(1.0, 1.0),
    )

    assert meta["splats"] == 600
    assert out_path.is_file()

    raw = np.fromfile(out_path, dtype=np.uint8).reshape(-1, 32)
    assert len(raw) == 600

    floats = raw[:, :24].view("<f4").reshape(-1, 6)
    rgba = raw[:, 24:28]

    # Foreground splats are pure red (R > 200, B < 50).
    fg_mask = (rgba[:, 0] > 200) & (rgba[:, 2] < 50)
    expected_fg = round(600 * 0.67)
    assert int(fg_mask.sum()) == expected_fg

    # Low-opacity 0.1 hair splats (~26 uint8) must be retained via stride.
    fg_alphas = rgba[fg_mask, 3]
    assert np.any(fg_alphas <= 30)

    # In-plane scales (sx, sy) must be multiplied by sqrt(1000 / 402).
    expected_scale = 0.01 * math.sqrt(1000 / expected_fg)
    fg_scales_xy = floats[fg_mask, 3:5]
    assert np.allclose(fg_scales_xy, expected_scale, rtol=1e-4)


def test_layered_runner_reconstruct_calls_stages_in_order(
    tmp_path: Path,
) -> None:
    """Verify LayeredRunner runs stages in order and writes .splat and .pt."""
    source = tmp_path / "photo.png"
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(source)

    mask_path = tmp_path / "photo.mask.png"
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    matting = MagicMock()
    matting.predict.return_value = mask_arr

    inpainter = MagicMock()
    inpainter.inpaint.return_value = rgb.copy()

    foreground = MagicMock()
    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 1.5
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    foreground.predict.return_value = (pts, nrm)

    bg_gaussians = _make_gaussians(50, z_value=2.5, color_rgb=(0.0, 0.0, 1.0))
    sharp_predictor = MagicMock(return_value=bg_gaussians)

    runner = LayeredRunner(
        matting=matting,
        inpainter=inpainter,
        foreground=foreground,
    )

    seg_meta = runner.segment(
        source, tmp_path / "seg.mask.png", torch.device("cpu")
    )
    assert seg_meta["width"] == 64
    assert seg_meta["height"] == 64
    assert seg_meta["no_subject_detected"] is False
    matting.unload.assert_called_once()

    steps: list[str] = []
    phases: list[tuple[str, int]] = []
    splat_out = tmp_path / "scene.splat"
    request = ReconstructRequest(
        source=source,
        mask_path=mask_path,
        splat_out=splat_out,
        settings=MaskSettings(edge_grow=0, edge_feather=0, bg_model="sharp"),
        predictor_loader=lambda: (sharp_predictor, torch.device("cpu")),
        device=torch.device("cpu"),
        limit=500,
        publish=lambda phase, pct: phases.append((phase, pct)),
        step=steps.append,
    )
    meta = runner.reconstruct(request)

    assert steps == ["inpaint", "predict_bg", "predict_fg", "merge", "pack"]
    inpainter.inpaint.assert_called_once()
    inpainter.unload.assert_called_once()
    sharp_predictor.assert_called_once()
    foreground.predict.assert_called_once()
    foreground.unload.assert_called_once()

    assert splat_out.is_file()
    assert splat_out.with_suffix(".pt").is_file()
    assert meta["width"] == 64
    assert meta["height"] == 64
    assert meta["mode"] == "layered"
    assert meta["splats"] > 0
    assert set(meta["timings"].keys()) == {
        "inpaint",
        "predict_bg",
        "predict_fg",
        "predict",
        "merge",
        "pack",
    }


def test_estimate_bg_depth_map_applies_perspective_divide() -> None:
    """Verify _estimate_bg_depth_map divides NDC x/y by Z before pixel map."""
    bg = _make_gaussians(1, z_value=4.0)
    # In ML-SHARP NDC space, x_ndc = X_clip / Z. Setting mean_vectors = [2.0, -2.0, 4.0]
    # gives x_ndc = 0.5 -> px = (0.5 + 1) * 0.5 * 10 = 7.5 -> 8,
    # and y_ndc = -0.5 -> py = (-0.5 + 1) * 0.5 * 10 = 2.5 -> 2.
    bg.mean_vectors[0, 0] = torch.tensor([2.0, -2.0, 4.0], dtype=torch.float32)

    depth_map = _estimate_bg_depth_map(bg, height=11, width=11)
    assert depth_map[2, 8] == 4.0
    assert depth_map[10, 10] != 4.0 or float(np.median(depth_map)) == 4.0


def test_push_bg_behind_foreground_moves_all_close_splats_back() -> None:
    """Verify all close BG splats (in or outside hole) move behind FG."""
    bg = _make_gaussians(3, z_value=2.0)
    # Splat 0 inside hole at Z=2.0; Splat 1 outside hole at Z=2.0; Splat 2 far at Z=20.0.
    bg.mean_vectors[0, 0] = torch.tensor([0.5, -0.2, 2.0], dtype=torch.float32)
    bg.mean_vectors[0, 1] = torch.tensor([-1.8, -1.8, 2.0], dtype=torch.float32)
    bg.mean_vectors[0, 2] = torch.tensor([1.0, 1.0, 20.0], dtype=torch.float32)

    fg_points = np.zeros((32, 32, 3), dtype=np.float32)
    fg_points[..., 2] = 10.0
    hole_mask = np.zeros((32, 32), dtype=np.uint8)
    hole_mask[10:22, 10:22] = 255

    pushed = push_bg_behind_foreground(bg, fg_points, hole_mask)
    p0 = pushed.mean_vectors[0, 0].numpy()
    p1 = pushed.mean_vectors[0, 1].numpy()
    p2 = pushed.mean_vectors[0, 2].numpy()
    # Both close splats pushed behind 10.0 * 1.05 = 10.5 along same rays.
    assert p0[2] >= 10.5 - 1e-4
    assert p1[2] >= 10.5 - 1e-4
    assert math.isclose(p0[0] / p0[2], 0.5 / 2.0, rel_tol=1e-5)
    assert math.isclose(p1[0] / p1[2], -1.8 / 2.0, rel_tol=1e-5)
    # Far background splat at Z=20.0 remains untouched.
    assert np.allclose(p2, [1.0, 1.0, 20.0], atol=1e-5)


def test_pack_layered_scene_draws_background_before_foreground(
    tmp_path: Path,
) -> None:
    """Verify BG records are always serialized before FG records in .splat."""
    fg = _make_gaussians(1, z_value=2.0)
    # Off-center FG has larger squared radial distance than centered BG at Z=2.1.
    fg.mean_vectors[0, 0] = torch.tensor([3.0, 0.0, 2.0], dtype=torch.float32)
    fg.opacities[0, 0] = 0.9

    bg = _make_gaussians(1, z_value=2.1)
    bg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 2.1], dtype=torch.float32)
    bg.opacities[0, 0] = 0.4

    splat_out = tmp_path / "layered_order.splat"
    pack_layered_scene(fg, bg, splat_out, limit=10, camera_xy=(1.0, 1.0))

    raw = np.frombuffer(splat_out.read_bytes(), dtype=np.uint8).reshape(-1, 32)
    assert raw.shape == (2, 32)
    z_values = raw[:, :24].view("<f4").reshape(-1, 6)[:, 2]
    # Background (Z=2.1) must be drawn first, then foreground (Z=2.0).
    assert math.isclose(float(z_values[0]), 2.1, rel_tol=1e-5)
    assert math.isclose(float(z_values[1]), 2.0, rel_tol=1e-5)


def test_filter_bg_outside_mask_drops_cutout_splats() -> None:
    """Verify splats projecting inside cutout_mask are removed."""
    bg = _make_gaussians(2, z_value=2.0)
    bg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32)
    bg.mean_vectors[0, 1] = torch.tensor([-1.8, -1.8, 2.0], dtype=torch.float32)

    cutout = np.zeros((32, 32), dtype=np.uint8)
    cutout[10:22, 10:22] = 255
    filtered = filter_bg_outside_mask(bg, cutout)
    assert filtered.mean_vectors.shape[1] == 1
    assert np.allclose(
        filtered.mean_vectors[0, 0].numpy(), [-1.8, -1.8, 2.0], atol=1e-5
    )


def test_layered_runner_respects_no_inpaint_and_original_bg(
    tmp_path: Path,
) -> None:
    """Verify inpaint_bg=False blacks out subject and filters cutout BG."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    bg_gaussians = _make_gaussians(4, z_value=1.5)
    # First 2 splats project inside center cutout; last 2 outside at (-0.9, -0.9) NDC.
    bg_gaussians.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 1.5])
    bg_gaussians.mean_vectors[0, 1] = torch.tensor([0.1, 0.1, 1.5])
    bg_gaussians.mean_vectors[0, 2] = torch.tensor([-1.35, -1.35, 1.5])
    bg_gaussians.mean_vectors[0, 3] = torch.tensor([1.35, 1.35, 1.5])
    sharp_predictor = MagicMock(return_value=bg_gaussians)

    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 5.0
    normals = np.zeros((64, 64, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.return_value = (pts, normals)

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "out.splat"
    meta = runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=False,
                push_bg_behind=False,
                bg_model="sharp",
            ),
            predictor_loader=lambda: (sharp_predictor, torch.device("cpu")),
            device=torch.device("cpu"),
            limit=500,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    inpainter.inpaint.assert_not_called()
    assert meta["timings"]["inpaint"] == 0.0
    sharp_tensor = sharp_predictor.call_args.args[0]
    # Center of sharp_tensor (inside subject cutout) must be blacked out.
    center_val = float(sharp_tensor[0, :, 768, 768].abs().max())
    assert center_val == 0.0
    saved = torch.load(
        splat_out.with_suffix(".pt"), map_location="cpu", weights_only=True
    )
    # 2 in-cutout BG splats were removed; 2 outside BG splats keep original Z=1.5.
    assert meta["bg_splats"] == 2
    assert np.allclose(saved[0][0, -2:, 2].numpy(), 1.5, atol=1e-4)


def test_layered_runner_moge_bg_skips_sharp_predictor(
    tmp_path: Path,
) -> None:
    """Verify bg_model='moge' skips ML-SHARP and uses 1 MoGe pass if no inpaint."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    predictor_loader = MagicMock()
    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 5.0
    pts[:16, :, 2] = 12.0
    normals = np.zeros((64, 64, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.return_value = (pts, normals)

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "moge_bg.splat"
    meta = runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=False,
                push_bg_behind=True,
                bg_model="moge",
            ),
            predictor_loader=predictor_loader,
            device=torch.device("cpu"),
            limit=500,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    predictor_loader.assert_not_called()
    inpainter.inpaint.assert_not_called()
    foreground.predict.assert_called_once()
    foreground.unload.assert_called_once()
    assert meta["fg_splats"] > 0
    assert meta["bg_splats"] > 0


def test_repack_layered_scene_toggles_bg_depth(tmp_path: Path) -> None:
    """Verify retain_layered_state + repack_layered_scene toggles BG Z."""
    fg = _make_gaussians(2, z_value=5.0)
    raw_bg = _make_gaussians(2, z_value=2.0)
    layers_path = tmp_path / "scene.layers.pt"
    splat_out = tmp_path / "scene.splat"
    stale_ply = splat_out.with_suffix(".ply")
    stale_ply.write_bytes(b"stale")

    retain_layered_state(fg, raw_bg, far_z=8.0, path=layers_path)

    meta_behind = repack_layered_scene(
        layers_path,
        splat_out,
        RepackConfig(dims=(64, 64, 50.0), limit=100, push_bg_behind=True),
    )
    assert meta_behind["push_bg_behind"] is True
    assert not stale_ply.exists()
    pt_behind = torch.load(
        splat_out.with_suffix(".pt"), map_location="cpu", weights_only=True
    )
    assert np.allclose(pt_behind[0][0, -2:, 2].numpy(), 8.0, atol=1e-4)

    meta_orig = repack_layered_scene(
        layers_path,
        splat_out,
        RepackConfig(dims=(64, 64, 50.0), limit=100, push_bg_behind=False),
    )
    assert meta_orig["push_bg_behind"] is False
    pt_orig = torch.load(
        splat_out.with_suffix(".pt"), map_location="cpu", weights_only=True
    )
    assert np.allclose(pt_orig[0][0, -2:, 2].numpy(), 2.0, atol=1e-4)


def test_layered_runner_moge_inpaint_aligns_bg_scale_to_fg(
    tmp_path: Path,
) -> None:
    """Verify two-pass MoGe-2 BG aligns to FG's metric scale on shared BG."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[20:44, 20:44] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    inpainter.inpaint.return_value = np.full((64, 64, 3), 90, dtype=np.uint8)

    # Pass 1 (bg_rgb) returns 0.5x scale (Z=5.0); Pass 2 (scene.rgb) returns Z=10.0 on BG, 4.0 on FG.
    bg_pts = np.zeros((64, 64, 3), dtype=np.float32)
    bg_pts[..., 2] = 5.0
    fg_pts = np.zeros((64, 64, 3), dtype=np.float32)
    fg_pts[..., 2] = 10.0
    fg_pts[20:44, 20:44, 2] = 4.0
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0

    foreground = MagicMock()
    foreground.predict.side_effect = [(bg_pts, nrm), (fg_pts, nrm)]

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "aligned.splat"
    meta = runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=True,
                push_bg_behind=False,
                bg_model="moge",
            ),
            predictor_loader=MagicMock(),
            device=torch.device("cpu"),
            limit=500,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    layers = torch.load(
        splat_out.with_suffix(".layers.pt"),
        map_location="cpu",
        weights_only=True,
    )
    bg_z = layers["bg"][0][0, :, 2].numpy()
    # Unmasked BG was 5.0 in pass 1 and 10.0 in pass 2 -> scaled 2.0x to 10.0!
    assert np.allclose(bg_z, 10.0, atol=1e-4)
    assert meta["push_bg_behind"] is False


def _make_pinhole_points(
    z_map: npt.NDArray[np.float32],
    focal: float,
) -> npt.NDArray[np.float32]:
    """Build metric (H, W, 3) pinhole points projecting back to pixels."""
    height, width = z_map.shape[:2]
    x_ndc = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    y_ndc = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    gx, gy = np.meshgrid(x_ndc, y_ndc)
    pts = np.empty((height, width, 3), dtype=np.float32)
    pts[..., 0] = gx * z_map * (width / (2.0 * focal))
    pts[..., 1] = gy * z_map * (height / (2.0 * focal))
    pts[..., 2] = z_map
    return pts


def test_push_in_hole_bg_behind_fg_only_pushes_close_in_hole_splats() -> None:
    """Verify in-hole BG splats move behind FG (Z, R) while outside stay."""
    fg = _make_gaussians(2, z_value=4.0)
    fg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 4.0], dtype=torch.float32)
    fg.mean_vectors[0, 1] = torch.tensor([2.0, 0.0, 4.0], dtype=torch.float32)
    cam_xy = (1.0, 1.0)
    expected_far_r = math.hypot(2.0, 4.0) * 1.05

    bg = _make_gaussians(4, z_value=2.0)
    bg.mean_vectors[0, 0] = torch.tensor([0.2, -0.1, 2.0], dtype=torch.float32)
    bg.mean_vectors[0, 1] = torch.tensor([0.0, 0.0, 4.3], dtype=torch.float32)
    bg.mean_vectors[0, 2] = torch.tensor([0.0, 0.0, 10.0], dtype=torch.float32)
    bg.mean_vectors[0, 3] = torch.tensor([-1.8, -1.8, 1.5])

    hole_mask = np.zeros((32, 32), dtype=np.uint8)
    hole_mask[10:22, 10:22] = 255

    pushed = push_in_hole_bg_behind_fg(bg, fg, hole_mask, cam_xy)
    pos = pushed.mean_vectors[0].numpy()

    r_pos = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)
    assert pos[0, 2] >= 4.2 - 1e-4
    assert r_pos[0] >= expected_far_r - 1e-4
    assert math.isclose(pos[0, 0] / pos[0, 2], 0.1, rel_tol=1e-5)
    assert math.isclose(pos[0, 1] / pos[0, 2], -0.05, rel_tol=1e-5)
    assert pos[1, 2] >= expected_far_r - 1e-4
    assert r_pos[1] >= expected_far_r - 1e-4
    assert np.allclose(pos[2], [0.0, 0.0, 10.0], atol=1e-5)
    assert np.allclose(pos[3], [-1.8, -1.8, 1.5], atol=1e-5)


def test_moge_inpaint_original_bg_never_obstructs_fg_while_keeping_outside_bg(
    tmp_path: Path,
) -> None:
    """Verify BG original pushes in-hole MoGe BG behind FG but keeps outside."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)
    img[20:44, 20:44] = (255, 0, 0)
    Image.fromarray(img, mode="RGB").save(src)

    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[20:44, 20:44] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    _, focal = read_image(src)
    inpaint_img = img.copy()
    inpaint_img[12:52, 12:52] = (0, 255, 0)
    inpainter = MagicMock()
    inpainter.inpaint.return_value = inpaint_img

    bg_z_map = np.full((64, 64), 5.0, dtype=np.float32)
    bg_z_map[20:44, 20:44] = 1.0
    bg_pts = _make_pinhole_points(bg_z_map, focal)

    fg_z_map = np.full((64, 64), 10.0, dtype=np.float32)
    fg_z_map[:8, :] = 2.0
    fg_z_map[20:44, 20:44] = 4.0
    fg_pts = _make_pinhole_points(fg_z_map, focal)

    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.side_effect = [(bg_pts, nrm), (fg_pts, nrm)]

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "moge_orig.splat"
    meta = runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=True,
                push_bg_behind=False,
                bg_model="moge",
            ),
            predictor_loader=MagicMock(),
            device=torch.device("cpu"),
            limit=10_000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )
    assert meta["push_bg_behind"] is False

    raw = np.frombuffer(splat_out.read_bytes(), dtype=np.uint8).reshape(-1, 32)
    pos = raw[:, :24].view("<f4").reshape(-1, 6)[:, :3]
    rgba = raw[:, 24:28]
    red_fg = (rgba[:, 0] > 200) & (rgba[:, 1] < 50) & (rgba[:, 2] < 50)
    green_hole_bg = (rgba[:, 1] > 200) & (rgba[:, 0] < 50) & (rgba[:, 2] < 50)
    blue_out_bg = (rgba[:, 2] > 200) & (rgba[:, 0] < 50) & (rgba[:, 1] < 50)

    assert np.any(red_fg)
    assert np.any(green_hole_bg)
    assert np.any(blue_out_bg)
    # In-hole BG splats must sit behind FG and draw strictly before FG.
    assert float(pos[green_hole_bg, 2].min()) > 4.0
    assert int(np.flatnonzero(green_hole_bg).max()) < int(
        np.flatnonzero(red_fg).min()
    )
    # Close outside-hole BG splats retain their original Z=2.0.
    assert math.isclose(float(pos[blue_out_bg, 2].min()), 2.0, rel_tol=1e-3)


def test_sharp_inpaint_original_bg_pushes_close_in_hole_splats_behind_fg(
    tmp_path: Path,
) -> None:
    """Verify BG original pushes close in-hole ML-SHARP BG behind FG."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[20:44, 20:44] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    inpainter.inpaint.return_value = np.full((64, 64, 3), 80, dtype=np.uint8)

    bg_gaussians = _make_gaussians(30, z_value=8.0, color_rgb=(0.0, 0.0, 1.0))
    # Splat 0: close in-hole reconstruction (green); Splat 1: close outside BG.
    bg_gaussians.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 1.0])
    bg_gaussians.colors[0, 0] = torch.tensor([0.0, 1.0, 0.0])
    bg_gaussians.mean_vectors[0, 1] = torch.tensor([-1.8, -1.8, 1.5])
    for idx in range(2, 30):
        bg_gaussians.mean_vectors[0, idx] = torch.tensor([1.5, 1.5, 8.0])
    sharp_predictor = MagicMock(return_value=bg_gaussians)

    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 4.0
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.return_value = (pts, nrm)

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "sharp_orig.splat"
    runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=True,
                push_bg_behind=False,
                bg_model="sharp",
            ),
            predictor_loader=lambda: (sharp_predictor, torch.device("cpu")),
            device=torch.device("cpu"),
            limit=5000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    layers = torch.load(
        splat_out.with_suffix(".layers.pt"),
        map_location="cpu",
        weights_only=True,
    )
    raw_bg_z = layers["bg"][0][0, :, 2].numpy()
    fg_z_max = float(layers["fg"][0][0, :, 2].max())
    assert float(raw_bg_z[0]) > fg_z_max
    assert math.isclose(float(raw_bg_z[1]), 1.5, abs_tol=1e-4)

    raw = np.frombuffer(splat_out.read_bytes(), dtype=np.uint8).reshape(-1, 32)
    rgba = raw[:, 24:28]
    green_hole = (rgba[:, 1] > 200) & (rgba[:, 0] < 50) & (rgba[:, 2] < 50)
    red_fg = (rgba[:, 0] > 200) & (rgba[:, 1] < 50) & (rgba[:, 2] < 50)
    assert int(np.flatnonzero(green_hole).max()) < int(
        np.flatnonzero(red_fg).min()
    )


def test_pack_budgeted_scene_draws_fg_on_top_on_distance_tie(
    tmp_path: Path,
) -> None:
    """Verify pack_budgeted_scene places BG before FG on equal-distance ties."""
    fg = _make_gaussians(1, z_value=2.0, color_rgb=(1.0, 0.0, 0.0))
    fg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32)
    bg = _make_gaussians(1, z_value=2.0, color_rgb=(0.0, 0.0, 1.0))
    bg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float32)

    out_path = tmp_path / "tie.splat"
    pack_budgeted_scene(fg, bg, out_path, limit=10, camera_xy=(1.0, 1.0))

    raw = np.frombuffer(out_path.read_bytes(), dtype=np.uint8).reshape(-1, 32)
    rgba = raw[:, 24:28]
    # Background (blue) must be serialized first, foreground (red) second.
    assert rgba[0, 2] > 200 and rgba[0, 0] < 50
    assert rgba[1, 0] > 200 and rgba[1, 2] < 50


def test_rescale_ndc_gaussians_scales_means_and_covariances() -> None:
    """Verify rescale_ndc_gaussians maps extended NDC splats into base NDC."""
    g = _make_gaussians(2, z_value=2.0, scale_xy=0.1)
    g.mean_vectors[0, 0] = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float32)
    g.mean_vectors[0, 1] = torch.tensor([-2.0, -1.0, 2.0], dtype=torch.float32)

    same = rescale_ndc_gaussians(g, 1.0, 1.0)
    assert same is g

    scaled = rescale_ndc_gaussians(g, 1.25, 1.5)
    pos = scaled.mean_vectors[0].numpy()
    assert np.allclose(pos[0], [1.25, 0.75, 2.0], atol=1e-5)
    assert np.allclose(pos[1], [-2.5, -1.5, 2.0], atol=1e-5)
    scales = scaled.singular_values[0].numpy()
    assert np.allclose(
        np.sort(scales[0])[::-1], [0.15, 0.125, 0.015], atol=1e-5
    )


def test_splats_outside_frame_are_not_treated_as_in_hole() -> None:
    """Verify outpainted border splats stay untouched even if hole hits edge."""
    fg = _make_gaussians(1, z_value=4.0)
    fg.mean_vectors[0, 0] = torch.tensor([0.0, 0.0, 4.0], dtype=torch.float32)

    bg = _make_gaussians(2, z_value=2.0)
    # Splat 0 is outpainted beyond bottom edge (y_ndc=1.25) at Z=2.0.
    bg.mean_vectors[0, 0] = torch.tensor([0.0, 2.5, 2.0], dtype=torch.float32)
    # Splat 1 is inside the frame touching the bottom hole edge at Z=2.0.
    bg.mean_vectors[0, 1] = torch.tensor([0.0, 2.0, 2.0], dtype=torch.float32)

    hole_mask = np.zeros((32, 32), dtype=np.uint8)
    hole_mask[-4:, :] = 255

    pushed = push_in_hole_bg_behind_fg(bg, fg, hole_mask, (1.0, 1.0))
    pos = pushed.mean_vectors[0].numpy()
    assert math.isclose(float(pos[0, 2]), 2.0, abs_tol=1e-5)
    assert float(pos[1, 2]) > 4.0


def test_moge_inpaint_outpainted_borders_extend_beyond_unit_ndc_seamlessly(
    tmp_path: Path,
) -> None:
    """Verify MoGe-2 outpainted borders sit at |NDC|>1 and blend smoothly."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)
    img[22:42, 22:42] = (255, 0, 0)
    Image.fromarray(img, mode="RGB").save(src)

    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[22:42, 22:42] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    _, focal = read_image(src)
    pad = compute_tilt_border_pad(64, 64, focal)
    assert pad > 0
    ext_size = 64 + 2 * pad

    inpainted = np.full((ext_size, ext_size, 3), (0, 255, 0), dtype=np.uint8)
    inpainted[pad : pad + 64, pad : pad + 64] = img
    inpainter = MagicMock()
    inpainter.inpaint.return_value = inpainted

    bg_z = np.full((64, 64), 5.0, dtype=np.float32)
    bg_z[22:42, 22:42] = 2.0
    bg_pts = _make_pinhole_points(bg_z, focal)

    fg_z = np.full((64, 64), 10.0, dtype=np.float32)
    fg_z[22:42, 22:42] = 4.0
    fg_pts = _make_pinhole_points(fg_z, focal)

    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.side_effect = [(bg_pts, nrm), (fg_pts, nrm)]

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "moge_outpaint.splat"
    runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=True,
                push_bg_behind=False,
                bg_model="moge",
            ),
            predictor_loader=MagicMock(),
            device=torch.device("cpu"),
            limit=20_000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    work_rgb = inpainter.inpaint.call_args.args[0]
    work_mask = inpainter.inpaint.call_args.args[1]
    assert work_rgb.shape == (ext_size, ext_size, 3)
    assert np.all(work_mask[:pad, :] == 255)
    # Pass 1 MoGe-2 receives the unpadded interior (64, 64, 3) image.
    assert foreground.predict.call_args_list[0].args[0].shape == (64, 64, 3)

    layers = torch.load(
        splat_out.with_suffix(".layers.pt"),
        map_location="cpu",
        weights_only=True,
    )
    bg_pos = layers["bg"][0][0].numpy()
    x_ndc = bg_pos[:, 0] / bg_pos[:, 2]
    y_ndc = bg_pos[:, 1] / bg_pos[:, 2]
    outer = (np.abs(x_ndc) > 1.05) | (np.abs(y_ndc) > 1.05)
    assert np.any(outer)
    assert np.isclose(float(np.median(bg_pos[outer, 2])), 10.0, rtol=0.05)


def test_sharp_inpaint_outpainted_borders_rescale_into_original_ndc(
    tmp_path: Path,
) -> None:
    """Verify ML-SHARP BG outpainted canvas rescales into original NDC."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[20:44, 20:44] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    _, focal = read_image(src)
    pad = compute_tilt_border_pad(64, 64, focal)
    ext_size = 64 + 2 * pad
    scale = ext_size / 64.0

    inpainter = MagicMock()
    inpainter.inpaint.return_value = np.full(
        (ext_size, ext_size, 3), 80, dtype=np.uint8
    )

    bg_gaussians = _make_gaussians(2, z_value=8.0, color_rgb=(0.0, 0.0, 1.0))
    bg_gaussians.mean_vectors[0, 0] = torch.tensor([8.0, 0.0, 8.0])
    bg_gaussians.mean_vectors[0, 1] = torch.tensor([-8.0, 0.0, 8.0])
    sharp_predictor = MagicMock(return_value=bg_gaussians)

    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 4.0
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = 1.0
    foreground = MagicMock()
    foreground.predict.return_value = (pts, nrm)

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    splat_out = tmp_path / "sharp_outpaint.splat"
    runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0,
                edge_feather=0,
                inpaint_bg=True,
                push_bg_behind=False,
                bg_model="sharp",
            ),
            predictor_loader=lambda: (sharp_predictor, torch.device("cpu")),
            device=torch.device("cpu"),
            limit=5000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    layers = torch.load(
        splat_out.with_suffix(".layers.pt"),
        map_location="cpu",
        weights_only=True,
    )
    bg_pos = layers["bg"][0][0].numpy()
    assert np.isclose(bg_pos[0, 0] / bg_pos[0, 2], scale, atol=1e-4)
    assert np.isclose(bg_pos[1, 0] / bg_pos[1, 2], -scale, atol=1e-4)


def test_pack_gives_unused_bg_budget_to_fg(tmp_path: Path) -> None:
    """Verify unused background splat slots are reassigned to foreground."""
    fg = _make_gaussians(900, z_value=1.5, color_rgb=(1.0, 0.0, 0.0))
    bg = _make_gaussians(200, z_value=3.0, color_rgb=(0.0, 0.0, 1.0))

    meta_layered = pack_layered_scene(
        fg, bg, tmp_path / "layered.splat", limit=1000, camera_xy=(1.0, 1.0)
    )
    meta_budgeted = pack_budgeted_scene(
        fg, bg, tmp_path / "budgeted.splat", limit=1000, camera_xy=(1.0, 1.0)
    )

    for meta in (meta_layered, meta_budgeted):
        assert meta["fg_splats"] == 800
        assert meta["bg_splats"] == 200
        assert meta["splats"] == 1000


def test_budget_fg_config_adapts_to_masked_subject_area() -> None:
    """Verify FG lifting stays native when subject fits budget and scales."""
    alpha = np.zeros((200, 100), dtype=np.float32)
    alpha[80:120, 30:70] = 1.0  # 1,600 masked foreground pixels
    base_cfg = ForegroundConfig(max_long_edge=4096, alpha_threshold=0.08)

    native_cfg = _budget_fg_config(base_cfg, alpha, fg_budget=2000)
    assert native_cfg.max_long_edge == 200

    scaled_cfg = _budget_fg_config(base_cfg, alpha, fg_budget=400)
    assert 90 <= scaled_cfg.max_long_edge <= 100
