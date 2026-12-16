"""Tests for layered/full Gaussian merging, budget packing, and pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
import torch
from PIL import Image

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.foreground import ForegroundConfig
from splat_studio.layered.inpaint import compute_tilt_border_pad
from splat_studio.layered.matting import MaskSettings
from splat_studio.layered.merge import (
    filter_bg_outside_mask,
    merge_gaussians,
    pack_budgeted_scene,
    push_in_hole_bg_behind_fg,
)
from splat_studio.layered.pipeline import (
    FullSceneRequest,
    LayeredRunner,
    ReconstructRequest,
    _budget_fg_config,
)
from splat_studio.model import read_image


def _make_gaussians(
    count: int,
    *,
    z_value: float = 2.0,
    scale_xy: float = 0.01,
    color_rgb: tuple[float, float, float] = (1.0, 0.0, 0.0),
    opacities: torch.Tensor | None = None,
) -> Gaussians3D:
    """Create a synthetic Gaussians3D instance on CPU."""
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


def test_pack_budgeted_scene_reserves_fg_and_gives_unused_bg_to_fg(
    tmp_path: Path,
) -> None:
    """Verify 67% FG floor, hair stride retention, and unused BG reassign."""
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
    meta = pack_budgeted_scene(
        fg, bg, out_path, limit=600, camera_xy=(1.0, 1.0)
    )
    assert meta["splats"] == 600
    assert meta["fg_splats"] == 402

    raw = np.fromfile(out_path, dtype=np.uint8).reshape(-1, 32)
    floats = raw[:, :24].view("<f4").reshape(-1, 6)
    rgba = raw[:, 24:28]
    fg_mask = (rgba[:, 0] > 200) & (rgba[:, 2] < 50)
    assert int(fg_mask.sum()) == 402
    assert np.any(rgba[fg_mask, 3] <= 30)
    expected_scale = 0.01 * math.sqrt(1000 / 402)
    assert np.allclose(floats[fg_mask, 3:5], expected_scale, rtol=1e-4)

    sparse_bg = _make_gaussians(200, z_value=3.0, color_rgb=(0.0, 0.0, 1.0))
    sparse_fg = _make_gaussians(900, z_value=1.5, color_rgb=(1.0, 0.0, 0.0))
    meta_sparse = pack_budgeted_scene(
        sparse_fg, sparse_bg, tmp_path / "sparse.splat", 1000, (1.0, 1.0)
    )
    assert meta_sparse["fg_splats"] == 800
    assert meta_sparse["bg_splats"] == 200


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
    assert rgba[0, 2] > 200 and rgba[0, 0] < 50
    assert rgba[1, 0] > 200 and rgba[1, 2] < 50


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


def test_layered_runner_reconstruct_no_inpaint_uses_single_moge_pass(
    tmp_path: Path,
) -> None:
    """Verify inpaint_bg=False runs 1 MoGe-2 pass and keeps outside BG."""
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64), color=(100, 110, 120)).save(src)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[16:48, 16:48] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 5.0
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
                edge_grow=0, edge_feather=0, inpaint_bg=False
            ),
            device=torch.device("cpu"),
            limit=5000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    inpainter.inpaint.assert_not_called()
    foreground.predict.assert_called_once()
    foreground.unload.assert_called_once()
    assert meta["fg_splats"] > 0
    assert meta["bg_splats"] > 0
    assert splat_out.with_suffix(".pt").is_file()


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
    assert pos[1, 2] >= expected_far_r - 1e-4
    assert np.allclose(pos[2], [0.0, 0.0, 10.0], atol=1e-5)
    assert np.allclose(pos[3], [-1.8, -1.8, 1.5], atol=1e-5)


def test_moge_inpaint_keeps_in_hole_bg_behind_fg_and_outpaints_borders(
    tmp_path: Path,
) -> None:
    """Verify two-pass MoGe-2 pushes in-hole BG and extends borders cleanly."""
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
    ext_size = 64 + 2 * pad

    inpainted = np.full((ext_size, ext_size, 3), (0, 255, 0), dtype=np.uint8)
    inpainted[pad : pad + 64, pad : pad + 64] = img
    inpainted[pad + 14 : pad + 50, pad + 14 : pad + 50] = (0, 255, 0)
    inpainter = MagicMock()
    inpainter.inpaint.return_value = inpainted

    bg_z = np.full((64, 64), 5.0, dtype=np.float32)
    bg_z[22:42, 22:42] = 1.0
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
    meta = runner.reconstruct(
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(edge_grow=0, edge_feather=0, inpaint_bg=True),
            device=torch.device("cpu"),
            limit=20_000,
            publish=lambda *_: None,
            step=lambda *_: None,
        )
    )

    assert meta["mode"] == "layered"
    assert foreground.predict.call_args_list[0].args[0].shape == (64, 64, 3)

    raw = np.frombuffer(splat_out.read_bytes(), dtype=np.uint8).reshape(-1, 32)
    pos = raw[:, :24].view("<f4").reshape(-1, 6)[:, :3]
    rgba = raw[:, 24:28]
    red_fg = (rgba[:, 0] > 200) & (rgba[:, 1] < 50) & (rgba[:, 2] < 50)
    green_bg = (rgba[:, 1] > 200) & (rgba[:, 0] < 50) & (rgba[:, 2] < 50)
    assert np.any(red_fg) and np.any(green_bg)

    x_ndc = pos[:, 0] / pos[:, 2]
    y_ndc = pos[:, 1] / pos[:, 2]
    outer = green_bg & ((np.abs(x_ndc) > 1.05) | (np.abs(y_ndc) > 1.05))
    inner_hole = green_bg & (np.abs(x_ndc) < 0.2) & (np.abs(y_ndc) < 0.2)
    assert np.any(outer) and np.any(inner_hole)
    assert float(pos[inner_hole, 2].min()) > 4.0
    assert np.isclose(float(np.median(pos[outer, 2])), 10.0, rtol=0.05)


def test_layered_runner_reconstruct_full_outpaints_borders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reconstruct_full runs MoGe-2 and extends tilt borders via LaMa."""
    src = tmp_path / "full.png"
    Image.new("RGB", (64, 64), color=(0, 0, 255)).save(src)
    _, focal = read_image(src)
    pad = compute_tilt_border_pad(64, 64, focal)
    ext_size = 64 + 2 * pad

    fake_ckpt = tmp_path / "big-lama.pt"
    fake_ckpt.write_bytes(b"stub")
    monkeypatch.setattr(
        "splat_studio.layered.pipeline.LAMA_CHECKPOINT", fake_ckpt
    )

    inpainter = MagicMock()
    inpainter.inpaint.return_value = np.full(
        (ext_size, ext_size, 3), 120, dtype=np.uint8
    )
    pts = _make_pinhole_points(np.full((64, 64), 6.0, dtype=np.float32), focal)
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    foreground = MagicMock()
    foreground.predict.return_value = (pts, nrm)

    runner = LayeredRunner(inpainter=inpainter, foreground=foreground)
    steps: list[str] = []
    splat_out = tmp_path / "full.splat"
    meta = runner.reconstruct_full(
        FullSceneRequest(
            source=src,
            splat_out=splat_out,
            device=torch.device("cpu"),
            limit=20_000,
            publish=lambda *_: None,
            step=steps.append,
        )
    )

    assert meta["mode"] == "full"
    assert steps == ["prepare", "predict", "inpaint", "pack"]
    inpainter.inpaint.assert_called_once()
    assert splat_out.is_file()
    assert splat_out.with_suffix(".pt").is_file()

    saved = torch.load(
        splat_out.with_suffix(".pt"), map_location="cpu", weights_only=True
    )
    pos = saved[0][0].numpy()
    outer = (np.abs(pos[:, 0] / pos[:, 2]) > 1.05) | (
        np.abs(pos[:, 1] / pos[:, 2]) > 1.05
    )
    assert np.any(outer)
    assert np.isclose(float(np.median(pos[outer, 2])), 6.0, rtol=0.05)


def test_budget_fg_config_adapts_to_masked_subject_area() -> None:
    """Verify FG lifting stays native when subject fits budget and scales."""
    alpha = np.zeros((200, 100), dtype=np.float32)
    alpha[80:120, 30:70] = 1.0
    base_cfg = ForegroundConfig(max_long_edge=4096, alpha_threshold=0.08)

    native_cfg = _budget_fg_config(base_cfg, alpha, fg_budget=2000)
    assert native_cfg.max_long_edge == 200

    scaled_cfg = _budget_fg_config(base_cfg, alpha, fg_budget=400)
    assert 90 <= scaled_cfg.max_long_edge <= 100
