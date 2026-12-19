"""Unit tests for global-anchored tiled depth, 3DGS opt, and tiled Difix."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from gs_refine.cli import parse_args
from gs_refine.config import (
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    RefineConfig,
)
from gs_refine.optimize import (
    DistillRoundRequest,
    RasterizeRequest,
    run_distillation_round,
    run_warm_fit,
)
from gs_refine.tiling import (
    TiledMogeRequest,
    align_tile_inv_depth_to_global,
    compute_tile_grid,
    predict_tiled_moge_geometry,
    refine_tiled_with_difix,
    tile_blend_weights,
    tile_intrinsics,
)


def test_compute_tile_grid_single_and_exact_partition() -> None:
    """Verify single tile fallback and non-overlapping exact partition."""
    single = compute_tile_grid(512, 640, 1024, 0.25)
    assert len(single) == 1
    assert (single[0].y0, single[0].x0, single[0].y1, single[0].x1) == (
        0,
        0,
        512,
        640,
    )
    parts = compute_tile_grid(1200, 1000, 512, 0.0)
    covered = np.zeros((1200, 1000), dtype=np.int32)
    for win in parts:
        covered[win.y0 : win.y1, win.x0 : win.x1] += 1
        assert win.width == 512
        assert win.height == 512
    assert int(covered.min()) >= 1


def test_tile_intrinsics_matches_shifted_full_frame_projection() -> None:
    """Verify K_tile @ p == K_full @ p - [x0, y0, 0] in pixel coords."""
    wins = compute_tile_grid(2048, 2560, 1024, 0.25)
    win = wins[-1]
    focal = 3100.0
    k_tile = tile_intrinsics(2560, 2048, focal, win, torch.device("cpu"))
    pt = torch.tensor([1.5, -2.0, 12.0], dtype=torch.float32)
    u_full = focal * (pt[0] / pt[2]) + 2560 * 0.5
    v_full = focal * (pt[1] / pt[2]) + 2048 * 0.5
    proj = k_tile @ pt
    u_tile = proj[0] / proj[2]
    v_tile = proj[1] / proj[2]
    assert abs(float(u_tile - (u_full - win.x0))) < 1e-4
    assert abs(float(v_tile - (v_full - win.y0))) < 1e-4


def test_tile_blend_weights_preserve_outer_borders() -> None:
    """Verify outer borders keep weight 1.0 and cover sums > 0 everywhere."""
    full_hw = (1600, 1200)
    wins = compute_tile_grid(full_hw[0], full_hw[1], 1024, 0.25)
    w_sum = np.zeros(full_hw, dtype=np.float32)
    for win in wins:
        w = tile_blend_weights(win, full_hw, 0.25)
        assert w.shape == (win.height, win.width)
        if win.y0 == 0 and win.x0 == 0:
            assert np.allclose(w[0, 0], 1.0)
            assert np.allclose(w[0, win.width // 2], 1.0)
            if win.x1 < full_hw[1]:
                assert w[0, -1] < 0.05
        if win.y1 == full_hw[0] and win.x1 == full_hw[1]:
            assert np.allclose(w[-1, -1], 1.0)
        w_sum[win.y0 : win.y1, win.x0 : win.x1] += w
    assert float(w_sum.min()) > 0.05


def test_align_tile_inv_depth_recovers_scale_shift_and_edge() -> None:
    """Verify Huber affine + low-pass residual removes scale/shift errors."""
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    true_inv = 0.05 + 0.01 * (yy / 255.0)
    true_inv[100:160, 100:160] += 0.03  # sharp foreground step
    blurred_inv = true_inv.copy()
    blurred_inv[96:164, 96:164] = 0.065
    # Inject wrong scale and shift on tile inverse depth
    corrupt_tile_z = (1.0 / np.maximum(true_inv * 1.8 - 0.02, 1e-4)).astype(
        np.float32
    )
    aligned = align_tile_inv_depth_to_global(corrupt_tile_z, blurred_inv)
    bg_err = float(np.median(np.abs(aligned[:80, :] - true_inv[:80, :])))
    step_val = float(aligned[130, 130] - aligned[130, 60])
    assert bg_err < 0.004
    assert step_val > 0.02


class _FakeTiledMoge:
    """Injects different scale/shift per crop to test seam-free alignment."""

    def __init__(self, true_z: NDArray[np.float32]) -> None:
        self._true_z = true_z
        self.calls = 0

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del device, focal_px
        self.calls += 1
        h, w = rgb.shape[:2]
        if self.calls == 1:
            # Global pass returns smooth base depth encoded in channel 0
            z = rgb[..., 0].astype(np.float32) * 0.1 + 10.0
        else:
            # Tile passes return true depth encoded in channel 1 with bias
            scale = 0.6 + 0.25 * (self.calls % 3)
            z = (rgb[..., 1].astype(np.float32) * 0.1 + 10.0) * scale
        pts = np.zeros((h, w, 3), dtype=np.float32)
        pts[..., 2] = z
        nrm = np.zeros((h, w, 3), dtype=np.float32)
        nrm[..., 2] = -1.0
        return pts, nrm


def test_predict_tiled_moge_geometry_aligns_seams() -> None:
    """Verify multi-tile MoGe predictions fuse smoothly with global scale."""
    rgb = np.zeros((1024, 1536, 3), dtype=np.uint8)
    # Channel 0: global smooth ramp, Channel 1: same ramp + sharp square
    yy = np.linspace(0, 100, 1024, dtype=np.float32)[:, None]
    rgb[..., 0] = np.clip(np.round(yy), 0, 255).astype(np.uint8)
    rgb[..., 1] = rgb[..., 0]
    rgb[400:600, 650:850, 1] = 200
    true_z = rgb[..., 1].astype(np.float32) * 0.1 + 10.0
    fake = _FakeTiledMoge(true_z)
    pts, nrm = predict_tiled_moge_geometry(
        TiledMogeRequest(
            rgb=rgb,
            focal_px=1500.0,
            tile_size=768,
            overlap=0.25,
            device=torch.device("cpu"),
        ),
        fake,
    )
    assert fake.calls >= 3
    assert pts.shape == (1024, 1536, 3)
    assert nrm.shape == (1024, 1536, 3)
    # Global ramp should stay close to true_z outside the sharp box
    err = float(np.median(np.abs(pts[:300, :, 2] - true_z[:300, :])))
    assert err < 0.8


class _FakeDifix:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def refine(
        self,
        novel_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        seed: int = 42,
    ) -> NDArray[np.uint8]:
        del ref_rgb, seed
        self.shapes.append((novel_rgb.shape[0], novel_rgb.shape[1]))
        return np.clip(novel_rgb.astype(np.int16) + 10, 0, 255).astype(np.uint8)


def test_refine_tiled_with_difix_blends_uniform_gain() -> None:
    """Verify feathered tiled Difix matches exact uniform brightness shift."""
    novel = np.full((1200, 1000, 3), 100, dtype=np.uint8)
    ref = np.full((1200, 1000, 3), 100, dtype=np.uint8)
    fake = _FakeDifix()
    out = refine_tiled_with_difix(novel, ref, fake, (512, 0.25, 42))
    assert len(fake.shapes) >= 4
    assert all(max(s) <= 512 for s in fake.shapes)
    assert np.allclose(out, 110, atol=1)


def test_cli_tiled_defaults_and_overrides() -> None:
    """Verify --tiled enables high-res defaults while respecting overrides."""
    _, _, default_cfg = parse_args(["photo.jpg"])
    assert default_cfg.tiled is False
    assert default_cfg.max_edge == 1024
    assert default_cfg.warm_steps == 500
    assert default_cfg.round_steps == 800
    assert default_cfg.init_splats == 300_000
    assert default_cfg.max_splats == 600_000

    _, _, tiled_cfg = parse_args(["photo.jpg", "--tiled"])
    assert tiled_cfg.tiled is True
    assert tiled_cfg.max_edge == 2560
    assert tiled_cfg.warm_steps == 900
    assert tiled_cfg.round_steps == 1200
    assert tiled_cfg.init_splats == 800_000
    assert tiled_cfg.max_splats == 1_500_000

    _, _, override_cfg = parse_args(
        ["photo.jpg", "--tiled", "--max-edge", "3072", "--max-splats", "900000"]
    )
    assert override_cfg.max_edge == 3072
    assert override_cfg.max_splats == 900_000
    assert override_cfg.init_splats == 800_000

    with pytest.raises(SystemExit):
        parse_args(["photo.jpg", "--tile-size", "300"])
    with pytest.raises(SystemExit):
        parse_args(["photo.jpg", "--tile-overlap", "0.8"])


def _toy_geom_and_params(
    hw: tuple[int, int],
) -> tuple[GeometryData, GaussianParams]:
    h, w = hw
    pts = np.zeros((h, w, 3), dtype=np.float32)
    pts[..., 2] = 5.0
    geom = GeometryData(
        rgb=np.full((h, w, 3), 120, dtype=np.uint8),
        points_3d=pts,
        normals=np.zeros((h, w, 3), dtype=np.float32),
        valid_mask=np.ones((h, w), dtype=bool),
        source_mask=np.ones((h, w), dtype=bool),
        focal_px=float(w),
        pad=0,
    )
    params = GaussianParams(
        means=torch.tensor([[0.0, 0.0, 5.0]], dtype=torch.float32),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        log_scales=torch.tensor([[-2.0, -2.0, -2.0]], dtype=torch.float32),
        opacity_logits=torch.tensor([1.0], dtype=torch.float32),
        sh0=torch.zeros((1, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((1, 0, 3), dtype=torch.float32),
    )
    return geom, params


def test_tiled_warm_and_distill_rasterize_bounded_crops() -> None:
    """Verify tiled Stage 3 and Stage 4 only rasterize <= tile_size crops."""
    geom, params = _toy_geom_and_params((640, 768))
    seen_dims: list[tuple[int, int]] = []
    seen_cxs: list[float] = []

    def _mock_raster(
        request: RasterizeRequest,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seen_dims.append((request.height, request.width))
        seen_cxs.append(float(request.intrinsics[0, 2].item()))
        val = (request.params.means.sum() + request.params.sh0.sum()) * 0.01
        return (
            val.expand(request.height, request.width, 3),
            torch.full((request.height, request.width), 5.0),
            torch.ones((request.height, request.width)),
        )

    cfg = RefineConfig(
        sh_degree=0,
        warm_steps=4,
        round_steps=4,
        tiled=True,
        tile_size=384,
        tile_overlap=0.25,
    )
    warmed, _ = run_warm_fit(params, geom, cfg, rasterizer=_mock_raster)
    assert all(h <= 384 and w <= 384 for h, w in seen_dims)
    assert len(set(round(c, 1) for c in seen_cxs)) >= 2

    seen_dims.clear()
    novel = NovelRender(
        pose=CameraPose(
            world_to_cam=np.eye(4, dtype=np.float32),
            angle_deg=2.0,
            name="v0",
        ),
        rgb=np.full((640, 768, 3), 120, dtype=np.uint8),
        depth=np.full((640, 768), 5.0, dtype=np.float32),
        alpha=np.ones((640, 768), dtype=np.float32),
        fixed_rgb=np.full((640, 768, 3), 130, dtype=np.uint8),
    )
    run_distillation_round(
        DistillRoundRequest(
            params=warmed,
            geom=geom,
            novel_views=[novel],
            config=cfg,
            round_idx=1,
        ),
        rasterizer=_mock_raster,
    )
    assert all(h <= 384 and w <= 384 for h, w in seen_dims)
