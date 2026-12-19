"""Unit tests for tiled gsplat optimization & parallax-matched Difix."""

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
    ParallaxContext,
    TileWindow,
    compute_tile_grid,
    match_source_tile_window,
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


def test_match_source_tile_window_identity_and_translation() -> None:
    """Verify parallax matching preserves identity and shifts by -f*dx/z."""
    full_hw = (1200, 1600)
    win = TileWindow(y0=300, x0=500, y1=812, x1=1012, row=0, col=0)
    depth = np.full(full_hw, 20.0, dtype=np.float32)
    eye = np.eye(4, dtype=np.float32)
    same = match_source_tile_window(
        win, ParallaxContext(depth, eye, focal_px=1000.0), full_hw
    )
    assert (same.y0, same.x0, same.y1, same.x1) == (
        win.y0,
        win.x0,
        win.y1,
        win.x1,
    )
    # Camera translates +2.0m in X (world point moves -2.0m in cam X)
    # In source frame, same point is shifted by +f*dx/z = +100 px right.
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, 3] = -2.0
    shifted = match_source_tile_window(
        win, ParallaxContext(depth, w2c, focal_px=1000.0), full_hw
    )
    assert shifted.height == win.height
    assert shifted.width == win.width
    assert shifted.x0 == win.x0 + 100
    assert shifted.y0 == win.y0

    # Large translation clamps cleanly within [0, full_w - win.width].
    w2c_far = np.eye(4, dtype=np.float32)
    w2c_far[0, 3] = -50.0
    clamped = match_source_tile_window(
        win, ParallaxContext(depth, w2c_far, focal_px=1000.0), full_hw
    )
    assert clamped.x1 == full_hw[1]
    assert clamped.width == win.width


class _FakeDifix:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []
        self.ref_means: list[float] = []

    def refine(
        self,
        novel_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        seed: int = 42,
    ) -> NDArray[np.uint8]:
        del seed
        self.shapes.append((novel_rgb.shape[0], novel_rgb.shape[1]))
        self.ref_means.append(float(ref_rgb.mean()))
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


def test_refine_tiled_with_difix_uses_parallax_shifted_source_crop() -> None:
    """Verify parallax context shifts the reference tile passed to Difix."""
    hw = (1024, 1024)
    novel = np.full((*hw, 3), 80, dtype=np.uint8)
    source = np.zeros((*hw, 3), dtype=np.uint8)
    # Encode horizontal coordinate into source intensity.
    source[..., :] = (
        np.linspace(0, 255, hw[1], dtype=np.float32)[None, :, None]
    ).astype(np.uint8)
    depth = np.full(hw, 10.0, dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)
    w2c[0, 3] = -2.0  # shifts source crop right -> higher mean intensity

    fake_no_p = _FakeDifix()
    fake_p = _FakeDifix()
    refine_tiled_with_difix(novel, source, fake_no_p, (512, 0.25, 1))
    refine_tiled_with_difix(
        novel,
        source,
        fake_p,
        (512, 0.25, 1),
        parallax=ParallaxContext(depth, w2c, focal_px=1000.0),
    )
    assert fake_p.ref_means[0] > fake_no_p.ref_means[0] + 20.0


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
