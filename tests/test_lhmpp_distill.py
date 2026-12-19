"""Unit tests for LHM++ energy-preserving subdivision and sparse CG."""

from __future__ import annotations

import numpy as np
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.lhmpp_distill import (
    DistillCamera,
    DistillConfig,
    DistillInput,
    _linear_to_srgb_torch,
    _project_view,
    _rasterize_view,
    _TileOpts,
    _warp_photo_to_view,
    distill_lhmpp_multiview,
    subdivide_front_energy_preserving,
)


def _synthetic_gaussians(count: int = 48) -> Gaussians3D:
    """Create a small centered patch of soft 3D Gaussians."""
    rng = np.random.default_rng(42)
    gx = rng.uniform(-0.18, 0.18, size=count).astype(np.float32)
    gy = rng.uniform(-0.18, 0.18, size=count).astype(np.float32)
    gz = rng.uniform(2.45, 2.55, size=count).astype(np.float32)
    pos = np.stack([gx, gy, gz], axis=1)
    quat = np.zeros((count, 4), dtype=np.float32)
    quat[:, 0] = 1.0
    sc = np.full((count, 3), 0.045, dtype=np.float32)
    col = np.full((count, 3), 0.15, dtype=np.float32)
    op = np.full((count,), 0.85, dtype=np.float32)
    return Gaussians3D(
        mean_vectors=torch.from_numpy(pos).unsqueeze(0),
        singular_values=torch.from_numpy(sc).unsqueeze(0),
        quaternions=torch.from_numpy(quat).unsqueeze(0),
        colors=torch.from_numpy(col).unsqueeze(0),
        opacities=torch.from_numpy(op).unsqueeze(0),
    )


def test_subdivide_front_energy_preserving_counts_and_soft_opacity() -> None:
    """Verify 2x2 split keeps soft opacities soft and honors budget cap."""
    g = _synthetic_gaussians(20)
    g = g._replace(opacities=torch.full((1, 20), 0.20, dtype=torch.float32))
    vis_mask = torch.zeros(20, dtype=torch.bool)
    vis_mask[:6] = True

    out, front_count = subdivide_front_energy_preserving(
        g, vis_mask, budget=100
    )
    assert front_count == 24
    assert int(out.mean_vectors.shape[1]) == 14 + 24
    child_op = out.opacities[0, 14:]
    assert float(child_op.max()) < 0.50
    assert float(child_op.min()) > 0.05

    capped, cap_front = subdivide_front_energy_preserving(
        g, vis_mask, budget=29
    )
    assert cap_front == 12
    assert int(capped.mean_vectors.shape[1]) == 29

    same, zero_front = subdivide_front_energy_preserving(g, vis_mask, budget=20)
    assert zero_front == 0
    assert int(same.mean_vectors.shape[1]) == 20


def test_distill_lhmpp_multiview_reduces_front_mse_on_cpu() -> None:
    """Verify sparse CG distillation drives front renders toward photo RGB."""
    g = _synthetic_gaussians(48)
    h, w, focal = 96, 96, 180.0
    fg_rgb = np.full((h, w, 3), (220, 90, 60), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[8:88, 8:88] = 1.0
    cfg = DistillConfig(
        full_hw=(64, 64),
        face_hw=(64, 64),
        orbit_hw=(48, 48),
        orbit_yaws=(-90.0, 90.0, 180.0),
        lam=0.1,
        wt_full=3.0,
        wt_face=3.0,
        wt_orbit=0.5,
        cg_iters=25,
        tile_size=32,
        chunk_size=64,
    )
    budget = 256
    out, front_count = distill_lhmpp_multiview(
        DistillInput(
            gaussians=g,
            fg_rgb=fg_rgb,
            alpha=alpha,
            focal_px=focal,
            subject_budget=budget,
            device=torch.device("cpu"),
        ),
        config=cfg,
    )
    total = int(out.mean_vectors.shape[1])
    assert total <= budget
    assert front_count >= 0
    assert torch.isfinite(out.colors).all()
    assert float(out.colors.min()) >= 0.0
    assert float(out.colors.max()) <= 1.0

    cam = DistillCamera(out_hw=cfg.full_hw)
    tgt_np, _ = _warp_photo_to_view(fg_rgb, alpha, cam, cfg.bg_rgb)
    tgt = torch.from_numpy(tgt_np)
    focus = out.mean_vectors[0].mean(dim=0)
    opts = _TileOpts(False, None, cfg.w_thresh, None, cfg.chunk_size)

    p_init = _project_view(g, focus, (w, h), focal, cam, cfg.eps2d)
    im_init, _, _ = _rasterize_view(
        p_init, _linear_to_srgb_torch(g.colors[0]), cfg, opts
    )
    p_out = _project_view(out, focus, (w, h), focal, cam, cfg.eps2d)
    im_out, _, _ = _rasterize_view(
        p_out, _linear_to_srgb_torch(out.colors[0]), cfg, opts
    )
    mse_init = float(((im_init - tgt) ** 2).mean())
    mse_out = float(((im_out - tgt) ** 2).mean())
    assert mse_out < mse_init
