"""Unit tests for LHM++ metric alignment, crop trimming, and front fusion."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.lhmpp import LhmppPrediction
from splat_studio.layered.lhmpp_fuse import (
    LhmppFuseInput,
    fuse_moge_and_lhmpp,
    srgb_to_linear,
    trim_bottom_cropped_gaussians,
)


def _synthetic_lhmpp_pred(count: int = 200) -> LhmppPrediction:
    """Create a synthetic upright human-shaped LHM++ prediction."""
    rng = np.random.default_rng(7)
    xyz = np.stack(
        [
            rng.uniform(-0.22, 0.22, size=count),
            rng.uniform(-0.80, 0.80, size=count),
            rng.uniform(-0.14, 0.14, size=count),
        ],
        axis=1,
    ).astype(np.float32)
    scaling = np.full((count, 3), 0.015, dtype=np.float32)
    quat = np.zeros((count, 4), dtype=np.float32)
    quat[:, 0] = 1.0
    opacity = np.full((count,), 0.40, dtype=np.float32)
    rgb_srgb = rng.uniform(0.1, 0.9, size=(count, 3)).astype(np.float32)
    return LhmppPrediction(
        xyz=xyz,
        scaling=scaling,
        rotation_wxyz=quat,
        opacity=opacity,
        rgb_srgb=rgb_srgb,
        pose_is_fallback=False,
        pred_betas=np.zeros((10,), dtype=np.float32),
    )


def _synthetic_moge(
    height: int = 96, width: int = 64, focal: float = 120.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic RGB, soft alpha mask, and metric OpenCV points."""
    rgb = np.full((height, width, 3), (180, 120, 90), dtype=np.uint8)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[16:80, 16:48] = 1.0
    gy, gx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    z = np.full((height, width), 2.5, dtype=np.float32)
    pts = np.stack(
        [
            ((gx - width * 0.5) * z / focal).astype(np.float32),
            ((gy - height * 0.5) * z / focal).astype(np.float32),
            z,
        ],
        axis=-1,
    )
    return rgb, alpha, pts


def test_srgb_to_linear_transfer_curve() -> None:
    """Verify IEC 61966-2-1 sRGB-to-linear conversion values."""
    vals = np.array([-0.1, 0.0, 0.04045, 0.5, 1.0, 1.2], dtype=np.float32)
    out = srgb_to_linear(vals)
    assert out[0] == pytest.approx(0.0, abs=1e-6)
    assert out[1] == pytest.approx(0.0, abs=1e-6)
    assert out[2] == pytest.approx(0.04045 / 12.92, abs=1e-5)
    assert out[3] == pytest.approx(((0.5 + 0.055) / 1.055) ** 2.4, abs=1e-5)
    assert out[4] == pytest.approx(1.0, abs=1e-6)
    assert out[5] == pytest.approx(1.0, abs=1e-6)


def test_trim_bottom_cropped_gaussians() -> None:
    """Verify bottom crop trims only when mask touches the frame bottom."""
    height, width, focal = 100, 80, 100.0
    pos = torch.zeros((1, 40, 3), dtype=torch.float32)
    pos[0, :, 2] = 2.0
    # Half inside frame (v=70), half below frame bottom (v=130).
    pos[0, :20, 1] = 0.4
    pos[0, 20:, 1] = 1.6
    g = Gaussians3D(
        mean_vectors=pos,
        singular_values=torch.full((1, 40, 3), 0.02),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 40]),
        colors=torch.full((1, 40, 3), 0.5),
        opacities=torch.full((1, 40), 0.8),
    )

    alpha_mid = np.zeros((height, width), dtype=np.float32)
    alpha_mid[20:80, 20:60] = 1.0
    kept_mid = trim_bottom_cropped_gaussians(g, alpha_mid, focal)
    assert kept_mid.mean_vectors.shape[1] == 40

    alpha_bot = np.zeros((height, width), dtype=np.float32)
    alpha_bot[20:height, 20:60] = 1.0
    trimmed = trim_bottom_cropped_gaussians(g, alpha_bot, focal)
    assert trimmed.mean_vectors.shape[1] == 20
    assert float(trimmed.mean_vectors[0, :, 1].max()) <= 0.5


def test_fuse_moge_and_lhmpp_end_to_end_synthetic() -> None:
    """Verify CPU fusion preserves soft opacity and filters opacity < 0.02."""
    rgb, alpha, pts = _synthetic_moge()
    pred = _synthetic_lhmpp_pred(240)
    # Inject a non-finite splat and a near-transparent dust splat (< 0.02).
    xyz_bad = pred.xyz.copy()
    xyz_bad[0, 0] = np.nan
    op_bad = pred.opacity.copy()
    op_bad[1] = 0.01
    op_bad[2] = 0.03
    pred_dirty = LhmppPrediction(
        xyz=xyz_bad,
        scaling=pred.scaling,
        rotation_wxyz=pred.rotation_wxyz,
        opacity=op_bad,
        rgb_srgb=pred.rgb_srgb,
        pose_is_fallback=False,
        pred_betas=pred.pred_betas,
    )

    budget = 2_000
    res = fuse_moge_and_lhmpp(
        LhmppFuseInput(
            fg_rgb=rgb,
            alpha=alpha,
            clean_pts=pts,
            focal_px=120.0,
            lhmpp_pred=pred_dirty,
            subject_budget=budget,
        )
    )
    total = int(res.subject_ndc.mean_vectors.shape[1])
    assert total == 238
    assert total <= budget
    assert res.moge_count == 0
    assert res.sam3d_count == total
    assert torch.isfinite(res.subject_ndc.mean_vectors).all()
    assert torch.isfinite(res.subject_ndc.colors).all()
    # Soft opacities are preserved (no 0.90 opacity floor hardening).
    assert float(res.subject_ndc.opacities.min()) >= 0.02 - 1e-6
    assert float(res.subject_ndc.opacities.min()) < 0.05
    assert float(res.subject_ndc.opacities.median()) < 0.50
    assert len(res.focus_center) == 3
    assert np.isfinite(res.focus_center).all()
