"""Tests for hybrid inverse-depth MoGe-2 background alignment."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from splat_studio.layered.bg_align import (
    MogeBgAlignInput,
    align_moge_background,
    extrapolate_border_inv_depth,
)


def _plane_points_and_normals(
    height: int,
    width: int,
    focal_px: float,
    inv_plane: tuple[float, float, float],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Generate perspective 3D points and unit normals for ``1/Z = ax+by+c``."""
    a, b, c = inv_plane
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / focal_px
    v = (np.arange(height, dtype=np.float32) + 0.5 - height * 0.5) / focal_px
    gx, gy = np.meshgrid(u, v)
    inv_z = a * gx + b * gy + c
    z = (1.0 / inv_z).astype(np.float32)
    pts = np.stack([gx * z, gy * z, z], axis=-1).astype(np.float32)

    du = np.gradient(pts, axis=1)
    dv = np.gradient(pts, axis=0)
    raw = np.cross(du, dv)
    sign = np.where(raw[..., 2] > 0, -1.0, 1.0)[..., None]
    oriented = raw * sign
    norm = np.linalg.norm(oriented, axis=-1, keepdims=True)
    nrm = (oriented / np.maximum(norm, 1e-6)).astype(np.float32)
    return pts, nrm


def test_align_moge_background_reproduces_tilted_plane_seamlessly() -> None:
    """Verify real BG stays exact and hole/borders continue plane smoothly."""
    height, width, pad = 64, 64, 12
    focal_px = 60.0
    fg_pts, fg_nrm = _plane_points_and_normals(
        height, width, focal_px, (0.12, -0.08, 0.25)
    )
    hole = np.zeros((height, width), dtype=np.uint8)
    hole[20:44, 20:44] = 255

    # Give Pass 1 a wrong scale and flat wrong constant depth inside the hole.
    bg_pts = fg_pts * 0.5
    bg_pts[20:44, 20:44, 2] = 0.8

    pts_ext, nrm_ext = align_moge_background(
        MogeBgAlignInput(
            bg_pts=bg_pts,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            hole_mask=hole,
            focal_px=focal_px,
            pad=pad,
        )
    )

    ext_hw = (height + 2 * pad, width + 2 * pad)
    assert pts_ext.shape == (*ext_hw, 3)
    assert nrm_ext.shape == (*ext_hw, 3)

    inner_pts = pts_ext[pad : pad + height, pad : pad + width]
    inner_nrm = nrm_ext[pad : pad + height, pad : pad + width]
    unmasked = hole == 0
    assert np.allclose(inner_pts[unmasked], fg_pts[unmasked], atol=1e-6)
    assert np.allclose(inner_nrm[unmasked], fg_nrm[unmasked], atol=1e-6)

    # Check continuous depth across all four outer frame edges.
    z_ext = pts_ext[..., 2]
    assert np.max(np.abs(z_ext[pad:-pad, pad] - z_ext[pad:-pad, pad - 1])) < 0.3
    assert (
        np.max(
            np.abs(
                z_ext[pad:-pad, pad + width - 1] - z_ext[pad:-pad, pad + width]
            )
        )
        < 0.3
    )
    assert np.max(np.abs(z_ext[pad, pad:-pad] - z_ext[pad - 1, pad:-pad])) < 0.3
    assert (
        np.max(
            np.abs(
                z_ext[pad + height - 1, pad:-pad]
                - z_ext[pad + height, pad:-pad]
            )
        )
        < 0.3
    )

    # Normals in filled areas must be unit length and negative-Z oriented.
    nrm_norms = np.linalg.norm(nrm_ext, axis=-1)
    assert np.allclose(nrm_norms, 1.0, atol=1e-4)
    assert float(np.median(nrm_ext[:pad, :, 2])) < -0.5


def test_align_moge_background_keeps_hole_transition_and_clamps_bulges() -> (
    None
):
    """Verify damped Poisson guides multi-plane holes and clamps bulges."""
    height, width = 64, 64
    focal_px = 60.0
    fg_z = np.full((height, width), 8.0, dtype=np.float32)
    fg_z[height // 2 :, :] = 2.0
    fg_pts = np.zeros((height, width, 3), dtype=np.float32)
    fg_pts[..., 2] = fg_z
    fg_nrm = np.zeros((height, width, 3), dtype=np.float32)
    fg_nrm[..., 2] = -1.0

    hole = np.zeros((height, width), dtype=np.uint8)
    hole[18:46, 20:44] = 255

    # Pass 1 has a matching top/bottom transition plus a spurious Z=0.1 bulge.
    bg_z = fg_z * 0.5
    bg_z[28:36, 28:36] = 0.1
    bg_pts = np.zeros((height, width, 3), dtype=np.float32)
    bg_pts[..., 2] = bg_z

    pts_out, _ = align_moge_background(
        MogeBgAlignInput(
            bg_pts=bg_pts,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            hole_mask=hole,
            focal_px=focal_px,
            pad=0,
        )
    )
    z_hole = pts_out[..., 2][hole > 0]
    assert float(np.min(z_hole)) >= 2.0 - 1e-4
    assert float(np.max(z_hole)) <= 8.0 + 1e-4
    # Upper hole stays significantly deeper than lower hole.
    assert float(np.mean(pts_out[20:26, 26:38, 2])) > (
        float(np.mean(pts_out[38:44, 26:38, 2])) + 1.0
    )


def test_extrapolate_border_inv_depth_keeps_depth_positive_on_steep_edges() -> (
    None
):
    """Verify steep edge slopes clamp safely without zero/negative depth."""
    inv = np.full((32, 32), 0.25, dtype=np.float32)
    inv[:, :4] = np.linspace(0.02, 0.25, 4, dtype=np.float32)
    ext = extrapolate_border_inv_depth(inv, pad=16)
    assert ext.shape == (64, 64)
    assert np.all(np.isfinite(ext))
    assert float(np.min(ext)) > 0.0
