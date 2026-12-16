"""Tests for mask post-processing and BiRefNet matting."""

from __future__ import annotations

import numpy as np

from sharp_studio.layered.matting import (
    MaskSettings,
    compute_coverage,
    dilate_inpaint_mask,
    is_no_subject,
    postprocess_mask,
)


def test_postprocess_mask_grow_shrink_and_feather() -> None:
    """Verify grow/shrink changes foreground area and feather softens edges."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    base = postprocess_mask(mask, MaskSettings(edge_grow=0, edge_feather=0))
    grown = postprocess_mask(mask, MaskSettings(edge_grow=2, edge_feather=0))
    shrunk = postprocess_mask(mask, MaskSettings(edge_grow=-2, edge_feather=0))
    feathered = postprocess_mask(
        mask, MaskSettings(edge_grow=0, edge_feather=2)
    )

    assert base.dtype == np.float32
    assert base.shape == (64, 64)
    assert float(base.min()) >= 0.0
    assert float(base.max()) <= 1.0

    base_area = int(np.sum(base > 0.5))
    grown_area = int(np.sum(grown > 0.5))
    shrunk_area = int(np.sum(shrunk > 0.5))
    assert grown_area > base_area
    assert shrunk_area < base_area

    has_soft = bool(np.any((feathered > 0.0) & (feathered < 1.0)))
    assert has_soft


def test_dilate_inpaint_mask_scales_and_clamps() -> None:
    """Verify dilation radius scales with image size and clamps to [8, 32]."""
    small = np.zeros((100, 100), dtype=np.float32)
    small[50, 50] = 0.5
    small_dilated = dilate_inpaint_mask(small)

    assert small_dilated.dtype == np.uint8
    assert set(np.unique(small_dilated).tolist()).issubset({0, 255})
    small_row = small_dilated[50, :]
    small_indices = np.where(small_row == 255)[0]
    small_radius = int(small_indices.max() - 50)
    assert small_radius >= 8

    large = np.zeros((4000, 4000), dtype=np.float32)
    large[2000, 2000] = 0.5
    large_dilated = dilate_inpaint_mask(large)

    large_row = large_dilated[2000, :]
    large_indices = np.where(large_row == 255)[0]
    large_radius = int(large_indices.max() - 2000)
    assert large_radius <= 32
    assert large_radius >= 8


def test_is_no_subject_bounds() -> None:
    """Verify coverage < 1% or > 95% is treated as no-subject."""
    empty = np.zeros((100, 100), dtype=np.float32)
    assert compute_coverage(empty) == 0.0
    assert is_no_subject(empty) is True

    almost_full = np.zeros((100, 100), dtype=np.float32)
    almost_full[:98, :] = 1.0
    assert is_no_subject(almost_full) is True

    quarter = np.zeros((100, 100), dtype=np.float32)
    quarter[:25, :] = 1.0
    assert is_no_subject(quarter) is False


def test_mask_settings_clamping() -> None:
    """Verify MaskSettings clamps edge_grow to [-10, 10] and feather [0, 10]."""
    clamped = MaskSettings(edge_grow=25, edge_feather=-3)
    assert clamped.edge_grow == 10
    assert clamped.edge_feather == 0

    clamped_neg = MaskSettings(edge_grow=-99, edge_feather=42)
    assert clamped_neg.edge_grow == -10
    assert clamped_neg.edge_feather == 10
