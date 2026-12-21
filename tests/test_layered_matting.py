"""Tests for mask post-processing and BiRefNet matting."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import torch

from splat_studio.layered.matting import (
    MaskSettings,
    SubjectMattingModel,
    compute_coverage,
    dilate_inpaint_mask,
    is_no_subject,
    postprocess_mask,
    refine_mask_with_birefnet,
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
    """Verify MaskSettings clamps edge_grow to [-10, 10] and feather [0, 30]."""
    clamped = MaskSettings(edge_grow=25, edge_feather=-3)
    assert clamped.edge_grow == 10
    assert clamped.edge_feather == 0

    clamped_neg = MaskSettings(edge_grow=-99, edge_feather=42)
    assert clamped_neg.edge_grow == -10
    assert clamped_neg.edge_feather == 30


class _FakeMattingModel(SubjectMattingModel):
    """Stub matting model recording received crops and unload calls."""

    def __init__(self, output_value: int = 0) -> None:
        super().__init__(model_id="fake")
        self.output_value = output_value
        self.seen_shapes: list[tuple[int, int, int]] = []
        self.seen_crops: list[npt.NDArray[np.uint8]] = []
        self.unloaded = 0

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> npt.NDArray[np.uint8]:
        del device
        self.seen_shapes.append(rgb.shape)
        self.seen_crops.append(rgb.copy())
        return np.full(rgb.shape[:2], self.output_value, dtype=np.uint8)

    def unload(self) -> None:
        self.unloaded += 1


def test_refine_mask_with_birefnet_crops_suppresses_and_preserves_core() -> (
    None
):
    """Verify padded crop, distractor blur, gating, solid core, and unload."""
    rgb = np.zeros((300, 300, 3), dtype=np.uint8)
    # High-frequency checkerboard distractor across the full image.
    yy, xx = np.indices((300, 300))
    rgb[..., 0] = (((xx // 2) + (yy // 2)) % 2 * 255).astype(np.uint8)
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[80:220, 80:220] = 255

    # Even if BiRefNet drops interior pixels to 0, eroded solid core stays 255.
    model = _FakeMattingModel(output_value=0)
    refined = refine_mask_with_birefnet(rgb, mask, model, torch.device("cpu"))
    assert model.unloaded == 1
    assert refined.shape == (300, 300)
    assert refined.dtype == np.uint8
    assert len(model.seen_shapes) == 1
    crop_h, crop_w, _ = model.seen_shapes[0]
    assert crop_h < 300 and crop_w < 300
    assert int(refined[150, 150]) == 255
    assert int(refined[0, 0]) == 0

    # Far distractor corners inside the padded crop should be heavily blurred.
    crop = model.seen_crops[0]
    assert float(np.std(crop[:5, :5, 0])) < float(np.std(rgb[:5, :5, 0]))

    # Even if BiRefNet predicts 255 everywhere, pixels outside envelope stay 0.
    full_model = _FakeMattingModel(output_value=255)
    gated = refine_mask_with_birefnet(
        rgb, mask, full_model, torch.device("cpu")
    )
    assert full_model.unloaded == 1
    assert int(gated[10, 10]) == 0
    assert int(gated[150, 150]) == 255

    # Empty mask and shape mismatch raise ValueError.
    with pytest.raises(ValueError, match="no foreground"):
        refine_mask_with_birefnet(
            rgb,
            np.zeros((300, 300), dtype=np.uint8),
            model,
            torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="dimensions"):
        refine_mask_with_birefnet(
            rgb, np.zeros((10, 10), dtype=np.uint8), model, torch.device("cpu")
        )
