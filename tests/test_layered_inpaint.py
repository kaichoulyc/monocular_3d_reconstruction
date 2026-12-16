"""Tests for LaMa background inpainting."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.inpaint import (
    BackgroundInpainter,
    compute_tilt_border_pad,
    pad_for_outpaint,
    pad_to_multiple,
    unpad_image,
)


class _DummyLamaModule(torch.nn.Module):
    """Dummy TorchScript-like module returning a constant fill value."""

    def __init__(self, fill_value: float = 0.25) -> None:
        super().__init__()
        self._fill_value = fill_value

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        return torch.full_like(image, self._fill_value)


def test_pad_and_unpad_odd_dimensions() -> None:
    """Verify pad_to_multiple pads to multiples of 8 and unpad restores."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(103, 127, 3), dtype=np.uint8)
    mask = rng.integers(0, 2, size=(103, 127), dtype=np.uint8) * 255

    padded_rgb, orig_rgb_hw = pad_to_multiple(rgb, 8)
    padded_mask, orig_mask_hw = pad_to_multiple(mask, 8)

    assert orig_rgb_hw == (103, 127)
    assert orig_mask_hw == (103, 127)
    assert padded_rgb.shape[0] % 8 == 0
    assert padded_rgb.shape[1] % 8 == 0
    assert padded_rgb.shape[2] == 3
    assert padded_mask.shape[0] % 8 == 0
    assert padded_mask.shape[1] % 8 == 0
    assert padded_mask.ndim == 2

    restored_rgb = unpad_image(padded_rgb, orig_rgb_hw)
    restored_mask = unpad_image(padded_mask, orig_mask_hw)

    assert restored_rgb.shape == (103, 127, 3)
    assert restored_mask.shape == (103, 127)
    assert np.array_equal(restored_rgb, rgb)
    assert np.array_equal(restored_mask, mask)


def test_background_inpainter_preserves_unmasked_pixels(
    tmp_path: Path,
) -> None:
    """Verify unmasked pixels stay intact and masked pixels use model output."""
    ckpt: Path = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")

    rgb: npt.NDArray[np.uint8] = np.full((64, 64, 3), 200, dtype=np.uint8)
    rgb[:16, :16] = [10, 20, 30]

    hole_mask: npt.NDArray[np.uint8] = np.zeros((64, 64), dtype=np.uint8)
    hole_mask[24:40, 24:40] = 255

    dummy = _DummyLamaModule(fill_value=0.5)
    inpainter = BackgroundInpainter(checkpoint_path=ckpt)

    with patch("torch.jit.load", return_value=dummy) as mock_load:
        result = inpainter.inpaint(rgb, hole_mask, torch.device("cpu"))

    mock_load.assert_called_once()
    assert result.dtype == np.uint8
    assert result.shape == (64, 64, 3)
    assert np.array_equal(result[hole_mask == 0], rgb[hole_mask == 0])
    expected_fill = np.full_like(result[hole_mask > 0], 128)
    assert np.allclose(result[hole_mask > 0], expected_fill, atol=1)
    inpainter.unload()


def test_compute_tilt_border_pad_matches_viewer_bounds() -> None:
    """Verify border pad scales with tilt/focal and handles invalid inputs."""
    assert compute_tilt_border_pad(0, 512, 500.0) == 0
    assert compute_tilt_border_pad(512, 512, 0.0) == 0

    std_pad = compute_tilt_border_pad(512, 512, 500.0)
    assert 60 <= std_pad <= round(512 * 0.28)

    wide_pad = compute_tilt_border_pad(512, 512, 200.0)
    tele_pad = compute_tilt_border_pad(512, 512, 2000.0)
    assert 0 < wide_pad < std_pad < tele_pad <= round(512 * 0.28)
    assert tele_pad == math.ceil(512 * 0.2 * 1.15)


def test_pad_for_outpaint_masks_outer_border_and_preserves_interior() -> None:
    """Verify pad_for_outpaint masks all 4 borders and keeps interior intact."""
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8)
    hole = np.zeros((20, 30), dtype=np.uint8)
    hole[6:14, 10:20] = 255

    no_pad_rgb, no_pad_mask = pad_for_outpaint(rgb, hole, 0)
    assert np.array_equal(no_pad_rgb, rgb)
    assert np.array_equal(no_pad_mask, hole)

    pad = 6
    ext_rgb, ext_mask = pad_for_outpaint(rgb, hole, pad)
    assert ext_rgb.shape == (32, 42, 3)
    assert ext_mask.shape == (32, 42)
    assert np.array_equal(ext_rgb[pad:-pad, pad:-pad], rgb)
    assert np.array_equal(ext_mask[pad:-pad, pad:-pad], hole)
    assert np.all(ext_mask[:pad, :] == 255)
    assert np.all(ext_mask[-pad:, :] == 255)
    assert np.all(ext_mask[:, :pad] == 255)
    assert np.all(ext_mask[:, -pad:] == 255)
