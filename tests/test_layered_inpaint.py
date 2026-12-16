"""Tests for LaMa background inpainting."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import torch

from sharp_studio.layered.inpaint import (
    BackgroundInpainter,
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
