"""Tests for halo-free Subject Focus background defocus rendering."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from splat_studio.layered.defocus import (
    FAST_BLUR_SIGMA_CAP,
    DefocusSettings,
    apply_background_defocus,
    compute_defocus_sigma,
    render_focus_png_bytes,
)


def _checkerboard(
    height: int = 128, width: int = 128, cell: int = 4
) -> npt.NDArray[np.uint8]:
    yy, xx = np.indices((height, width))
    pattern = ((xx // cell) + (yy // cell)) % 2
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[pattern == 0] = (20, 40, 200)
    img[pattern == 1] = (230, 220, 40)
    return img


def _gradient_energy(
    rgb: npt.NDArray[np.uint8], mask: npt.NDArray[np.bool_]
) -> float:
    arr = rgb.astype(np.float32)
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=2)
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean(axis=2)
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]
    return float(dx[mx].mean() + dy[my].mean())


def test_defocus_settings_clamping_and_validation() -> None:
    """Verify DefocusSettings clamps bounds and rejects non-finite values."""
    low = DefocusSettings(strength=-0.5, edge_grow=-99, edge_feather=-4)
    assert low.strength == 0.0
    assert low.edge_grow == -10
    assert low.edge_feather == 0

    high = DefocusSettings(strength=2.5, edge_grow=99, edge_feather=42)
    assert high.strength == 1.0
    assert high.edge_grow == 10
    assert high.edge_feather == 10

    with pytest.raises(ValueError):
        DefocusSettings(strength=float("nan"))
    with pytest.raises(ValueError):
        DefocusSettings(strength=float("inf"))


def test_strength_zero_returns_pixel_identical_copy() -> None:
    """Verify strength=0.0 returns an unchanged copy of the input RGB."""
    rgb = _checkerboard(64, 64, cell=4)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    out = apply_background_defocus(rgb, mask, DefocusSettings(strength=0.0))
    assert np.array_equal(out, rgb)
    assert out is not rgb


def test_subject_stays_sharp_and_bg_blur_increases_monotonically() -> None:
    """Verify subject interior is exact while bg energy falls with strength."""
    rgb = _checkerboard(128, 128, cell=2)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:88, 40:88] = 255
    bg_region = np.ones((128, 128), dtype=bool)
    bg_region[34:94, 34:94] = False

    energies: list[float] = []
    for strength in (0.0, 0.2, 0.6, 1.0):
        out = apply_background_defocus(
            rgb,
            mask,
            DefocusSettings(strength=strength, edge_grow=0, edge_feather=0),
        )
        assert np.array_equal(out[40:88, 40:88], rgb[40:88, 40:88])
        energies.append(_gradient_energy(out, bg_region))

    assert energies[0] > energies[1] > energies[2] > energies[3]


def test_normalized_convolution_prevents_subject_color_halo() -> None:
    """Verify bright red subject leaks zero red into solid blue background."""
    rgb = np.zeros((120, 120, 3), dtype=np.uint8)
    rgb[:, :] = (0, 0, 255)
    rgb[36:84, 36:84] = (255, 0, 0)

    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[36:84, 36:84] = 255

    out = apply_background_defocus(
        rgb,
        mask,
        DefocusSettings(strength=0.8, edge_grow=0, edge_feather=0),
    )
    bg_red = out[mask == 0, 0]
    assert int(bg_red.max()) == 0
    assert np.array_equal(out[mask == 255], rgb[mask == 255])


def test_large_sigma_accelerated_path() -> None:
    """Verify sigma > FAST_BLUR_SIGMA_CAP uses downsampled blur cleanly."""
    sigma = compute_defocus_sigma(1000, 800, 1.0)
    assert sigma > FAST_BLUR_SIGMA_CAP

    rgb = _checkerboard(800, 1000, cell=8)
    mask = np.zeros((800, 1000), dtype=np.uint8)
    mask[250:550, 350:650] = 255

    out = apply_background_defocus(
        rgb,
        mask,
        DefocusSettings(strength=1.0, edge_grow=0, edge_feather=0),
    )
    assert out.shape == (800, 1000, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(out[250:550, 350:650], rgb[250:550, 350:650])


def test_edge_cases_and_mismatched_mask_size() -> None:
    """Verify all-subject, all-background, and resized mask edge cases."""
    rgb = _checkerboard(64, 80, cell=4)

    all_fg = np.full((64, 80), 255, dtype=np.uint8)
    out_fg = apply_background_defocus(
        rgb, all_fg, DefocusSettings(strength=0.9, edge_feather=0)
    )
    assert np.array_equal(out_fg, rgb)

    all_bg = np.zeros((64, 80), dtype=np.uint8)
    out_bg = apply_background_defocus(
        rgb, all_bg, DefocusSettings(strength=0.9, edge_feather=0)
    )
    whole = np.ones((64, 80), dtype=bool)
    assert _gradient_energy(out_bg, whole) < _gradient_energy(rgb, whole)

    small_mask = np.zeros((16, 20), dtype=np.uint8)
    small_mask[4:12, 5:15] = 255
    out_resized = apply_background_defocus(
        rgb, small_mask, DefocusSettings(strength=0.5, edge_feather=0)
    )
    assert out_resized.shape == rgb.shape

    with pytest.raises(ValueError):
        apply_background_defocus(
            np.zeros((16, 16), dtype=np.uint8),
            np.zeros((16, 16), dtype=np.uint8),
            DefocusSettings(),
        )


def test_render_focus_png_bytes_roundtrip_and_invalid_mask(
    tmp_path: Path,
) -> None:
    """Verify PNG rendering from path and bytes and corrupt mask rejection."""
    src_path = tmp_path / "photo.png"
    mask_path = tmp_path / "mask.png"
    rgb = _checkerboard(64, 64, cell=4)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255
    Image.fromarray(rgb, mode="RGB").save(src_path, format="PNG")
    Image.fromarray(mask, mode="L").save(mask_path, format="PNG")

    png_from_path = render_focus_png_bytes(
        src_path, mask_path, DefocusSettings(strength=0.7, edge_feather=0)
    )
    png_from_bytes = render_focus_png_bytes(
        src_path,
        mask_path.read_bytes(),
        DefocusSettings(strength=0.7, edge_feather=0),
    )
    assert png_from_path == png_from_bytes

    with Image.open(io.BytesIO(png_from_path)) as decoded:
        assert decoded.mode == "RGB"
        assert decoded.size == (64, 64)
        arr = np.asarray(decoded, dtype=np.uint8)
        assert np.array_equal(arr[16:48, 16:48], rgb[16:48, 16:48])

    with pytest.raises(ValueError, match="Invalid mask PNG image"):
        render_focus_png_bytes(
            src_path, b"not-a-valid-png", DefocusSettings(strength=0.5)
        )
