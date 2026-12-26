"""Unit tests for gs_refine configuration dataclasses and EXIF image I/O."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import gs_refine.image_io as image_io
from gs_refine.config import (
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    PreparedImage,
    RefineConfig,
    StageMetrics,
)
from gs_refine.image_io import load_and_prepare_image


def _write_test_jpeg_with_exif(
    path: Path,
    size_wh: tuple[int, int],
    orientation: int | None = None,
    focal_35: int | None = None,
    focal_mm: float | None = None,
) -> None:
    width, height = size_wh
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, :, :] = np.array([220, 40, 40], dtype=np.uint8)
    arr[height // 2 :, :, :] = np.array([40, 40, 220], dtype=np.uint8)
    img = Image.fromarray(arr)
    exif = img.getexif()
    if orientation is not None:
        exif[274] = orientation
    if focal_35 is not None:
        exif[41989] = focal_35
    if focal_mm is not None:
        exif[37386] = focal_mm
    img.save(path, format="JPEG", exif=exif)


def test_default_config_matches_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = RefineConfig()
    assert cfg.max_edge == 1024
    assert cfg.max_tilt_deg == 20.0
    assert cfg.rounds == 2
    assert cfg.views_per_round == 12
    assert cfg.warm_steps == 500
    assert cfg.round_steps == 800
    assert cfg.sh_degree == 3
    assert cfg.init_splats == 300_000
    assert cfg.max_splats == 600_000
    assert cfg.use_difix is True
    assert cfg.border_outpaint is True
    assert cfg.layered is False
    assert cfg.focal_mm is None
    assert cfg.preview_dir is None
    assert cfg.seed == 42
    assert cfg.lama_checkpoint.is_absolute()
    assert cfg.lama_checkpoint.parts[-2:] == ("models", "big-lama.pt")


def test_config_and_data_types_are_frozen() -> None:
    cfg = RefineConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.max_edge = 512  # type: ignore[misc]
    pose = CameraPose(
        world_to_cam=np.eye(4, dtype=np.float32),
        angle_deg=10.0,
        name="view_00",
    )
    assert pose.name == "view_00"
    assert StageMetrics("stage1", 1.2, 512.0).stage == "stage1"
    assert PreparedImage.__name__ == "PreparedImage"
    assert GeometryData.__name__ == "GeometryData"
    assert GaussianParams.__name__ == "GaussianParams"
    assert NovelRender.__name__ == "NovelRender"


def test_load_image_exif_transpose_and_multiple_of_8(tmp_path: Path) -> None:
    jpg_path = tmp_path / "rotated.jpg"
    _write_test_jpeg_with_exif(jpg_path, size_wh=(605, 301), orientation=6)
    prepared = load_and_prepare_image(jpg_path, max_edge=256, focal_mm=50.0)
    h, w = prepared.rgb.shape[:2]
    assert prepared.rgb.dtype == np.uint8
    assert prepared.rgb.shape[2] == 3
    assert h > w
    assert h % 8 == 0 and w % 8 == 0
    assert max(h, w) <= 256
    assert prepared.orig_hw == (605, 301)

    expected_focal = (
        50.0 * math.hypot(301, 605) / math.hypot(36.0, 24.0) * (256.0 / 605.0)
    )
    assert prepared.focal_px == pytest.approx(expected_focal, rel=1e-2)
    # Top half of pre-transpose image rotates 90 deg CW to the right side.
    assert int(prepared.rgb[h // 2, -10, 0]) > int(prepared.rgb[h // 2, 10, 0])


def test_load_image_exif_focal_tags_and_fallback(tmp_path: Path) -> None:
    png_path = tmp_path / "plain.png"
    Image.new("RGB", (240, 160), color=(80, 90, 100)).save(png_path, "PNG")
    plain = load_and_prepare_image(png_path, max_edge=256)
    expected_30 = 30.0 * math.hypot(240, 160) / math.hypot(36.0, 24.0)
    assert plain.focal_px == pytest.approx(expected_30, rel=1e-3)

    jpg_35 = tmp_path / "focal35.jpg"
    _write_test_jpeg_with_exif(jpg_35, size_wh=(240, 160), focal_35=50)
    prep_35 = load_and_prepare_image(jpg_35, max_edge=256)
    expected_50 = 50.0 * math.hypot(240, 160) / math.hypot(36.0, 24.0)
    assert prep_35.focal_px == pytest.approx(expected_50, rel=1e-3)

    jpg_sensor = tmp_path / "sensor.jpg"
    _write_test_jpeg_with_exif(jpg_sensor, size_wh=(240, 160), focal_mm=4.2)
    prep_sensor = load_and_prepare_image(jpg_sensor, max_edge=256)
    expected_crop = (4.2 * 8.4) * math.hypot(240, 160) / math.hypot(36.0, 24.0)
    assert prep_sensor.focal_px == pytest.approx(expected_crop, rel=1e-3)


def test_load_image_webp_no_upscale_rounds_to_8(tmp_path: Path) -> None:
    webp_path = tmp_path / "small.webp"
    Image.new("RGBA", (101, 83), color=(10, 20, 30, 255)).save(
        webp_path, "WEBP"
    )
    prepared = load_and_prepare_image(webp_path, max_edge=512)
    assert prepared.rgb.shape == (80, 96, 3)
    assert prepared.orig_hw == (83, 101)


def test_load_image_accepts_mpo_jpeg(tmp_path: Path) -> None:
    """Verify camera MPF/MPO JPEGs load their primary frame as RGB."""
    mpo_path = tmp_path / "camera.JPG"
    primary = Image.new("RGB", (96, 64), color=(20, 40, 60))
    preview = Image.new("RGB", (32, 24), color=(80, 90, 100))
    primary.save(mpo_path, format="MPO", save_all=True, append_images=[preview])

    with Image.open(mpo_path) as opened:
        assert opened.format == "MPO"

    prepared = load_and_prepare_image(mpo_path, max_edge=256)
    assert prepared.rgb.dtype == np.uint8
    assert prepared.rgb.shape == (64, 96, 3)
    assert prepared.orig_hw == (64, 96)


@pytest.mark.parametrize("bad_focal", [0.0, -35.0, float("nan"), float("inf")])
def test_load_image_rejects_non_positive_focal_mm(
    tmp_path: Path, bad_focal: float
) -> None:
    png_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(png_path, "PNG")
    with pytest.raises(ValueError, match="focal_mm"):
        load_and_prepare_image(png_path, max_edge=256, focal_mm=bad_focal)


def test_load_image_rejects_unsupported_format_and_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bmp_path = tmp_path / "bad.bmp"
    Image.new("RGB", (32, 32), color=(0, 0, 0)).save(bmp_path, "BMP")
    with pytest.raises(ValueError, match="JPEG, PNG, or WebP"):
        load_and_prepare_image(bmp_path, max_edge=256)

    png_path = tmp_path / "big.png"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(png_path, "PNG")
    monkeypatch.setattr(image_io, "MAX_PIXELS", 1000)
    with pytest.raises(ValueError, match="megapixels"):
        load_and_prepare_image(png_path, max_edge=256)

    with pytest.raises(ValueError, match="max_edge"):
        load_and_prepare_image(png_path, max_edge=4)
