"""Tests for globe_export EXIF helpers, places config, packer, and demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from splat_studio.globe_export import __main__ as globe_cli
from splat_studio.globe_export.config import (
    MAX_PHOTOS_PER_PLACE,
    GlobeExportConfig,
    PlaceSpec,
    load_places_config,
)
from splat_studio.globe_export.demo import generate_demo_bundle
from splat_studio.globe_export.exif_gps import (
    dms_to_decimal,
    extract_exif_fov_x,
    extract_exif_gps,
)
from splat_studio.globe_export.glp1 import (
    Mgp1Cloud,
    parse_glp1,
    photo_cache_hash,
    write_mgp1_atomic,
)
from splat_studio.globe_export.packer import PackOptions, pack_places


def _make_sample_mgp1(width: int = 32, height: int = 24) -> Mgp1Cloud:
    """Create a small deterministic metric OpenCV-space Mgp1Cloud."""
    count = 64
    rng = np.random.default_rng(42)
    xyz = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, count),
            rng.uniform(-1.0, 1.0, count),
            rng.uniform(2.0, 5.0, count),
        ]
    ).astype(np.float32)
    rgb = rng.integers(0, 256, size=(count, 3), dtype=np.uint8)
    edge = rng.uniform(0.0, 1.0, size=count).astype(np.float32)
    normals = np.tile(np.array([[0.0, 0.0, -1.0]], np.float32), (count, 1))
    return Mgp1Cloud(
        width=width,
        height=height,
        focal_px=30.0,
        center_depth_m=3.5,
        model_tag=3,
        points_xyz=xyz,
        colors_rgb=rgb,
        edge_weight=edge,
        normals=normals,
    )


def _save_jpeg_with_gps(
    path: Path,
    lat_dms: tuple[IFDRational, IFDRational, IFDRational],
    lat_ref: str,
    lon_dms: tuple[IFDRational, IFDRational, IFDRational],
    lon_ref: str,
) -> None:
    """Save a minimal JPEG carrying EXIF GPS tags."""
    img = Image.new("RGB", (32, 24), (20, 40, 60))
    exif = Image.Exif()
    gps_ifd = {
        1: lat_ref,
        2: lat_dms,
        3: lon_ref,
        4: lon_dms,
    }
    exif[0x8825] = gps_ifd
    img.save(path, exif=exif.tobytes())


def test_dms_to_decimal_handles_south_west_and_zero_denominator() -> None:
    """Review Focus #4: negate S/W coordinates and reject zero denominators."""
    assert dms_to_decimal(((35, 1), (0, 1), (1332, 100)), "S") == pytest.approx(
        -35.0037, abs=1e-4
    )
    assert dms_to_decimal(((74, 1), (0, 1), (216, 10)), "W") == pytest.approx(
        -74.006, abs=1e-4
    )
    assert dms_to_decimal(((35, 0), (0, 1), (0, 1)), "N") is None


def test_extract_exif_gps_and_fov_x(tmp_path: Path) -> None:
    """EXIF helpers extract signed GPS and 35mm-equiv fov_x or return None."""
    gps_img = tmp_path / "gps.jpg"
    _save_jpeg_with_gps(
        gps_img,
        (IFDRational(35, 1), IFDRational(0, 1), IFDRational(1332, 100)),
        "S",
        (IFDRational(74, 1), IFDRational(0, 1), IFDRational(216, 10)),
        "W",
    )
    coords = extract_exif_gps(gps_img)
    assert coords is not None
    assert coords[0] == pytest.approx(-35.0037, abs=1e-4)
    assert coords[1] == pytest.approx(-74.006, abs=1e-4)
    assert extract_exif_fov_x(gps_img, 1024, 768) is None

    focal_img = tmp_path / "focal.jpg"
    img = Image.new("RGB", (40, 30), (10, 20, 30))
    exif = Image.Exif()
    exif[0x8769] = {41989: 50}
    img.save(focal_img, exif=exif.tobytes())
    fov_x = extract_exif_fov_x(focal_img, 1024, 768)
    assert fov_x is not None
    assert 30.0 < fov_x < 50.0


def test_places_config_enforces_photo_cap_and_missing_gps(
    tmp_path: Path,
) -> None:
    """Review Focus #3: enforce <=12 photos and allow EXIF GPS deferral."""
    imgs = []
    for idx in range(MAX_PHOTOS_PER_PLACE + 1):
        p = tmp_path / f"img_{idx}.jpg"
        Image.new("RGB", (32, 24), (10, 20, 30)).save(p)
        imgs.append(str(p))
    too_many = tmp_path / "too_many.yaml"
    too_many.write_text(
        "places:\n  - id: big\n    name: Big\n    region: Japan\n"
        "    lat: 35.0\n    lon: 135.7\n    sources:\n"
        + "".join(f"      - {p}\n" for p in imgs),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="big"):
        load_places_config(too_many)

    no_gps = tmp_path / "no_gps.yaml"
    no_gps.write_text(
        "places:\n  - id: lost\n    name: Lost\n    region: X\n"
        f"    sources:\n      - {imgs[0]}\n",
        encoding="utf-8",
    )
    cfg = load_places_config(no_gps)
    assert cfg.places[0].lat is None
    assert extract_exif_gps(Path(imgs[0])) is None


def test_pack_places_errors_on_missing_gps_and_preserves_earth_dots(
    tmp_path: Path,
) -> None:
    """pack_places rejects missing GPS, reuses MGP1 cache, keeps earth_dots."""
    img = tmp_path / "photo.jpg"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(img)
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    out_dir.mkdir()
    earth_dots = out_dir / "earth_dots.bin"
    earth_dots.write_bytes(b"KEEP_ME")

    no_gps_cfg = GlobeExportConfig(
        places=(
            PlaceSpec(
                id="nowhere",
                name="Nowhere",
                region="Void",
                sources=(img,),
            ),
        )
    )
    with pytest.raises(ValueError, match="nowhere"):
        pack_places(
            no_gps_cfg,
            PackOptions(out_dir=out_dir, mgp1_cache_dir=cache_dir),
            extractor=lambda _p, _e: _make_sample_mgp1(),
        )

    hash16 = photo_cache_hash(img.read_bytes())
    write_mgp1_atomic(cache_dir, hash16, 1024, _make_sample_mgp1())
    calls: list[Path] = []

    def _fail_extractor(path: Path, _edge: int) -> Mgp1Cloud:
        calls.append(path)
        return _make_sample_mgp1()

    ok_cfg = GlobeExportConfig(
        places=(
            PlaceSpec(
                id="cached-spot",
                name="Cached Spot",
                region="Test",
                lat=35.0,
                lon=135.7,
                sources=(img,),
            ),
        )
    )
    manifest_path = pack_places(
        ok_cfg,
        PackOptions(
            out_dir=out_dir,
            mgp1_cache_dir=cache_dir,
            mini_points=16,
            full_points=32,
        ),
        extractor=_fail_extractor,
    )
    assert calls == []
    assert earth_dots.read_bytes() == b"KEEP_ME"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    photo = manifest["places"][0]["photos"][0]
    assert photo["hybrid"] is None
    assert (
        len(parse_glp1((out_dir / photo["mini_cloud"]).read_bytes()).points_xyz)
        == 16
    )
    assert (
        len(parse_glp1((out_dir / photo["full_cloud"]).read_bytes()).points_xyz)
        == 32
    )


def test_demo_bundle_generates_valid_manifest_and_glp1_files(
    tmp_path: Path,
) -> None:
    """generate_demo_bundle creates 6+ places with 3+ in Japan and GLP1s."""
    manifest_path = generate_demo_bundle(
        tmp_path, mini_points=256, full_points=1024
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert len(data["places"]) >= 6
    japan_places = [p for p in data["places"] if p["region"] == "Japan"]
    assert len(japan_places) >= 3
    first_photo = data["places"][0]["photos"][0]
    assert first_photo["hybrid"] is None
    mini = parse_glp1((tmp_path / first_photo["mini_cloud"]).read_bytes())
    full = parse_glp1((tmp_path / first_photo["full_cloud"]).read_bytes())
    assert len(mini.points_xyz) == 256
    assert len(full.points_xyz) == 1024


def test_pack_places_median_gps_miss_skip_and_force(tmp_path: Path) -> None:
    """pack_places resolves median EXIF GPS, caches MGP1, and respects force."""
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.jpg"
    _save_jpeg_with_gps(
        img1,
        (IFDRational(35, 1), IFDRational(0, 1), IFDRational(0, 1)),
        "N",
        (IFDRational(135, 1), IFDRational(0, 1), IFDRational(0, 1)),
        "E",
    )
    _save_jpeg_with_gps(
        img2,
        (IFDRational(36, 1), IFDRational(0, 1), IFDRational(0, 1)),
        "N",
        (IFDRational(137, 1), IFDRational(0, 1), IFDRational(0, 1)),
        "E",
    )
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    calls: list[Path] = []

    def _mock_extract(path: Path, _edge: int) -> Mgp1Cloud:
        calls.append(path)
        return _make_sample_mgp1()

    cfg = GlobeExportConfig(
        places=(
            PlaceSpec(
                id="exif-spot",
                name="EXIF Spot",
                region="Japan",
                sources=(img1, img2),
            ),
        )
    )
    opts = PackOptions(
        out_dir=out_dir,
        mgp1_cache_dir=cache_dir,
        mini_points=16,
        full_points=32,
    )
    manifest_path = pack_places(cfg, opts, extractor=_mock_extract)
    assert len(calls) == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    place = manifest["places"][0]
    assert place["lat"] == pytest.approx(35.5, abs=1e-4)
    assert place["lon"] == pytest.approx(136.0, abs=1e-4)

    # Re-run skips unchanged outputs without invoking extractor again.
    calls.clear()
    pack_places(cfg, opts, extractor=_mock_extract)
    assert calls == []

    # force=True rebuilds from MGP1 cache without invoking extractor.
    force_opts = PackOptions(
        out_dir=out_dir,
        mgp1_cache_dir=cache_dir,
        mini_points=16,
        full_points=32,
        force=True,
    )
    pack_places(cfg, force_opts, extractor=_mock_extract)
    assert calls == []


def test_pack_places_rebuilds_on_option_change_without_force(
    tmp_path: Path,
) -> None:
    """Changing mini_points, full_points, or max_edge rebuilds GLP1 outputs."""
    img = tmp_path / "scene.jpg"
    Image.new("RGB", (32, 24), (30, 50, 70)).save(img)
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    edge_calls: list[int] = []

    def _mock_extract(_path: Path, max_edge: int) -> Mgp1Cloud:
        edge_calls.append(max_edge)
        return _make_sample_mgp1(
            width=max_edge, height=max(1, max_edge * 3 // 4)
        )

    cfg = GlobeExportConfig(
        places=(
            PlaceSpec(
                id="opt-spot",
                name="Option Spot",
                region="Test",
                lat=35.0,
                lon=135.7,
                sources=(img,),
            ),
        )
    )
    base_opts = PackOptions(
        out_dir=out_dir,
        mgp1_cache_dir=cache_dir,
        max_edge=512,
        mini_points=12,
        full_points=24,
    )
    manifest_path = pack_places(cfg, base_opts, extractor=_mock_extract)
    assert edge_calls == [512]
    photo = json.loads(manifest_path.read_text(encoding="utf-8"))["places"][0][
        "photos"
    ][0]
    assert (
        len(parse_glp1((out_dir / photo["mini_cloud"]).read_bytes()).points_xyz)
        == 12
    )
    assert (
        len(parse_glp1((out_dir / photo["full_cloud"]).read_bytes()).points_xyz)
        == 24
    )

    # Higher mini_points/full_points without force=True rebuilds from cache.
    edge_calls.clear()
    bigger_opts = PackOptions(
        out_dir=out_dir,
        mgp1_cache_dir=cache_dir,
        max_edge=512,
        mini_points=20,
        full_points=48,
    )
    pack_places(cfg, bigger_opts, extractor=_mock_extract)
    assert edge_calls == []
    assert (
        len(parse_glp1((out_dir / photo["mini_cloud"]).read_bytes()).points_xyz)
        == 20
    )
    assert (
        len(parse_glp1((out_dir / photo["full_cloud"]).read_bytes()).points_xyz)
        == 48
    )

    # Different max_edge without force=True re-extracts and updates GLP1s.
    edge_calls.clear()
    resized_opts = PackOptions(
        out_dir=out_dir,
        mgp1_cache_dir=cache_dir,
        max_edge=1024,
        mini_points=20,
        full_points=48,
    )
    pack_places(cfg, resized_opts, extractor=_mock_extract)
    assert edge_calls == [1024]
    rebuilt_full = parse_glp1((out_dir / photo["full_cloud"]).read_bytes())
    assert rebuilt_full.width == 1024


def test_cli_demo_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI --demo emits manifest and respects custom point counts."""
    out_dir = tmp_path / "demo_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "globe_export",
            "--demo",
            "-o",
            str(out_dir),
            "--mini-points",
            "128",
            "--full-points",
            "512",
        ],
    )
    assert globe_cli.main() == 0
    assert (out_dir / "manifest.json").is_file()


def test_packer_delegates_to_shared_extractor_and_clamps_max_edge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default packer delegates to PointCloudExtractor, clamps edge, unloads."""
    from splat_studio.globe_export import packer as packer_mod

    events: list[tuple[str, int]] = []
    sample = _make_sample_mgp1(width=256, height=192)
    from splat_studio.globe_export.glp1 import pack_mgp1 as pack_mgp1_fn

    sample_blob = pack_mgp1_fn(sample)

    class _StubSharedExtractor:
        def extract(
            self,
            image_bytes: bytes,
            max_edge: int = 1024,
            moge_version: int = 3,
        ) -> bytes:
            assert image_bytes
            assert moge_version == 3
            events.append(("extract", max_edge))
            return sample_blob

        def unload(self) -> None:
            events.append(("unload", 0))

    monkeypatch.setattr(packer_mod, "PointCloudExtractor", _StubSharedExtractor)
    img = tmp_path / "photo.jpg"
    Image.new("RGB", (32, 24), (10, 20, 30)).save(img)
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    cfg = GlobeExportConfig(
        places=(
            PlaceSpec(
                id="shared",
                name="Shared",
                region="Test",
                lat=35.0,
                lon=135.7,
                sources=(img,),
            ),
        )
    )
    pack_places(
        cfg,
        PackOptions(
            out_dir=out_dir,
            mgp1_cache_dir=cache_dir,
            max_edge=4096,
            mini_points=16,
            full_points=32,
        ),
    )
    assert events == [("extract", 1536), ("unload", 0)]
    h = photo_cache_hash(img.read_bytes())
    assert (cache_dir / f"{h}_m3_e1536.mgp1").read_bytes() == sample_blob


def test_default_mgp1_cache_dir_linux_uses_xdg_data_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux default cache dir matches Rust data_local_dir (XDG_DATA_HOME)."""
    from splat_studio.globe_export import packer as packer_mod

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    assert packer_mod.default_mgp1_cache_dir() == (
        tmp_path / "xdg_data" / "SplatStudio" / "point_clouds"
    )
