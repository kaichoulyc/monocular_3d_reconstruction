"""Unit tests for Stage 1 MoGe-2 geometry, LaMa border outpaint, and layered."""

from __future__ import annotations

import logging
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import gs_refine.geom as geom_mod
from gs_refine.config import GeometryData, PreparedImage, RefineConfig
from gs_refine.geom import (
    LamaOutpainter,
    MogeGeometryModel,
    SubjectMattingModel,
    compute_border_pad,
    extrapolate_border_geometry,
    prepare_scene_geometry,
)
from gs_refine.moge3 import MoGe3InferOptions, MoGe3Model


def _planar_points(
    height: int, width: int, z: float = 2.0, focal: float = 60.0
) -> NDArray[np.float32]:
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / focal
    v = (np.arange(height, dtype=np.float32) + 0.5 - height * 0.5) / focal
    gx, gy = np.meshgrid(u, v)
    z_map = np.full((height, width), z, dtype=np.float32)
    return np.asarray(
        np.stack([gx * z_map, gy * z_map, z_map], axis=-1), dtype=np.float32
    )


def _planar_normals(height: int, width: int) -> NDArray[np.float32]:
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    return np.broadcast_to(vec, (height, width, 3)).copy()


def _dummy_prepared(
    height: int = 32, width: int = 48, focal_px: float = 60.0
) -> PreparedImage:
    rgb = np.full((height, width, 3), 120, dtype=np.uint8)
    rgb[: height // 2, :, 0] = 200
    return PreparedImage(rgb=rgb, focal_px=focal_px, orig_hw=(height, width))


class _FakeMoge(MogeGeometryModel):
    def __init__(self, bad_pixel: bool = False) -> None:
        super().__init__()
        self.calls: list[NDArray[np.uint8]] = []
        self.unloaded = False
        self._bad_pixel = bad_pixel

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del device
        self.calls.append(rgb.copy())
        h, w = rgb.shape[:2]
        pts = _planar_points(h, w, z=3.0, focal=focal_px)
        # Distinguish foreground subject pass vs background inpaint pass.
        if len(self.calls) == 2:
            pts[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 2] = 1.5
        if self._bad_pixel and h > 4 and w > 4:
            pts[2, 2, 2] = np.nan
        return pts, _planar_normals(h, w)

    def unload(self) -> None:
        self.unloaded = True


class _FakeLama(LamaOutpainter):
    def __init__(self, checkpoint: Path | None = None) -> None:
        super().__init__(checkpoint or Path("unused.pt"))
        self.calls: list[tuple[NDArray[np.uint8], NDArray[np.uint8]]] = []
        self.unloaded = False

    def inpaint(
        self,
        rgb: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        del device
        self.calls.append((rgb.copy(), mask.copy()))
        out = rgb.copy()
        out[mask > 0] = np.array([25, 180, 90], dtype=np.uint8)
        return out

    def unload(self) -> None:
        self.unloaded = True


class _FakeMatting(SubjectMattingModel):
    last_instance: _FakeMatting | None = None

    def __init__(self) -> None:
        super().__init__()
        self.called = False
        self.unloaded = False
        _FakeMatting.last_instance = self

    def predict(
        self, rgb: NDArray[np.uint8], device: torch.device
    ) -> NDArray[np.uint8]:
        del device
        self.called = True
        h, w = rgb.shape[:2]
        matte = np.zeros((h, w), dtype=np.uint8)
        matte[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        return matte

    def unload(self) -> None:
        self.unloaded = True


class _StubLamaModule(torch.nn.Module):
    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert img.shape[-2] % 8 == 0 and img.shape[-1] % 8 == 0
        assert mask.shape[-2:] == img.shape[-2:]
        return torch.full_like(img, 0.5)


class _FakeCoreMoge:
    def eval(self) -> None:
        pass

    def to(self, device: torch.device) -> _FakeCoreMoge:
        del device
        return self

    def infer(
        self, image: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        assert image.shape == (3, 16, 24)
        assert kwargs["apply_mask"] is False
        return {
            "points": torch.ones((16, 24, 3), dtype=torch.float32),
            "normal": torch.zeros((16, 24, 3), dtype=torch.float32),
        }


class _FakeCoreMatting(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [torch.zeros((1, 1, x.shape[-2], x.shape[-1]))]


def _load_fake_moge(_model_id: str) -> _FakeCoreMoge:
    return _FakeCoreMoge()


def _load_fake_matting(_model_id: str, **_kwargs: Any) -> _FakeCoreMatting:
    return _FakeCoreMatting()


def test_compute_border_pad_formula_caps_and_degenerate() -> None:
    uncapped = compute_border_pad(200, 200, focal_px=100.0, max_tilt_deg=15.0)
    expected = math.ceil(100.0 * math.tan(math.radians(15.0)) * 1.15)
    assert uncapped == expected

    capped = compute_border_pad(100, 80, focal_px=100.0, max_tilt_deg=15.0)
    assert capped == round(0.35 * 80)

    assert compute_border_pad(0, 64, focal_px=50.0, max_tilt_deg=20.0) == 0
    assert compute_border_pad(64, 64, focal_px=0.0, max_tilt_deg=20.0) == 0
    assert compute_border_pad(64, 64, focal_px=50.0, max_tilt_deg=0.0) == 0
    nan_pad = compute_border_pad(
        64, 64, focal_px=float("nan"), max_tilt_deg=20.0
    )
    assert nan_pad == 0


def test_extrapolate_border_geometry_sanitizes_non_finite_depth() -> None:
    pts = _planar_points(32, 48, z=2.0, focal=60.0)
    pts[5, 5, 2] = np.nan
    pts[6, 6, 2] = -1.0
    pts[0, 0, 2] = np.inf
    nrm = _planar_normals(32, 48)
    ext_pts, ext_nrm, valid = extrapolate_border_geometry(pts, nrm, 60.0, pad=8)
    assert ext_pts.shape == (48, 64, 3)
    assert ext_nrm.shape == (48, 64, 3)
    assert np.all(np.isfinite(ext_pts[valid]))
    assert np.all(ext_pts[valid, 2] > 0.0)
    assert np.all(np.isfinite(ext_nrm[valid]))
    assert not valid[8 + 5, 8 + 5]
    assert not valid[8 + 6, 8 + 6]
    assert not valid[8 + 0, 8 + 0]
    assert valid[0, 0]
    assert ext_nrm[0, 0, 2] < -0.9
    norms = np.linalg.norm(ext_nrm[valid], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_extrapolate_border_geometry_pad_zero_and_damped_slope() -> None:
    pts = _planar_points(16, 24, z=2.0, focal=40.0)
    pts[1, 1, 2] = 0.0
    nrm = _planar_normals(16, 24)
    out_pts, out_nrm, valid = extrapolate_border_geometry(pts, nrm, 40.0, pad=0)
    assert out_pts.shape == (16, 24, 3)
    assert out_nrm.shape == (16, 24, 3)
    assert not valid[1, 1]
    assert np.all(np.isfinite(out_pts))

    xs = np.linspace(1.5, 3.5, 32, dtype=np.float32)[None, :]
    z_grid = np.broadcast_to(xs, (24, 32)).copy()
    u = (np.arange(32, dtype=np.float32) + 0.5 - 16.0) / 50.0
    v = (np.arange(24, dtype=np.float32) + 0.5 - 12.0) / 50.0
    gx, gy = np.meshgrid(u, v)
    sloped_pts = np.asarray(
        np.stack([gx * z_grid, gy * z_grid, z_grid], axis=-1),
        dtype=np.float32,
    )
    ext_s, _, val_s = extrapolate_border_geometry(
        sloped_pts, _planar_normals(24, 32), 50.0, pad=8
    )
    assert np.all(val_s)
    assert float(ext_s[:, :, 2].min()) > 0.5
    assert float(ext_s[:, :, 2].max()) < 10.0


def test_prepare_scene_geometry_falls_back_when_lama_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = RefineConfig(
        border_outpaint=True,
        lama_checkpoint=tmp_path / "missing-lama.pt",
    )
    moge = _FakeMoge(bad_pixel=True)
    with caplog.at_level(logging.WARNING):
        geom = prepare_scene_geometry(
            _dummy_prepared(32, 48), cfg, torch.device("cpu"), moge=moge
        )
    assert geom.pad == 0
    assert geom.rgb.shape[:2] == (32, 48)
    assert np.all(geom.source_mask)
    assert not geom.valid_mask[2, 2]
    assert moge.unloaded
    assert "big-lama" in caplog.text.lower() or "border" in caplog.text.lower()


def test_prepare_scene_geometry_outpaints_borders_when_available(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    cfg = RefineConfig(
        border_outpaint=True, lama_checkpoint=ckpt, max_tilt_deg=15.0
    )
    prepared = _dummy_prepared(64, 64, focal_px=60.0)
    moge = _FakeMoge()
    lama = _FakeLama(ckpt)
    geom = prepare_scene_geometry(
        prepared, cfg, torch.device("cpu"), moge=moge, lama=lama
    )
    assert geom.pad > 0
    assert geom.rgb.shape[:2] == (64 + 2 * geom.pad, 64 + 2 * geom.pad)
    assert int(geom.source_mask.sum()) == 64 * 64
    p = geom.pad
    assert np.array_equal(geom.rgb[p : p + 64, p : p + 64], prepared.rgb)
    assert tuple(geom.rgb[0, 0]) == (25, 180, 90)
    assert moge.unloaded and lama.unloaded


def test_prepare_scene_geometry_respects_no_border_outpaint(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    cfg = RefineConfig(border_outpaint=False, lama_checkpoint=ckpt)
    lama = _FakeLama(ckpt)
    geom = prepare_scene_geometry(
        _dummy_prepared(32, 48),
        cfg,
        torch.device("cpu"),
        moge=_FakeMoge(),
        lama=lama,
    )
    assert geom.pad == 0
    assert len(lama.calls) == 0


def _assert_layered_geometry_outputs(
    geom: GeometryData, prepared: PreparedImage
) -> None:
    p = geom.pad
    assert p > 0
    assert np.array_equal(
        geom.rgb[p + 16 : p + 48, p + 16 : p + 48],
        prepared.rgb[16:48, 16:48],
    )
    assert np.array_equal(geom.rgb[p + 2, p + 2], prepared.rgb[2, 2])
    assert tuple(geom.rgb[p + 15, p + 32]) == (25, 180, 90)
    assert geom.points_3d[p + 32, p + 32, 2] == pytest.approx(1.5, abs=1e-3)
    assert geom.points_3d[p + 2, p + 2, 2] == pytest.approx(3.0, abs=1e-3)
    assert geom.points_3d[p + 15, p + 32, 2] == pytest.approx(3.0, abs=1e-3)
    assert np.all(np.isfinite(geom.points_3d[geom.valid_mask]))
    assert geom.extra_points is not None
    assert geom.extra_normals is not None
    assert geom.extra_rgb is not None
    assert geom.extra_points.shape == (32 * 32, 3)
    assert geom.extra_normals.shape == (32 * 32, 3)
    assert geom.extra_rgb.shape == (32 * 32, 3)
    assert np.allclose(geom.extra_points[:, 2], 3.0, atol=1e-3)
    assert np.all(geom.extra_rgb == np.array([25, 180, 90], dtype=np.uint8))


def test_prepare_scene_geometry_layered_mode_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setattr(geom_mod, "SubjectMattingModel", _FakeMatting)
    cfg = RefineConfig(
        border_outpaint=True,
        layered=True,
        lama_checkpoint=ckpt,
        max_tilt_deg=15.0,
    )
    prepared = _dummy_prepared(64, 64, focal_px=60.0)
    moge = _FakeMoge()
    lama = _FakeLama(ckpt)
    geom = prepare_scene_geometry(
        prepared, cfg, torch.device("cpu"), moge=moge, lama=lama
    )
    matting = _FakeMatting.last_instance
    assert matting is not None
    assert matting.called and matting.unloaded
    assert lama.unloaded and moge.unloaded
    assert len(moge.calls) == 2
    assert len(lama.calls) == 1
    _assert_layered_geometry_outputs(geom, prepared)


def test_prepare_scene_geometry_layered_multires_poisson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setattr(geom_mod, "SubjectMattingModel", _FakeMatting)
    monkeypatch.setattr(geom_mod, "_MAX_POISSON_EDGE", 32)
    cfg = RefineConfig(
        border_outpaint=False, layered=True, lama_checkpoint=ckpt
    )
    geom = prepare_scene_geometry(
        _dummy_prepared(64, 64, focal_px=60.0),
        cfg,
        torch.device("cpu"),
        moge=_FakeMoge(),
        lama=_FakeLama(ckpt),
    )
    assert geom.pad == 0
    assert geom.points_3d.shape == (64, 64, 3)
    assert np.all(np.isfinite(geom.points_3d[geom.valid_mask]))


def test_prepare_scene_geometry_layered_masks_invalid_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setattr(geom_mod, "SubjectMattingModel", _FakeMatting)
    cfg = RefineConfig(
        border_outpaint=True,
        layered=True,
        lama_checkpoint=ckpt,
        max_tilt_deg=15.0,
    )
    geom = prepare_scene_geometry(
        _dummy_prepared(64, 64, focal_px=60.0),
        cfg,
        torch.device("cpu"),
        moge=_FakeMoge(bad_pixel=True),
        lama=_FakeLama(ckpt),
    )
    p = geom.pad
    assert p > 0
    assert not geom.valid_mask[p + 2, p + 2]
    assert np.all(np.isfinite(geom.points_3d[geom.valid_mask]))
    assert np.all(geom.points_3d[geom.valid_mask, 2] > 0.0)


class _AllInvalidMoge(MogeGeometryModel):
    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del focal_px, device
        h, w = rgb.shape[:2]
        pts = np.full((h, w, 3), np.nan, dtype=np.float32)
        return pts, _planar_normals(h, w)

    def unload(self) -> None:
        pass


def test_prepare_scene_geometry_layered_all_invalid_fg_marks_none_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setattr(geom_mod, "SubjectMattingModel", _FakeMatting)
    cfg = RefineConfig(
        border_outpaint=True,
        layered=True,
        lama_checkpoint=ckpt,
        max_tilt_deg=15.0,
    )
    geom = prepare_scene_geometry(
        _dummy_prepared(64, 64, focal_px=60.0),
        cfg,
        torch.device("cpu"),
        moge=_AllInvalidMoge(),
        lama=_FakeLama(ckpt),
    )
    assert not np.any(geom.valid_mask)
    assert geom.extra_points is None
    assert geom.extra_normals is None
    assert geom.extra_rgb is None


def test_prepare_scene_geometry_layered_missing_lama_falls_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = RefineConfig(
        border_outpaint=True,
        layered=True,
        lama_checkpoint=tmp_path / "missing-lama.pt",
    )
    with caplog.at_level(logging.WARNING):
        geom = prepare_scene_geometry(
            _dummy_prepared(32, 32), cfg, torch.device("cpu"), moge=_FakeMoge()
        )
    assert geom.pad == 0
    assert "big-lama" in caplog.text.lower() or "border" in caplog.text.lower()


def test_lama_outpainter_torchscript_padding_and_missing(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "stub-lama.pt"
    scripted = torch.jit.script(_StubLamaModule())
    scripted.save(str(ckpt))  # type: ignore[no-untyped-call]

    outpainter = LamaOutpainter(ckpt)
    rgb = np.full((37, 43, 3), 20, dtype=np.uint8)
    mask = np.zeros((37, 43), dtype=np.uint8)
    mask[:5, :5] = 255
    result = outpainter.inpaint(rgb, mask, torch.device("cpu"))
    assert result.shape == (37, 43, 3)
    assert tuple(result[0, 0]) == (128, 128, 128)
    assert tuple(result[20, 20]) == (20, 20, 20)
    outpainter.unload()

    missing = LamaOutpainter(tmp_path / "nope.pt")
    with pytest.raises(FileNotFoundError):
        missing.inpaint(rgb, mask, torch.device("cpu"))


class _FakeCoreMoge3:
    def eval(self) -> None:
        pass

    def to(self, device: torch.device) -> _FakeCoreMoge3:
        del device
        return self

    def infer(
        self, image: torch.Tensor, options: MoGe3InferOptions
    ) -> dict[str, torch.Tensor]:
        assert image.shape == (3, 16, 24)
        assert options.apply_mask is False
        assert options.refine_steps == 3
        return {
            "points": torch.ones((16, 24, 3), dtype=torch.float32),
            "normal": torch.zeros((16, 24, 3), dtype=torch.float32),
        }


def _load_fake_moge3(_model_id: str) -> _FakeCoreMoge3:
    return _FakeCoreMoge3()


def test_moge_wrapper_predict_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MoGe3Model, "from_pretrained", _load_fake_moge3)
    moge3 = MogeGeometryModel()
    pts3, nrm3 = moge3.predict(
        np.zeros((16, 24, 3), dtype=np.uint8), 30.0, torch.device("cpu")
    )
    assert pts3.shape == (16, 24, 3) and pts3.dtype == np.float32
    assert nrm3.shape == (16, 24, 3) and nrm3.dtype == np.float32
    moge3.unload()

    fake_v2 = types.ModuleType("moge.model.v2")
    fake_v2.MoGeModel = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=_load_fake_moge
    )
    monkeypatch.setitem(sys.modules, "moge", types.ModuleType("moge"))
    monkeypatch.setitem(
        sys.modules, "moge.model", types.ModuleType("moge.model")
    )
    monkeypatch.setitem(sys.modules, "moge.model.v2", fake_v2)

    moge2 = MogeGeometryModel(moge_version=2)
    pts, nrm = moge2.predict(
        np.zeros((16, 24, 3), dtype=np.uint8), 30.0, torch.device("cpu")
    )
    assert pts.shape == (16, 24, 3) and pts.dtype == np.float32
    assert nrm.shape == (16, 24, 3) and nrm.dtype == np.float32
    moge2.unload()


def test_cli_moge_version_and_refine_steps() -> None:
    from gs_refine.cli import parse_args

    _, _, default_cfg = parse_args(["photo.jpg"])
    assert default_cfg.moge_version == 3
    assert default_cfg.moge_refine_steps == 3

    _, _, v2_cfg = parse_args(
        ["photo.jpg", "--moge-version", "2", "--moge-refine-steps", "0"]
    )
    assert v2_cfg.moge_version == 2
    assert v2_cfg.moge_refine_steps == 0

    with pytest.raises(SystemExit):
        parse_args(["photo.jpg", "--moge-refine-steps", "4"])


def test_matting_wrapper_predict_and_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForImageSegmentation = (  # type: ignore[attr-defined]
        types.SimpleNamespace(from_pretrained=_load_fake_matting)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    matting = SubjectMattingModel()
    matte = matting.predict(
        np.zeros((16, 24, 3), dtype=np.uint8), torch.device("cpu")
    )
    assert matte.shape == (16, 24) and matte.dtype == np.uint8
    assert np.all(matte == 128)
    matting.unload()
