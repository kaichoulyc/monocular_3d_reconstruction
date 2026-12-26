"""Tests for single-pass MoGe-3 point-cloud extraction and MGP1 endpoint."""

from __future__ import annotations

import asyncio
import io
import struct
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import FormData

from splat_studio import point_cloud, server
from splat_studio.point_cloud import (
    MGP1_HEADER_BYTES,
    MGP1_MAGIC,
    MGP1_POINT_STRIDE,
    MGP1_VERSION,
    PointCloudExtractor,
    compute_edge_weight,
    pack_mgp1,
)


def _jpeg_bytes(
    width: int = 32,
    height: int = 24,
    focal_35mm: int | None = None,
    focal_mm: float | None = None,
) -> bytes:
    """Create a valid in-memory JPEG with optional EXIF focal tags."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(100, 120, 140))
    exif = img.getexif()
    if focal_35mm is not None:
        exif[41989] = focal_35mm
    if focal_mm is not None:
        exif[37386] = focal_mm
    if focal_35mm is not None or focal_mm is not None:
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


class _FakeGeometryModel:
    """Stub ForegroundGeometryModel recording calls and unload counts."""

    instances: ClassVar[list[_FakeGeometryModel]] = []

    def __init__(self, moge_version: int | None = None) -> None:
        self.moge_version = moge_version
        self.calls: list[tuple[tuple[int, int, int], float | None]] = []
        self.unload_count = 0
        self.next_points: np.ndarray | None = None
        self.next_normals: np.ndarray | None = None
        self.next_mask: np.ndarray | None = None
        self.auto_focal_px = 420.0
        self.instances.append(self)

    def predict_point_cloud(
        self,
        rgb: np.ndarray,
        focal_px: float | None,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        del device
        self.calls.append((rgb.shape, focal_px))
        h, w = rgb.shape[:2]
        if self.next_points is not None and self.next_normals is not None:
            pts = self.next_points
            nrm = self.next_normals
        else:
            pts = np.zeros((h, w, 3), dtype=np.float32)
            pts[..., 2] = 3.0
            nrm = np.zeros((h, w, 3), dtype=np.float32)
            nrm[..., 2] = -1.0
        mask = (
            self.next_mask
            if self.next_mask is not None
            else np.ones((h, w), dtype=bool)
        )
        resolved = focal_px if focal_px is not None else self.auto_focal_px
        return pts, nrm, mask, float(resolved)

    def unload(self) -> None:
        self.unload_count += 1


def test_pack_mgp1_header_and_stride() -> None:
    pts = np.array([[0.1, -0.2, 2.5], [0.5, 0.3, 4.0]], dtype=np.float32)
    rgb = np.array([[255, 128, 0], [10, 20, 30]], dtype=np.uint8)
    nrm = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    edge = np.array([0.0, 1.0], dtype=np.float32)
    blob = pack_mgp1(pts, rgb, nrm, edge, (480, 640), 520.0, 3.25, model_tag=3)
    assert len(blob) == MGP1_HEADER_BYTES + 2 * MGP1_POINT_STRIDE
    magic, ver, count, w, h, focal, center_z, tag, flags = struct.unpack_from(
        "<4sIIIIffII", blob, 0
    )
    assert (magic, ver, count, w, h, tag, flags) == (
        MGP1_MAGIC,
        MGP1_VERSION,
        2,
        640,
        480,
        3,
        0,
    )
    assert focal == pytest.approx(520.0)
    assert center_z == pytest.approx(3.25)
    assert blob[36:MGP1_HEADER_BYTES] == b"\x00" * 28

    rec0 = struct.unpack_from("<3f3BB3bB", blob, MGP1_HEADER_BYTES)
    assert rec0[:3] == pytest.approx((0.1, -0.2, 2.5))
    assert rec0[3:11] == (255, 128, 0, 0, 0, 0, -127, 0)
    rec1 = struct.unpack_from(
        "<3f3BB3bB", blob, MGP1_HEADER_BYTES + MGP1_POINT_STRIDE
    )
    assert rec1[3:11] == (10, 20, 30, 255, 127, 0, 0, 0)


def test_pack_mgp1_rejects_empty_or_non_positive_depth() -> None:
    empty = np.zeros((0, 3), dtype=np.float32)
    empty_u8 = np.zeros((0, 3), dtype=np.uint8)
    empty_f = np.zeros((0,), dtype=np.float32)
    with pytest.raises(ValueError, match="no valid points"):
        pack_mgp1(empty, empty_u8, empty, empty_f, (64, 64), 100.0, 2.0, 3)

    pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.zeros((1, 3), dtype=np.uint8)
    edge = np.zeros((1,), dtype=np.float32)
    for bad_depth in (0.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="center_depth_m"):
            pack_mgp1(pts, rgb, pts, edge, (64, 64), 100.0, bad_depth, 3)

    with pytest.raises(ValueError, match="focal_px"):
        pack_mgp1(pts, rgb, pts, edge, (64, 64), 0.0, 2.0, 3)

    bad_pts = np.array([[0.0, float("nan"), 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        pack_mgp1(bad_pts, rgb, pts, edge, (64, 64), 100.0, 2.0, 3)


def test_compute_edge_weight_highlights_depth_discontinuity() -> None:
    depth = np.full((16, 16), 2.0, dtype=np.float32)
    depth[:, 8:] = 10.0
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    w = compute_edge_weight(depth, rgb)
    assert w.shape == (16, 16)
    assert w.dtype == np.float32
    assert float(w[:, 7:9].max()) > 0.7
    assert float(w[:, 0:3].mean()) < 0.1

    bad_depth = np.full((8, 8), np.inf, dtype=np.float32)
    zeros = compute_edge_weight(bad_depth, np.zeros((8, 8, 3), dtype=np.uint8))
    assert zeros.shape == (8, 8)
    assert zeros.dtype == np.float32
    assert float(zeros.max()) == 0.0


def test_extractor_resizes_uses_exif_fov_filters_and_unloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeGeometryModel.instances.clear()
    clock = [100.0]
    monkeypatch.setattr(
        point_cloud, "ForegroundGeometryModel", _FakeGeometryModel
    )
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    extractor = PointCloudExtractor()
    raw = _jpeg_bytes(width=640, height=480, focal_35mm=50)
    blob = extractor.extract(raw, max_edge=320, moge_version=3)

    assert len(_FakeGeometryModel.instances) == 1
    fake = _FakeGeometryModel.instances[0]
    assert fake.moge_version == 3
    shape, focal_px = fake.calls[0]
    assert shape == (240, 320, 3)
    expected_focal = 50.0 * (320**2 + 240**2) ** 0.5 / (36**2 + 24**2) ** 0.5
    assert focal_px == pytest.approx(expected_focal, rel=1e-3)

    _, _, count, w, h, hdr_focal, center_z, tag, _ = struct.unpack_from(
        "<4sIIIIffII", blob, 0
    )
    assert (count, w, h, tag) == (320 * 240, 320, 240, 3)
    assert hdr_focal == pytest.approx(expected_focal, rel=1e-3)
    assert center_z == pytest.approx(3.0)

    # Mask filtering & auto-FOV when EXIF focal tags are absent.
    mask = np.ones((240, 320), dtype=bool)
    mask[:10, :] = False
    fake.next_mask = mask
    fake.next_points = None
    fake.next_normals = None
    fake.auto_focal_px = 515.25
    raw_no_exif = _jpeg_bytes(width=640, height=480)
    blob_auto = extractor.extract(raw_no_exif, max_edge=320, moge_version=3)
    assert fake.calls[-1][1] is None
    _, _, count_auto, _, _, focal_auto, *_ = struct.unpack_from(
        "<4sIIIIffII", blob_auto, 0
    )
    assert count_auto == 320 * (240 - 10)
    assert focal_auto == pytest.approx(515.25)

    # EXIF tag 37386 (< 10mm * 8.4) fallback works when tag 41989 is absent.
    fake.next_mask = None
    raw_fl = _jpeg_bytes(width=640, height=480, focal_mm=5.0)
    extractor.extract(raw_fl, max_edge=320, moge_version=3)
    expected_fl = (
        (5.0 * 8.4) * (320**2 + 240**2) ** 0.5 / (36**2 + 24**2) ** 0.5
    )
    assert fake.calls[-1][1] == pytest.approx(expected_fl, rel=1e-3)

    # Inject invalid pixels and verify filtering + warm model reuse.
    bad_pts = np.ones((240, 320, 3), dtype=np.float32) * 4.0
    bad_pts[0, 0, 2] = float("nan")
    bad_pts[0, 1, 2] = 0.0
    bad_pts[0, 2, 2] = -2.0
    bad_nrm = np.zeros((240, 320, 3), dtype=np.float32)
    bad_nrm[..., 2] = -1.0
    fake.next_points = bad_pts
    fake.next_normals = bad_nrm
    blob2 = extractor.extract(raw, max_edge=320, moge_version=3)
    assert len(_FakeGeometryModel.instances) == 1
    _, _, count2, *_ = struct.unpack_from("<4sIIIIffII", blob2, 0)
    assert count2 == 320 * 240 - 3

    # Idle TTL boundary: <= 60s stays warm, > 60s unloads.
    extractor.maybe_unload_idle(100.0 + extractor.IDLE_TTL_SECONDS - 1.0)
    assert fake.unload_count == 0
    extractor.maybe_unload_idle(100.0 + extractor.IDLE_TTL_SECONDS + 1.0)
    assert fake.unload_count == 1

    # Switching version unloads previous model cleanly.
    extractor.extract(raw, max_edge=256, moge_version=3)
    first_v3 = _FakeGeometryModel.instances[-1]
    extractor.extract(raw, max_edge=256, moge_version=2)
    assert first_v3.unload_count == 1
    assert _FakeGeometryModel.instances[-1].moge_version == 2


def test_extractor_rejects_empty_and_all_invalid_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeGeometryModel.instances.clear()
    monkeypatch.setattr(
        point_cloud, "ForegroundGeometryModel", _FakeGeometryModel
    )
    extractor = PointCloudExtractor()
    with pytest.raises(ValueError, match="image"):
        extractor.extract(b"")
    with pytest.raises(ValueError, match="valid"):
        extractor.extract(b"not-an-image")

    def _make_model(moge_version: int | None = None) -> _FakeGeometryModel:
        inst = _FakeGeometryModel(moge_version=moge_version)
        inst.next_points = np.zeros((24, 32, 3), dtype=np.float32)
        inst.next_normals = np.zeros((24, 32, 3), dtype=np.float32)
        return inst

    monkeypatch.setattr(point_cloud, "ForegroundGeometryModel", _make_model)
    with pytest.raises(ValueError, match="no valid points"):
        extractor.extract(_jpeg_bytes(), max_edge=256, moge_version=3)


def test_pointcloud_endpoint_uses_exif_fov_and_unloads_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, int]] = []
    sentinel = b"MGP1" + b"\x00" * 60

    def _fake_extract(
        self: PointCloudExtractor,
        image_bytes: bytes,
        max_edge: int = 1024,
        moge_version: int = 3,
    ) -> bytes:
        del self
        calls.append((len(image_bytes), max_edge, moge_version))
        return sentinel

    unloaded = [0]
    monkeypatch.setattr(PointCloudExtractor, "extract", _fake_extract)
    monkeypatch.setattr(
        PointCloudExtractor,
        "unload",
        lambda self: unloaded.__setitem__(0, unloaded[0] + 1),
    )

    img_bytes = _jpeg_bytes(focal_35mm=35)
    with TestClient(server.app) as client:
        resp_hi = client.post(
            "/api/pointcloud/moge3?max_edge=5000&moge_version=3"
            "&filename=photo.jpg",
            content=img_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert resp_hi.status_code == 200
        assert resp_hi.headers["content-type"] == "application/octet-stream"
        assert resp_hi.content == sentinel

        resp_lo = client.post(
            "/api/pointcloud/moge3?max_edge=64&moge_version=2",
            files={"file": ("photo.jpg", img_bytes, "image/jpeg")},
        )
        assert resp_lo.status_code == 200
        assert resp_lo.headers["content-type"] == "application/octet-stream"
        assert resp_lo.content == sentinel

        bad_ver = client.post(
            "/api/pointcloud/moge3?moge_version=4",
            content=img_bytes,
        )
        assert bad_ver.status_code == 400

        empty_raw = client.post("/api/pointcloud/moge3", content=b"")
        assert empty_raw.status_code == 400

        missing_file = client.post(
            "/api/pointcloud/moge3",
            files={"other": ("photo.jpg", img_bytes, "image/jpeg")},
        )
        assert missing_file.status_code == 400

    assert calls == [
        (len(img_bytes), 1536, 3),
        (len(img_bytes), 256, 2),
    ]
    assert unloaded[0] >= 1


def test_pointcloud_endpoint_rejects_oversized_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "MAX_UPLOAD", 16)
    with TestClient(server.app) as client:
        resp_raw = client.post("/api/pointcloud/moge3", content=b"x" * 17)
        assert resp_raw.status_code == 413
        resp_mp = client.post(
            "/api/pointcloud/moge3",
            files={"file": ("big.jpg", b"x" * 17, "image/jpeg")},
        )
        assert resp_mp.status_code == 413


def test_heavy_jobs_unload_point_cloud_extractor(tmp_path: Path) -> None:
    unloaded = [0]

    class _StubExtractor:
        def unload(self) -> None:
            unloaded[0] += 1

    class _StubRunner:
        matting: Any = None

        def reconstruct_full(self, req: Any) -> dict[str, Any]:
            del req
            return {}

        def segment(
            self, source: Path, mask_path: Path, device: Any
        ) -> dict[str, Any]:
            del source, mask_path, device
            return {}

        def reconstruct(self, req: Any) -> dict[str, Any]:
            del req
            return {}

    class _StubState:
        storage = tmp_path
        point_cloud_extractor = _StubExtractor()
        layered_runner = _StubRunner()

    state = _StubState()
    source = tmp_path / "src.jpg"
    source.write_bytes(_jpeg_bytes())
    target = tmp_path / "out.splat"
    mask = tmp_path / "mask.png"

    server._run_full_scene(
        state,
        source,
        target,
        lambda *_: None,
        lambda *_: None,
        ("high", False, False, "vehicles"),
    )
    server._run_segment(state, source, mask)
    task = server._ReconstructTask(
        state=state,
        job={"id": "j1"},
        source=source,
        mask_path=mask,
        settings=object(),
    )
    server._run_reconstruct(task, lambda *_: None, lambda *_: None)
    server._run_sam_call(state, lambda x: x, 42)
    assert unloaded[0] == 4


def test_birefnet_refine_unloads_point_cloud_extractor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unloaded = [0]

    class _StubExtractor:
        def unload(self) -> None:
            unloaded[0] += 1

    class _StubRunner:
        matting: Any = None

    class _StubState:
        storage = tmp_path
        point_cloud_extractor = _StubExtractor()
        layered_runner = _StubRunner()

    monkeypatch.setattr(
        "splat_studio.layered.matting.refine_mask_with_birefnet",
        lambda rgb, mask, matting, device: mask,
    )
    source = tmp_path / "src.jpg"
    source.write_bytes(_jpeg_bytes())
    mask_buf = io.BytesIO()
    Image.new("L", (32, 24), color=255).save(mask_buf, format="PNG")
    out = server._run_birefnet_refine(_StubState(), source, mask_buf.getvalue())
    assert out.startswith(b"\x89PNG")
    assert unloaded[0] == 1


def test_is_idle_returns_false_without_blocking_when_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeGeometryModel.instances.clear()
    clock = [100.0]
    monkeypatch.setattr(
        point_cloud, "ForegroundGeometryModel", _FakeGeometryModel
    )
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    extractor = PointCloudExtractor()
    extractor.extract(_jpeg_bytes(), max_edge=256, moge_version=3)
    result: list[bool] = []
    assert extractor._lock.acquire(blocking=False)
    try:
        start = time.perf_counter()
        probe = threading.Thread(
            target=lambda: result.append(extractor.is_idle(200.0)),
            daemon=True,
        )
        probe.start()
        probe.join(timeout=0.3)
        elapsed = time.perf_counter() - start
        assert not probe.is_alive(), "is_idle() blocked on held _lock"
        assert result == [False]
        assert elapsed < 0.3
    finally:
        extractor._lock.release()
    assert extractor.is_idle(200.0) is True


def test_failed_first_predict_arms_idle_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingModel:
        last: ClassVar[_FailingModel | None] = None

        def __init__(self, moge_version: int | None = None) -> None:
            del moge_version
            self.unload_count = 0
            _FailingModel.last = self

        def predict_point_cloud(
            self,
            rgb: np.ndarray,
            focal_px: float | None,
            device: torch.device,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            del rgb, focal_px, device
            raise RuntimeError("CUDA OOM")

        def unload(self) -> None:
            self.unload_count += 1

    clock = [100.0]
    monkeypatch.setattr(point_cloud, "ForegroundGeometryModel", _FailingModel)
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    extractor = PointCloudExtractor()
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        extractor.extract(_jpeg_bytes(), max_edge=256, moge_version=3)

    assert _FailingModel.last is not None
    assert extractor.last_used_monotonic == pytest.approx(100.0)
    assert extractor.is_idle(100.0 + extractor.IDLE_TTL_SECONDS - 1.0) is False
    assert extractor.is_idle(100.0 + extractor.IDLE_TTL_SECONDS + 1.0) is True
    extractor.maybe_unload_idle(100.0 + extractor.IDLE_TTL_SECONDS + 1.0)
    assert _FailingModel.last.unload_count == 1


def test_multipart_form_closed_on_success_and_oversized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = [0]
    orig_close = FormData.close

    async def _tracking_close(self: FormData) -> None:
        closed[0] += 1
        await orig_close(self)

    monkeypatch.setattr(FormData, "close", _tracking_close)
    monkeypatch.setattr(
        PointCloudExtractor,
        "extract",
        lambda self, image_bytes, max_edge=1024, moge_version=3: (
            b"MGP1" + b"\x00" * 60
        ),
    )

    img_bytes = _jpeg_bytes()
    with TestClient(server.app) as client:
        ok = client.post(
            "/api/pointcloud/moge3",
            files={"file": ("ok.jpg", img_bytes, "image/jpeg")},
        )
        assert ok.status_code == 200
        assert closed[0] == 1

        missing = client.post(
            "/api/pointcloud/moge3",
            files={"other": ("ok.jpg", img_bytes, "image/jpeg")},
        )
        assert missing.status_code == 400
        assert closed[0] == 2

        monkeypatch.setattr(server, "MAX_UPLOAD", 16)
        big = client.post(
            "/api/pointcloud/moge3",
            files={"file": ("big.jpg", b"x" * 17, "image/jpeg")},
        )
        assert big.status_code == 413
        assert closed[0] == 3

    class _OversizedRequest:
        headers: ClassVar[dict[str, str]] = {
            "content-type": "multipart/form-data; boundary=abc",
            "content-length": str(16 + 64 * 1024 + 1),
        }

        async def form(self) -> Any:
            raise AssertionError("request.form() should not be called")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(server._read_point_cloud_upload(_OversizedRequest()))  # type: ignore[arg-type]
    assert exc_info.value.status_code == 413


def test_foreground_predict_point_cloud_uses_mask_and_auto_fov(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from splat_studio.layered import foreground as fg_mod

    seen_opts: list[Any] = []

    class _StubMoGe3:
        def eval(self) -> _StubMoGe3:
            return self

        def to(self, _device: torch.device) -> _StubMoGe3:
            return self

        def infer(self, _tensor: torch.Tensor, opts: Any) -> dict[str, Any]:
            seen_opts.append(opts)
            pts = torch.full((24, 32, 3), 3.0, dtype=torch.float32)
            nrm = torch.zeros((24, 32, 3), dtype=torch.float32)
            nrm[..., 2] = -1.0
            mask = torch.ones((24, 32), dtype=torch.bool)
            mask[0, :] = False
            intrinsics = torch.tensor(
                [[1.2, 0.0, 0.5], [0.0, 1.5, 0.5], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            return {
                "points": pts,
                "normal": nrm,
                "mask": mask,
                "intrinsics": intrinsics,
            }

    from splat_studio.layered import moge3 as moge3_mod

    monkeypatch.setattr(
        moge3_mod.MoGe3Model,
        "from_pretrained",
        staticmethod(lambda _id: _StubMoGe3()),
    )
    model = fg_mod.ForegroundGeometryModel(moge_version=3)
    rgb = np.full((24, 32, 3), 128, dtype=np.uint8)
    pts, nrms, mask, focal_px = model.predict_point_cloud(
        rgb, None, torch.device("cpu")
    )
    assert len(seen_opts) == 1
    assert seen_opts[0].apply_mask is True
    assert seen_opts[0].fov_x is None
    assert focal_px == pytest.approx(1.5 * 24.0)
    assert pts.shape == (24, 32, 3)
    assert nrms.shape == (24, 32, 3)
    assert int(mask.sum()) == 24 * 32 - 32
