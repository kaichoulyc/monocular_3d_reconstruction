"""Tests for two-phase layered reconstruction FastAPI endpoints."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from sharp_studio import server
from sharp_studio.layered.matting import MaskSettings
from sharp_studio.layered.pipeline import LayeredRunner, ReconstructRequest


def _png_bytes(width: int = 16, height: int = 16) -> bytes:
    """Create minimal valid PNG bytes in memory."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 140, 160)).save(
        buf, format="PNG"
    )
    return buf.getvalue()


def _poll_until(
    client: TestClient,
    job_id: str,
    target_phases: set[str],
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Poll job status until one of ``target_phases`` is reached."""
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last.get("phase") in target_phases:
            return last
        time.sleep(0.02)
    raise AssertionError(
        f"Job {job_id} did not reach {target_phases}; last={last}"
    )


def _mock_segment(
    source: Path,
    mask_out: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Write a dummy 8-bit grayscale mask PNG and return metadata."""
    del source, device
    Image.new("L", (16, 16), color=255).save(mask_out, format="PNG")
    return {
        "width": 16,
        "height": 16,
        "focal": 20.0,
        "coverage": 1.0,
        "no_subject_detected": False,
    }


def _patch_layered_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub checkpoint availability, device, and segmenter."""
    monkeypatch.setattr(server, "availability", lambda: None)
    monkeypatch.setattr(server, "BACKEND", "torch")
    monkeypatch.setattr(
        server.Runner,
        "process",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Runner.process should not run in segment test")
        ),
    )
    monkeypatch.setattr(
        LayeredRunner,
        "segment",
        lambda self, source, mask_out, device: _mock_segment(
            source, mask_out, device
        ),
    )


def test_layered_job_pauses_at_awaiting_mask_and_serves_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify layered upload pauses at awaiting_mask and serves mask PNG."""
    _patch_layered_env(monkeypatch)
    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        status = _poll_until(client, job_id, {"awaiting_mask", "error"})
        assert status["phase"] == "awaiting_mask"

        mask_resp = client.get(f"/api/jobs/{job_id}/mask")
        assert mask_resp.status_code == 200
        assert mask_resp.headers["content-type"].startswith("image/png")
        with Image.open(io.BytesIO(mask_resp.content)) as img:
            assert img.mode == "L"


def test_paused_jobs_do_not_exhaust_max_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify paused jobs do not count against MAX_ACTIVE (3) limit."""
    _patch_layered_env(monkeypatch)
    assert server.MAX_ACTIVE == 3
    assert server.MAX_PAUSED == 8

    with TestClient(server.app) as client:
        for _ in range(4):
            resp = client.post(
                "/api/jobs?mode=layered",
                content=_png_bytes(),
                headers={"content-type": "image/png"},
            )
            assert resp.status_code == 202
            status = _poll_until(
                client, resp.json()["id"], {"awaiting_mask", "error"}
            )
            assert status["phase"] == "awaiting_mask"

        for _ in range(4):
            resp = client.post(
                "/api/jobs?mode=layered",
                content=_png_bytes(),
                headers={"content-type": "image/png"},
            )
            assert resp.status_code == 202
            _poll_until(client, resp.json()["id"], {"awaiting_mask", "error"})

        overflow = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert overflow.status_code == 429


def test_reconstruct_without_mask_reuses_auto_mask_and_supports_full_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JSON reconstruct reuses mask and mode=full runs Runner."""
    _patch_layered_env(monkeypatch)
    seen_requests: list[ReconstructRequest] = []
    seen_full_sources: list[Path] = []

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        seen_requests.append(request)
        request.splat_out.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "layered",
            "timings": {},
        }

    def fake_full_process(
        self: server.Runner,
        source: Path,
        destination: Path,
        publish: Any,
        step: Any = lambda _: None,
    ) -> dict[str, Any]:
        del publish, step
        seen_full_sources.append(source)
        destination.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "timings": {},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(server.Runner, "process", fake_full_process)
    monkeypatch.setattr(
        server.Runner,
        "ensure_predictor",
        lambda self, publish, step: (object(), torch.device("cpu")),
        raising=False,
    )

    with TestClient(server.app) as client:
        r1 = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert r1.status_code == 202
        id1 = r1.json()["id"]
        _poll_until(client, id1, {"awaiting_mask"})

        rec1 = client.post(
            f"/api/jobs/{id1}/reconstruct",
            json={"edge_grow": 1, "edge_feather": 2},
        )
        assert rec1.status_code == 202
        done1 = _poll_until(client, id1, {"ready", "error"})
        assert done1["phase"] == "ready"
        assert len(seen_requests) == 1
        assert seen_requests[0].mask_path.name == f"{id1}.mask.png"
        assert seen_requests[0].settings == MaskSettings(
            edge_grow=1, edge_feather=2
        )

        r2 = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert r2.status_code == 202
        id2 = r2.json()["id"]
        _poll_until(client, id2, {"awaiting_mask"})

        rec2 = client.post(
            f"/api/jobs/{id2}/reconstruct",
            json={"mode": "full"},
        )
        assert rec2.status_code == 202
        done2 = _poll_until(client, id2, {"ready", "error"})
        assert done2["phase"] == "ready"
        assert len(seen_full_sources) == 1
        assert seen_full_sources[0].name == f"{id2}.upload"


def test_delete_paused_job_cleans_up_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DELETE /api/jobs/{id} removes paused job and temp files."""
    _patch_layered_env(monkeypatch)
    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        storage: Path = server.app.state.storage
        assert (storage / f"{job_id}.upload").is_file()
        assert (storage / f"{job_id}.mask.png").is_file()

        deleted = client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 200
        assert not (storage / f"{job_id}.upload").exists()
        assert not (storage / f"{job_id}.mask.png").exists()
        assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_reconstruct_multipart_mask_and_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify multipart mask upload writes mask and invalid JSON returns 400."""
    _patch_layered_env(monkeypatch)
    seen_masks: list[bytes] = []

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        seen_masks.append(request.mask_path.read_bytes())
        request.splat_out.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "layered",
            "timings": {"predict": 0.1},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(
        server.Runner,
        "ensure_predictor",
        lambda self, publish, step: (object(), torch.device("cpu")),
        raising=False,
    )

    custom_buf = io.BytesIO()
    Image.new("L", (16, 16), color=128).save(custom_buf, format="PNG")
    custom_mask_bytes = custom_buf.getvalue()

    with TestClient(server.app) as client:
        r_bad = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        bad_id = r_bad.json()["id"]
        _poll_until(client, bad_id, {"awaiting_mask"})

        bad_json = client.post(
            f"/api/jobs/{bad_id}/reconstruct",
            content=b"{not-valid-json",
            headers={"content-type": "application/json"},
        )
        assert bad_json.status_code == 400

        bad_int = client.post(
            f"/api/jobs/{bad_id}/reconstruct",
            json={"edge_grow": "nope"},
        )
        assert bad_int.status_code == 400

        rec = client.post(
            f"/api/jobs/{bad_id}/reconstruct",
            data={"mode": "layered", "edge_grow": "2", "edge_feather": "3"},
            files={"mask": ("mask.png", custom_mask_bytes, "image/png")},
        )
        assert rec.status_code == 202
        done = _poll_until(client, bad_id, {"ready", "error"})
        assert done["phase"] == "ready"
        assert seen_masks == [custom_mask_bytes]
        del tmp_path


def test_runner_moves_offloaded_predictor_back_to_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Full Scene Runner restores predictor device after CPU offload."""
    moves: list[torch.device] = []

    class DummyPredictor:
        def to(self, device: torch.device) -> DummyPredictor:
            moves.append(device)
            return self

        def __call__(self, tensor: torch.Tensor, factor: torch.Tensor) -> Any:
            del tensor, factor
            return "dummy_gaussians"

    runner = server.Runner()
    runner.predictor = DummyPredictor()
    runner.device = torch.device("cpu")

    img_path = tmp_path / "src.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_path)
    monkeypatch.setattr(server, "BACKEND", "torch")
    monkeypatch.setattr(
        "sharp_studio.model.pack_scene",
        lambda result, dest, limit, cam: (
            dest.write_bytes(b"ok"),
            {"splats": 1},
        )[1],
    )
    monkeypatch.setattr(
        "sharp_studio.model.retain_gaussians",
        lambda result, dest: None,
    )

    runner.ensure_predictor(lambda *_: None, lambda _: None)  # type: ignore[no-untyped-call]
    runner.process(img_path, tmp_path / "out.splat", lambda *_: None)
    assert len(moves) == 2
    assert all(d == torch.device("cpu") for d in moves)


def test_reconstruct_passes_inpaint_and_bg_depth_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify inpaint_bg and push_bg_behind flags reach MaskSettings."""
    monkeypatch.setattr(server, "BACKEND", "torch")
    monkeypatch.setattr(server, "availability", lambda: None)
    monkeypatch.setattr(LayeredRunner, "segment", staticmethod(_mock_segment))
    seen_settings: list[MaskSettings] = []

    def fake_reconstruct(
        self: object, req: ReconstructRequest
    ) -> dict[str, Any]:
        seen_settings.append(req.settings)
        req.splat_out.write_bytes(b"\x00" * 32)
        return {
            "splats": 1,
            "predicted": 1,
            "depth": 2.0,
            "width": 8,
            "height": 8,
            "focal": 10.0,
            "backend": "cpu",
            "timings": {"predict": 0.1},
        }

    monkeypatch.setattr(
        "sharp_studio.layered.pipeline.LayeredRunner.reconstruct",
        fake_reconstruct,
    )

    with TestClient(server.app) as client:
        res = client.post("/api/jobs?mode=layered", content=_png_bytes())
        assert res.status_code == 202
        job_id = res.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        bad_bool = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"inpaint_bg": "maybe"},
        )
        assert bad_bool.status_code == 400

        bad_bg = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"bg_model": "invalid"},
        )
        assert bad_bg.status_code == 400

        ok = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={
                "inpaint_bg": False,
                "push_bg_behind": False,
                "bg_model": "sharp",
            },
        )
        assert ok.status_code == 202
        _poll_until(client, job_id, {"ready"})

    assert len(seen_settings) == 1
    settings = seen_settings[0]
    assert settings.inpaint_bg is False
    assert settings.push_bg_behind is False
    assert settings.bg_model == "sharp"


def test_bg_depth_endpoint_repacks_ready_layered_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /api/jobs/{id}/bg-depth repacks ready layered scenes."""
    monkeypatch.setattr(server, "BACKEND", "torch")
    monkeypatch.setattr(server, "availability", lambda: None)
    monkeypatch.setattr(LayeredRunner, "segment", staticmethod(_mock_segment))

    def fake_reconstruct(
        self: object, req: ReconstructRequest
    ) -> dict[str, Any]:
        req.splat_out.write_bytes(b"\x00" * 32)
        req.splat_out.with_suffix(".layers.pt").write_bytes(b"layers")
        return {
            "splats": 1,
            "predicted": 2,
            "depth": 5.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "push_bg_behind": True,
            "timings": {"predict": 0.1},
        }

    monkeypatch.setattr(
        "sharp_studio.layered.pipeline.LayeredRunner.reconstruct",
        fake_reconstruct,
    )
    monkeypatch.setattr(
        "sharp_studio.layered.merge.repack_layered_scene",
        lambda layers, splat, cfg: (
            splat.write_bytes(b"\x01" * 64),
            {
                "splats": 2,
                "predicted": 2,
                "depth": 5.0,
                "fg_splats": 1,
                "bg_splats": 1,
                "push_bg_behind": cfg.push_bg_behind,
            },
        )[1],
    )

    with TestClient(server.app) as client:
        res = client.post("/api/jobs?mode=layered", content=_png_bytes())
        job_id = res.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})
        client.post(f"/api/jobs/{job_id}/reconstruct", json={"mode": "layered"})
        ready = _poll_until(client, job_id, {"ready"})
        bg_url = ready["scene"]["bg_depth_url"]

        bad = client.post(bg_url, json={"push_bg_behind": "nope"})
        assert bad.status_code == 400

        updated = client.post(bg_url, json={"push_bg_behind": False})
        assert updated.status_code == 200
        scene = updated.json()["scene"]
        assert scene["push_bg_behind"] is False
        assert scene["splats"] == 2
        assert "?v=" in scene["url"]
