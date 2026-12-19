"""Tests for two-phase layered and full-scene FastAPI endpoints."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from splat_studio import server
from splat_studio.layered.matting import MaskSettings
from splat_studio.layered.pipeline import (
    FullSceneRequest,
    LayeredRunner,
    ReconstructRequest,
)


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
    """Stub segmenter and full-scene reconstruction."""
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
        for _ in range(8):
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

        overflow = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert overflow.status_code == 429


def test_reconstruct_reuses_mask_and_supports_full_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JSON reconstruct reuses mask and mode=full calls reconstruct_full."""
    _patch_layered_env(monkeypatch)
    seen_requests: list[ReconstructRequest] = []
    seen_full: list[FullSceneRequest] = []

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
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

    def fake_full(
        self: LayeredRunner, request: FullSceneRequest
    ) -> dict[str, Any]:
        del self
        seen_full.append(request)
        request.splat_out.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "full",
            "timings": {},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(LayeredRunner, "reconstruct_full", fake_full)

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
        assert len(seen_full) == 1
        assert seen_full[0].source.name == f"{id2}.upload"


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

        bad_bool = client.post(
            f"/api/jobs/{bad_id}/reconstruct",
            json={"inpaint_bg": "maybe"},
        )
        assert bad_bool.status_code == 400

        rec = client.post(
            f"/api/jobs/{bad_id}/reconstruct",
            data={
                "mode": "layered",
                "edge_grow": "2",
                "edge_feather": "3",
                "inpaint_bg": "false",
            },
            files={"mask": ("mask.png", custom_mask_bytes, "image/png")},
        )
        assert rec.status_code == 202
        done = _poll_until(client, bad_id, {"ready", "error"})
        assert done["phase"] == "ready"
        assert seen_masks == [custom_mask_bytes]


def test_subject360_mode_rejected_and_status_omits_360_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify subject360 mode returns 400 and status omits removed models."""
    _patch_layered_env(monkeypatch)
    with TestClient(server.app) as client:
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        for removed in (
            "lhmpp_available",
            "lhmpp_detail",
            "sam3d_body_available",
            "sam3d_body_detail",
        ):
            assert removed not in status_body
        assert "gs_refine_available" in status_body
        assert "sam3d_available" in status_body

        bad_mode = client.post(
            "/api/jobs?mode=subject360",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert bad_mode.status_code == 400
