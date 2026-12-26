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


def _split_scene_png_bytes() -> bytes:
    """Create a 32x32 RGB PNG: red center subject on checkered background."""
    buf = io.BytesIO()
    img = Image.new("RGB", (32, 32), color=(0, 0, 255))
    pixels = img.load()
    assert pixels is not None
    for y in range(32):
        for x in range(32):
            if 10 <= x < 22 and 10 <= y < 22:
                pixels[x, y] = (255, 0, 0)
            elif ((x // 2) + (y // 2)) % 2 == 0:
                pixels[x, y] = (20, 20, 220)
            else:
                pixels[x, y] = (220, 220, 20)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _center_mask_png_bytes(size: int = 32) -> bytes:
    """Create a grayscale mask PNG with white center square."""
    buf = io.BytesIO()
    mask = Image.new("L", (size, size), color=0)
    pixels = mask.load()
    assert pixels is not None
    for y in range(10, 22):
        for x in range(10, 22):
            pixels[x, y] = 255
    mask.save(buf, format="PNG")
    return buf.getvalue()


def test_focus_image_export_json_keeps_job_paused_and_allows_reconstruct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JSON focus-image export returns PNG and keeps awaiting_mask."""

    def seg(
        self: LayeredRunner,
        source: Path,
        mask_out: Path,
        device: torch.device,
    ) -> dict[str, Any]:
        del self, source, device
        mask_out.write_bytes(_center_mask_png_bytes())
        return {
            "width": 32,
            "height": 32,
            "focal": 20.0,
            "coverage": 0.14,
            "no_subject_detected": False,
        }

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        request.splat_out.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 32,
            "height": 32,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "layered",
            "timings": {},
        }

    monkeypatch.setattr(LayeredRunner, "segment", seg)
    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)

    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=layered&filename=portrait.jpg",
            content=_split_scene_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        export_resp = client.post(
            f"/api/jobs/{job_id}/focus-image",
            json={
                "defocus_strength": 0.8,
                "edge_grow": 0,
                "edge_feather": 0,
            },
        )
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"].startswith("image/png")
        assert (
            'filename="portrait-focus.png"'
            in export_resp.headers["content-disposition"]
        )
        with Image.open(io.BytesIO(export_resp.content)) as out_img:
            assert out_img.mode == "RGB"
            assert out_img.size == (32, 32)
            assert out_img.getpixel((16, 16)) == (255, 0, 0)

        assert client.get(f"/api/jobs/{job_id}").json()["phase"] == (
            "awaiting_mask"
        )

        rec = client.post(f"/api/jobs/{job_id}/reconstruct", json={})
        assert rec.status_code == 202
        done = _poll_until(client, job_id, {"ready", "error"})
        assert done["phase"] == "ready"

        conflict = client.post(f"/api/jobs/{job_id}/focus-image", json={})
        assert conflict.status_code == 409


def test_focus_image_multipart_does_not_mutate_disk_mask_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multipart mask export leaves disk mask untouched and validates."""
    _patch_layered_env(monkeypatch)
    with TestClient(server.app) as client:
        assert (
            client.post(
                "/api/jobs/nonexistent/focus-image", json={}
            ).status_code
            == 404
        )

        resp = client.post(
            "/api/jobs?mode=layered",
            content=_split_scene_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        storage: Path = server.app.state.storage
        disk_mask_path = storage / f"{job_id}.mask.png"
        original_disk_mask = disk_mask_path.read_bytes()

        # Invalid strength values return 400
        for bad_val in (-0.1, 1.5, "abc", True):
            bad_resp = client.post(
                f"/api/jobs/{job_id}/focus-image",
                json={"defocus_strength": bad_val},
            )
            assert bad_resp.status_code == 400

        # Corrupt mask PNG returns 400
        corrupt = client.post(
            f"/api/jobs/{job_id}/focus-image",
            data={"defocus_strength": "0.6"},
            files={"mask": ("mask.png", b"not-a-png", "image/png")},
        )
        assert corrupt.status_code == 400

        # Valid multipart mask produces different output than all-white mask
        # without overwriting the stored mask on disk.
        all_bg_buf = io.BytesIO()
        Image.new("L", (32, 32), color=0).save(all_bg_buf, format="PNG")
        all_bg_mask = all_bg_buf.getvalue()

        default_out = client.post(
            f"/api/jobs/{job_id}/focus-image",
            json={"defocus_strength": 0.9, "edge_feather": 0},
        )
        edited_out = client.post(
            f"/api/jobs/{job_id}/focus-image",
            data={
                "defocus_strength": "0.9",
                "edge_grow": "0",
                "edge_feather": "0",
            },
            files={"mask": ("mask.png", all_bg_mask, "image/png")},
        )
        assert default_out.status_code == 200
        assert edited_out.status_code == 200
        assert default_out.content != edited_out.content
        assert disk_mask_path.read_bytes() == original_disk_mask


def test_sam3_endpoints_and_unload_before_reconstruct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SAM 3 point/text routes, validation, 503 auth, and unload."""
    from splat_studio.layered.sam3_refine import (
        Sam3AuthError,
        Sam3Refiner,
        SamPointResult,
        SamTextInstance,
    )

    _patch_layered_env(monkeypatch)
    monkeypatch.setattr(
        "splat_studio.layered.sam3_refine.sam3_status",
        lambda: (True, None),
    )

    unloaded: list[bool] = []
    sample_png = _center_mask_png_bytes(32)

    def fake_points(
        self: Sam3Refiner,
        job_id: str,
        source: Path,
        prompt: Any,
        device: torch.device,
    ) -> SamPointResult:
        del self, job_id, source, device
        assert len(prompt.points) >= 1
        return SamPointResult(mask_png=sample_png, iou_score=0.91)

    def fake_text(
        self: Sam3Refiner,
        source: Path,
        text: str,
        threshold: float,
        device: torch.device,
    ) -> list[SamTextInstance]:
        del self, source, threshold, device
        assert text == "person"
        return [
            SamTextInstance(
                index=0,
                score=0.94,
                bbox=(2, 2, 14, 14),
                area_fraction=0.5,
                mask_png=sample_png,
            )
        ]

    def fake_unload(self: Sam3Refiner) -> None:
        del self
        unloaded.append(True)

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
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

    monkeypatch.setattr(Sam3Refiner, "predict_points", fake_points)
    monkeypatch.setattr(Sam3Refiner, "predict_text", fake_text)
    monkeypatch.setattr(Sam3Refiner, "unload", fake_unload)
    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)

    with TestClient(server.app) as client:
        status_body = client.get("/api/status").json()
        assert status_body["sam3_available"] is True
        assert status_body["sam3_detail"] is None

        assert (
            client.post(
                "/api/jobs/missing/sam-points",
                json={"points": [[1, 1]], "labels": [1]},
            ).status_code
            == 404
        )

        resp = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        job_id = resp.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        # Invalid point prompts return 400.
        assert (
            client.post(
                f"/api/jobs/{job_id}/sam-points",
                json={"points": [], "labels": []},
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/jobs/{job_id}/sam-points",
                json={"points": [[4, 5]], "labels": [3]},
            ).status_code
            == 400
        )

        # Valid point refinement returns grayscale PNG + IoU header.
        pt_resp = client.post(
            f"/api/jobs/{job_id}/sam-points",
            json={"points": [[8, 8]], "labels": [1]},
        )
        assert pt_resp.status_code == 200
        assert pt_resp.headers["content-type"].startswith("image/png")
        assert pt_resp.headers["x-sam3-iou"] == "0.9100"
        assert pt_resp.content == sample_png

        # Text validation + valid instance listing + serving.
        assert (
            client.post(
                f"/api/jobs/{job_id}/sam-text",
                json={"text": "   "},
            ).status_code
            == 400
        )
        text_resp = client.post(
            f"/api/jobs/{job_id}/sam-text",
            json={"text": "person", "threshold": 0.45},
        )
        assert text_resp.status_code == 200
        body = text_resp.json()
        assert len(body["instances"]) == 1
        mask_url = body["instances"][0]["mask_url"]
        inst_resp = client.get(mask_url)
        assert inst_resp.status_code == 200
        assert inst_resp.content == sample_png
        assert (
            client.get(f"/api/jobs/{job_id}/sam-instances/9").status_code == 404
        )

        # Auth errors map cleanly to 503.
        def fake_auth_fail(*args: Any, **kwargs: Any) -> SamPointResult:
            raise Sam3AuthError("no token")

        monkeypatch.setattr(Sam3Refiner, "predict_points", fake_auth_fail)
        auth_resp = client.post(
            f"/api/jobs/{job_id}/sam-points",
            json={"points": [[8, 8]], "labels": [1]},
        )
        assert auth_resp.status_code == 503

        # Phase 2 reconstruct unloads SAM 3 before heavy 3D stages run.
        unloaded.clear()
        rec = client.post(f"/api/jobs/{job_id}/reconstruct", json={})
        assert rec.status_code == 202
        done = _poll_until(client, job_id, {"ready", "error"})
        assert done["phase"] == "ready"
        assert len(unloaded) >= 1
        assert (
            client.post(
                f"/api/jobs/{job_id}/sam-points",
                json={"points": [[8, 8]], "labels": [1]},
            ).status_code
            == 409
        )


def test_refine_birefnet_endpoint_returns_png_and_unloads_sam3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify refine-birefnet returns PNG, unloads SAM 3, and validates."""
    import numpy as np

    from splat_studio.layered import matting
    from splat_studio.layered.sam3_refine import Sam3Refiner

    _patch_layered_env(monkeypatch)
    unloaded_sam: list[bool] = []
    seen_fg: list[int] = []

    def fake_unload(self: Sam3Refiner) -> None:
        del self
        unloaded_sam.append(True)

    def fake_refine(
        rgb: Any, mask: Any, matting_model: Any, device: torch.device
    ) -> Any:
        del rgb, matting_model, device
        fg_count = int(np.count_nonzero(mask >= 128))
        if fg_count == 0:
            raise ValueError("Mask has no foreground pixels to refine.")
        seen_fg.append(fg_count)
        out = np.zeros_like(mask, dtype=np.uint8)
        out[4:12, 4:12] = 200
        return out

    monkeypatch.setattr(Sam3Refiner, "unload", fake_unload)
    monkeypatch.setattr(matting, "refine_mask_with_birefnet", fake_refine)

    def fake_reconstruct(
        self: LayeredRunner, req: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        req.splat_out.write_bytes(b"splat")
        return {
            "splats": 10,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "layered",
            "timings": {},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct", fake_reconstruct)

    with TestClient(server.app) as client:
        assert (
            client.post("/api/jobs/missing/refine-birefnet").status_code == 404
        )
        resp = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(16, 16),
            headers={"content-type": "image/png"},
        )
        job_id = resp.json()["id"]
        _poll_until(client, job_id, {"awaiting_mask"})

        storage: Path = server.app.state.storage
        disk_mask_path = storage / f"{job_id}.mask.png"
        original_disk_mask = disk_mask_path.read_bytes()

        # Multipart with edited mask returns 200 grayscale PNG and keeps pause.
        buf = io.BytesIO()
        edited = Image.new("L", (16, 16), color=0)
        for y in range(2, 14):
            for x in range(2, 14):
                edited.putpixel((x, y), 255)
        edited.save(buf, format="PNG")
        ref_resp = client.post(
            f"/api/jobs/{job_id}/refine-birefnet",
            files={"mask": ("mask.png", buf.getvalue(), "image/png")},
        )
        assert ref_resp.status_code == 200
        assert ref_resp.headers["content-type"].startswith("image/png")
        assert len(unloaded_sam) == 1
        assert seen_fg == [144]
        assert disk_mask_path.read_bytes() == original_disk_mask
        assert client.get(f"/api/jobs/{job_id}").json()["phase"] == (
            "awaiting_mask"
        )
        with Image.open(io.BytesIO(ref_resp.content)) as out_img:
            assert out_img.mode == "L"
            assert out_img.size == (16, 16)
            assert out_img.getpixel((8, 8)) == 200

        # Empty mask returns 400.
        empty_buf = io.BytesIO()
        Image.new("L", (16, 16), color=0).save(empty_buf, format="PNG")
        assert (
            client.post(
                f"/api/jobs/{job_id}/refine-birefnet",
                files={"mask": ("mask.png", empty_buf.getvalue(), "image/png")},
            ).status_code
            == 400
        )

        # Corrupt mask PNG returns 400.
        assert (
            client.post(
                f"/api/jobs/{job_id}/refine-birefnet",
                files={"mask": ("mask.png", b"not-a-png", "image/png")},
            ).status_code
            == 400
        )

        # Without multipart, falls back to the stored disk mask.
        json_resp = client.post(f"/api/jobs/{job_id}/refine-birefnet")
        assert json_resp.status_code == 200
        assert seen_fg[-1] == 256

        # After reconstruct leaves awaiting_mask, returns 409.
        rec = client.post(f"/api/jobs/{job_id}/reconstruct", json={})
        assert rec.status_code == 202
        _poll_until(client, job_id, {"ready", "error"})
        assert (
            client.post(f"/api/jobs/{job_id}/refine-birefnet").status_code
            == 409
        )


def test_headless_root_and_removed_video_routes() -> None:
    """Verify headless root JSON, status fields, and removed video routes."""
    client = TestClient(server.app)
    root = client.get("/")
    assert root.status_code == 200
    assert root.json() == {"service": "splat-studio", "status": "ok"}
    st = client.get("/api/status").json()
    assert "ffmpeg_available" not in st
    assert "example" not in st
    assert client.post("/api/video/mp4", content=b"webm").status_code == 404
    assert client.post("/api/video/sessions", json={}).status_code == 404
