"""Live end-to-end tests for layered and full-scene reconstruction."""

from __future__ import annotations

import io
import os
import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from plyfile import PlyData

from sharp_studio import server
from sharp_studio.layered.inpaint import LAMA_CHECKPOINT
from sharp_studio.model import CHECKPOINT as SHARP_CHECKPOINT

SAMPLE_IMAGE = server.WEB / "assets/example.webp"


def _e2e_skip_reason() -> str | None:
    if os.environ.get("SHARP_RUN_E2E") != "1":
        return "Set SHARP_RUN_E2E=1 to run live model E2E tests."
    missing = [
        str(path)
        for path in (SHARP_CHECKPOINT, LAMA_CHECKPOINT, SAMPLE_IMAGE)
        if not path.is_file()
    ]
    if missing:
        return f"Missing E2E prerequisites: {', '.join(missing)}"
    return None


def _poll_until(
    client: TestClient,
    job_id: str,
    target_phases: set[str],
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Poll job status until a target phase or error is reached."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        payload: dict[str, Any] = res.json()
        phase = str(payload.get("phase", ""))
        if phase == "error":
            pytest.fail(f"Job {job_id} failed: {payload.get('detail')}")
        if phase in target_phases:
            return payload
        time.sleep(0.5)
    pytest.fail(f"Job {job_id} timed out waiting for {target_phases}")


def _assert_finite_ply(ply_bytes: bytes) -> None:
    """Verify exported PLY vertex coordinates and opacities are finite."""
    ply = PlyData.read(io.BytesIO(ply_bytes))
    vertex = ply["vertex"]
    assert vertex.count > 0
    for field in ("x", "y", "z", "opacity"):
        values = np.asarray(vertex.data[field], dtype=np.float32)
        assert np.isfinite(values).all(), f"Non-finite PLY {field}"


def _verify_mask(client: TestClient, job_id: str) -> None:
    """Download and validate the generated subject mask dimensions."""
    mask_res = client.get(f"/api/jobs/{job_id}/mask")
    assert mask_res.status_code == 200
    assert mask_res.headers["content-type"].startswith("image/png")
    with (
        Image.open(SAMPLE_IMAGE) as src,
        Image.open(io.BytesIO(mask_res.content)) as mask_img,
    ):
        assert mask_img.size == src.size
        alpha = np.asarray(mask_img.convert("L"), dtype=np.float32) / 255.0
    coverage = float((alpha > 0.5).mean())
    assert 0.01 < coverage < 0.95, f"Unexpected mask coverage: {coverage:.3f}"


def test_layered_and_full_scene_e2e() -> None:
    """Run real BiRefNet, LaMa, ML-SHARP, MoGe-2, PLY, and Full Scene."""
    if reason := _e2e_skip_reason():
        pytest.skip(reason)

    image_bytes = SAMPLE_IMAGE.read_bytes()
    with TestClient(server.app) as client:
        start = client.post("/api/jobs?mode=layered", content=image_bytes)
        assert start.status_code == 202
        job_id = str(start.json()["id"])

        paused = _poll_until(client, job_id, {"awaiting_mask"})
        assert paused["mask_meta"]["no_subject_detected"] is False
        _verify_mask(client, job_id)

        recon = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"mode": "layered", "edge_grow": 0, "edge_feather": 1},
        )
        assert recon.status_code == 202
        ready = _poll_until(client, job_id, {"ready"})
        scene = ready["scene"]
        assert scene["splats"] > 0
        assert "predict" in scene["timings"]

        splat_res = client.get(scene["url"])
        assert splat_res.status_code == 200
        assert len(splat_res.content) == int(scene["splats"]) * 32

        prep_ply = client.post(scene["prepare_ply_url"])
        assert prep_ply.status_code == 200
        ply_res = client.get(scene["ply_url"])
        assert ply_res.status_code == 200
        _assert_finite_ply(ply_res.content)

        full = client.post("/api/jobs?mode=full", content=image_bytes)
        assert full.status_code == 202
        full_ready = _poll_until(client, str(full.json()["id"]), {"ready"})
        assert full_ready["scene"]["splats"] > 0
