"""Opt-in live GPU end-to-end test for Subject 360° reconstruction."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from plyfile import PlyData

from splat_studio import server
from splat_studio.layered import subject360 as subject360_mod
from splat_studio.layered import subject360_fuse
from splat_studio.layered.inpaint import LAMA_CHECKPOINT
from splat_studio.layered.sam3d import sam3d_status
from splat_studio.layered.subject360_fuse import (
    Subject360FuseInput,
    Subject360FuseResult,
)

DEFAULT_IMAGE = server.WEB / "assets/example.webp"
VRAM_LIMIT_BYTES = 14 * 1024**3


def _resolve_image() -> Path:
    override = os.environ.get("SPLAT_E2E_IMAGE", "").strip()
    return Path(override) if override else DEFAULT_IMAGE


def _e2e_skip_reason(image_path: Path) -> str | None:
    if os.environ.get("SPLAT_RUN_SAM3D_E2E") != "1":
        return "Set SPLAT_RUN_SAM3D_E2E=1 to run live SAM 3D GPU E2E tests."
    if not torch.cuda.is_available():
        return "CUDA GPU is required for live Subject 360° E2E test."
    sam3d_ok, sam3d_detail = sam3d_status()
    if not sam3d_ok:
        return sam3d_detail or "SAM 3D weights/credentials unavailable."
    missing = [
        str(path)
        for path in (LAMA_CHECKPOINT, image_path)
        if not path.is_file()
    ]
    if missing:
        return f"Missing E2E prerequisites: {', '.join(missing)}"
    return None


def _poll_until(
    client: TestClient,
    job_id: str,
    target_phases: set[str],
    timeout_s: float = 420.0,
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


def _read_finite_ply_count(ply_bytes: bytes) -> int:
    """Validate finite PLY vertices/opacities and return vertex count."""
    ply = PlyData.read(io.BytesIO(ply_bytes))
    vertex = ply["vertex"]
    assert vertex.count > 0
    for field in ("x", "y", "z", "opacity"):
        values = np.asarray(vertex.data[field], dtype=np.float32)
        assert np.isfinite(values).all(), f"Non-finite PLY {field}"
    return int(vertex.count)


def _fetch_ply_count(client: TestClient, base_url: str, layer: str) -> int:
    """Prepare and download a layered PLY export and verify its vertices."""
    suffix = "" if layer == "all" else f"?layer={layer}"
    prep = client.post(f"{base_url}{suffix}")
    assert prep.status_code == 200
    res = client.get(f"{base_url}{suffix}")
    assert res.status_code == 200
    return _read_finite_ply_count(res.content)


def _verify_scene_payload(
    client: TestClient, scene: dict[str, Any]
) -> tuple[int, int]:
    """Validate Subject 360° metadata, .splat buffer, and PLY layers."""
    assert scene["mode"] == "subject360"
    assert scene["orbit_mode"] == "360"
    focus = scene["focus_center"]
    assert len(focus) == 3
    assert all(np.isfinite(float(v)) for v in focus)
    assert int(scene["subject_splats"]) > 0
    assert int(scene["splats"]) >= int(scene["subject_splats"])

    splat_res = client.get(scene["url"])
    assert splat_res.status_code == 200
    assert len(splat_res.content) == int(scene["splats"]) * 32

    all_verts = _fetch_ply_count(client, scene["prepare_ply_url"], "all")
    sub_verts = _fetch_ply_count(client, scene["prepare_ply_url"], "subject")
    assert 0 < sub_verts <= all_verts
    return all_verts, sub_verts


class _FuseRecorder:
    """Spy wrapper capturing ``Subject360FuseResult`` without altering output."""

    def __init__(self) -> None:
        self.real_fuse = subject360_fuse.fuse_moge_and_sam3d
        self.results: list[Subject360FuseResult] = []

    def __call__(self, inputs: Subject360FuseInput) -> Subject360FuseResult:
        result = self.real_fuse(inputs)
        self.results.append(result)
        return result


def _run_subject360_job(image_bytes: bytes) -> tuple[dict[str, Any], int, int]:
    """Execute the full Subject 360° FastAPI job lifecycle."""
    with TestClient(server.app) as client:
        start = client.post("/api/jobs?mode=subject360", content=image_bytes)
        assert start.status_code == 202
        job_id = str(start.json()["id"])

        paused = _poll_until(client, job_id, {"awaiting_mask"})
        assert paused["mask_meta"]["no_subject_detected"] is False

        recon = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={
                "mode": "subject360",
                "engine": "objects",
                "edge_grow": 0,
                "edge_feather": 1,
            },
        )
        assert recon.status_code == 202
        ready = _poll_until(client, job_id, {"ready"})
        scene: dict[str, Any] = ready["scene"]
        all_verts, sub_verts = _verify_scene_payload(client, scene)
    return scene, all_verts, sub_verts


def test_subject360_live_gpu_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run real BiRefNet, LaMa, MoGe-3, SAM 3D, and layer PLY exports."""
    image_path = _resolve_image()
    if reason := _e2e_skip_reason(image_path):
        pytest.skip(reason)

    recorder = _FuseRecorder()
    monkeypatch.setattr(subject360_mod, "fuse_moge_and_sam3d", recorder)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    scene, all_verts, sub_verts = _run_subject360_job(image_path.read_bytes())
    peak_bytes = int(torch.cuda.max_memory_allocated())
    assert peak_bytes < VRAM_LIMIT_BYTES, (
        f"Peak VRAM {peak_bytes / 1024**3:.2f} GiB exceeded 14 GiB limit"
    )
    assert len(recorder.results) == 1
    fused = recorder.results[0]
    assert fused.moge_count > 0
    assert fused.sam3d_count > 0

    print(
        f"\n[Subject360 E2E] image={image_path.name} "
        f"splats={scene['splats']} subject_splats={scene['subject_splats']} "
        f"(moge={fused.moge_count}, sam3d={fused.sam3d_count}) "
        f"ply_all={all_verts} ply_subject={sub_verts} "
        f"peak_vram_gib={peak_bytes / 1024**3:.2f} "
        f"timings={scene['timings']}"
    )
