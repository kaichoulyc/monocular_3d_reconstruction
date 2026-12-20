"""Tests for automatic post-generation asset autosaving."""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from splat_studio import server
from splat_studio.autosave import (
    MAX_STEM_LENGTH,
    build_autosave_folder_name,
    resolve_autosave_dir,
    sanitize_filename_stem,
)
from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.pipeline import (
    FullSceneRequest,
    LayeredRunner,
    ReconstructRequest,
)
from splat_studio.model import retain_gaussians


def _image_bytes(fmt: str = "JPEG") -> bytes:
    """Create minimal valid image bytes for upload tests."""
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(100, 120, 140)).save(buf, format=fmt)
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
        last = dict(resp.json())
        if last.get("phase") in target_phases:
            return last
        time.sleep(0.02)
    raise AssertionError(
        f"Job {job_id} did not reach {target_phases}; last={last}"
    )


def _write_dummy_gaussians(pt_path: Path) -> None:
    """Write a minimal valid retained ``.pt`` Gaussian bundle."""
    means = torch.tensor([[[0.0, 0.0, 2.0], [0.5, 0.1, 2.5]]])
    scales = torch.tensor([[[0.05, 0.05, 0.05], [0.05, 0.05, 0.05]]])
    quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    colors = torch.tensor([[[0.5, 0.6, 0.7], [0.2, 0.3, 0.4]]])
    opacities = torch.tensor([[0.9, 0.8]])
    retain_gaussians(
        Gaussians3D(means, scales, quats, colors, opacities), pt_path
    )


def _mock_segment(
    source: Path, mask_out: Path, device: torch.device
) -> dict[str, Any]:
    """Write a simple mask PNG and return minimal segmentation metadata."""
    del source, device
    Image.new("L", (16, 16), color=255).save(mask_out, format="PNG")
    return {
        "width": 16,
        "height": 16,
        "focal": 20.0,
        "coverage": 1.0,
        "no_subject_detected": False,
    }


def _mock_full_with_hybrid(req: FullSceneRequest) -> dict[str, Any]:
    """Write fake full-scene and hybrid outputs for autosave testing."""
    req.splat_out.write_bytes(b"splat-data")
    req.splat_out.with_suffix(".spv1").write_bytes(b"spv1-data")
    req.splat_out.with_suffix(".ply").write_bytes(b"ply\nfake")
    if req.hybrid_dir is not None:
        objects_dir = req.hybrid_dir / "objects"
        objects_dir.mkdir(parents=True, exist_ok=True)
        (req.hybrid_dir / "scene.json").write_text(
            json.dumps({"objects": ["car"]}), encoding="utf-8"
        )
        (objects_dir / "car.glb").write_bytes(b"glTF")
    return {
        "width": 16,
        "height": 16,
        "focal": 20.0,
        "splats": 2,
        "has_hybrid": req.hybrid_dir is not None,
    }


def _mock_reconstruct_with_pt(req: ReconstructRequest) -> dict[str, Any]:
    """Write fake layered artifacts plus a real retained ``.pt`` bundle."""
    req.splat_out.write_bytes(b"splat-layered")
    req.splat_out.with_suffix(".spv1").write_bytes(b"spv1-layered")
    _write_dummy_gaussians(req.splat_out.with_suffix(".pt"))
    return {
        "width": 16,
        "height": 16,
        "focal": 20.0,
        "splats": 2,
    }


def test_sanitize_filename_stem_handles_edge_cases() -> None:
    """Verify sanitization across paths, symbols, length, and reserved names."""
    assert sanitize_filename_stem("DSC_2443.jpg") == "DSC_2443"
    assert sanitize_filename_stem("my photo (1)!.png") == "my_photo_1"
    assert sanitize_filename_stem("../../evil/pic.webp") == "pic"
    assert sanitize_filename_stem(r"C:\dir\sub\pic.jpg") == "pic"
    assert sanitize_filename_stem("CON.png") == "CON_asset"
    assert sanitize_filename_stem("nul.jpg") == "nul_asset"
    assert sanitize_filename_stem(None) == "scene"
    assert sanitize_filename_stem("   ") == "scene"
    assert sanitize_filename_stem("!!!.png") == "scene"
    long_name = f"{'a' * 90}.png"
    assert len(sanitize_filename_stem(long_name)) == MAX_STEM_LENGTH


def test_build_autosave_folder_name_format() -> None:
    """Verify folder names combine sanitized stem with 8-char hex UUID."""
    first = build_autosave_folder_name("street shot.jpg")
    second = build_autosave_folder_name("street shot.jpg")
    pattern = re.compile(r"^street_shot-[0-9a-f]{8}$")
    assert pattern.match(first)
    assert pattern.match(second)
    assert first != second


def test_resolve_autosave_dir_env_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify default, override, and disable env vars for autosave dir."""
    monkeypatch.delenv("SPLAT_AUTOSAVE", raising=False)
    monkeypatch.delenv("SPLAT_AUTOSAVE_DIR", raising=False)
    assert resolve_autosave_dir(tmp_path) == tmp_path / "autosave"

    custom = tmp_path / "custom_out"
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(custom))
    assert resolve_autosave_dir(tmp_path) == custom

    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", "   ")
    assert resolve_autosave_dir(tmp_path) is None

    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(custom))
    monkeypatch.setenv("SPLAT_AUTOSAVE", "0")
    assert resolve_autosave_dir(tmp_path) is None


def test_full_job_autosaves_all_assets_including_hybrid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full-scene generation autosaves source, splats, PLY, and hybrid."""
    autosave_root = tmp_path / "autosave_full"
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(autosave_root))
    monkeypatch.setattr(
        LayeredRunner,
        "reconstruct_full",
        lambda self, req: _mock_full_with_hybrid(req),
    )

    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=full&auto_objects=true&export_meshes=true&filename=street_shot.jpg",
            content=_image_bytes("JPEG"),
        )
        assert resp.status_code == 202
        job = _poll_until(client, resp.json()["id"], {"ready", "error"})

    assert job["phase"] == "ready"
    saved_dir = Path(job["scene"]["autosave_dir"])
    assert saved_dir.parent == autosave_root
    assert re.match(r"^street_shot-[0-9a-f]{8}$", saved_dir.name)
    for rel in (
        "source.jpg",
        "scene.splat",
        "scene.spv1",
        "scene.ply",
        "hybrid/scene.json",
        "hybrid/objects/car.glb",
        "metadata.json",
    ):
        assert (saved_dir / rel).is_file(), f"Missing {rel}"
    meta = json.loads((saved_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["job_id"] == job["id"]
    assert meta["mode"] == "full"
    assert meta["source_filename"] == "street_shot.jpg"


def test_layered_job_autosaves_mask_and_exports_ply_from_pt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify layered job autosaves mask and converts retained .pt to .ply."""
    autosave_root = tmp_path / "autosave_layered"
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(autosave_root))
    monkeypatch.setattr(
        LayeredRunner,
        "segment",
        lambda self, source, mask_out, device: _mock_segment(
            source, mask_out, device
        ),
    )
    monkeypatch.setattr(
        LayeredRunner,
        "reconstruct",
        lambda self, req: _mock_reconstruct_with_pt(req),
    )

    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=layered&filename=portrait.png",
            content=_image_bytes("PNG"),
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        paused = _poll_until(client, job_id, {"awaiting_mask", "error"})
        assert paused["phase"] == "awaiting_mask"

        recon = client.post(f"/api/jobs/{job_id}/reconstruct")
        assert recon.status_code == 202
        job = _poll_until(client, job_id, {"ready", "error"})
        assert job["phase"] == "ready"

        ply_resp = client.post(f"/api/jobs/{job_id}/scene.ply")
        assert ply_resp.status_code == 200

    saved_dir = Path(job["scene"]["autosave_dir"])
    assert saved_dir.parent == autosave_root
    assert re.match(r"^portrait-[0-9a-f]{8}$", saved_dir.name)
    for rel in (
        "source.png",
        "mask.png",
        "scene.splat",
        "scene.spv1",
        "scene.ply",
        "metadata.json",
    ):
        assert (saved_dir / rel).is_file(), f"Missing {rel}"
    assert (saved_dir / "scene.ply").read_bytes().startswith(b"ply\n")


def test_autosave_disabled_and_import_not_autosaved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPLAT_AUTOSAVE=0 disables saving and imports are skipped."""
    autosave_root = tmp_path / "autosave_off"
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(autosave_root))
    monkeypatch.setenv("SPLAT_AUTOSAVE", "0")
    monkeypatch.setattr(
        LayeredRunner,
        "reconstruct_full",
        lambda self, req: _mock_full_with_hybrid(req),
    )

    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=full&filename=skip_me.jpg",
            content=_image_bytes("JPEG"),
        )
        assert resp.status_code == 202
        job = _poll_until(client, resp.json()["id"], {"ready", "error"})
        assert job["phase"] == "ready"
        assert "autosave_dir" not in job["scene"]
        assert not autosave_root.exists()

        monkeypatch.setenv("SPLAT_AUTOSAVE", "1")
        splat_payload = b"\x00" * 32
        imp = client.post(
            "/api/scenes/import?filename=existing.splat",
            content=splat_payload,
        )
        assert imp.status_code == 200
        assert not autosave_root.exists()
