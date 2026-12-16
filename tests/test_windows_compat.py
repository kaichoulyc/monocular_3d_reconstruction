"""Tests for Windows compatibility in SHARP Studio."""

from __future__ import annotations

import mimetypes
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from sharp_studio import model, server


def test_js_mimetype_registered() -> None:
    """Verify .js files resolve to application/javascript on Windows."""
    mime_type, _ = mimetypes.guess_type("app.js")
    assert mime_type == "application/javascript"


def test_device_for_respects_cpu_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SHARP_TORCH_DEVICE=cpu forces CPU device selection."""
    monkeypatch.setenv("SHARP_TORCH_DEVICE", "cpu")
    device = model.device_for("torch")
    assert device.type == "cpu"


def test_status_endpoint_reports_device() -> None:
    """Verify /api/status returns backend, device, ready, and max_bytes."""
    with TestClient(server.app) as client:
        response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"] in {"torch", "rknn"}
    assert isinstance(payload["device"], str)
    assert isinstance(payload["ready"], bool)
    assert isinstance(payload["max_bytes"], int)


def test_read_image_and_pack_scene(tmp_path: Path) -> None:
    """Verify image reading and 32-byte-per-splat scene packing."""
    img_path = tmp_path / "sample.png"
    pixels = np.zeros((32, 48, 3), dtype=np.uint8)
    pixels[:, :, 1] = 200
    Image.fromarray(pixels, mode="RGB").save(img_path, format="PNG")

    rgb, focal = model.read_image(img_path)
    assert rgb.shape == (32, 48, 3)
    assert focal > 0

    count = 8
    gaussians = (
        torch.tensor(
            [[[0.1 * i, 0.0, 2.0 + 0.1 * i] for i in range(count)]],
            dtype=torch.float32,
        ),
        torch.full((1, count, 3), 0.05, dtype=torch.float32),
        torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0] for _ in range(count)]],
            dtype=torch.float32,
        ),
        torch.full((1, count, 3), 0.5, dtype=torch.float32),
        torch.full((1, count), 0.8, dtype=torch.float32),
    )
    splat_path = tmp_path / "scene.splat"
    meta = model.pack_scene(
        gaussians, splat_path, limit=100, camera_xy=(1.0, 1.0)
    )
    assert meta["splats"] == count
    assert splat_path.stat().st_size == count * 32


def test_export_retained_ply(tmp_path: Path) -> None:
    """Verify retained .pt Gaussians export to .ply and clean up source."""
    count = 4
    tensors = (
        torch.tensor(
            [[[0.1 * i, 0.0, 2.0] for i in range(count)]],
            dtype=torch.float32,
        ),
        torch.full((1, count, 3), 0.05, dtype=torch.float32),
        torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0] for _ in range(count)]],
            dtype=torch.float32,
        ),
        torch.full((1, count, 3), 0.5, dtype=torch.float32),
        torch.full((1, count), 0.8, dtype=torch.float32),
    )
    retained = tmp_path / "scene.pt"
    ply_out = tmp_path / "scene.ply"
    model.retain_gaussians(tensors, retained)
    assert retained.is_file()

    model.export_retained_ply(
        retained, ply_out, focal=500.0, height=64, width=64
    )
    assert ply_out.is_file()
    assert ply_out.stat().st_size > 0
    assert not retained.exists()
