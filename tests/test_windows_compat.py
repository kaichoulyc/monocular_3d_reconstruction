"""Tests for Windows compatibility, Gaussian math, and scene export."""

from __future__ import annotations

import mimetypes
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from plyfile import PlyData

from splat_studio import autosave, model, server
from splat_studio.gaussians import Gaussians3D, save_ply, unproject_gaussians


def test_js_mimetype_registered() -> None:
    """Verify .js files resolve to application/javascript on Windows."""
    mime_type, _ = mimetypes.guess_type("app.js")
    assert mime_type == "application/javascript"


def test_device_for_respects_cpu_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SPLAT_TORCH_DEVICE=cpu forces CPU device selection."""
    monkeypatch.setenv("SPLAT_TORCH_DEVICE", "cpu")
    device = model.device_for()
    assert device.type == "cpu"


def test_status_endpoint_reports_device() -> None:
    """Verify /api/status returns backend, device, ready, and max_bytes."""
    with TestClient(server.app) as client:
        response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["backend"] == "torch"
    assert isinstance(payload["device"], str)
    assert payload["ready"] is True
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
    gaussians = Gaussians3D(
        mean_vectors=torch.tensor(
            [[[0.1 * i, 0.0, 2.0 + 0.1 * i] for i in range(count)]],
            dtype=torch.float32,
        ),
        singular_values=torch.full((1, count, 3), 0.05, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0] for _ in range(count)]],
            dtype=torch.float32,
        ),
        colors=torch.full((1, count, 3), 0.5, dtype=torch.float32),
        opacities=torch.full((1, count), 0.8, dtype=torch.float32),
    )
    splat_path = tmp_path / "scene.splat"
    meta = model.pack_scene(
        gaussians, splat_path, limit=100, camera_xy=(1.0, 1.0)
    )
    assert meta["splats"] == count
    assert splat_path.stat().st_size == count * 32


def test_read_image_and_autosave_accept_mpo_jpeg(tmp_path: Path) -> None:
    """Verify camera MPF/MPO JPEGs load as RGB and map to .jpg."""
    mpo_path = tmp_path / "camera.JPG"
    primary = Image.new("RGB", (24, 16), color=(12, 34, 56))
    preview = Image.new("RGB", (8, 6), color=(90, 80, 70))
    primary.save(mpo_path, format="MPO", save_all=True, append_images=[preview])

    with Image.open(mpo_path) as opened:
        assert opened.format == "MPO"

    rgb, focal = model.read_image(mpo_path)
    assert rgb.shape == (16, 24, 3)
    assert focal > 0.0
    assert autosave._probe_image_extension(mpo_path) == ".jpg"


def test_export_retained_ply_and_unproject(tmp_path: Path) -> None:
    """Verify unproject_gaussians, finite save_ply, and export_retained_ply."""
    count = 4
    focal, width, height = 500.0, 100, 80
    g_ndc = Gaussians3D(
        mean_vectors=torch.tensor(
            [[[0.25 * (i + 1), -0.1 * i, 2.0] for i in range(count)]],
            dtype=torch.float32,
        ),
        singular_values=torch.full((1, count, 3), 0.05, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0] for _ in range(count)]],
            dtype=torch.float32,
        ),
        colors=torch.full((1, count, 3), 0.5, dtype=torch.float32),
        opacities=torch.tensor([[0.0, 0.5, 0.9, 1.0]], dtype=torch.float32),
    )
    intrinsics = torch.tensor(
        [
            [focal, 0.0, width * 0.5, 0.0],
            [0.0, focal, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    unproj = unproject_gaussians(
        g_ndc, torch.eye(4, dtype=torch.float32), intrinsics, (width, height)
    )
    assert np.isclose(
        float(unproj.mean_vectors[0, 0, 0]),
        0.25 * width / (2.0 * focal),
        atol=1e-4,
    )

    direct_ply = tmp_path / "direct.ply"
    save_ply(unproj, focal, (height, width), direct_ply)
    ply = PlyData.read(direct_ply)
    opac = np.asarray(ply["vertex"].data["opacity"], dtype=np.float32)
    assert np.all(np.isfinite(opac))

    retained = tmp_path / "scene.pt"
    ply_out = tmp_path / "scene.ply"
    model.retain_gaussians(g_ndc, retained)
    assert retained.is_file()
    model.export_retained_ply(
        retained, ply_out, focal=focal, height=height, width=width
    )
    assert ply_out.is_file()
    assert ply_out.stat().st_size > 0
    assert not retained.exists()
