"""Unit tests for the Full Scene gs-refine bridge and server integration."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from plyfile import PlyData, PlyElement

from splat_studio import server
from splat_studio.layered.gs_refine_bridge import (
    CmdSpec,
    auto_max_tilt_deg,
    build_gs_refine_cmd,
    pack_full_sh_ply_to_splat,
    run_gs_refine_full_scene,
)
from splat_studio.layered.pipeline import FullSceneRequest, LayeredRunner

_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))


def _write_test_ply(
    path: Path,
    xyz: np.ndarray,
    srgb: np.ndarray,
    opacities: np.ndarray,
) -> None:
    n = len(xyz)
    fields = (
        ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity", "scale_0", "scale_1", "scale_2"]
        + ["rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros(n, dtype=[(f, "f4") for f in fields])
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    f_dc = (srgb - 0.5) / _SH_C0
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = (
        f_dc[:, 0],
        f_dc[:, 1],
        f_dc[:, 2],
    )
    clamped = np.clip(opacities, 1e-5, 1.0 - 1e-5)
    arr["opacity"] = np.log(clamped / (1.0 - clamped))
    arr["scale_0"] = arr["scale_1"] = arr["scale_2"] = -2.0
    arr["rot_0"] = 1.0
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def test_auto_max_tilt_deg_bounds() -> None:
    """Verify telephoto FOV clamps to 6 deg and wide FOV clamps to 18 deg."""
    tele = auto_max_tilt_deg(3664, 4580, 13962.0)
    assert 6.0 <= tele <= 7.5
    wide = auto_max_tilt_deg(4000, 3000, 1500.0)
    assert wide == 18.0


def test_build_gs_refine_cmd_presets_and_auto_objects(tmp_path: Path) -> None:
    """Verify fast, high, and full command lines plus --auto-objects."""
    py = tmp_path / "python.exe"
    src = tmp_path / "in.jpg"
    ply = tmp_path / "out.ply"

    cmd_fast = build_gs_refine_cmd(
        py, CmdSpec(src, ply, "fast", False, 12.0, None)
    )
    assert "--tiled" not in cmd_fast
    assert "1024" in cmd_fast
    assert "--moge-version" in cmd_fast

    cmd_high = build_gs_refine_cmd(
        py, CmdSpec(src, ply, "high", True, 6.7, tmp_path / "prev")
    )
    assert "--tiled" in cmd_high
    assert "--auto-objects" in cmd_high
    assert "2000000" in cmd_high

    cmd_full = build_gs_refine_cmd(
        py, CmdSpec(src, ply, "full", False, 6.7, None)
    )
    assert "4580" in cmd_full
    assert "1280" in cmd_full


def test_pack_full_sh_ply_to_splat_exact_ndc_and_srgb(tmp_path: Path) -> None:
    """Verify 32-byte format, NDC scaling, direct sRGB, and sorting."""
    ply_path = tmp_path / "scene.ply"
    splat_out = tmp_path / "scene.splat"
    xyz = np.array(
        [[1.0, 2.0, 10.0], [0.0, 0.0, 5.0], [0.0, 0.0, 20.0]],
        dtype=np.float32,
    )
    srgb = np.array(
        [[0.5, 0.25, 0.75], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    opac = np.array([0.8, 0.9, 0.5], dtype=np.float32)
    _write_test_ply(ply_path, xyz, srgb, opac)

    meta = pack_full_sh_ply_to_splat(
        ply_path, splat_out, (500.0, (1000, 1000)), limit=2
    )
    assert meta["splats"] == 2
    assert meta["predicted"] == 3
    raw = splat_out.read_bytes()
    assert len(raw) == 2 * 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(2, 32)
    pos = buf[:, :12].view("<f4").reshape(2, 3)
    rgba = buf[:, 24:28]
    # Furthest retained splat (z=10) must come first.
    assert abs(float(pos[0, 2]) - 10.0) < 1e-4
    assert abs(float(pos[1, 2]) - 5.0) < 1e-4
    # sx = sy = 2 * 500 / 1000 = 1.0 -> exact metric x, y here.
    assert abs(float(pos[0, 0]) - 1.0) < 1e-4
    assert abs(float(pos[0, 1]) - 2.0) < 1e-4
    # Direct sRGB without double gamma: 0.5 * 255 ≈ 128.
    assert abs(int(rgba[0, 0]) - 128) <= 1
    assert abs(int(rgba[0, 1]) - 64) <= 1
    assert abs(int(rgba[1, 0]) - 255) <= 1


def test_run_gs_refine_full_scene_streams_stages(tmp_path: Path) -> None:
    """Verify stderr stage parsing drives callbacks and keeps .ply."""
    src = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(src)
    splat_out = tmp_path / "job.splat"
    ply_out = splat_out.with_suffix(".ply")
    _write_test_ply(
        ply_out,
        np.array([[0.0, 0.0, 5.0]], dtype=np.float32),
        np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
        np.array([0.9], dtype=np.float32),
    )
    fake_py = tmp_path / "tools" / "gs_refine" / ".venv" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_bytes(b"")

    steps: list[str] = []
    phases: list[tuple[str, int]] = []
    stderr_lines = [
        "[gs-refine] stage0_objects: 2.50s | peak VRAM 0.0 MB\n",
        "[gs-refine] stage1_geometry: 3.10s | peak VRAM 2000.0 MB\n",
        "[gs-refine] stage3_warm_fit: 5.00s | peak VRAM 2200.0 MB\n",
        "[gs-refine] stage4_round1: 12.00s | peak VRAM 4000.0 MB\n",
        "[gs-refine] stage5_export: 0.40s | peak VRAM 800.0 MB\n",
    ]

    class _FakeProc:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.stderr = io.StringIO("".join(stderr_lines))

        def wait(self) -> int:
            return 0

    req = FullSceneRequest(
        source=src,
        splat_out=splat_out,
        device=torch.device("cuda"),
        limit=100,
        publish=lambda ph, pct: phases.append((ph, pct)),
        step=steps.append,
        quality="fast",
        auto_objects=True,
    )
    with patch(
        "splat_studio.layered.gs_refine_bridge.subprocess.Popen", _FakeProc
    ):
        scene = run_gs_refine_full_scene(req, repo_root=tmp_path)
    assert scene["backend"] == "gs_refine"
    assert scene["quality"] == "fast"
    assert scene["auto_objects"] is True
    assert ply_out.is_file()
    assert splat_out.is_file() and splat_out.stat().st_size == 32
    assert "objects" in steps and "geometry" in steps and "refine" in steps
    assert scene["timings"]["refine"] == 12.0


def test_server_status_and_full_options_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/status exposes gs_refine_available and hybrid route works."""
    captured: list[tuple[str, bool, bool, str]] = []

    def _fake_full(
        self: LayeredRunner, req: FullSceneRequest
    ) -> dict[str, Any]:
        del self
        captured.append(
            (
                req.quality,
                req.auto_objects,
                req.export_meshes,
                req.object_preset,
            )
        )
        req.splat_out.write_bytes(b"\x00" * 32)
        if req.hybrid_dir is not None:
            req.hybrid_dir.mkdir(parents=True, exist_ok=True)
            (req.hybrid_dir / "scene.json").write_text("{}", encoding="utf-8")
        return {
            "splats": 1,
            "predicted": 1,
            "depth": 5.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "gs_refine",
            "mode": "full",
            "has_hybrid": req.hybrid_dir is not None,
            "timings": {"geometry": 0.1, "pack": 0.1},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct_full", _fake_full)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 90, 100)).save(buf, format="PNG")
    with TestClient(server.app) as client:
        st = client.get("/api/status")
        assert st.status_code == 200
        assert "gs_refine_available" in st.json()

        bad = client.post(
            "/api/jobs?mode=full&quality=invalid",
            content=buf.getvalue(),
            headers={"content-type": "image/png"},
        )
        assert bad.status_code == 400

        resp = client.post(
            "/api/jobs?mode=full&quality=fast&auto_objects=true"
            "&export_meshes=true&object_preset=street",
            content=buf.getvalue(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        jid = resp.json()["id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            js = client.get(f"/api/jobs/{jid}").json()
            if js["phase"] in {"ready", "error"}:
                break
            time.sleep(0.02)
        assert js["phase"] == "ready"
        assert js["scene"]["hybrid_scene_url"] == (
            f"/api/jobs/{jid}/hybrid/scene.json"
        )
        assert js["scene"]["hybrid_url"] == (
            f"/?hybrid=/api/jobs/{jid}/hybrid/scene.json"
        )
        hy = client.get(f"/api/jobs/{jid}/hybrid/scene.json")
        assert hy.status_code == 200
    assert captured == [("fast", True, True, "street")]


@pytest.mark.parametrize("bad_quality", ["ultra", ""])
def test_preset_for_quality_rejects_unknown(bad_quality: str) -> None:
    """Verify unknown quality strings raise ValueError."""
    from splat_studio.layered.gs_refine_bridge import preset_for_quality

    with pytest.raises(ValueError):
        preset_for_quality(bad_quality)


def test_hybrid_asset_refreshes_ttl_and_does_not_prune_requested_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hybrid asset access refreshes finished TTL instead of 404ing."""
    from fastapi.testclient import TestClient

    from splat_studio import server
    from splat_studio.layered.pipeline import LayeredRunner

    def _fake_full(
        self: LayeredRunner, req: FullSceneRequest
    ) -> dict[str, Any]:
        del self
        req.splat_out.write_bytes(b"\x00" * 32)
        assert req.hybrid_dir is not None
        req.hybrid_dir.mkdir(parents=True, exist_ok=True)
        (req.hybrid_dir / "scene.json").write_text("{}", encoding="utf-8")
        return {
            "splats": 1,
            "predicted": 1,
            "depth": 5.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "gs_refine",
            "mode": "full",
            "has_hybrid": True,
            "timings": {"geometry": 0.1, "pack": 0.1},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct_full", _fake_full)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 90, 100)).save(buf, format="PNG")
    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=full&quality=fast&auto_objects=true"
            "&export_meshes=true&object_preset=vehicles",
            content=buf.getvalue(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        jid = resp.json()["id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            js = client.get(f"/api/jobs/{jid}").json()
            if js["phase"] in {"ready", "error"}:
                break
            time.sleep(0.02)
        assert js["phase"] == "ready"
        stale_ts = time.monotonic() - (server.TTL + 600)
        server.app.state.jobs[jid]["finished"] = stale_ts

        hy = client.get(f"/api/jobs/{jid}/hybrid/scene.json")
        assert hy.status_code == 200
        assert server.app.state.jobs[jid]["finished"] > stale_ts


def test_reconstruct_full_forwards_export_meshes_and_preset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /reconstruct forwards export_meshes and object_preset."""
    from fastapi.testclient import TestClient

    from splat_studio import server
    from splat_studio.layered.pipeline import LayeredRunner

    captured: list[tuple[str, bool, bool, str]] = []

    def _fake_segment(
        self: LayeredRunner, source: Path, mask_out: Path, device: Any
    ) -> dict[str, Any]:
        del self, source, device
        Image.new("L", (16, 16), 255).save(mask_out)
        return {
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "coverage": 1.0,
            "no_subject_detected": False,
        }

    def _fake_full(
        self: LayeredRunner, req: FullSceneRequest
    ) -> dict[str, Any]:
        del self
        captured.append(
            (
                req.quality,
                req.auto_objects,
                req.export_meshes,
                req.object_preset,
            )
        )
        req.splat_out.write_bytes(b"\x00" * 32)
        return {
            "splats": 1,
            "predicted": 1,
            "depth": 5.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "gs_refine",
            "mode": "full",
            "has_hybrid": False,
            "timings": {"geometry": 0.1, "pack": 0.1},
        }

    monkeypatch.setattr(LayeredRunner, "segment", _fake_segment)
    monkeypatch.setattr(LayeredRunner, "reconstruct_full", _fake_full)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 90, 100)).save(buf, format="PNG")
    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=layered",
            content=buf.getvalue(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        jid = resp.json()["id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            js = client.get(f"/api/jobs/{jid}").json()
            if js["phase"] in {"awaiting_mask", "error"}:
                break
            time.sleep(0.02)
        assert js["phase"] == "awaiting_mask"

        bad = client.post(
            f"/api/jobs/{jid}/reconstruct",
            json={"mode": "full", "object_preset": "invalid"},
        )
        assert bad.status_code == 400

        rec = client.post(
            f"/api/jobs/{jid}/reconstruct",
            json={
                "mode": "full",
                "quality": "fast",
                "auto_objects": True,
                "export_meshes": True,
                "object_preset": "street",
            },
        )
        assert rec.status_code == 202
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            js = client.get(f"/api/jobs/{jid}").json()
            if js["phase"] in {"ready", "error"}:
                break
            time.sleep(0.02)
        assert js["phase"] == "ready"
    assert captured == [("fast", True, True, "street")]
