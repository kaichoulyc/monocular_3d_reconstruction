"""Tests for Subject 360° orchestrator, FastAPI endpoints, and PLY layers."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from plyfile import PlyData

from splat_studio import server
from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.matting import MaskSettings
from splat_studio.layered.pipeline import LayeredRunner, ReconstructRequest
from splat_studio.layered.sam3d import Sam3DAuthError, Sam3DPrediction
from splat_studio.model import retain_gaussians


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
        last = dict(resp.json())
        if last.get("phase") in target_phases:
            return last
        time.sleep(0.02)
    raise AssertionError(
        f"Job {job_id} did not reach {target_phases}; last={last}"
    )


def _mock_segment(
    self: LayeredRunner,
    source: Path,
    mask_out: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Write a dummy 8-bit grayscale mask PNG and return metadata."""
    del self, source, device
    Image.new("L", (16, 16), color=255).save(mask_out, format="PNG")
    return {
        "width": 16,
        "height": 16,
        "focal": 20.0,
        "coverage": 1.0,
        "no_subject_detected": False,
    }


def _make_ndc_gaussians(count: int, z_val: float = 2.0) -> Gaussians3D:
    """Create valid synthetic NDC-scaled Gaussians3D on CPU."""
    pos = torch.zeros((1, count, 3), dtype=torch.float32)
    pos[0, :, 0] = torch.linspace(-0.2, 0.2, count)
    pos[0, :, 2] = z_val
    scales = torch.full((1, count, 3), 0.02, dtype=torch.float32)
    quats = torch.zeros((1, count, 4), dtype=torch.float32)
    quats[0, :, 0] = 1.0
    colors = torch.full((1, count, 3), 0.5, dtype=torch.float32)
    opacs = torch.full((1, count), 0.9, dtype=torch.float32)
    return Gaussians3D(pos, scales, quats, colors, opacs)


def test_status_exposes_sam3d_availability_without_blocking() -> None:
    """Verify /api/status surfaces hunyuan3d, lhmpp, sam3d, and body status."""
    with (
        patch(
            "splat_studio.layered.hunyuan3d.hunyuan3d_status",
            return_value=(True, "Hunyuan3D ready"),
        ),
        patch(
            "splat_studio.layered.lhmpp.lhmpp_status",
            return_value=(True, "LHM++ ready"),
        ),
        patch(
            "splat_studio.layered.sam3d.sam3d_status",
            return_value=(False, "Run hf auth login"),
        ),
        patch(
            "splat_studio.layered.sam3d_body.sam3d_body_status",
            return_value=(False, "Missing Body MHR token"),
        ),
        TestClient(server.app) as client,
    ):
        data = client.get("/api/status").json()
    assert data["ready"] is True
    assert data["hunyuan3d_available"] is True
    assert "Hunyuan3D ready" in data["hunyuan3d_detail"]
    assert data["lhmpp_available"] is True
    assert "LHM++ ready" in data["lhmpp_detail"]
    assert data["sam3d_available"] is False
    assert "hf auth login" in data["sam3d_detail"]
    assert data["sam3d_body_available"] is False
    assert "Missing Body MHR token" in data["sam3d_body_detail"]


def test_subject360_job_lifecycle_and_dual_ply_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify subject360 lifecycle, scene payload, and sequential PLY layers."""
    monkeypatch.setattr(LayeredRunner, "segment", _mock_segment)

    def fake_reconstruct_360(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        request.splat_out.write_bytes(b"\x00" * (14 * 32))
        merged = _make_ndc_gaussians(20)
        retain_gaussians(merged, request.splat_out.with_suffix(".pt"))
        return {
            "splats": 14,
            "subject_splats": 8,
            "retained_subject_splats": 12,
            "predicted": 20,
            "depth": 2.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "subject360",
            "orbit_mode": "360",
            "focus_center": [0.1, -0.2, 2.0],
            "timings": {"complete_360": 0.1},
        }

    monkeypatch.setattr(
        LayeredRunner, "reconstruct_subject360", fake_reconstruct_360
    )

    with TestClient(server.app) as client:
        up = client.post(
            "/api/jobs?mode=subject360",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert up.status_code == 202
        job_id = str(up.json()["id"])
        paused = _poll_until(client, job_id, {"awaiting_mask", "error"})
        assert paused["phase"] == "awaiting_mask"

        rec = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"mode": "subject360"},
        )
        assert rec.status_code == 202
        ready = _poll_until(client, job_id, {"ready", "error"})
        assert ready["phase"] == "ready"

        scene = ready["scene"]
        assert scene["orbit_mode"] == "360"
        assert len(scene["focus_center"]) == 3
        assert scene["subject_splats"] == 8
        assert "retained_subject_splats" not in scene

        bad_layer = client.post(f"/api/jobs/{job_id}/scene.ply?layer=bogus")
        assert bad_layer.status_code == 400

        prep_all = client.post(f"/api/jobs/{job_id}/scene.ply?layer=all")
        assert prep_all.status_code == 200
        assert prep_all.json()["url"] == f"/api/jobs/{job_id}/scene.ply"
        ply_all = client.get(f"/api/jobs/{job_id}/scene.ply?layer=all")
        assert ply_all.status_code == 200
        all_count = PlyData.read(io.BytesIO(ply_all.content))["vertex"].count
        assert all_count == 20

        storage: Path = server.app.state.storage
        assert (storage / f"{job_id}.pt").is_file()

        prep_sub = client.post(f"/api/jobs/{job_id}/scene.ply?layer=subject")
        assert prep_sub.status_code == 200
        assert (
            prep_sub.json()["url"]
            == f"/api/jobs/{job_id}/scene.ply?layer=subject"
        )
        ply_sub = client.get(f"/api/jobs/{job_id}/scene.ply?layer=subject")
        assert ply_sub.status_code == 200
        sub_count = PlyData.read(io.BytesIO(ply_sub.content))["vertex"].count
        assert sub_count == 12
        assert sub_count < all_count

        deleted = client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 200
        assert not (storage / f"{job_id}.ply").exists()
        assert not (storage / f"{job_id}.subject.ply").exists()
        assert not (storage / f"{job_id}.pt").exists()


def test_subject360_mask_stage_can_switch_from_layered_to_subject360(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify job started as layered can switch to subject360 at mask step."""
    monkeypatch.setattr(LayeredRunner, "segment", _mock_segment)
    seen_masks: list[bytes] = []

    def fake_reconstruct_360(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        seen_masks.append(request.mask_path.read_bytes())
        request.splat_out.write_bytes(b"\x00" * 32)
        return {
            "splats": 1,
            "subject_splats": 1,
            "retained_subject_splats": 1,
            "predicted": 1,
            "depth": 2.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "subject360",
            "orbit_mode": "360",
            "focus_center": [0.0, 0.0, 2.0],
            "timings": {},
        }

    monkeypatch.setattr(
        LayeredRunner, "reconstruct_subject360", fake_reconstruct_360
    )

    buf = io.BytesIO()
    Image.new("L", (16, 16), color=200).save(buf, format="PNG")
    custom_mask = buf.getvalue()

    with TestClient(server.app) as client:
        up = client.post(
            "/api/jobs?mode=layered",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        job_id = str(up.json()["id"])
        _poll_until(client, job_id, {"awaiting_mask"})

        rec = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            data={"mode": "subject360"},
            files={"mask": ("mask.png", custom_mask, "image/png")},
        )
        assert rec.status_code == 202
        ready = _poll_until(client, job_id, {"ready", "error"})
        assert ready["phase"] == "ready"
        assert ready["scene"]["mode"] == "subject360"
        assert seen_masks == [custom_mask]


def test_subject360_auth_error_returns_clean_job_error_and_cleans_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Sam3DAuthError transitions job to error and removes temp files."""
    monkeypatch.setattr(LayeredRunner, "segment", _mock_segment)

    def fail_auth(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self, request
        raise Sam3DAuthError("Authenticate with HF_TOKEN")

    monkeypatch.setattr(LayeredRunner, "reconstruct_subject360", fail_auth)

    with TestClient(server.app) as client:
        up = client.post(
            "/api/jobs?mode=subject360",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        job_id = str(up.json()["id"])
        _poll_until(client, job_id, {"awaiting_mask"})

        rec = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"mode": "subject360"},
        )
        assert rec.status_code == 202
        err = _poll_until(client, job_id, {"error", "ready"})
        assert err["phase"] == "error"
        assert "HF_TOKEN" in err["detail"]

        storage: Path = server.app.state.storage
        assert not (storage / f"{job_id}.upload").exists()
        assert not (storage / f"{job_id}.mask.png").exists()
        assert not (storage / f"{job_id}.splat").exists()
        assert not (storage / f"{job_id}.pt").exists()


def test_subject360_inpaint_uses_pad_zero_no_border_outpaint(
    tmp_path: Path,
) -> None:
    """Verify reconstruct_subject360 uses pad=0 (exact HxW) for LaMa & MoGe."""
    from splat_studio.layered.subject360 import reconstruct_subject360

    width, height = 40, 32
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (width, height), color=(60, 120, 180)).save(src)
    mask_arr = np.zeros((height, width), dtype=np.uint8)
    mask_arr[8:24, 10:30] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    seen_inpaint_shapes: list[tuple[int, int]] = []

    def fake_inpaint(
        rgb: npt.NDArray[np.uint8],
        hole_mask: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> npt.NDArray[np.uint8]:
        del hole_mask, device
        seen_inpaint_shapes.append(rgb.shape[:2])
        return rgb.copy()

    inpainter = MagicMock()
    inpainter.inpaint.side_effect = fake_inpaint

    xs = np.linspace(-0.4, 0.4, width, dtype=np.float32)
    ys = np.linspace(-0.3, 0.3, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    bg_pts = np.stack([gx * 4.0, gy * 4.0, np.full_like(gx, 4.0)], axis=-1)
    fg_pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((height, width, 3), dtype=np.float32)
    nrm[..., 2] = -1.0

    foreground = MagicMock()
    foreground.predict.side_effect = [(bg_pts, nrm), (fg_pts, nrm)]

    local_pos = torch.zeros((1, 64, 3), dtype=torch.float32)
    local_pos[0, :, 0] = torch.linspace(-0.3, 0.3, 64)
    local_pos[0, :, 2] = torch.linspace(-0.3, 0.3, 64)
    sam_local = Gaussians3D(
        mean_vectors=local_pos,
        singular_values=torch.full((1, 64, 3), 0.02, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0]] * 64], dtype=torch.float32
        ),
        colors=torch.full((1, 64, 3), 0.6, dtype=torch.float32),
        opacities=torch.full((1, 64), 0.9, dtype=torch.float32),
    )
    sam3d = MagicMock()
    sam3d.predict.return_value = Sam3DPrediction(
        gaussians_local=sam_local,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.array([0.0, 0.0, 2.2], dtype=np.float32),
        scale=np.ones((3,), dtype=np.float32),
    )

    runner = LayeredRunner(
        inpainter=inpainter, foreground=foreground, sam3d=sam3d
    )
    steps: list[str] = []
    phases: list[str] = []
    splat_out = tmp_path / "scene360.splat"
    meta = reconstruct_subject360(
        runner,
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(edge_grow=0, edge_feather=0, inpaint_bg=True),
            device=torch.device("cpu"),
            limit=5000,
            publish=lambda phase, _: phases.append(phase),
            step=steps.append,
        ),
    )

    assert seen_inpaint_shapes == [(height, width)]
    inpainter.unload.assert_called_once()
    foreground.unload.assert_called_once()
    sam3d.unload.assert_called_once()
    assert steps == [
        "inpaint",
        "predict_bg",
        "predict_fg",
        "complete_360",
        "fuse",
        "pack",
    ]
    assert phases == [
        "inpainting",
        "predicting_bg",
        "predicting_fg",
        "completing_360",
        "fusing",
        "packing",
    ]
    assert meta["mode"] == "subject360"
    assert meta["orbit_mode"] == "360"
    assert len(meta["focus_center"]) == 3
    assert meta["subject_splats"] > 0
    assert meta["retained_subject_splats"] > 0
    assert splat_out.is_file()
    assert splat_out.with_suffix(".pt").is_file()


def test_subject360_reverse_ply_order_and_mode_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify subject-then-all PLY export order and invalid mode/layer 400."""
    monkeypatch.setattr(LayeredRunner, "segment", _mock_segment)

    def fake_reconstruct_360(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        request.splat_out.write_bytes(b"\x00" * (10 * 32))
        retain_gaussians(
            _make_ndc_gaussians(10), request.splat_out.with_suffix(".pt")
        )
        return {
            "splats": 10,
            "subject_splats": 6,
            "retained_subject_splats": 6,
            "predicted": 10,
            "depth": 2.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "subject360",
            "orbit_mode": "360",
            "focus_center": [0.0, 0.0, 2.0],
            "timings": {},
        }

    monkeypatch.setattr(
        LayeredRunner, "reconstruct_subject360", fake_reconstruct_360
    )

    with TestClient(server.app) as client:
        bad_mode = client.post(
            "/api/jobs?mode=unknown",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        assert bad_mode.status_code == 400

        up = client.post(
            "/api/jobs?mode=subject360",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        job_id = str(up.json()["id"])
        _poll_until(client, job_id, {"awaiting_mask"})

        rec = client.post(f"/api/jobs/{job_id}/reconstruct", json={})
        assert rec.status_code == 202
        ready = _poll_until(client, job_id, {"ready", "error"})
        assert ready["scene"]["mode"] == "subject360"

        prep_sub = client.post(f"/api/jobs/{job_id}/scene.ply?layer=subject")
        assert prep_sub.status_code == 200
        ply_sub = client.get(f"/api/jobs/{job_id}/scene.ply?layer=subject")
        assert ply_sub.status_code == 200
        assert PlyData.read(io.BytesIO(ply_sub.content))["vertex"].count == 6

        storage: Path = server.app.state.storage
        assert (storage / f"{job_id}.pt").is_file()

        prep_all = client.post(f"/api/jobs/{job_id}/scene.ply?layer=all")
        assert prep_all.status_code == 200
        ply_all = client.get(f"/api/jobs/{job_id}/scene.ply?layer=all")
        assert ply_all.status_code == 200
        assert PlyData.read(io.BytesIO(ply_all.content))["vertex"].count == 10


def test_subject360_no_inpaint_skips_lama_and_runs_single_moge_pass(
    tmp_path: Path,
) -> None:
    """Verify inpaint_bg=False skips LaMa and uses single MoGe-3 pass."""
    from splat_studio.layered.subject360 import reconstruct_subject360

    width, height = 32, 32
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (width, height), color=(100, 120, 140)).save(src)
    mask_arr = np.zeros((height, width), dtype=np.uint8)
    mask_arr[8:24, 8:24] = 255
    Image.fromarray(mask_arr, mode="L").save(mask)

    inpainter = MagicMock()
    xs = np.linspace(-0.3, 0.3, width, dtype=np.float32)
    ys = np.linspace(-0.3, 0.3, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    fg_pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((height, width, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    foreground = MagicMock()
    foreground.predict.return_value = (fg_pts, nrm)

    local_pos = torch.zeros((1, 32, 3), dtype=torch.float32)
    local_pos[0, :, 0] = torch.linspace(-0.2, 0.2, 32)
    local_pos[0, :, 2] = torch.linspace(-0.2, 0.2, 32)
    sam_local = Gaussians3D(
        mean_vectors=local_pos,
        singular_values=torch.full((1, 32, 3), 0.02, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0]] * 32], dtype=torch.float32
        ),
        colors=torch.full((1, 32, 3), 0.5, dtype=torch.float32),
        opacities=torch.full((1, 32), 0.9, dtype=torch.float32),
    )
    sam3d = MagicMock()
    sam3d.predict.return_value = Sam3DPrediction(
        gaussians_local=sam_local,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.array([0.0, 0.0, 2.1], dtype=np.float32),
        scale=np.ones((3,), dtype=np.float32),
    )

    runner = LayeredRunner(
        inpainter=inpainter, foreground=foreground, sam3d=sam3d
    )
    meta = reconstruct_subject360(
        runner,
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=tmp_path / "cutout360.splat",
            settings=MaskSettings(
                edge_grow=0, edge_feather=0, inpaint_bg=False
            ),
            device=torch.device("cpu"),
            limit=2000,
            publish=lambda *_: None,
            step=lambda *_: None,
        ),
    )

    inpainter.inpaint.assert_not_called()
    foreground.predict.assert_called_once()
    assert meta["timings"]["inpaint"] == 0.0
    assert meta["orbit_mode"] == "360"


def test_subject360_no_inpaint_full_frame_mask_produces_zero_bg_scene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify inpaint_bg=False + full-frame 255 mask yields valid zero-BG 360."""
    from splat_studio.layered import subject360

    def fail_if_called(*args: Any, **kwargs: Any) -> Gaussians3D:
        del args, kwargs
        raise AssertionError("_lift_moge_background should not be called")

    monkeypatch.setattr(subject360, "_lift_moge_background", fail_if_called)

    width, height = 32, 32
    src = tmp_path / "src.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (width, height), color=(100, 120, 140)).save(src)
    Image.fromarray(
        np.full((height, width), 255, dtype=np.uint8), mode="L"
    ).save(mask)

    inpainter = MagicMock()
    xs = np.linspace(-0.3, 0.3, width, dtype=np.float32)
    ys = np.linspace(-0.3, 0.3, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    fg_pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((height, width, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    foreground = MagicMock()
    foreground.predict.return_value = (fg_pts, nrm)

    local_pos = torch.zeros((1, 32, 3), dtype=torch.float32)
    local_pos[0, :, 0] = torch.linspace(-0.2, 0.2, 32)
    local_pos[0, :, 2] = torch.linspace(-0.2, 0.2, 32)
    sam_local = Gaussians3D(
        mean_vectors=local_pos,
        singular_values=torch.full((1, 32, 3), 0.02, dtype=torch.float32),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0]] * 32], dtype=torch.float32
        ),
        colors=torch.full((1, 32, 3), 0.5, dtype=torch.float32),
        opacities=torch.full((1, 32), 0.9, dtype=torch.float32),
    )
    sam3d = MagicMock()
    sam3d.predict.return_value = Sam3DPrediction(
        gaussians_local=sam_local,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.array([0.0, 0.0, 2.1], dtype=np.float32),
        scale=np.ones((3,), dtype=np.float32),
    )

    runner = LayeredRunner(
        inpainter=inpainter, foreground=foreground, sam3d=sam3d
    )
    splat_out = tmp_path / "full_mask_360.splat"
    meta = subject360.reconstruct_subject360(
        runner,
        ReconstructRequest(
            source=src,
            mask_path=mask,
            splat_out=splat_out,
            settings=MaskSettings(
                edge_grow=0, edge_feather=0, inpaint_bg=False
            ),
            device=torch.device("cpu"),
            limit=2000,
            publish=lambda *_: None,
            step=lambda *_: None,
        ),
    )

    inpainter.inpaint.assert_not_called()
    foreground.predict.assert_called_once()
    assert meta["orbit_mode"] == "360"
    assert meta["splats"] > 0
    assert meta["subject_splats"] == meta["splats"]
    assert splat_out.is_file()
    assert splat_out.with_suffix(".pt").is_file()


def test_subject360_engine_routing_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify API engine=body|objects routing, 400 validation, and MHR run."""
    monkeypatch.setattr(LayeredRunner, "segment", _mock_segment)
    seen_engines: list[str] = []

    def fake_reconstruct(
        self: LayeredRunner, request: ReconstructRequest
    ) -> dict[str, Any]:
        del self
        seen_engines.append(request.subject360_engine)
        request.splat_out.write_bytes(b"\x00" * 32)
        return {
            "splats": 1,
            "subject_splats": 1,
            "retained_subject_splats": 1,
            "predicted": 1,
            "depth": 2.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "backend": "cpu",
            "mode": "subject360",
            "engine": request.subject360_engine,
            "orbit_mode": "360",
            "focus_center": [0.0, 0.0, 2.0],
            "timings": {},
        }

    monkeypatch.setattr(
        LayeredRunner, "reconstruct_subject360", fake_reconstruct
    )

    with TestClient(server.app) as client:
        up = client.post(
            "/api/jobs?mode=subject360",
            content=_png_bytes(),
            headers={"content-type": "image/png"},
        )
        job_id = str(up.json()["id"])
        _poll_until(client, job_id, {"awaiting_mask"})

        bad = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"mode": "subject360", "engine": "bogus"},
        )
        assert bad.status_code == 400

        ok_rec = client.post(
            f"/api/jobs/{job_id}/reconstruct",
            json={"mode": "subject360", "engine": "body"},
        )
        assert ok_rec.status_code == 202
        ready = _poll_until(client, job_id, {"ready", "error"})
        assert ready["scene"]["engine"] == "body"

    assert seen_engines == ["body"]

    # Direct orchestrator routing to sam3d_body + fuse_moge_and_mhr.
    from splat_studio.layered import subject360 as s360_mod
    from splat_studio.layered.sam3d_body import Sam3DBodyPrediction
    from splat_studio.layered.subject360_fuse import Subject360FuseResult

    src = tmp_path / "b.png"
    mask = tmp_path / "m.png"
    Image.new("RGB", (32, 32), color=(90, 120, 150)).save(src)
    m_arr = np.zeros((32, 32), dtype=np.uint8)
    m_arr[8:24, 8:24] = 255
    Image.fromarray(m_arr, mode="L").save(mask)

    xs = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    ys = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    fg = MagicMock()
    fg.predict.return_value = (pts, nrm)

    body_pred = Sam3DBodyPrediction(
        vertices=np.array(
            [
                [-0.2, -0.2, 1.9],
                [0.2, -0.2, 1.9],
                [0.0, 0.2, 1.9],
                [0.0, 0.0, 2.2],
            ],
            dtype=np.float32,
        ),
        faces=np.array(
            [[0, 1, 2], [0, 2, 3], [1, 3, 2], [0, 3, 1]], dtype=np.int32
        ),
        keypoints_3d=np.zeros((70, 3), dtype=np.float32),
        joint_coords=np.zeros((127, 3), dtype=np.float32),
        cam_t=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        focal_px=40.0,
    )
    body_pred.keypoints_3d[:, 2] = 2.0
    sam3d_body = MagicMock()
    sam3d_body.predict.return_value = body_pred
    fake_fused = Subject360FuseResult(
        subject_ndc=_make_ndc_gaussians(12),
        focus_center=(0.0, 0.0, 2.0),
        moge_count=8,
        sam3d_count=4,
    )
    runner = LayeredRunner(
        inpainter=MagicMock(),
        foreground=fg,
        sam3d=MagicMock(),
        sam3d_body=sam3d_body,
    )
    with patch.object(
        s360_mod, "fuse_moge_and_mhr", return_value=fake_fused
    ) as p_fuse:
        meta = s360_mod.reconstruct_subject360(
            runner,
            ReconstructRequest(
                source=src,
                mask_path=mask,
                splat_out=tmp_path / "body360.splat",
                settings=MaskSettings(inpaint_bg=False),
                device=torch.device("cpu"),
                limit=500,
                publish=lambda *_: None,
                step=lambda *_: None,
                subject360_engine="body",
            ),
        )
    sam3d_body.predict.assert_called_once()
    sam3d_body.unload.assert_called_once()
    p_fuse.assert_called_once()
    assert meta["engine"] == "body"
    assert meta["orbit_mode"] == "360"


def test_lhmpp_default_priority_and_orchestrator_routing(
    tmp_path: Path,
) -> None:
    """Verify hunyuan3d->lhmpp->body->objects priority and lhmpp routing."""
    with (
        patch(
            "splat_studio.layered.hunyuan3d.hunyuan3d_status",
            return_value=(True, "ok"),
        ),
        patch(
            "splat_studio.layered.lhmpp.lhmpp_status",
            return_value=(True, "ok"),
        ),
    ):
        assert server.resolve_subject360_engine(None) == "hunyuan3d"
    with (
        patch(
            "splat_studio.layered.hunyuan3d.hunyuan3d_status",
            return_value=(False, "missing"),
        ),
        patch(
            "splat_studio.layered.lhmpp.lhmpp_status",
            return_value=(True, "ok"),
        ),
        patch(
            "splat_studio.layered.sam3d_body.sam3d_body_status",
            return_value=(True, "ok"),
        ),
    ):
        assert server.resolve_subject360_engine(None) == "lhmpp"
    with (
        patch(
            "splat_studio.layered.hunyuan3d.hunyuan3d_status",
            return_value=(False, "missing"),
        ),
        patch(
            "splat_studio.layered.lhmpp.lhmpp_status",
            return_value=(False, "missing"),
        ),
        patch(
            "splat_studio.layered.sam3d_body.sam3d_body_status",
            return_value=(True, "ok"),
        ),
    ):
        assert server.resolve_subject360_engine(None) == "body"
    with (
        patch(
            "splat_studio.layered.hunyuan3d.hunyuan3d_status",
            return_value=(False, "missing"),
        ),
        patch(
            "splat_studio.layered.lhmpp.lhmpp_status",
            return_value=(False, "missing"),
        ),
        patch(
            "splat_studio.layered.sam3d_body.sam3d_body_status",
            return_value=(False, "missing"),
        ),
    ):
        assert server.resolve_subject360_engine(None) == "objects"

    from splat_studio.layered import subject360 as s360_mod
    from splat_studio.layered.lhmpp import LhmppPrediction
    from splat_studio.layered.subject360_fuse import Subject360FuseResult

    src = tmp_path / "l.png"
    mask = tmp_path / "lm.png"
    Image.new("RGB", (32, 32), color=(90, 120, 150)).save(src)
    m_arr = np.zeros((32, 32), dtype=np.uint8)
    m_arr[8:24, 8:24] = 255
    Image.fromarray(m_arr, mode="L").save(mask)

    xs = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    ys = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    fg = MagicMock()
    fg.predict.return_value = (pts, nrm)

    lhmpp_pred = LhmppPrediction(
        xyz=np.zeros((16, 3), dtype=np.float32),
        scaling=np.full((16, 3), 0.01, dtype=np.float32),
        rotation_wxyz=np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (16, 1)
        ),
        opacity=np.full((16,), 0.8, dtype=np.float32),
        rgb_srgb=np.full((16, 3), 0.5, dtype=np.float32),
        pose_is_fallback=False,
        pred_betas=np.zeros((10,), dtype=np.float32),
    )
    lhmpp = MagicMock()
    lhmpp.predict.return_value = lhmpp_pred
    fake_fused = Subject360FuseResult(
        subject_ndc=_make_ndc_gaussians(12),
        focus_center=(0.0, 0.0, 2.0),
        moge_count=8,
        sam3d_count=4,
    )
    runner = LayeredRunner(
        inpainter=MagicMock(),
        foreground=fg,
        sam3d=MagicMock(),
        sam3d_body=MagicMock(),
        lhmpp=lhmpp,
    )
    with patch.object(
        s360_mod, "fuse_moge_and_lhmpp", return_value=fake_fused
    ) as p_fuse:
        meta = s360_mod.reconstruct_subject360(
            runner,
            ReconstructRequest(
                source=src,
                mask_path=mask,
                splat_out=tmp_path / "lhmpp360.splat",
                settings=MaskSettings(inpaint_bg=False),
                device=torch.device("cpu"),
                limit=500,
                publish=lambda *_: None,
                step=lambda *_: None,
                subject360_engine="lhmpp",
            ),
        )
    lhmpp.predict.assert_called_once()
    lhmpp.unload.assert_called_once()
    p_fuse.assert_called_once()
    assert meta["engine"] == "lhmpp"
    assert meta["orbit_mode"] == "360"


def test_hunyuan3d_orchestrator_routing(tmp_path: Path) -> None:
    """Verify reconstruct_subject360 routes engine='hunyuan3d' cleanly."""
    from splat_studio.layered import subject360 as s360_mod
    from splat_studio.layered.hunyuan3d import Hunyuan3DPrediction
    from splat_studio.layered.subject360_fuse import Subject360FuseResult

    src = tmp_path / "hy.png"
    mask = tmp_path / "hym.png"
    Image.new("RGB", (32, 32), color=(90, 120, 150)).save(src)
    m_arr = np.zeros((32, 32), dtype=np.uint8)
    m_arr[8:24, 8:24] = 255
    Image.fromarray(m_arr, mode="L").save(mask)
    xs = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    ys = np.linspace(-0.2, 0.2, 32, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx * 2.0, gy * 2.0, np.full_like(gx, 2.0)], axis=-1)
    nrm = np.zeros((32, 32, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    fg = MagicMock()
    fg.predict.return_value = (pts, nrm)
    hy3d = MagicMock()
    hy3d.predict.return_value = MagicMock(spec=Hunyuan3DPrediction)
    fake_fused = Subject360FuseResult(
        subject_ndc=_make_ndc_gaussians(12),
        focus_center=(0.0, 0.0, 2.0),
        moge_count=8,
        sam3d_count=4,
    )
    runner = LayeredRunner(
        inpainter=MagicMock(),
        foreground=fg,
        sam3d=MagicMock(),
        sam3d_body=MagicMock(),
        lhmpp=MagicMock(),
        hunyuan3d=hy3d,
    )
    with patch.object(
        s360_mod, "fuse_moge_and_hunyuan3d", return_value=fake_fused
    ) as p_fuse:
        meta = s360_mod.reconstruct_subject360(
            runner,
            ReconstructRequest(
                source=src,
                mask_path=mask,
                splat_out=tmp_path / "hy360.splat",
                settings=MaskSettings(inpaint_bg=False),
                device=torch.device("cpu"),
                limit=500,
                publish=lambda *_: None,
                step=lambda *_: None,
                subject360_engine="hunyuan3d",
            ),
        )
    hy3d.predict.assert_called_once()
    hy3d.unload.assert_called_once()
    p_fuse.assert_called_once()
    assert meta["engine"] == "hunyuan3d"
    assert meta["orbit_mode"] == "360"
