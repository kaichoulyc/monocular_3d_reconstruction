"""Unit tests for pure-PyTorch SAM 3D Body math, checkpoints, and crops."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from splat_studio.layered.sam3d_body import (
    Sam3DBodyAuthError,
    resolve_sam3d_body_checkpoints,
    sam3d_body_status,
)
from splat_studio.layered.sam3d_body_math import (
    batch_6d_from_xyz,
    batch_xyz_from_6d,
    compact_cont_to_model_params_body,
    compact_cont_to_model_params_hand,
    compact_model_params_to_cont_body,
    euler_xyz_to_rotmat,
    euler_xzy_to_rotmat,
    fix_wrist_euler,
    rot6d_to_rotmat,
    rotmat_to_euler_xyz,
    rotmat_to_euler_xzy,
    rotmat_to_euler_zyx,
    unitquat_to_rotmat,
)
from splat_studio.layered.sam3d_body_models import prepare_crop_batch


def test_rotation_and_euler_conversions_match_scipy() -> None:
    """Verify Euler XYZ, ZYX, XZY, 6D, and xyzw quaternion parity."""
    rng = np.random.default_rng(123)
    mats_np = (
        Rotation.random(32, random_state=rng).as_matrix().astype(np.float32)
    )
    mats = torch.from_numpy(mats_np)

    xyz = rotmat_to_euler_xyz(mats)
    torch.testing.assert_close(
        euler_xyz_to_rotmat(xyz), mats, atol=1e-5, rtol=1e-4
    )
    zyx = rotmat_to_euler_zyx(mats)
    recon_zyx = (
        Rotation.from_euler("ZYX", zyx.numpy()).as_matrix().astype(np.float32)
    )
    np.testing.assert_allclose(recon_zyx, mats_np, atol=1e-5)

    xzy = rotmat_to_euler_xzy(mats)
    torch.testing.assert_close(
        euler_xzy_to_rotmat(xzy), mats, atol=1e-5, rtol=1e-4
    )
    recon_xzy = (
        Rotation.from_euler("XZY", xzy.numpy()).as_matrix().astype(np.float32)
    )
    np.testing.assert_allclose(recon_xzy, mats_np, atol=1e-5)

    quats = torch.from_numpy(
        Rotation.from_matrix(mats_np).as_quat().astype(np.float32)
    )
    torch.testing.assert_close(
        unitquat_to_rotmat(quats), mats, atol=1e-5, rtol=1e-4
    )
    rot6d = torch.cat((mats[:, :, 0], mats[:, :, 1]), dim=-1)
    torch.testing.assert_close(
        rot6d_to_rotmat(rot6d), mats, atol=1e-5, rtol=1e-4
    )
    e_round = batch_xyz_from_6d(batch_6d_from_xyz(xyz * 0.5))
    torch.testing.assert_close(
        euler_xyz_to_rotmat(e_round),
        euler_xyz_to_rotmat(xyz * 0.5),
        atol=1e-5,
        rtol=1e-4,
    )


def test_mhr_continuous_parameter_roundtrip_and_wrist_fix() -> None:
    """Verify MHR 260D<->133D body params, 54D hand decode, and wrist clamp."""
    torch.manual_seed(7)
    body_params = torch.randn(4, 133) * 0.25
    cont = compact_model_params_to_cont_body(body_params)
    assert cont.shape == (4, 260)
    recovered = compact_cont_to_model_params_body(cont)
    torch.testing.assert_close(recovered, body_params, atol=1e-5, rtol=1e-4)

    hand_cont = torch.zeros(2, 54)
    hand_cont[:, ::2] = 0.0
    hand_cont[:, 1::2] = 1.0
    hand_params = compact_cont_to_model_params_hand(hand_cont)
    assert hand_params.shape == (2, 27)
    assert torch.isfinite(hand_params).all()

    bad_wrist = torch.tensor([[[3.1, 0.2, -3.0], [-0.3, 0.1, 0.2]]])
    fixed = fix_wrist_euler(bad_wrist)
    assert fixed.shape == bad_wrist.shape
    assert float(fixed[0, 0, 0].abs()) < float(bad_wrist[0, 0, 0].abs())


def test_sam3d_body_status_and_checkpoints_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify local checkpoint dir, incomplete error, and missing HF auth."""
    monkeypatch.delenv("SPLAT_SAM3D_BODY_DIR", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    with (
        patch(
            "splat_studio.layered.sam3d_body.try_to_load_from_cache",
            return_value=None,
        ),
        patch("splat_studio.layered.sam3d_body.get_token", return_value=None),
    ):
        ok, detail = sam3d_body_status()
    assert ok is False
    assert detail is not None and "facebook/sam-3d-body-dinov3" in detail

    (tmp_path / "model_config.yaml").write_text("TRAIN: {}\n", encoding="utf-8")
    monkeypatch.setenv("SPLAT_SAM3D_BODY_DIR", str(tmp_path))
    ok_inc, detail_inc = sam3d_body_status()
    assert ok_inc is False
    assert detail_inc is not None
    with pytest.raises(Sam3DBodyAuthError):
        resolve_sam3d_body_checkpoints()

    (tmp_path / "model.ckpt").write_bytes(b"ckpt")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/mhr_model.pt").write_bytes(b"mhr")
    ok_full, detail_full = sam3d_body_status()
    assert ok_full is True
    assert detail_full is None
    ckpts = resolve_sam3d_body_checkpoints()
    assert ckpts.model_ckpt == tmp_path / "model.ckpt"
    assert ckpts.mhr_model_pt == tmp_path / "assets/mhr_model.pt"

    monkeypatch.delenv("SPLAT_SAM3D_BODY_DIR", raising=False)
    with (
        patch(
            "splat_studio.layered.sam3d_body.hf_hub_download",
            side_effect=PermissionError("401"),
        ),
        pytest.raises(Sam3DBodyAuthError),
    ):
        resolve_sam3d_body_checkpoints()


def test_prepare_crop_batch_shapes() -> None:
    """Verify 512x512 affine crop batch tensor shapes and mask score."""
    rgb = np.full((120, 90, 3), 128, dtype=np.uint8)
    mask = np.zeros((120, 90), dtype=np.uint8)
    mask[20:100, 20:70] = 255
    box = np.array([20.0, 20.0, 70.0, 100.0], dtype=np.float32)
    cam_int = torch.tensor(
        [[[200.0, 0.0, 45.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    crop = prepare_crop_batch(rgb, mask, box, cam_int)
    assert crop.img.shape == (1, 3, 512, 512)
    assert crop.mask.shape == (1, 1, 512, 512)
    assert float(crop.mask_score.item()) == 1.0
    assert crop.affine_trans.shape == (1, 2, 3)
