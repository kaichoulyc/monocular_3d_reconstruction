"""Unit tests for pure-PyTorch LHM++ modules, math, and checkpoint probes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from splat_studio.layered.lhmpp import (
    lhmpp_status,
    prepare_lhmpp_ref_image,
    resolve_lhmpp_checkpoints,
)
from splat_studio.layered.lhmpp_pose import (
    MultiHMRNet,
    estimate_smplx_pose,
)
from splat_studio.layered.lhmpp_skinning import (
    axis_angle_to_rotmat,
    batch_rigid_transform,
    rotmat_to_axis_angle,
    rotmat_to_quaternion_wxyz,
)
from splat_studio.layered.lhmpp_sonata import (
    PointBackboneConfig,
    SonataCPE,
    SonataPoint,
    SonataPTv3,
    encode_hilbert,
    encode_z_order,
)


def test_z_order_and_hilbert_unique_and_invertible() -> None:
    """Verify 3D space-filling curve codes are unique and order-invertible."""
    coords = torch.tensor(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [3, 5, 7],
            [12, 4, 9],
            [31, 15, 2],
        ],
        dtype=torch.int64,
    )
    z_codes = encode_z_order(coords, depth=6)
    h_codes = encode_hilbert(coords, depth=6)
    assert torch.unique(z_codes).numel() == coords.shape[0]
    assert torch.unique(h_codes).numel() == coords.shape[0]

    pt = SonataPoint(
        coord=coords.float() * 0.01,
        grid_coord=coords,
        feat=torch.randn((coords.shape[0], 6)),
        batch=torch.zeros((coords.shape[0],), dtype=torch.int64),
        offset=torch.tensor([coords.shape[0]], dtype=torch.int64),
    )
    pt.serialize(("z", "hilbert"))
    assert pt.serialized_order is not None
    assert pt.serialized_inverse is not None
    for row in range(2):
        order = pt.serialized_order[row]
        inv = pt.serialized_inverse[row]
        assert torch.equal(order[inv], torch.arange(coords.shape[0]))


def test_sonata_cpe_and_ptv3_forward_shapes() -> None:
    """Verify tiny SonataCPE and SonataPTv3 preserve expected shapes."""
    torch.manual_seed(0)
    n_pts = 48
    coords = torch.rand((1, n_pts, 3)) * 0.3
    normals = torch.nn.functional.normalize(torch.randn((1, n_pts, 3)), dim=-1)
    cfg = PointBackboneConfig(
        in_channels=6,
        order=("z", "hilbert"),
        stride=(2,),
        enc_channels=(16, 32),
        enc_depths=(1, 1),
        enc_num_head=(4, 4),
        enc_patch_size=(16, 16),
        dec_channels=(16,),
        dec_depths=(1,),
        dec_num_head=(4,),
        dec_patch_size=(16,),
    )
    net = SonataPTv3(cfg)
    point = net.prepare_points(coords, normals)
    cpe = SonataCPE(channels=16)
    after_cpe = cpe(point)
    assert after_cpe.feat.shape == point.feat.shape

    for stage in net.enc:
        point = stage(point)
    assert point.feat.shape[1] == 32
    for stage in net.dec:
        point = stage(point)
    assert point.feat.shape[1] == 16
    assert torch.isfinite(point.feat).all()


def test_rodrigues_shepperd_and_rigid_transform() -> None:
    """Verify Rodrigues, Shepperd quaternion, and kinematic chain math."""
    torch.manual_seed(42)
    aa = torch.randn((10, 3)) * 0.6
    rot = axis_angle_to_rotmat(aa)
    eye = torch.eye(3).expand_as(rot)
    assert torch.allclose(rot @ rot.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rot), torch.ones(10), atol=1e-5)

    aa_back = rotmat_to_axis_angle(rot)
    assert torch.allclose(aa_back, aa, atol=1e-4)

    q = rotmat_to_quaternion_wxyz(rot)
    assert torch.allclose(
        torch.linalg.norm(q, dim=-1), torch.ones(10), atol=1e-5
    )

    # Zero rotation kinematic chain leaves joint positions unchanged.
    parents = torch.tensor([-1, 0, 1], dtype=torch.long)
    joints = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]])
    id_rot = torch.eye(3).reshape(1, 1, 3, 3).expand(1, 3, 3, 3).clone()
    posed_j, t_mats = batch_rigid_transform(id_rot, joints, parents)
    assert torch.allclose(posed_j, joints, atol=1e-5)
    assert torch.allclose(
        t_mats,
        torch.eye(4).reshape(1, 1, 4, 4).expand(1, 3, 4, 4),
        atol=1e-5,
    )


def test_multihmr_fallback_and_ref_image_canvas() -> None:
    """Verify neutral A-pose fallback when MultiHMR detects no person."""
    rgb = np.full((64, 48, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 48), dtype=np.uint8)
    mask[10:54, 12:36] = 255

    ref = prepare_lhmpp_ref_image(rgb, mask, target_h=840, target_w=504)
    assert ref.shape == (1, 3, 840, 504)
    assert float(ref.min()) >= 0.0
    assert float(ref.max()) <= 1.0
    # Background corners are composited onto pure white (1.0).
    assert torch.allclose(ref[0, :, 0, 0], torch.ones(3))

    stub = MultiHMRNet.__new__(MultiHMRNet)
    with patch.object(MultiHMRNet, "predict", return_value=None):
        est = estimate_smplx_pose(stub, rgb, mask, torch.device("cpu"))
    assert est.is_fallback is True
    assert est.params.body_pose.shape == (1, 21, 3)
    assert est.params.lhand_pose.shape == (1, 15, 3)
    assert est.params.rhand_pose.shape == (1, 15, 3)
    assert est.params.jaw_pose.shape == (1, 3)


def test_checkpoint_resolution_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPLAT_LHMPP_DIR override for missing and complete layouts."""
    monkeypatch.setenv("SPLAT_LHMPP_DIR", str(tmp_path))
    ok_missing, detail_missing = lhmpp_status()
    assert ok_missing is False
    assert str(tmp_path) in detail_missing
    with pytest.raises(FileNotFoundError):
        resolve_lhmpp_checkpoints(allow_download=False)

    required = [
        "config.json",
        "model.safetensors",
        "prior/human_model_files/pose_estimate/multiHMR_896_L.pt",
        "prior/human_model_files/smplx/SMPLX_NEUTRAL.npz",
        "prior/dense_sample_points/1_160000.ply",
        "prior/voxel_grid/cano_1_volume.npz",
        "prior/voxel_grid/human_prior_constrain.npz",
        "prior/human_model_files/smplx/SMPL-X__FLAME_vertex_ids.npy",
        "prior/human_model_files/smplx/MANO_SMPLX_vertex_ids.pkl",
    ]
    for rel in required:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ok")

    ok_ready, detail_ready = lhmpp_status()
    assert ok_ready is True
    assert "ready" in detail_ready.lower()
    ckpts = resolve_lhmpp_checkpoints(allow_download=False)
    assert ckpts.model_safetensors.is_file()
