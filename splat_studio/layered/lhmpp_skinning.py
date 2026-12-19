"""Pure-PyTorch SMPL-X LBS and FITE diffused voxel skinning for LHM++."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn

from splat_studio.gaussians import (
    quaternions_from_rotation_matrices,  # noqa: F401
)


def axis_angle_to_rotmat(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert Rodrigues axis-angle vectors ``(..., 3)`` to ``(..., 3, 3)``."""
    angles = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    small = angles < 1e-6
    safe_angles = torch.where(small, torch.ones_like(angles), angles)
    axis = axis_angle / safe_angles
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    k_mat = torch.stack(
        [zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1
    ).reshape(*axis_angle.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    eye = eye.expand_as(k_mat)
    sin_a = torch.sin(angles).unsqueeze(-1)
    cos_a = torch.cos(angles).unsqueeze(-1)
    out: torch.Tensor = (
        eye + sin_a * k_mat + (1.0 - cos_a) * torch.matmul(k_mat, k_mat)
    )
    return out


def rotmat_to_quaternion_wxyz(matrices: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices to ``wxyz`` unit quats."""
    m = matrices.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q0 = torch.stack(
        [
            1.0 + trace,
            m[:, 2, 1] - m[:, 1, 2],
            m[:, 0, 2] - m[:, 2, 0],
            m[:, 1, 0] - m[:, 0, 1],
        ],
        dim=-1,
    )
    q1 = torch.stack(
        [
            m[:, 2, 1] - m[:, 1, 2],
            1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
            m[:, 0, 1] + m[:, 1, 0],
            m[:, 0, 2] + m[:, 2, 0],
        ],
        dim=-1,
    )
    q2 = torch.stack(
        [
            m[:, 0, 2] - m[:, 2, 0],
            m[:, 0, 1] + m[:, 1, 0],
            1.0 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
            m[:, 1, 2] + m[:, 2, 1],
        ],
        dim=-1,
    )
    q3 = torch.stack(
        [
            m[:, 1, 0] - m[:, 0, 1],
            m[:, 0, 2] + m[:, 2, 0],
            m[:, 1, 2] + m[:, 2, 1],
            1.0 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2],
        ],
        dim=-1,
    )
    cands = torch.stack([q0, q1, q2, q3], dim=1)
    scores = torch.stack([trace, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], dim=1)
    best = torch.argmax(scores, dim=1)
    idx = torch.arange(m.shape[0], device=m.device)
    quats = cands[idx, best]
    return F.normalize(quats, dim=-1).reshape(*matrices.shape[:-2], 4)


def rotmat_to_axis_angle(matrices: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices to axis-angle ``(..., 3)``."""
    q = rotmat_to_quaternion_wxyz(matrices)
    # Enforce positive scalar part for shortest-arc axis-angle.
    sign = torch.where(q[..., :1] < 0, -torch.ones_like(q[..., :1]), 1.0)
    q = q * sign
    xyz = q[..., 1:]
    sin_half = torch.linalg.norm(xyz, dim=-1, keepdim=True)
    cos_half = q[..., :1].clamp(-1.0, 1.0)
    angle = 2.0 * torch.atan2(sin_half, cos_half)
    scale = torch.where(
        sin_half > 1e-6,
        angle / sin_half.clamp(min=1e-6),
        torch.full_like(sin_half, 2.0),
    )
    return xyz * scale


# SMPL-X 55 joint names (22 body + 3 face + 15 lhand + 15 rhand).
SMPLX_JOINTS: tuple[str, ...] = (
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine_1",
    "L_Knee",
    "R_Knee",
    "Spine_2",
    "L_Ankle",
    "R_Ankle",
    "Spine_3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "Jaw",
    "L_Eye",
    "R_Eye",
    "L_Index_1",
    "L_Index_2",
    "L_Index_3",
    "L_Middle_1",
    "L_Middle_2",
    "L_Middle_3",
    "L_Pinky_1",
    "L_Pinky_2",
    "L_Pinky_3",
    "L_Ring_1",
    "L_Ring_2",
    "L_Ring_3",
    "L_Thumb_1",
    "L_Thumb_2",
    "L_Thumb_3",
    "R_Index_1",
    "R_Index_2",
    "R_Index_3",
    "R_Middle_1",
    "R_Middle_2",
    "R_Middle_3",
    "R_Pinky_1",
    "R_Pinky_2",
    "R_Pinky_3",
    "R_Ring_1",
    "R_Ring_2",
    "R_Ring_3",
    "R_Thumb_1",
    "R_Thumb_2",
    "R_Thumb_3",
)


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply ``wxyz`` unit quaternions elementwise."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _transform_mat_4x4(
    rot: torch.Tensor,
    trans: torch.Tensor,
) -> torch.Tensor:
    """Assemble ``(..., 4, 4)`` homogeneous transforms from ``R`` and ``t``."""
    out = torch.zeros(
        (*rot.shape[:-2], 4, 4), dtype=rot.dtype, device=rot.device
    )
    out[..., :3, :3] = rot
    out[..., :3, 3] = trans
    out[..., 3, 3] = 1.0
    return out


def batch_rigid_transform(
    rot_mats: torch.Tensor,
    joints: torch.Tensor,
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SMPL-X forward kinematics returning posed joints & skin mats."""
    joints_u = joints.unsqueeze(-1)
    rel = joints_u.clone()
    rel[:, 1:] = joints_u[:, 1:] - joints_u[:, parents[1:]]
    t_local = _transform_mat_4x4(rot_mats, rel.squeeze(-1))
    chain: list[torch.Tensor] = [t_local[:, 0]]
    parent_list = [int(p) for p in parents.tolist()]
    for idx in range(1, joints.shape[1]):
        chain.append(torch.matmul(chain[parent_list[idx]], t_local[:, idx]))
    transforms = torch.stack(chain, dim=1)
    posed_joints = transforms[:, :, :3, 3]
    rest = torch.cat([joints_u, torch.zeros_like(joints_u[:, :, :1])], dim=2)
    init_bone = torch.matmul(transforms, rest)
    rel_transforms = transforms.clone()
    rel_transforms[:, :, :, 3] = transforms[:, :, :, 3] - init_bone[:, :, :, 0]
    return posed_joints, rel_transforms


def _read_ply_vertices(ply_path: Path) -> npt.NDArray[np.float32]:
    """Read float32 ``(N, 3)`` vertex positions from a binary/ASCII PLY file."""
    with ply_path.open("rb") as fh:
        n_verts = 0
        fmt = "ascii"
        props: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"Malformed PLY header: {ply_path}")
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(fh, max_rows=n_verts, dtype=np.float32)
            return np.asarray(data[:, :3], dtype=np.float32)
        dtype_map = {
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "uchar": "u1",
            "uint8": "u1",
            "int": "<i4",
        }
        dt = np.dtype([(name, dtype_map[typ]) for typ, name in props])
        arr = np.fromfile(fh, dtype=dt, count=n_verts)
        return np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(
            np.float32
        )


def _compute_vertex_normals(
    verts: torch.Tensor,
    faces: torch.Tensor,
) -> torch.Tensor:
    """Compute normalized per-vertex mesh normals."""
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    face_n = torch.cross(verts[i1] - verts[i0], verts[i2] - verts[i0], dim=-1)
    vn = torch.zeros_like(verts)
    for idx in (i0, i1, i2):
        vn.index_add_(0, idx, face_n)
    norm = torch.linalg.norm(vn, dim=-1, keepdim=True)
    valid = norm.squeeze(-1) > 1e-10
    out = torch.zeros_like(vn)
    out[valid] = vn[valid] / norm[valid]
    out[~valid] = torch.tensor([0.0, 0.0, 1.0], device=verts.device)
    return out


class CanoBlendWeightVolume(nn.Module):
    """Trilinear lookup over FITE's precomputed diffused skinning volume."""

    diff_weight_volume: torch.Tensor
    volume_bounds: torch.Tensor

    def __init__(self, npz_path: Path) -> None:
        super().__init__()
        with np.load(npz_path) as data:
            diff = np.asarray(data["diff_weight_volume"], dtype=np.float32)
            bounds = np.asarray(data["volume_bounds"], dtype=np.float32)
        diff = np.transpose(diff, (3, 0, 1, 2))[None]
        self.register_buffer("diff_weight_volume", torch.from_numpy(diff))
        self.register_buffer("volume_bounds", torch.from_numpy(bounds))

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        """Query ``[B, N, 55]`` diffused LBS weights for canonical ``pts``."""
        lo = self.volume_bounds[0].to(pts.dtype).view(1, 1, 3)
        hi = self.volume_bounds[1].to(pts.dtype).view(1, 1, 3)
        scaled = (pts - lo) / (hi - lo)
        grid = (2.0 * scaled - 1.0)[..., [2, 1, 0]].unsqueeze(2).unsqueeze(2)
        bsz = int(pts.shape[0])
        vol = self.diff_weight_volume.to(pts.dtype).expand(bsz, -1, -1, -1, -1)
        sampled = F.grid_sample(
            vol,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled[:, :, :, 0, 0].permute(0, 2, 1)


@dataclass(frozen=True)
class SmplxPoseParams:
    """Single-frame SMPL-X articulation parameters (axis-angle tensors)."""

    root_pose: torch.Tensor  # (1, 3)
    body_pose: torch.Tensor  # (1, 21, 3)
    jaw_pose: torch.Tensor  # (1, 3)
    leye_pose: torch.Tensor  # (1, 3)
    reye_pose: torch.Tensor  # (1, 3)
    lhand_pose: torch.Tensor  # (1, 15, 3)
    rhand_pose: torch.Tensor  # (1, 15, 3)
    betas: torch.Tensor  # (1, 10)
    expr: torch.Tensor  # (1, expr_dim)
    trans: torch.Tensor  # (1, 3)

    @staticmethod
    def neutral(
        device: torch.device,
        expr_dim: int = 100,
    ) -> SmplxPoseParams:
        """Construct zero-translation canonical A-pose parameters."""
        body = torch.zeros((1, 21, 3), device=device)
        angle = math.pi / 9.0
        body[0, 0, 2] = angle
        body[0, 1, 2] = -angle
        z3 = torch.zeros((1, 3), device=device)
        zh = torch.zeros((1, 15, 3), device=device)
        return SmplxPoseParams(
            root_pose=z3,
            body_pose=body,
            jaw_pose=z3,
            leye_pose=z3,
            reye_pose=z3,
            lhand_pose=zh,
            rhand_pose=zh,
            betas=torch.zeros((1, 10), device=device),
            expr=torch.zeros((1, expr_dim), device=device),
            trans=z3,
        )


@dataclass(frozen=True)
class SmplxSkinningPaths:
    """Filesystem paths for LHM++ SMPL-X & diffused voxel skinning assets."""

    smplx_npz: Path
    dense_ply: Path
    voxel_npz: Path
    constrain_npz: Path
    face_ids_npy: Path
    mano_ids_pkl: Path


def _compute_part_masks(
    n_verts: int,
    lbs_weights: npt.NDArray[np.float32],
    paths: SmplxSkinningPaths,
) -> dict[str, npt.NDArray[np.bool_]]:
    """Build per-vertex SMPL-X region masks used by GS decoder constraints."""
    part = np.argmax(lbs_weights, axis=1)
    upper_names = {
        "Spine_1",
        "Spine_2",
        "Spine_3",
        "L_Collar",
        "R_Collar",
        "L_Shoulder",
        "R_Shoulder",
        "L_Elbow",
        "R_Elbow",
        "L_Wrist",
        "R_Wrist",
    }
    upper_ids = {SMPLX_JOINTS.index(n) for n in upper_names}
    is_upper = np.isin(part, list(upper_ids))
    with paths.mano_ids_pkl.open("rb") as fh:
        mano_ids: dict[str, Any] = pickle.load(fh, encoding="latin1")
    is_lhand = np.zeros(n_verts, dtype=bool)
    is_rhand = np.zeros(n_verts, dtype=bool)
    is_lhand[np.asarray(mano_ids["left_hand"], dtype=np.int64)] = True
    is_rhand[np.asarray(mano_ids["right_hand"], dtype=np.int64)] = True
    is_face = np.zeros(n_verts, dtype=bool)
    face_idx = np.load(paths.face_ids_npy).astype(np.int64)
    is_face[face_idx] = True
    is_constrain = np.zeros(n_verts, dtype=bool)
    with np.load(paths.constrain_npz) as cdata:
        cmask = np.asarray(cdata["masks"])
    is_constrain[np.where(cmask > 0)[0]] = True
    return {
        "is_upper_body": is_upper,
        "is_lhand": is_lhand,
        "is_rhand": is_rhand,
        "is_face": is_face,
        "is_constrain_body": is_constrain,
    }


def _apply_lbs(
    xyz: torch.Tensor,
    transforms: torch.Tensor,
    trans: torch.Tensor | None,
) -> torch.Tensor:
    """Apply per-point homogeneous LBS transforms ``[B, N, 4, 4]``."""
    ones = torch.ones_like(xyz[..., :1])
    hom = torch.cat([xyz, ones], dim=-1).unsqueeze(-1)
    out = torch.matmul(transforms, hom).squeeze(-1)[..., :3]
    if trans is not None:
        out = out + trans.unsqueeze(1)
    return out


class SMPLXDiffusedSkinning(nn.Module):
    """Pure-PyTorch SMPL-X diffused voxel skinning (no ``smplx``/``pt3d``)."""

    v_template: torch.Tensor
    shapedirs: torch.Tensor
    j_regressor: torch.Tensor
    parents: torch.Tensor
    faces: torch.Tensor
    dense_pts: torch.Tensor
    skinning_weight: torch.Tensor
    shape_dirs_dense: torch.Tensor
    query_indx: torch.Tensor
    is_upper_body: torch.Tensor
    is_lhand: torch.Tensor
    is_rhand: torch.Tensor
    is_face: torch.Tensor
    is_constrain_body: torch.Tensor
    _full_lbs_weights: torch.Tensor

    def __init__(
        self,
        paths: SmplxSkinningPaths,
        shape_dim: int = 10,
    ) -> None:
        super().__init__()
        with np.load(paths.smplx_npz, allow_pickle=True) as smplx_data:
            v_tpl = np.asarray(smplx_data["v_template"], dtype=np.float32)
            s_dirs = np.asarray(
                smplx_data["shapedirs"][:, :, :shape_dim], dtype=np.float32
            )
            j_reg = np.asarray(smplx_data["J_regressor"], dtype=np.float32)
            parents = np.asarray(smplx_data["kintree_table"][0], dtype=np.int64)
            parents[0] = -1
            faces = np.asarray(smplx_data["f"], dtype=np.int64)
            lbs_w = np.asarray(smplx_data["weights"], dtype=np.float32)
        dense_pts = _read_ply_vertices(paths.dense_ply)
        tree = cKDTree(v_tpl)
        _, nn_idx = tree.query(dense_pts, k=1)
        nn_idx = np.asarray(nn_idx, dtype=np.int64)
        masks = _compute_part_masks(int(v_tpl.shape[0]), lbs_w, paths)
        self.register_buffer("v_template", torch.from_numpy(v_tpl))
        self.register_buffer("shapedirs", torch.from_numpy(s_dirs))
        self.register_buffer("j_regressor", torch.from_numpy(j_reg))
        self.register_buffer("parents", torch.from_numpy(parents))
        self.register_buffer("faces", torch.from_numpy(faces))
        self.register_buffer("dense_pts", torch.from_numpy(dense_pts))
        self.register_buffer("_full_lbs_weights", torch.from_numpy(lbs_w))
        self.register_buffer("skinning_weight", torch.from_numpy(lbs_w[nn_idx]))
        self.register_buffer(
            "shape_dirs_dense", torch.from_numpy(s_dirs[nn_idx])
        )
        self.register_buffer("query_indx", torch.from_numpy(nn_idx))
        for name, arr in masks.items():
            self.register_buffer(name, torch.from_numpy(arr[nn_idx]))
        self.voxel_weights = CanoBlendWeightVolume(paths.voxel_npz)

    def _neutral_body_pose(self, device: torch.device) -> torch.Tensor:
        pose = torch.zeros((1, 21, 3), dtype=torch.float32, device=device)
        angle = math.pi / 9.0
        pose[0, 0, 2] = angle
        pose[0, 1, 2] = -angle
        return pose

    def _concat_pose_55(
        self,
        root_pose: torch.Tensor,
        body_pose: torch.Tensor,
        jaw_pose: torch.Tensor,
        hand_and_eye: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ],
    ) -> torch.Tensor:
        leye, reye, lhand, rhand = hand_and_eye
        return torch.cat(
            [
                root_pose.unsqueeze(1),
                body_pose,
                jaw_pose.unsqueeze(1),
                leye.unsqueeze(1),
                reye.unsqueeze(1),
                lhand,
                rhand,
            ],
            dim=1,
        )

    def get_neutral_query_points(
        self,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute canonical A-pose ``(coords, normals, T_neutral_to_zero)``."""
        zeros3 = torch.zeros((1, 3), dtype=torch.float32, device=device)
        zeros_h = torch.zeros((1, 15, 3), dtype=torch.float32, device=device)
        n_body = self._neutral_body_pose(device)
        v_tpl = self.v_template.to(device)
        j_zero = torch.matmul(self.j_regressor.to(device), v_tpl).unsqueeze(0)
        pose_n = self._concat_pose_55(
            zeros3, n_body, zeros3, (zeros3, zeros3, zeros_h, zeros_h)
        )
        rot_n = axis_angle_to_rotmat(pose_n.reshape(-1, 3)).reshape(1, 55, 3, 3)
        j_n, t_joint_n = batch_rigid_transform(
            rot_n, j_zero, self.parents.to(device)
        )
        t_vert_n = torch.einsum(
            "blij,nl->bnij", t_joint_n, self.skinning_weight.to(device)
        )
        dense_n = _apply_lbs(
            self.dense_pts.to(device).unsqueeze(0), t_vert_n, None
        )
        v_rot = rot_n
        n_body_inv = rotmat_to_axis_angle(
            v_rot[:, 1:22].transpose(-1, -2).reshape(-1, 3, 3)
        ).reshape(1, 21, 3)
        pose_inv = self._concat_pose_55(
            zeros3, n_body_inv, zeros3, (zeros3, zeros3, zeros_h, zeros_h)
        )
        rot_inv = axis_angle_to_rotmat(pose_inv.reshape(-1, 3)).reshape(
            1, 55, 3, 3
        )
        _, t_null = batch_rigid_transform(rot_inv, j_n, self.parents.to(device))
        v_posed = _apply_lbs(
            v_tpl.unsqueeze(0),
            torch.einsum(
                "blij,nl->bnij", t_joint_n, self._mesh_lbs_weights(device)
            ),
            None,
        )[0]
        v_norm = _compute_vertex_normals(v_posed, self.faces.to(device))
        q_norm = v_norm[self.query_indx.to(device)].unsqueeze(0)
        return dense_n, q_norm, t_null

    def _mesh_lbs_weights(self, device: torch.device) -> torch.Tensor:
        return self._full_lbs_weights.to(device)

    def _blend_vertex_mats(
        self,
        t_joint: torch.Tensor,
        query_pts: torch.Tensor,
        fix_mask: torch.Tensor,
    ) -> torch.Tensor:
        w = self.voxel_weights(query_pts)
        orig_w = self.skinning_weight.to(w.device, w.dtype).unsqueeze(0)
        w = torch.where(fix_mask.unsqueeze(-1), orig_w, w)
        return torch.matmul(w, t_joint.reshape(1, 55, 16)).reshape(1, -1, 4, 4)

    def pose_gaussians(
        self,
        neutral_coords: torch.Tensor,
        offset_xyz: torch.Tensor,
        gs_quats_wxyz: torch.Tensor,
        t_null_joint: torch.Tensor,
        pose: SmplxPoseParams,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deform canonical Gaussians into ``pose`` returning ``(xyz, quat)``."""
        device = neutral_coords.device
        mean_3d = (neutral_coords + offset_xyz.unsqueeze(0)).float()
        fix_mask = (
            (self.is_rhand | self.is_lhand | self.is_face)
            .to(device)
            .unsqueeze(0)
        )
        t_mat_null = self._blend_vertex_mats(
            t_null_joint.to(device).float(), mean_3d, fix_mask
        )
        null_3d = _apply_lbs(mean_3d, t_mat_null, None)
        betas = pose.betas[:, :10].to(device).float()
        b_dense = torch.einsum(
            "bl,ncl->bnc", betas, self.shape_dirs_dense.to(device).float()
        )
        null_3d = null_3d + b_dense
        v_shaped = self.v_template.to(device).float() + torch.einsum(
            "bl,vcl->bvc", betas, self.shapedirs.to(device).float()
        )
        j_null = torch.matmul(self.j_regressor.to(device).float(), v_shaped)
        pose_55 = self._concat_pose_55(
            pose.root_pose.to(device).float(),
            pose.body_pose.to(device).float(),
            pose.jaw_pose.to(device).float(),
            (
                pose.leye_pose.to(device).float(),
                pose.reye_pose.to(device).float(),
                pose.lhand_pose.to(device).float(),
                pose.rhand_pose.to(device).float(),
            ),
        )
        rot_55 = axis_angle_to_rotmat(pose_55.reshape(-1, 3)).reshape(
            1, 55, 3, 3
        )
        _, t_pose_j = batch_rigid_transform(
            rot_55, j_null, self.parents.to(device)
        )
        # null_3d is already transformed to zero pose by t_mat_null; apply
        # t_pose_j directly (matches upstream smplx_voxel_skinning line 757).
        t_mat_vert = self._blend_vertex_mats(t_pose_j, mean_3d, fix_mask)
        posed_xyz = _apply_lbs(
            null_3d, t_mat_vert, pose.trans.to(device).float()
        )[0]
        # Rotate Gaussian covariance quaternions by composed rigid rotation.
        t_total = torch.matmul(t_mat_vert, t_mat_null)
        rigid_rot = t_total[0, :, :3, :3]
        rigid_q = rotmat_to_quaternion_wxyz(rigid_rot)
        posed_q = _quat_mul(rigid_q, F.normalize(gs_quats_wxyz.float(), dim=-1))
        return posed_xyz, F.normalize(posed_q, dim=-1)
