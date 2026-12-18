"""Pure-PyTorch 3D rotation, MHR parameterization, and crop geometry math."""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

_BODY_3DOF_ROT_IDXS: tuple[tuple[int, int, int], ...] = (
    (0, 2, 4),
    (6, 8, 10),
    (12, 13, 14),
    (15, 16, 17),
    (18, 19, 20),
    (21, 22, 23),
    (24, 25, 26),
    (27, 28, 29),
    (34, 35, 36),
    (37, 38, 39),
    (44, 45, 46),
    (53, 54, 55),
    (64, 65, 66),
    (85, 69, 73),
    (86, 70, 79),
    (87, 71, 82),
    (88, 72, 76),
    (91, 92, 93),
    (112, 96, 100),
    (113, 97, 106),
    (114, 98, 109),
    (115, 99, 103),
    (130, 131, 132),
)
_BODY_1DOF_ROT_IDXS: tuple[int, ...] = (
    1,
    3,
    5,
    7,
    9,
    11,
    30,
    31,
    32,
    33,
    40,
    41,
    42,
    43,
    47,
    48,
    49,
    50,
    51,
    52,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    67,
    68,
    74,
    75,
    77,
    78,
    80,
    81,
    83,
    84,
    89,
    90,
    94,
    95,
    101,
    102,
    104,
    105,
    107,
    108,
    110,
    111,
    116,
    117,
    118,
    119,
    120,
    121,
    122,
    123,
)
_BODY_TRANS_IDXS: tuple[int, ...] = (124, 125, 126, 127, 128, 129)
_HAND_DOFS_IN_ORDER: tuple[int, ...] = (
    3,
    1,
    1,
    3,
    1,
    1,
    3,
    1,
    1,
    3,
    1,
    1,
    2,
    3,
    1,
    1,
)
MHR_PARAM_HAND_IDXS: tuple[int, ...] = tuple(range(62, 116))


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Convert 6D continuous rotation representations to ``(B, 3, 3)``."""
    reshaped = x.reshape(-1, 2, 3).permute(0, 2, 1).contiguous()
    a1 = reshaped[:, :, 0]
    a2 = reshaped[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    proj = torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1
    b2 = F.normalize(a2 - proj, dim=-1)
    b3 = torch.linalg.cross(b1, b2)
    return torch.stack((b1, b2, b3), dim=-1)


def unitquat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Convert ``(x, y, z, w)`` unit quaternions to rotation matrices."""
    q = F.normalize(quat, p=2, dim=-1)
    x, y, z, w = q.unbind(dim=-1)
    tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
    xx, yy, zz = tx * x, ty * y, tz * z
    xy, xz, yz = tx * y, tx * z, ty * z
    wx, wy, wz = tx * w, ty * w, tz * w
    r0 = torch.stack((1.0 - yy - zz, xy - wz, xz + wy), dim=-1)
    r1 = torch.stack((xy + wz, 1.0 - xx - zz, yz - wx), dim=-1)
    r2 = torch.stack((xz - wy, yz + wx, 1.0 - xx - yy), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def euler_xyz_to_rotmat(euler: torch.Tensor) -> torch.Tensor:
    """Convert extrinsic ``xyz`` Euler angles ``[..., 3]`` to matrices."""
    rx, ry, rz = euler.unbind(dim=-1)
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    r0 = torch.stack(
        (cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz), dim=-1
    )
    r1 = torch.stack(
        (cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - sx * cz), dim=-1
    )
    r2 = torch.stack((-sy, sx * cy, cx * cy), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def euler_xzy_to_rotmat(euler: torch.Tensor) -> torch.Tensor:
    """Convert intrinsic ``XZY`` Euler angles ``[rx, rz, ry]`` to matrices."""
    rx, rz, ry = euler.unbind(dim=-1)
    cx, sx = torch.cos(rx), torch.sin(rx)
    cz, sz = torch.cos(rz), torch.sin(rz)
    cy, sy = torch.cos(ry), torch.sin(ry)
    r0 = torch.stack((cz * cy, -sz, cz * sy), dim=-1)
    r1 = torch.stack(
        (sx * sy + cx * sz * cy, cx * cz, cx * sz * sy - sx * cy), dim=-1
    )
    r2 = torch.stack(
        (sx * sz * cy - cx * sy, sx * cz, cx * cy + sx * sz * sy), dim=-1
    )
    return torch.stack((r0, r1, r2), dim=-2)


def rotmat_to_euler_xyz(rotmat: torch.Tensor) -> torch.Tensor:
    """Extract extrinsic ``xyz`` Euler angles ``[rx, ry, rz]`` from matrices."""
    r20 = rotmat[..., 2, 0]
    sy_clamped = torch.clamp(-r20, -1.0, 1.0)
    ry = torch.asin(sy_clamped)
    cos_y = torch.sqrt(
        torch.clamp(rotmat[..., 0, 0] ** 2 + rotmat[..., 1, 0] ** 2, min=0.0)
    )
    singular = cos_y < 1e-6
    rx_reg = torch.atan2(rotmat[..., 2, 1], rotmat[..., 2, 2])
    rz_reg = torch.atan2(rotmat[..., 1, 0], rotmat[..., 0, 0])
    rx_sing = torch.atan2(-rotmat[..., 1, 2], rotmat[..., 1, 1])
    rz_sing = torch.zeros_like(rx_sing)
    rx = torch.where(singular, rx_sing, rx_reg)
    rz = torch.where(singular, rz_sing, rz_reg)
    return torch.stack((rx, ry, rz), dim=-1)


def rotmat_to_euler_zyx(rotmat: torch.Tensor) -> torch.Tensor:
    """Extract intrinsic ``ZYX`` Euler angles ``[rz, ry, rx]`` from matrices."""
    xyz = rotmat_to_euler_xyz(rotmat)
    return torch.stack((xyz[..., 2], xyz[..., 1], xyz[..., 0]), dim=-1)


def rotmat_to_euler_xzy(rotmat: torch.Tensor) -> torch.Tensor:
    """Extract intrinsic ``XZY`` Euler angles ``[rx, rz, ry]`` from matrices."""
    r01 = rotmat[..., 0, 1]
    rz = torch.asin(torch.clamp(-r01, -1.0, 1.0))
    cos_z = torch.sqrt(
        torch.clamp(rotmat[..., 0, 0] ** 2 + rotmat[..., 0, 2] ** 2, min=0.0)
    )
    singular = cos_z < 1e-6
    rx_reg = torch.atan2(rotmat[..., 2, 1], rotmat[..., 1, 1])
    ry_reg = torch.atan2(rotmat[..., 0, 2], rotmat[..., 0, 0])
    rx_sing = torch.atan2(-rotmat[..., 1, 2], rotmat[..., 2, 2])
    ry_sing = torch.zeros_like(rx_sing)
    rx = torch.where(singular, rx_sing, rx_reg)
    ry = torch.where(singular, ry_sing, ry_reg)
    return torch.stack((rx, rz, ry), dim=-1)


def rotation_angle_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute geodesic angle in radians between batches of rotation matrices."""
    r_rel = torch.matmul(a, b.transpose(-2, -1))
    trace = r_rel[..., 0, 0] + r_rel[..., 1, 1] + r_rel[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    return torch.acos(cos_theta)


def _l2_limit_violation(
    val: torch.Tensor, limits: tuple[float, float]
) -> torch.Tensor:
    """Compute squared bound violation outside ``limits``."""
    below = torch.clamp(limits[0] - val, min=0.0)
    above = torch.clamp(val - limits[1], min=0.0)
    return below * below + above * above


def fix_wrist_euler(
    wrist_xzy: torch.Tensor,
    limits_x: tuple[float, float] = (-2.2, 1.0),
    limits_z: tuple[float, float] = (-2.2, 1.5),
    limits_y: tuple[float, float] = (-1.2, 1.5),
) -> torch.Tensor:
    """Pick the equivalent Euler branch with lower wrist limit violation."""
    x, z, y = wrist_xzy[..., 0], wrist_xzy[..., 1], wrist_xzy[..., 2]
    x_alt = torch.atan2(torch.sin(x + math.pi), torch.cos(x + math.pi))
    z_alt = torch.atan2(torch.sin(-(z + math.pi)), torch.cos(-(z + math.pi)))
    y_alt = torch.atan2(torch.sin(y + math.pi), torch.cos(y + math.pi))
    v_orig = (
        _l2_limit_violation(x, limits_x)
        + _l2_limit_violation(z, limits_z)
        + _l2_limit_violation(y, limits_y)
    )
    v_alt = (
        _l2_limit_violation(x_alt, limits_x)
        + _l2_limit_violation(z_alt, limits_z)
        + _l2_limit_violation(y_alt, limits_y)
    )
    alt = torch.stack((x_alt, z_alt, y_alt), dim=-1)
    return torch.where((v_alt < v_orig).unsqueeze(-1), alt, wrist_xzy)


def batch_6d_from_xyz(r: torch.Tensor) -> torch.Tensor:
    """Convert extrinsic ``xyz`` Euler angles ``[..., 3]`` into 6D rotation."""
    mat = euler_xyz_to_rotmat(r)
    return torch.cat((mat[..., :, 0], mat[..., :, 1]), dim=-1)


def batch_xyz_from_6d(poses: torch.Tensor) -> torch.Tensor:
    """Convert 6D column pairs ``[..., 6]`` into extrinsic ``xyz`` Euler."""
    x = F.normalize(poses[..., :3], dim=-1)
    z = F.normalize(torch.linalg.cross(x, poses[..., 3:], dim=-1), dim=-1)
    y = torch.linalg.cross(z, x, dim=-1)
    return rotmat_to_euler_xyz(torch.stack((x, y, z), dim=-1))


def _hand_dof_masks(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return index masks mapping continuous 54D hand params to 27 DoFs."""
    cont_3 = torch.tensor(
        [v for k in _HAND_DOFS_IN_ORDER for v in ([k == 3] * (2 * k))],
        device=device,
        dtype=torch.bool,
    )
    cont_1 = torch.tensor(
        [v for k in _HAND_DOFS_IN_ORDER for v in ([k in (1, 2)] * (2 * k))],
        device=device,
        dtype=torch.bool,
    )
    mod_3 = torch.tensor(
        [v for k in _HAND_DOFS_IN_ORDER for v in ([k == 3] * k)],
        device=device,
        dtype=torch.bool,
    )
    mod_1 = torch.tensor(
        [v for k in _HAND_DOFS_IN_ORDER for v in ([k in (1, 2)] * k)],
        device=device,
        dtype=torch.bool,
    )
    return cont_3, cont_1, mod_3, mod_1


def compact_cont_to_model_params_hand(
    hand_cont: torch.Tensor,
) -> torch.Tensor:
    """Decode continuous 54D hand pose representation to 27 Euler DoFs."""
    cont_3, cont_1, mod_3, mod_1 = _hand_dof_masks(hand_cont.device)
    prefix = hand_cont.shape[:-1]
    threedof = batch_xyz_from_6d(
        hand_cont[..., cont_3].reshape(*prefix, -1, 6)
    ).reshape(*prefix, -1)
    onedof_sc = hand_cont[..., cont_1].reshape(*prefix, -1, 2)
    onedof = torch.atan2(onedof_sc[..., 0], onedof_sc[..., 1])
    out = torch.zeros(
        *prefix, 27, device=hand_cont.device, dtype=hand_cont.dtype
    )
    out[..., mod_3] = threedof
    out[..., mod_1] = onedof
    return out


def compact_cont_to_model_params_body(
    body_pose_cont: torch.Tensor,
) -> torch.Tensor:
    """Decode continuous 260D body pose representation to 133 MHR DoFs."""
    dev = body_pose_cont.device
    prefix = body_pose_cont.shape[:-1]
    idx_3 = torch.tensor(_BODY_3DOF_ROT_IDXS, device=dev, dtype=torch.long)
    idx_1 = torch.tensor(_BODY_1DOF_ROT_IDXS, device=dev, dtype=torch.long)
    idx_t = torch.tensor(_BODY_TRANS_IDXS, device=dev, dtype=torch.long)
    n3, n1 = idx_3.numel(), idx_1.numel()
    c3 = body_pose_cont[..., : 2 * n3].reshape(*prefix, -1, 6)
    p3 = batch_xyz_from_6d(c3).reshape(*prefix, -1)
    c1 = body_pose_cont[..., 2 * n3 : 2 * n3 + 2 * n1].reshape(*prefix, -1, 2)
    p1 = torch.atan2(c1[..., 0], c1[..., 1])
    pt = body_pose_cont[..., 2 * n3 + 2 * n1 :]
    out = torch.zeros(*prefix, 133, device=dev, dtype=body_pose_cont.dtype)
    out[..., idx_3.flatten()] = p3
    out[..., idx_1] = p1
    out[..., idx_t] = pt
    return out


def compact_model_params_to_cont_body(
    body_pose_params: torch.Tensor,
) -> torch.Tensor:
    """Encode 133 MHR body DoFs into 260D continuous sin/cos + 6D form."""
    dev = body_pose_params.device
    prefix = body_pose_params.shape[:-1]
    idx_3 = torch.tensor(_BODY_3DOF_ROT_IDXS, device=dev, dtype=torch.long)
    idx_1 = torch.tensor(_BODY_1DOF_ROT_IDXS, device=dev, dtype=torch.long)
    idx_t = torch.tensor(_BODY_TRANS_IDXS, device=dev, dtype=torch.long)
    p3 = body_pose_params[..., idx_3.flatten()].reshape(*prefix, -1, 3)
    c3 = batch_6d_from_xyz(p3).reshape(*prefix, -1)
    p1 = body_pose_params[..., idx_1]
    c1 = torch.stack((p1.sin(), p1.cos()), dim=-1).reshape(*prefix, -1)
    return torch.cat((c3, c1, body_pose_params[..., idx_t]), dim=-1)


def perspective_projection(
    points_3d: torch.Tensor, cam_int: torch.Tensor
) -> torch.Tensor:
    """Project 3D camera-space points ``(B, N, 3)`` using ``(B, 3, 3)`` K."""
    denom = torch.where(
        points_3d[:, :, 2:3].abs() > 1e-6,
        points_3d[:, :, 2:3],
        torch.full_like(points_3d[:, :, 2:3], 1e-6),
    )
    normed = points_3d / denom
    projected = torch.einsum("bij,bkj->bki", cam_int, normed)
    return projected[:, :, :2]


def bbox_xyxy2cs(
    bbox: npt.NDArray[np.float32], padding: float = 1.25
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Convert ``(x1, y1, x2, y2)`` box to ``(center_xy, padded_wh)``."""
    x1, y1, x2, y2 = (
        float(bbox[0]),
        float(bbox[1]),
        float(bbox[2]),
        float(bbox[3]),
    )
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    scale = np.array(
        [(x2 - x1) * padding, (y2 - y1) * padding], dtype=np.float32
    )
    return center, scale


def fix_aspect_ratio(
    bbox_scale: npt.NDArray[np.float32], aspect_ratio: float
) -> npt.NDArray[np.float32]:
    """Expand ``(w, h)`` box scale symmetrically to match ``aspect_ratio``."""
    w, h = float(bbox_scale[0]), float(bbox_scale[1])
    if w > h * aspect_ratio:
        return np.array([w, w / aspect_ratio], dtype=np.float32)
    return np.array([h * aspect_ratio, h], dtype=np.float32)


def get_warp_matrix(
    center: npt.NDArray[np.float32],
    scale: npt.NDArray[np.float32],
    output_size: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """Compute top-down ``2x3`` affine crop matrix mapping src -> dst."""
    src_w = float(scale[0])
    dst_w, dst_h = float(output_size[0]), float(output_size[1])
    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, src_w * -0.5], dtype=np.float32)
    src[2] = src[1] + np.array([src_w * -0.5, 0.0], dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst[1] = dst[0] + np.array([0.0, dst_w * -0.5], dtype=np.float32)
    dst[2] = dst[1] + np.array([dst_w * -0.5, 0.0], dtype=np.float32)
    return np.asarray(cv2.getAffineTransform(src, dst), dtype=np.float32)
