"""Self-contained 3D Gaussian Splatting math, transforms, and PLY export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation


class Gaussians3D(NamedTuple):
    """Collection of 3D Gaussians in NDC or metric camera space."""

    mean_vectors: torch.Tensor
    singular_values: torch.Tensor
    quaternions: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor

    def to(self, device: torch.device) -> Gaussians3D:
        """Move all Gaussian tensors onto ``device``."""
        return Gaussians3D(
            mean_vectors=self.mean_vectors.to(device),
            singular_values=self.singular_values.to(device),
            quaternions=self.quaternions.to(device),
            colors=self.colors.to(device),
            opacities=self.opacities.to(device),
        )


def rotation_matrices_from_quaternions(
    quaternions: torch.Tensor,
) -> torch.Tensor:
    """Convert ``(w, x, y, z)`` quaternions into ``(..., 3, 3)`` rotations."""
    norms = torch.linalg.norm(quaternions, dim=-1, keepdim=True).clamp(min=1e-8)
    unit = quaternions / norms
    w, x, y, z = unit.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def quaternions_from_rotation_matrices(
    matrices: torch.Tensor,
) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices into ``(w, x, y, z)`` quats."""
    if matrices.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) matrices, got {matrices.shape}")
    matrices_np = matrices.detach().cpu().numpy()
    quats_xyzw = Rotation.from_matrix(matrices_np.reshape(-1, 3, 3)).as_quat()
    quats_wxyz = quats_xyzw[:, [3, 0, 1, 2]].reshape(matrices.shape[:-2] + (4,))
    return torch.as_tensor(
        quats_wxyz, device=matrices.device, dtype=matrices.dtype
    )


def compose_covariance_matrices(
    quaternions: torch.Tensor,
    singular_values: torch.Tensor,
) -> torch.Tensor:
    """Compose ``3x3`` symmetric covariance matrices ``R @ S^2 @ R^T``."""
    rotations = rotation_matrices_from_quaternions(quaternions)
    scaled = rotations * singular_values.unsqueeze(-2)
    return scaled @ scaled.transpose(-1, -2)


def decompose_covariance_matrices(
    covariance_matrices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose covariance matrices into ``(quaternions, singular_values)``."""
    device = covariance_matrices.device
    dtype = covariance_matrices.dtype
    cov_64 = covariance_matrices.detach().cpu().to(torch.float64)
    rotations, singular_sq, _ = torch.linalg.svd(cov_64)
    neg_det = torch.linalg.det(rotations) < 0
    if torch.any(neg_det):
        rotations[neg_det, :, -1] *= -1
    quats = quaternions_from_rotation_matrices(rotations).to(
        device=device, dtype=dtype
    )
    scales = singular_sq.clamp(min=0.0).sqrt().to(device=device, dtype=dtype)
    return quats, scales


def apply_transform(
    gaussians: Gaussians3D,
    transform: torch.Tensor,
) -> Gaussians3D:
    """Apply a ``3x4`` affine transform to ``Gaussians3D``."""
    linear = transform[..., :3, :3]
    offset = transform[..., :3, 3]
    means = gaussians.mean_vectors @ linear.T + offset
    cov = compose_covariance_matrices(
        gaussians.quaternions, gaussians.singular_values
    )
    cov_tx = linear @ cov @ linear.transpose(-1, -2)
    quats, scales = decompose_covariance_matrices(cov_tx)
    return Gaussians3D(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=gaussians.colors,
        opacities=gaussians.opacities,
    )


def get_unprojection_matrix(
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Compute the ``4x4`` matrix mapping NDC coordinates to Euclidean space."""
    width, height = image_shape
    ndc_matrix = torch.tensor(
        [
            [2.0 / width, 0.0, -1.0, 0.0],
            [0.0, 2.0 / height, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    return cast(
        torch.Tensor, torch.linalg.inv(ndc_matrix @ intrinsics @ extrinsics)
    )


def unproject_gaussians(
    gaussians_ndc: Gaussians3D,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: tuple[int, int],
) -> Gaussians3D:
    """Transform Gaussians from NDC-scaled coordinates into metric XYZ space."""
    unproj = get_unprojection_matrix(extrinsics, intrinsics, image_shape)
    return apply_transform(gaussians_ndc, unproj[:3])


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB values in ``[0, 1]`` to sRGB."""
    clamped = linear.clamp(0.0, 1.0)
    return torch.where(
        clamped <= 0.0031308,
        clamped * 12.92,
        1.055 * torch.pow(clamped.clamp(min=0.0031308), 1.0 / 2.4) - 0.055,
    )


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    """Encode RGB colors into degree-0 spherical harmonic coefficients."""
    coeff = math.sqrt(1.0 / (4.0 * math.pi))
    return (rgb - 0.5) / coeff


def _vertex_element(gaussians: Gaussians3D) -> tuple[PlyElement, int]:
    """Serialize Gaussian attributes into a ``vertex`` PlyElement."""
    xyz = gaussians.mean_vectors.flatten(0, 1)
    scales = gaussians.singular_values.flatten(0, 1).clamp(min=1e-8)
    scale_logits = torch.log(scales)
    quats = gaussians.quaternions.flatten(0, 1)
    colors = rgb_to_sh0(linear_to_srgb(gaussians.colors.flatten(0, 1)))
    opac = gaussians.opacities.flatten(0, 1).clamp(1e-5, 1.0 - 1e-4)
    opacity_logits = torch.log(opac / (1.0 - opac)).unsqueeze(-1)
    attrs = torch.cat((xyz, colors, opacity_logits, scale_logits, quats), dim=1)
    fields = (
        ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    dtype_full = [(name, "f4") for name in fields]
    arr = np.empty(len(xyz), dtype=dtype_full)
    arr[:] = list(map(tuple, attrs.detach().float().cpu().numpy()))
    return PlyElement.describe(arr, "vertex"), len(xyz)


def _scalar_element(
    name: str, dtype: str, values: list[float] | list[int]
) -> PlyElement:
    """Build a single-field supplemental PLY element."""
    arr = np.asarray(values, dtype=[(name, dtype)])
    return PlyElement.describe(arr, name)


@torch.no_grad()
def save_ply(
    gaussians: Gaussians3D,
    f_px: float,
    image_shape: tuple[int, int],
    path: Path,
) -> PlyData:
    """Save ``Gaussians3D`` to a standard binary 3DGS ``.ply`` file."""
    vertex_el, count = _vertex_element(gaussians)
    width, height = image_shape
    intrinsic = [
        f_px,
        0.0,
        width * 0.5,
        0.0,
        f_px,
        height * 0.5,
        0.0,
        0.0,
        1.0,
    ]
    extrinsic = np.eye(4, dtype=np.float32).ravel().tolist()
    z_vals = gaussians.mean_vectors[0, ..., -1].clamp(min=1e-4)
    disparity = 1.0 / z_vals
    q_t = torch.tensor([0.1, 0.9], device=disparity.device)
    disp_q = torch.quantile(disparity, q=q_t).float().cpu().numpy().tolist()

    elements = [
        vertex_el,
        _scalar_element("extrinsic", "f4", extrinsic),
        _scalar_element("intrinsic", "f4", intrinsic),
        _scalar_element("image_size", "u4", [int(width), int(height)]),
        _scalar_element("frame", "i4", [1, count]),
        _scalar_element("disparity", "f4", [float(v) for v in disp_q]),
        _scalar_element("color_space", "u1", [1]),
        _scalar_element("version", "u1", [1, 5, 0]),
    ]
    plydata = PlyData(elements)
    plydata.write(path)
    return plydata
