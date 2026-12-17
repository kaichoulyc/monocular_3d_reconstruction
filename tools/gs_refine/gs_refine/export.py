"""Stage 5 corrupt-splat filtering and full-SH binary PLY exporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from plyfile import PlyData, PlyElement

from gs_refine.config import GaussianParams

_MIN_LOG_SCALE = -14.0
_MAX_LOG_SCALE = 4.0
_MIN_OPACITY = 1.0 / 255.0
_OPACITY_LOGIT_CLAMP = 12.0
_MIN_QUAT_NORM = 1e-8
_MAX_SH_DEGREE = 3


def _validate_export_inputs(params: GaussianParams, sh_degree: int) -> int:
    if sh_degree < 0 or sh_degree > _MAX_SH_DEGREE:
        raise ValueError(f"sh_degree must be in 0..3, got {sh_degree}.")
    k_rest = (sh_degree + 1) ** 2 - 1
    n_pts = params.means.shape[0]
    expected_shapes = (
        params.means.shape == (n_pts, 3),
        params.quats.shape == (n_pts, 4),
        params.log_scales.shape == (n_pts, 3),
        params.opacity_logits.shape == (n_pts,),
        params.sh0.shape == (n_pts, 1, 3),
        params.sh_n.ndim == 3
        and params.sh_n.shape[0] == n_pts
        and params.sh_n.shape[1] >= k_rest
        and params.sh_n.shape[2] == 3,
    )
    if not all(expected_shapes):
        raise ValueError("GaussianParams tensor shapes are inconsistent.")
    return k_rest


def _to_cpu_float32(params: GaussianParams) -> GaussianParams:
    return GaussianParams(
        means=params.means.detach().cpu().to(torch.float32),
        quats=params.quats.detach().cpu().to(torch.float32),
        log_scales=params.log_scales.detach().cpu().to(torch.float32),
        opacity_logits=params.opacity_logits.detach().cpu().to(torch.float32),
        sh0=params.sh0.detach().cpu().to(torch.float32),
        sh_n=params.sh_n.detach().cpu().to(torch.float32),
    )


def _valid_gaussian_mask(params: GaussianParams, k_rest: int) -> torch.Tensor:
    n_pts = params.means.shape[0]
    finite_means = torch.isfinite(params.means).all(dim=-1)
    quat_norms = torch.linalg.norm(params.quats, dim=-1)
    valid_quats = torch.isfinite(params.quats).all(dim=-1) & (
        quat_norms > _MIN_QUAT_NORM
    )
    valid_scales = (
        torch.isfinite(params.log_scales).all(dim=-1)
        & (params.log_scales >= _MIN_LOG_SCALE).all(dim=-1)
        & (params.log_scales <= _MAX_LOG_SCALE).all(dim=-1)
    )
    valid_opacity = torch.isfinite(params.opacity_logits) & (
        torch.sigmoid(params.opacity_logits) >= _MIN_OPACITY
    )
    valid_sh0 = torch.isfinite(params.sh0).reshape(n_pts, 3).all(dim=-1)
    mask: torch.Tensor = (
        finite_means & valid_quats & valid_scales & valid_opacity & valid_sh0
    )
    if k_rest > 0:
        sh_slice = params.sh_n[:, :k_rest, :]
        valid_sh_n = torch.isfinite(sh_slice).reshape(n_pts, -1).all(dim=-1)
        mask = torch.logical_and(mask, valid_sh_n)
    return mask


def _filter_params(
    params: GaussianParams, mask: torch.Tensor
) -> GaussianParams:
    return GaussianParams(
        means=params.means[mask],
        quats=params.quats[mask],
        log_scales=params.log_scales[mask],
        opacity_logits=params.opacity_logits[mask],
        sh0=params.sh0[mask],
        sh_n=params.sh_n[mask],
    )


def _ply_field_names(k_rest: int) -> list[str]:
    return (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(3 * k_rest)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )


def _build_vertex_array(
    filtered: GaussianParams,
    k_rest: int,
) -> NDArray[np.void]:
    n_kept = filtered.means.shape[0]
    xyz = filtered.means.numpy()
    zeros_nrm = np.zeros_like(xyz)
    f_dc = filtered.sh0.reshape(n_kept, 3).numpy()
    opacity = (
        filtered.opacity_logits.clamp(
            -_OPACITY_LOGIT_CLAMP, _OPACITY_LOGIT_CLAMP
        )
        .unsqueeze(-1)
        .numpy()
    )
    scales = filtered.log_scales.numpy()
    quat_norms = torch.linalg.norm(filtered.quats, dim=-1, keepdim=True)
    quats = (filtered.quats / quat_norms).numpy()
    parts: list[NDArray[np.float32]] = [xyz, zeros_nrm, f_dc]
    if k_rest > 0:
        f_rest = (
            filtered.sh_n[:, :k_rest, :]
            .transpose(1, 2)
            .reshape(n_kept, 3 * k_rest)
            .numpy()
        )
        parts.append(f_rest)
    parts.extend([opacity, scales, quats])
    table = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    fields = _ply_field_names(k_rest)
    arr: NDArray[np.void] = np.empty(
        n_kept, dtype=[(name, "f4") for name in fields]
    )
    for idx, name in enumerate(fields):
        arr[name] = table[:, idx]
    return arr


def save_full_sh_ply(
    params: GaussianParams,
    output_path: Path,
    sh_degree: int,
) -> int:
    """Filter corrupt splats and write a standard binary full-SH ``.ply`` file.

    Filters non-finite attributes, ``log_scales`` outside ``[-14, 4]``,
    zero-norm quaternions, and opacities below ``1/255``. Serializes
    ``f_rest_*`` in Inria/SuperSplat channel-major ``[R, G, B]`` order and
    omits ``f_rest_*`` when ``sh_degree == 0``.

    Args:
        params: Differentiable 3D Gaussian parameters to export.
        output_path: Destination ``.ply`` file path.
        sh_degree: Spherical harmonics degree in ``0..3`` to serialize.

    Returns:
        Number of valid Gaussian vertices written to ``output_path``.

    Raises:
        ValueError: If ``sh_degree`` is outside ``0..3`` or tensor shapes are
            inconsistent.
    """
    k_rest = _validate_export_inputs(params, sh_degree)
    cpu_params = _to_cpu_float32(params)
    mask = _valid_gaussian_mask(cpu_params, k_rest)
    filtered = _filter_params(cpu_params, mask)
    vertex_arr = _build_vertex_array(filtered, k_rest)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    ply_data = PlyData([PlyElement.describe(vertex_arr, "vertex")], text=False)
    try:
        with open(tmp_path, "wb") as handle:
            ply_data.write(handle)
        tmp_path.replace(output_path)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return int(vertex_arr.shape[0])
