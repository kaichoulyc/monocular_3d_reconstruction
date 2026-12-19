"""Compact GPU-ready SPV1 binary packer for the WebGL2 splat viewer."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from plyfile import PlyData

from splat_studio.gaussians import (
    Gaussians3D,
    linear_to_srgb,
    unproject_gaussians,
)

__all__ = [
    "SPV1_FLAG_ANTIALIASED",
    "SPV1_FLAG_METRIC",
    "SPV1_HEADER_BYTES",
    "SPV1_MAGIC",
    "SPV1_TEX_WIDTH",
    "SPV1_VERSION",
    "Spv1Arrays",
    "Spv1PackOptions",
    "decode_smallest_three_quats",
    "encode_smallest_three_quats",
    "import_ply_to_spv1",
    "inspect_splat_file",
    "inspect_spv1_file",
    "pack_full_sh_ply_to_spv1",
    "pack_gaussians_to_spv1",
    "pack_spv1_arrays",
]

SPV1_MAGIC = b"SPV1"
SPV1_VERSION = 1
SPV1_HEADER_BYTES = 64
SPV1_TEX_WIDTH = 2048
SPV1_FLAG_ANTIALIASED = 1
SPV1_FLAG_METRIC = 2

_HEADER_FMT = "<4sIIIIIf3fII4I"
_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = math.sqrt(0.5)
_MIN_LOG_SCALE = -15.0
_MAX_LOG_SCALE = 10.0
_MAX_DC_VAL = 32.0
_SH_BAND_SLICES: tuple[tuple[int, int], ...] = ((0, 3), (3, 8), (8, 15))
_REST_COUNTS: dict[int, int] = {0: 0, 1: 3, 2: 8, 3: 15}


@dataclass(frozen=True)
class Spv1PackOptions:
    """Options controlling SPV1 packing, EWA filtering, and budget caps."""

    limit: int = 2_500_000
    ewa_filter: float = 0.3
    antialiased: bool = True
    subject_splats: int | None = None
    allow_negative_z: bool = False


@dataclass(frozen=True)
class Spv1Arrays:
    """Raw metric camera-space arrays ready for SPV1 serialization."""

    xyz: NDArray[np.float32]
    log_scales: NDArray[np.float32]
    quats_wxyz: NDArray[np.float32]
    dc_srgb: NDArray[np.float32]
    opacities: NDArray[np.float32]
    sh_rest: NDArray[np.float32] | None = None


def encode_smallest_three_quats(
    quats_wxyz: NDArray[np.float32],
) -> NDArray[np.uint32]:
    """Pack unit ``(w, x, y, z)`` quaternions into smallest-3 ``uint32``."""
    q = np.asarray(quats_wxyz, dtype=np.float32)
    count = len(q)
    if count == 0:
        return np.empty((0,), dtype=np.uint32)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    unit = np.zeros_like(q)
    unit[:, 0] = 1.0
    unit[valid] = q[valid] / norms[valid]

    largest = np.argmax(np.abs(unit), axis=1)
    rows = np.arange(count)
    sign = np.where(unit[rows, largest] < 0.0, -1.0, 1.0).astype(np.float32)
    unit = unit * sign[:, None]

    # Pick the remaining 3 components in ascending index order.
    drop_mask = np.eye(4, dtype=np.bool_)[largest]
    rem = unit[~drop_mask].reshape(count, 3)
    scaled = np.clip(rem * (_SQRT2 * 0.5) + 0.5, 0.0, 1.0)
    quant = np.rint(scaled * 1023.0).astype(np.uint32)
    packed = (
        (largest.astype(np.uint32) << 30)
        | (quant[:, 2] << 20)
        | (quant[:, 1] << 10)
        | quant[:, 0]
    )
    return np.asarray(packed, dtype=np.uint32)


def decode_smallest_three_quats(
    packed: NDArray[np.uint32],
) -> NDArray[np.float32]:
    """Decode smallest-3 ``uint32`` quaternions back to ``(w, x, y, z)``."""
    vals = np.asarray(packed, dtype=np.uint32)
    count = len(vals)
    if count == 0:
        return np.empty((0, 4), dtype=np.float32)
    largest = (vals >> 30) & 3
    a = ((vals & 1023).astype(np.float32) / 1023.0 * 2.0 - 1.0) * _INV_SQRT2
    b = (((vals >> 10) & 1023).astype(np.float32) / 1023.0 * 2.0 - 1.0) * (
        _INV_SQRT2
    )
    c = (((vals >> 20) & 1023).astype(np.float32) / 1023.0 * 2.0 - 1.0) * (
        _INV_SQRT2
    )
    w_est = np.sqrt(np.clip(1.0 - (a * a + b * b + c * c), 0.0, 1.0))

    out = np.empty((count, 4), dtype=np.float32)
    rem = np.stack([a, b, c], axis=1)
    keep_mask = ~np.eye(4, dtype=np.bool_)[largest]
    out[keep_mask] = rem.reshape(-1)
    out[np.arange(count), largest] = w_est
    return out


def _sigmoid_np(x: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(x, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float32)


def _valid_mask(
    arrays: Spv1Arrays,
    *,
    allow_negative_z: bool = False,
) -> NDArray[np.bool_]:
    valid = (
        np.isfinite(arrays.xyz).all(axis=1)
        & np.isfinite(arrays.log_scales).all(axis=1)
        & np.isfinite(arrays.quats_wxyz).all(axis=1)
        & np.isfinite(arrays.dc_srgb).all(axis=1)
        & np.isfinite(arrays.opacities)
        & (arrays.opacities >= 1.0 / 255.0)
    )
    if not allow_negative_z:
        valid &= arrays.xyz[:, 2] > 0.0
    if arrays.sh_rest is not None:
        finite_sh = np.isfinite(arrays.sh_rest).reshape(len(valid), -1)
        valid &= finite_sh.all(axis=1)
    return np.asarray(valid, dtype=np.bool_)


def _select_top_indices(
    arrays: Spv1Arrays,
    indices: NDArray[np.intp],
    budget: int,
) -> NDArray[np.intp]:
    if len(indices) <= budget:
        return indices
    if budget <= 0:
        return indices[:0]
    scale_max = np.exp(
        np.clip(
            arrays.log_scales[indices].max(axis=1),
            _MIN_LOG_SCALE,
            _MAX_LOG_SCALE,
        )
    )
    xyz = arrays.xyz[indices]
    dist = np.where(
        xyz[:, 2] > 0.0,
        np.maximum(xyz[:, 2], 1e-3),
        np.maximum(np.linalg.norm(xyz, axis=1), 1e-3),
    )
    score = arrays.opacities[indices] * (scale_max / dist) ** 2
    keep = np.argpartition(score, -budget)[-budget:]
    return indices[keep]


def _cap_indices(
    arrays: Spv1Arrays,
    valid: NDArray[np.bool_],
    options: Spv1PackOptions,
) -> tuple[NDArray[np.intp], int]:
    all_idx = np.flatnonzero(valid)
    if len(all_idx) == 0:
        raise ValueError("Cannot pack an empty scene into SPV1.")
    if options.subject_splats is None:
        sel = _select_top_indices(arrays, all_idx, options.limit)
        return sel, len(sel)

    split = max(0, min(len(valid), int(options.subject_splats)))
    sub_idx = all_idx[all_idx < split]
    bg_idx = all_idx[all_idx >= split]
    sel_sub = _select_top_indices(arrays, sub_idx, options.limit)
    rem = max(0, options.limit - len(sel_sub))
    sel_bg = _select_top_indices(arrays, bg_idx, rem)
    return np.concatenate([sel_sub, sel_bg]), len(sel_sub)


def _slice_arrays(arrays: Spv1Arrays, idx: NDArray[np.intp]) -> Spv1Arrays:
    sh = arrays.sh_rest[idx] if arrays.sh_rest is not None else None
    return Spv1Arrays(
        xyz=np.asarray(arrays.xyz[idx], dtype=np.float32),
        log_scales=np.asarray(arrays.log_scales[idx], dtype=np.float32),
        quats_wxyz=np.asarray(arrays.quats_wxyz[idx], dtype=np.float32),
        dc_srgb=np.asarray(arrays.dc_srgb[idx], dtype=np.float32),
        opacities=np.asarray(arrays.opacities[idx], dtype=np.float32),
        sh_rest=None if sh is None else np.asarray(sh, dtype=np.float32),
    )


def _detect_sh_degree(sh_rest: NDArray[np.float32] | None) -> int:
    if sh_rest is None or sh_rest.shape[1] == 0:
        return 0
    k_rest = int(sh_rest.shape[1])
    for degree in (3, 2, 1):
        if k_rest >= _REST_COUNTS[degree]:
            return degree
    return 0


def _build_pos_tex(arrays: Spv1Arrays, texels: int) -> NDArray[np.float32]:
    count = len(arrays.xyz)
    pos_tex = np.zeros((texels, 4), dtype="<f4")
    pos_tex[:count, :3] = arrays.xyz
    pos_tex[:count, 3] = np.clip(arrays.opacities, 0.0, 1.0)
    return pos_tex


def _build_geom_tex(arrays: Spv1Arrays, texels: int) -> NDArray[np.uint32]:
    count = len(arrays.xyz)
    geom_tex = np.zeros((texels, 4), dtype="<u4")
    ls = np.clip(arrays.log_scales, _MIN_LOG_SCALE, _MAX_LOG_SCALE)
    dc = np.clip(arrays.dc_srgb, -_MAX_DC_VAL, _MAX_DC_VAL)
    f16 = np.concatenate([ls, dc], axis=1).astype("<f2")
    geom_tex[:count, :3] = f16.view("<u4").reshape(count, 3)
    geom_tex[:count, 3] = encode_smallest_three_quats(arrays.quats_wxyz)
    return geom_tex


def _quantize_sh_textures(
    sh_rest: NDArray[np.float32] | None,
    sh_degree: int,
    texels: int,
) -> tuple[tuple[float, float, float], list[NDArray[np.uint8]]]:
    if sh_degree == 0 or sh_rest is None:
        return (0.0, 0.0, 0.0), []
    k_rest = _REST_COUNTS[sh_degree]
    count = len(sh_rest)
    scales = [0.0, 0.0, 0.0]
    quant_blocks: list[NDArray[np.uint8]] = []
    for band_idx in range(sh_degree):
        start, end = _SH_BAND_SLICES[band_idx]
        band = sh_rest[:, start:end, :]
        max_abs = float(np.max(np.abs(band))) if band.size else 0.0
        scale = max_abs if max_abs >= 1e-8 else 0.0
        scales[band_idx] = scale
        norm = band / scale if scale > 0.0 else np.zeros_like(band)
        q_band = np.rint(np.clip(norm, -1.0, 1.0) * 127.0 + 128.0).astype(
            np.uint8
        )
        quant_blocks.append(q_band.reshape(count, (end - start) * 3))

    flat_sh = np.concatenate(quant_blocks, axis=1)
    expected_bytes = k_rest * 3
    textures: list[NDArray[np.uint8]] = []
    for tex_idx in range(sh_degree):
        buf = np.full((texels, 16), 128, dtype=np.uint8)
        b_start = tex_idx * 16
        b_end = min(expected_bytes, b_start + 16)
        width = max(0, b_end - b_start)
        if width > 0:
            buf[:count, :width] = flat_sh[:, b_start:b_end]
        textures.append(buf)
    return (scales[0], scales[1], scales[2]), textures


def _write_spv1_atomic(
    output: Path,
    header: bytes,
    blocks: list[bytes],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output.with_suffix(".spv1.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(header)
            for block in blocks:
                handle.write(block)
        tmp_path.replace(output)
    finally:
        tmp_path.unlink(missing_ok=True)


def pack_spv1_arrays(
    arrays: Spv1Arrays,
    spv1_out: Path,
    options: Spv1PackOptions | None = None,
) -> dict[str, int | float | bool]:
    """Validate, cap, quantize, and atomically write ``SPV1`` binary data.

    Args:
        arrays: Metric camera-space Gaussian attribute arrays.
        spv1_out: Destination ``.spv1`` file path.
        options: Packing options (limit, EWA filter, AA flag, subject prefix).

    Returns:
        Metadata dictionary with splat counts, depth, ``sh_degree``,
        ``antialiased``, and ``ewa_filter``.
    """
    opts = options or Spv1PackOptions()
    total = len(arrays.xyz)
    valid = _valid_mask(arrays, allow_negative_z=opts.allow_negative_z)
    sel_idx, subject_kept = _cap_indices(arrays, valid, opts)
    sel = _slice_arrays(arrays, sel_idx)
    count = len(sel.xyz)
    sh_degree = _detect_sh_degree(sel.sh_rest)
    tex_height = max(1, math.ceil(count / SPV1_TEX_WIDTH))
    texels = SPV1_TEX_WIDTH * tex_height

    pos_tex = _build_pos_tex(sel, texels)
    geom_tex = _build_geom_tex(sel, texels)
    sh_scales, sh_textures = _quantize_sh_textures(
        sel.sh_rest, sh_degree, texels
    )
    flags = SPV1_FLAG_METRIC | (
        SPV1_FLAG_ANTIALIASED if opts.antialiased else 0
    )
    header = struct.pack(
        _HEADER_FMT,
        SPV1_MAGIC,
        SPV1_VERSION,
        count,
        sh_degree,
        flags,
        subject_kept,
        float(opts.ewa_filter),
        float(sh_scales[0]),
        float(sh_scales[1]),
        float(sh_scales[2]),
        SPV1_TEX_WIDTH,
        tex_height,
        0,
        0,
        0,
        0,
    )
    blocks = [pos_tex.tobytes(), geom_tex.tobytes()] + [
        tex.tobytes() for tex in sh_textures
    ]
    _write_spv1_atomic(spv1_out, header, blocks)
    return {
        "splats": count,
        "subject_splats": subject_kept,
        "predicted": total,
        "depth": float(np.median(sel.xyz[:, 2])),
        "sh_degree": sh_degree,
        "antialiased": bool(opts.antialiased),
        "ewa_filter": float(opts.ewa_filter),
    }


def _read_ply_sh_rest(
    vertex: object,
    field_names: tuple[str, ...],
) -> NDArray[np.float32] | None:
    rest_names = [name for name in field_names if name.startswith("f_rest_")]
    rest_count = len(rest_names)
    degree = 0
    for cand in (3, 2, 1):
        if rest_count >= _REST_COUNTS[cand] * 3:
            degree = cand
            break
    if degree == 0:
        return None
    k_rest = _REST_COUNTS[degree]
    # PLY stores channel-major [R_0..R_{k-1}, G_0..G_{k-1}, B_0..B_{k-1}].
    cols = [
        np.asarray(vertex[f"f_rest_{i}"], dtype=np.float32)  # type: ignore[index]
        for i in range(k_rest * 3)
    ]
    stacked = np.stack(cols, axis=1).reshape(-1, 3, k_rest)
    return np.asarray(stacked.transpose(0, 2, 1), dtype=np.float32)


def pack_full_sh_ply_to_spv1(
    ply_path: Path,
    spv1_out: Path,
    *,
    limit: int = 2_500_000,
) -> dict[str, int | float | bool]:
    """Pack a metric full-SH ``gs-refine`` ``.ply`` file into ``SPV1``.

    Args:
        ply_path: Path to the metric binary ``.ply`` file.
        spv1_out: Destination ``.spv1`` path.
        limit: Maximum number of splats retained (importance-weighted).

    Returns:
        SPV1 metadata dictionary.
    """
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    field_names = tuple(v.data.dtype.names or ())
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(
        np.float32
    )
    log_scales = np.stack(
        [v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1
    ).astype(np.float32)
    quats = np.stack(
        [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1
    ).astype(np.float32)
    opac = _sigmoid_np(np.asarray(v["opacity"], dtype=np.float32))
    sh_rest = _read_ply_sh_rest(v, field_names)
    dc_srgb = (f_dc * _SH_C0 + 0.5).astype(np.float32)
    arrays = Spv1Arrays(
        xyz=xyz,
        log_scales=log_scales,
        quats_wxyz=quats,
        dc_srgb=dc_srgb,
        opacities=opac,
        sh_rest=sh_rest,
    )
    return pack_spv1_arrays(
        arrays,
        spv1_out,
        Spv1PackOptions(limit=limit, ewa_filter=0.3, antialiased=True),
    )


@torch.inference_mode()
def pack_gaussians_to_spv1(
    gaussians: Gaussians3D,
    spv1_out: Path,
    cam_spec: tuple[float, tuple[int, int]],
    *,
    options: Spv1PackOptions | None = None,
) -> dict[str, int | float | bool]:
    """Unproject NDC ``Gaussians3D`` to metric space and pack as ``SPV1``.

    Args:
        gaussians: NDC-scaled ``Gaussians3D`` scene tensors.
        spv1_out: Destination ``.spv1`` path.
        cam_spec: Tuple ``(focal_px, (height, width))``.
        options: Packing options (defaults to MoGe-3 ``ewa_filter=0.15``).

    Returns:
        SPV1 metadata dictionary.
    """
    focal_px, (height, width) = cam_spec
    device = gaussians.mean_vectors.device
    intrinsics = torch.tensor(
        [
            [focal_px, 0.0, width * 0.5, 0.0],
            [0.0, focal_px, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    metric = unproject_gaussians(
        gaussians, torch.eye(4, device=device), intrinsics, (width, height)
    )
    xyz = metric.mean_vectors[0].detach().float().cpu().numpy()
    scales = metric.singular_values[0].detach().float().cpu().numpy()
    quats = metric.quaternions[0].detach().float().cpu().numpy()
    colors_lin = metric.colors[0].detach().float().clamp(0.0, 1.0)
    colors_srgb = linear_to_srgb(colors_lin).cpu().numpy()
    opac = metric.opacities[0].detach().float().cpu().numpy().reshape(-1)
    log_scales = np.log(np.maximum(scales, 1e-7)).astype(np.float32)

    opts = options or Spv1PackOptions(
        limit=2_500_000, ewa_filter=0.15, antialiased=True
    )
    arrays = Spv1Arrays(
        xyz=np.asarray(xyz, dtype=np.float32),
        log_scales=log_scales,
        quats_wxyz=np.asarray(quats, dtype=np.float32),
        dc_srgb=np.asarray(colors_srgb, dtype=np.float32),
        opacities=np.asarray(opac, dtype=np.float32),
        sh_rest=None,
    )
    return pack_spv1_arrays(arrays, spv1_out, opts)


_REQUIRED_PLY_FIELDS: frozenset[str] = frozenset(
    {
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
)


@dataclass(frozen=True)
class _CameraFraming:
    """Inferred or embedded camera framing for imported splat scenes."""

    width: int
    height: int
    focal: float
    depth: float
    focus_center: list[float]
    orbit_distance: float
    default_camera_mode: str
    allow_negative_z: bool


def _read_ply_camera_meta(ply: PlyData) -> tuple[int, int, float] | None:
    el_names = {el.name for el in ply.elements}
    if "intrinsic" not in el_names or "image_size" not in el_names:
        return None
    intr = np.asarray(
        ply["intrinsic"].data[ply["intrinsic"].data.dtype.names[0]],
        dtype=np.float64,
    )
    size = np.asarray(
        ply["image_size"].data[ply["image_size"].data.dtype.names[0]],
        dtype=np.int64,
    )
    if intr.size < 1 or size.size < 2:
        return None
    focal = float(intr.ravel()[0])
    width, height = int(size.ravel()[0]), int(size.ravel()[1])
    if not (math.isfinite(focal) and focal > 0.0 and width > 0 and height > 0):
        return None
    return width, height, focal


def _infer_world_framing(finite_xyz: NDArray[np.float32]) -> _CameraFraming:
    center = np.median(finite_xyz, axis=0)
    dists = np.linalg.norm(finite_xyz - center, axis=1)
    radius = max(float(np.percentile(dists, 90)), 0.1)
    orbit_dist = max(0.5, 2.2 * radius)
    return _CameraFraming(
        width=1280,
        height=960,
        focal=1000.0,
        depth=orbit_dist,
        focus_center=[float(center[0]), float(center[1]), float(center[2])],
        orbit_distance=orbit_dist,
        default_camera_mode="free",
        allow_negative_z=True,
    )


def _infer_monocular_framing(
    xyz: NDArray[np.float32],
    opac: NDArray[np.float32],
    embedded: tuple[int, int, float] | None,
) -> _CameraFraming:
    pos_mask = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-3)
    pos_xyz = xyz[pos_mask]
    median_z = max(float(np.median(pos_xyz[:, 2])), 0.1)
    if embedded is not None:
        width, height, focal = embedded
        return _CameraFraming(
            width=width,
            height=height,
            focal=focal,
            depth=median_z,
            focus_center=[0.0, 0.0, median_z],
            orbit_distance=median_z,
            default_camera_mode="framed",
            allow_negative_z=False,
        )
    dense = pos_mask & np.isfinite(opac) & (opac >= 0.1)
    sample = xyz[dense] if np.any(dense) else pos_xyz
    u = sample[:, 0] / sample[:, 2]
    v = sample[:, 1] / sample[:, 2]
    tan_x = float(
        np.clip(
            max(abs(np.percentile(u, 5)), abs(np.percentile(u, 95))), 0.05, 1.5
        )
    )
    tan_y = float(
        np.clip(
            max(abs(np.percentile(v, 5)), abs(np.percentile(v, 95))), 0.05, 1.5
        )
    )
    aspect = float(np.clip(tan_x / tan_y, 0.35, 3.0))
    if aspect >= 1.0:
        width, height = 1280, max(64, round(1280.0 / aspect))
    else:
        width, height = max(64, round(1280.0 * aspect)), 1280
    focal = 0.5 * width / tan_x
    return _CameraFraming(
        width=width,
        height=height,
        focal=float(focal),
        depth=median_z,
        focus_center=[0.0, 0.0, median_z],
        orbit_distance=median_z,
        default_camera_mode="framed",
        allow_negative_z=False,
    )


def _infer_ply_framing(
    ply: PlyData,
    xyz: NDArray[np.float32],
    opac: NDArray[np.float32],
) -> _CameraFraming:
    finite = np.isfinite(xyz).all(axis=1)
    finite_xyz = xyz[finite]
    if len(finite_xyz) == 0:
        raise ValueError("PLY file contains no finite splat positions.")
    embedded = _read_ply_camera_meta(ply)
    pos_frac = float(np.mean(finite_xyz[:, 2] > 0.0))
    if embedded is None and pos_frac < 0.9:
        return _infer_world_framing(finite_xyz)
    return _infer_monocular_framing(xyz, opac, embedded)


def _read_ply_for_import(
    ply_path: Path,
) -> tuple[PlyData, Spv1Arrays]:
    try:
        ply = PlyData.read(str(ply_path))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        raise ValueError(
            "File is not a valid 3D Gaussian Splatting PLY."
        ) from exc
    if "vertex" not in {el.name for el in ply.elements}:
        raise ValueError("File is not a valid 3D Gaussian Splatting PLY.")
    v = ply["vertex"]
    field_names = tuple(v.data.dtype.names or ())
    if not _REQUIRED_PLY_FIELDS.issubset(field_names):
        raise ValueError("File is not a valid 3D Gaussian Splatting PLY.")
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(
        np.float32
    )
    log_scales = np.stack(
        [v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1
    ).astype(np.float32)
    quats = np.stack(
        [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1
    ).astype(np.float32)
    opac = _sigmoid_np(np.asarray(v["opacity"], dtype=np.float32))
    sh_rest = _read_ply_sh_rest(v, field_names)
    dc_srgb = (f_dc * _SH_C0 + 0.5).astype(np.float32)
    return ply, Spv1Arrays(xyz, log_scales, quats, dc_srgb, opac, sh_rest)


def _framing_dict(framing: _CameraFraming) -> dict[str, object]:
    return {
        "depth": framing.depth,
        "width": framing.width,
        "height": framing.height,
        "focal": framing.focal,
        "focus_center": framing.focus_center,
        "orbit_distance": framing.orbit_distance,
        "default_camera_mode": framing.default_camera_mode,
        "backend": "import",
        "mode": "import",
    }


def import_ply_to_spv1(
    ply_path: Path,
    spv1_out: Path,
    *,
    limit: int = 2_500_000,
) -> dict[str, object]:
    """Import an exported 3DGS ``.ply`` file and pack it into ``SPV1``.

    Supports Splat Studio ``.ply`` files (with embedded ``intrinsic`` and
    ``image_size``), monocular camera-space ``gs-refine`` full-SH ``.ply``
    files, and arbitrary world-space 3DGS ``.ply`` files (auto-selecting
    ``Free 3D`` orbit framing).

    Args:
        ply_path: Path to the source binary or ASCII 3DGS ``.ply`` file.
        spv1_out: Destination ``.spv1`` path.
        limit: Maximum splat count retained (importance-weighted).

    Returns:
        Scene metadata dictionary suitable for the WebGL2 viewer.

    Raises:
        ValueError: If the file is not a valid 3DGS ``.ply`` or is empty.
    """
    ply, arrays = _read_ply_for_import(ply_path)
    framing = _infer_ply_framing(ply, arrays.xyz, arrays.opacities)
    ewa_filter = 0.3 if arrays.sh_rest is not None else 0.15
    meta = pack_spv1_arrays(
        arrays,
        spv1_out,
        Spv1PackOptions(
            limit=limit,
            ewa_filter=ewa_filter,
            antialiased=True,
            allow_negative_z=framing.allow_negative_z,
        ),
    )
    return {**meta, **_framing_dict(framing)}


def inspect_splat_file(splat_path: Path) -> dict[str, object]:
    """Validate a legacy 32-byte ``.splat`` file and infer viewer metadata.

    Args:
        splat_path: Path to the ``.splat`` file.

    Returns:
        Scene metadata dictionary with ``width=1024, height=1024, focal=512``
        so ``ndcToCamera = [1, 1, 1]``.

    Raises:
        ValueError: If file size is not a positive multiple of 32 or empty.
    """
    size = splat_path.stat().st_size
    if size <= 0 or size % 32 != 0:
        raise ValueError("File is not a valid 32-byte-per-splat .splat file.")
    count = size // 32
    xyz = np.fromfile(splat_path, dtype="<f4").reshape(count, 8)[:, :3]
    finite = np.isfinite(xyz).all(axis=1)
    finite_xyz = xyz[finite]
    if len(finite_xyz) == 0:
        raise ValueError("Splat file contains no finite positions.")
    pos_frac = float(np.mean(finite_xyz[:, 2] > 0.0))
    if pos_frac >= 0.9:
        pos_z = finite_xyz[finite_xyz[:, 2] > 0.0, 2]
        depth = max(float(np.median(pos_z)), 0.1)
        focus = [0.0, 0.0, depth]
        cam_mode = "framed"
    else:
        center = np.median(finite_xyz, axis=0)
        dists = np.linalg.norm(finite_xyz - center, axis=1)
        depth = max(0.5, 2.2 * max(float(np.percentile(dists, 90)), 0.1))
        focus = [float(center[0]), float(center[1]), float(center[2])]
        cam_mode = "free"
    return {
        "splats": count,
        "predicted": count,
        "depth": depth,
        "width": 1024,
        "height": 1024,
        "focal": 512.0,
        "focus_center": focus,
        "orbit_distance": depth,
        "default_camera_mode": cam_mode,
        "sh_degree": 0,
        "antialiased": False,
        "ewa_filter": 0.1,
        "backend": "import",
        "mode": "import",
    }


def inspect_spv1_file(spv1_path: Path) -> dict[str, object]:
    """Validate an ``SPV1`` file and extract viewer scene metadata.

    Args:
        spv1_path: Path to the ``.spv1`` file.

    Returns:
        Scene metadata dictionary matching header parameters and framing.

    Raises:
        ValueError: If header magic, version, or payload size is invalid.
    """
    size = spv1_path.stat().st_size
    if size < SPV1_HEADER_BYTES:
        raise ValueError("SPV1 file header is truncated.")
    with spv1_path.open("rb") as handle:
        header_bytes = handle.read(SPV1_HEADER_BYTES)
        vals = struct.unpack(_HEADER_FMT, header_bytes)
        magic, ver, count, sh_deg, flags, sub, ewa = vals[:7]
        tw, th = vals[10], vals[11]
        if magic != SPV1_MAGIC or ver != SPV1_VERSION:
            raise ValueError("File is not a valid SPV1 scene.")
        expected = SPV1_HEADER_BYTES + tw * th * 16 * (2 + sh_deg)
        if count == 0 or sh_deg > 3 or tw <= 0 or th <= 0 or size != expected:
            raise ValueError("SPV1 file payload size is invalid.")
        pos = np.fromfile(handle, dtype="<f4", count=count * 4).reshape(
            count, 4
        )
    xyz = pos[:, :3]
    finite_xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(finite_xyz) == 0:
        raise ValueError("SPV1 file contains no finite positions.")
    pos_frac = float(np.mean(finite_xyz[:, 2] > 0.0))
    if pos_frac >= 0.9:
        pos_z = finite_xyz[finite_xyz[:, 2] > 0.0, 2]
        depth = max(float(np.median(pos_z)), 0.1)
        focus = [0.0, 0.0, depth]
        cam_mode = "framed"
    else:
        center = np.median(finite_xyz, axis=0)
        dists = np.linalg.norm(finite_xyz - center, axis=1)
        depth = max(0.5, 2.2 * max(float(np.percentile(dists, 90)), 0.1))
        focus = [float(center[0]), float(center[1]), float(center[2])]
        cam_mode = "free"
    return {
        "splats": int(count),
        "subject_splats": int(min(count, sub)),
        "predicted": int(count),
        "depth": depth,
        "width": 1280,
        "height": 960,
        "focal": 1000.0,
        "focus_center": focus,
        "orbit_distance": depth,
        "default_camera_mode": cam_mode,
        "orbit_mode": "360" if sub < count else "tilt",
        "sh_degree": int(sh_deg),
        "antialiased": bool(flags & SPV1_FLAG_ANTIALIASED),
        "ewa_filter": float(ewa),
        "backend": "import",
        "mode": "import",
    }
