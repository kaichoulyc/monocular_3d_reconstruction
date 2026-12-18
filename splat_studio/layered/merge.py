"""Layer merging, in-hole occlusion safety, and budgeted splat packing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.model import pack_scene

FG_BUDGET_FRACTION = 0.67


def _valid_splat_indices(
    gaussians: Gaussians3D,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float32]]:
    """Return valid splat indices and flattened opacity array."""
    pos, scales, quaternion, colors, opacity = (
        value[0].detach().float().cpu().numpy() for value in gaussians
    )
    flat_opacity = np.asarray(opacity, dtype=np.float32).reshape(-1)
    valid = (
        np.isfinite(pos).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quaternion).all(axis=1)
        & np.isfinite(colors).all(axis=1)
        & np.isfinite(flat_opacity)
        & (pos[:, 2] > 0)
        & (scales > 0).all(axis=1)
        & (flat_opacity >= 1.0 / 255.0)
    )
    return np.flatnonzero(valid), flat_opacity


def _slice_gaussians(
    gaussians: Gaussians3D,
    indices: npt.NDArray[np.intp],
    scale_xy: float = 1.0,
) -> Gaussians3D:
    """Subset a Gaussians3D object on CPU and optionally scale (sx, sy)."""
    idx_t = torch.from_numpy(indices).to(dtype=torch.long)
    singular = gaussians.singular_values.detach().cpu()[:, idx_t]
    if scale_xy != 1.0:
        singular = singular.clone()
        singular[:, :, :2] *= scale_xy

    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors.detach().cpu()[:, idx_t],
        singular_values=singular,
        quaternions=gaussians.quaternions.detach().cpu()[:, idx_t],
        colors=gaussians.colors.detach().cpu()[:, idx_t],
        opacities=gaussians.opacities.detach().cpu()[:, idx_t],
    )


def _select_fg_subset(
    fg: Gaussians3D,
    fg_budget: int,
) -> tuple[Gaussians3D, int, int]:
    """Select up to fg_budget foreground splats via uniform spatial stride."""
    valid_idx, _ = _valid_splat_indices(fg)
    fg_total = int(fg.mean_vectors.shape[1])
    fg_valid = len(valid_idx)
    fg_kept = min(fg_valid, fg_budget)
    if fg_kept == 0:
        return _slice_gaussians(fg, valid_idx[:0]), fg_total, 0

    if fg_valid > fg_kept:
        stride_pos = np.linspace(0, fg_valid - 1, num=fg_kept, dtype=np.intp)
        selected = valid_idx[stride_pos]
        scale_xy = math.sqrt(fg_valid / fg_kept)
    else:
        selected = valid_idx
        scale_xy = 1.0

    return (
        _slice_gaussians(fg, selected, scale_xy=scale_xy),
        fg_total,
        fg_kept,
    )


def _select_bg_subset(
    bg: Gaussians3D,
    bg_budget: int,
) -> tuple[Gaussians3D, int, int]:
    """Select up to bg_budget background splats by highest opacity."""
    valid_idx, opacity = _valid_splat_indices(bg)
    bg_total = int(bg.mean_vectors.shape[1])
    bg_valid = len(valid_idx)
    bg_kept = min(bg_valid, bg_budget)
    if bg_kept == 0:
        return _slice_gaussians(bg, valid_idx[:0]), bg_total, 0

    if bg_valid > bg_kept:
        alpha = opacity[valid_idx]
        top_pos = np.argpartition(alpha, -bg_kept)[-bg_kept:]
        selected = valid_idx[top_pos]
    else:
        selected = valid_idx

    return _slice_gaussians(bg, selected), bg_total, bg_kept


def _scale_gaussians_along_rays(
    bg: Gaussians3D,
    factors: npt.NDArray[np.float32],
) -> Gaussians3D:
    """Scale splat centers and sizes radially along their camera rays."""
    scale_t = torch.from_numpy(factors).to(
        device=bg.mean_vectors.device, dtype=bg.mean_vectors.dtype
    )
    scale_3d = scale_t.view(1, -1, 1)
    return Gaussians3D(
        mean_vectors=bg.mean_vectors * scale_3d,
        singular_values=bg.singular_values * scale_3d,
        quaternions=bg.quaternions,
        colors=bg.colors,
        opacities=bg.opacities,
    )


def _splats_in_mask(
    pos: npt.NDArray[np.float32],
    mask: npt.NDArray[np.uint8],
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of valid splats projecting inside nonzero mask."""
    height, width = mask.shape[:2]
    z = pos[:, 2]
    valid = np.isfinite(pos).all(axis=1) & (z > 1e-4)
    x_ndc = np.zeros_like(z)
    y_ndc = np.zeros_like(z)
    x_ndc[valid] = pos[valid, 0] / z[valid]
    y_ndc[valid] = pos[valid, 1] / z[valid]
    in_frame = (
        valid
        & (x_ndc >= -1.0)
        & (x_ndc <= 1.0)
        & (y_ndc >= -1.0)
        & (y_ndc <= 1.0)
    )
    u = np.clip(
        np.rint((x_ndc + 1.0) * 0.5 * max(width - 1, 1)), 0, width - 1
    ).astype(np.intp)
    v = np.clip(
        np.rint((y_ndc + 1.0) * 0.5 * max(height - 1, 1)), 0, height - 1
    ).astype(np.intp)
    return np.asarray(in_frame & (mask[v, u] > 0), dtype=np.bool_)


def fg_far_bounds(
    fg: Gaussians3D,
    camera_xy: tuple[float, float],
) -> tuple[float, float] | None:
    """Return outlier-safe far ``(Z, R)`` bounds from lifted FG splats.

    Args:
        fg: Foreground ``Gaussians3D`` in NDC-scaled space.
        camera_xy: Normalized focal ratio ``(width / (2*f), height / (2*f))``.

    Returns:
        Tuple ``(far_z, far_r)`` just behind the foreground, or ``None`` when
        no valid foreground splats exist.
    """
    pos = fg.mean_vectors[0].detach().float().cpu().numpy()
    valid = np.isfinite(pos).all(axis=1) & (pos[:, 2] > 1e-4)
    if not np.any(valid):
        return None
    pts = pos[valid]
    z = pts[:, 2]
    p99_z = float(np.percentile(z, 99))
    far_z = min(float(np.max(z)), p99_z * 1.25) * 1.05

    scale_x, scale_y = camera_xy
    r = np.sqrt((pts[:, 0] * scale_x) ** 2 + (pts[:, 1] * scale_y) ** 2 + z**2)
    p99_r = float(np.percentile(r, 99))
    far_r = min(float(np.max(r)), p99_r * 1.25) * 1.05
    return far_z, far_r


def push_in_hole_bg_behind_fg(
    bg: Gaussians3D,
    fg: Gaussians3D,
    hole_mask: npt.NDArray[np.uint8],
    camera_xy: tuple[float, float],
) -> Gaussians3D:
    """Push close in-hole background splats behind foreground ``(Z, R)``.

    Args:
        bg: Background ``Gaussians3D`` in NDC-scaled space.
        fg: Foreground ``Gaussians3D`` in NDC-scaled space.
        hole_mask: Binary ``(H, W)`` uint8 inpainted hole mask.
        camera_xy: Normalized focal ratio ``(width / (2*f), height / (2*f))``.

    Returns:
        Updated ``Gaussians3D`` where in-hole BG splats never precede FG.
    """
    bounds = fg_far_bounds(fg, camera_xy)
    if bounds is None:
        return bg
    far_z, far_r = bounds

    pos = bg.mean_vectors[0].detach().float().cpu().numpy()
    in_hole = _splats_in_mask(pos, hole_mask)
    if not np.any(in_hole):
        return bg

    z = pos[:, 2]
    scale_x, scale_y = camera_xy
    r = np.sqrt((pos[:, 0] * scale_x) ** 2 + (pos[:, 1] * scale_y) ** 2 + z**2)
    needed = np.maximum(
        far_z / np.maximum(z, 1e-4), far_r / np.maximum(r, 1e-4)
    )
    needs_push = in_hole & (needed > 1.0)
    if not np.any(needs_push):
        return bg

    factors = np.ones_like(z, dtype=np.float32)
    factors[needs_push] = needed[needs_push]
    return _scale_gaussians_along_rays(bg, factors)


def filter_bg_outside_mask(
    bg: Gaussians3D,
    cutout_mask: npt.NDArray[np.uint8],
) -> Gaussians3D:
    """Remove background splats projecting inside the blacked-out cutout."""
    pos = bg.mean_vectors[0].detach().float().cpu().numpy()
    valid = np.isfinite(pos).all(axis=1) & (pos[:, 2] > 1e-4)
    outside = valid & (~_splats_in_mask(pos, cutout_mask))
    return _slice_gaussians(bg, np.flatnonzero(outside))


def merge_gaussians(fg: Gaussians3D, bg: Gaussians3D) -> Gaussians3D:
    """Concatenate foreground and background Gaussians3D along splat dim."""
    bg_dev = bg.to(fg.mean_vectors.device)
    return Gaussians3D(
        mean_vectors=torch.cat([fg.mean_vectors, bg_dev.mean_vectors], dim=1),
        singular_values=torch.cat(
            [fg.singular_values, bg_dev.singular_values], dim=1
        ),
        quaternions=torch.cat([fg.quaternions, bg_dev.quaternions], dim=1),
        colors=torch.cat([fg.colors, bg_dev.colors], dim=1),
        opacities=torch.cat([fg.opacities, bg_dev.opacities], dim=1).clamp(
            1e-5, 1.0 - 1e-4
        ),
    )


def _resolve_fg_budget(bg: Gaussians3D, limit: int) -> int:
    """Reserve at least 67% for FG and assign any unused BG slots to FG."""
    base_fg = max(0, round(limit * FG_BUDGET_FRACTION))
    bg_valid = len(_valid_splat_indices(bg)[0])
    unused_bg = max(0, limit - bg_valid)
    return min(limit, max(base_fg, unused_bg))


def pack_budgeted_scene(
    fg: Gaussians3D,
    bg: Gaussians3D,
    output: Path,
    limit: int,
    camera_xy: tuple[float, float],
) -> dict[str, Any]:
    """Pack budgeted foreground and background splats sorted by distance."""
    fg_budget = _resolve_fg_budget(bg, limit)
    fg_sub, fg_total, fg_kept = _select_fg_subset(fg, fg_budget)
    bg_budget = max(0, limit - fg_kept)
    bg_sub, bg_total, bg_kept = _select_bg_subset(bg, bg_budget)

    combined = merge_gaussians(bg_sub, fg_sub)
    meta: dict[str, Any] = dict(pack_scene(combined, output, limit, camera_xy))
    meta["predicted"] = fg_total + bg_total
    meta["fg_splats"] = fg_kept
    meta["bg_splats"] = bg_kept
    return meta


def _encode_sorted_slice(
    gaussians: Gaussians3D,
    camera_xy: tuple[float, float],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    """Sort Gaussians back-to-front for frame 0 and pack 32-byte records."""
    pos, scales, quaternion, colors, opacity_t = (
        value[0].detach().float().cpu().numpy() for value in gaussians
    )
    if len(pos) == 0:
        return (
            np.empty((0, 32), dtype=np.uint8),
            np.empty((0,), dtype=np.float32),
        )

    opacity = np.asarray(opacity_t, dtype=np.float32).reshape(-1)
    scale_x, scale_y = camera_xy
    dist_sq = (
        (pos[:, 0] * scale_x) ** 2 + (pos[:, 1] * scale_y) ** 2 + pos[:, 2] ** 2
    )
    order = np.argsort(-dist_sq, kind="stable")
    sel_pos = pos[order]
    rgb = np.clip(colors[order], 0.0, 1.0)
    srgb = np.where(
        rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1.0 / 2.4) - 0.055
    )
    rgba = np.column_stack((srgb, opacity[order].clip(0.0, 1.0)))
    packed = np.empty((len(order), 32), dtype=np.uint8)
    packed[:, :24].view("<f4").reshape(-1, 6)[:] = np.column_stack(
        (sel_pos, scales[order])
    )
    packed[:, 24:28] = np.rint(rgba * 255.0).astype(np.uint8)
    packed[:, 28:32] = (
        np.rint(quaternion[order] * 127.0 + 128.0).clip(1, 255).astype(np.uint8)
    )
    return packed, sel_pos[:, 2].astype(np.float32)


def pack_subject360_scene(
    subject: Gaussians3D,
    bg: Gaussians3D,
    output: Path,
    limit: int,
    camera_xy: tuple[float, float],
) -> dict[str, int | float]:
    """Pack contiguous ``[subject_slice, bg_slice]`` 32-byte ``.splat`` file.

    Args:
        subject: Fused 360° subject ``Gaussians3D`` in NDC-scaled space.
        bg: Background ``Gaussians3D`` in NDC-scaled space.
        output: Destination ``.splat`` path.
        limit: Maximum total splats across subject and background.
        camera_xy: Normalized focal ratio ``(width / (2*f), height / (2*f))``.

    Returns:
        Metadata dict with ``splats``, ``subject_splats``, ``predicted``, and
        ``depth``.
    """
    bg_budget = min(200_000, max(0, round(limit * 0.25)))
    bg_sub, bg_total, bg_kept = _select_bg_subset(bg, bg_budget)
    sub_budget = max(0, limit - bg_kept)
    sub_sub, sub_total, sub_kept = _select_fg_subset(subject, sub_budget)
    if sub_kept + bg_kept == 0:
        raise ValueError("Reconstruction returned an empty scene.")

    sub_bytes, sub_z = _encode_sorted_slice(sub_sub, camera_xy)
    bg_bytes, bg_z = _encode_sorted_slice(bg_sub, camera_xy)
    np.concatenate([sub_bytes, bg_bytes], axis=0).tofile(output)
    depth_vals = sub_z if len(sub_z) > 0 else bg_z
    return {
        "splats": sub_kept + bg_kept,
        "subject_splats": sub_kept,
        "predicted": sub_total + bg_total,
        "depth": float(np.median(depth_vals)),
    }
