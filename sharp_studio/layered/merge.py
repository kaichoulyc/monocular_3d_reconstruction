"""Layer merging and reserved-budget splat packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import torch

from sharp_studio.model import model_sources, pack_scene, retain_gaussians

if TYPE_CHECKING:
    from sharp.utils.gaussians import Gaussians3D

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
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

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


def hole_far_depth(
    fg_points: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> float | None:
    """Return a safe Z depth behind the foreground subject."""
    fg_z = fg_points[..., 2]
    in_hole = (hole_mask > 0) & np.isfinite(fg_z) & (fg_z > 1e-4)
    samples = fg_z[in_hole]
    if samples.size == 0:
        valid = np.isfinite(fg_z) & (fg_z > 1e-4)
        samples = fg_z[valid]
    if samples.size == 0:
        return None
    return float(np.percentile(samples, 99)) * 1.05


def _scale_gaussians_along_rays(
    bg: Gaussians3D,
    factors: npt.NDArray[np.float32],
) -> Gaussians3D:
    """Scale splat centers and sizes radially along their camera rays."""
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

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


def rescale_ndc_gaussians(
    gaussians: Gaussians3D,
    scale_x: float,
    scale_y: float,
) -> Gaussians3D:
    """Rescale extended-canvas NDC Gaussians into the original NDC frame.

    Args:
        gaussians: ``Gaussians3D`` predicted on an extended canvas.
        scale_x: Ratio of extended width to original width (``W_ext / W``).
        scale_y: Ratio of extended height to original height (``H_ext / H``).

    Returns:
        Transformed ``Gaussians3D`` in the original ``(W, H)`` NDC space.
    """
    if math.isclose(scale_x, 1.0, rel_tol=1e-6) and math.isclose(
        scale_y, 1.0, rel_tol=1e-6
    ):
        return gaussians

    with model_sources():
        from sharp.utils.gaussians import apply_transform

    transform = torch.tensor(
        [
            [scale_x, 0.0, 0.0, 0.0],
            [0.0, scale_y, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        device=gaussians.mean_vectors.device,
        dtype=torch.float32,
    )
    return cast("Gaussians3D", apply_transform(gaussians, transform))


def fg_far_bounds(
    fg: Gaussians3D,
    camera_xy: tuple[float, float],
) -> tuple[float, float] | None:
    """Return outlier-safe far ``(Z, R)`` bounds from lifted FG splats.

    Args:
        fg: Foreground ``Gaussians3D`` in ML-SHARP NDC-scaled space.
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


def push_bg_behind_depth(
    bg: Gaussians3D,
    far_z: float | None,
) -> Gaussians3D:
    """Push any background splats closer than ``far_z`` behind ``far_z``."""
    if far_z is None:
        return bg
    pos = bg.mean_vectors[0].detach().float().cpu().numpy()
    z = pos[:, 2]
    valid = np.isfinite(pos).all(axis=1) & (z > 1e-4)
    needs_push = valid & (z < far_z)
    if not np.any(needs_push):
        return bg

    factors = np.ones_like(z, dtype=np.float32)
    factors[needs_push] = far_z / z[needs_push]
    return _scale_gaussians_along_rays(bg, factors)


def push_in_hole_bg_behind_fg(
    bg: Gaussians3D,
    fg: Gaussians3D,
    hole_mask: npt.NDArray[np.uint8],
    camera_xy: tuple[float, float],
) -> Gaussians3D:
    """Push close in-hole background splats behind foreground ``(Z, R)``.

    Args:
        bg: Background ``Gaussians3D`` in ML-SHARP NDC-scaled space.
        fg: Foreground ``Gaussians3D`` in ML-SHARP NDC-scaled space.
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


def push_bg_behind_foreground(
    bg: Gaussians3D,
    fg_points: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> Gaussians3D:
    """Push any close background splats behind the foreground depth.

    Args:
        bg: Background ``Gaussians3D`` in ML-SHARP NDC-scaled space.
        fg_points: Aligned foreground ``(H, W, 3)`` metric points.
        hole_mask: Binary ``(H, W)`` uint8 inpainted hole mask.

    Returns:
        Updated ``Gaussians3D`` with all close background splats behind FG.
    """
    return push_bg_behind_depth(bg, hole_far_depth(fg_points, hole_mask))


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
    """Concatenate foreground and background Gaussians3D along splat dim.

    Args:
        fg: Foreground ``Gaussians3D`` in NDC-scaled space.
        bg: Background ``Gaussians3D`` in NDC-scaled space.

    Returns:
        Combined ``Gaussians3D`` on ``fg``'s device.
    """
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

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


def _pack_layer_records(
    gaussians: Gaussians3D,
    camera_xy: tuple[float, float],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    """Sort one layer back-to-front and encode 32-byte .splat records."""
    pos, scales, quaternion, colors, _opacity = (
        value[0].detach().float().cpu().numpy() for value in gaussians
    )
    valid_idx, flat_opacity = _valid_splat_indices(gaussians)
    if len(valid_idx) == 0:
        return np.empty((0, 32), dtype=np.uint8), np.empty(
            (0,), dtype=np.float32
        )

    centers = pos[valid_idx]
    scale_x, scale_y = camera_xy
    dist_sq = (
        (centers[:, 0] * scale_x) ** 2
        + (centers[:, 1] * scale_y) ** 2
        + centers[:, 2] ** 2
    )
    ordered = valid_idx[np.argsort(-dist_sq, kind="stable")]
    sel_pos = pos[ordered]
    rgb = np.clip(colors[ordered], 0.0, 1.0)
    srgb = np.where(
        rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1.0 / 2.4) - 0.055
    )
    rgba = np.column_stack((srgb, flat_opacity[ordered].clip(0.0, 1.0)))
    packed = np.empty((len(ordered), 32), dtype=np.uint8)
    packed[:, :24].view("<f4").reshape(-1, 6)[:] = np.column_stack(
        (sel_pos, scales[ordered])
    )
    packed[:, 24:28] = np.rint(rgba * 255.0).astype(np.uint8)
    packed[:, 28:32] = (
        np.rint(quaternion[ordered] * 127.0 + 128.0)
        .clip(1, 255)
        .astype(np.uint8)
    )
    return packed, np.asarray(sel_pos[:, 2], dtype=np.float32)


def _resolve_fg_budget(bg: Gaussians3D, limit: int) -> int:
    """Reserve at least 67% for FG and assign any unused BG slots to FG."""
    base_fg = max(0, round(limit * FG_BUDGET_FRACTION))
    bg_valid = len(_valid_splat_indices(bg)[0])
    unused_bg = max(0, limit - bg_valid)
    return min(limit, max(base_fg, unused_bg))


def pack_layered_scene(
    fg: Gaussians3D,
    bg: Gaussians3D,
    output: Path,
    limit: int,
    camera_xy: tuple[float, float],
) -> dict[str, Any]:
    """Pack foreground and background Gaussians in strict BG-then-FG order.

    Allocates up to ``round(limit * 0.67)`` splats to the foreground via
    uniform spatial striding (preserving low-opacity hair/edge splats) and
    scales foreground in-plane radii ``(sx, sy)`` by
    ``sqrt(fg_valid / fg_kept)``. Packs background first and foreground second
    so background splats never render in front of the subject during rotation.

    Args:
        fg: Foreground ``Gaussians3D``.
        bg: Background ``Gaussians3D``.
        output: Destination ``.splat`` file path.
        limit: Maximum total splat count in the packed ``.splat`` file.
        camera_xy: Normalized focal ratio ``(width / (2*f), height / (2*f))``.

    Returns:
        Packing metadata dictionary with splat counts and median depth.
    """
    fg_budget = _resolve_fg_budget(bg, limit)
    fg_sub, fg_total, fg_kept = _select_fg_subset(fg, fg_budget)
    bg_budget = max(0, limit - fg_kept)
    bg_sub, bg_total, bg_kept = _select_bg_subset(bg, bg_budget)

    bg_rec, bg_z = _pack_layer_records(bg_sub, camera_xy)
    fg_rec, fg_z = _pack_layer_records(fg_sub, camera_xy)
    total_splats = len(bg_rec) + len(fg_rec)
    if total_splats == 0:
        raise ValueError("SHARP returned an empty scene.")

    combined_records = np.vstack((bg_rec, fg_rec))
    combined_records.tofile(output)
    depth_samples = fg_z if len(fg_z) > 0 else bg_z
    return {
        "splats": total_splats,
        "predicted": fg_total + bg_total,
        "depth": float(np.median(depth_samples)),
        "fg_splats": fg_kept,
        "bg_splats": bg_kept,
    }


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
    meta = cast(dict[str, Any], pack_scene(combined, output, limit, camera_xy))
    meta["predicted"] = fg_total + bg_total
    meta["fg_splats"] = fg_kept
    meta["bg_splats"] = bg_kept
    return meta


@dataclass(frozen=True)
class RepackConfig:
    """Parameters for fast CPU repacking of retained layered Gaussians."""

    dims: tuple[int, int, float]
    limit: int
    push_bg_behind: bool


def retain_layered_state(
    fg: Gaussians3D,
    raw_bg: Gaussians3D,
    far_z: float | None,
    path: Path,
) -> None:
    """Persist raw FG/BG Gaussians and target far depth for live repacking."""
    payload = {
        "fg": tuple(v.detach().cpu().contiguous() for v in fg),
        "bg": tuple(v.detach().cpu().contiguous() for v in raw_bg),
        "far_z": far_z,
    }
    torch.save(payload, path)


def repack_layered_scene(
    layers_path: Path,
    splat_out: Path,
    config: RepackConfig,
) -> dict[str, Any]:
    """Repack retained FG/BG layers with updated ``push_bg_behind``."""
    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

    data = torch.load(layers_path, map_location="cpu", weights_only=True)
    fg = Gaussians3D(*data["fg"])
    raw_bg = Gaussians3D(*data["bg"])
    far_z = cast(float | None, data.get("far_z"))
    bg = (
        push_bg_behind_depth(raw_bg, far_z) if config.push_bg_behind else raw_bg
    )

    merged = merge_gaussians(fg, bg)
    retain_gaussians(merged, splat_out.with_suffix(".pt"))
    splat_out.with_suffix(".ply").unlink(missing_ok=True)

    width, height, focal = config.dims
    camera_xy = (width / (2.0 * focal), height / (2.0 * focal))
    packer = (
        pack_layered_scene if config.push_bg_behind else pack_budgeted_scene
    )
    meta = packer(fg, bg, splat_out, config.limit, camera_xy)
    meta["push_bg_behind"] = config.push_bg_behind
    return meta
