"""Metric alignment polish, front-shell culling, and Subject 360° fusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from scipy.ndimage import distance_transform_edt

from splat_studio.gaussians import Gaussians3D, apply_transform
from splat_studio.layered.foreground import ForegroundConfig
from splat_studio.layered.merge import merge_gaussians
from splat_studio.layered.sam3d import Sam3DPrediction
from splat_studio.layered.sam3d_sparse import transform_gaussians_se3
from splat_studio.layered.subject360_adapt import (
    align_gaussians_to_silhouette,
    densify_and_retexture_front_gaussians,
    warp_gaussians_to_moge,
)

_MIN_DEPTH = 1e-4
_MIN_OPACITY = 1.0 / 255.0


@dataclass(frozen=True)
class Subject360FuseInput:
    """Inputs for fusing MoGe-3 front shell with SAM 3D 360° completion.

    Attributes:
        rgb: Edge-decontaminated ``(H, W, 3)`` uint8 RGB image.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        fg_pts: Metric OpenCV ``(H, W, 3)`` MoGe-3 foreground points.
        fg_nrm: Metric ``(H, W, 3)`` MoGe-3 surface normals.
        focal_px: Camera focal length in pixels.
        sam3d: Raw SAM 3D local Gaussians and PyTorch3D layout transform.
        fg_config: Foreground Gaussian lifting configuration.
        subject_budget: Maximum total splat budget allocated to the subject.
    """

    rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    fg_pts: npt.NDArray[np.float32]
    fg_nrm: npt.NDArray[np.float32]
    focal_px: float
    sam3d: Sam3DPrediction
    fg_config: ForegroundConfig
    subject_budget: int


@dataclass(frozen=True)
class Subject360FuseResult:
    """Output of Subject 360° metric alignment and front-shell fusion.

    Attributes:
        subject_ndc: Fused ``[moge_fg, sam3d_back]`` in NDC-scaled space.
        focus_center: Trimmed metric 3D centroid ``(cx, cy, cz)`` for orbit.
        moge_count: Number of lifted MoGe-3 front-shell Gaussians.
        sam3d_count: Number of surviving SAM 3D side/back Gaussians.
    """

    subject_ndc: Gaussians3D
    focus_center: tuple[float, float, float]
    moge_count: int
    sam3d_count: int


@dataclass(frozen=True)
class _CullContext:
    """Precomputed MoGe-3 depth, silhouette distance, and normal fields."""

    z_moge: npt.NDArray[np.float32]
    abs_nz: npt.NDArray[np.float32]
    d_rim: npt.NDArray[np.float32]
    sil_mask: npt.NDArray[np.bool_]
    eps_z: float
    rim_hi: float


def _valid_gaussian_mask(gaussians: Gaussians3D) -> torch.Tensor:
    """Return 1D boolean mask of valid finite, positive-depth/scale splats."""
    pos = gaussians.mean_vectors[0]
    scales = gaussians.singular_values[0]
    quats = gaussians.quaternions[0]
    colors = gaussians.colors[0]
    opac = gaussians.opacities[0].reshape(-1)
    return (
        torch.isfinite(pos).all(dim=-1)
        & torch.isfinite(scales).all(dim=-1)
        & torch.isfinite(quats).all(dim=-1)
        & torch.isfinite(colors).all(dim=-1)
        & torch.isfinite(opac)
        & (pos[:, 2] > _MIN_DEPTH)
        & (scales > 0.0).all(dim=-1)
        & (opac >= _MIN_OPACITY)
    )


def _mask_gaussians(gaussians: Gaussians3D, keep: torch.Tensor) -> Gaussians3D:
    """Slice all ``Gaussians3D`` tensors by a 1D boolean mask."""
    return Gaussians3D(
        mean_vectors=gaussians.mean_vectors[:, keep],
        singular_values=gaussians.singular_values[:, keep],
        quaternions=gaussians.quaternions[:, keep],
        colors=gaussians.colors[:, keep],
        opacities=gaussians.opacities.reshape(1, -1)[:, keep],
    )


def transform_sam3d_to_opencv(sam3d: Sam3DPrediction) -> Gaussians3D:
    """Transform canonical SAM 3D Gaussians into metric OpenCV camera space.

    Args:
        sam3d: SAM 3D local Gaussians and PyTorch3D row-vector layout pose.

    Returns:
        Filtered ``Gaussians3D`` in metric OpenCV ``(+X right, +Y down, +Z)``.

    Raises:
        ValueError: If zero valid finite, positive-depth splats remain.
    """
    dev = sam3d.gaussians_local.mean_vectors.device
    dtype = sam3d.gaussians_local.mean_vectors.dtype
    flip = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=dev, dtype=dtype))
    rot_p3d = torch.as_tensor(
        np.asarray(sam3d.rotation, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(3, 3)
    trans_p3d = torch.as_tensor(
        np.asarray(sam3d.translation, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(3)
    scale_cv = torch.as_tensor(
        np.asarray(sam3d.scale, dtype=np.float32), device=dev, dtype=dtype
    ).reshape(-1)
    transformed = transform_gaussians_se3(
        sam3d.gaussians_local, flip @ rot_p3d.T, flip @ trans_p3d, scale_cv
    )
    keep = _valid_gaussian_mask(transformed)
    if int(keep.sum().item()) == 0:
        raise ValueError("No valid SAM 3D Gaussians remain after filtering.")
    return _mask_gaussians(transformed, keep)


def polish_sam3d_alignment(
    sam3d_cam: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> Gaussians3D:
    """Refine SAM 3D alignment against silhouette and MoGe-3 metric depth."""
    return align_gaussians_to_silhouette(sam3d_cam, fg_pts, alpha, focal_px)


def _build_cull_context(
    fg_pts: npt.NDArray[np.float32],
    fg_nrm: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
) -> _CullContext | None:
    """Precompute front-shell depth clearance and silhouette distance ramps."""
    sil_mask = np.asarray(alpha >= 0.5, dtype=np.bool_)
    fg_valid = (
        sil_mask
        & np.isfinite(fg_pts).all(axis=-1)
        & (fg_pts[..., 2] > _MIN_DEPTH)
    )
    if not np.any(fg_valid):
        return None
    z_vals = fg_pts[fg_valid, 2]
    d_span = float(np.percentile(z_vals, 95) - np.percentile(z_vals, 5))
    eps_z = max(0.025, 0.08 * max(d_span, 0.1))
    d_rim = np.asarray(distance_transform_edt(sil_mask), dtype=np.float32)
    ys, xs = np.nonzero(sil_mask)
    bbox_short = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    rim_hi = max(1.0, min(6.0, 0.03 * float(bbox_short)))
    nrm_ok = np.isfinite(fg_nrm).all(axis=-1)
    abs_nz = np.where(nrm_ok, np.abs(fg_nrm[..., 2]), 1.0).astype(np.float32)
    z_moge = np.where(fg_valid, fg_pts[..., 2], np.inf).astype(np.float32)
    return _CullContext(
        z_moge=z_moge,
        abs_nz=abs_nz,
        d_rim=d_rim,
        sil_mask=sil_mask,
        eps_z=eps_z,
        rim_hi=rim_hi,
    )


def _project_to_pixels(
    gaussians: Gaussians3D,
    shape_hw: tuple[int, int],
    focal_px: float,
) -> tuple[
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
]:
    """Project Gaussian centers onto clamped ``(ui, vi)`` pixel indices."""
    height, width = shape_hw
    pos = gaussians.mean_vectors[0].detach().cpu().numpy()
    z = pos[:, 2].astype(np.float32)
    safe_z = np.maximum(z, _MIN_DEPTH)
    u = np.rint(focal_px * pos[:, 0] / safe_z + width * 0.5)
    v = np.rint(focal_px * pos[:, 1] / safe_z + height * 0.5)
    in_b = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (z > _MIN_DEPTH)
    ui = np.clip(u, 0, width - 1).astype(np.intp)
    vi = np.clip(v, 0, height - 1).astype(np.intp)
    return ui, vi, np.asarray(in_b, dtype=np.bool_), z


def _apply_rim_color_match(
    gaussians: Gaussians3D,
    fg_rgb: npt.NDArray[np.uint8],
    ctx: _CullContext,
    focal_px: float,
) -> Gaussians3D:
    """Scale surviving SAM 3D linear RGB by clamped [0.9, 1.1] rim ratio."""
    ui, vi, in_b, z = _project_to_pixels(gaussians, fg_rgb.shape[:2], focal_px)
    rim_px = ctx.sil_mask & (
        (ctx.d_rim <= ctx.rim_hi * 1.5) | (ctx.abs_nz <= 0.55)
    )
    rim_splat = (
        in_b
        & rim_px[vi, ui]
        & np.isfinite(ctx.z_moge[vi, ui])
        & (z <= ctx.z_moge[vi, ui] + 2.0 * ctx.eps_z)
    )
    if int(np.count_nonzero(rim_splat)) < 16 or not np.any(rim_px):
        return gaussians

    srgb = fg_rgb[rim_px].astype(np.float32) / 255.0
    moge_lin = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    sam_lin = gaussians.colors[0].detach().cpu().numpy()[rim_splat]
    med_m, med_s = np.median(moge_lin, axis=0), np.median(sam_lin, axis=0)
    if not (np.all(med_m > 0.02) and np.all(med_s > 0.02)):
        return gaussians

    ratio = np.clip(med_m / np.maximum(med_s, 1e-4), 0.9, 1.1).astype(
        np.float32
    )
    ratio_t = torch.from_numpy(ratio).to(
        gaussians.colors.device, gaussians.colors.dtype
    )
    scaled = (gaussians.colors * ratio_t.view(1, 1, 3)).clamp(0.0, 1.0)
    return gaussians._replace(colors=scaled)


def _attenuate_front_opacities(
    sam3d_cam: Gaussians3D,
    ctx: _CullContext,
    shape_hw: tuple[int, int],
    focal_px: float,
) -> Gaussians3D:
    """Attenuate front-interior opacities and drop below ``1/255``."""
    ui, vi, in_b, z = _project_to_pixels(sam3d_cam, shape_hw, focal_px)
    inside_front = (
        in_b
        & ctx.sil_mask[vi, ui]
        & np.isfinite(ctx.z_moge[vi, ui])
        & (z <= ctx.z_moge[vi, ui] + ctx.eps_z)
    )
    r_rim = np.clip(ctx.d_rim[vi, ui] / ctx.rim_hi, 0.0, 1.0)
    r_nrm = np.clip((ctx.abs_nz[vi, ui] - 0.20) / 0.22, 0.0, 1.0)
    w_front = np.where(inside_front, r_rim * r_nrm, 0.0).astype(np.float32)

    opac_np = sam3d_cam.opacities[0].reshape(-1).detach().cpu().numpy()
    new_opac = opac_np * (1.0 - w_front)
    keep = torch.from_numpy(new_opac >= _MIN_OPACITY).to(
        sam3d_cam.opacities.device
    )
    opac_t = (
        torch.from_numpy(new_opac)
        .to(sam3d_cam.opacities.device, sam3d_cam.opacities.dtype)
        .unsqueeze(0)
    )
    return _mask_gaussians(sam3d_cam._replace(opacities=opac_t), keep)


def cull_front_sam3d(
    sam3d_cam: Gaussians3D,
    fg_pts: npt.NDArray[np.float32],
    fg_nrm: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    focal_px: float,
    fg_rgb: npt.NDArray[np.uint8],
) -> Gaussians3D:
    """Attenuate and cull SAM 3D splats occluded by MoGe-3's visible front."""
    if sam3d_cam.mean_vectors.shape[1] == 0:
        return sam3d_cam
    ctx = _build_cull_context(fg_pts, fg_nrm, alpha)
    if ctx is None:
        return sam3d_cam
    surviving = _attenuate_front_opacities(
        sam3d_cam, ctx, alpha.shape[:2], focal_px
    )
    if surviving.mean_vectors.shape[1] == 0:
        return surviving
    return _apply_rim_color_match(surviving, fg_rgb, ctx, focal_px)


def _to_ndc_gaussians(
    gaussians_cam: Gaussians3D,
    width: int,
    height: int,
    focal_px: float,
) -> Gaussians3D:
    """Convert metric OpenCV ``Gaussians3D`` to NDC-scaled space."""
    if gaussians_cam.mean_vectors.shape[1] == 0:
        return gaussians_cam
    dev = gaussians_cam.mean_vectors.device
    dtype = gaussians_cam.mean_vectors.dtype
    scale_vec = torch.tensor(
        [2.0 * focal_px / width, 2.0 * focal_px / height, 1.0, 1.0],
        device=dev,
        dtype=dtype,
    )
    return apply_transform(gaussians_cam, torch.diag(scale_vec)[:3])


def _trimmed_metric_median(
    pts: npt.NDArray[np.float32],
) -> tuple[float, float, float]:
    """Compute outlier-trimmed ``[p05, p95]`` median 3D point."""
    low = np.percentile(pts, 5, axis=0)
    high = np.percentile(pts, 95, axis=0)
    core = np.all((pts >= low) & (pts <= high), axis=1)
    med = np.median(pts[core] if np.any(core) else pts, axis=0)
    return float(med[0]), float(med[1]), float(med[2])


def _compute_focus_center(
    sam3d_warped: Gaussians3D,
    front_ndc: Gaussians3D,
    back_ndc: Gaussians3D,
    dims: tuple[int, int, float],
) -> tuple[float, float, float]:
    """Compute outlier-trimmed metric 3D centroid ``(cx, cy, cz)``."""
    width, height, focal_px = dims
    unproj = np.array(
        [width / (2.0 * focal_px), height / (2.0 * focal_px), 1.0],
        dtype=np.float32,
    )
    moge_m = front_ndc.mean_vectors[0].detach().cpu().numpy() * unproj
    sam_back_m = back_ndc.mean_vectors[0].detach().cpu().numpy() * unproj
    if len(sam_back_m) == 0:
        return _trimmed_metric_median(moge_m)
    sam_full_m = sam3d_warped.mean_vectors[0].detach().cpu().numpy()
    if len(moge_m) == 0 or (
        float(np.percentile(sam_full_m[:, 2], 15))
        <= float(np.median(moge_m[:, 2])) + 0.1
    ):
        return _trimmed_metric_median(sam_full_m)
    n_eq = min(len(moge_m), len(sam_back_m))
    m_sub = moge_m[np.linspace(0, len(moge_m) - 1, num=n_eq, dtype=np.intp)]
    s_sub = sam_back_m[
        np.linspace(0, len(sam_back_m) - 1, num=n_eq, dtype=np.intp)
    ]
    return _trimmed_metric_median(np.concatenate([m_sub, s_sub], axis=0))


def fuse_moge_and_sam3d(inputs: Subject360FuseInput) -> Subject360FuseResult:
    """Align/warp SAM 3D to MoGe-3, densify photo front, and convert to NDC."""
    sam3d_cam = transform_sam3d_to_opencv(inputs.sam3d)
    sam3d_aligned = polish_sam3d_alignment(
        sam3d_cam, inputs.fg_pts, inputs.alpha, inputs.focal_px
    )
    sam3d_warped = warp_gaussians_to_moge(
        sam3d_aligned, inputs.fg_pts, inputs.alpha, inputs.focal_px
    )
    front_cam, back_cam = densify_and_retexture_front_gaussians(
        sam3d_warped,
        inputs.rgb,
        inputs.alpha,
        inputs.focal_px,
        inputs.subject_budget,
    )
    height, width = inputs.rgb.shape[:2]
    front_ndc = _to_ndc_gaussians(front_cam, width, height, inputs.focal_px)
    back_ndc = _to_ndc_gaussians(back_cam, width, height, inputs.focal_px)
    moge_count = int(front_ndc.mean_vectors.shape[1])
    sam3d_count = int(back_ndc.mean_vectors.shape[1])
    if moge_count + sam3d_count == 0:
        raise ValueError("Fused 360° subject contains zero valid Gaussians.")

    subject_ndc = merge_gaussians(front_ndc, back_ndc)
    focus_center = _compute_focus_center(
        sam3d_warped, front_ndc, back_ndc, (width, height, inputs.focal_px)
    )
    return Subject360FuseResult(
        subject_ndc=subject_ndc,
        focus_center=focus_center,
        moge_count=moge_count,
        sam3d_count=sam3d_count,
    )
