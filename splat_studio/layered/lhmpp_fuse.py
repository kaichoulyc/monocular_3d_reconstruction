"""Metric alignment, crop trimming, and front-photo retexturing for LHM++."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.lhmpp import LhmppPrediction
from splat_studio.layered.merge import merge_gaussians
from splat_studio.layered.subject360_adapt import (
    align_gaussians_to_silhouette,
    densify_and_retexture_front_gaussians,
)
from splat_studio.layered.subject360_fuse import (
    Subject360FuseResult,
    _mask_gaussians,
    _to_ndc_gaussians,
    _trimmed_metric_median,
    _valid_gaussian_mask,
)

_MIN_DEPTH = 1e-4
_MIN_VALID_SPLATS = 16
_MIN_INIT_OPACITY = 0.05
_FRONT_OPACITY_FLOOR = 0.90
_BOTTOM_TOUCH_ROWS = 5
_BOTTOM_CROP_MARGIN_PX = 2.0


@dataclass(frozen=True)
class LhmppFuseInput:
    """Inputs for fusing MoGe-3 metric depth/photo front with posed LHM++.

    Attributes:
        fg_rgb: Edge-decontaminated ``(H, W, 3)`` uint8 RGB foreground image.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        clean_pts: Metric OpenCV ``(H, W, 3)`` MoGe-3 foreground points.
        focal_px: Camera focal length in pixels.
        lhmpp_pred: Raw posed LHM++ 3D Gaussian prediction.
        subject_budget: Maximum total splat budget allocated to the subject.
    """

    fg_rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    clean_pts: npt.NDArray[np.float32]
    focal_px: float
    lhmpp_pred: LhmppPrediction
    subject_budget: int


def srgb_to_linear(
    rgb: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Convert normalized sRGB values in ``[0, 1]`` to linear RGB.

    Args:
        rgb: Float array of sRGB colors. Values are clipped to ``[0, 1]``.

    Returns:
        Float32 array of linear RGB values in ``[0, 1]``.
    """
    clipped = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    linear = np.where(
        clipped <= 0.04045,
        clipped / 12.92,
        ((clipped + 0.055) / 1.055) ** 2.4,
    )
    return np.asarray(linear, dtype=np.float32)


def _filter_raw_lhmpp(
    pred: LhmppPrediction,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Filter non-finite, zero-scale, and near-transparent LHM++ dust."""
    xyz = np.asarray(pred.xyz, dtype=np.float32)
    scaling = np.asarray(pred.scaling, dtype=np.float32)
    quat = np.asarray(pred.rotation_wxyz, dtype=np.float32)
    rgb_srgb = np.asarray(pred.rgb_srgb, dtype=np.float32)
    opacity = np.asarray(pred.opacity, dtype=np.float32).reshape(-1)
    keep = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scaling).all(axis=1)
        & np.isfinite(quat).all(axis=1)
        & np.isfinite(rgb_srgb).all(axis=1)
        & np.isfinite(opacity)
        & (scaling > 0.0).all(axis=1)
        & (opacity >= _MIN_INIT_OPACITY)
    )
    if int(np.count_nonzero(keep)) < _MIN_VALID_SPLATS:
        raise ValueError(
            "Too few valid LHM++ Gaussians remain after filtering."
        )
    return xyz[keep], scaling[keep], quat[keep], rgb_srgb[keep], opacity[keep]


def _seed_lhmpp_metric_gaussians(
    pred: LhmppPrediction,
    clean_pts: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
) -> Gaussians3D:
    """Seed LHM++ Gaussians roughly at MoGe-3 metric bbox scale and center."""
    xyz, scaling, quat, rgb_srgb, opacity = _filter_raw_lhmpp(pred)
    fg_valid = (
        (alpha >= 0.5)
        & np.isfinite(clean_pts[..., 2])
        & (clean_pts[..., 2] > 0.1)
    )
    moge_pts = clean_pts[fg_valid]
    if len(moge_pts) == 0:
        raise ValueError("No valid MoGe-3 foreground points for LHM++ seeding.")

    m_lo = np.percentile(moge_pts, 2, axis=0)
    m_hi = np.percentile(moge_pts, 98, axis=0)
    p_lo = np.percentile(xyz, 2, axis=0)
    p_hi = np.percentile(xyz, 98, axis=0)
    init_s = float(m_hi[1] - m_lo[1]) / max(float(p_hi[1] - p_lo[1]), 1e-3)
    init_xyz = (xyz - 0.5 * (p_lo + p_hi)) * init_s + 0.5 * (m_lo + m_hi)
    init_sc = scaling * init_s
    linear_rgb = srgb_to_linear(rgb_srgb)

    return Gaussians3D(
        mean_vectors=torch.from_numpy(init_xyz.astype(np.float32)).unsqueeze(0),
        singular_values=torch.from_numpy(init_sc.astype(np.float32)).unsqueeze(
            0
        ),
        quaternions=torch.from_numpy(quat.astype(np.float32)).unsqueeze(0),
        colors=torch.from_numpy(linear_rgb).unsqueeze(0),
        opacities=torch.from_numpy(opacity.astype(np.float32)).unsqueeze(0),
    )


def trim_bottom_cropped_gaussians(
    gaussians: Gaussians3D,
    alpha: npt.NDArray[np.float32],
    focal_px: float,
) -> Gaussians3D:
    """Trim splats projecting below the frame bottom for cropped portraits.

    Leaves ``gaussians`` unchanged when the subject mask does not touch the
    bottom rows of the photo, or when trimming would leave too few splats.

    Args:
        gaussians: Silhouette-aligned ``Gaussians3D`` in metric OpenCV space.
        alpha: Soft foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        focal_px: Camera focal length in pixels.

    Returns:
        Trimmed or original ``Gaussians3D`` on the same device.
    """
    if alpha.shape[0] == 0 or not bool(
        np.any(alpha[-_BOTTOM_TOUCH_ROWS:, :] >= 0.5)
    ):
        return gaussians
    height = float(alpha.shape[0])
    pos = gaussians.mean_vectors[0]
    z = pos[:, 2].clamp(min=_MIN_DEPTH)
    v_proj = focal_px * pos[:, 1] / z + height * 0.5
    keep = v_proj <= height + _BOTTOM_CROP_MARGIN_PX
    if int(keep.sum().item()) < _MIN_VALID_SPLATS:
        return gaussians
    return _mask_gaussians(gaussians, keep)


def fuse_moge_and_lhmpp(inputs: LhmppFuseInput) -> Subject360FuseResult:
    """Align LHM++ to silhouette, retexture front from photo, convert to NDC.

    Uses silhouette alignment without MoGe-3 ray Z-warping so LHM++ keeps its
    natural anatomical 3D nose/chin/head profile while front-facing child
    splats inherit crisp photo texture with a ``0.90`` opacity floor.

    Args:
        inputs: Foreground RGB, matte, MoGe-3 points, focal, LHM++ output, and
            subject splat budget.

    Returns:
        ``Subject360FuseResult`` in NDC-scaled space with metric focus center.

    Raises:
        ValueError: If filtering leaves too few or zero valid Gaussians.
    """
    g_init = _seed_lhmpp_metric_gaussians(
        inputs.lhmpp_pred, inputs.clean_pts, inputs.alpha
    )
    g_aligned = align_gaussians_to_silhouette(
        g_init, inputs.clean_pts, inputs.alpha, inputs.focal_px
    )
    g_trimmed = trim_bottom_cropped_gaussians(
        g_aligned, inputs.alpha, inputs.focal_px
    )
    front_g, back_g = densify_and_retexture_front_gaussians(
        g_trimmed,
        inputs.fg_rgb,
        inputs.alpha,
        inputs.focal_px,
        inputs.subject_budget,
    )
    if front_g.mean_vectors.shape[1] > 0:
        front_g = front_g._replace(
            opacities=front_g.opacities.clamp(min=_FRONT_OPACITY_FLOOR)
        )
    subject_metric = merge_gaussians(front_g, back_g)
    valid = _valid_gaussian_mask(subject_metric)
    subject_metric = _mask_gaussians(subject_metric, valid)
    if subject_metric.mean_vectors.shape[1] == 0:
        raise ValueError("Fused LHM++ 360° subject contains zero valid splats.")

    height, width = inputs.fg_rgb.shape[:2]
    focus_pts = subject_metric.mean_vectors[0].detach().float().cpu().numpy()
    focus_center = _trimmed_metric_median(focus_pts)
    subject_ndc = _to_ndc_gaussians(
        subject_metric, width, height, inputs.focal_px
    )
    return Subject360FuseResult(
        subject_ndc=subject_ndc,
        focus_center=focus_center,
        moge_count=int(front_g.mean_vectors.shape[1]),
        sam3d_count=int(back_g.mean_vectors.shape[1]),
    )


__all__ = [
    "LhmppFuseInput",
    "fuse_moge_and_lhmpp",
    "srgb_to_linear",
    "trim_bottom_cropped_gaussians",
]
