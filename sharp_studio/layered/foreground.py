"""MoGe-2 foreground geometry estimation, depth alignment, and 3DGS lifting."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch

from sharp_studio.model import model_sources

if TYPE_CHECKING:
    from sharp.utils.gaussians import Gaussians3D

MOGE_MODEL_ID = "Ruicheng/moge-2-vitl-normal"
_MIN_DEPTH = 1e-4
_SCALE_MIN = 0.5
_SCALE_MAX = 2.0
_IN_FRONT_MARGIN = 0.995


@dataclass(frozen=True)
class ForegroundConfig:
    """Configuration for lifting foreground pixels into 3D Gaussians.

    Attributes:
        max_long_edge: Maximum image long edge before downsampling.
        alpha_threshold: Minimum foreground alpha to emit a Gaussian.
        radius_factor: Multiplier on half-pixel tangent-plane radius.
        normal_thickness: Ratio of normal-axis scale to tangent scale.
    """

    max_long_edge: int = 1536
    alpha_threshold: float = 0.02
    radius_factor: float = 1.1
    normal_thickness: float = 0.15


def _boundary_ring_mask(
    fg_mask: npt.NDArray[np.bool_],
    height: int,
    width: int,
) -> npt.NDArray[np.bool_]:
    """Return a boolean ring mask immediately outside the foreground."""
    radius = max(3, round(max(height, width) * 0.02))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(fg_mask.astype(np.uint8), kernel, iterations=1).astype(
        bool
    )
    return dilated & (~fg_mask)


def align_foreground_depth(
    fg_points: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    bg_depth_map: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Align MoGe-2 foreground 3D points to the background depth scale.

    Uses the 25th-percentile depth ratio on a boundary ring around the
    foreground, clamped to ``[0.5, 2.0]`` to guard against distant sky
    pixels, and pulls any foreground pixel sitting behind ``bg_depth_map``
    in front while preserving its ray direction.

    Args:
        fg_points: Metric ``(H, W, 3)`` XYZ points from MoGe-2.
        alpha: Foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        bg_depth_map: Background Z depth map ``(H, W)`` in meters.

    Returns:
        Aligned ``(H, W, 3)`` float32 point map.
    """
    height, width = alpha.shape[:2]
    fg_core = alpha > 0.5
    if not np.any(fg_core):
        fg_core = alpha > 0.02

    fg_z = fg_points[..., 2]
    ring = _boundary_ring_mask(fg_core, height, width)
    ring_valid = (
        ring
        & np.isfinite(bg_depth_map)
        & (bg_depth_map > _MIN_DEPTH)
        & np.isfinite(fg_z)
        & (fg_z > _MIN_DEPTH)
    )

    scale = 1.0
    if np.any(ring_valid):
        ratios = bg_depth_map[ring_valid] / fg_z[ring_valid]
        raw_scale = float(np.percentile(ratios, 25))
        scale = max(_SCALE_MIN, min(_SCALE_MAX, raw_scale))

    aligned = np.asarray(fg_points, dtype=np.float32).copy() * scale
    fg_mask = (
        (alpha > 0.02)
        & np.isfinite(bg_depth_map)
        & (bg_depth_map > _MIN_DEPTH)
        & np.isfinite(aligned[..., 2])
        & (aligned[..., 2] > _MIN_DEPTH)
    )
    max_z = np.maximum(bg_depth_map * _IN_FRONT_MARGIN, _MIN_DEPTH)
    needs_clamp = fg_mask & (aligned[..., 2] > max_z)
    if np.any(needs_clamp):
        ratio = np.ones((height, width), dtype=np.float32)
        ratio[needs_clamp] = max_z[needs_clamp] / aligned[needs_clamp, 2]
        aligned *= ratio[..., None]

    return aligned.astype(np.float32)


def decontaminate_edge_colors(
    rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
) -> npt.NDArray[np.uint8]:
    """Reduce background color bleed at semi-transparent foreground edges.

    Args:
        rgb: Input ``(H, W, 3)`` uint8 RGB image.
        alpha: Foreground matte ``(H, W)`` in ``[0.0, 1.0]``.

    Returns:
        Edge-decontaminated ``(H, W, 3)`` uint8 RGB image.
    """
    rgb_f = rgb.astype(np.float32)
    solid = (alpha >= 0.95).astype(np.float32)
    blurred_solid = np.asarray(
        cv2.GaussianBlur(solid, (11, 11), sigmaX=3.0),
        dtype=np.float32,
    )
    blurred_rgb = np.asarray(
        cv2.GaussianBlur(rgb_f * solid[..., None], (11, 11), sigmaX=3.0),
        dtype=np.float32,
    )

    valid_est = blurred_solid > _MIN_DEPTH
    fg_est = np.where(
        valid_est[..., None],
        blurred_rgb / np.maximum(blurred_solid[..., None], _MIN_DEPTH),
        rgb_f,
    )
    edge_mask = (alpha < 0.95) & valid_est
    out = np.where(edge_mask[..., None], fg_est, rgb_f)
    return np.asarray(np.clip(out, 0.0, 255.0).round(), dtype=np.uint8)


def normals_to_quaternions(
    normals: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Convert surface normals to ``(w, x, y, z)`` unit quaternions.

    Each returned quaternion rotates ``+Z = (0, 0, 1)`` onto the input
    unit normal.

    Args:
        normals: Array of shape ``(N, 3)`` representing surface normals.

    Returns:
        Unit quaternions of shape ``(N, 4)`` in ``(w, x, y, z)`` order.
    """
    n = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    norms = np.linalg.norm(n, axis=-1, keepdims=True)
    safe_n = np.where(
        norms > 1e-6, n / np.maximum(norms, 1e-6), [0.0, 0.0, 1.0]
    )

    nx = safe_n[:, 0]
    ny = safe_n[:, 1]
    nz = safe_n[:, 2]

    w = 1.0 + nz
    x = -ny
    y = nx
    z = np.zeros_like(nz)

    opposite = w < 1e-6
    w = np.where(opposite, 0.0, w)
    x = np.where(opposite, 1.0, x)
    y = np.where(opposite, 0.0, y)

    quats = np.stack([w, x, y, z], axis=-1).astype(np.float32)
    q_norms = np.linalg.norm(quats, axis=-1, keepdims=True)
    return (quats / np.maximum(q_norms, 1e-6)).astype(np.float32)


def _srgb_to_linear(srgb: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Convert sRGB colors in ``[0, 1]`` to linear RGB."""
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def _downsample_inputs(
    rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
    points_3d: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    focal_px: float,
    max_long_edge: int,
) -> tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
]:
    """Downsample foreground inputs if their long edge exceeds limit."""
    height, width = rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_long_edge:
        return rgb, alpha, points_3d, normals, focal_px

    scale = max_long_edge / float(long_edge)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    rgb_ds = np.asarray(
        cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.uint8,
    )
    alpha_ds = np.asarray(
        cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )
    pts_ds = np.asarray(
        cv2.resize(points_3d, (new_w, new_h), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    nrm_ds = np.asarray(
        cv2.resize(normals, (new_w, new_h), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    nrm_norm = np.linalg.norm(nrm_ds, axis=-1, keepdims=True)
    nrm_ds = np.where(
        nrm_norm > 1e-6,
        nrm_ds / np.maximum(nrm_norm, 1e-6),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ).astype(np.float32)
    return rgb_ds, alpha_ds, pts_ds, nrm_ds, focal_px * scale


def lift_foreground_gaussians(
    rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
    points_3d: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    focal_px: float,
    config: ForegroundConfig | None = None,
) -> Gaussians3D:
    """Lift foreground pixels into ML-SHARP NDC-scaled ``Gaussians3D``.

    Args:
        rgb: Foreground ``(H, W, 3)`` uint8 RGB image.
        alpha: Foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        points_3d: Aligned metric ``(H, W, 3)`` XYZ points.
        normals: Surface normals ``(H, W, 3)``.
        focal_px: Camera focal length in pixels.
        config: Optional lifting parameters.

    Returns:
        ``Gaussians3D`` in ML-SHARP NDC-scaled coordinate space with batch
        dimension 1.
    """
    cfg = config or ForegroundConfig()
    rgb_w, alpha_w, pts_w, nrm_w, focal_w = _downsample_inputs(
        rgb, alpha, points_3d, normals, focal_px, cfg.max_long_edge
    )
    height, width = rgb_w.shape[:2]
    valid = (
        (alpha_w >= cfg.alpha_threshold)
        & np.isfinite(pts_w).all(axis=-1)
        & (pts_w[..., 2] > _MIN_DEPTH)
        & np.isfinite(nrm_w).all(axis=-1)
    )

    pts = pts_w[valid]
    z = pts[:, 2]
    mean_ndc = np.stack(
        [
            pts[:, 0] * (2.0 * focal_w) / (z * width),
            pts[:, 1] * (2.0 * focal_w) / (z * height),
            z,
        ],
        axis=-1,
    ).astype(np.float32)

    sx = (z / float(width)) * cfg.radius_factor
    sy = (z / float(height)) * cfg.radius_factor
    sz = (
        (z / (2.0 * max(focal_w, 1e-3)))
        * cfg.radius_factor
        * cfg.normal_thickness
    )
    scales = np.stack([sx, sy, sz], axis=-1).astype(np.float32)

    quats = normals_to_quaternions(nrm_w[valid])
    colors_lin = _srgb_to_linear(rgb_w[valid].astype(np.float32) / 255.0)
    opacities = np.clip(alpha_w[valid], 0.0, 1.0).astype(np.float32)

    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

    return Gaussians3D(
        mean_vectors=torch.from_numpy(mean_ndc).unsqueeze(0),
        singular_values=torch.from_numpy(scales).unsqueeze(0),
        quaternions=torch.from_numpy(quats).unsqueeze(0),
        colors=torch.from_numpy(colors_lin).unsqueeze(0),
        opacities=torch.from_numpy(opacities).unsqueeze(0),
    )


class ForegroundGeometryModel:
    """Lazy-loading MoGe-2 wrapper for metric 3D points and surface normals."""

    def __init__(self, model_id: str = MOGE_MODEL_ID) -> None:
        """Initialize the model wrapper without loading weights."""
        self._model_id = model_id
        self._model: Any = None  # MoGeModel lacks stubs in strict mypy.

    def _ensure_loaded(self, device: torch.device) -> Any:
        if self._model is None:
            from moge.model.v2 import MoGeModel

            model = MoGeModel.from_pretrained(self._model_id)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Predict metric 3D points and surface normals from an RGB image.

        Args:
            rgb: Input ``(H, W, 3)`` uint8 RGB image.
            focal_px: Camera focal length in pixels.
            device: Target PyTorch device.

        Returns:
            Tuple of ``(points_3d, normals)`` float32 arrays of shape
            ``(H, W, 3)``.
        """
        width = rgb.shape[1]
        fov_x = 2.0 * math.degrees(
            math.atan(width / (2.0 * max(focal_px, 1e-3)))
        )
        tensor = (
            torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
            .div(255.0)
            .to(device)
        )
        model = self._ensure_loaded(device)
        with torch.no_grad():
            out = cast(
                dict[str, torch.Tensor],
                model.infer(tensor, fov_x=fov_x, apply_mask=False),
            )
        points = out["points"].detach().float().cpu().numpy()
        normals = out["normal"].detach().float().cpu().numpy()
        return (
            np.asarray(points, dtype=np.float32),
            np.asarray(normals, dtype=np.float32),
        )

    def unload(self) -> None:
        """Release the MoGe-2 model from memory and clear CUDA cache."""
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
