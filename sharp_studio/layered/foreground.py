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
from scipy.ndimage import distance_transform_edt

from sharp_studio.model import model_sources

if TYPE_CHECKING:
    from sharp.utils.gaussians import Gaussians3D

MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"
_MIN_DEPTH = 1e-4
_SCALE_MIN = 0.5
_SCALE_MAX = 2.0
_MAX_OPACITY = 1.0 - 1e-4


@dataclass(frozen=True)
class ForegroundConfig:
    """Configuration for lifting foreground pixels into 3D Gaussians.

    Attributes:
        max_long_edge: Maximum image long edge before downsampling.
        alpha_threshold: Minimum foreground alpha to emit a Gaussian.
        radius_factor: Multiplier on half-pixel tangent-plane radius.
        normal_thickness: Ratio of normal-axis scale to tangent scale.
        max_grazing_stretch: Max anisotropic multiplier along grazing slopes.
        opacity_overlap: Overlap compensation exponent for soft alpha edges.
    """

    max_long_edge: int = 1536
    alpha_threshold: float = 0.02
    radius_factor: float = 1.1
    normal_thickness: float = 0.15
    max_grazing_stretch: float = 1.0
    opacity_overlap: float = 1.0


@dataclass(frozen=True)
class ForegroundLiftInput:
    """Input bundle for lifting foreground pixels into 3D Gaussians.

    Attributes:
        rgb: Foreground ``(H, W, 3)`` uint8 RGB image.
        alpha: Foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        points_3d: Aligned metric ``(H, W, 3)`` XYZ points.
        normals: Surface normals ``(H, W, 3)``.
        focal_px: Camera focal length in pixels.
        config: Optional lifting parameters.
    """

    rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    points_3d: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    focal_px: float
    config: ForegroundConfig = ForegroundConfig()
    ndc_size: tuple[float, float] | None = None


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


def _compute_depth_scale(
    fg_z: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    bg_depth_map: npt.NDArray[np.float32],
) -> float:
    """Compute clamped 25th-percentile depth ratio on foreground boundary."""
    height, width = alpha.shape[:2]
    fg_core = alpha > 0.5
    if not np.any(fg_core):
        fg_core = alpha > 0.02
    ring = _boundary_ring_mask(fg_core, height, width)
    ring_valid = (
        ring
        & np.isfinite(bg_depth_map)
        & (bg_depth_map > _MIN_DEPTH)
        & np.isfinite(fg_z)
        & (fg_z > _MIN_DEPTH)
    )
    if not np.any(ring_valid):
        return 1.0
    ratios = bg_depth_map[ring_valid] / fg_z[ring_valid]
    raw_scale = float(np.percentile(ratios, 25))
    return max(_SCALE_MIN, min(_SCALE_MAX, raw_scale))


def _reliable_interior_mask(
    z: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
) -> npt.NDArray[np.bool_]:
    """Return eroded, outlier-free solid interior foreground mask."""
    solid = (alpha >= 0.85) & np.isfinite(z) & (z > _MIN_DEPTH)
    if not np.any(solid):
        return solid
    height, width = alpha.shape[:2]
    radius = max(1, min(4, round(max(height, width) * 0.002)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    eroded = cv2.erode(solid.astype(np.uint8), kernel, iterations=1) > 0
    if not np.any(eroded):
        eroded = solid
    vals = z[eroded]
    med_z = float(np.median(vals))
    iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    tol = max(0.35 * med_z, 3.0 * max(iqr, 0.05 * med_z))
    reliable = eroded & (np.abs(z - med_z) <= tol)
    return reliable if np.any(reliable) else eroded


def clean_foreground_edge_depth(
    points_3d: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Snap flying rim/edge depths to the nearest reliable interior FG pixel."""
    pts = np.asarray(points_3d, dtype=np.float32).copy()
    nrm = np.asarray(normals, dtype=np.float32).copy()
    z = pts[..., 2]
    reliable = _reliable_interior_mask(z, alpha)
    if not np.any(reliable):
        return pts, nrm

    fg_rim = (alpha >= 0.02) & (~reliable)
    if not np.any(fg_rim):
        return pts, nrm

    _, idx = distance_transform_edt(~reliable, return_indices=True)
    ny = idx[0, fg_rim]
    nx = idx[1, fg_rim]
    target_z = z[ny, nx]
    src_z = z[fg_rim]
    valid_src = np.isfinite(src_z) & (src_z > _MIN_DEPTH)
    scale = np.where(valid_src, target_z / np.maximum(src_z, _MIN_DEPTH), 1.0)
    pts[fg_rim] = np.where(
        valid_src[..., None], pts[fg_rim] * scale[..., None], pts[ny, nx]
    )
    nrm[fg_rim] = nrm[ny, nx]
    return pts, nrm


def align_foreground_depth(
    fg_points: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    bg_depth_map: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Align MoGe-2 foreground 3D points rigidly to the background depth scale.

    Uses the 25th-percentile depth ratio on a boundary ring around the
    foreground, clamped to ``[0.5, 2.0]`` to guard against distant sky
    pixels. Scales all points uniformly so hallucinated inpainted background
    depth inside the silhouette cannot warp or tear the subject.

    Args:
        fg_points: Metric ``(H, W, 3)`` XYZ points from MoGe-2.
        alpha: Foreground matte ``(H, W)`` in ``[0.0, 1.0]``.
        bg_depth_map: Background Z depth map ``(H, W)`` in meters.

    Returns:
        Aligned ``(H, W, 3)`` float32 point map.
    """
    scale = _compute_depth_scale(fg_points[..., 2], alpha, bg_depth_map)
    return (np.asarray(fg_points, dtype=np.float32) * scale).astype(np.float32)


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
    blend = np.where(edge_mask, np.clip(alpha / 0.95, 0.0, 1.0), 0.0).astype(
        np.float32
    )
    out = rgb_f * (1.0 - blend[..., None]) + fg_est * blend[..., None]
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


def _normalize_vectors(
    normals: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Normalize a 3-vector field, falling back to +Z for zero norms."""
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.where(
        norm > 1e-6, normals / np.maximum(norm, 1e-6), fallback
    ).astype(np.float32)


def _pinhole_points_from_depth(
    z_ds: npt.NDArray[np.float32],
    orig_hw: tuple[int, int],
    focal_px: float,
) -> npt.NDArray[np.float32]:
    """Reconstruct uniform pinhole XYZ coordinates from downsampled depth."""
    orig_h, orig_w = orig_hw
    h_ds, w_ds = z_ds.shape[:2]
    denom = max(focal_px, 1e-3)
    x_px = (np.arange(w_ds, dtype=np.float32) + 0.5) * (orig_w / w_ds)
    y_px = (np.arange(h_ds, dtype=np.float32) + 0.5) * (orig_h / h_ds)
    x_ray = (x_px - orig_w * 0.5) / denom
    y_ray = (y_px - orig_h * 0.5) / denom
    return np.stack(
        [z_ds * x_ray[None, :], z_ds * y_ray[:, None], z_ds], axis=-1
    ).astype(np.float32)


def _downsample_inputs(inputs: ForegroundLiftInput) -> ForegroundLiftInput:
    """Downsample foreground inputs if their long edge exceeds limit."""
    height, width = inputs.rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= inputs.config.max_long_edge:
        return inputs

    scale = inputs.config.max_long_edge / float(long_edge)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    rgb_ds = np.asarray(
        cv2.resize(inputs.rgb, size, interpolation=cv2.INTER_AREA),
        dtype=np.uint8,
    )
    alpha_ds = np.asarray(
        cv2.resize(inputs.alpha, size, interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )
    z_ds = np.asarray(
        cv2.resize(
            inputs.points_3d[..., 2], size, interpolation=cv2.INTER_NEAREST
        ),
        dtype=np.float32,
    )
    pts_ds = _pinhole_points_from_depth(z_ds, (height, width), inputs.focal_px)
    nrm_ds = _normalize_vectors(
        np.asarray(
            cv2.resize(inputs.normals, size, interpolation=cv2.INTER_AREA),
            dtype=np.float32,
        )
    )
    base_ndc = (
        inputs.ndc_size
        if inputs.ndc_size is not None
        else (float(width), float(height))
    )
    ndc_ds = (base_ndc[0] * scale, base_ndc[1] * scale)
    return ForegroundLiftInput(
        rgb=rgb_ds,
        alpha=alpha_ds,
        points_3d=pts_ds,
        normals=nrm_ds,
        focal_px=inputs.focal_px * scale,
        config=inputs.config,
        ndc_size=ndc_ds,
    )


def _tangent_frames_and_stretch(
    pts: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    max_stretch: float,
) -> tuple[torch.Tensor, npt.NDArray[np.float32]]:
    """Build local tangent frames ``[t1, t2, n]`` and grazing stretch."""
    n = _normalize_vectors(normals)
    if max_stretch <= 1.0:
        with model_sources():
            from sharp.utils import linalg

        quats_cam = torch.from_numpy(normals_to_quaternions(n))
        rot_cam = linalg.rotation_matrices_from_quaternions(quats_cam)
        return rot_cam, np.ones(len(n), dtype=np.float32)

    v = pts / np.maximum(np.linalg.norm(pts, axis=-1, keepdims=True), 1e-6)
    ndotv = np.sum(n * v, axis=-1, keepdims=True)
    cos_angle = np.abs(ndotv[:, 0])
    stretch = np.asarray(
        np.minimum(max_stretch, 1.0 / np.maximum(cos_angle, 1e-3)),
        dtype=np.float32,
    )

    u = v - ndotv * n
    u_norm = np.linalg.norm(u, axis=-1, keepdims=True)
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ref = np.where(np.abs(n[:, :1]) < 0.9, ref_x, ref_y)
    t1_fb = _normalize_vectors(np.cross(ref, n).astype(np.float32))
    t1 = np.where(u_norm > 1e-4, u / np.maximum(u_norm, 1e-4), t1_fb).astype(
        np.float32
    )
    t2 = _normalize_vectors(np.cross(n, t1).astype(np.float32))
    rot_np = np.stack([t1, t2, n], axis=-1).astype(np.float32)
    return torch.from_numpy(rot_np), stretch


def _ndc_scales_and_quats(
    pts: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    dims: tuple[float, float, float],
    cfg: ForegroundConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform metric disk covariance S @ R_cam @ diag(r) into NDC SVD."""
    focal_w, width, height = dims
    z = pts[:, 2]
    r_xy = (z / (2.0 * max(focal_w, 1e-3))) * cfg.radius_factor
    r_z = r_xy * cfg.normal_thickness
    rot_cam, stretch = _tangent_frames_and_stretch(
        pts, normals, cfg.max_grazing_stretch
    )

    with model_sources():
        from sharp.utils import linalg

    radii = torch.from_numpy(
        np.stack([r_xy * stretch, r_xy, r_z], axis=-1).astype(np.float32)
    )
    s_vec = torch.tensor(
        [2.0 * focal_w / width, 2.0 * focal_w / height, 1.0],
        dtype=torch.float32,
    )
    transform = s_vec.view(1, 3, 1) * (rot_cam * radii.unsqueeze(1))
    u_mat, singular_values, _ = torch.linalg.svd(transform.to(torch.float64))
    neg_det = torch.linalg.det(u_mat) < 0
    if torch.any(neg_det):
        u_mat[neg_det, :, -1] *= -1
    quats = linalg.quaternions_from_rotation_matrices(u_mat).to(torch.float32)
    return singular_values.to(torch.float32), quats


def lift_foreground_gaussians(inputs: ForegroundLiftInput) -> Gaussians3D:
    """Lift foreground pixels into ML-SHARP NDC-scaled ``Gaussians3D``.

    Args:
        inputs: Bundled RGB, alpha, aligned 3D points, normals, focal, config.

    Returns:
        ``Gaussians3D`` in ML-SHARP NDC-scaled coordinate space with batch
        dimension 1.
    """
    work = _downsample_inputs(inputs)
    cfg = work.config
    height, width = work.rgb.shape[:2]
    ndc_w, ndc_h = (
        work.ndc_size
        if work.ndc_size is not None
        else (float(width), float(height))
    )
    valid = (
        (work.alpha >= cfg.alpha_threshold)
        & np.isfinite(work.points_3d).all(axis=-1)
        & (work.points_3d[..., 2] > _MIN_DEPTH)
        & np.isfinite(work.normals).all(axis=-1)
    )

    pts = work.points_3d[valid]
    z = pts[:, 2]
    mean_ndc = np.stack(
        [
            pts[:, 0] * (2.0 * work.focal_px) / ndc_w,
            pts[:, 1] * (2.0 * work.focal_px) / ndc_h,
            z,
        ],
        axis=-1,
    ).astype(np.float32)
    scales, quats = _ndc_scales_and_quats(
        pts, work.normals[valid], (work.focal_px, ndc_w, ndc_h), cfg
    )
    colors_lin = _srgb_to_linear(work.rgb[valid].astype(np.float32) / 255.0)
    clamped_alpha = np.clip(work.alpha[valid], 0.0, _MAX_OPACITY)
    if cfg.opacity_overlap > 1.0:
        opacities = (
            1.0 - np.power(1.0 - clamped_alpha, 1.0 / cfg.opacity_overlap)
        ).astype(np.float32)
    else:
        opacities = clamped_alpha.astype(np.float32)

    with model_sources():
        from sharp.utils.gaussians import Gaussians3D

    return Gaussians3D(
        mean_vectors=torch.from_numpy(mean_ndc).unsqueeze(0),
        singular_values=scales.unsqueeze(0),
        quaternions=quats.unsqueeze(0),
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
                model.infer(
                    tensor,
                    fov_x=fov_x,
                    apply_mask=False,
                    use_fp16=(device.type == "cuda"),
                ),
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
