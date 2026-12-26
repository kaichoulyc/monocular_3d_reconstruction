"""MoGe-2 / MoGe-3 geometry estimation, rim cleaning, and 3D Gaussian lifting."""

from __future__ import annotations

import gc
import math
import os
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
from scipy.ndimage import distance_transform_edt

from splat_studio.gaussians import (
    Gaussians3D,
    quaternions_from_rotation_matrices,
    rotation_matrices_from_quaternions,
)
from splat_studio.layered.moge3 import MoGe3InferOptions, MoGe3Model

MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"
MOGE3_MODEL_ID = "microsoft/moge-3-vitl"
_MIN_DEPTH = 1e-4
_MAX_OPACITY = 1.0 - 1e-4


@dataclass(frozen=True)
class ForegroundConfig:
    """Configuration for lifting image pixels into 3D Gaussians.

    Attributes:
        max_long_edge: Maximum image long edge before downsampling.
        alpha_threshold: Minimum alpha to emit a Gaussian.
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
        rgb: Input ``(H, W, 3)`` uint8 RGB image.
        alpha: Matte ``(H, W)`` in ``[0.0, 1.0]``.
        points_3d: Metric ``(H, W, 3)`` XYZ points.
        normals: Surface normals ``(H, W, 3)``.
        focal_px: Camera focal length in pixels.
        config: Optional lifting parameters.
        ndc_size: Optional reference ``(W, H)`` for extended padded grids.
    """

    rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    points_3d: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    focal_px: float
    config: ForegroundConfig = ForegroundConfig()
    ndc_size: tuple[float, float] | None = None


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

    nx, ny, nz = safe_n[:, 0], safe_n[:, 1], safe_n[:, 2]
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
    """Downsample inputs cleanly when long edge exceeds config limit."""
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
    return ForegroundLiftInput(
        rgb=rgb_ds,
        alpha=alpha_ds,
        points_3d=pts_ds,
        normals=nrm_ds,
        focal_px=inputs.focal_px * scale,
        config=inputs.config,
        ndc_size=(base_ndc[0] * scale, base_ndc[1] * scale),
    )


def _tangent_frames_and_stretch(
    pts: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    max_stretch: float,
) -> tuple[torch.Tensor, npt.NDArray[np.float32]]:
    """Build local tangent frames ``[t1, t2, n]`` and grazing stretch."""
    n = _normalize_vectors(normals)
    if max_stretch <= 1.0:
        quats_cam = torch.from_numpy(normals_to_quaternions(n))
        return rotation_matrices_from_quaternions(quats_cam), np.ones(
            len(n), dtype=np.float32
        )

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
    quats = quaternions_from_rotation_matrices(u_mat).to(torch.float32)
    return singular_values.to(torch.float32), quats


def lift_foreground_gaussians(inputs: ForegroundLiftInput) -> Gaussians3D:
    """Lift masked image pixels into NDC-scaled ``Gaussians3D``.

    Args:
        inputs: Bundled RGB, alpha, aligned 3D points, normals, focal, config.

    Returns:
        ``Gaussians3D`` in NDC-scaled coordinate space with batch dim 1.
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

    return Gaussians3D(
        mean_vectors=torch.from_numpy(mean_ndc).unsqueeze(0),
        singular_values=scales.unsqueeze(0),
        quaternions=quats.unsqueeze(0),
        colors=torch.from_numpy(colors_lin).unsqueeze(0),
        opacities=torch.from_numpy(opacities).unsqueeze(0),
    )


def resolve_moge_version(override: int | None = None) -> int:
    """Resolve active MoGe version (``2`` or ``3``) from env or override."""
    if override is not None:
        if override not in (2, 3):
            raise ValueError(
                f"SPLAT_MOGE_VERSION must be 2 or 3, got {override}"
            )
        return override
    raw = os.environ.get("SPLAT_MOGE_VERSION")
    if raw is None:
        return 3
    stripped = raw.strip()
    if stripped not in {"2", "3"}:
        raise ValueError(f"SPLAT_MOGE_VERSION must be 2 or 3, got {raw!r}")
    return int(stripped)


def resolve_moge_refine_steps(override: int | None = None) -> int:
    """Resolve MoGe-3 sparse refinement steps (``0..3``) from env/override."""
    if override is not None:
        if not 0 <= override <= 3:
            raise ValueError(
                f"SPLAT_MOGE_REFINE_STEPS must be 0..3, got {override}"
            )
        return override
    raw = os.environ.get("SPLAT_MOGE_REFINE_STEPS")
    if raw is None:
        return 3
    try:
        steps = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"SPLAT_MOGE_REFINE_STEPS must be an integer 0..3, got {raw!r}"
        ) from exc
    if not 0 <= steps <= 3:
        raise ValueError(f"SPLAT_MOGE_REFINE_STEPS must be 0..3, got {steps}")
    return steps


def _resolve_predicted_focal_px(
    focal_px: float | None,
    out: dict[str, torch.Tensor],
    height: int,
) -> float:
    """Return supplied focal_px or auto-recovered ``intrinsics[1, 1] * H``."""
    if focal_px is not None:
        if not math.isfinite(focal_px) or focal_px <= 0.0:
            raise ValueError(f"focal_px must be finite and > 0: {focal_px}")
        return float(focal_px)
    intrinsics = out.get("intrinsics")
    if intrinsics is None:
        raise ValueError("MoGe did not return intrinsics for auto-FOV.")
    mat = intrinsics.detach().float().cpu().numpy()
    recovered = float(mat[1, 1]) * float(height)
    if not math.isfinite(recovered) or recovered <= 0.0:
        raise ValueError(f"Invalid auto-recovered focal_px: {recovered}")
    return recovered


class ForegroundGeometryModel:
    """Lazy-loading MoGe-3 / MoGe-2 wrapper for metric points and normals."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        moge_version: int | None = None,
        refine_steps: int | None = None,
    ) -> None:
        """Initialize the model wrapper without loading weights."""
        if moge_version is None and model_id == MOGE_MODEL_ID:
            self._version = 2
        else:
            self._version = resolve_moge_version(moge_version)
        default_id = MOGE3_MODEL_ID if self._version == 3 else MOGE_MODEL_ID
        self._model_id = model_id or default_id
        self._refine_steps = resolve_moge_refine_steps(refine_steps)
        self._model: Any = None  # MoGeModel lacks stubs in strict mypy.

    def _ensure_loaded(self, device: torch.device) -> Any:
        if self._model is None:
            if self._version == 3:
                model: Any = MoGe3Model.from_pretrained(self._model_id)
            else:
                from moge.model.v2 import MoGeModel

                model = MoGeModel.from_pretrained(self._model_id)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def _infer_raw(
        self,
        model: Any,
        tensor: torch.Tensor,
        fov_x: float | None,
        use_fp16: bool,
        *,
        apply_mask: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self._version == 3:
            opts = MoGe3InferOptions(
                apply_mask=apply_mask,
                fov_x=fov_x,
                refine_steps=self._refine_steps,
                use_fp16=use_fp16,
            )
            return cast(dict[str, torch.Tensor], model.infer(tensor, opts))
        kwargs: dict[str, object] = {
            "apply_mask": apply_mask,
            "use_fp16": use_fp16,
        }
        if fov_x is not None:
            kwargs["fov_x"] = fov_x
        return cast(
            dict[str, torch.Tensor],
            model.infer(tensor, **kwargs),
        )

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Predict metric 3D points and surface normals from an RGB image."""
        fov_x = 2.0 * math.degrees(
            math.atan(rgb.shape[1] / (2.0 * max(focal_px, 1e-3)))
        )
        tensor = (
            torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
            .div(255.0)
            .to(device)
        )
        model = self._ensure_loaded(device)
        with torch.no_grad():
            out = self._infer_raw(model, tensor, fov_x, device.type == "cuda")
        points = out["points"].detach().float().cpu().numpy()
        normals = out["normal"].detach().float().cpu().numpy()
        return (
            np.asarray(points, dtype=np.float32),
            np.asarray(normals, dtype=np.float32),
        )

    def predict_point_cloud(
        self,
        rgb: npt.NDArray[np.uint8],
        focal_px: float | None,
        device: torch.device,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.bool_],
        float,
    ]:
        """Predict masked metric points, normals, valid mask, and focal px.

        When ``focal_px`` is ``None``, omits ``fov_x`` so MoGe auto-recovers
        intrinsics and derives ``resolved_focal_px`` from
        ``intrinsics[1, 1] * height``.
        """
        height, width = rgb.shape[:2]
        fov_x = (
            2.0 * math.degrees(math.atan(width / (2.0 * max(focal_px, 1e-3))))
            if focal_px is not None
            else None
        )
        tensor = (
            torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
            .div(255.0)
            .to(device)
        )
        model = self._ensure_loaded(device)
        with torch.no_grad():
            out = self._infer_raw(
                model,
                tensor,
                fov_x,
                device.type == "cuda",
                apply_mask=True,
            )
        points = np.asarray(
            out["points"].detach().float().cpu().numpy(), dtype=np.float32
        )
        normals = np.asarray(
            out["normal"].detach().float().cpu().numpy(), dtype=np.float32
        )
        mask = (
            np.asarray(out["mask"].detach().cpu().numpy(), dtype=bool)
            if "mask" in out
            else np.ones((height, width), dtype=bool)
        )
        resolved_focal = _resolve_predicted_focal_px(focal_px, out, height)
        return points, normals, mask, resolved_focal

    def unload(self) -> None:
        """Release the MoGe model from memory and clear CUDA cache."""
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
