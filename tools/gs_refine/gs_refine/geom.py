"""Stage 1 geometry: MoGe-2 metric depth/normals, LaMa outpainting & layered."""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from gs_refine.config import (
    DEFAULT_LAMA_CHECKPOINT,
    GeometryData,
    PreparedImage,
    RefineConfig,
)
from gs_refine.moge3 import MoGe3InferOptions, MoGe3Model

logger = logging.getLogger(__name__)

MOGE3_MODEL_ID = "microsoft/moge-3-vitl"
MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"
BIREFNET_MODEL_ID = "ZhengPeng7/BiRefNet"
_BIREFNET_INPUT_SIZE = 1024
_MAX_INPAINT_DIM = 1536
_MIN_DEPTH = 1e-4
_BORDER_PAD_SAFETY = 1.15
_MAX_PAD_RATIO = 0.35
_MAX_TILT_DEG = 85.0
_MAX_POISSON_EDGE = 256
_POISSON_GUIDANCE_WEIGHT = 0.5
_SCALE_MIN = 0.25
_SCALE_MAX = 4.0
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DTypeT = TypeVar("_DTypeT", np.uint8, np.float32)


@dataclass(frozen=True)
class _LayeredBundle:
    """Internal parameter bundle for two-pass layered background stitching."""

    prepared: PreparedImage
    bg_rgb_ext: NDArray[np.uint8]
    bg_pts: NDArray[np.float32]
    fg_pts: NDArray[np.float32]
    fg_nrm: NDArray[np.float32]
    matte: NDArray[np.uint8]
    hole_mask: NDArray[np.uint8]
    pad: int


def _release_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pad_to_multiple(  # noqa: UP047
    image: NDArray[_DTypeT],
    multiple: int = 8,
) -> tuple[NDArray[_DTypeT], tuple[int, int]]:
    height, width = image.shape[:2]
    pad_h = (multiple - (height % multiple)) % multiple
    pad_w = (multiple - (width % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (height, width)
    border = (
        cv2.BORDER_REFLECT_101
        if pad_h < height and pad_w < width
        else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, border)
    return cast(NDArray[_DTypeT], padded), (height, width)


def _unpad_image(  # noqa: UP047
    image: NDArray[_DTypeT],
    orig_hw: tuple[int, int],
) -> NDArray[_DTypeT]:
    return image[: orig_hw[0], : orig_hw[1]]


def _resize_for_inpaint(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    height, width = rgb.shape[:2]
    max_dim = max(height, width)
    if max_dim <= _MAX_INPAINT_DIM:
        return rgb, mask
    scale = _MAX_INPAINT_DIM / float(max_dim)
    work_w = max(1, round(width * scale))
    work_h = max(1, round(height * scale))
    work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    work_mask = cv2.resize(
        mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST
    )
    return (
        np.asarray(work_rgb, dtype=np.uint8),
        np.asarray(work_mask, dtype=np.uint8),
    )


def _to_lama_tensors(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rgb_f = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    mask_f = (mask > 0).astype(np.float32)[None, :, :]
    img_t = torch.from_numpy(rgb_f).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask_f).unsqueeze(0).to(device)
    return img_t, mask_t


def _prepare_birefnet_input(
    rgb: NDArray[np.uint8],
    size: int,
    device: torch.device,
) -> torch.Tensor:
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    return (
        torch.from_numpy(chw)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )


class MogeGeometryModel:
    """Lazy-loading MoGe-3 / MoGe-2 wrapper for metric 3D points & normals."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        moge_version: int | None = None,
        refine_steps: int = 3,
    ) -> None:
        """Initialize the MoGe wrapper without loading weights."""
        if moge_version is None and model_id == MOGE_MODEL_ID:
            self._version = 2
        else:
            self._version = 3 if moge_version is None else int(moge_version)
        if self._version not in (2, 3):
            raise ValueError(
                f"moge_version must be 2 or 3, got {self._version}."
            )
        if not 0 <= refine_steps <= 3:
            raise ValueError(
                f"moge_refine_steps must be in 0..3, got {refine_steps}."
            )
        default_id = MOGE3_MODEL_ID if self._version == 3 else MOGE_MODEL_ID
        self._model_id = model_id or default_id
        self._refine_steps = int(refine_steps)
        self._model: Any = None  # MoGeModel lacks type stubs in strict mypy.

    def _ensure_loaded(
        self,
        device: torch.device,
    ) -> Any:  # MoGeModel lacks type stubs in strict mypy.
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
        fov_x: float,
        use_fp16: bool,
    ) -> dict[str, torch.Tensor]:
        if self._version == 3:
            opts = MoGe3InferOptions(
                apply_mask=False,
                fov_x=fov_x,
                refine_steps=self._refine_steps,
                use_fp16=use_fp16,
            )
            return cast(dict[str, torch.Tensor], model.infer(tensor, opts))
        return cast(
            dict[str, torch.Tensor],
            model.infer(
                tensor,
                fov_x=fov_x,
                apply_mask=False,
                use_fp16=use_fp16,
            ),
        )

    def predict_with_mask(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        """Predict metric 3D points, normals, and MoGe valid-geometry mask."""
        width = rgb.shape[1]
        fov_x = 2.0 * math.degrees(
            math.atan(width / (2.0 * max(focal_px, 1e-3)))
        )
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
        tensor = torch.from_numpy(chw).div(255.0).to(device)
        model = self._ensure_loaded(device)
        with torch.no_grad():
            out = self._infer_raw(model, tensor, fov_x, device.type == "cuda")
        points = np.asarray(
            out["points"].detach().float().cpu().numpy(), dtype=np.float32
        )
        if "normal" in out:
            normals = np.asarray(
                out["normal"].detach().float().cpu().numpy(), dtype=np.float32
            )
        else:
            normals = _normals_from_points(points, z_sign=-1.0)
        if "mask" in out:
            raw_mask = out["mask"].detach().cpu().numpy()
            valid_mask = np.asarray(raw_mask > 0.5, dtype=bool)
        else:
            valid_mask = np.ones(points.shape[:2], dtype=bool)
        return points, normals, valid_mask

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Predict metric 3D points and unit surface normals."""
        points, normals, _ = self.predict_with_mask(rgb, focal_px, device)
        return points, normals

    def unload(self) -> None:
        """Release the MoGe model from memory and clear CUDA cache."""
        self._model = None
        _release_cuda_cache()


class LamaOutpainter:
    """Lazy-loading TorchScript LaMa wrapper for border & hole inpainting."""

    def __init__(self, checkpoint: Path = DEFAULT_LAMA_CHECKPOINT) -> None:
        """Initialize the LaMa outpainter without loading checkpoint weights."""
        self._checkpoint = checkpoint
        self._model: torch.jit.ScriptModule | None = None

    def _ensure_loaded(self, device: torch.device) -> torch.jit.ScriptModule:
        if self._model is None:
            if not self._checkpoint.is_file():
                raise FileNotFoundError(
                    f"LaMa checkpoint not found: {self._checkpoint}"
                )
            loaded = torch.jit.load(  # type: ignore[no-untyped-call]
                str(self._checkpoint), map_location="cpu"
            )
            model = cast(torch.jit.ScriptModule, loaded)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def _run_model(
        self,
        work_rgb: NDArray[np.uint8],
        work_mask: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        padded_rgb, orig_hw = _pad_to_multiple(work_rgb, multiple=8)
        padded_mask, _ = _pad_to_multiple(work_mask, multiple=8)
        img_t, mask_t = _to_lama_tensors(padded_rgb, padded_mask, device)
        model = self._ensure_loaded(device)
        with torch.no_grad():
            pred = cast(torch.Tensor, model(img_t, mask_t))
            out_hwc = pred.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        unpadded = _unpad_image(np.asarray(out_hwc, dtype=np.float32), orig_hw)
        scaled = np.clip(unpadded * 255.0, 0.0, 255.0).round()
        return np.asarray(scaled, dtype=np.uint8)

    def inpaint(
        self,
        rgb: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        """Inpaint masked pixels while preserving all unmasked source pixels."""
        if not np.any(mask > 0):
            return rgb.copy()
        height, width = rgb.shape[:2]
        work_rgb, work_mask = _resize_for_inpaint(rgb, mask)
        inpainted = self._run_model(work_rgb, work_mask, device)
        if inpainted.shape[:2] != (height, width):
            inpainted = np.asarray(
                cv2.resize(
                    inpainted, (width, height), interpolation=cv2.INTER_LINEAR
                ),
                dtype=np.uint8,
            )
        result = rgb.copy()
        mask_bool = mask > 0
        result[mask_bool] = inpainted[mask_bool]
        return result

    def unload(self) -> None:
        """Release the LaMa TorchScript module and clear CUDA cache."""
        self._model = None
        _release_cuda_cache()


class SubjectMattingModel:
    """Lazy-loading BiRefNet wrapper for ``--layered`` subject matting."""

    def __init__(self, model_id: str = BIREFNET_MODEL_ID) -> None:
        """Initialize the BiRefNet matting wrapper without loading weights."""
        self._model_id = model_id
        self._model: torch.nn.Module | None = None

    def _ensure_loaded(self, device: torch.device) -> torch.nn.Module:
        if self._model is None:
            from transformers import AutoModelForImageSegmentation

            loaded = AutoModelForImageSegmentation.from_pretrained(
                self._model_id, trust_remote_code=True
            )
            model = cast(torch.nn.Module, loaded)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def predict(
        self,
        rgb: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        """Predict an 8-bit foreground matte for an RGB image."""
        height, width = rgb.shape[:2]
        model = self._ensure_loaded(device)
        tensor = _prepare_birefnet_input(rgb, _BIREFNET_INPUT_SIZE, device)
        with torch.no_grad():
            outputs = model(tensor)
            raw = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
            logits = cast(torch.Tensor, raw)
            prob = np.asarray(
                torch.sigmoid(logits).squeeze().detach().float().cpu().numpy(),
                dtype=np.float32,
            )
        resized = np.asarray(
            cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        return np.asarray(
            np.clip(resized * 255.0, 0.0, 255.0).round(), dtype=np.uint8
        )

    def unload(self) -> None:
        """Release the BiRefNet model and clear CUDA cache."""
        self._model = None
        _release_cuda_cache()


def compute_border_pad(
    width: int,
    height: int,
    focal_px: float,
    max_tilt_deg: float,
) -> int:
    """Compute symmetric border padding sized for novel-view camera tilt.

    Args:
        width: Input image width in pixels.
        height: Input image height in pixels.
        focal_px: Camera focal length in pixels.
        max_tilt_deg: Maximum orbit tilt angle in degrees.

    Returns:
        Symmetric border padding in pixels, capped at ``0.35 * min(w, h)``.
    """
    short_edge = min(width, height)
    invalid_scalar = (
        not math.isfinite(focal_px)
        or not math.isfinite(max_tilt_deg)
        or focal_px <= 0.0
        or max_tilt_deg <= 0.0
    )
    if short_edge <= 0 or invalid_scalar:
        return 0
    tilt_deg = min(max_tilt_deg, _MAX_TILT_DEG)
    tan_tilt = math.tan(math.radians(tilt_deg))
    raw_pad = math.ceil(focal_px * tan_tilt * _BORDER_PAD_SAFETY)
    max_pad = max(1, round(_MAX_PAD_RATIO * short_edge))
    return max(0, min(raw_pad, max_pad))


def _sanitize_depth(
    points_3d: NDArray[np.float32],
    valid_pts: NDArray[np.bool_],
) -> NDArray[np.float32]:
    z = np.asarray(points_3d[..., 2], dtype=np.float32)
    if np.all(valid_pts):
        return np.maximum(z, _MIN_DEPTH).astype(np.float32)
    if not np.any(valid_pts):
        return np.full(z.shape, 2.0, dtype=np.float32)
    _, idx = distance_transform_edt(~valid_pts, return_indices=True)
    ny = np.asarray(idx[0], dtype=np.intp)
    nx = np.asarray(idx[1], dtype=np.intp)
    filled = np.where(valid_pts, z, z[ny, nx])
    return np.maximum(filled, _MIN_DEPTH).astype(np.float32)


def _smooth_and_clamp_slope(
    slope: NDArray[np.float32],
    max_slope: float,
) -> NDArray[np.float32]:
    if slope.shape[0] < 2:
        return np.asarray(
            np.clip(slope, -max_slope, max_slope), dtype=np.float32
        )
    blurred = np.asarray(
        cv2.GaussianBlur(slope[:, None], (1, 9), sigmaX=0.0, sigmaY=2.0),
        dtype=np.float32,
    )
    return np.asarray(
        np.clip(blurred[:, 0], -max_slope, max_slope), dtype=np.float32
    )


def _extrapolate_1d_edges(
    inv_depth: NDArray[np.float32],
    pad: int,
    bounds: tuple[float, float],
) -> NDArray[np.float32]:
    height, width = inv_depth.shape[:2]
    d_floor, d_ceil = bounds
    if width < 2:
        s_left = np.zeros(height, dtype=np.float32)
        s_right = s_left
    else:
        strip = min(width, max(2, min(8, width // 8)))
        denom = float(strip - 1)
        max_slope = max(1e-5, (d_ceil - d_floor) / max(width * 0.25, 4.0))
        s_left = _smooth_and_clamp_slope(
            (inv_depth[:, 0] - inv_depth[:, strip - 1]) / denom, max_slope
        )
        s_right = _smooth_and_clamp_slope(
            (inv_depth[:, -1] - inv_depth[:, -strip]) / denom, max_slope
        )
    tau = max(pad * 0.6, 8.0)
    k = np.arange(1, pad + 1, dtype=np.float32)
    step = tau * (1.0 - np.exp(-k / tau))
    left_ext = np.clip(
        inv_depth[:, :1] + s_left[:, None] * step[::-1][None, :],
        d_floor,
        d_ceil,
    )
    right_ext = np.clip(
        inv_depth[:, -1:] + s_right[:, None] * step[None, :], d_floor, d_ceil
    )
    joined = np.concatenate([left_ext, inv_depth, right_ext], axis=1)
    return np.asarray(joined, dtype=np.float32)


def _extrapolate_border_inv_depth(
    inv_depth: NDArray[np.float32],
    pad: int,
) -> NDArray[np.float32]:
    if pad <= 0:
        return inv_depth
    d_floor = max(_MIN_DEPTH, float(np.percentile(inv_depth, 1)) * 0.5)
    d_ceil = max(d_floor, float(np.percentile(inv_depth, 99)) * 1.5)
    horiz = _extrapolate_1d_edges(inv_depth, pad, (d_floor, d_ceil))
    vert = _extrapolate_1d_edges(horiz.T, pad, (d_floor, d_ceil)).T
    return np.asarray(vert, dtype=np.float32)


def _points_from_depth(
    z_ext: NDArray[np.float32],
    focal_px: float,
) -> NDArray[np.float32]:
    ext_h, ext_w = z_ext.shape[:2]
    f_safe = max(focal_px, 1e-3)
    u = (np.arange(ext_w, dtype=np.float32) + 0.5 - ext_w * 0.5) / f_safe
    v = (np.arange(ext_h, dtype=np.float32) + 0.5 - ext_h * 0.5) / f_safe
    gx, gy = np.meshgrid(u, v)
    return np.asarray(
        np.stack([gx * z_ext, gy * z_ext, z_ext], axis=-1), dtype=np.float32
    )


def _normal_z_sign(
    normals: NDArray[np.float32],
    valid_nrm: NDArray[np.bool_],
) -> float:
    if not np.any(valid_nrm):
        return -1.0
    return -1.0 if float(np.median(normals[valid_nrm, 2])) < 0.0 else 1.0


def _normals_from_points(
    pts: NDArray[np.float32],
    z_sign: float,
) -> NDArray[np.float32]:
    fallback = np.array([0.0, 0.0, z_sign], dtype=np.float32)
    if pts.shape[0] < 2 or pts.shape[1] < 2:
        return np.broadcast_to(fallback, pts.shape).copy()
    du = np.gradient(pts, axis=1)
    dv = np.gradient(pts, axis=0)
    raw = np.cross(du, dv)
    sign = np.where(raw[..., 2] * z_sign < 0, -1.0, 1.0)[..., None]
    oriented = raw * sign
    norm = np.linalg.norm(oriented, axis=-1, keepdims=True)
    unit = np.where(norm > 1e-6, oriented / np.maximum(norm, 1e-6), fallback)
    return np.asarray(unit, dtype=np.float32)


def _composite_valid_interior(
    ext_arr: NDArray[np.float32],
    inner_arr: NDArray[np.float32],
    valid_mask: NDArray[np.bool_],
    pad: int,
) -> None:
    height, width = valid_mask.shape[:2]
    sub = ext_arr[pad : pad + height, pad : pad + width]
    sub[valid_mask] = inner_arr[valid_mask]


def _build_ext_valid_mask(
    valid_interior: NDArray[np.bool_],
    ext_shape: tuple[int, int],
    pad: int,
) -> NDArray[np.bool_]:
    height, width = valid_interior.shape[:2]
    valid_ext = np.full(ext_shape, bool(np.any(valid_interior)), dtype=bool)
    valid_ext[pad : pad + height, pad : pad + width] = valid_interior
    return valid_ext


def extrapolate_border_geometry(
    points_3d: NDArray[np.float32],
    normals: NDArray[np.float32],
    focal_px: float,
    pad: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Sanitize MoGe-2 depth and extrapolate damped ``1/Z`` border geometry.

    Args:
        points_3d: Metric OpenCV 3D points ``(H, W, 3)``.
        normals: Unit surface normals ``(H, W, 3)``.
        focal_px: Isotropic camera focal length in pixels.
        pad: Symmetric border padding width in pixels.

    Returns:
        Tuple ``(ext_points, ext_normals, valid_mask)`` of shape
        ``(H + 2*pad, W + 2*pad, ...)``.
    """
    pad_safe = max(0, pad)
    valid_pts = np.isfinite(points_3d).all(axis=-1) & (
        points_3d[..., 2] > _MIN_DEPTH
    )
    valid_nrm = np.isfinite(normals).all(axis=-1)
    valid_interior = valid_pts & valid_nrm
    safe_z = _sanitize_depth(points_3d, valid_pts)
    inner_inv = (1.0 / np.maximum(safe_z, _MIN_DEPTH)).astype(np.float32)
    z_ext = (
        1.0
        / np.maximum(
            _extrapolate_border_inv_depth(inner_inv, pad_safe), _MIN_DEPTH
        )
    ).astype(np.float32)
    pts_ext = _points_from_depth(z_ext, focal_px)
    nrm_ext = _normals_from_points(pts_ext, _normal_z_sign(normals, valid_nrm))
    _composite_valid_interior(pts_ext, points_3d, valid_interior, pad_safe)
    _composite_valid_interior(nrm_ext, normals, valid_interior, pad_safe)
    valid_ext = _build_ext_valid_mask(
        valid_interior, (pts_ext.shape[0], pts_ext.shape[1]), pad_safe
    )
    return pts_ext, nrm_ext, valid_ext


def _has_distinct_subject(matte: NDArray[np.uint8]) -> bool:
    coverage = float(np.mean(matte > 127)) if matte.size > 0 else 0.0
    return 0.01 <= coverage <= 0.95


def _dilate_inpaint_mask(matte: NDArray[np.uint8]) -> NDArray[np.uint8]:
    binary = (matte > 12).astype(np.uint8) * 255
    height, width = binary.shape[:2]
    radius = max(2, min(32, round(max(height, width) * 0.015)))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return np.asarray(cv2.dilate(binary, kernel, iterations=1), dtype=np.uint8)


def _pad_for_outpaint(
    rgb: NDArray[np.uint8],
    hole_mask: NDArray[np.uint8],
    pad: int,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    if pad <= 0:
        return rgb, hole_mask
    padded_rgb = cv2.copyMakeBorder(
        rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE
    )
    padded_mask = cv2.copyMakeBorder(
        hole_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255.0,)
    )
    return (
        np.asarray(padded_rgb, dtype=np.uint8),
        np.asarray(padded_mask, dtype=np.uint8),
    )


def _boundary_inv_depth_scale(
    fg_inv: NDArray[np.float32],
    bg_inv: NDArray[np.float32],
    hole_mask: NDArray[np.uint8],
) -> float:
    height, width = hole_mask.shape[:2]
    radius = max(2, min(32, round(max(height, width) * 0.03)))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    ring = (cv2.dilate(hole_mask, kernel, iterations=1) > 0) & (hole_mask == 0)
    valid = (
        np.isfinite(fg_inv) & (fg_inv > 0) & np.isfinite(bg_inv) & (bg_inv > 0)
    )
    ref = ring & valid
    if int(np.count_nonzero(ref)) < 16:
        ref = (hole_mask == 0) & valid
    if not np.any(ref):
        return 1.0
    raw = float(np.median(fg_inv[ref] / bg_inv[ref]))
    return max(_SCALE_MIN, min(_SCALE_MAX, raw))


def _poisson_neighbor_terms(
    idx_map: NDArray[np.int32],
    fg_inv: NDArray[np.float32],
    guide_inv: NDArray[np.float32],
    offset: tuple[int, int],
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    height, width = idx_map.shape[:2]
    dy, dx = offset
    sy = slice(max(0, -dy), height - max(0, dy))
    sx = slice(max(0, -dx), width - max(0, dx))
    ny = slice(max(0, dy), height - max(0, -dy))
    nx = slice(max(0, dx), width - max(0, -dx))

    src = idx_map[sy, sx]
    nbr = idx_map[ny, nx]
    active = src >= 0
    src_ids = src[active]
    nbr_ids = nbr[active]
    in_hole = nbr_ids >= 0
    g_diff = guide_inv[sy, sx][active] - guide_inv[ny, nx][active]
    rhs_delta = np.asarray(_POISSON_GUIDANCE_WEIGHT * g_diff, dtype=np.float64)
    rhs_delta[~in_hole] += fg_inv[ny, nx][active][~in_hole]
    return (
        src_ids,
        src_ids[in_hole],
        nbr_ids[in_hole],
        rhs_delta,
        np.ones(len(src_ids), dtype=np.float64),
    )


def _solve_poisson_inv_depth(
    fg_inv: NDArray[np.float32],
    guide_inv: NDArray[np.float32],
    hole_bool: NDArray[np.bool_],
) -> NDArray[np.float32]:
    if not np.any(hole_bool) or not np.any(~hole_bool):
        return fg_inv.copy()
    height, width = hole_bool.shape[:2]
    idx_map = np.full((height, width), -1, dtype=np.int32)
    num_unknowns = int(np.count_nonzero(hole_bool))
    idx_map[hole_bool] = np.arange(num_unknowns, dtype=np.int32)

    diag = np.zeros(num_unknowns, dtype=np.float64)
    rhs = np.zeros(num_unknowns, dtype=np.float64)
    rows: list[NDArray[np.int32]] = []
    cols: list[NDArray[np.int32]] = []
    for offset in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src_ids, r_in, c_in, rhs_d, d_inc = _poisson_neighbor_terms(
            idx_map, fg_inv, guide_inv, offset
        )
        np.add.at(diag, src_ids, d_inc)
        np.add.at(rhs, src_ids, rhs_d)
        rows.append(r_in)
        cols.append(c_in)

    diag_idx = np.arange(num_unknowns, dtype=np.int32)
    all_rows = np.concatenate([diag_idx, *rows])
    all_cols = np.concatenate([diag_idx, *cols])
    vals = np.concatenate(
        [diag, np.full(sum(len(r) for r in rows), -1.0, dtype=np.float64)]
    )
    mat = coo_matrix((vals, (all_rows, all_cols)), shape=(num_unknowns,) * 2)
    sol = np.asarray(spsolve(mat.tocsc(), rhs), dtype=np.float32)
    out = fg_inv.copy()
    out[hole_bool] = np.where(np.isfinite(sol), sol, guide_inv[hole_bool])
    return out


def _hole_inv_bounds(
    fg_inv: NDArray[np.float32],
    hole_mask: NDArray[np.uint8],
) -> tuple[float, float]:
    height, width = hole_mask.shape[:2]
    radius = max(2, min(32, round(max(height, width) * 0.03)))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    ring = (cv2.dilate(hole_mask, kernel, iterations=1) > 0) & (hole_mask == 0)
    if np.any(ring):
        samples = fg_inv[ring]
    elif np.any(hole_mask == 0):
        samples = fg_inv[hole_mask == 0]
    else:
        samples = fg_inv.ravel()
    low = max(_MIN_DEPTH, float(np.min(samples)))
    high = max(low, float(np.max(samples)))
    return low, high


def _solve_poisson_multires(
    fg_inv: NDArray[np.float32],
    guide_inv: NDArray[np.float32],
    hole_mask: NDArray[np.uint8],
) -> NDArray[np.float32]:
    height, width = hole_mask.shape[:2]
    long_edge = max(height, width)
    if long_edge <= _MAX_POISSON_EDGE:
        return _solve_poisson_inv_depth(fg_inv, guide_inv, hole_mask > 0)
    scale = _MAX_POISSON_EDGE / float(long_edge)
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    fg_w = np.asarray(
        cv2.resize(fg_inv, size, interpolation=cv2.INTER_AREA), dtype=np.float32
    )
    guide_w = np.asarray(
        cv2.resize(guide_inv, size, interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )
    hole_w = cv2.resize(hole_mask, size, interpolation=cv2.INTER_NEAREST) > 0
    solved_w = _solve_poisson_inv_depth(fg_w, guide_w, hole_w)
    return np.asarray(
        cv2.resize(solved_w, (width, height), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )


def _stitch_hole_inv_depth(
    fg_pts: NDArray[np.float32],
    bg_pts: NDArray[np.float32],
    hole_mask: NDArray[np.uint8],
) -> NDArray[np.float32]:
    fg_valid = np.isfinite(fg_pts).all(axis=-1) & (fg_pts[..., 2] > _MIN_DEPTH)
    bg_valid = np.isfinite(bg_pts).all(axis=-1) & (bg_pts[..., 2] > _MIN_DEPTH)
    fg_inv = (1.0 / _sanitize_depth(fg_pts, fg_valid)).astype(np.float32)
    bg_inv = (1.0 / _sanitize_depth(bg_pts, bg_valid)).astype(np.float32)
    guide_inv = bg_inv * _boundary_inv_depth_scale(fg_inv, bg_inv, hole_mask)
    solved = _solve_poisson_multires(fg_inv, guide_inv, hole_mask)
    low, high = _hole_inv_bounds(fg_inv, hole_mask)
    clamped = np.clip(solved, low, high).astype(np.float32)
    return np.asarray(
        np.where(hole_mask > 0, clamped, fg_inv), dtype=np.float32
    )


def _composite_layered_foreground(
    bundle: _LayeredBundle,
    ext_pts: NDArray[np.float32],
    ext_nrm: NDArray[np.float32],
    valid_ext: NDArray[np.bool_],
    valid_fg: NDArray[np.bool_],
) -> None:
    if not np.any(valid_fg):
        valid_ext[:] = False
        return
    height, width = bundle.prepared.rgb.shape[:2]
    pad = bundle.pad
    fg_subject = (bundle.matte >= 128) & valid_fg
    pts_sub = ext_pts[pad : pad + height, pad : pad + width]
    nrm_sub = ext_nrm[pad : pad + height, pad : pad + width]
    val_sub = valid_ext[pad : pad + height, pad : pad + width]
    pts_sub[fg_subject] = bundle.fg_pts[fg_subject]
    nrm_sub[fg_subject] = bundle.fg_nrm[fg_subject]
    invalid_fg = (~valid_fg) & ((bundle.hole_mask == 0) | (bundle.matte >= 128))
    val_sub[invalid_fg] = False


def _stitched_bg_geometry(
    bundle: _LayeredBundle,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    stitched_inv = _stitch_hole_inv_depth(
        bundle.fg_pts, bundle.bg_pts, bundle.hole_mask
    )
    z_stitched = (1.0 / np.maximum(stitched_inv, _MIN_DEPTH)).astype(np.float32)
    bg_filled_pts = _points_from_depth(z_stitched, bundle.prepared.focal_px)
    z_sign = _normal_z_sign(
        bundle.fg_nrm, np.isfinite(bundle.fg_nrm).all(axis=-1)
    )
    bg_filled_nrm = _normals_from_points(bg_filled_pts, z_sign)
    return bg_filled_pts, bg_filled_nrm


def _extract_occluded_bg_layer(
    bundle: _LayeredBundle,
    bg_filled_pts: NDArray[np.float32],
    bg_filled_nrm: NDArray[np.float32],
    valid_fg: NDArray[np.bool_],
) -> tuple[
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.uint8] | None,
]:
    if not np.any(valid_fg):
        return None, None, None
    valid_stitched = (
        np.isfinite(bg_filled_pts).all(axis=-1)
        & (bg_filled_pts[..., 2] > _MIN_DEPTH)
        & np.isfinite(bg_filled_nrm).all(axis=-1)
    )
    occluded = (bundle.matte >= 128) & valid_stitched
    if not np.any(occluded):
        return None, None, None
    height, width = bundle.prepared.rgb.shape[:2]
    pad = bundle.pad
    bg_inner_rgb = bundle.bg_rgb_ext[pad : pad + height, pad : pad + width]
    return (
        bg_filled_pts[occluded].astype(np.float32, copy=True),
        bg_filled_nrm[occluded].astype(np.float32, copy=True),
        bg_inner_rgb[occluded].astype(np.uint8, copy=True),
    )


def _build_layered_rgb(bundle: _LayeredBundle) -> NDArray[np.uint8]:
    height, width = bundle.prepared.rgb.shape[:2]
    pad = bundle.pad
    ext_rgb = bundle.bg_rgb_ext.copy()
    inner_rgb = ext_rgb[pad : pad + height, pad : pad + width]
    keep_src = (bundle.matte >= 128) | (bundle.hole_mask == 0)
    inner_rgb[keep_src] = bundle.prepared.rgb[keep_src]
    return ext_rgb


def _assemble_layered_geometry(bundle: _LayeredBundle) -> GeometryData:
    prepared = bundle.prepared
    height, width = prepared.rgb.shape[:2]
    pad = bundle.pad
    bg_filled_pts, bg_filled_nrm = _stitched_bg_geometry(bundle)
    valid_fg = (
        np.isfinite(bundle.fg_pts).all(axis=-1)
        & (bundle.fg_pts[..., 2] > _MIN_DEPTH)
        & np.isfinite(bundle.fg_nrm).all(axis=-1)
    )
    extra_pts, extra_nrm, extra_rgb = _extract_occluded_bg_layer(
        bundle, bg_filled_pts, bg_filled_nrm, valid_fg
    )
    keep_fg = (bundle.hole_mask == 0) & valid_fg
    bg_filled_pts[keep_fg] = bundle.fg_pts[keep_fg]
    bg_filled_nrm[keep_fg] = bundle.fg_nrm[keep_fg]
    ext_pts, ext_nrm, valid_ext = extrapolate_border_geometry(
        bg_filled_pts, bg_filled_nrm, prepared.focal_px, pad
    )
    _composite_layered_foreground(bundle, ext_pts, ext_nrm, valid_ext, valid_fg)
    ext_rgb = _build_layered_rgb(bundle)
    source_mask = np.zeros(ext_rgb.shape[:2], dtype=bool)
    source_mask[pad : pad + height, pad : pad + width] = True
    return GeometryData(
        rgb=ext_rgb,
        points_3d=ext_pts,
        normals=ext_nrm,
        valid_mask=valid_ext,
        source_mask=source_mask,
        focal_px=prepared.focal_px,
        pad=pad,
        extra_points=extra_pts,
        extra_normals=extra_nrm,
        extra_rgb=extra_rgb,
    )


def _outpaint_border_rgb(
    rgb: NDArray[np.uint8],
    pad: int,
    device: torch.device,
    lama: LamaOutpainter,
) -> NDArray[np.uint8]:
    if pad <= 0:
        return rgb.copy()
    height, width = rgb.shape[:2]
    zero_mask = np.zeros((height, width), dtype=np.uint8)
    work_rgb, work_mask = _pad_for_outpaint(rgb, zero_mask, pad)
    try:
        ext_rgb = lama.inpaint(work_rgb, work_mask, device)
    finally:
        lama.unload()
    ext_rgb[pad : pad + height, pad : pad + width] = rgb
    return ext_rgb


def _resolve_border_pad(
    prepared: PreparedImage,
    config: RefineConfig,
) -> int:
    if not (config.border_outpaint and config.lama_checkpoint.is_file()):
        return 0
    height, width = prepared.rgb.shape[:2]
    return compute_border_pad(
        width, height, prepared.focal_px, config.max_tilt_deg
    )


_SKY_MIN_RATIO = 0.01
_SKY_BAND_EXTEND = 0.22
_SKY_RADIUS_MULT = 2.5
_SKY_MIN_RADIUS_M = 500.0


def _extract_sky_mask(
    valid_geom_mask: NDArray[np.bool_],
    points_3d: NDArray[np.float32],
) -> NDArray[np.bool_]:
    """Extract sky pixels connected to the upper 40% of the frame."""
    height, width = valid_geom_mask.shape[:2]
    invalid = (~valid_geom_mask) | ~np.isfinite(points_3d[..., 2])
    if float(np.mean(invalid)) < _SKY_MIN_RATIO:
        return np.zeros((height, width), dtype=bool)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        invalid.astype(np.uint8), connectivity=8
    )
    top_cut = max(1, int(height * 0.4))
    min_area = max(16, int(height * width * 0.001))
    sky = np.zeros((height, width), dtype=bool)
    for lbl in range(1, num_labels):
        top_y = int(stats[lbl, cv2.CC_STAT_TOP])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if top_y < top_cut and area >= min_area:
            sky[labels == lbl] = True
    return sky


def _compute_sky_radius(
    points_3d: NDArray[np.float32], sky_mask: NDArray[np.bool_]
) -> float:
    z = points_3d[..., 2]
    fg_valid = (~sky_mask) & np.isfinite(z) & (z > _MIN_DEPTH)
    if not np.any(fg_valid):
        return _SKY_MIN_RADIUS_M
    z99 = float(np.percentile(z[fg_valid], 99))
    return max(_SKY_RADIUS_MULT * z99, _SKY_MIN_RADIUS_M)


def _sky_sphere_shell(
    height: int,
    width: int,
    focal_px: float,
    radius_m: float,
    cy: float | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    f_safe = max(float(focal_px), 1e-3)
    cy_eff = height * 0.5 if cy is None else float(cy)
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / f_safe
    v = (np.arange(height, dtype=np.float32) + 0.5 - cy_eff) / f_safe
    gx, gy = np.meshgrid(u, v)
    rays = np.stack([gx, gy, np.ones_like(gx)], axis=-1).astype(np.float32)
    norms = np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-6)
    unit = rays / norms
    pts = (unit * float(radius_m)).astype(np.float32)
    nrm = (-unit).astype(np.float32)
    return pts, nrm


def _inpaint_sky_band(
    ctx: _SkyLayerCtx,
    sky_mask: NDArray[np.bool_],
    band_h: int,
    lama: LamaOutpainter,
    device: torch.device,
) -> NDArray[np.uint8]:
    band_rgb = ctx.rgb[:band_h].copy()
    band_hole = np.asarray(
        (~sky_mask[:band_h]).astype(np.uint8) * 255, dtype=np.uint8
    )
    if ctx.pad > 0:
        p = ctx.pad
        band_rgb = np.asarray(
            cv2.copyMakeBorder(band_rgb, p, 0, p, p, cv2.BORDER_REPLICATE),
            dtype=np.uint8,
        )
        band_hole = np.asarray(
            cv2.copyMakeBorder(
                band_hole,
                p,
                0,
                p,
                p,
                cv2.BORDER_CONSTANT,
                value=(255.0,),
            ),
            dtype=np.uint8,
        )
    try:
        filled = lama.inpaint(band_rgb, band_hole, device)
    finally:
        lama.unload()
    return filled


@dataclass(frozen=True)
class _SkyLayerCtx:
    """Bundled inputs for synthesizing a far-sphere sky shell."""

    rgb: NDArray[np.uint8]
    points_3d: NDArray[np.float32]
    valid_geom_mask: NDArray[np.bool_]
    focal_px: float
    pad: int


def _attach_sky_layer(
    geom: GeometryData,
    ctx: _SkyLayerCtx,
    config: RefineConfig,
    lama: LamaOutpainter,
    device: torch.device,
) -> GeometryData:
    if not config.sky_fill:
        return geom
    sky_mask = _extract_sky_mask(ctx.valid_geom_mask, ctx.points_3d)
    if float(np.mean(sky_mask)) < _SKY_MIN_RATIO:
        return geom
    height, width = ctx.rgb.shape[:2]
    ys = np.nonzero(sky_mask)[0]
    lowest_y = int(ys.max())
    ext_h = max(8, int(round(height * _SKY_BAND_EXTEND)))
    band_h = min(height, lowest_y + ext_h)
    radius_m = _compute_sky_radius(ctx.points_3d, sky_mask)
    filled_rgb = _inpaint_sky_band(ctx, sky_mask, band_h, lama, device)
    sh, sw = filled_rgb.shape[:2]
    sky_pts, sky_nrm = _sky_sphere_shell(
        sh, sw, ctx.focal_px, radius_m, cy=ctx.pad + height * 0.5
    )
    # Remove near-depth sky pixels from the foreground/scene valid mask.
    new_valid = geom.valid_mask.copy()
    sub = new_valid[ctx.pad : ctx.pad + height, ctx.pad : ctx.pad + width]
    sub[sky_mask] = False
    sky_ext = np.zeros(geom.valid_mask.shape, dtype=bool)
    sky_ext[ctx.pad : ctx.pad + height, ctx.pad : ctx.pad + width] = sky_mask
    return replace(
        geom,
        valid_mask=new_valid,
        sky_mask=sky_ext,
        sky_points=sky_pts,
        sky_normals=sky_nrm,
        sky_rgb=filled_rgb,
    )


def _predict_moge_safe(
    moge: MogeGeometryModel,
    rgb: NDArray[np.uint8],
    focal_px: float,
    device: torch.device,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Call ``predict_with_mask`` or fall back for ``predict``-only fakes."""
    fn = getattr(type(moge), "predict_with_mask", None)
    if fn is not None and (
        type(moge) is MogeGeometryModel
        or fn is not MogeGeometryModel.predict_with_mask
    ):
        return moge.predict_with_mask(rgb, focal_px, device)
    pts, nrm = moge.predict(rgb, focal_px, device)
    return pts, nrm, np.ones(pts.shape[:2], dtype=bool)


def _run_standard_geometry(
    prepared: PreparedImage,
    config: RefineConfig,
    device: torch.device,
    moge: MogeGeometryModel,
    lama: LamaOutpainter,
) -> GeometryData:
    height, width = prepared.rgb.shape[:2]
    pad = _resolve_border_pad(prepared, config)
    try:
        pts, nrm, valid_geom = _predict_moge_safe(
            moge, prepared.rgb, prepared.focal_px, device
        )
    finally:
        moge.unload()
    ext_rgb = _outpaint_border_rgb(prepared.rgb, pad, device, lama)
    ext_pts, ext_nrm, valid_mask = extrapolate_border_geometry(
        pts, nrm, prepared.focal_px, pad
    )
    source_mask = np.zeros(ext_rgb.shape[:2], dtype=bool)
    source_mask[pad : pad + height, pad : pad + width] = True
    geom = GeometryData(
        rgb=ext_rgb,
        points_3d=ext_pts,
        normals=ext_nrm,
        valid_mask=valid_mask,
        source_mask=source_mask,
        focal_px=prepared.focal_px,
        pad=pad,
    )
    return _attach_sky_layer(
        geom,
        _SkyLayerCtx(prepared.rgb, pts, valid_geom, prepared.focal_px, pad),
        config,
        lama,
        device,
    )


def _predict_two_pass_moge(
    bg_inner: NDArray[np.uint8],
    fg_rgb: NDArray[np.uint8],
    focal_cfg: tuple[float, RefineConfig],
    device: torch.device,
    moge: MogeGeometryModel,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.bool_],
]:
    focal_px, _ = focal_cfg
    try:
        bg_pts, _ = moge.predict(bg_inner, focal_px, device)
        fg_pts, fg_nrm, fg_valid = _predict_moge_safe(
            moge, fg_rgb, focal_px, device
        )
    finally:
        moge.unload()
    return bg_pts, fg_pts, fg_nrm, fg_valid


def _inpaint_layered_bg(
    rgb: NDArray[np.uint8],
    hole_mask: NDArray[np.uint8],
    pad: int,
    device: torch.device,
    lama: LamaOutpainter,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    height, width = rgb.shape[:2]
    work_rgb, work_mask = _pad_for_outpaint(rgb, hole_mask, pad)
    try:
        bg_rgb_ext = lama.inpaint(work_rgb, work_mask, device)
    finally:
        lama.unload()
    bg_inner = (
        bg_rgb_ext[pad : pad + height, pad : pad + width]
        if pad > 0
        else bg_rgb_ext
    )
    return bg_rgb_ext, bg_inner


def _run_layered_geometry(
    prepared: PreparedImage,
    config: RefineConfig,
    device: torch.device,
    moge: MogeGeometryModel,
    lama: LamaOutpainter,
) -> GeometryData:
    matting = SubjectMattingModel()
    try:
        matte = matting.predict(prepared.rgb, device)
    finally:
        matting.unload()
    if not _has_distinct_subject(matte):
        return _run_standard_geometry(prepared, config, device, moge, lama)
    pad = _resolve_border_pad(prepared, config)
    hole_mask = _dilate_inpaint_mask(matte)
    bg_rgb_ext, bg_inner = _inpaint_layered_bg(
        prepared.rgb, hole_mask, pad, device, lama
    )
    bg_pts, fg_pts, fg_nrm, fg_valid = _predict_two_pass_moge(
        bg_inner, prepared.rgb, (prepared.focal_px, config), device, moge
    )
    geom = _assemble_layered_geometry(
        _LayeredBundle(
            prepared=prepared,
            bg_rgb_ext=bg_rgb_ext,
            bg_pts=bg_pts,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            matte=matte,
            hole_mask=hole_mask,
            pad=pad,
        )
    )
    return _attach_sky_layer(
        geom,
        _SkyLayerCtx(prepared.rgb, fg_pts, fg_valid, prepared.focal_px, pad),
        config,
        lama,
        device,
    )


def _assemble_objects_bg_geometry(bundle: _LayeredBundle) -> GeometryData:
    prepared = bundle.prepared
    height, width = prepared.rgb.shape[:2]
    pad = bundle.pad
    bg_filled_pts, bg_filled_nrm = _stitched_bg_geometry(bundle)
    valid_fg = (
        np.isfinite(bundle.fg_pts).all(axis=-1)
        & (bundle.fg_pts[..., 2] > _MIN_DEPTH)
        & np.isfinite(bundle.fg_nrm).all(axis=-1)
    )
    keep_fg = (bundle.hole_mask == 0) & valid_fg
    bg_filled_pts[keep_fg] = bundle.fg_pts[keep_fg]
    bg_filled_nrm[keep_fg] = bundle.fg_nrm[keep_fg]
    ext_pts, ext_nrm, valid_ext = extrapolate_border_geometry(
        bg_filled_pts, bg_filled_nrm, prepared.focal_px, pad
    )
    sup_rgb = bundle.bg_rgb_ext.copy()
    sup_rgb[pad : pad + height, pad : pad + width] = prepared.rgb
    source_mask = np.zeros(sup_rgb.shape[:2], dtype=bool)
    source_mask[pad : pad + height, pad : pad + width] = True
    union_ext = np.zeros(sup_rgb.shape[:2], dtype=bool)
    union_ext[pad : pad + height, pad : pad + width] = bundle.matte >= 128
    return GeometryData(
        rgb=sup_rgb,
        points_3d=ext_pts,
        normals=ext_nrm,
        valid_mask=valid_ext,
        source_mask=source_mask,
        focal_px=prepared.focal_px,
        pad=pad,
        object_union_mask=union_ext,
        bg_init_rgb=bundle.bg_rgb_ext.copy(),
        object_depth_ref=bundle.fg_pts[..., 2].astype(np.float32, copy=True),
    )


def _run_objects_bg_geometry(
    prepared: PreparedImage,
    config: RefineConfig,
    device: torch.device,
    external_mask: NDArray[np.uint8],
    models: tuple[MogeGeometryModel, LamaOutpainter],
) -> GeometryData:
    moge, lama = models
    pad = _resolve_border_pad(prepared, config)
    hole_mask = _dilate_inpaint_mask(external_mask)
    bg_rgb_ext, bg_inner = _inpaint_layered_bg(
        prepared.rgb, hole_mask, pad, device, lama
    )
    bg_pts, fg_pts, fg_nrm, fg_valid = _predict_two_pass_moge(
        bg_inner, prepared.rgb, (prepared.focal_px, config), device, moge
    )
    geom = _assemble_objects_bg_geometry(
        _LayeredBundle(
            prepared=prepared,
            bg_rgb_ext=bg_rgb_ext,
            bg_pts=bg_pts,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            matte=external_mask,
            hole_mask=hole_mask,
            pad=pad,
        )
    )
    return _attach_sky_layer(
        geom,
        _SkyLayerCtx(prepared.rgb, fg_pts, fg_valid, prepared.focal_px, pad),
        config,
        lama,
        device,
    )


def prepare_objects_bg_geometry(
    prepared: PreparedImage,
    config: RefineConfig,
    device: torch.device,
    external_object_mask: NDArray[np.uint8],
    models: tuple[MogeGeometryModel | None, LamaOutpainter | None] = (
        None,
        None,
    ),
) -> GeometryData:
    """Build car-free street geometry using an external union object mask.

    Args:
        prepared: EXIF-oriented, 8px-aligned RGB image and pixel focal length.
        config: Pipeline configuration controlling border outpaint.
        device: Target PyTorch device for model inference.
        external_object_mask: Binary ``(H, W)`` uint8 mask of external objects
            to LaMa-inpaint out of the background layer.
        models: Optional ``(moge, lama)`` model instances for testing.

    Returns:
        ``GeometryData`` with car-free ``bg_init_rgb`` and original inner
        ``rgb`` for photometric supervision.
    """
    moge_model = models[0] or MogeGeometryModel(
        moge_version=config.moge_version,
        refine_steps=config.moge_refine_steps,
    )
    lama_model = models[1] or LamaOutpainter(config.lama_checkpoint)
    if not np.any(external_object_mask >= 128):
        return prepare_scene_geometry(
            prepared, config, device, moge=moge_model, lama=lama_model
        )
    if not config.lama_checkpoint.is_file():
        logger.warning(
            "LaMa checkpoint missing at %s; disabling border outpainting "
            "(pad=0) and falling back to bounded-frustum geometry.",
            config.lama_checkpoint,
        )
        fallback_cfg = replace(config, border_outpaint=False, layered=False)
        return _run_standard_geometry(
            prepared, fallback_cfg, device, moge_model, lama_model
        )
    return _run_objects_bg_geometry(
        prepared,
        config,
        device,
        external_object_mask,
        (moge_model, lama_model),
    )


def prepare_scene_geometry(
    prepared: PreparedImage,
    config: RefineConfig,
    device: torch.device,
    moge: MogeGeometryModel | None = None,
    lama: LamaOutpainter | None = None,
) -> GeometryData:
    """Run Stage 1 MoGe-2 geometry, LaMa border outpaint, and alignment.

    Args:
        prepared: EXIF-oriented, 8px-aligned RGB image and pixel focal length.
        config: Pipeline configuration controlling border outpaint & layered.
        device: Target PyTorch device for model inference.
        moge: Optional pre-instantiated ``MogeGeometryModel``.
        lama: Optional pre-instantiated ``LamaOutpainter``.

    Returns:
        ``GeometryData`` for Stage 2 metric Gaussian warm-start.
    """
    moge_model = moge or MogeGeometryModel(
        moge_version=config.moge_version,
        refine_steps=config.moge_refine_steps,
    )
    lama_model = lama or LamaOutpainter(config.lama_checkpoint)
    needs_lama = config.border_outpaint or config.layered
    if needs_lama and not config.lama_checkpoint.is_file():
        logger.warning(
            "LaMa checkpoint missing at %s; disabling border outpainting "
            "(pad=0) and falling back to bounded-frustum geometry.",
            config.lama_checkpoint,
        )
        fallback_cfg = replace(config, border_outpaint=False, layered=False)
        return _run_standard_geometry(
            prepared, fallback_cfg, device, moge_model, lama_model
        )
    runner = _run_layered_geometry if config.layered else _run_standard_geometry
    return runner(prepared, config, device, moge_model, lama_model)
