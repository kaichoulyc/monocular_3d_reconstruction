"""Pure NumPy flow-field aggregation, masking, and RGBA encoding."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt


def aggregate_flow_stack(
    flows_uv: npt.NDArray[np.float32],
    mask_01: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Aggregate ``(T, H, W, 2)`` optical flow into mean vector & turbulence."""
    if flows_uv.ndim != 4 or flows_uv.shape[-1] != 2:
        raise ValueError("flows_uv must have shape (T, H, W, 2).")
    mean_uv = np.mean(flows_uv, axis=0).astype(np.float32)
    std_uv = np.std(flows_uv, axis=0).astype(np.float32)
    turb_raw = np.linalg.norm(std_uv, axis=-1).astype(np.float32)
    active = mask_01 > 0.05
    if not np.any(active):
        zero_uv = np.zeros_like(mean_uv)
        zero_t = np.zeros_like(turb_raw)
        return zero_uv, zero_t
    mag = np.linalg.norm(mean_uv, axis=-1)
    scale = max(float(np.percentile(mag[active], 95)), 1e-3)
    norm_uv = np.clip(mean_uv / scale, -1.0, 1.0)
    t_scale = max(float(np.percentile(turb_raw[active], 95)), 1e-3)
    norm_t = np.clip(turb_raw / t_scale, 0.0, 1.0)
    norm_uv = np.where(active[..., None], norm_uv, 0.0).astype(np.float32)
    norm_t = np.where(active, norm_t, 0.0).astype(np.float32)
    return norm_uv, norm_t


def encode_rgba_flow(
    norm_uv: npt.NDArray[np.float32],
    turb_01: npt.NDArray[np.float32],
    mask_01: npt.NDArray[np.float32],
) -> npt.NDArray[np.uint8]:
    """Encode normalized ``(vx, vy)``, turbulence, and water mask to RGBA."""
    r = np.clip(128.0 + norm_uv[..., 0] * 127.0, 0.0, 255.0).round()
    g = np.clip(128.0 + norm_uv[..., 1] * 127.0, 0.0, 255.0).round()
    b = np.clip(turb_01 * 255.0, 0.0, 255.0).round()
    a = np.clip(mask_01 * 255.0, 0.0, 255.0).round()
    return np.asarray(np.stack([r, g, b, a], axis=-1), dtype=np.uint8)


def aggregate_and_encode_flow(
    flows_uv: npt.NDArray[np.float32],
    mask_01: npt.NDArray[np.float32],
    out_hw: tuple[int, int] | None = None,
) -> npt.NDArray[np.uint8]:
    """Aggregate optical flows, zero outside mask, resize, and encode RGBA."""
    norm_uv, turb_01 = aggregate_flow_stack(flows_uv, mask_01)
    if out_hw is not None and norm_uv.shape[:2] != out_hw:
        oh, ow = out_hw
        norm_uv = np.asarray(
            cv2.resize(norm_uv, (ow, oh), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        turb_01 = np.asarray(
            cv2.resize(turb_01, (ow, oh), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        mask_01 = np.asarray(
            cv2.resize(mask_01, (ow, oh), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    return encode_rgba_flow(norm_uv, turb_01, mask_01)
