"""Opt-in live GPU end-to-end test for Subject 360° Body (MHR) mode."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from splat_studio.layered.foreground import ForegroundConfig
from splat_studio.layered.person360_fuse import (
    Person360FuseInput,
    fuse_moge_and_mhr,
)
from splat_studio.layered.sam3d_body import Sam3DBodyModel, sam3d_body_status
from splat_studio.model import read_image

DEFAULT_IMAGE = Path(r"C:\Users\Ruste\OneDrive\Desktop\to_give\DSC_1256-2.jpg")
VRAM_LIMIT_BYTES = 14 * 1024**3


def _e2e_skip_reason(image_path: Path) -> str | None:
    if os.environ.get("SPLAT_RUN_SAM3D_BODY_E2E") != "1":
        return "Set SPLAT_RUN_SAM3D_BODY_E2E=1 for live MHR E2E test."
    if not torch.cuda.is_available():
        return "CUDA GPU is required for live SAM 3D Body E2E test."
    ok, detail = sam3d_body_status()
    if not ok:
        return detail or "SAM 3D Body checkpoints unavailable."
    if not image_path.is_file():
        return f"Test image not found: {image_path}"
    return None


def test_sam3d_body_live_gpu_e2e() -> None:
    """Run Sam3DBodyModel + fuse_moge_and_mhr on a real GPU human photo."""
    override = os.environ.get("SPLAT_E2E_IMAGE", "").strip()
    img_path = Path(override) if override else DEFAULT_IMAGE
    if reason := _e2e_skip_reason(img_path):
        pytest.skip(reason)

    rgb_raw, focal = read_image(img_path)
    rgb = np.asarray(rgb_raw, dtype=np.uint8)
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 8 : 7 * h // 8, w // 4 : 3 * w // 4] = 255

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Sam3DBodyModel()
    try:
        pred = model.predict(rgb, mask, focal, torch.device("cuda"))
    finally:
        model.unload()
    peak = int(torch.cuda.max_memory_allocated())
    assert peak < VRAM_LIMIT_BYTES
    assert pred.vertices.shape == (18439, 3)

    alpha = (mask > 128).astype(np.float32)
    z_med = float(np.median(pred.vertices[:, 2]))
    gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    pts = np.stack(
        [
            ((gx - w * 0.5) * z_med / focal).astype(np.float32),
            ((gy - h * 0.5) * z_med / focal).astype(np.float32),
            np.full((h, w), z_med, dtype=np.float32),
        ],
        axis=-1,
    )
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    fused = fuse_moge_and_mhr(
        Person360FuseInput(
            fg_rgb=rgb,
            alpha=alpha,
            clean_pts=pts,
            clean_nrm=nrm,
            focal_px=focal,
            body_pred=pred,
            fg_config=ForegroundConfig(max_long_edge=1024),
            subject_budget=200_000,
        )
    )
    assert fused.moge_count > 0
    assert fused.sam3d_count > 0
