"""Opt-in live GPU end-to-end test for Subject 360° Hunyuan3D mode."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from splat_studio.layered.hunyuan3d import hunyuan3d_status
from splat_studio.layered.matting import MaskSettings
from splat_studio.layered.pipeline import LayeredRunner, ReconstructRequest
from splat_studio.layered.subject360 import reconstruct_subject360
from splat_studio.model import read_image

DEFAULT_IMAGE = Path(r"C:\Users\Ruste\OneDrive\Desktop\to_give\DSC_1256-2.jpg")
VRAM_LIMIT_BYTES = int(14.5 * 1024**3)


def _e2e_skip_reason(image_path: Path) -> str | None:
    if os.environ.get("SPLAT_RUN_HUNYUAN3D_E2E") != "1":
        return "Set SPLAT_RUN_HUNYUAN3D_E2E=1 for live Hunyuan3D GPU E2E."
    if not torch.cuda.is_available():
        return "CUDA GPU is required for live Hunyuan3D E2E test."
    ok, detail = hunyuan3d_status()
    if not ok:
        return detail or "Hunyuan3D checkpoints unavailable."
    if not image_path.is_file():
        return f"Test image not found: {image_path}"
    return None


def test_hunyuan3d_live_gpu_e2e(tmp_path: Path) -> None:
    """Run full Subject 360° Hunyuan3D pipeline with VRAM & depth checks."""
    override = os.environ.get("SPLAT_E2E_IMAGE", "").strip()
    img_path = Path(override) if override else DEFAULT_IMAGE
    if reason := _e2e_skip_reason(img_path):
        pytest.skip(reason)

    rgb_raw, focal = read_image(img_path)
    rgb = np.asarray(rgb_raw, dtype=np.uint8)
    h, w = rgb.shape[:2]
    mask_path = tmp_path / "mask.png"
    runner = LayeredRunner()
    runner.segment(img_path, mask_path, torch.device("cuda"))
    assert mask_path.is_file()
    assert Image.open(mask_path).size == (w, h)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    splat_out = tmp_path / "hy3d360.splat"
    meta = reconstruct_subject360(
        runner,
        ReconstructRequest(
            source=img_path,
            mask_path=mask_path,
            splat_out=splat_out,
            settings=MaskSettings(edge_grow=0, edge_feather=1, inpaint_bg=True),
            device=torch.device("cuda"),
            limit=600_000,
            publish=lambda *_: None,
            step=lambda *_: None,
            subject360_engine="hunyuan3d",
        ),
    )
    peak = int(torch.cuda.max_memory_allocated())
    print(
        f"\nHunyuan3D E2E: peak={peak / 1024**3:.2f} GB, "
        f"splats={meta['splats']}, subject={meta['subject_splats']}, "
        f"timings={meta['timings']}"
    )
    assert peak < VRAM_LIMIT_BYTES
    assert meta["engine"] == "hunyuan3d"
    assert meta["orbit_mode"] == "360"
    assert meta["splats"] > 0
    assert meta["subject_splats"] > 0
    assert splat_out.is_file() and splat_out.stat().st_size > 0
    assert splat_out.with_suffix(".spv1").is_file()
    pt_path = splat_out.with_suffix(".pt")
    assert pt_path.is_file()
    saved = torch.load(pt_path, map_location="cpu", weights_only=True)
    n_sub = int(meta["retained_subject_splats"])
    pos_ndc = saved[0][0, :n_sub].float().numpy()
    s_ndc = np.array([w / (2.0 * focal), h / (2.0 * focal), 1.0], np.float32)
    pos_m = pos_ndc * s_ndc[None, :]
    assert np.isfinite(pos_m).all()
    span = np.ptp(pos_m, axis=0)
    z_over_x = float(span[2] / max(span[0], 1e-6))
    print(f"Hunyuan3D E2E metric span={span.tolist()}, Z/X={z_over_x:.3f}")
    assert z_over_x > 0.25
