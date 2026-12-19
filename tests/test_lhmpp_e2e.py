"""Opt-in live GPU end-to-end test for Subject 360° LHM++ (Human) mode."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from splat_studio.layered.lhmpp import lhmpp_status
from splat_studio.layered.matting import MaskSettings
from splat_studio.layered.pipeline import LayeredRunner, ReconstructRequest
from splat_studio.layered.subject360 import reconstruct_subject360
from splat_studio.model import read_image

DEFAULT_IMAGE = Path(r"C:\Users\Ruste\OneDrive\Desktop\to_give\DSC_1256-2.jpg")
VRAM_LIMIT_BYTES = 16 * 1024**3


def _e2e_skip_reason(image_path: Path) -> str | None:
    if os.environ.get("SPLAT_RUN_LHMPP_E2E") != "1":
        return "Set SPLAT_RUN_LHMPP_E2E=1 for live LHM++ GPU E2E test."
    if not torch.cuda.is_available():
        return "CUDA GPU is required for live LHM++ E2E test."
    ok, detail = lhmpp_status()
    if not ok:
        return detail or "LHM++ checkpoints unavailable."
    if not image_path.is_file():
        return f"Test image not found: {image_path}"
    return None


def test_lhmpp_live_gpu_e2e(tmp_path: Path) -> None:
    """Run full Subject 360° LHM++ orchestrator on GPU with VRAM check."""
    override = os.environ.get("SPLAT_E2E_IMAGE", "").strip()
    img_path = Path(override) if override else DEFAULT_IMAGE
    if reason := _e2e_skip_reason(img_path):
        pytest.skip(reason)

    rgb_raw, _focal = read_image(img_path)
    rgb = np.asarray(rgb_raw, dtype=np.uint8)
    mask_path = tmp_path / "mask.png"
    runner = LayeredRunner()
    runner.segment(img_path, mask_path, torch.device("cuda"))
    assert mask_path.is_file()
    assert Image.open(mask_path).size == (rgb.shape[1], rgb.shape[0])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    splat_out = tmp_path / "lhmpp360.splat"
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
            subject360_engine="lhmpp",
        ),
    )
    peak = int(torch.cuda.max_memory_allocated())
    assert peak < VRAM_LIMIT_BYTES
    assert meta["engine"] == "lhmpp"
    assert meta["orbit_mode"] == "360"
    assert meta["splats"] > 0
    assert meta["subject_splats"] > 0
    assert meta["retained_subject_splats"] > 0
    assert splat_out.is_file() and splat_out.stat().st_size > 0
    assert splat_out.with_suffix(".pt").is_file()
