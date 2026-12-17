"""Opt-in live GPU end-to-end verification tests for gs-refine."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from plyfile import PlyData

from gs_refine.cli import main

SAMPLE_IMAGE = (
    Path(__file__).resolve().parents[3] / "web" / "assets" / "example.webp"
)
_MIN_SOURCE_PSNR_DB = 28.0
_MAX_PEAK_VRAM_MB = 15_500.0


def _e2e_skip_reason() -> str | None:
    if os.environ.get("GS_REFINE_RUN_E2E") != "1":
        return "Set GS_REFINE_RUN_E2E=1 to run live GPU E2E tests."
    if not torch.cuda.is_available():
        return "CUDA GPU is required for gs-refine E2E verification."
    if not SAMPLE_IMAGE.is_file():
        return f"Sample image missing: {SAMPLE_IMAGE}"
    return None


def _assert_valid_ply(
    ply_path: Path, expect_sh_degree: int
) -> tuple[int, bool]:
    ply = PlyData.read(ply_path)
    assert not ply.text
    vertex = ply["vertex"]
    assert vertex.count > 0
    prop_names = [prop.name for prop in vertex.properties]
    for name in prop_names:
        values = np.asarray(vertex.data[name], dtype=np.float32)
        assert np.isfinite(values).all(), f"Non-finite PLY property: {name}"
    if expect_sh_degree == 0:
        assert not any(n.startswith("f_rest_") for n in prop_names)
        return int(vertex.count), False
    expected_rest = 3 * ((expect_sh_degree + 1) ** 2 - 1)
    rest_names = [f"f_rest_{i}" for i in range(expected_rest)]
    for name in rest_names:
        assert name in prop_names
    rest_energy = sum(
        float(np.abs(np.asarray(vertex.data[name], dtype=np.float32)).max())
        for name in rest_names[:3]
    )
    return int(vertex.count), rest_energy > 1e-6


def test_e2e_no_difix_on_example_webp(tmp_path: Path) -> None:
    """Run live GPU pipeline with --no-difix on web/assets/example.webp."""
    if reason := _e2e_skip_reason():
        pytest.skip(reason)
    out_ply = tmp_path / "example_no_difix.ply"
    preview_dir = tmp_path / "preview_no_difix"
    code = main(
        [
            str(SAMPLE_IMAGE),
            "-o",
            str(out_ply),
            "--no-difix",
            "--preview-dir",
            str(preview_dir),
        ]
    )
    assert code == 0
    assert out_ply.is_file()
    metrics = json.loads((preview_dir / "metrics.json").read_text("utf-8"))
    assert float(metrics["source_psnr_db"]) >= _MIN_SOURCE_PSNR_DB
    assert float(metrics["peak_vram_mb"]) < _MAX_PEAK_VRAM_MB
    splat_count, _ = _assert_valid_ply(out_ply, expect_sh_degree=0)
    assert splat_count == int(metrics["splat_count"])
    assert (preview_dir / "novel_000.png").is_file()


def test_e2e_full_difix_on_example_webp(tmp_path: Path) -> None:
    """Run live GPU pipeline with Difix on web/assets/example.webp."""
    if reason := _e2e_skip_reason():
        pytest.skip(reason)
    out_ply = tmp_path / "example_full_sh.ply"
    preview_dir = tmp_path / "preview_full"
    code = main(
        [
            str(SAMPLE_IMAGE),
            "-o",
            str(out_ply),
            "--preview-dir",
            str(preview_dir),
        ]
    )
    assert code == 0
    assert out_ply.is_file()
    metrics = json.loads((preview_dir / "metrics.json").read_text("utf-8"))
    assert float(metrics["source_psnr_db"]) >= _MIN_SOURCE_PSNR_DB
    assert float(metrics["peak_vram_mb"]) < _MAX_PEAK_VRAM_MB
    splat_count, has_nonzero_rest = _assert_valid_ply(
        out_ply, expect_sh_degree=3
    )
    assert splat_count == int(metrics["splat_count"])
    assert has_nonzero_rest
    assert (preview_dir / "novel_000.png").is_file()
    assert (preview_dir / "compare_000.png").is_file()
