"""Unit tests for Phase 4 water masking, slope flow maps, and phase B ply."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from splat_studio.scene_effects.water import (
    build_slope_flow_map,
    classify_water_preset,
    extract_water_phase_b_ply,
    subtract_static_subjects,
)


def test_subtract_static_subjects_keeps_heron_zero() -> None:
    water = np.ones((64, 64), dtype=bool)
    heron = np.zeros((64, 64), dtype=bool)
    heron[24:40, 28:36] = True
    clean = subtract_static_subjects(
        water, heron, dilate_px=2, feather_sigma=2.0
    )
    assert float(clean[30, 32]) == 0.0
    assert float(clean[5, 5]) > 0.95


def test_classify_and_build_waterfall_flow() -> None:
    rgb = np.full((64, 64, 3), 210, dtype=np.uint8)
    normals = np.zeros((64, 64, 3), dtype=np.float32)
    normals[..., 2] = -0.9  # steep camera-facing weir
    mask = np.ones((64, 64), dtype=np.float32)
    preset, mist = classify_water_preset(rgb, normals, mask)
    assert preset == "waterfall_cascade"
    assert mist is False
    flow = build_slope_flow_map(rgb, normals, mask, preset)
    assert flow.shape == (64, 64, 4)
    assert int(flow[32, 32, 1]) > 200  # strong downward vy in G channel


def test_extract_water_phase_b_ply_filters_by_mask(tmp_path: Path) -> None:
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    # Two points: one on left (x<0 -> u<0.5), one on right (x>0 -> u>0.5)
    verts = np.array([(-5.0, 0.0, 10.0), (5.0, 0.0, 10.0)], dtype=dtype)
    in_ply = tmp_path / "street_3dgs.ply"
    out_ply = tmp_path / "water_splats_b.ply"
    PlyData([PlyElement.describe(verts, "vertex")], byte_order="<").write(
        str(in_ply)
    )
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[:, 55:] = 1.0  # only right side is water
    count = extract_water_phase_b_ply(
        in_ply, out_ply, mask, (100.0, (100, 100))
    )
    assert count == 1
    assert out_ply.is_file()
