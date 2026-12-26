"""Tests for MGP1/GLP1 binary codecs, normalization, and disk cache."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from splat_studio.globe_export.glp1 import (
    CANONICAL_STAGE_DEPTH_M,
    GLP1_HEADER_BYTES,
    GLP1_POINT_STRIDE,
    MGP1_HEADER_BYTES,
    MGP1_POINT_STRIDE,
    Glp1Cloud,
    Mgp1Cloud,
    build_glp1_from_mgp1,
    compute_edge_weight,
    lookup_cached_mgp1,
    normalize_and_convert_to_threejs,
    pack_glp1,
    pack_mgp1,
    parse_glp1,
    parse_mgp1,
    photo_cache_hash,
    stratified_downsample_indices,
    write_mgp1_atomic,
)


def test_mgp1_and_glp1_round_trip_and_projection_parity() -> None:
    pts = np.array(
        [[0.2, -0.4, 6.0], [-0.5, 0.3, 9.0], [0.0, 0.0, 12.0]],
        dtype=np.float32,
    )
    rgb = np.array(
        [[255, 128, 10], [10, 200, 50], [20, 30, 40]],
        dtype=np.uint8,
    )
    edge = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0]] * 3, dtype=np.float32)
    mgp = Mgp1Cloud(640, 480, 520.0, 9.0, 3, pts, rgb, edge, nrm)
    mgp_blob = pack_mgp1(mgp)
    assert len(mgp_blob) == MGP1_HEADER_BYTES + 3 * MGP1_POINT_STRIDE
    decoded_mgp = parse_mgp1(mgp_blob)
    assert decoded_mgp.center_depth_m == pytest.approx(9.0)
    assert decoded_mgp.width == 640
    assert decoded_mgp.height == 480
    assert decoded_mgp.model_tag == 3
    np.testing.assert_allclose(decoded_mgp.points_xyz, pts, atol=1e-6)
    np.testing.assert_array_equal(decoded_mgp.colors_rgb, rgb)
    np.testing.assert_allclose(decoded_mgp.edge_weight, edge, atol=1e-2)
    np.testing.assert_allclose(decoded_mgp.normals, nrm, atol=1e-2)

    glp = build_glp1_from_mgp1(mgp, target_points=3)
    glp_blob = pack_glp1(glp)
    assert len(glp_blob) == GLP1_HEADER_BYTES + 3 * GLP1_POINT_STRIDE
    decoded = parse_glp1(glp_blob)
    assert decoded.center_depth_m == pytest.approx(CANONICAL_STAGE_DEPTH_M)
    # Pinhole projection invariant: (x/-z) in Three.js == (x/z) in OpenCV
    np.testing.assert_allclose(
        decoded.points_xyz[:, 0] / (-decoded.points_xyz[:, 2]),
        pts[:, 0] / pts[:, 2],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        decoded.points_xyz[:, 1] / (-decoded.points_xyz[:, 2]),
        -pts[:, 1] / pts[:, 2],
        atol=1e-3,
    )


def test_corrupt_or_nan_mgp1_rejected_and_cache_prefers_m3(
    tmp_path: Path,
) -> None:
    h = photo_cache_hash(b"hello-photo")
    assert len(h) == 16
    assert h == h.lower()
    bad_m3 = tmp_path / f"{h}_m3_e1024.mgp1"
    bad_m3.write_bytes(b"MGP1" + b"\x00" * 10)  # truncated (Review Focus #1)
    pts = np.array([[0.1, 0.2, 3.0]], dtype=np.float32)
    rgb = np.array([[100, 150, 200]], dtype=np.uint8)
    edge = np.array([0.4], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
    m2 = Mgp1Cloud(64, 64, 80.0, 3.0, 2, pts, rgb, edge, nrm)
    written_m2 = write_mgp1_atomic(tmp_path, h, 1024, m2)
    assert written_m2.name == f"{h}_m2_e1024.mgp1"
    found = lookup_cached_mgp1(tmp_path, h, 1024)
    assert found is not None and found.model_tag == 2
    with pytest.raises(ValueError):
        parse_mgp1(bad_m3.read_bytes())

    # NaN-poisoned m3 file must also be rejected cleanly and fall back to m2.
    nan_pts = np.array([[np.nan, 0.2, 3.0]], dtype=np.float32)
    nan_header = struct.pack(
        "<4sIIIIffII28x",
        b"MGP1",
        1,
        1,
        64,
        64,
        80.0,
        3.0,
        3,
        0,
    )
    nan_body = struct.pack(
        "<3f3BB3bB",
        float(nan_pts[0, 0]),
        0.2,
        3.0,
        10,
        20,
        30,
        0,
        0,
        0,
        -127,
        0,
    )
    bad_m3.write_bytes(nan_header + nan_body)
    with pytest.raises(ValueError, match="finite"):
        parse_mgp1(bad_m3.read_bytes())
    fallback = lookup_cached_mgp1(tmp_path, h, 1024)
    assert fallback is not None and fallback.model_tag == 2

    # Valid m3 is preferred over m2.
    m3 = Mgp1Cloud(64, 64, 80.0, 3.0, 3, pts, rgb, edge, nrm)
    write_mgp1_atomic(tmp_path, h, 1024, m3)
    preferred = lookup_cached_mgp1(tmp_path, h, 1024)
    assert preferred is not None and preferred.model_tag == 3


def test_empty_or_non_positive_depth_rejected() -> None:
    # Review Focus #2
    empty = np.zeros((0, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="no valid points"):
        normalize_and_convert_to_threejs(empty, 3.0)
    with pytest.raises(ValueError, match="center_depth_m"):
        normalize_and_convert_to_threejs(
            np.array([[0.0, 0.0, 1.0]], dtype=np.float32), 0.0
        )
    with pytest.raises(ValueError, match="center_depth_m"):
        pack_mgp1(
            Mgp1Cloud(
                64,
                64,
                80.0,
                -1.0,
                3,
                np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                np.array([[10, 20, 30]], dtype=np.uint8),
                np.array([0.0], dtype=np.float32),
                np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
            )
        )
    with pytest.raises(ValueError, match="no valid points"):
        pack_mgp1(
            Mgp1Cloud(
                64,
                64,
                80.0,
                3.0,
                3,
                empty,
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0,), dtype=np.float32),
                empty,
            )
        )


def test_compute_edge_weight_highlights_depth_step() -> None:
    from splat_studio import point_cloud as shared_pc

    assert compute_edge_weight is shared_pc.compute_edge_weight
    depth = np.full((16, 16), 2.0, dtype=np.float32)
    depth[:, 8:] = 10.0
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    w = compute_edge_weight(depth, rgb)
    assert w.shape == (16, 16) and float(w[:, 7:9].max()) > 0.7
    assert float(w[:, 0:3].mean()) < 0.1


def test_pack_mgp1_normalizes_normals_and_zero_fallback() -> None:
    pts = np.array([[0.1, 0.2, 3.0], [0.2, 0.1, 4.0]], dtype=np.float32)
    rgb = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    edge = np.array([0.2, 0.8], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 4.0]], dtype=np.float32)
    decoded = parse_mgp1(
        pack_mgp1(Mgp1Cloud(64, 64, 80.0, 3.5, 3, pts, rgb, edge, nrm))
    )
    np.testing.assert_allclose(decoded.normals[0], [0.0, 0.0, -1.0], atol=1e-2)
    np.testing.assert_allclose(decoded.normals[1], [0.6, 0.0, 0.8], atol=1e-2)


def test_stratified_downsample_and_glp1_validation() -> None:
    idx_all = stratified_downsample_indices(10, 15)
    assert idx_all.tolist() == list(range(10))

    idx_sub = stratified_downsample_indices(100, 10)
    assert idx_sub.shape == (10,)
    assert len(np.unique(idx_sub)) == 10
    assert np.all(np.diff(idx_sub) > 0)

    with pytest.raises(ValueError, match="target_count"):
        stratified_downsample_indices(10, 0)

    # Identical points clamp bounds_scale >= 1e-5 without division by zero.
    pts = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]], dtype=np.float32)
    rgb = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    edge = np.array([0.1, 0.9], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0]] * 2, dtype=np.float32)
    mgp = Mgp1Cloud(32, 32, 40.0, 3.0, 3, pts, rgb, edge, nrm)
    glp = build_glp1_from_mgp1(mgp, target_points=2)
    assert all(s >= 1e-5 for s in glp.bounds_scale)
    decoded = parse_glp1(pack_glp1(glp))
    assert decoded.points_xyz.shape == (2, 3)

    # Truncated GLP1 rejected cleanly.
    with pytest.raises(ValueError):
        parse_glp1(b"GLP1\x01\x00\x00\x00")
    # Bad version rejected.
    bad_glp = Glp1Cloud(
        32,
        32,
        40.0,
        3.0,
        (0.0, 0.0, -3.0),
        (1.0, 1.0, 1.0),
        np.array([[0.5, 0.5, -2.5]], dtype=np.float32),
        np.array([[10, 20, 30]], dtype=np.uint8),
        np.array([0.5], dtype=np.float32),
        np.array([0.25], dtype=np.float32),
    )
    blob = bytearray(pack_glp1(bad_glp))
    struct.pack_into("<I", blob, 4, 99)
    with pytest.raises(ValueError, match="version"):
        parse_glp1(bytes(blob))
