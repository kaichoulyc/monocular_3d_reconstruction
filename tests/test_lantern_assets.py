"""Unit tests for Phase 3 lantern hero selection, top pivot, and instancing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from splat_studio.scene_objects.lantern_assets import (
    append_instances_to_manifest,
    build_instance_records,
    compute_prop_placements,
    normalize_glb_to_top_pivot,
    select_heroes,
)
from splat_studio.scene_objects.segmenter import DetectedObject


def _make_minimal_glb(verts_xyz: np.ndarray) -> bytes:
    bin_bytes = verts_xyz.astype("<f4").tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_bytes)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(bin_bytes)}
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(verts_xyz.shape[0]),
                "type": "VEC3",
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = j_bytes + b" " * ((4 - len(j_bytes) % 4) % 4)
    b_pad = bin_bytes + b"\x00" * ((4 - len(bin_bytes) % 4) % 4)
    total = 12 + 8 + len(j_pad) + 8 + len(b_pad)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(j_pad), 0x4E4F534A)
        + j_pad
        + struct.pack("<II", len(b_pad), 0x004E4942)
        + b_pad
    )


def test_normalize_glb_to_top_pivot() -> None:
    verts = np.array([[1.0, 2.0, -5.0], [3.0, 4.0, -3.0]], dtype=np.float32)
    glb = _make_minimal_glb(verts)
    out, pivot, sizes = normalize_glb_to_top_pivot(glb)
    assert np.allclose(pivot, [2.0, 4.0, -4.0])
    assert np.allclose(sizes, [2.0, 2.0, 2.0])
    j_len = struct.unpack_from("<I", out, 12)[0]
    gltf = json.loads(out[20 : 20 + j_len].decode("utf-8"))
    acc = gltf["accessors"][0]
    assert np.allclose(acc["max"], [1.0, 0.0, 1.0])


def test_placements_heroes_instances_and_manifest_append(
    tmp_path: Path,
) -> None:
    rgb = np.full((200, 200, 3), np.array([220, 40, 25]), dtype=np.uint8)
    pts = np.zeros((200, 200, 3), dtype=np.float32)
    pts[..., 2] = 30.0
    m1 = np.zeros((200, 200), dtype=np.uint8)
    m1[20:70, 20:50] = 255
    m2 = np.zeros((200, 200), dtype=np.uint8)
    m2[40:70, 120:140] = 255
    dets = [
        DetectedObject(
            "l1", "red paper lantern", 0.9, (20, 20, 50, 70), m1, 1500, 30.0
        ),
        DetectedObject(
            "l2", "red paper lantern", 0.8, (120, 40, 140, 70), m2, 600, 30.0
        ),
    ]
    placements = compute_prop_placements(dets, rgb, pts, focal_px=400.0)
    assert len(placements) == 2
    heroes = select_heroes(placements, num_heroes=1)
    assert heroes[0].det.object_id == "l1"
    records = build_instance_records(
        placements,
        [("objects/hero_lantern_00.glb", heroes[0].aspect, (0.5, 0.8, 0.5))],
    )
    assert len(records) == 2
    scene_json = tmp_path / "scene.json"
    scene_json.write_text(
        json.dumps({"schema_version": 1, "objects": [{"id": "obj_00_car"}]}),
        encoding="utf-8",
    )
    append_instances_to_manifest(tmp_path, records)
    updated = json.loads(scene_json.read_text(encoding="utf-8"))
    assert len(updated["objects"]) == 1  # preserved existing vehicles!
    assert len(updated["instances"]) == 2
