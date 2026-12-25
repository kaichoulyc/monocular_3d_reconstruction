"""Unit and API tests for multi-prompt props, merging, and visibility."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from splat_studio.scene_effects.schema import (
    LightEmitter,
    SceneEffects,
    load_effects,
    save_effects,
)
from splat_studio.scene_objects.lantern_assets import (
    PropExtractResult,
    append_instances_to_manifest,
    build_instance_records,
    compute_prop_placements,
    dedup_cross_prompt_detections,
    merge_props_into_manifest,
    normalize_glb_to_pivot,
    normalize_glb_to_top_pivot,
    parse_prompts,
    prompt_is_hanging_sway,
    prompt_is_light_source,
    prompt_supports_sway,
    remove_manifest_props,
    select_heroes,
    slugify_prompt,
    update_manifest_visibility,
)
from splat_studio.scene_objects.prop_inpaint import CutoutInpaintResult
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


def test_normalize_glb_to_top_and_bottom_pivot() -> None:
    verts = np.array([[1.0, 2.0, -5.0], [3.0, 4.0, -3.0]], dtype=np.float32)
    glb = _make_minimal_glb(verts)
    out, pivot, sizes = normalize_glb_to_top_pivot(glb)
    assert np.allclose(pivot, [2.0, 4.0, -4.0])
    assert np.allclose(sizes, [2.0, 2.0, 2.0])
    j_len = struct.unpack_from("<I", out, 12)[0]
    gltf = json.loads(out[20 : 20 + j_len].decode("utf-8"))
    assert np.allclose(gltf["accessors"][0]["max"], [1.0, 0.0, 1.0])

    out_b, pivot_b, _ = normalize_glb_to_pivot(glb, vertical_anchor="bottom")
    assert np.allclose(pivot_b, [2.0, 2.0, -4.0])
    j_len_b = struct.unpack_from("<I", out_b, 12)[0]
    gltf_b = json.loads(out_b[20 : 20 + j_len_b].decode("utf-8"))
    assert np.allclose(gltf_b["accessors"][0]["min"], [-1.0, 0.0, -1.0])


def test_prompt_helpers_and_gating() -> None:
    assert parse_prompts("Lantern, bench\nlantern, Vending Machine") == (
        "Lantern",
        "bench",
        "Vending Machine",
    )
    assert slugify_prompt("Red Paper Lantern!") == "red_paper_lantern"
    assert prompt_is_light_source("red paper lantern") is True
    assert prompt_is_light_source("wooden bench") is False
    assert prompt_is_hanging_sway("red paper lantern") is True
    assert prompt_is_hanging_sway("festival banner") is True
    assert prompt_is_hanging_sway("tree") is False
    assert prompt_is_hanging_sway("mailbox") is False
    assert prompt_supports_sway("festival banner") is True
    assert prompt_supports_sway("tree") is True
    assert prompt_supports_sway("red paper lantern") is True
    assert prompt_supports_sway("mailbox") is False


def test_dedup_cross_prompt_detections() -> None:
    m1 = np.zeros((40, 40), dtype=np.uint8)
    m1[10:25, 10:25] = 255
    m2 = np.zeros((40, 40), dtype=np.uint8)
    m2[11:25, 10:25] = 255  # high IoU overlap with m1
    m3 = np.zeros((40, 40), dtype=np.uint8)
    m3[26:38, 26:38] = 255
    dets = [
        DetectedObject("a", "lantern", 0.6, (10, 10, 25, 25), m1, 225, 10.0),
        DetectedObject("b", "lamp", 0.9, (10, 11, 25, 25), m2, 210, 10.0),
        DetectedObject("c", "bench", 0.7, (26, 26, 38, 38), m3, 144, 10.0),
    ]
    kept = dedup_cross_prompt_detections(dets, iou_thresh=0.55)
    assert [d.object_id for d in kept] == ["b", "c"]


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


def test_additive_merge_visibility_and_remove(tmp_path: Path) -> None:
    scene_json = tmp_path / "scene.json"
    scene_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "objects": [{"id": "obj_00_car", "label": "car"}],
                "instances": [],
            }
        ),
        encoding="utf-8",
    )
    masks_dir = tmp_path / "prop_masks"
    masks_dir.mkdir()
    (masks_dir / "prop_bench_000.png").write_bytes(b"png")
    save_effects(
        tmp_path,
        SceneEffects(
            lights=(
                LightEmitter(id="l1", source_label="auto_prop:lantern"),
                LightEmitter(id="m1", source_label="manual"),
            )
        ),
    )

    merge_props_into_manifest(
        tmp_path,
        [
            {
                "id": "prop_bench_000",
                "label": "bench",
                "prompt": "bench",
                "prompt_slug": "bench",
                "source": "prompt",
                "mask_file": "prop_masks/prop_bench_000.png",
                "visible": True,
                "display": "mesh",
            }
        ],
        [
            {
                "id": "prop_lantern_000",
                "label": "lantern",
                "prompt": "lantern",
                "prompt_slug": "lantern",
                "source": "prompt",
                "visible": True,
                "display": "mesh",
            }
        ],
        replaced_slugs={"bench", "lantern"},
    )
    # Second run adds mailbox without removing bench or lantern or car
    merge_props_into_manifest(
        tmp_path,
        [
            {
                "id": "prop_mailbox_000",
                "label": "mailbox",
                "prompt": "mailbox",
                "prompt_slug": "mailbox",
                "source": "prompt",
                "visible": True,
                "display": "mesh",
            }
        ],
        [],
        replaced_slugs={"mailbox"},
    )
    data = json.loads(scene_json.read_text(encoding="utf-8"))
    assert [o["id"] for o in data["objects"]] == [
        "obj_00_car",
        "prop_bench_000",
        "prop_mailbox_000",
    ]
    assert [i["id"] for i in data["instances"]] == ["prop_lantern_000"]

    changed = update_manifest_visibility(
        tmp_path, {"prop_bench_000": "off", "prop_lantern_000": "splat"}
    )
    assert changed == 2
    data = json.loads(scene_json.read_text(encoding="utf-8"))
    assert data["objects"][1]["visible"] is False
    assert data["objects"][1]["display"] == "off"
    assert data["instances"][0]["display"] == "splat"

    rem = remove_manifest_props(tmp_path, prompt="lantern")
    assert rem["removed_count"] == 1
    fx = load_effects(tmp_path)
    assert [e.id for e in fx.lights] == ["m1"]

    rem_b = remove_manifest_props(tmp_path, ids=["prop_bench_000"])
    assert rem_b["removed_count"] == 1
    assert not (masks_dir / "prop_bench_000.png").exists()


def test_props_api_routes(tmp_path: Path) -> None:
    from splat_studio.server import app

    autosave_dir = tmp_path / "autosave" / "demo_scene"
    hybrid_dir = autosave_dir / "hybrid"
    hybrid_dir.mkdir(parents=True)
    (autosave_dir / "source.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (hybrid_dir / "scene.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "camera": {"focal_px": 500, "image_hw": [100, 100]},
                "street_ply": "street_3dgs.ply",
                "objects": [
                    {
                        "id": "prop_bench_000",
                        "label": "bench",
                        "prompt": "bench",
                        "prompt_slug": "bench",
                        "source": "prompt",
                        "display": "mesh",
                        "visible": True,
                    }
                ],
                "instances": [],
            }
        ),
        encoding="utf-8",
    )
    fake_res = PropExtractResult(
        objects_added=({"id": "prop_sign_000"},),
        instances_added=(),
        total_prompt_items=1,
        cutout_result=None,
    )
    fake_cut = CutoutInpaintResult(
        cutout_ids=("prop_bench_000",),
        removed_splats=12,
        added_splats=18,
        total_street_splats=106,
        street_rev=1,
        street_has_backup=True,
    )
    from concurrent.futures import ThreadPoolExecutor

    client = TestClient(app)
    with ThreadPoolExecutor(max_workers=1) as pool:
        app.state.pool = pool
        try:
            with patch(
                "splat_studio.scene_effects.routes._repo_root",
                return_value=tmp_path,
            ):
                with patch(
                    "splat_studio.scene_effects.routes.extract_props_bundle",
                    return_value=fake_res,
                ):
                    r = client.post(
                        "/api/scenes/autosave:demo_scene/effects/extract-props",
                        json={"prompts": ["sign", "bench"], "mode": "unique"},
                    )
                    assert r.status_code == 200
                    assert r.json()["objects_added"] == 1

                rv = client.patch(
                    "/api/scenes/autosave:demo_scene/props/visibility",
                    json={"updates": {"prop_bench_000": "off"}},
                )
                assert rv.status_code == 200
                assert rv.json()["updated"] == 1

                with patch(
                    "splat_studio.scene_effects.routes.apply_prop_cutout_inpaint",
                    return_value=fake_cut,
                ):
                    rc = client.post(
                        "/api/scenes/autosave:demo_scene/props/cutout-inpaint",
                        json={},
                    )
                    assert rc.status_code == 200
                    assert rc.json()["removed_splats"] == 12

                rr = client.post(
                    "/api/scenes/autosave:demo_scene/props/remove",
                    json={"prompt": "bench"},
                )
                assert rr.status_code == 200
                assert rr.json()["removed_count"] == 1

                with patch(
                    "splat_studio.scene_effects.routes.restore_street_from_backup",
                    return_value=fake_cut,
                ):
                    rs = client.post(
                        "/api/scenes/autosave:demo_scene/props/restore-street"
                    )
                    assert rs.status_code == 200
                    assert rs.json()["street_has_backup"] is True
        finally:
            if hasattr(app.state, "pool"):
                delattr(app.state, "pool")
