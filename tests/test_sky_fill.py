"""Unit tests for Phase 1 sky dome synthesis, manifest, and effects schema."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from splat_studio.scene_effects.manifest import (
    EnsureManifestRequest,
    ensure_hybrid_manifest,
    read_camera_meta_from_scene,
)
from splat_studio.scene_effects.schema import (
    LightEmitter,
    MistEffect,
    SceneEffects,
    SkyEffect,
    WaterEffect,
    load_effects,
    save_effects,
    scene_effects_from_dict,
)
from splat_studio.scene_effects.sky_fill import (
    _compute_clip_depth,
    _filter_upper_sky,
    build_sky_effect_from_arrays,
)


def test_effects_schema_roundtrip(tmp_path: Path) -> None:
    fx = SceneEffects(
        loop_duration_s=6.0,
        wind_sway=0.8,
        light_boost=1.6,
        sky=SkyEffect(
            enabled=True,
            texture_file="sky_dome.jpg",
            mask_file="sky_mask.png",
            clip_depth_m=95.0,
        ),
        lights=(
            LightEmitter(
                id="lamp_01",
                kind="lantern",
                preset="lantern_flicker",
                position_cv=(1.0, -2.0, 42.0),
                color_rgb=(1.0, 0.3, 0.1),
                cone=True,
                cone_yaw_deg=-24.0,
                cone_pitch_deg=8.0,
                ray_intensity=1.75,
            ),
        ),
        water=WaterEffect(
            enabled=True,
            preset="waterfall_cascade",
            flow_map_file="flow_map.png",
        ),
        mist=MistEffect(enabled=True, density=0.4),
    )
    save_effects(tmp_path, fx)
    loaded = load_effects(tmp_path)
    assert loaded.loop_duration_s == 6.0
    assert loaded.light_boost == 1.6
    assert loaded.sky.enabled is True
    assert loaded.sky.clip_depth_m == 95.0
    assert len(loaded.lights) == 1
    assert loaded.lights[0].id == "lamp_01"
    assert loaded.lights[0].cone_yaw_deg == -24.0
    assert loaded.lights[0].cone_pitch_deg == 8.0
    assert loaded.lights[0].ray_intensity == 1.75
    assert loaded.water.preset == "waterfall_cascade"
    assert loaded.mist.enabled is True


def test_effects_schema_legacy_defaults() -> None:
    legacy = {
        "schema_version": 1,
        "lights": [
            {
                "id": "car_01",
                "kind": "headlight",
                "preset": "headlight_flare",
                "cone": True,
            }
        ],
    }
    parsed = scene_effects_from_dict(legacy)
    assert parsed.light_boost == 1.0
    assert parsed.lights[0].cone_yaw_deg == 0.0
    assert parsed.lights[0].cone_pitch_deg == 0.0
    assert parsed.lights[0].ray_intensity == 1.0


def test_filter_upper_sky_rejects_bottom_noise() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[:25, :] = True  # real sky
    mask[80:95, 40:60] = True  # lower dark region should be ignored
    cleaned = _filter_upper_sky(mask)
    assert cleaned[:25, :].all()
    assert not cleaned[80:95, 40:60].any()


def test_compute_clip_depth_and_sky_effect_artifacts(tmp_path: Path) -> None:
    rgb = np.full((64, 64, 3), 20, dtype=np.uint8)
    sky_mask = np.zeros((64, 64), dtype=bool)
    sky_mask[:20, :] = True
    depth = np.full((64, 64), 80.0, dtype=np.float32)
    clip = _compute_clip_depth(depth, sky_mask)
    assert clip > 80.0
    fx = build_sky_effect_from_arrays(rgb, sky_mask, depth, rgb, tmp_path)
    assert fx.enabled is True
    assert (tmp_path / "sky_dome.jpg").is_file()
    assert (tmp_path / "sky_mask.png").is_file()
    with Image.open(tmp_path / "sky_mask.png") as im:
        arr = np.asarray(im)
        assert arr.shape == (64, 64)
        assert arr[0, 0] == 255
        assert arr[50, 50] == 0


def test_ensure_hybrid_manifest_creates_minimal_bundle(tmp_path: Path) -> None:
    ply = tmp_path / "scene.ply"
    ply.write_bytes(b"ply")
    hybrid = tmp_path / "hybrid"
    manifest_path = ensure_hybrid_manifest(
        EnsureManifestRequest(
            hybrid_dir=hybrid,
            source_path=None,
            scene_ply=ply,
            focal_px=1200.0,
            image_hw=(800, 600),
            pivot_depth_m=30.0,
        )
    )
    assert manifest_path.is_file()
    assert (hybrid / "street_3dgs.ply").is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["objects"] == []
    assert data["camera"]["focal_px"] == 1200.0
    f, hw, pivot = read_camera_meta_from_scene(hybrid)
    assert f == 1200.0
    assert hw == (800, 600)
    assert pivot == 30.0
