"""Unit tests for scene effects schema and hybrid manifest helpers."""

from __future__ import annotations

import json
from pathlib import Path

from splat_studio.scene_effects.manifest import (
    EnsureManifestRequest,
    ensure_hybrid_manifest,
    read_camera_meta_from_scene,
)
from splat_studio.scene_effects.schema import (
    CameraKeyframe,
    CameraMotion,
    LightEmitter,
    MistEffect,
    OverlayTransition,
    SceneEffects,
    WaterEffect,
    load_effects,
    save_effects,
    scene_effects_from_dict,
)


def test_effects_schema_roundtrip(tmp_path: Path) -> None:
    fx = SceneEffects(
        loop_duration_s=6.0,
        wind_sway=0.8,
        wind_object_types=("red paper lantern", "tree"),
        light_boost=1.6,
        ray_speed=0.45,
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
                ray_speed=0.25,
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
    raw = json.loads((tmp_path / "effects.json").read_text(encoding="utf-8"))
    assert "sky" not in raw
    loaded = load_effects(tmp_path)
    assert loaded.loop_duration_s == 6.0
    assert loaded.wind_object_types == ("red paper lantern", "tree")
    assert loaded.light_boost == 1.6
    assert loaded.ray_speed == 0.45
    assert len(loaded.lights) == 1
    assert loaded.lights[0].id == "lamp_01"
    assert loaded.lights[0].cone_yaw_deg == -24.0
    assert loaded.lights[0].cone_pitch_deg == 8.0
    assert loaded.lights[0].ray_intensity == 1.75
    assert loaded.lights[0].ray_speed == 0.25
    assert loaded.water.preset == "waterfall_cascade"
    assert loaded.mist.enabled is True


def test_effects_schema_ignores_legacy_sky_key(tmp_path: Path) -> None:
    target = tmp_path / "effects.json"
    target.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "loop_duration_s": 5.0,
                "sky": {"enabled": True, "texture_file": "sky_dome.jpg"},
                "lights": [],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_effects(tmp_path)
    assert loaded.loop_duration_s == 5.0
    save_effects(tmp_path, loaded)
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert "sky" not in saved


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
    assert parsed.ray_speed == 1.0
    assert parsed.wind_object_types is None
    assert parsed.lights[0].cone_yaw_deg == 0.0
    assert parsed.lights[0].cone_pitch_deg == 0.0
    assert parsed.lights[0].ray_intensity == 1.0
    assert parsed.lights[0].ray_speed == 1.0


def test_effects_schema_ray_speed_clamping_and_wind_types() -> None:
    parsed = scene_effects_from_dict(
        {
            "ray_speed": -0.5,
            "wind_object_types": [" Lantern ", "", "TREE", "lantern"],
            "lights": [{"id": "l1", "ray_speed": 9.0}],
        }
    )
    assert parsed.ray_speed == 0.0
    assert parsed.lights[0].ray_speed == 4.0
    assert parsed.wind_object_types == ("lantern", "tree")

    empty = scene_effects_from_dict({"wind_object_types": []})
    assert empty.wind_object_types == ()
    assert empty.to_dict()["wind_object_types"] == []

    auto = scene_effects_from_dict({"wind_object_types": None})
    assert auto.wind_object_types is None
    assert auto.to_dict()["wind_object_types"] is None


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


def test_camera_motion_smoothing_holds_and_overlay_roundtrip(
    tmp_path: Path,
) -> None:
    fx = SceneEffects(
        loop_duration_s=6.0,
        camera_motion=CameraMotion(
            mode="custom_path",
            loop_mode="one_way",
            smoothness=0.75,
            start_hold_s=1.5,
            end_hold_s=2.0,
            overlay_transition=OverlayTransition(
                enabled=True,
                intro_s=1.4,
                outro_enabled=True,
                outro_s=1.1,
            ),
            keyframes=(
                CameraKeyframe(
                    id="kf_1",
                    position=(0.0, 0.0, 0.0),
                    target=(0.0, 0.0, -20.0),
                    fov=45.0,
                ),
            ),
        ),
    )
    save_effects(tmp_path, fx)
    loaded = load_effects(tmp_path)
    cm = loaded.camera_motion
    assert cm.smoothness == 0.75
    assert cm.start_hold_s == 1.5
    assert cm.end_hold_s == 2.0
    assert cm.overlay_transition.enabled is True
    assert cm.overlay_transition.intro_s == 1.4
    assert cm.overlay_transition.outro_enabled is True
    assert cm.overlay_transition.outro_s == 1.1


def test_camera_motion_legacy_defaults_and_clamping() -> None:
    legacy = scene_effects_from_dict(
        {
            "schema_version": 1,
            "camera_motion": {
                "mode": "custom_path",
                "preset": "subtle_drift",
                "intensity": 0.4,
                "loop_mode": "closed",
                "keyframes": [],
            },
        }
    )
    cm = legacy.camera_motion
    assert cm.smoothness == 0.5
    assert cm.start_hold_s == 0.0
    assert cm.end_hold_s == 0.0
    assert cm.overlay_transition.enabled is False
    assert cm.overlay_transition.intro_s == 1.2

    clamped = scene_effects_from_dict(
        {
            "schema_version": 1,
            "camera_motion": {
                "smoothness": 2.5,
                "start_hold_s": -1.0,
                "end_hold_s": 50.0,
                "overlay_transition": {
                    "enabled": True,
                    "intro_s": 0.05,
                    "outro_enabled": True,
                    "outro_s": 99.0,
                },
            },
        }
    )
    assert clamped.camera_motion.smoothness == 1.0
    assert clamped.camera_motion.start_hold_s == 0.0
    assert clamped.camera_motion.end_hold_s == 10.0
    assert clamped.camera_motion.overlay_transition.intro_s == 0.2
    assert clamped.camera_motion.overlay_transition.outro_s == 6.0
