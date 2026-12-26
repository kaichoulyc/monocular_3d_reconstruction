"""Unit tests for Path 1 point-cloud fields in OverlayTransition schema."""

from __future__ import annotations

from pathlib import Path

from splat_studio.scene_effects.schema import (
    INTRO_MODES,
    OUTRO_MODES,
    load_effects,
    save_effects,
    scene_effects_from_dict,
)


def test_overlay_transition_mode_constants() -> None:
    """Verify exact allowed intro and outro mode tuples."""
    assert INTRO_MODES == (
        "none",
        "photo",
        "point_cloud",
        "photo_to_point_cloud",
    )
    assert OUTRO_MODES == ("none", "photo", "point_cloud")


def test_overlay_transition_round_trips_point_cloud_fields(
    tmp_path: Path,
) -> None:
    """Round-trip all new OverlayTransition fields through effects.json."""
    raw = {
        "camera_motion": {
            "overlay_transition": {
                "enabled": True,
                "intro_s": 1.5,
                "outro_enabled": True,
                "outro_s": 1.8,
                "intro_mode": "photo_to_point_cloud",
                "outro_mode": "point_cloud",
                "photo_to_cloud_s": 0.9,
                "point_cloud_preset": "Heritage Leak",
                "point_cloud_continuous_leak": True,
            }
        }
    }
    fx = scene_effects_from_dict(raw)
    save_effects(tmp_path, fx)
    loaded = load_effects(tmp_path)
    ov = loaded.camera_motion.overlay_transition
    assert ov.intro_mode == "photo_to_point_cloud"
    assert ov.outro_mode == "point_cloud"
    assert ov.photo_to_cloud_s == 0.9
    assert ov.point_cloud_preset == "Heritage Leak"
    assert ov.point_cloud_continuous_leak is True


def test_legacy_overlay_transition_defaults_without_new_keys() -> None:
    """Derive intro_mode/outro_mode from legacy flags when absent."""
    fx = scene_effects_from_dict(
        {
            "camera_motion": {
                "overlay_transition": {
                    "enabled": True,
                    "outro_enabled": True,
                }
            }
        }
    )
    ov = fx.camera_motion.overlay_transition
    assert ov.intro_mode == "photo"
    assert ov.outro_mode == "photo"
    assert ov.photo_to_cloud_s == 1.0
    assert ov.point_cloud_preset == "Depth Desat Morph"
    assert ov.point_cloud_continuous_leak is False

    fx_off = scene_effects_from_dict(
        {
            "camera_motion": {
                "overlay_transition": {
                    "enabled": False,
                    "outro_enabled": False,
                }
            }
        }
    )
    ov_off = fx_off.camera_motion.overlay_transition
    assert ov_off.intro_mode == "none"
    assert ov_off.outro_mode == "none"


def test_overlay_transition_invalid_modes_and_clamping() -> None:
    """Invalid modes derive from flags; photo_to_cloud_s is clamped."""
    fx = scene_effects_from_dict(
        {
            "camera_motion": {
                "overlay_transition": {
                    "enabled": True,
                    "outro_enabled": False,
                    "intro_mode": "unknown_mode",
                    "outro_mode": "",
                    "photo_to_cloud_s": 12.0,
                    "point_cloud_preset": "",
                    "point_cloud_continuous_leak": 1,
                }
            }
        }
    )
    ov = fx.camera_motion.overlay_transition
    assert ov.intro_mode == "photo"
    assert ov.outro_mode == "none"
    assert ov.photo_to_cloud_s == 6.0
    assert ov.point_cloud_preset == "Depth Desat Morph"
    assert ov.point_cloud_continuous_leak is True

    fx_low = scene_effects_from_dict(
        {
            "camera_motion": {
                "overlay_transition": {
                    "photo_to_cloud_s": 0.01,
                    "point_cloud_preset": None,
                }
            }
        }
    )
    ov_low = fx_low.camera_motion.overlay_transition
    assert ov_low.photo_to_cloud_s == 0.2
    assert ov_low.point_cloud_preset == "Depth Desat Morph"
