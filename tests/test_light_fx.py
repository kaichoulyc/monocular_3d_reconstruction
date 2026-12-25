"""Unit tests for Phase 2 light emitter peak extraction & deduplication."""

from __future__ import annotations

import numpy as np

from splat_studio.scene_effects.lights import (
    _deduplicate_emitters,
    extract_peaks_from_masks,
)
from splat_studio.scene_effects.schema import LightEmitter


def test_extract_peaks_unprojects_headlight_and_lantern() -> None:
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    rgb[40:50, 20:30] = np.array([255, 250, 230], dtype=np.uint8)  # headlight
    rgb[20:30, 70:80] = np.array([240, 40, 20], dtype=np.uint8)  # red lantern
    depth = np.full((100, 100), 25.0, dtype=np.float32)
    h_mask = np.zeros((100, 100), dtype=bool)
    h_mask[38:52, 18:32] = True
    l_mask = np.zeros((100, 100), dtype=bool)
    l_mask[18:32, 68:82] = True

    lights = extract_peaks_from_masks(
        rgb,
        depth,
        {"headlight": h_mask, "lantern": l_mask},
        focal_px=200.0,
    )
    by_kind = {item.kind: item for item in lights}
    assert "headlight" in by_kind
    assert "lantern" in by_kind
    assert by_kind["headlight"].preset == "headlight_flare"
    assert by_kind["headlight"].cone is True
    assert by_kind["headlight"].cone_length_m >= 10.0
    assert by_kind["headlight"].ray_intensity >= 1.0
    assert by_kind["headlight"].amplitude >= 0.3
    assert by_kind["lantern"].preset == "lantern_flicker"
    assert by_kind["lantern"].amplitude >= 0.3
    assert by_kind["lantern"].halo_size >= 2.5
    assert by_kind["lantern"].position_cv[0] > 0.0
    assert by_kind["headlight"].position_cv[0] < 0.0


def test_deduplicate_emitters_merges_close_same_kind() -> None:
    a = LightEmitter(id="l1", kind="lantern", position_cv=(1.0, 0.0, 20.0))
    b = LightEmitter(id="l2", kind="lantern", position_cv=(1.1, 0.0, 20.0))
    c = LightEmitter(id="l3", kind="headlight", position_cv=(1.05, 0.0, 20.0))
    kept = _deduplicate_emitters([a, b, c])
    assert [k.id for k in kept] == ["l1", "l3"]


def test_camera_motion_schema_roundtrip() -> None:
    """Camera motion presets and keyframes round-trip through effects JSON."""
    from splat_studio.scene_effects.schema import (
        CameraKeyframe,
        CameraMotion,
        SceneEffects,
        scene_effects_from_dict,
    )

    fx = SceneEffects(
        loop_duration_s=6.0,
        camera_motion=CameraMotion(
            mode="custom_path",
            preset="gentle_arc",
            intensity=0.4,
            loop_mode="closed",
            keyframes=(
                CameraKeyframe(
                    id="kf_1",
                    position=(0.0, 0.0, 0.0),
                    target=(0.0, 0.0, -20.0),
                    fov=45.0,
                ),
                CameraKeyframe(
                    id="kf_2",
                    position=(2.0, 0.5, -1.0),
                    target=(0.0, 0.0, -20.0),
                    fov=40.0,
                ),
            ),
        ),
    )
    loaded = scene_effects_from_dict(fx.to_dict())
    assert loaded.camera_motion == fx.camera_motion
