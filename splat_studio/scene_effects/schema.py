"""Versioned schema and persistence helpers for ``hybrid/effects.json``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EFFECTS_SCHEMA_VERSION: int = 1
DEFAULT_LOOP_DURATION_S: float = 4.0
LIGHT_PRESETS: tuple[str, ...] = (
    "lantern_flicker",
    "headlight_flare",
    "taillight_glow",
    "streetlight_shimmer",
    "traffic_blink",
    "steady",
)
WATER_PRESETS: tuple[str, ...] = (
    "calm_lake",
    "rippling_river",
    "waterfall_cascade",
)


@dataclass(frozen=True)
class SkyEffect:
    """Configuration for perspective-matched far sky dome and near-sky clip."""

    enabled: bool = False
    texture_file: str | None = None
    mask_file: str | None = None
    clip_enabled: bool = True
    clip_depth_m: float = 120.0
    horizon_blend: float = 0.25
    drift_speed: float = 0.0
    zenith_rgb: tuple[float, float, float] = (0.04, 0.08, 0.14)
    horizon_rgb: tuple[float, float, float] = (0.08, 0.12, 0.18)


@dataclass(frozen=True)
class LightEmitter:
    """3D light emitter definition in OpenCV camera coordinates."""

    id: str
    kind: str = "lantern"
    preset: str = "lantern_flicker"
    position_cv: tuple[float, float, float] = (0.0, 0.0, 10.0)
    color_rgb: tuple[float, float, float] = (1.0, 0.45, 0.2)
    radius_m: float = 0.8
    intensity: float = 1.0
    amplitude: float = 0.2
    speed: float = 1.0
    phase: float = 0.0
    halo_size: float = 2.0
    cone: bool = False
    cone_length_m: float = 6.0
    cone_angle_rad: float = 0.35
    cone_yaw_deg: float = 0.0
    cone_pitch_deg: float = 0.0
    ray_intensity: float = 1.0
    enabled: bool = True
    source_label: str = "manual"


@dataclass(frozen=True)
class WaterEffect:
    """GPU water animation settings paired with ``flow_map.png``."""

    enabled: bool = False
    preset: str = "rippling_river"
    flow_map_file: str | None = None
    mask_file: str | None = None
    phase_b_ply: str | None = None
    speed: float = 1.0
    amplitude: float = 0.5
    advection_blend: float = 0.75
    shimmer: float = 0.35
    flow_source: str = "slope"


@dataclass(frozen=True)
class MistEffect:
    """Drifting transparent mist planes hovering above calm lakes."""

    enabled: bool = False
    density: float = 0.35
    speed: float = 1.0
    height_offset_m: float = 0.0
    depth_near_m: float = 15.0
    depth_far_m: float = 90.0
    color_rgb: tuple[float, float, float] = (0.82, 0.86, 0.90)


@dataclass(frozen=True)
class SceneEffects:
    """Top-level ``hybrid/effects.json`` document."""

    schema_version: int = EFFECTS_SCHEMA_VERSION
    loop_duration_s: float = DEFAULT_LOOP_DURATION_S
    wind_sway: float = 1.0
    light_boost: float = 1.0
    sky: SkyEffect = field(default_factory=SkyEffect)
    lights: tuple[LightEmitter, ...] = ()
    water: WaterEffect = field(default_factory=WaterEffect)
    mist: MistEffect = field(default_factory=MistEffect)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "loop_duration_s": self.loop_duration_s,
            "wind_sway": self.wind_sway,
            "light_boost": self.light_boost,
            "sky": asdict(self.sky),
            "lights": [asdict(item) for item in self.lights],
            "water": asdict(self.water),
            "mist": asdict(self.mist),
        }


def _tuple3(
    raw: object, default: tuple[float, float, float]
) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return default


def _parse_sky(raw: dict[str, Any] | None) -> SkyEffect:
    if not raw:
        return SkyEffect()
    return SkyEffect(
        enabled=bool(raw.get("enabled", False)),
        texture_file=raw.get("texture_file"),
        mask_file=raw.get("mask_file"),
        clip_enabled=bool(raw.get("clip_enabled", True)),
        clip_depth_m=float(raw.get("clip_depth_m", 120.0)),
        horizon_blend=float(raw.get("horizon_blend", 0.25)),
        drift_speed=float(raw.get("drift_speed", 0.0)),
        zenith_rgb=_tuple3(raw.get("zenith_rgb"), (0.04, 0.08, 0.14)),
        horizon_rgb=_tuple3(raw.get("horizon_rgb"), (0.08, 0.12, 0.18)),
    )


def _parse_light(raw: dict[str, Any], index: int) -> LightEmitter:
    preset = str(raw.get("preset", "lantern_flicker"))
    if preset not in LIGHT_PRESETS:
        preset = "steady"
    return LightEmitter(
        id=str(raw.get("id", f"light_{index:02d}")),
        kind=str(raw.get("kind", "lantern")),
        preset=preset,
        position_cv=_tuple3(raw.get("position_cv"), (0.0, 0.0, 10.0)),
        color_rgb=_tuple3(raw.get("color_rgb"), (1.0, 0.45, 0.2)),
        radius_m=float(raw.get("radius_m", 0.8)),
        intensity=float(raw.get("intensity", 1.0)),
        amplitude=float(raw.get("amplitude", 0.2)),
        speed=float(raw.get("speed", 1.0)),
        phase=float(raw.get("phase", 0.0)),
        halo_size=float(raw.get("halo_size", 2.0)),
        cone=bool(raw.get("cone", False)),
        cone_length_m=float(raw.get("cone_length_m", 6.0)),
        cone_angle_rad=float(raw.get("cone_angle_rad", 0.35)),
        cone_yaw_deg=max(
            -180.0, min(180.0, float(raw.get("cone_yaw_deg", 0.0)))
        ),
        cone_pitch_deg=max(
            -60.0, min(60.0, float(raw.get("cone_pitch_deg", 0.0)))
        ),
        ray_intensity=max(0.0, min(4.0, float(raw.get("ray_intensity", 1.0)))),
        enabled=bool(raw.get("enabled", True)),
        source_label=str(raw.get("source_label", "manual")),
    )


def _parse_water(raw: dict[str, Any] | None) -> WaterEffect:
    if not raw:
        return WaterEffect()
    preset = str(raw.get("preset", "rippling_river"))
    if preset not in WATER_PRESETS:
        preset = "rippling_river"
    return WaterEffect(
        enabled=bool(raw.get("enabled", False)),
        preset=preset,
        flow_map_file=raw.get("flow_map_file"),
        mask_file=raw.get("mask_file"),
        phase_b_ply=raw.get("phase_b_ply"),
        speed=float(raw.get("speed", 1.0)),
        amplitude=float(raw.get("amplitude", 0.5)),
        advection_blend=float(raw.get("advection_blend", 0.75)),
        shimmer=float(raw.get("shimmer", 0.35)),
        flow_source=str(raw.get("flow_source", "slope")),
    )


def _parse_mist(raw: dict[str, Any] | None) -> MistEffect:
    if not raw:
        return MistEffect()
    return MistEffect(
        enabled=bool(raw.get("enabled", False)),
        density=float(raw.get("density", 0.35)),
        speed=float(raw.get("speed", 1.0)),
        height_offset_m=float(raw.get("height_offset_m", 0.0)),
        depth_near_m=float(raw.get("depth_near_m", 15.0)),
        depth_far_m=float(raw.get("depth_far_m", 90.0)),
        color_rgb=_tuple3(raw.get("color_rgb"), (0.82, 0.86, 0.90)),
    )


def scene_effects_from_dict(raw: dict[str, Any]) -> SceneEffects:
    """Parse a JSON dictionary into a validated ``SceneEffects`` instance."""
    raw_lights = raw.get("lights")
    lights: list[LightEmitter] = []
    if isinstance(raw_lights, list):
        for idx, item in enumerate(raw_lights):
            if isinstance(item, dict):
                lights.append(_parse_light(item, idx))
    sky_raw = raw.get("sky")
    water_raw = raw.get("water")
    mist_raw = raw.get("mist")
    return SceneEffects(
        schema_version=int(raw.get("schema_version", EFFECTS_SCHEMA_VERSION)),
        loop_duration_s=max(
            0.5, float(raw.get("loop_duration_s", DEFAULT_LOOP_DURATION_S))
        ),
        wind_sway=max(0.0, float(raw.get("wind_sway", 1.0))),
        light_boost=max(0.1, min(3.0, float(raw.get("light_boost", 1.0)))),
        sky=_parse_sky(sky_raw if isinstance(sky_raw, dict) else None),
        lights=tuple(lights),
        water=_parse_water(water_raw if isinstance(water_raw, dict) else None),
        mist=_parse_mist(mist_raw if isinstance(mist_raw, dict) else None),
    )


def load_effects(hybrid_dir: Path) -> SceneEffects:
    """Load ``effects.json`` from ``hybrid_dir``, returning defaults if absent."""
    target = hybrid_dir / "effects.json"
    if not target.is_file():
        return SceneEffects()
    with target.open("r", encoding="utf-8") as handle:
        raw: object = json.load(handle)
    if not isinstance(raw, dict):
        return SceneEffects()
    return scene_effects_from_dict(raw)


def save_effects(hybrid_dir: Path, effects: SceneEffects) -> Path:
    """Atomically write ``effects.json`` inside ``hybrid_dir``."""
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    target = hybrid_dir / "effects.json"
    tmp = hybrid_dir / "effects.json.tmp"
    encoded = json.dumps(effects.to_dict(), indent=2)
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target
