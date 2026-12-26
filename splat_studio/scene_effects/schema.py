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
CAMERA_MOTION_MODES: tuple[str, ...] = ("preset", "custom_path")
CAMERA_MOTION_PRESETS: tuple[str, ...] = (
    "subtle_drift",
    "living_still",
    "slow_push",
    "gentle_arc",
    "ken_burns",
)
CAMERA_LOOP_MODES: tuple[str, ...] = ("ping_pong", "closed", "one_way")
INTRO_MODES: tuple[str, ...] = (
    "none",
    "photo",
    "point_cloud",
    "photo_to_point_cloud",
)
OUTRO_MODES: tuple[str, ...] = ("none", "photo", "point_cloud")
DEFAULT_POINT_CLOUD_PRESET: str = "Depth Desat Morph"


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
    ray_speed: float = 1.0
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
class CameraKeyframe:
    """Single camera keyframe in glTF Y-up world coordinates."""

    id: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target: tuple[float, float, float] = (0.0, 0.0, -20.0)
    fov: float = 45.0


@dataclass(frozen=True)
class OverlayTransition:
    """Photo and point-cloud overlay transition settings for exported video."""

    enabled: bool = False
    intro_s: float = 1.2
    outro_enabled: bool = False
    outro_s: float = 1.2
    intro_mode: str = ""
    outro_mode: str = ""
    photo_to_cloud_s: float = 1.0
    point_cloud_preset: str = DEFAULT_POINT_CLOUD_PRESET
    point_cloud_continuous_leak: bool = False

    def __post_init__(self) -> None:
        """Normalize unset or invalid intro/outro modes from legacy flags."""
        object.__setattr__(
            self,
            "intro_mode",
            _resolve_transition_mode(
                self.intro_mode, INTRO_MODES, self.enabled
            ),
        )
        object.__setattr__(
            self,
            "outro_mode",
            _resolve_transition_mode(
                self.outro_mode, OUTRO_MODES, self.outro_enabled
            ),
        )


@dataclass(frozen=True)
class CameraMotion:
    """Camera animation preset or custom keyframe spline settings."""

    mode: str = "preset"
    preset: str = "subtle_drift"
    intensity: float = 0.35
    loop_mode: str = "ping_pong"
    smoothness: float = 0.5
    start_hold_s: float = 0.0
    end_hold_s: float = 0.0
    overlay_transition: OverlayTransition = field(
        default_factory=OverlayTransition
    )
    keyframes: tuple[CameraKeyframe, ...] = ()


@dataclass(frozen=True)
class SceneEffects:
    """Top-level ``hybrid/effects.json`` document."""

    schema_version: int = EFFECTS_SCHEMA_VERSION
    loop_duration_s: float = DEFAULT_LOOP_DURATION_S
    wind_sway: float = 1.0
    wind_object_types: tuple[str, ...] | None = None
    light_boost: float = 1.0
    ray_speed: float = 1.0
    lights: tuple[LightEmitter, ...] = ()
    water: WaterEffect = field(default_factory=WaterEffect)
    mist: MistEffect = field(default_factory=MistEffect)
    camera_motion: CameraMotion = field(default_factory=CameraMotion)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "loop_duration_s": self.loop_duration_s,
            "wind_sway": self.wind_sway,
            "wind_object_types": (
                None
                if self.wind_object_types is None
                else list(self.wind_object_types)
            ),
            "light_boost": self.light_boost,
            "ray_speed": self.ray_speed,
            "lights": [asdict(item) for item in self.lights],
            "water": asdict(self.water),
            "mist": asdict(self.mist),
            "camera_motion": asdict(self.camera_motion),
        }


def _tuple3(
    raw: object, default: tuple[float, float, float]
) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return default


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
        ray_speed=max(0.0, min(4.0, float(raw.get("ray_speed", 1.0)))),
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


def _parse_keyframe(raw: dict[str, Any], index: int) -> CameraKeyframe:
    fov = max(5.0, min(140.0, float(raw.get("fov", 45.0))))
    return CameraKeyframe(
        id=str(raw.get("id", f"kf_{index + 1:02d}")),
        position=_tuple3(raw.get("position"), (0.0, 0.0, 0.0)),
        target=_tuple3(raw.get("target"), (0.0, 0.0, -20.0)),
        fov=fov,
    )


def _clamp_float(raw: object, default: float, lo: float, hi: float) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(lo, min(hi, float(raw)))
    if isinstance(raw, str):
        try:
            return max(lo, min(hi, float(raw)))
        except ValueError:
            return default
    return default


def _resolve_transition_mode(
    raw_mode: object,
    allowed: tuple[str, ...],
    legacy_enabled: bool,
) -> str:
    if isinstance(raw_mode, str) and raw_mode in allowed:
        return raw_mode
    return "photo" if legacy_enabled else "none"


def _parse_point_cloud_preset(raw_preset: object) -> str:
    if isinstance(raw_preset, str) and raw_preset.strip():
        return raw_preset
    return DEFAULT_POINT_CLOUD_PRESET


def _parse_overlay_transition(raw: dict[str, Any] | None) -> OverlayTransition:
    if raw is None:
        return OverlayTransition()
    enabled = bool(raw.get("enabled", False))
    outro_enabled = bool(raw.get("outro_enabled", False))
    return OverlayTransition(
        enabled=enabled,
        intro_s=_clamp_float(raw.get("intro_s"), 1.2, 0.2, 6.0),
        outro_enabled=outro_enabled,
        outro_s=_clamp_float(raw.get("outro_s"), 1.2, 0.2, 6.0),
        intro_mode=_resolve_transition_mode(
            raw.get("intro_mode"), INTRO_MODES, enabled
        ),
        outro_mode=_resolve_transition_mode(
            raw.get("outro_mode"), OUTRO_MODES, outro_enabled
        ),
        photo_to_cloud_s=_clamp_float(
            raw.get("photo_to_cloud_s"), 1.0, 0.2, 6.0
        ),
        point_cloud_preset=_parse_point_cloud_preset(
            raw.get("point_cloud_preset")
        ),
        point_cloud_continuous_leak=bool(
            raw.get("point_cloud_continuous_leak", False)
        ),
    )


def _parse_camera_motion(raw: dict[str, Any] | None) -> CameraMotion:
    if not raw:
        return CameraMotion()
    mode = str(raw.get("mode", "preset"))
    if mode not in CAMERA_MOTION_MODES:
        mode = "preset"
    preset = str(raw.get("preset", "subtle_drift"))
    if preset not in CAMERA_MOTION_PRESETS:
        preset = "subtle_drift"
    loop_mode = str(raw.get("loop_mode", "ping_pong"))
    if loop_mode not in CAMERA_LOOP_MODES:
        loop_mode = "ping_pong"
    ov_raw = raw.get("overlay_transition")
    raw_kfs = raw.get("keyframes")
    kfs: list[CameraKeyframe] = []
    if isinstance(raw_kfs, (list, tuple)):
        for idx, item in enumerate(raw_kfs):
            if isinstance(item, dict):
                kfs.append(_parse_keyframe(item, idx))
    return CameraMotion(
        mode=mode,
        preset=preset,
        intensity=_clamp_float(raw.get("intensity"), 0.35, 0.0, 1.0),
        loop_mode=loop_mode,
        smoothness=_clamp_float(raw.get("smoothness"), 0.5, 0.0, 1.0),
        start_hold_s=_clamp_float(raw.get("start_hold_s"), 0.0, 0.0, 10.0),
        end_hold_s=_clamp_float(raw.get("end_hold_s"), 0.0, 0.0, 10.0),
        overlay_transition=_parse_overlay_transition(
            ov_raw if isinstance(ov_raw, dict) else None
        ),
        keyframes=tuple(kfs),
    )


def _parse_wind_object_types(raw: object) -> tuple[str, ...] | None:
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        key = str(item).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return tuple(out)


def scene_effects_from_dict(raw: dict[str, Any]) -> SceneEffects:
    """Parse a JSON dictionary into a validated ``SceneEffects`` instance."""
    raw_lights = raw.get("lights")
    lights: list[LightEmitter] = []
    if isinstance(raw_lights, list):
        for idx, item in enumerate(raw_lights):
            if isinstance(item, dict):
                lights.append(_parse_light(item, idx))
    water_raw = raw.get("water")
    mist_raw = raw.get("mist")
    cam_raw = raw.get("camera_motion")
    return SceneEffects(
        schema_version=int(raw.get("schema_version", EFFECTS_SCHEMA_VERSION)),
        loop_duration_s=max(
            0.5, float(raw.get("loop_duration_s", DEFAULT_LOOP_DURATION_S))
        ),
        wind_sway=max(0.0, float(raw.get("wind_sway", 1.0))),
        wind_object_types=_parse_wind_object_types(
            raw.get("wind_object_types")
        ),
        light_boost=max(0.1, min(3.0, float(raw.get("light_boost", 1.0)))),
        ray_speed=max(0.0, min(4.0, float(raw.get("ray_speed", 1.0)))),
        lights=tuple(lights),
        water=_parse_water(water_raw if isinstance(water_raw, dict) else None),
        mist=_parse_mist(mist_raw if isinstance(mist_raw, dict) else None),
        camera_motion=_parse_camera_motion(
            cam_raw if isinstance(cam_raw, dict) else None
        ),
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
