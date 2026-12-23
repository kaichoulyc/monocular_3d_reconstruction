"""Scene effects & animations package for Hybrid 3D scenes."""

from splat_studio.scene_effects.schema import (
    EFFECTS_SCHEMA_VERSION,
    LightEmitter,
    MistEffect,
    SceneEffects,
    SkyEffect,
    WaterEffect,
    load_effects,
    save_effects,
)

__all__ = [
    "EFFECTS_SCHEMA_VERSION",
    "LightEmitter",
    "MistEffect",
    "SceneEffects",
    "SkyEffect",
    "WaterEffect",
    "load_effects",
    "save_effects",
]
