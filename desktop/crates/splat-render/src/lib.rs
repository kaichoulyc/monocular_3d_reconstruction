//! Headless and interactive `wgpu` SuperSplat-parity 3D Gaussian splat renderer,
//! native Hybrid 3D viewer, depth sorter, and camera controller.

pub mod camera;
pub mod hybrid;
pub mod hybrid_types;
pub mod point_cloud;
pub mod point_cloud_types;
pub mod renderer;
pub mod sort;
pub mod splat_morph;

pub use camera::{
    apply_axis_preset, center_depth, clamp_dpr, clamp_pan, clamp_scene_tilt, clamp_tilt,
    clamp_zoom, compute_fly_to_pose, fit_scale, fly_move_free_camera, framed_camera_pose,
    framed_to_free, free_orbit_camera_pose, free_to_framed, max_tilt_angle, pan_free_camera,
    view_direction, world_to_camera_matrix, wrap_angle_delta, zoom_around_point, AxisPreset,
    CameraMode, CameraPose, CameraState, FreeCameraState, BG_CLEAR_COLOR, BG_CLEAR_RGBA, MAX_DPR,
    MAX_FREE_PITCH, MAX_TILT, MAX_ZOOM, MIN_ZOOM, TILT_COVERAGE,
};
pub use hybrid::{
    beam_direction_cv, build_fx_geometry_for_test, default_sway_params, is_default_wind_type,
    is_hanging_sway_type, is_light_prop_type, is_object_wind_enabled, normalize_object_type_key,
    HybridItemState, HybridRenderSnapshot, HybridRenderer, ProjectedTag, GROUND_SWAY_KEYWORDS,
    HANGING_SWAY_KEYWORDS, LIGHT_PROP_KEYWORDS,
};
pub use hybrid_types::{
    cv_to_gltf_pos, gltf_to_cv_pos, resolve_initial_display, CameraKeyframeData, CameraMotionData,
    HybridInstanceMeta, HybridObjectMeta, HybridSceneManifest, HybridShading, HybridViewMode,
    IntroTransitionMode, LightEmitter, MistEffect, ObjectDisplayMode, OutroTransitionMode,
    OverlayTransitionData, SceneEffects, WaterEffect, DEFAULT_BOOKEND_PRESET_NAME,
    DEFAULT_LOOP_DURATION_S, EFFECTS_SCHEMA_VERSION,
};
pub use point_cloud::{PointCloudFrameParams, PointCloudRenderer};
pub use point_cloud_types::{
    builtin_point_cloud_presets, DecimateParams, LeakParams, ModifierSlot, MorphParams,
    MotionEnvelope, NoiseParams, PointCloudBlendMode, PointCloudModifierKind, PointCloudPreset,
    PointCloudPresetStore, PointStyleConfig, PresetStoreError, StaggerMode, WindParams,
    DEFAULT_POINT_BUDGET, DEFAULT_POINT_CLOUD_PRESET_NAME, MAX_MODIFIER_SLOTS, MAX_POINT_BUDGET,
    MIN_POINT_BUDGET,
};
pub use renderer::{
    create_headless_device, opencv_look_at_rot, RenderError, SplatFxLight, SplatRenderer,
    SplatWaterUniforms,
};
pub use sort::{
    camera_pos_changed, sort_splats_depth, view_dir_changed, AsyncSplatSorter, SortScratch,
};
pub use splat_morph::{PreviewBudgetCap, SplatMorphFrameParams, SplatMorphRenderer};
