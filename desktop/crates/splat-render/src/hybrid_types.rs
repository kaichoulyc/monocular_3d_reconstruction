//! Serde data models matching `hybrid/scene.json` and `splat_studio/scene_effects/schema.py`.

use serde::{Deserialize, Serialize};

pub const EFFECTS_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_LOOP_DURATION_S: f32 = 4.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HybridViewMode {
    #[default]
    Hybrid,
    Meshes,
    Street,
    Fused,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HybridShading {
    #[default]
    Unlit,
    Lit,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ObjectDisplayMode {
    #[default]
    Mesh,
    Splat,
    Off,
}

impl ObjectDisplayMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Splat => "splat",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridCameraMeta {
    #[serde(default)]
    pub fov_y_deg: Option<f32>,
    #[serde(default)]
    pub focal_px: Option<f32>,
    #[serde(default)]
    pub image_hw: Option<[u32; 2]>,
    #[serde(default)]
    pub pivot_depth_m: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridSceneManifest {
    #[serde(default)]
    pub street_rev: Option<u64>,
    #[serde(default)]
    pub camera: Option<HybridCameraMeta>,
    #[serde(default)]
    pub street_ply: Option<String>,
    #[serde(default)]
    pub fused_ply: Option<String>,
    #[serde(default)]
    pub image_hw: Option<[u32; 2]>,
    #[serde(default)]
    pub focal_px: Option<f32>,
    #[serde(default)]
    pub objects: Vec<HybridObjectMeta>,
    #[serde(default)]
    pub instances: Vec<HybridInstanceMeta>,
    #[serde(default)]
    pub street_has_backup: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridObjectMeta {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub prompt_slug: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default, alias = "glb_file")]
    pub glb: Option<String>,
    #[serde(default, alias = "splat_file")]
    pub splat_ply: Option<String>,
    #[serde(default)]
    pub mask_file: Option<String>,
    #[serde(default)]
    pub depth_m: f32,
    #[serde(default)]
    pub visible: Option<bool>,
    #[serde(default)]
    pub display: Option<String>,
    #[serde(default, alias = "cutout")]
    pub cutout_applied: bool,
    #[serde(default)]
    pub pivot: Option<String>,
    #[serde(default)]
    pub axis_long: Option<[f32; 3]>,
    #[serde(default)]
    pub z_front: Option<f32>,
    #[serde(default)]
    pub sway_amp: Option<f32>,
    #[serde(default)]
    pub sway_phase: Option<f32>,
    #[serde(default)]
    pub tint_rgb: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridInstanceMeta {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub prompt_slug: Option<String>,
    #[serde(default, alias = "hero_glb")]
    pub glb: Option<String>,
    #[serde(default, alias = "splat_file")]
    pub splat_ply: Option<String>,
    #[serde(default)]
    pub mask_file: Option<String>,
    #[serde(default)]
    pub position_cv: [f32; 3],
    #[serde(default)]
    pub position_gltf: Option<[f32; 3]>,
    #[serde(
        default = "default_scale_vec3",
        deserialize_with = "deserialize_scale_vec3"
    )]
    pub scale: [f32; 3],
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub rotation_y: Option<f32>,
    #[serde(default)]
    pub depth_m: f32,
    #[serde(default)]
    pub visible: Option<bool>,
    #[serde(default)]
    pub display: Option<String>,
    #[serde(default)]
    pub pivot: Option<String>,
    #[serde(default)]
    pub tint_rgb: Option<[f32; 3]>,
    #[serde(default)]
    pub sway_amp: Option<f32>,
    #[serde(default)]
    pub sway_phase: Option<f32>,
    #[serde(default, alias = "cutout")]
    pub cutout_applied: bool,
}

/// Resolve the initial object display mode from `scene.json`'s `display` and `visible` fields.
pub fn resolve_initial_display(display: Option<&str>, visible: Option<bool>) -> ObjectDisplayMode {
    if let Some(trimmed) = display.map(str::trim).filter(|s| !s.is_empty()) {
        if trimmed.eq_ignore_ascii_case("splat") {
            ObjectDisplayMode::Splat
        } else if trimmed.eq_ignore_ascii_case("off") {
            ObjectDisplayMode::Off
        } else {
            ObjectDisplayMode::Mesh
        }
    } else if visible == Some(false) {
        ObjectDisplayMode::Off
    } else {
        ObjectDisplayMode::Mesh
    }
}

fn deserialize_scale_vec3<'de, D>(deserializer: D) -> Result<[f32; 3], D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ScaleVal {
        Scalar(f32),
        Vec3([f32; 3]),
    }
    let sanitize = |v: f32| if v.is_finite() { v } else { 1.0 };
    match ScaleVal::deserialize(deserializer)? {
        ScaleVal::Scalar(s) => {
            let v = sanitize(s);
            Ok([v, v, v])
        }
        ScaleVal::Vec3(v) => Ok([sanitize(v[0]), sanitize(v[1]), sanitize(v[2])]),
    }
}

fn default_scale_vec3() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_loop_duration() -> f32 {
    DEFAULT_LOOP_DURATION_S
}

fn default_schema_version() -> u32 {
    EFFECTS_SCHEMA_VERSION
}

fn default_light_pos() -> [f32; 3] {
    [0.0, 0.0, 10.0]
}

fn default_light_color() -> [f32; 3] {
    [1.0, 0.45, 0.2]
}

fn default_mist_color() -> [f32; 3] {
    [0.82, 0.86, 0.90]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightEmitter {
    pub id: String,
    #[serde(default = "default_lantern")]
    pub kind: String,
    #[serde(default = "default_light_preset")]
    pub preset: String,
    #[serde(default = "default_light_pos")]
    pub position_cv: [f32; 3],
    #[serde(default = "default_light_color")]
    pub color_rgb: [f32; 3],
    #[serde(default = "default_08")]
    pub radius_m: f32,
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default = "default_02")]
    pub amplitude: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default)]
    pub phase: f32,
    #[serde(default = "default_20")]
    pub halo_size: f32,
    #[serde(default)]
    pub cone: bool,
    #[serde(default = "default_60")]
    pub cone_length_m: f32,
    #[serde(default = "default_035")]
    pub cone_angle_rad: f32,
    #[serde(default)]
    pub cone_yaw_deg: f32,
    #[serde(default)]
    pub cone_pitch_deg: f32,
    #[serde(default = "default_one")]
    pub ray_intensity: f32,
    #[serde(default = "default_one")]
    pub ray_speed: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_manual")]
    pub source_label: String,
}

fn default_lantern() -> String {
    "lantern".to_string()
}
fn default_light_preset() -> String {
    "lantern_flicker".to_string()
}
fn default_manual() -> String {
    "manual".to_string()
}
fn default_08() -> f32 {
    0.8
}
fn default_02() -> f32 {
    0.2
}
fn default_20() -> f32 {
    2.0
}
fn default_60() -> f32 {
    6.0
}
fn default_035() -> f32 {
    0.35
}
fn default_05() -> f32 {
    0.5
}
fn default_075() -> f32 {
    0.75
}
fn default_15() -> f32 {
    15.0
}
fn default_90() -> f32 {
    90.0
}
fn default_1_2() -> f32 {
    1.2
}
fn default_45() -> f32 {
    45.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterEffect {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_water_preset")]
    pub preset: String,
    #[serde(default)]
    pub flow_map_file: Option<String>,
    #[serde(default)]
    pub mask_file: Option<String>,
    #[serde(default)]
    pub phase_b_ply: Option<String>,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default = "default_05")]
    pub amplitude: f32,
    #[serde(default = "default_075")]
    pub advection_blend: f32,
    #[serde(default = "default_035")]
    pub shimmer: f32,
    #[serde(default = "default_slope")]
    pub flow_source: String,
}

fn default_water_preset() -> String {
    "rippling_river".to_string()
}
fn default_slope() -> String {
    "slope".to_string()
}

impl Default for WaterEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            preset: default_water_preset(),
            flow_map_file: None,
            mask_file: None,
            phase_b_ply: None,
            speed: 1.0,
            amplitude: 0.5,
            advection_blend: 0.75,
            shimmer: 0.35,
            flow_source: default_slope(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MistEffect {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_035")]
    pub density: f32,
    #[serde(default = "default_one")]
    pub speed: f32,
    #[serde(default)]
    pub height_offset_m: f32,
    #[serde(default = "default_15")]
    pub depth_near_m: f32,
    #[serde(default = "default_90")]
    pub depth_far_m: f32,
    #[serde(default = "default_mist_color")]
    pub color_rgb: [f32; 3],
}

impl Default for MistEffect {
    fn default() -> Self {
        Self {
            enabled: false,
            density: 0.35,
            speed: 1.0,
            height_offset_m: 0.0,
            depth_near_m: 15.0,
            depth_far_m: 90.0,
            color_rgb: default_mist_color(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframeData {
    pub id: String,
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default = "default_target")]
    pub target: [f32; 3],
    #[serde(default = "default_45")]
    pub fov: f32,
}

fn default_target() -> [f32; 3] {
    [0.0, 0.0, -20.0]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayTransitionData {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_1_2")]
    pub intro_s: f32,
    #[serde(default)]
    pub outro_enabled: bool,
    #[serde(default = "default_1_2")]
    pub outro_s: f32,
}

impl Default for OverlayTransitionData {
    fn default() -> Self {
        Self {
            enabled: false,
            intro_s: 1.2,
            outro_enabled: false,
            outro_s: 1.2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraMotionData {
    #[serde(default = "default_cam_mode")]
    pub mode: String,
    #[serde(default = "default_cam_preset")]
    pub preset: String,
    #[serde(default = "default_035")]
    pub intensity: f32,
    #[serde(default = "default_loop_mode")]
    pub loop_mode: String,
    #[serde(default = "default_05")]
    pub smoothness: f32,
    #[serde(default)]
    pub start_hold_s: f32,
    #[serde(default)]
    pub end_hold_s: f32,
    #[serde(default)]
    pub overlay_transition: OverlayTransitionData,
    #[serde(default)]
    pub keyframes: Vec<CameraKeyframeData>,
}

fn default_cam_mode() -> String {
    "preset".to_string()
}
fn default_cam_preset() -> String {
    "subtle_drift".to_string()
}
fn default_loop_mode() -> String {
    "ping_pong".to_string()
}

impl Default for CameraMotionData {
    fn default() -> Self {
        Self {
            mode: default_cam_mode(),
            preset: default_cam_preset(),
            intensity: 0.35,
            loop_mode: default_loop_mode(),
            smoothness: 0.5,
            start_hold_s: 0.0,
            end_hold_s: 0.0,
            overlay_transition: OverlayTransitionData::default(),
            keyframes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneEffects {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default = "default_loop_duration")]
    pub loop_duration_s: f32,
    #[serde(default = "default_one")]
    pub wind_sway: f32,
    #[serde(default)]
    pub wind_object_types: Option<Vec<String>>,
    #[serde(default = "default_one")]
    pub light_boost: f32,
    #[serde(default = "default_one")]
    pub ray_speed: f32,
    #[serde(default)]
    pub lights: Vec<LightEmitter>,
    #[serde(default)]
    pub water: WaterEffect,
    #[serde(default)]
    pub mist: MistEffect,
    #[serde(default)]
    pub camera_motion: CameraMotionData,
}

impl Default for SceneEffects {
    fn default() -> Self {
        Self {
            schema_version: EFFECTS_SCHEMA_VERSION,
            loop_duration_s: DEFAULT_LOOP_DURATION_S,
            wind_sway: 1.0,
            wind_object_types: None,
            light_boost: 1.0,
            ray_speed: 1.0,
            lights: Vec::new(),
            water: WaterEffect::default(),
            mist: MistEffect::default(),
            camera_motion: CameraMotionData::default(),
        }
    }
}

/// Convert OpenCV camera coordinates `(+X right, +Y down, +Z forward)` to glTF Y-up `(+X right, +Y up, -Z forward)`.
pub fn cv_to_gltf_pos(p: [f32; 3]) -> [f32; 3] {
    [p[0], -p[1], -p[2]]
}

/// Convert glTF Y-up coordinates back to OpenCV camera coordinates.
pub fn gltf_to_cv_pos(p: [f32; 3]) -> [f32; 3] {
    [p[0], -p[1], -p[2]]
}
