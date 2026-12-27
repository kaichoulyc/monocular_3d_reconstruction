//! Serializable point-cloud modifier stack types, built-in presets, and preset store.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splat_core::PairingStrategy;
use thiserror::Error;

pub const MAX_MODIFIER_SLOTS: usize = 8;
pub const DEFAULT_POINT_CLOUD_PRESET_NAME: &str = "Depth Desat Morph";
pub const DEFAULT_POINT_BUDGET: usize = 1_500_000;
pub const MIN_POINT_BUDGET: usize = 100_000;
pub const MAX_POINT_BUDGET: usize = 2_500_000;

const DEFAULT_CAMERA_ARC_DEG: f32 = 8.0;
const MAX_SLUG_LEN: usize = 64;
const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_point_budget() -> usize {
    DEFAULT_POINT_BUDGET
}

fn default_camera_arc_deg() -> f32 {
    DEFAULT_CAMERA_ARC_DEG
}

fn default_black_rgb() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_white_rgb() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_up_cv() -> [f32; 3] {
    [0.0, -1.0, 0.0]
}

fn default_wind_dir_cv() -> [f32; 3] {
    [1.0, -0.15, 0.0]
}

fn default_decimate_edge_preserve() -> f32 {
    0.5
}

fn default_stagger_amount() -> f32 {
    0.35
}

fn default_z_arc() -> f32 {
    0.45
}

fn default_mid_desaturation() -> f32 {
    0.78
}

fn default_mid_brightness() -> f32 {
    1.15
}

fn default_color_return_start() -> f32 {
    0.65
}

fn default_leak_fraction() -> f32 {
    0.15
}

fn default_leak_edge_bias() -> f32 {
    0.75
}

fn default_leak_distance() -> f32 {
    0.8
}

fn default_leak_speed() -> f32 {
    0.6
}

fn default_leak_curl_strength() -> f32 {
    0.35
}

fn default_leak_fade_out() -> f32 {
    0.85
}

fn default_noise_amplitude() -> f32 {
    0.08
}

fn default_noise_frequency() -> f32 {
    0.75
}

fn default_noise_speed() -> f32 {
    0.45
}

fn default_wind_strength() -> f32 {
    0.4
}

fn default_wind_turbulence() -> f32 {
    0.25
}

fn default_motion_envelope_mid_bell() -> MotionEnvelope {
    MotionEnvelope::MidTransitionBell
}

fn default_style_size_px() -> f32 {
    2.2
}

fn default_style_motion_size_scale() -> f32 {
    1.25
}

fn default_style_softness() -> f32 {
    0.45
}

fn default_style_bokeh_near_boost() -> f32 {
    0.35
}

/// Sort-free blending mode for point-cloud rendering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PointCloudBlendMode {
    #[default]
    SoftSolid,
    AdditiveGlow,
}

/// Per-point timing stagger strategy for A -> B morph transitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StaggerMode {
    #[default]
    Uniform,
    DepthNearToFar,
    DepthFarToNear,
    RadialOut,
    Luminance,
    Noise,
}

/// Temporal envelope controlling when displacement modifiers remain active.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotionEnvelope {
    #[default]
    Always,
    MidTransitionBell,
}

/// Density-reduction modifier parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecimateParams {
    #[serde(default = "default_one")]
    pub density: f32,
    #[serde(default = "default_decimate_edge_preserve")]
    pub edge_preserve: f32,
}

impl Default for DecimateParams {
    fn default() -> Self {
        Self {
            density: 1.0,
            edge_preserve: default_decimate_edge_preserve(),
        }
    }
}

/// Core A -> B morph travel and mid-transition desaturation parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphParams {
    #[serde(default)]
    pub stagger_mode: StaggerMode,
    #[serde(default = "default_stagger_amount")]
    pub stagger_amount: f32,
    #[serde(default = "default_z_arc")]
    pub z_arc: f32,
    #[serde(default)]
    pub swirl_rad: f32,
    #[serde(default = "default_mid_desaturation")]
    pub mid_desaturation: f32,
    #[serde(default = "default_white_rgb")]
    pub mid_tint_rgb: [f32; 3],
    #[serde(default = "default_mid_brightness")]
    pub mid_brightness: f32,
    #[serde(default = "default_color_return_start")]
    pub color_return_start: f32,
}

impl Default for MorphParams {
    fn default() -> Self {
        Self {
            stagger_mode: StaggerMode::Uniform,
            stagger_amount: default_stagger_amount(),
            z_arc: default_z_arc(),
            swirl_rad: 0.0,
            mid_desaturation: default_mid_desaturation(),
            mid_tint_rgb: default_white_rgb(),
            mid_brightness: default_mid_brightness(),
            color_return_start: default_color_return_start(),
        }
    }
}

/// Edge-biased ember/particle leak displacement parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeakParams {
    #[serde(default = "default_leak_fraction")]
    pub fraction: f32,
    #[serde(default = "default_leak_edge_bias")]
    pub edge_bias: f32,
    #[serde(default = "default_up_cv")]
    pub direction_cv: [f32; 3],
    #[serde(default = "default_leak_distance")]
    pub distance: f32,
    #[serde(default = "default_leak_speed")]
    pub speed: f32,
    #[serde(default = "default_leak_curl_strength")]
    pub curl_strength: f32,
    #[serde(default = "default_leak_fade_out")]
    pub fade_out: f32,
    #[serde(default = "default_true")]
    pub endpoint_lock: bool,
}

impl Default for LeakParams {
    fn default() -> Self {
        Self {
            fraction: default_leak_fraction(),
            edge_bias: default_leak_edge_bias(),
            direction_cv: default_up_cv(),
            distance: default_leak_distance(),
            speed: default_leak_speed(),
            curl_strength: default_leak_curl_strength(),
            fade_out: default_leak_fade_out(),
            endpoint_lock: true,
        }
    }
}

/// Organic 3D curl-noise displacement parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoiseParams {
    #[serde(default = "default_noise_amplitude")]
    pub amplitude: f32,
    #[serde(default = "default_noise_frequency")]
    pub frequency: f32,
    #[serde(default = "default_noise_speed")]
    pub speed: f32,
    #[serde(default = "default_motion_envelope_mid_bell")]
    pub motion_envelope: MotionEnvelope,
}

impl Default for NoiseParams {
    fn default() -> Self {
        Self {
            amplitude: default_noise_amplitude(),
            frequency: default_noise_frequency(),
            speed: default_noise_speed(),
            motion_envelope: default_motion_envelope_mid_bell(),
        }
    }
}

/// Directional wind sweep displacement parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindParams {
    #[serde(default = "default_wind_dir_cv")]
    pub direction_cv: [f32; 3],
    #[serde(default = "default_wind_strength")]
    pub strength: f32,
    #[serde(default = "default_wind_turbulence")]
    pub turbulence: f32,
    #[serde(default = "default_motion_envelope_mid_bell")]
    pub motion_envelope: MotionEnvelope,
}

impl Default for WindParams {
    fn default() -> Self {
        Self {
            direction_cv: default_wind_dir_cv(),
            strength: default_wind_strength(),
            turbulence: default_wind_turbulence(),
            motion_envelope: default_motion_envelope_mid_bell(),
        }
    }
}

/// Global point sizing, bokeh softness, blending, and background style.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointStyleConfig {
    #[serde(default = "default_style_size_px")]
    pub size_px: f32,
    #[serde(default = "default_style_motion_size_scale")]
    pub motion_size_scale: f32,
    #[serde(default = "default_style_softness")]
    pub softness: f32,
    #[serde(default = "default_style_bokeh_near_boost")]
    pub bokeh_near_boost: f32,
    #[serde(default = "default_one")]
    pub glow_boost: f32,
    #[serde(default = "default_one")]
    pub bokeh_blend: f32,
    #[serde(default)]
    pub blend_mode: PointCloudBlendMode,
    #[serde(default = "default_black_rgb")]
    pub bg_rgb: [f32; 3],
}

impl Default for PointStyleConfig {
    fn default() -> Self {
        Self {
            size_px: default_style_size_px(),
            motion_size_scale: default_style_motion_size_scale(),
            softness: default_style_softness(),
            bokeh_near_boost: default_style_bokeh_near_boost(),
            glow_boost: 1.0,
            bokeh_blend: 1.0,
            blend_mode: PointCloudBlendMode::SoftSolid,
            bg_rgb: default_black_rgb(),
        }
    }
}

/// Discriminated modifier variant inside an ordered [`ModifierSlot`] stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PointCloudModifierKind {
    Decimate(DecimateParams),
    Morph(MorphParams),
    Leak(LeakParams),
    Noise(NoiseParams),
    Wind(WindParams),
}

impl PointCloudModifierKind {
    /// Human-readable display label for the modifier card.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Decimate(_) => "Decimate",
            Self::Morph(_) => "Morph",
            Self::Leak(_) => "Leak",
            Self::Noise(_) => "Noise",
            Self::Wind(_) => "Wind",
        }
    }
}

/// Single toggleable slot in the ordered modifier stack (max [`MAX_MODIFIER_SLOTS`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModifierSlot {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub kind: PointCloudModifierKind,
}

/// Shared JSON-serializable point-cloud preset for Path 1 bookends and Path 2 transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointCloudPreset {
    pub name: String,
    #[serde(default)]
    pub pairing: PairingStrategy,
    #[serde(default = "default_point_budget")]
    pub point_budget: usize,
    #[serde(default = "default_camera_arc_deg")]
    pub camera_arc_deg: f32,
    #[serde(default)]
    pub style: PointStyleConfig,
    #[serde(default)]
    pub modifiers: Vec<ModifierSlot>,
}

impl Default for PointCloudPreset {
    fn default() -> Self {
        depth_desat_morph_preset()
    }
}

fn depth_desat_morph_preset() -> PointCloudPreset {
    PointCloudPreset {
        name: DEFAULT_POINT_CLOUD_PRESET_NAME.to_string(),
        pairing: PairingStrategy::SpatialGrid,
        point_budget: DEFAULT_POINT_BUDGET,
        camera_arc_deg: DEFAULT_CAMERA_ARC_DEG,
        style: PointStyleConfig::default(),
        modifiers: vec![
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Morph(MorphParams {
                    stagger_mode: StaggerMode::DepthNearToFar,
                    stagger_amount: 0.35,
                    z_arc: 0.45,
                    swirl_rad: 0.0,
                    mid_desaturation: 0.78,
                    mid_tint_rgb: [0.95, 0.97, 1.0],
                    mid_brightness: 1.18,
                    color_return_start: 0.65,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Noise(NoiseParams {
                    amplitude: 0.08,
                    frequency: 0.75,
                    speed: 0.45,
                    motion_envelope: MotionEnvelope::MidTransitionBell,
                }),
            },
            ModifierSlot {
                enabled: false,
                kind: PointCloudModifierKind::Leak(LeakParams {
                    fraction: 0.12,
                    edge_bias: 0.8,
                    direction_cv: default_up_cv(),
                    distance: 0.45,
                    speed: 0.55,
                    curl_strength: 0.3,
                    fade_out: 0.85,
                    endpoint_lock: true,
                }),
            },
        ],
    }
}

fn heritage_leak_preset() -> PointCloudPreset {
    PointCloudPreset {
        name: "Heritage Leak".to_string(),
        pairing: PairingStrategy::SpatialGrid,
        point_budget: DEFAULT_POINT_BUDGET,
        camera_arc_deg: 4.0,
        style: PointStyleConfig {
            size_px: 2.0,
            motion_size_scale: 1.15,
            softness: 0.65,
            bokeh_near_boost: 0.55,
            glow_boost: 1.35,
            bokeh_blend: 1.0,
            blend_mode: PointCloudBlendMode::AdditiveGlow,
            bg_rgb: default_black_rgb(),
        },
        modifiers: vec![
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Morph(MorphParams {
                    stagger_mode: StaggerMode::DepthNearToFar,
                    stagger_amount: 0.3,
                    z_arc: 0.25,
                    swirl_rad: 0.0,
                    mid_desaturation: 0.45,
                    mid_tint_rgb: [1.0, 0.94, 0.86],
                    mid_brightness: 1.25,
                    color_return_start: 0.65,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Leak(LeakParams {
                    fraction: 0.28,
                    edge_bias: 0.88,
                    direction_cv: default_up_cv(),
                    distance: 1.2,
                    speed: 0.55,
                    curl_strength: 0.45,
                    fade_out: 0.9,
                    endpoint_lock: true,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Noise(NoiseParams {
                    amplitude: 0.06,
                    frequency: 0.65,
                    speed: 0.35,
                    motion_envelope: MotionEnvelope::MidTransitionBell,
                }),
            },
        ],
    }
}

fn curl_dissolve_preset() -> PointCloudPreset {
    PointCloudPreset {
        name: "Curl Dissolve".to_string(),
        pairing: PairingStrategy::DepthSorted,
        point_budget: DEFAULT_POINT_BUDGET,
        camera_arc_deg: 10.0,
        style: PointStyleConfig {
            size_px: 2.1,
            motion_size_scale: 1.3,
            softness: 0.55,
            bokeh_near_boost: 0.45,
            glow_boost: 1.2,
            bokeh_blend: 1.0,
            blend_mode: PointCloudBlendMode::AdditiveGlow,
            bg_rgb: default_black_rgb(),
        },
        modifiers: vec![
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Morph(MorphParams {
                    stagger_mode: StaggerMode::Noise,
                    stagger_amount: 0.45,
                    z_arc: 0.85,
                    swirl_rad: 0.45,
                    mid_desaturation: 0.65,
                    mid_tint_rgb: [0.92, 0.96, 1.0],
                    mid_brightness: 1.2,
                    color_return_start: 0.68,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Noise(NoiseParams {
                    amplitude: 0.42,
                    frequency: 1.15,
                    speed: 0.8,
                    motion_envelope: MotionEnvelope::MidTransitionBell,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Leak(LeakParams {
                    fraction: 0.35,
                    edge_bias: 0.6,
                    direction_cv: default_up_cv(),
                    distance: 1.5,
                    speed: 0.75,
                    curl_strength: 0.75,
                    fade_out: 0.85,
                    endpoint_lock: true,
                }),
            },
        ],
    }
}

fn color_stream_preset() -> PointCloudPreset {
    PointCloudPreset {
        name: "Color Stream".to_string(),
        pairing: PairingStrategy::LuminanceSorted,
        point_budget: DEFAULT_POINT_BUDGET,
        camera_arc_deg: 8.0,
        style: PointStyleConfig {
            size_px: 2.3,
            motion_size_scale: 1.2,
            softness: 0.45,
            bokeh_near_boost: 0.3,
            glow_boost: 1.1,
            bokeh_blend: 1.0,
            blend_mode: PointCloudBlendMode::SoftSolid,
            bg_rgb: default_black_rgb(),
        },
        modifiers: vec![
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Morph(MorphParams {
                    stagger_mode: StaggerMode::Luminance,
                    stagger_amount: 0.4,
                    z_arc: 0.35,
                    swirl_rad: -0.25,
                    mid_desaturation: 0.18,
                    mid_tint_rgb: default_white_rgb(),
                    mid_brightness: 1.1,
                    color_return_start: 0.5,
                }),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Wind(WindParams {
                    direction_cv: [1.0, -0.2, 0.15],
                    strength: 0.75,
                    turbulence: 0.3,
                    motion_envelope: MotionEnvelope::MidTransitionBell,
                }),
            },
            ModifierSlot {
                enabled: false,
                kind: PointCloudModifierKind::Leak(LeakParams::default()),
            },
        ],
    }
}

/// Return the four built-in point-cloud presets with `"Depth Desat Morph"` first.
pub fn builtin_point_cloud_presets() -> Vec<PointCloudPreset> {
    vec![
        depth_desat_morph_preset(),
        heritage_leak_preset(),
        curl_dissolve_preset(),
        color_stream_preset(),
    ]
}

/// Errors produced when validating, persisting, or deleting point-cloud presets.
#[derive(Debug, Error)]
pub enum PresetStoreError {
    #[error("invalid preset name: {0}")]
    InvalidName(String),
    #[error("preset exceeds maximum of {MAX_MODIFIER_SLOTS} modifier slots ({0})")]
    TooManyModifiers(usize),
    #[error("preset not found: {0}")]
    NotFound(String),
    #[error("preset serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("preset I/O error: {0}")]
    Io(#[from] io::Error),
}

fn preset_slug(name: &str) -> Result<String, PresetStoreError> {
    let trimmed = name.trim();
    let has_forbidden = trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.contains(':');
    if has_forbidden {
        return Err(PresetStoreError::InvalidName(name.to_string()));
    }

    let mut slug = String::with_capacity(trimmed.len().min(MAX_SLUG_LEN));
    let mut last_dash = true;
    for ch in trimmed.chars() {
        if slug.len() >= MAX_SLUG_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() || WINDOWS_RESERVED_NAMES.contains(&slug.as_str()) {
        return Err(PresetStoreError::InvalidName(name.to_string()));
    }
    Ok(slug)
}

fn preset_path(dir: &Path, name: &str) -> Result<(PathBuf, PathBuf), PresetStoreError> {
    let slug = preset_slug(name)?;
    let target = dir.join(format!("{slug}.json"));
    let tmp = dir.join(format!("{slug}.json.tmp"));
    if target.parent() != Some(dir) || tmp.parent() != Some(dir) {
        return Err(PresetStoreError::InvalidName(name.to_string()));
    }
    Ok((target, tmp))
}

fn load_custom_presets(dir: &Path) -> Vec<PointCloudPreset> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut custom = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") || !path.is_file() {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(preset) = serde_json::from_slice::<PointCloudPreset>(&bytes) else {
            continue;
        };
        if preset.modifiers.len() > MAX_MODIFIER_SLOTS || preset_slug(&preset.name).is_err() {
            continue;
        }
        custom.push(preset);
    }
    custom.sort_by_key(|p| p.name.to_ascii_lowercase());
    custom
}

/// Disk-backed JSON store for custom [`PointCloudPreset`] entries merged with built-ins.
pub struct PointCloudPresetStore;

impl PointCloudPresetStore {
    /// List all built-in presets merged with valid custom `.json` presets in `dir`.
    pub fn list_all(dir: &Path) -> Vec<PointCloudPreset> {
        let mut presets = builtin_point_cloud_presets();
        for custom in load_custom_presets(dir) {
            if let Some(existing) = presets
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(&custom.name))
            {
                *existing = custom;
            } else {
                presets.push(custom);
            }
        }
        presets
    }

    /// Atomically persist `preset` under `dir` using a path-traversal-safe slug filename.
    pub fn save_preset(dir: &Path, preset: &PointCloudPreset) -> Result<PathBuf, PresetStoreError> {
        if preset.modifiers.len() > MAX_MODIFIER_SLOTS {
            return Err(PresetStoreError::TooManyModifiers(preset.modifiers.len()));
        }
        let (target, tmp) = preset_path(dir, &preset.name)?;
        let bytes = serde_json::to_vec_pretty(preset)?;
        fs::create_dir_all(dir)?;

        let write_res = (|| -> Result<(), io::Error> {
            let mut file = File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.flush()?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(PresetStoreError::Io(err));
        }
        if let Err(err) = fs::rename(&tmp, &target) {
            let _ = fs::remove_file(&tmp);
            return Err(PresetStoreError::Io(err));
        }
        Ok(target)
    }

    /// Delete the custom preset JSON matching `name` from `dir`.
    pub fn delete_preset(dir: &Path, name: &str) -> Result<(), PresetStoreError> {
        let (target, _tmp) = preset_path(dir, name)?;
        if !target.is_file() {
            return Err(PresetStoreError::NotFound(name.to_string()));
        }
        fs::remove_file(&target)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "splat_render_presets_{tag}_{}_{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn test_builtin_presets_include_depth_desat_morph_default_with_endpoint_lock() {
        let presets = builtin_point_cloud_presets();
        let names: Vec<&str> = presets.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "Depth Desat Morph",
                "Heritage Leak",
                "Curl Dissolve",
                "Color Stream",
            ]
        );
        for preset in &presets {
            assert!(preset.modifiers.len() <= MAX_MODIFIER_SLOTS);
        }

        let default_preset = &presets[0];
        assert_eq!(default_preset, &PointCloudPreset::default());
        assert_eq!(default_preset.point_budget, 1_500_000);
        assert!((default_preset.camera_arc_deg - 8.0).abs() < 1e-6);
        assert_eq!(
            default_preset.style.blend_mode,
            PointCloudBlendMode::SoftSolid
        );
        assert_eq!(default_preset.style.bg_rgb, [0.0, 0.0, 0.0]);

        let morph = default_preset
            .modifiers
            .iter()
            .find_map(|slot| match &slot.kind {
                PointCloudModifierKind::Morph(params) => Some(params),
                _ => None,
            })
            .expect("default preset has Morph modifier");
        assert!((morph.mid_desaturation - 0.78).abs() < 1e-6);

        let leak = default_preset
            .modifiers
            .iter()
            .find_map(|slot| match &slot.kind {
                PointCloudModifierKind::Leak(params) => Some(params),
                _ => None,
            })
            .expect("default preset has Leak modifier");
        assert!(leak.endpoint_lock);
    }

    #[test]
    fn test_preset_store_round_trip_and_rejects_path_traversal() {
        let root = unique_temp_dir("roundtrip");
        let dir = root.join("presets");
        let initial = PointCloudPresetStore::list_all(&dir);
        assert_eq!(initial.len(), 4);

        let mut custom = PointCloudPreset {
            name: "Evening Bokeh Test".to_string(),
            pairing: PairingStrategy::LuminanceSorted,
            point_budget: 750_000,
            style: PointStyleConfig {
                blend_mode: PointCloudBlendMode::AdditiveGlow,
                ..Default::default()
            },
            ..Default::default()
        };

        let saved_path =
            PointCloudPresetStore::save_preset(&dir, &custom).expect("save custom preset");
        assert_eq!(
            saved_path.file_name().and_then(|n| n.to_str()),
            Some("evening-bokeh-test.json")
        );
        assert!(saved_path.is_file());
        assert!(!dir.join("evening-bokeh-test.json.tmp").exists());

        let loaded = PointCloudPresetStore::list_all(&dir);
        assert_eq!(loaded.len(), 5);
        assert!(loaded.contains(&custom));

        custom.camera_arc_deg = 12.5;
        PointCloudPresetStore::save_preset(&dir, &custom).expect("overwrite custom preset");
        let reloaded = PointCloudPresetStore::list_all(&dir);
        assert!(reloaded.contains(&custom));

        let bad_names = [
            "../escape",
            "..\\escape",
            "nested/name",
            "nested\\name",
            "",
            "   ",
            ".",
            "..",
            "a:b",
            "con",
            "nul",
        ];
        for bad in bad_names {
            let mut bad_preset = custom.clone();
            bad_preset.name = bad.to_string();
            assert!(
                PointCloudPresetStore::save_preset(&dir, &bad_preset).is_err(),
                "save_preset should reject {bad:?}"
            );
            assert!(
                PointCloudPresetStore::delete_preset(&dir, bad).is_err(),
                "delete_preset should reject {bad:?}"
            );
        }
        assert!(!root.join("escape.json").exists());

        PointCloudPresetStore::delete_preset(&dir, "Evening Bokeh Test")
            .expect("delete custom preset");
        assert!(!saved_path.exists());
        assert_eq!(PointCloudPresetStore::list_all(&dir).len(), 4);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_preset_store_rejects_modifier_overflow() {
        let root = unique_temp_dir("overflow");
        let dir = root.join("presets");
        let custom = PointCloudPreset {
            name: "Too Many Slots".to_string(),
            modifiers: vec![
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Decimate(DecimateParams::default()),
                };
                MAX_MODIFIER_SLOTS + 1
            ],
            ..Default::default()
        };
        assert!(PointCloudPresetStore::save_preset(&dir, &custom).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_noise_and_wind_partial_json_default_to_mid_transition_bell() {
        let noise: NoiseParams = serde_json::from_str("{}").expect("parse empty NoiseParams");
        assert_eq!(noise.motion_envelope, MotionEnvelope::MidTransitionBell);
        assert_eq!(noise, NoiseParams::default());

        let wind: WindParams = serde_json::from_str("{}").expect("parse empty WindParams");
        assert_eq!(wind.motion_envelope, MotionEnvelope::MidTransitionBell);
        assert_eq!(wind, WindParams::default());
    }

    #[test]
    fn test_legacy_point_cloud_preset_json_defaults_bokeh_blend_to_one() {
        let legacy_json = r#"{
            "name": "Legacy V1",
            "style": {
                "size_px": 2.4,
                "motion_size_scale": 1.3,
                "softness": 0.5,
                "bokeh_near_boost": 0.4,
                "glow_boost": 1.2,
                "blend_mode": "AdditiveGlow",
                "bg_rgb": [0.0, 0.0, 0.0]
            }
        }"#;
        let preset: PointCloudPreset =
            serde_json::from_str(legacy_json).expect("deserialize legacy v1 preset");
        assert!((preset.style.bokeh_blend - 1.0).abs() < 1e-6);
        assert_eq!(preset.point_budget, 1_500_000);
    }
}
