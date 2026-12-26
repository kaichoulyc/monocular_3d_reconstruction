//! Static `manifest.json` deserialization and local `config.json` per-model overrides.

use std::collections::HashMap;
use std::fmt;
use std::io::{ErrorKind, Write};
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::ModelError;

/// Supported ONNX models managed by `splat-models`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelId {
    BiRefNet,
    LaMa,
    MoGe2,
}

impl ModelId {
    /// Returns the canonical lowercase identifier string used in `manifest.json`.
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelId::BiRefNet => "birefnet",
            ModelId::LaMa => "lama",
            ModelId::MoGe2 => "moge2",
        }
    }

    /// Returns all model identifiers in pipeline order.
    pub fn all() -> [ModelId; 3] {
        [ModelId::BiRefNet, ModelId::LaMa, ModelId::MoGe2]
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata for a single ONNX model entry in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: ModelId,
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub mirror_urls: Vec<String>,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
}

/// Static model manifest bundled with the application (`install_dir/manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub models: Vec<ModelEntry>,
}

/// Optional per-model override fields in `data_dir/config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOverride {
    pub filename: Option<String>,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
    pub url: Option<String>,
    pub mirror_urls: Option<Vec<String>>,
    pub inputs: Option<Vec<String>>,
    pub outputs: Option<Vec<String>>,
}

/// User preference for ONNX Runtime execution device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeDevice {
    /// Attempt GPU acceleration (DirectML on Windows, CoreML on macOS) first and fall back to CPU EP automatically on error.
    #[default]
    Auto,
    /// Always run ONNX inference on CPU EP without attempting GPU sessions (DirectML / CoreML).
    Cpu,
}

/// Default URL for the optional local Python/CUDA Splat Studio backend bridge.
pub const DEFAULT_PYTHON_BRIDGE_URL: &str = "http://127.0.0.1:8765";

fn default_true() -> bool {
    true
}

fn default_bridge_url() -> String {
    DEFAULT_PYTHON_BRIDGE_URL.to_string()
}

/// Optical Darkroom surface theme mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

/// Optical Darkroom live accent color preset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AccentPreset {
    #[default]
    Amber,
    Cyan,
    Mint,
    Vermilion,
}

/// Local user configuration (`%LOCALAPPDATA%\SplatStudio\config.json` on Windows, `~/Library/Application Support/SplatStudio/config.json` on macOS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserConfig {
    #[serde(default)]
    pub compute_device: ComputeDevice,
    #[serde(default)]
    pub theme: ThemeMode,
    #[serde(default)]
    pub accent: AccentPreset,
    #[serde(default = "default_true")]
    pub left_dock_open: bool,
    #[serde(default = "default_true")]
    pub right_inspector_open: bool,
    #[serde(default = "default_true")]
    pub autosave_enabled: bool,
    #[serde(default = "default_true")]
    pub python_bridge_enabled: bool,
    #[serde(default = "default_true")]
    pub python_bridge_auto_start: bool,
    #[serde(default = "default_bridge_url")]
    pub python_bridge_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_bridge_dir: Option<String>,
    #[serde(default)]
    pub models: HashMap<ModelId, ModelOverride>,
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            compute_device: ComputeDevice::default(),
            theme: ThemeMode::default(),
            accent: AccentPreset::default(),
            left_dock_open: true,
            right_inspector_open: true,
            autosave_enabled: true,
            python_bridge_enabled: true,
            python_bridge_auto_start: true,
            python_bridge_url: default_bridge_url(),
            python_bridge_dir: None,
            models: HashMap::new(),
        }
    }
}

impl UserConfig {
    /// Loads `data_dir/config.json`, returning [`UserConfig::default`] when absent.
    pub fn load(data_dir: &Path) -> Result<Self, ModelError> {
        let config_path = data_dir.join("config.json");
        match std::fs::read_to_string(&config_path) {
            Ok(cfg_raw) => serde_json::from_str(&cfg_raw).map_err(|e| {
                ModelError::InvalidManifest(format!("{}: {e}", config_path.display()))
            }),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(ModelError::Io(err)),
        }
    }

    /// Atomically persists `self` to `data_dir/config.json`.
    pub fn save(&self, data_dir: &Path) -> Result<(), ModelError> {
        std::fs::create_dir_all(data_dir)?;
        let config_path = data_dir.join("config.json");
        let tmp_path = data_dir.join("config.json.tmp");
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|e| ModelError::InvalidManifest(format!("{}: {e}", config_path.display())))?;

        let write_res = (|| -> Result<(), std::io::Error> {
            let mut file = std::fs::File::create(&tmp_path)?;
            file.write_all(serialized.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ModelError::Io(err));
        }
        if let Err(err) = std::fs::rename(&tmp_path, &config_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ModelError::Io(err));
        }
        Ok(())
    }
}

/// Returns `true` if `url` is an HTTP(S) URL without `REPLACE_WITH_` placeholders.
pub fn is_valid_download_url(url: &str) -> bool {
    let trimmed = url.trim();
    (trimmed.starts_with("https://") || trimmed.starts_with("http://"))
        && !trimmed.contains("REPLACE_WITH_")
}

impl ModelEntry {
    /// Returns all valid configured HTTP(S) download URLs in priority order (`url` then `mirror_urls`).
    pub fn download_urls(&self) -> Vec<&str> {
        let mut urls = Vec::new();
        let primary = self.url.trim();
        if is_valid_download_url(primary) {
            urls.push(primary);
        }
        for mirror in &self.mirror_urls {
            let trimmed = mirror.trim();
            if is_valid_download_url(trimmed) {
                urls.push(trimmed);
            }
        }
        urls
    }

    /// Returns `true` when at least one valid download URL is configured for this model.
    pub fn has_download_url(&self) -> bool {
        !self.download_urls().is_empty()
    }
}

impl Manifest {
    /// Loads `install_dir/manifest.json` and applies optional overrides from `data_dir/config.json`.
    pub fn load(install_dir: &Path, data_dir: &Path) -> Result<Self, ModelError> {
        let manifest_path = install_dir.join("manifest.json");
        let raw = match std::fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                return Err(ModelError::ManifestMissing(manifest_path));
            }
            Err(err) => return Err(ModelError::Io(err)),
        };

        let mut manifest: Manifest = serde_json::from_str(&raw).map_err(|e| {
            ModelError::InvalidManifest(format!("{}: {e}", manifest_path.display()))
        })?;

        let cfg = UserConfig::load(data_dir)?;
        manifest.apply_overrides(&cfg);

        manifest.validate()?;
        Ok(manifest)
    }

    /// Returns the manifest entry for `id`, if present.
    pub fn get(&self, id: ModelId) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.id == id)
    }

    fn apply_overrides(&mut self, cfg: &UserConfig) {
        for entry in &mut self.models {
            if let Some(ov) = cfg.models.get(&entry.id) {
                if let Some(filename) = &ov.filename {
                    entry.filename = filename.clone();
                }
                if let Some(bytes) = ov.bytes {
                    entry.bytes = bytes;
                }
                if let Some(sha256) = &ov.sha256 {
                    entry.sha256 = sha256.clone();
                }
                if let Some(url) = &ov.url {
                    entry.url = url.clone();
                }
                if let Some(mirror_urls) = &ov.mirror_urls {
                    entry.mirror_urls = mirror_urls.clone();
                }
                if let Some(inputs) = &ov.inputs {
                    entry.inputs = inputs.clone();
                }
                if let Some(outputs) = &ov.outputs {
                    entry.outputs = outputs.clone();
                }
            }
        }
    }

    fn validate(&self) -> Result<(), ModelError> {
        if self.version == 0 {
            return Err(ModelError::InvalidManifest(
                "manifest version must be >= 1".to_string(),
            ));
        }
        for entry in &self.models {
            let mut components = Path::new(&entry.filename).components();
            let single_normal = matches!(
                (components.next(), components.next()),
                (Some(Component::Normal(_)), None)
            );
            if !single_normal
                || entry.filename.contains('/')
                || entry.filename.contains('\\')
                || entry.filename.contains("..")
                || entry.filename.contains(':')
            {
                return Err(ModelError::InvalidManifest(format!(
                    "invalid filename {:?} for model {}",
                    entry.filename, entry.id
                )));
            }
            if entry.sha256.trim().is_empty() {
                return Err(ModelError::InvalidManifest(format!(
                    "missing sha256 for model {}",
                    entry.id
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_user_config_defaults_bridge_auto_start_fields() {
        let legacy = r#"{
            "compute_device": "auto",
            "theme": "dark",
            "accent": "amber",
            "python_bridge_enabled": true,
            "python_bridge_url": "http://127.0.0.1:8765"
        }"#;
        let cfg: UserConfig = serde_json::from_str(legacy).unwrap();
        assert!(cfg.python_bridge_auto_start);
        assert_eq!(cfg.python_bridge_dir, None);
    }
}
