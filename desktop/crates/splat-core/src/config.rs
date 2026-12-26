//! User configuration persistence (`config.json`) without legacy ONNX fields.

use std::io::{ErrorKind, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default URL for the local Python/CUDA Splat Studio backend bridge.
pub const DEFAULT_PYTHON_BRIDGE_URL: &str = "http://127.0.0.1:8765";

/// Errors returned when loading or persisting `config.json`.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid config: {0}")]
    InvalidConfig(String),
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

/// Local user configuration stored in `data_dir/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserConfig {
    pub theme: ThemeMode,
    pub accent: AccentPreset,
    pub left_dock_open: bool,
    pub right_inspector_open: bool,
    pub autosave_enabled: bool,
    pub python_bridge_enabled: bool,
    pub python_bridge_auto_start: bool,
    pub python_bridge_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_bridge_dir: Option<String>,
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            theme: ThemeMode::default(),
            accent: AccentPreset::default(),
            left_dock_open: true,
            right_inspector_open: true,
            autosave_enabled: true,
            python_bridge_enabled: true,
            python_bridge_auto_start: true,
            python_bridge_url: DEFAULT_PYTHON_BRIDGE_URL.to_string(),
            python_bridge_dir: None,
        }
    }
}

impl UserConfig {
    /// Loads `data_dir/config.json`, returning [`UserConfig::default`] when absent.
    pub fn load(data_dir: &Path) -> Result<Self, ConfigError> {
        let config_path = data_dir.join("config.json");
        match std::fs::read_to_string(&config_path) {
            Ok(cfg_raw) => serde_json::from_str(&cfg_raw)
                .map_err(|e| ConfigError::InvalidConfig(format!("{}: {e}", config_path.display()))),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(ConfigError::Io(err)),
        }
    }

    /// Atomically persists `self` to `data_dir/config.json`.
    pub fn save(&self, data_dir: &Path) -> Result<(), ConfigError> {
        std::fs::create_dir_all(data_dir)?;
        let config_path = data_dir.join("config.json");
        let tmp_path = data_dir.join("config.json.tmp");
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|e| ConfigError::InvalidConfig(format!("{}: {e}", config_path.display())))?;

        let write_res = (|| -> Result<(), std::io::Error> {
            let mut file = std::fs::File::create(&tmp_path)?;
            file.write_all(serialized.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ConfigError::Io(err));
        }
        if let Err(err) = std::fs::rename(&tmp_path, &config_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ConfigError::Io(err));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_user_config_ignores_legacy_onnx_fields() {
        let dir = std::env::temp_dir().join(format!("splat_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let legacy = r#"{
            "compute_device": "cpu",
            "theme": "light",
            "accent": "cyan",
            "python_bridge_url": "http://127.0.0.1:9000",
            "models": { "moge2": { "filename": "moge2.onnx" } }
        }"#;
        std::fs::write(dir.join("config.json"), legacy).unwrap();
        let cfg = UserConfig::load(&dir).unwrap();
        assert_eq!(cfg.theme, ThemeMode::Light);
        assert_eq!(cfg.accent, AccentPreset::Cyan);
        assert_eq!(cfg.python_bridge_url, "http://127.0.0.1:9000");
        assert!(cfg.python_bridge_auto_start);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_user_config_load_missing_returns_default_and_save_roundtrip() {
        let dir = std::env::temp_dir().join(format!("splat_cfg_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let default_cfg = UserConfig::load(&dir).unwrap();
        assert_eq!(default_cfg, UserConfig::default());
        assert!(default_cfg.left_dock_open);
        assert!(default_cfg.right_inspector_open);
        assert!(default_cfg.autosave_enabled);
        assert!(default_cfg.python_bridge_enabled);
        assert!(default_cfg.python_bridge_auto_start);
        assert_eq!(default_cfg.python_bridge_url, DEFAULT_PYTHON_BRIDGE_URL);
        assert_eq!(default_cfg.python_bridge_dir, None);

        let custom = UserConfig {
            theme: ThemeMode::Light,
            accent: AccentPreset::Mint,
            left_dock_open: false,
            python_bridge_dir: Some("C:/studio".to_string()),
            ..UserConfig::default()
        };
        custom.save(&dir).unwrap();
        let loaded = UserConfig::load(&dir).unwrap();
        assert_eq!(loaded, custom);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
