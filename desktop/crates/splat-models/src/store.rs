//! Local ONNX model verification, download orchestration, and local folder import.

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::gdrive::{
    self, build_gdrive_url, build_http_client, download_to_path, part_path_for, sha256_file,
    DEFAULT_GDRIVE_BASE_URL,
};
use crate::manifest::{
    is_placeholder_gdrive_id, ComputeDevice, Manifest, ModelEntry, ModelId, UserConfig,
};
use crate::ModelError;

/// Verification status of an ONNX model on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelState {
    Ready,
    Missing,
    Corrupted(String),
}

/// Progress update emitted while downloading a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    pub model: ModelId,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Manages static model manifest loading, verification, Google Drive download, and local import.
#[derive(Debug, Clone)]
pub struct ModelStore {
    install_dir: PathBuf,
    data_dir: PathBuf,
    manifest: Manifest,
    gdrive_base_url: String,
}

impl ModelStore {
    /// Loads `install_dir/manifest.json` with optional per-model overrides in `data_dir/config.json`.
    pub fn new(install_dir: PathBuf, data_dir: PathBuf) -> Result<Self, ModelError> {
        let manifest = Manifest::load(&install_dir, &data_dir)?;
        Ok(Self {
            install_dir,
            data_dir,
            manifest,
            gdrive_base_url: DEFAULT_GDRIVE_BASE_URL.to_string(),
        })
    }

    /// Overrides the Google Drive base URL (used in tests against a local mock HTTP server).
    pub fn with_gdrive_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.gdrive_base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Returns the application installation directory containing `manifest.json`.
    pub fn install_dir(&self) -> &Path {
        &self.install_dir
    }

    /// Returns the user data directory (`%LOCALAPPDATA%\SplatStudio`).
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Returns the directory where downloaded/imported `.onnx` models are stored.
    pub fn models_dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    /// Returns the loaded manifest (with any `config.json` overrides applied).
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Loads `data_dir/config.json`, returning defaults when no config file exists.
    pub fn load_user_config(&self) -> Result<UserConfig, ModelError> {
        UserConfig::load(&self.data_dir)
    }

    /// Updates `compute_device` in `data_dir/config.json` while preserving model overrides.
    pub fn save_compute_device(&self, device: ComputeDevice) -> Result<(), ModelError> {
        let mut cfg = self.load_user_config()?;
        cfg.compute_device = device;
        cfg.save(&self.data_dir)
    }

    /// Returns the expected local filesystem path for `id`.
    pub fn model_path(&self, id: ModelId) -> PathBuf {
        let filename = self
            .manifest
            .get(id)
            .map(|m| m.filename.as_str())
            .unwrap_or(match id {
                ModelId::BiRefNet => "birefnet.onnx",
                ModelId::LaMa => "lama.onnx",
                ModelId::MoGe2 => "moge2.onnx",
            });
        self.models_dir().join(filename)
    }

    /// Returns the direct browser download URL for `id`, or an empty string if only a placeholder exists.
    pub fn browser_download_url(&self, id: ModelId) -> String {
        let Some(entry) = self.manifest.get(id) else {
            return String::new();
        };
        if !is_placeholder_gdrive_id(&entry.gdrive_file_id) {
            return build_gdrive_url(&self.gdrive_base_url, &entry.gdrive_file_id);
        }
        entry.mirror_urls.first().cloned().unwrap_or_default()
    }

    /// Checks presence, byte length, and SHA-256 of every model in the manifest.
    pub fn status(&self) -> Vec<(ModelEntry, ModelState)> {
        self.manifest
            .models
            .iter()
            .map(|entry| (entry.clone(), self.verify_entry(entry)))
            .collect()
    }

    /// Returns the verification state of a single model.
    pub fn model_state(&self, id: ModelId) -> ModelState {
        match self.manifest.get(id) {
            Some(entry) => self.verify_entry(entry),
            None => ModelState::Missing,
        }
    }

    /// Returns `true` when every model in the manifest is verified and ready.
    pub fn all_ready(&self) -> bool {
        self.manifest
            .models
            .iter()
            .all(|entry| self.verify_entry(entry) == ModelState::Ready)
    }

    /// Downloads any missing or corrupted models with resumable `.part` files and SHA-256 checks.
    pub fn download_missing(
        &self,
        progress: impl Fn(DownloadProgress),
        cancel: &AtomicBool,
    ) -> Result<(), ModelError> {
        let client = build_http_client()?;

        for entry in &self.manifest.models {
            if cancel.load(Ordering::Relaxed) {
                return Err(ModelError::Cancelled);
            }

            let state = self.verify_entry(entry);
            if state == ModelState::Ready {
                continue;
            }
            let dest_path = self.models_dir().join(&entry.filename);
            if matches!(state, ModelState::Corrupted(_)) {
                let _ = std::fs::remove_file(&dest_path);
            }

            self.download_single_entry(&client, entry, &dest_path, &progress, cancel)?;
        }

        Ok(())
    }

    /// Validates and imports matching ONNX files from a user-selected local folder.
    pub fn import_local_folder(&self, folder: &Path) -> Result<Vec<ModelId>, ModelError> {
        if !folder.is_dir() {
            return Err(ModelError::Io(std::io::Error::new(
                ErrorKind::NotFound,
                format!("import folder does not exist: {}", folder.display()),
            )));
        }

        let mut imported = Vec::new();
        let mut first_mismatch: Option<ModelError> = None;

        for entry in &self.manifest.models {
            let src = folder.join(&entry.filename);
            if !src.is_file() {
                continue;
            }

            let src_len = std::fs::metadata(&src)?.len();
            let actual_sha = sha256_file(&src)?;
            if (entry.bytes > 0 && src_len != entry.bytes)
                || !actual_sha.eq_ignore_ascii_case(&entry.sha256)
            {
                if first_mismatch.is_none() {
                    first_mismatch = Some(ModelError::ChecksumMismatch {
                        model: entry.id,
                        expected: entry.sha256.to_ascii_lowercase(),
                        actual: actual_sha,
                    });
                }
                continue;
            }

            std::fs::create_dir_all(self.models_dir())?;
            let dest = self.models_dir().join(&entry.filename);
            let temp_dest = part_path_for(&dest);
            {
                let mut reader = File::open(&src)?;
                let mut writer = File::create(&temp_dest)?;
                std::io::copy(&mut reader, &mut writer)?;
                writer.sync_all()?;
            }
            std::fs::rename(&temp_dest, &dest)?;
            imported.push(entry.id);
        }

        if let Some(err) = first_mismatch {
            return Err(err);
        }
        Ok(imported)
    }

    fn download_single_entry(
        &self,
        client: &reqwest::blocking::Client,
        entry: &ModelEntry,
        dest_path: &Path,
        progress: &dyn Fn(DownloadProgress),
        cancel: &AtomicBool,
    ) -> Result<(), ModelError> {
        let has_placeholder_gdrive = is_placeholder_gdrive_id(&entry.gdrive_file_id);
        if has_placeholder_gdrive && entry.mirror_urls.is_empty() {
            return Err(ModelError::PlaceholderFileId {
                model: entry.id,
                file_id: entry.gdrive_file_id.clone(),
            });
        }

        let mut last_err: Option<ModelError> = None;

        if !has_placeholder_gdrive {
            let url = build_gdrive_url(&self.gdrive_base_url, &entry.gdrive_file_id);
            match download_to_path(client, &url, entry, dest_path, true, progress, cancel) {
                Ok(()) => return Ok(()),
                Err(err @ ModelError::Cancelled) => return Err(err),
                Err(err) => last_err = Some(err),
            }
        }

        for mirror in &entry.mirror_urls {
            match download_to_path(client, mirror, entry, dest_path, false, progress, cancel) {
                Ok(()) => return Ok(()),
                Err(err @ ModelError::Cancelled) => return Err(err),
                Err(err) => last_err = Some(err),
            }
        }

        Err(last_err.unwrap_or_else(|| ModelError::PlaceholderFileId {
            model: entry.id,
            file_id: entry.gdrive_file_id.clone(),
        }))
    }

    fn verify_entry(&self, entry: &ModelEntry) -> ModelState {
        let path = self.models_dir().join(&entry.filename);
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == ErrorKind::NotFound => return ModelState::Missing,
            Err(err) => return ModelState::Corrupted(err.to_string()),
        };

        if entry.bytes > 0 && meta.len() != entry.bytes {
            return ModelState::Corrupted(format!(
                "expected {} bytes, found {} bytes",
                entry.bytes,
                meta.len()
            ));
        }

        match gdrive::sha256_file(&path) {
            Ok(actual) if actual.eq_ignore_ascii_case(&entry.sha256) => ModelState::Ready,
            Ok(actual) => ModelState::Corrupted(format!(
                "sha256 mismatch: expected {}, got {}",
                entry.sha256.to_ascii_lowercase(),
                actual
            )),
            Err(err) => ModelState::Corrupted(err.to_string()),
        }
    }
}
