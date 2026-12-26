//! Model manifest, HTTPS downloader, and local model store for Splat Studio.

pub mod download;
pub mod manifest;
pub mod store;

use std::path::PathBuf;
use thiserror::Error;

pub use manifest::{
    AccentPreset, ComputeDevice, Manifest, ModelEntry, ModelId, ModelOverride, ThemeMode,
    UserConfig, DEFAULT_PYTHON_BRIDGE_URL,
};
pub use store::{DownloadProgress, ModelState, ModelStore};

/// Errors produced while loading model manifests, verifying files, or downloading weights.
#[derive(Debug, Error)]
pub enum ModelError {
    /// `manifest.json` was not found in the application install directory.
    #[error("model manifest missing at {0}")]
    ManifestMissing(PathBuf),

    /// `manifest.json` or `config.json` could not be parsed or failed validation.
    #[error("invalid model manifest or config: {0}")]
    InvalidManifest(String),

    /// Model has no configured download URL in `manifest.json` or `config.json`.
    #[error(
        "model {model} has no configured download URL; \
         import local ONNX files via `import_local_folder` \
         or configure `url`/`mirror_urls` in config.json"
    )]
    MissingDownloadUrl { model: ModelId },

    /// Server returned an HTML page instead of binary ONNX weights.
    #[error("model server returned HTML instead of binary ONNX weights: {0}")]
    UnexpectedHtmlResponse(String),

    /// Downloaded or imported file failed SHA-256 verification.
    #[error("SHA-256 checksum mismatch for {model}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        model: ModelId,
        expected: String,
        actual: String,
    },

    /// Download was cancelled by the caller.
    #[error("model download cancelled")]
    Cancelled,

    /// Underlying HTTP client failure.
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// Non-success HTTP response status.
    #[error("HTTP status {status} from {url}")]
    HttpStatus { status: u16, url: String },

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
