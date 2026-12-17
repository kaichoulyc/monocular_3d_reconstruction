//! Model manifest, Google Drive downloader, and local model store for Splat Studio.

pub mod gdrive;
pub mod manifest;
pub mod store;

use std::path::PathBuf;
use thiserror::Error;

pub use manifest::{ComputeDevice, Manifest, ModelEntry, ModelId, ModelOverride, UserConfig};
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

    /// Manifest still has a `REPLACE_WITH_` placeholder Google Drive file ID.
    #[error(
        "model {model} has placeholder Google Drive ID ({file_id}); \
         import local ONNX files via `import_local_folder`, bundle `manifest.local.json`, \
         or override `gdrive_file_id`/`mirror_urls` in config.json"
    )]
    PlaceholderFileId { model: ModelId, file_id: String },

    /// Google Drive returned an HTML page (e.g. quota exceeded) instead of model bytes.
    #[error("Google Drive returned HTML / quota page instead of model bytes: {0}")]
    DriveQuotaOrHtml(String),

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
