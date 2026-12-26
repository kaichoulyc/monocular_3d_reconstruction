//! Pipeline progress, timing, segmentation, and backend device status types.

use splat_core::{GrayImage, RgbImage};

/// Active reconstruction backend reported in the studio status pill.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum BackendDevice {
    Cuda,
    Mps,
    Cpu,
    Other(String),
    #[default]
    Offline,
}

impl BackendDevice {
    /// Map a bridge status device string into a [`BackendDevice`].
    pub fn from_bridge_device(device: Option<&str>, bridge_ready: bool) -> Self {
        if !bridge_ready {
            return Self::Offline;
        }
        let Some(trimmed) = device.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Other("READY".to_string());
        };
        let lower = trimmed.to_ascii_lowercase();
        if lower == "cuda" || lower.starts_with("cuda:") {
            Self::Cuda
        } else if lower == "mps" || lower.starts_with("mps:") {
            Self::Mps
        } else if lower == "cpu" || lower.starts_with("cpu:") {
            Self::Cpu
        } else {
            Self::Other(trimmed.to_ascii_uppercase())
        }
    }

    /// Return the short status label displayed for this backend state.
    pub fn label(&self) -> String {
        match self {
            Self::Cuda => "BRIDGE · CUDA".to_string(),
            Self::Mps => "BRIDGE · MPS".to_string(),
            Self::Cpu => "BRIDGE · CPU".to_string(),
            Self::Other(name) => format!("BRIDGE · {name}"),
            Self::Offline => "Offline".to_string(),
        }
    }
}

/// Wall-clock duration recorded for a completed pipeline stage.
#[derive(Debug, Clone, PartialEq)]
pub struct StageTiming {
    pub stage: String,
    pub seconds: f32,
}

/// Live progress and status notifications emitted by the Python/CUDA bridge worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineEvent {
    StageStarted(String),
    Progress(u8),
    DeviceChanged(BackendDevice),
    Completed,
    Cancelled,
    Error(String),
}

/// Output from Phase 1 subject segmentation returned by the Python/CUDA bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentResult {
    pub source_rgb: RgbImage,
    pub focal: f32,
    pub mask: GrayImage,
    pub coverage: f32,
    pub no_subject_detected: bool,
    pub elapsed_s: f32,
}
