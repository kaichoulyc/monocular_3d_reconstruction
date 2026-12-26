//! Pipeline progress, timing, segmentation, and backend device status types.

use splat_core::{GrayImage, RgbImage};

/// Active reconstruction backend reported in the studio status pill.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum BackendDevice {
    Cuda,
    Cpu,
    #[default]
    Offline,
}

impl BackendDevice {
    /// Map a bridge status device string into a [`BackendDevice`].
    pub fn from_bridge_device(device: Option<&str>, bridge_ready: bool) -> Self {
        if !bridge_ready {
            return Self::Offline;
        }
        match device.map(str::trim) {
            Some(d) if d.to_ascii_lowercase().contains("cpu") => Self::Cpu,
            Some(_) | None => Self::Cuda,
        }
    }

    /// Return the short status label displayed for this backend state.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Cuda => "BRIDGE · CUDA",
            Self::Cpu => "BRIDGE · CPU",
            Self::Offline => "Offline",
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
