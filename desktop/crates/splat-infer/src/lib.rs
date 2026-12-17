//! Sequential ONNX Runtime inference runner for Splat Studio.

pub mod pipeline;
pub mod session;

pub use pipeline::{InferenceEngine, PipelineEvent, SceneResult, SegmentResult, StageTiming};
pub use session::{
    EpBackend, ExecutionDevice, InferError, LamaEpPolicy, ModelEpPolicy, ModelSession,
    MogeRawOutput, OrtSessionRunner, SessionRunner,
};
pub use splat_models::ComputeDevice;
