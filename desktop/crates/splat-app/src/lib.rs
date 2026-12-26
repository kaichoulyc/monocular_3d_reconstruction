//! Native desktop application crate (`splat-app`) for Splat Studio (Windows & macOS).

pub mod bridge_launcher;
pub mod flow_brush;
pub mod mask_canvas;
pub mod pipeline_types;
pub mod state;
pub mod theme;
pub mod ui;
pub mod worker;

pub use mask_canvas::{
    apply_brush_stroke, apply_edge_preview, clamp_edge_params, compute_preview_dims,
    downscale_rgb_preview, MaskEditorState, MaskInteractionMode, MaskTool, MaskView,
    SamApplyAction, SamPoint, MAX_PREVIEW_EDGE, MAX_UNDO_STEPS,
};
pub use pipeline_types::{BackendDevice, PipelineEvent, SegmentResult, StageTiming};
pub use state::{
    ActiveTask, AppMode, AppState, ExportKind, HybridUiState, SavedSceneEntry, SavedSceneOrigin,
    SourceItem, SourceKind, StageView, ViewTab, WorkerCommand, WorkerEvent, EXAMPLE_DISPLAY_NAME,
    EXAMPLE_WEBP_BYTES, PREVIEW_MAX_EDGE,
};
