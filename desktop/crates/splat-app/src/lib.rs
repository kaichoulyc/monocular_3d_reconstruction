//! Native Windows desktop application crate (`splat-app`) for Splat Studio.

pub mod mask_canvas;
pub mod state;
pub mod ui;
pub mod worker;

pub use mask_canvas::{
    apply_brush_stroke, apply_edge_preview, clamp_edge_params, MaskEditorState, MaskTool, MaskView,
    MAX_UNDO_STEPS,
};
pub use state::{
    ActiveTask, AppMode, AppState, ExportKind, StageView, WorkerCommand, WorkerEvent,
    DEFAULT_SPLAT_LIMIT, EXAMPLE_DISPLAY_NAME, EXAMPLE_WEBP_BYTES,
};
