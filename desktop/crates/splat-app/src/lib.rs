//! Native desktop application crate (`splat-app`) for Splat Studio (Windows & macOS).

pub mod mask_canvas;
pub mod state;
pub mod ui;
pub mod worker;

pub use mask_canvas::{
    apply_brush_stroke, apply_edge_preview, clamp_edge_params, compute_preview_dims,
    downscale_rgb_preview, MaskEditorState, MaskTool, MaskView, MAX_PREVIEW_EDGE, MAX_UNDO_STEPS,
};
pub use state::{
    ActiveTask, AppMode, AppState, ExportKind, StageView, WorkerCommand, WorkerEvent,
    DEFAULT_SPLAT_LIMIT, EXAMPLE_DISPLAY_NAME, EXAMPLE_WEBP_BYTES, PREVIEW_MAX_EDGE,
};
