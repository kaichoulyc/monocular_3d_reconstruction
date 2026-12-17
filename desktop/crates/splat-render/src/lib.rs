//! Headless and interactive `wgpu` 3D Gaussian splat renderer and camera controller.

pub mod camera;
pub mod renderer;

pub use camera::{
    center_depth, clamp_dpr, clamp_pan, clamp_tilt, clamp_zoom, fit_scale, max_tilt_angle,
    world_to_camera_matrix, zoom_around_point, CameraState, BG_CLEAR_COLOR, BG_CLEAR_RGBA, MAX_DPR,
    MAX_TILT, MAX_ZOOM, MIN_ZOOM, TILT_COVERAGE,
};
pub use renderer::{create_headless_device, RenderError, SplatRenderer};
