//! Camera math, tilt/zoom/pan clamping, and clear-color constants matching `web/viewer.js`.

use std::f32::consts::PI;

use glam::Mat3;

pub use splat_core::center_depth;

/// Maximum camera tilt angle in radians (`PI / 20`, i.e. 9 degrees).
pub const MAX_TILT: f32 = PI / 20.0;

/// Fraction of the smaller viewport dimension used to bound telephoto tilt.
pub const TILT_COVERAGE: f32 = 0.2;

/// Minimum allowed zoom factor.
pub const MIN_ZOOM: f32 = 0.5;

/// Maximum allowed zoom factor.
pub const MAX_ZOOM: f32 = 4.0;

/// Maximum device pixel ratio used for viewport scaling.
pub const MAX_DPR: f32 = 2.0;

/// Solid dark clear color matching `#0b0d12` in normalized `[r, g, b, a]` channels.
pub const BG_CLEAR_RGBA: [f64; 4] = [11.0 / 255.0, 13.0 / 255.0, 18.0 / 255.0, 1.0];

/// `wgpu::Color` clear color matching [`BG_CLEAR_RGBA`].
pub const BG_CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: BG_CLEAR_RGBA[0],
    g: BG_CLEAR_RGBA[1],
    b: BG_CLEAR_RGBA[2],
    a: BG_CLEAR_RGBA[3],
};

/// Interactive 3D camera state (angles in radians, normalized zoom and viewport-fraction pan).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraState {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
            pan: [0.0, 0.0],
        }
    }
}

/// Clamp `zoom` into `[MIN_ZOOM, MAX_ZOOM]`, defaulting non-finite values to `1.0`.
pub fn clamp_zoom(zoom: f32) -> f32 {
    if !zoom.is_finite() {
        return 1.0;
    }
    zoom.clamp(MIN_ZOOM, MAX_ZOOM)
}

/// Clamp normalized viewport pan so the scene stays centered at `zoom <= 1.0`
/// and bounded proportionally by `(zoom - 1.0) * 0.5` when zoomed in.
pub fn clamp_pan(pan: [f32; 2], zoom: f32) -> [f32; 2] {
    let max_pan = ((zoom - 1.0) * 0.5).max(0.0);
    if max_pan == 0.0 || !max_pan.is_finite() {
        return [0.0, 0.0];
    }
    [
        if pan[0].is_finite() {
            pan[0].clamp(-max_pan, max_pan)
        } else {
            0.0
        },
        if pan[1].is_finite() {
            pan[1].clamp(-max_pan, max_pan)
        } else {
            0.0
        },
    ]
}

/// Apply multiplicative `factor` to `zoom` while keeping `anchor` (in `[-0.5, 0.5]`) fixed.
pub fn zoom_around_point(
    pan: [f32; 2],
    zoom: f32,
    factor: f32,
    anchor: [f32; 2],
) -> (f32, [f32; 2]) {
    let next_zoom = clamp_zoom(zoom * factor);
    let scale = if zoom > 0.0 && zoom.is_finite() {
        next_zoom / zoom
    } else {
        1.0
    };
    let next_pan_x = anchor[0] - (anchor[0] - pan[0]) * scale;
    let next_pan_y = anchor[1] - (anchor[1] - pan[1]) * scale;
    (next_zoom, clamp_pan([next_pan_x, next_pan_y], next_zoom))
}

/// Compute the maximum radial tilt angle (in radians) for a viewport of `(width, height)` and `focal`.
pub fn max_tilt_angle(width: u32, height: u32, focal: f32) -> f32 {
    if width == 0 || height == 0 {
        return 0.0;
    }
    if !focal.is_finite() || focal <= 0.0 {
        return MAX_TILT;
    }
    let coverage = ((TILT_COVERAGE * width.min(height) as f32) / focal).atan();
    MAX_TILT.min(coverage)
}

/// Clamp `(yaw, pitch)` within a shared radial angular budget of [`max_tilt_angle`].
pub fn clamp_tilt(yaw: f32, pitch: f32, width: u32, height: u32, focal: f32) -> (f32, f32) {
    let y = if yaw.is_finite() { yaw } else { 0.0 };
    let p = if pitch.is_finite() { pitch } else { 0.0 };
    let length = y.hypot(p);
    let maximum = max_tilt_angle(width, height, focal);
    let ratio = if length > maximum && length > 0.0 {
        maximum / length
    } else {
        1.0
    };
    (y * ratio, p * ratio)
}

/// Cap device pixel ratio at [`MAX_DPR`] (`2.0`), defaulting invalid values to `1.0`.
pub fn clamp_dpr(dpr: f32) -> f32 {
    if !dpr.is_finite() || dpr <= 0.0 {
        1.0
    } else {
        dpr.min(MAX_DPR)
    }
}

/// Compute the uniform contain-fit scale mapping scene dimensions into viewport pixels.
pub fn fit_scale(
    scene_width: u32,
    scene_height: u32,
    viewport_width: u32,
    viewport_height: u32,
) -> f32 {
    let sw = scene_width.max(1) as f32;
    let sh = scene_height.max(1) as f32;
    let vw = viewport_width.max(1) as f32;
    let vh = viewport_height.max(1) as f32;
    (vw / sw).min(vh / sh)
}

/// Compute the 3x3 world-to-camera rotation matrix matching `web/viewer.js`.
pub fn world_to_camera_matrix(yaw: f32, pitch: f32) -> Mat3 {
    let (sy, cy) = yaw.sin_cos();
    let (sx, cx) = pitch.sin_cos();
    Mat3::from_cols_array(&[cy, -sx * sy, cx * sy, 0.0, cx, sx, -sy, -sx * cy, cx * cy])
}
