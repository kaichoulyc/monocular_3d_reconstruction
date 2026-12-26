//! Video dimension clamping and elliptical orbit angle sampling matching `web/video_export.js`.

use std::f32::consts::TAU;

/// Compute MP4 export dimensions with longest edge <= `max_edge` and even dimensions >= 2.
pub fn export_video_size(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let safe_w = f64::from(width.max(2));
    let safe_h = f64::from(height.max(2));
    let safe_max = f64::from((max_edge / 2 * 2).max(2));
    let longest = safe_w.max(safe_h);
    let scale = if longest > safe_max {
        safe_max / longest
    } else {
        1.0
    };
    let out_w = ((safe_w * scale / 2.0).round() as u32)
        .saturating_mul(2)
        .max(2);
    let out_h = ((safe_h * scale / 2.0).round() as u32)
        .saturating_mul(2)
        .max(2);
    (out_w, out_h)
}

/// Scale `(width, height)` proportionally so the longest edge equals `max_edge`
/// (upscaling smaller scenes, downscaling larger scenes), with even dimensions >= 2.
pub fn resolve_export_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let safe_w = f64::from(width.max(2));
    let safe_h = f64::from(height.max(2));
    let safe_max = f64::from((max_edge / 2 * 2).max(2));
    let longest = safe_w.max(safe_h);
    let scale = safe_max / longest;
    let out_w = ((safe_w * scale / 2.0).round() as u32)
        .saturating_mul(2)
        .max(2);
    let out_h = ((safe_h * scale / 2.0).round() as u32)
        .saturating_mul(2)
        .max(2);
    (out_w, out_h)
}

/// Sample looping elliptical `(yaw, pitch)` angles in radians for normalized `progress` in `[0, 1]`.
pub fn loop_orbit_angles(progress: f32, max_angle: f32, vertical_ratio: f32) -> (f32, f32) {
    let theta = progress * TAU;
    let rx = max_angle * 0.9;
    let ry = rx * vertical_ratio;
    let (sin_t, cos_t) = theta.sin_cos();
    (rx * sin_t, -ry * cos_t)
}

/// Compute total frame count for `duration_ms` at `fps` (clamped to at least 2 frames).
pub(crate) fn total_frame_count(duration_ms: u32, fps: u32) -> u32 {
    (((f64::from(duration_ms) / 1000.0) * f64::from(fps)).round() as u32).max(2)
}
