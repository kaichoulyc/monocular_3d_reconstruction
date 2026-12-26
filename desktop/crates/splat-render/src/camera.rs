//! Camera math, tilt/zoom/pan clamping, and clear-color constants matching `web/viewer.js`.

use std::f32::consts::PI;

use glam::Mat3;

pub use splat_core::center_depth_metric as center_depth;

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

/// Clamp `(yaw, pitch)` using per-scene `max_tilt_deg` (clamped to `[1, 30]` degrees) when present,
/// otherwise falling back to [`clamp_tilt`].
pub fn clamp_scene_tilt(
    yaw: f32,
    pitch: f32,
    width: u32,
    height: u32,
    focal: f32,
    max_tilt_deg: Option<f32>,
) -> (f32, f32) {
    if let Some(d) = max_tilt_deg.filter(|d| d.is_finite() && *d > 0.0) {
        let y = if yaw.is_finite() { yaw } else { 0.0 };
        let p = if pitch.is_finite() { pitch } else { 0.0 };
        let maximum = d.clamp(1.0, 30.0).to_radians();
        let length = y.hypot(p);
        let ratio = if length > maximum && length > 0.0 {
            maximum / length
        } else {
            1.0
        };
        return (y * ratio, p * ratio);
    }
    clamp_tilt(yaw, pitch, width, height, focal)
}

/// Return the shortest signed angular delta (radians) from `from` to `to` in `[-PI, PI)`.
pub fn wrap_angle_delta(from: f32, to: f32) -> f32 {
    (to - from + PI).rem_euclid(2.0 * PI) - PI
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

/// Maximum pitch magnitude allowed in Free 3D mode (`89°`).
pub const MAX_FREE_PITCH: f32 = 89.0 * PI / 180.0;

/// Active navigation mode in the 3D Splat viewer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CameraMode {
    #[default]
    Framed,
    Free3D,
}

/// Axis Gizmo orientation presets for instant camera snap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisPreset {
    Home,
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
}

/// Orbit camera state for unconstrained `Free 3D` navigation (OpenCV `+X` right, `+Y` down, `+Z` forward).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeCameraState {
    pub target: [f32; 3],
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_deg: f32,
}

impl Default for FreeCameraState {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 2.0],
            distance: 2.0,
            yaw: 0.0,
            pitch: 0.0,
            fov_deg: 45.0,
        }
    }
}

/// Explicit camera pose in world space (used for `Free 3D`, Hybrid 3D, and C2 camera paths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPose {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub fov_deg: f32,
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 2.0],
            fov_deg: 45.0,
        }
    }
}

/// Forward unit view vector for `(yaw, pitch)` in OpenCV camera space.
pub fn view_direction(yaw: f32, pitch: f32) -> [f32; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sx, cx) = pitch.sin_cos();
    [cx * sy, sx, cx * cy]
}

/// Compute `(world_to_camera, camera_pos, view_dir)` for a [`FreeCameraState`].
pub fn free_orbit_camera_pose(state: &FreeCameraState) -> (Mat3, [f32; 3], [f32; 3]) {
    let pitch = state.pitch.clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH);
    let view_dir = view_direction(state.yaw, pitch);
    let rot = world_to_camera_matrix(state.yaw, pitch);
    let dist = state.distance.max(0.05);
    let cam_pos = [
        state.target[0] - view_dir[0] * dist,
        state.target[1] - view_dir[1] * dist,
        state.target[2] - view_dir[2] * dist,
    ];
    (rot, cam_pos, view_dir)
}

/// Compute `(world_to_camera, camera_pos, view_dir)` for a `Framed` tilt camera orbiting `focus_center`.
pub fn framed_camera_pose(
    focus_center: [f32; 3],
    yaw: f32,
    pitch: f32,
) -> (Mat3, [f32; 3], [f32; 3]) {
    let view_dir = view_direction(yaw, pitch);
    let rot = world_to_camera_matrix(yaw, pitch);
    let f = glam::Vec3::from_array(focus_center);
    // R^T * focusCenter (columns of world_to_camera are rows of R^T).
    let r = rot.transpose() * f;
    let cam_pos = [f.x - r.x, f.y - r.y, f.z - r.z];
    (rot, cam_pos, view_dir)
}

/// Convert a `Framed` [`CameraState`] into a [`FreeCameraState`] with zero visual jump.
pub fn framed_to_free(
    cam: &CameraState,
    focus_center: [f32; 3],
    scene_height: u32,
    focal: f32,
) -> FreeCameraState {
    let base_dist = (focus_center[0] * focus_center[0]
        + focus_center[1] * focus_center[1]
        + focus_center[2] * focus_center[2])
        .sqrt()
        .max(0.25);
    let dist = (base_dist / clamp_zoom(cam.zoom)).max(0.05);
    let eff_focal = focal.max(1.0);
    let fov_deg = (2.0 * (0.5 * scene_height.max(1) as f32 / eff_focal).atan())
        .to_degrees()
        .clamp(5.0, 140.0);
    FreeCameraState {
        target: focus_center,
        distance: dist,
        yaw: cam.yaw,
        pitch: cam.pitch.clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH),
        fov_deg,
    }
}

/// Convert a [`FreeCameraState`] back into a clamped `Framed` [`CameraState`], preserving zoom.
pub fn free_to_framed(
    free: &FreeCameraState,
    focus_center: [f32; 3],
    width: u32,
    height: u32,
    focal: f32,
) -> CameraState {
    let base_dist = (focus_center[0] * focus_center[0]
        + focus_center[1] * focus_center[1]
        + focus_center[2] * focus_center[2])
        .sqrt()
        .max(0.25);
    let zoom = clamp_zoom(base_dist / free.distance.max(0.05));
    let (yaw, pitch) = clamp_tilt(free.yaw, free.pitch, width, height, focal);
    CameraState {
        yaw,
        pitch,
        zoom,
        pan: [0.0, 0.0],
    }
}

/// Pan `free.target` along camera-local right/down axes matching screen pixel drag `(dx_px, dy_px)`.
pub fn pan_free_camera(free: &mut FreeCameraState, dx_px: f32, dy_px: f32, focal_px: f32) {
    let rot = world_to_camera_matrix(free.yaw, free.pitch.clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH));
    let scale = free.distance.max(0.05) / focal_px.max(1.0);
    let delta = rot.row(0) * (dx_px * scale) + rot.row(1) * (dy_px * scale);
    free.target = [
        free.target[0] - delta.x,
        free.target[1] - delta.y,
        free.target[2] - delta.z,
    ];
}

/// Translate `free.target` along camera-relative forward/right/up vectors (`WASD`/`QE`), scaled by `dt_s`.
pub fn fly_move_free_camera(
    free: &mut FreeCameraState,
    forward: f32,
    right: f32,
    up: f32,
    dt_s: f32,
) {
    let dt = if dt_s.is_finite() {
        dt_s.clamp(0.0, 0.1)
    } else {
        0.0
    };
    let speed = free.distance.max(0.5) * (dt * 2.0);
    let rot = world_to_camera_matrix(free.yaw, free.pitch.clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH));
    let rt = rot.transpose();
    let dir_r = rt.x_axis;
    let dir_u = -rt.y_axis; // OpenCV +Y is down
    let dir_f = rt.z_axis;
    let delta = dir_f * (forward * speed) + dir_r * (right * speed) + dir_u * (up * speed);
    free.target = [
        free.target[0] + delta.x,
        free.target[1] + delta.y,
        free.target[2] + delta.z,
    ];
}

/// Snap a [`FreeCameraState`] to a standard Axis Gizmo viewpoint.
pub fn apply_axis_preset(
    preset: AxisPreset,
    base_target: [f32; 3],
    base_dist: f32,
) -> FreeCameraState {
    let (yaw, pitch) = match preset {
        AxisPreset::Home | AxisPreset::Front => (0.0, 0.0),
        AxisPreset::Back => (PI, 0.0),
        AxisPreset::Left => (PI * 0.5, 0.0),
        AxisPreset::Right => (-PI * 0.5, 0.0),
        AxisPreset::Top => (0.0, MAX_FREE_PITCH * 0.92),
        AxisPreset::Bottom => (0.0, -MAX_FREE_PITCH * 0.92),
    };
    FreeCameraState {
        target: base_target,
        distance: base_dist.max(0.25),
        yaw,
        pitch,
        fov_deg: 45.0,
    }
}

/// Compute a smooth fly-to camera pose framing an axis-aligned bounding box.
pub fn compute_fly_to_pose(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    current_pos: [f32; 3],
    fov_deg: f32,
) -> CameraPose {
    let center = [
        0.5 * (bounds_min[0] + bounds_max[0]),
        0.5 * (bounds_min[1] + bounds_max[1]),
        0.5 * (bounds_min[2] + bounds_max[2]),
    ];
    let ext = [
        (bounds_max[0] - bounds_min[0]).abs(),
        (bounds_max[1] - bounds_min[1]).abs(),
        (bounds_max[2] - bounds_min[2]).abs(),
    ];
    let radius = (0.5 * (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt()).max(0.25);
    let half_fov = (fov_deg.clamp(5.0, 140.0) * 0.5).to_radians();
    let dist = (radius / half_fov.sin().max(0.1)) * 1.45;
    let dx = current_pos[0] - center[0];
    let dy = current_pos[1] - center[1];
    let dz = current_pos[2] - center[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    let dir = if len > 1e-4 {
        [dx / len, dy / len, dz / len]
    } else {
        [0.34, -0.32, -0.884]
    };
    CameraPose {
        position: [
            center[0] + dir[0] * dist,
            center[1] + dir[1] * dist,
            center[2] + dir[2] * dist,
        ],
        target: center,
        fov_deg,
    }
}
