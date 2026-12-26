//! C2 cubic B-spline camera motion presets, joint arc-length reparameterization,
//! additive holds, and photo overlay crossfade curves.
//!
//! Direct port of `frontend/src/engines/cameraPath.js`.

use std::f32::consts::PI;

use splat_render::{CameraKeyframeData, CameraMotionData, CameraPose};

const ARC_SAMPLES_PER_SEG: usize = 48;
const EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    SubtleDrift,
    LivingStill,
    SlowPush,
    GentleArc,
    KenBurns,
}

impl CameraPreset {
    pub fn from_id(id: &str) -> Self {
        match id {
            "living_still" => Self::LivingStill,
            "slow_push" => Self::SlowPush,
            "gentle_arc" => Self::GentleArc,
            "ken_burns" => Self::KenBurns,
            _ => Self::SubtleDrift,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathLoopMode {
    PingPong,
    Closed,
    OneWay,
}

impl PathLoopMode {
    pub fn from_id(id: &str) -> Self {
        match id {
            "closed" => Self::Closed,
            "one_way" => Self::OneWay,
            _ => Self::PingPong,
        }
    }
}

/// Additive motion timeline (`total_duration_s = start_hold_s + motion_s + end_hold_s`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionTimeline {
    pub motion_s: f32,
    pub start_hold_s: f32,
    pub end_hold_s: f32,
    pub total_duration_s: f32,
}

pub fn resolve_motion_timeline(
    motion_duration_s: f32,
    motion: &CameraMotionData,
) -> MotionTimeline {
    let motion_s = motion_duration_s.max(0.5);
    let start_hold_s = if motion.start_hold_s.is_finite() {
        motion.start_hold_s.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let end_hold_s = if motion.end_hold_s.is_finite() {
        motion.end_hold_s.clamp(0.0, 10.0)
    } else {
        0.0
    };
    MotionTimeline {
        motion_s,
        start_hold_s,
        end_hold_s,
        total_duration_s: start_hold_s + motion_s + end_hold_s,
    }
}

pub fn remap_hold_time_to_camera_u(t_sec: f32, timeline: &MotionTimeline) -> f32 {
    if t_sec <= timeline.start_hold_s {
        return 0.0;
    }
    if t_sec >= timeline.start_hold_s + timeline.motion_s {
        return 1.0;
    }
    (t_sec - timeline.start_hold_s) / timeline.motion_s
}

fn smootherstep(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

/// Compute photo overlay crossfade alpha in `[0, 1]` at elapsed time `t_sec`.
pub fn evaluate_overlay_opacity(
    t_sec: f32,
    timeline: &MotionTimeline,
    motion: &CameraMotionData,
) -> f32 {
    let ov = &motion.overlay_transition;
    if !ov.enabled {
        return 0.0;
    }
    let t = t_sec.max(0.0);
    let intro_s = ov.intro_s.clamp(0.2, 6.0);
    let intro_start = (timeline.start_hold_s - intro_s).max(0.0);
    let intro_end = intro_start + intro_s;
    let intro_alpha = if t <= intro_start {
        1.0
    } else if t < intro_end {
        1.0 - smootherstep((t - intro_start) / intro_s)
    } else {
        0.0
    };

    let outro_alpha = if ov.outro_enabled {
        let outro_s = ov.outro_s.clamp(0.2, 6.0);
        let outro_start = (timeline.total_duration_s - outro_s)
            .min(timeline.total_duration_s - timeline.end_hold_s)
            .max(0.0);
        let outro_end = outro_start + outro_s;
        if t >= outro_end {
            1.0
        } else if t > outro_start {
            smootherstep((t - outro_start) / outro_s)
        } else {
            0.0
        }
    } else {
        0.0
    };

    intro_alpha.max(outro_alpha).clamp(0.0, 1.0)
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
fn norm3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l > EPS {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

struct Basis {
    forward: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    dist: f32,
}

fn compute_basis(home: &CameraPose) -> Basis {
    let to_target = sub3(home.target, home.position);
    let dist = len3(to_target).max(0.5);
    let forward = norm3(to_target, [0.0, 0.0, 1.0]);
    let world_up = if dot3(forward, [0.0, 1.0, 0.0]).abs() > 0.96 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = norm3(cross3(forward, world_up), [1.0, 0.0, 0.0]);
    let up = norm3(cross3(right, forward), [0.0, 1.0, 0.0]);
    Basis {
        forward,
        right,
        up,
        dist,
    }
}

fn orbit_around_target(target: [f32; 3], basis: &Basis, yaw: f32, pitch: f32) -> [f32; 3] {
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let dir = add3(
        add3(
            scale3(basis.forward, -cp * cy),
            scale3(basis.right, cp * sy),
        ),
        scale3(basis.up, sp),
    );
    add3(target, scale3(dir, basis.dist))
}

pub fn evaluate_preset_pose(
    home: &CameraPose,
    preset: CameraPreset,
    intensity: f32,
    loop_mode: PathLoopMode,
    ease_endpoints: bool,
    u: f32,
) -> CameraPose {
    let intensity = intensity.clamp(0.0, 1.0);
    let t = u.clamp(0.0, 1.0);
    if preset == CameraPreset::LivingStill || intensity <= 0.0 {
        return *home;
    }
    let basis = compute_basis(home);
    let fov_rad = home.fov_deg.clamp(5.0, 140.0).to_radians();
    let amp = (fov_rad * 0.16).min(0.14) * intensity;
    let eased_phase = if ease_endpoints { smootherstep(t) } else { t };
    let theta = eased_phase * PI * 2.0;

    match preset {
        CameraPreset::LivingStill => *home,
        CameraPreset::SubtleDrift => {
            let yaw = amp * theta.sin();
            let pitch = amp * 0.08 * (1.0 - theta.cos());
            CameraPose {
                position: orbit_around_target(home.target, &basis, yaw, pitch),
                target: home.target,
                fov_deg: home.fov_deg,
            }
        }
        CameraPreset::SlowPush => {
            let s = 0.5 - 0.5 * (t * PI * 2.0).cos();
            let offset = basis.dist * 0.14 * intensity * s;
            CameraPose {
                position: add3(home.position, scale3(basis.forward, offset)),
                target: home.target,
                fov_deg: home.fov_deg,
            }
        }
        CameraPreset::GentleArc => {
            let yaw = amp * 1.15 * theta.sin();
            let pitch = -amp * 0.18 * (theta.cos() - 1.0);
            CameraPose {
                position: orbit_around_target(home.target, &basis, yaw, pitch),
                target: home.target,
                fov_deg: home.fov_deg,
            }
        }
        CameraPreset::KenBurns => {
            let s = if loop_mode == PathLoopMode::OneWay {
                smootherstep(t)
            } else {
                0.5 - 0.5 * (t * PI * 2.0).cos()
            };
            let yaw = (s - 0.5) * amp * 1.2;
            let push = basis.dist * 0.06 * intensity * s;
            let orbited = orbit_around_target(home.target, &basis, yaw, 0.0);
            CameraPose {
                position: add3(orbited, scale3(basis.forward, push)),
                target: home.target,
                fov_deg: home.fov_deg,
            }
        }
    }
}

fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut c_prime = vec![0.0_f64; n];
    let mut d_prime = vec![0.0_f64; n];
    c_prime[0] = if n > 1 { upper[0] / diag[0] } else { 0.0 };
    d_prime[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        c_prime[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x
}

fn solve_natural_bspline(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n < 3 {
        return values.to_vec();
    }
    let m = n - 2;
    let lower = vec![1.0; m];
    let diag = vec![4.0; m];
    let upper = vec![1.0; m];
    let mut rhs: Vec<f64> = (0..m).map(|k| 6.0 * values[k + 1]).collect();
    rhs[0] -= values[0];
    rhs[m - 1] -= values[n - 1];
    let interior = solve_tridiagonal(&lower, &diag, &upper, &rhs);
    let mut out = Vec::with_capacity(n);
    out.push(values[0]);
    out.extend(interior);
    out.push(values[n - 1]);
    out
}

fn solve_periodic_bspline(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n < 3 {
        return values.to_vec();
    }
    let lower = vec![1.0; n];
    let mut diag = vec![4.0; n];
    let upper = vec![1.0; n];
    diag[0] = 3.0;
    diag[n - 1] = 3.0;
    let rhs: Vec<f64> = values.iter().map(|v| 6.0 * v).collect();
    let mut u = vec![0.0; n];
    u[0] = 1.0;
    u[n - 1] = 1.0;
    let y = solve_tridiagonal(&lower, &diag, &upper, &rhs);
    let z = solve_tridiagonal(&lower, &diag, &upper, &u);
    let factor = (y[0] + y[n - 1]) / (1.0 + z[0] + z[n - 1]);
    y.iter()
        .zip(z.iter())
        .map(|(yi, zi)| yi - factor * zi)
        .collect()
}

fn build_smoothed_controls_1d(values: &[f64], closed: bool, smoothness: f64) -> Vec<f64> {
    let n = values.len();
    if n < 3 {
        return values.to_vec();
    }
    let s = smoothness.clamp(0.0, 1.0);
    let q_interp = if closed {
        solve_periodic_bspline(values)
    } else {
        solve_natural_bspline(values)
    };
    let mut q: Vec<f64> = values
        .iter()
        .zip(q_interp.iter())
        .map(|(v, qi)| qi * (1.0 - s) + v * s)
        .collect();
    if closed {
        // Strictly pin B(0) = B(1) = values[0] while keeping exact C2 periodicity.
        q[0] = (6.0 * values[0] - q[n - 1] - q[1]) / 4.0;
    }
    q
}

fn ctrl_at(q: &[f64], i: isize, closed: bool) -> f64 {
    let n = q.len() as isize;
    if closed {
        let idx = ((i % n) + n) % n;
        q[idx as usize]
    } else if i < 0 {
        2.0 * q[0] - q[1]
    } else if i >= n {
        2.0 * q[(n - 1) as usize] - q[(n - 2) as usize]
    } else {
        q[i as usize]
    }
}

fn eval_cubic_bspline_1d(q: &[f64], closed: bool, seg: usize, u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let inv = 1.0 - t;
    let b0 = (inv * inv * inv) / 6.0;
    let b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    let b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    let b3 = t3 / 6.0;
    let s = seg as isize;
    b0 * ctrl_at(q, s - 1, closed)
        + b1 * ctrl_at(q, s, closed)
        + b2 * ctrl_at(q, s + 1, closed)
        + b3 * ctrl_at(q, s + 2, closed)
}

struct SplineControls {
    px: Vec<f64>,
    py: Vec<f64>,
    pz: Vec<f64>,
    tx: Vec<f64>,
    ty: Vec<f64>,
    tz: Vec<f64>,
    fov: Vec<f64>,
}

/// Precomputed arc-length-parameterized C2 uniform cubic B-spline camera path.
pub struct ArcLengthSpline {
    keyframes: Vec<CameraPose>,
    closed: bool,
    controls: Option<SplineControls>,
    fallback_dir: [f32; 3],
    seg_count: usize,
    cumulative: Vec<f32>,
    total_length: f32,
}

impl ArcLengthSpline {
    pub fn build(keyframes: &[CameraKeyframeData], closed: bool, smoothness: f32) -> Self {
        let list: Vec<CameraPose> = keyframes
            .iter()
            .map(|k| CameraPose {
                position: k.position,
                target: k.target,
                fov_deg: k.fov.clamp(5.0, 140.0),
            })
            .collect();
        let is_closed = closed && list.len() >= 3;
        let smooth = f64::from(smoothness.clamp(0.0, 1.0));
        let seg_count = if list.len() < 2 {
            0
        } else if is_closed {
            list.len()
        } else {
            list.len() - 1
        };
        let fallback_dir = list
            .first()
            .map(|k| norm3(sub3(k.target, k.position), [0.0, 0.0, 1.0]))
            .unwrap_or([0.0, 0.0, 1.0]);

        let mut cumulative = vec![0.0_f32];
        let mut total_length = 0.0_f32;
        let controls = if seg_count > 0 {
            let ctrl = SplineControls {
                px: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.position[0]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                py: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.position[1]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                pz: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.position[2]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                tx: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.target[0]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                ty: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.target[1]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                tz: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.target[2]))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
                fov: build_smoothed_controls_1d(
                    &list
                        .iter()
                        .map(|k| f64::from(k.fov_deg))
                        .collect::<Vec<_>>(),
                    is_closed,
                    smooth,
                ),
            };
            let mean_dist = list
                .iter()
                .map(|k| len3(sub3(k.target, k.position)))
                .sum::<f32>()
                / list.len() as f32;
            let ref_dist = mean_dist.max(1.0);
            let mut prev = sample_raw(&ctrl, is_closed, 0, 0.0, fallback_dir);
            for seg in 0..seg_count {
                for s in 1..=ARC_SAMPLES_PER_SEG {
                    let pt = sample_raw(
                        &ctrl,
                        is_closed,
                        seg,
                        s as f64 / ARC_SAMPLES_PER_SEG as f64,
                        fallback_dir,
                    );
                    total_length += pose_step_distance(&prev, &pt, ref_dist);
                    cumulative.push(total_length);
                    prev = pt;
                }
            }
            Some(ctrl)
        } else {
            None
        };

        Self {
            keyframes: list,
            closed: is_closed,
            controls,
            fallback_dir,
            seg_count,
            cumulative,
            total_length,
        }
    }

    pub fn evaluate_fraction(&self, s: f32) -> Option<CameraPose> {
        if self.keyframes.is_empty() {
            return None;
        }
        if self.keyframes.len() == 1 {
            return Some(self.keyframes[0]);
        }
        let f = s.clamp(0.0, 1.0);
        if f <= 0.0 {
            return Some(self.keyframes[0]);
        }
        if f >= 1.0 {
            return Some(if self.closed {
                self.keyframes[0]
            } else {
                self.keyframes[self.keyframes.len() - 1]
            });
        }
        if self.keyframes.len() == 2 && !self.closed {
            let a = self.keyframes[0];
            let b = self.keyframes[1];
            return Some(CameraPose {
                position: lerp3(a.position, b.position, f),
                target: lerp3(a.target, b.target, f),
                fov_deg: a.fov_deg + (b.fov_deg - a.fov_deg) * f,
            });
        }
        let mut param = f * self.seg_count as f32;
        if self.total_length > 1e-4 {
            let target_dist = f * self.total_length;
            let mut lo = 0usize;
            let mut hi = self.cumulative.len() - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) >> 1;
                if self.cumulative[mid] < target_dist {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let d0 = self.cumulative[lo];
            let d1 = self.cumulative[hi];
            let alpha = if d1 > d0 {
                (target_dist - d0) / (d1 - d0)
            } else {
                0.0
            };
            param = (lo as f32 + alpha) / ARC_SAMPLES_PER_SEG as f32;
        }
        let seg = (param.floor() as usize).min(self.seg_count - 1);
        let local_u = (param - seg as f32).clamp(0.0, 1.0) as f64;
        self.controls
            .as_ref()
            .map(|c| sample_raw(c, self.closed, seg, local_u, self.fallback_dir))
    }
}

fn sample_raw(
    ctrl: &SplineControls,
    closed: bool,
    seg: usize,
    u: f64,
    fallback_dir: [f32; 3],
) -> CameraPose {
    let position = [
        eval_cubic_bspline_1d(&ctrl.px, closed, seg, u) as f32,
        eval_cubic_bspline_1d(&ctrl.py, closed, seg, u) as f32,
        eval_cubic_bspline_1d(&ctrl.pz, closed, seg, u) as f32,
    ];
    let mut target = [
        eval_cubic_bspline_1d(&ctrl.tx, closed, seg, u) as f32,
        eval_cubic_bspline_1d(&ctrl.ty, closed, seg, u) as f32,
        eval_cubic_bspline_1d(&ctrl.tz, closed, seg, u) as f32,
    ];
    if len3(sub3(target, position)) < 1e-3 {
        target = add3(position, scale3(fallback_dir, 1e-2));
    }
    let fov_deg = (eval_cubic_bspline_1d(&ctrl.fov, closed, seg, u) as f32).clamp(5.0, 140.0);
    CameraPose {
        position,
        target,
        fov_deg,
    }
}

fn pose_step_distance(prev: &CameraPose, next: &CameraPose, ref_dist: f32) -> f32 {
    let dp = len3(sub3(next.position, prev.position));
    let dir_prev = norm3(sub3(prev.target, prev.position), [0.0, 0.0, 1.0]);
    let dir_next = norm3(sub3(next.target, next.position), [0.0, 0.0, 1.0]);
    let d_angle = dot3(dir_prev, dir_next).clamp(-1.0, 1.0).acos();
    let d_fov_rad = (next.fov_deg - prev.fov_deg).abs().to_radians();
    (dp * dp + (d_angle * ref_dist * 0.55).powi(2) + (d_fov_rad * ref_dist * 0.45).powi(2)).sqrt()
}

fn map_loop_fraction(mode: PathLoopMode, u: f32, ease_endpoints: bool) -> f32 {
    let t = u.clamp(0.0, 1.0);
    match mode {
        PathLoopMode::PingPong => 0.5 - 0.5 * (t * PI * 2.0).cos(),
        PathLoopMode::OneWay => smootherstep(t),
        PathLoopMode::Closed => {
            if ease_endpoints {
                smootherstep(t)
            } else {
                t
            }
        }
    }
}

/// Unified camera motion sampler handling presets, custom C2 splines, additive holds, and overlay fade.
pub struct CameraMotionSampler {
    motion: CameraMotionData,
    home: CameraPose,
    pub timeline: MotionTimeline,
    effective_mode: PathLoopMode,
    use_custom: bool,
    spline: Option<ArcLengthSpline>,
}

impl CameraMotionSampler {
    pub fn new(motion: CameraMotionData, home: CameraPose, motion_duration_s: f32) -> Self {
        let timeline = resolve_motion_timeline(motion_duration_s, &motion);
        let use_custom = motion.mode == "custom_path" && !motion.keyframes.is_empty();
        let raw_mode = PathLoopMode::from_id(&motion.loop_mode);
        let effective_mode = if raw_mode == PathLoopMode::Closed && motion.keyframes.len() < 3 {
            PathLoopMode::PingPong
        } else {
            raw_mode
        };
        let spline = (use_custom && motion.keyframes.len() >= 2).then(|| {
            ArcLengthSpline::build(
                &motion.keyframes,
                effective_mode == PathLoopMode::Closed,
                motion.smoothness,
            )
        });
        Self {
            motion,
            home,
            timeline,
            effective_mode,
            use_custom,
            spline,
        }
    }

    pub fn evaluate_at_u(&self, u: f32) -> CameraPose {
        let has_holds = self.timeline.start_hold_s > 0.0 || self.timeline.end_hold_s > 0.0;
        if self.use_custom {
            if self.motion.keyframes.len() == 1 {
                let k = &self.motion.keyframes[0];
                return CameraPose {
                    position: k.position,
                    target: k.target,
                    fov_deg: k.fov.clamp(5.0, 140.0),
                };
            }
            let s = map_loop_fraction(self.effective_mode, u, has_holds);
            return self
                .spline
                .as_ref()
                .and_then(|sp| sp.evaluate_fraction(s))
                .unwrap_or(self.home);
        }
        evaluate_preset_pose(
            &self.home,
            CameraPreset::from_id(&self.motion.preset),
            self.motion.intensity,
            self.effective_mode,
            has_holds,
            u,
        )
    }

    pub fn is_one_way(&self) -> bool {
        self.effective_mode == PathLoopMode::OneWay
    }

    pub fn sample_frame_time_sec(&self, frame_idx: u32, total_frames: u32, fps: u32) -> f32 {
        if self.is_one_way() {
            let denom = total_frames.saturating_sub(1).max(1) as f32;
            (frame_idx as f32 / denom) * self.timeline.total_duration_s
        } else {
            frame_idx as f32 / fps.max(1) as f32
        }
    }

    pub fn evaluate_at_time(&self, t_sec: f32) -> CameraPose {
        self.evaluate_at_u(remap_hold_time_to_camera_u(t_sec, &self.timeline))
    }

    pub fn overlay_opacity_at_time(&self, t_sec: f32) -> f32 {
        evaluate_overlay_opacity(t_sec, &self.timeline, &self.motion)
    }
}

/// Sample polyline positions along the active camera motion path for 3D preview overlay.
pub fn sample_camera_path_positions(
    motion: &CameraMotionData,
    home: &CameraPose,
    sample_count: usize,
) -> Vec<[f32; 3]> {
    let count = sample_count.max(2);
    if motion.mode == "custom_path" && motion.keyframes.len() >= 2 {
        let closed = PathLoopMode::from_id(&motion.loop_mode) == PathLoopMode::Closed
            && motion.keyframes.len() >= 3;
        let spline = ArcLengthSpline::build(&motion.keyframes, closed, motion.smoothness);
        return (0..=count)
            .filter_map(|i| {
                spline
                    .evaluate_fraction(i as f32 / count as f32)
                    .map(|p| p.position)
            })
            .collect();
    }
    let sampler = CameraMotionSampler::new(motion.clone(), *home, 6.0);
    (0..=count)
        .map(|i| sampler.evaluate_at_u(i as f32 / count as f32).position)
        .collect()
}
