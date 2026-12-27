//! Orbit camera sampling and platform-native H.264 `.mp4` encoder for Splat Studio.

#[cfg(target_os = "macos")]
mod avf_writer;
pub mod camera_path;
pub mod ffmpeg_writer;
#[cfg(target_os = "windows")]
pub mod mf_writer;
pub mod orbit;
pub mod point_cloud_video;

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use splat_core::{RgbImage, Spv1Scene, CANONICAL_STAGE_DEPTH_M};
use splat_render::{
    cv_to_gltf_pos, gltf_to_cv_pos, max_tilt_angle, CameraMotionData, CameraPose, CameraState,
    HybridRenderer, PointCloudFrameParams, PointCloudPreset, PointCloudRenderer, SplatRenderer,
};

fn cv_to_gltf_pose(pose: CameraPose) -> CameraPose {
    CameraPose {
        position: cv_to_gltf_pos(pose.position),
        target: cv_to_gltf_pos(pose.target),
        fov_deg: pose.fov_deg,
    }
}

fn gltf_to_cv_pose(pose: CameraPose) -> CameraPose {
    CameraPose {
        position: gltf_to_cv_pos(pose.position),
        target: gltf_to_cv_pos(pose.target),
        fov_deg: pose.fov_deg,
    }
}
use thiserror::Error;

pub use camera_path::{
    evaluate_bookend_weights, evaluate_overlay_opacity, evaluate_preset_pose,
    remap_hold_time_to_camera_u, resolve_motion_timeline, sample_camera_path_positions,
    ArcLengthSpline, BookendWeights, CameraMotionSampler, CameraPreset, MotionTimeline,
    PathLoopMode,
};
#[cfg(target_os = "windows")]
pub use mf_writer::map_mf_hresult;
pub use orbit::{export_video_size, loop_orbit_angles, resolve_export_dimensions};
pub use point_cloud_video::{
    evaluate_transition_camera_pose, export_point_cloud_mp4, resolve_point_cloud_export_dims,
    PointCloudAspectMode, PointCloudExportOptions,
};

#[cfg(target_os = "macos")]
use avf_writer::AvfH264Writer as PlatformH264Writer;
#[cfg(target_os = "windows")]
use mf_writer::MfH264Writer as PlatformH264Writer;
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
use unsupported_writer::UnsupportedH264Writer as PlatformH264Writer;

use orbit::total_frame_count;

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
mod unsupported_writer {
    use std::path::Path;

    use crate::{VideoConfig, VideoError};

    pub(crate) struct UnsupportedH264Writer;

    impl UnsupportedH264Writer {
        pub(crate) fn new(
            _tmp_path: &Path,
            _width: u32,
            _height: u32,
            _cfg: &VideoConfig,
        ) -> Result<Self, VideoError> {
            Err(VideoError::Encode(
                "H.264 MP4 export is only supported on Windows and macOS".into(),
            ))
        }

        pub(crate) fn write_rgba_frame(&mut self, _rgba: &[u8]) -> Result<(), VideoError> {
            unreachable!("UnsupportedH264Writer cannot be constructed")
        }

        pub(crate) fn finish(self) -> Result<(), VideoError> {
            unreachable!("UnsupportedH264Writer cannot be constructed")
        }
    }
}

/// Encoding quality tier for H.264 `.mp4` exports (DaVinci-Resolve-safe 8-bit `yuv420p` High Profile).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VideoQuality {
    Standard,
    #[default]
    High,
    Master,
}

impl VideoQuality {
    /// Target `libx264` CRF value (`18` / `15` / `12`).
    pub fn crf(self) -> u8 {
        match self {
            Self::Standard => 18,
            Self::High => 15,
            Self::Master => 12,
        }
    }

    /// Target `libx264` speed preset (`"medium"` / `"medium"` / `"slow"`).
    pub fn x264_preset(self) -> &'static str {
        match self {
            Self::Standard => "medium",
            Self::High => "medium",
            Self::Master => "slow",
        }
    }

    /// Display label for UI controls and encoder badges.
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::High => "High",
            Self::Master => "Master",
        }
    }
}

/// Active H.264 encoder backend detected on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveVideoEncoder {
    FfmpegLibx264,
    Native,
}

/// Return whether exports will prefer FFmpeg `libx264` or the platform-native encoder.
pub fn active_video_encoder() -> ActiveVideoEncoder {
    if ffmpeg_writer::probe_default_ffmpeg().is_some() {
        ActiveVideoEncoder::FfmpegLibx264
    } else {
        ActiveVideoEncoder::Native
    }
}

/// Format a human-readable encoder badge matching `active_video_encoder()` and `quality`.
pub fn encoder_badge_label(quality: VideoQuality) -> String {
    match active_video_encoder() {
        ActiveVideoEncoder::FfmpegLibx264 => {
            format!(
                "H.264 · FFmpeg ({} · CRF {})",
                quality.label(),
                quality.crf()
            )
        }
        ActiveVideoEncoder::Native => {
            format!("H.264 · Native ({})", quality.label())
        }
    }
}

pub(crate) enum UnifiedVideoWriter {
    Ffmpeg(ffmpeg_writer::FfmpegH264Writer),
    Native(PlatformH264Writer),
}

impl UnifiedVideoWriter {
    pub(crate) fn new(
        tmp_path: &Path,
        width: u32,
        height: u32,
        cfg: &VideoConfig,
    ) -> Result<Self, VideoError> {
        Self::new_with_ffmpeg_override(tmp_path, width, height, cfg, None)
    }

    pub(crate) fn new_with_ffmpeg_override(
        tmp_path: &Path,
        width: u32,
        height: u32,
        cfg: &VideoConfig,
        ffmpeg_override: Option<&Path>,
    ) -> Result<Self, VideoError> {
        let ffmpeg_path = match ffmpeg_override {
            Some(path) => ffmpeg_writer::probe_ffmpeg_path(path),
            None => ffmpeg_writer::probe_default_ffmpeg(),
        };
        if let Some(path) = ffmpeg_path {
            match ffmpeg_writer::FfmpegH264Writer::new(&path, tmp_path, width, height, cfg) {
                Ok(writer) => return Ok(Self::Ffmpeg(writer)),
                Err(_) => {
                    let _ = fs::remove_file(tmp_path);
                }
            }
        }
        Ok(Self::Native(PlatformH264Writer::new(
            tmp_path, width, height, cfg,
        )?))
    }

    pub(crate) fn write_rgba_frame(&mut self, rgba: &[u8]) -> Result<(), VideoError> {
        match self {
            Self::Ffmpeg(w) => w.write_rgba_frame(rgba),
            Self::Native(w) => w.write_rgba_frame(rgba),
        }
    }

    pub(crate) fn finish(self) -> Result<(), VideoError> {
        match self {
            Self::Ffmpeg(w) => w.finish(),
            Self::Native(w) => w.finish(),
        }
    }
}

/// Configuration for looping orbit H.264 `.mp4` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoConfig {
    pub duration_ms: u32,
    pub fps: u32,
    pub max_edge: u32,
    pub bitrate: u32,
    pub quality: VideoQuality,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            duration_ms: 4000,
            fps: 30,
            max_edge: 1280,
            bitrate: compute_target_bitrate(1280, 720, 30, VideoQuality::High),
            quality: VideoQuality::default(),
        }
    }
}

/// Errors produced during video configuration, rendering, or encoding.
#[derive(Debug, Error)]
pub enum VideoError {
    #[error("Windows Media Feature Pack / H.264 encoder is missing: {0}")]
    MediaFeaturePackMissing(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("video encode error: {0}")]
    Encode(String),
    #[error("video export cancelled")]
    Cancelled,
}

pub(crate) fn temp_mp4_path(out_path: &Path) -> PathBuf {
    let stem = out_path
        .file_stem()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| OsStr::new("video"));
    let mut name = stem.to_os_string();
    name.push(".tmp.mp4");
    out_path.with_file_name(name)
}

pub(crate) struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    pub(crate) fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

pub(crate) fn validate_dimensions_and_config(
    width: u32,
    height: u32,
    cfg: &VideoConfig,
) -> Result<(), VideoError> {
    if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(VideoError::Encode(format!(
            "video dimensions must be even and >= 2, got {width}x{height}"
        )));
    }
    if cfg.fps == 0 || cfg.duration_ms == 0 || cfg.bitrate == 0 {
        return Err(VideoError::Encode(format!(
            "fps ({}), duration_ms ({}), and bitrate ({}) must be > 0",
            cfg.fps, cfg.duration_ms, cfg.bitrate
        )));
    }
    Ok(())
}

/// Encode pre-rendered top-down RGBA8 frames (`width x height`) to an H.264 `.mp4` file.
pub fn encode_rgba_frames_to_mp4(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    out_path: &Path,
    cfg: &VideoConfig,
) -> Result<(), VideoError> {
    if frames.is_empty() {
        return Err(VideoError::Encode("cannot encode zero frames".into()));
    }
    validate_dimensions_and_config(width, height, cfg)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let tmp_path = temp_mp4_path(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut writer = UnifiedVideoWriter::new(&tmp_path, width, height, cfg)?;
        for frame in frames {
            writer.write_rgba_frame(frame)?;
        }
        writer.finish()?;
    }

    fs::rename(&tmp_path, out_path)?;
    tmp_guard.disarm();
    Ok(())
}

/// Render a looping elliptical orbit of `scene` via `renderer` and encode it to H.264 `.mp4` at `out_path`.
#[allow(clippy::too_many_arguments)]
pub fn export_loop_mp4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &SplatRenderer,
    scene: &Spv1Scene,
    out_path: &Path,
    cfg: &VideoConfig,
    on_frame: &(dyn Fn(u32, u32) + Sync),
    cancel: &AtomicBool,
) -> Result<(), VideoError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(VideoError::Cancelled);
    }

    let (width, height) = export_video_size(scene.width, scene.height, cfg.max_edge);
    let total_frames = total_frame_count(cfg.duration_ms, cfg.fps);

    let fit = splat_render::fit_scale(scene.width, scene.height, width, height);
    let scaled_focal = if scene.focal.is_finite() && scene.focal > 0.0 {
        scene.focal * fit
    } else {
        scene.focal
    };
    let max_angle = max_tilt_angle(width, height, scaled_focal);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let fallback_renderer;
    let active_renderer = if renderer.splat_count() == 0 && scene.count > 0 {
        let mut tmp = SplatRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
        tmp.upload_spv1(device, queue, scene);
        fallback_renderer = tmp;
        &fallback_renderer
    } else {
        renderer
    };

    let tmp_path = temp_mp4_path(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut writer = UnifiedVideoWriter::new(&tmp_path, width, height, cfg)?;
        for frame_idx in 0..total_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err(VideoError::Cancelled);
            }

            let progress = frame_idx as f32 / total_frames as f32;
            let (yaw, pitch) = loop_orbit_angles(progress, max_angle, 0.5);
            let camera = CameraState {
                yaw,
                pitch,
                zoom: 1.0,
                pan: [0.0, 0.0],
            };
            let rgba = active_renderer
                .render_offscreen_rgba(device, queue, &camera, (width, height))
                .map_err(|e| VideoError::Encode(e.to_string()))?;

            if cancel.load(Ordering::Relaxed) {
                return Err(VideoError::Cancelled);
            }

            writer.write_rgba_frame(&rgba)?;
            on_frame(frame_idx + 1, total_frames);
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(VideoError::Cancelled);
        }
        writer.finish()?;
    }

    fs::rename(&tmp_path, out_path)?;
    tmp_guard.disarm();
    Ok(())
}

/// Maximum H.264 target bitrate (bps) for native high-quality DaVinci-ready fallback encoding.
pub const MAX_H264_BITRATE_BPS: u32 = 120_000_000;

/// Options for C2 camera-path and Hybrid 3D MP4 export (`1080p`/`1440p`/`4K`, `24`/`30`/`60 FPS`).
#[derive(Debug, Clone)]
pub struct ExportVideoOptions {
    pub duration_sec: u32,
    pub max_edge: u32,
    pub fps: u32,
    pub quality: VideoQuality,
    pub camera_motion: CameraMotionData,
    pub overlay_photo: Option<RgbImage>,
}

impl Default for ExportVideoOptions {
    fn default() -> Self {
        Self {
            duration_sec: 6,
            max_edge: 1920,
            fps: 30,
            quality: VideoQuality::default(),
            camera_motion: CameraMotionData::default(),
            overlay_photo: None,
        }
    }
}

pub(crate) fn compute_target_bitrate(
    width: u32,
    height: u32,
    fps: u32,
    quality: VideoQuality,
) -> u32 {
    let px = f64::from(width) * f64::from(height);
    let base = if px >= 3840.0 * 2000.0 {
        match quality {
            VideoQuality::Standard => 50_000_000.0,
            VideoQuality::High => 85_000_000.0,
            VideoQuality::Master => 120_000_000.0,
        }
    } else if px >= 2560.0 * 1400.0 {
        match quality {
            VideoQuality::Standard => 32_000_000.0,
            VideoQuality::High => 55_000_000.0,
            VideoQuality::Master => 85_000_000.0,
        }
    } else {
        match quality {
            VideoQuality::Standard => 20_000_000.0,
            VideoQuality::High => 35_000_000.0,
            VideoQuality::Master => 55_000_000.0,
        }
    };
    let fps_scale = (f64::from(fps.max(1)) / 30.0).clamp(0.75, 2.0);
    ((base * fps_scale).round() as u32).min(MAX_H264_BITRATE_BPS)
}

impl ExportVideoOptions {
    /// Compute an auto-scaled H.264 bitrate matching output resolution, FPS, and quality tier.
    pub fn target_bitrate(&self, width: u32, height: u32) -> u32 {
        compute_target_bitrate(width, height, self.fps, self.quality)
    }
}

/// Resize `photo` to vertical-FOV cover-fit `(width, height)` as RGBA8 using bilinear filtering.
pub fn fit_photo_overlay_rgba(photo: &RgbImage, width: u32, height: u32) -> Vec<u8> {
    let dw = width as usize;
    let dh = height as usize;
    let sw = photo.width as usize;
    let sh = photo.height as usize;
    let expected_src = sw
        .checked_mul(sh)
        .and_then(|px| px.checked_mul(3))
        .unwrap_or(usize::MAX);
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 || photo.data.len() < expected_src {
        return Vec::new();
    }
    let scale = dh as f64 / sh as f64;
    let scaled_w = sw as f64 * scale;
    let x_offset = (scaled_w - dw as f64) * 0.5;
    let max_sx = (sw - 1) as f64;
    let max_sy = (sh - 1) as f64;
    let mut out = vec![0u8; dw * dh * 4];
    for dy in 0..dh {
        let sy_f = ((dy as f64 + 0.5) / scale - 0.5).clamp(0.0, max_sy);
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sy_f - y0 as f64;
        let inv_wy = 1.0 - wy;
        for dx in 0..dw {
            let sx_raw = (dx as f64 + 0.5 + x_offset) / scale - 0.5;
            let dst = (dy * dw + dx) * 4;
            if sx_raw < -0.5 || sx_raw >= sw as f64 - 0.5 {
                out[dst + 3] = 0;
                continue;
            }
            let sx_f = sx_raw.clamp(0.0, max_sx);
            let x0 = sx_f.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = sx_f - x0 as f64;
            let inv_wx = 1.0 - wx;
            let w00 = inv_wx * inv_wy;
            let w10 = wx * inv_wy;
            let w01 = inv_wx * wy;
            let w11 = wx * wy;
            let p00 = (y0 * sw + x0) * 3;
            let p10 = (y0 * sw + x1) * 3;
            let p01 = (y1 * sw + x0) * 3;
            let p11 = (y1 * sw + x1) * 3;
            for c in 0..3 {
                let v = f64::from(photo.data[p00 + c]) * w00
                    + f64::from(photo.data[p10 + c]) * w10
                    + f64::from(photo.data[p01 + c]) * w01
                    + f64::from(photo.data[p11 + c]) * w11;
                out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
            out[dst + 3] = 255;
        }
    }
    out
}

/// Blend a vertical-FOV-aligned photo overlay onto an RGBA8 frame using `alpha` in `[0, 1]`.
pub fn composite_photo_overlay_rgba(frame_rgba: &mut [u8], photo_rgba: &[u8], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 1e-4 || photo_rgba.len() != frame_rgba.len() {
        return;
    }
    for (dst, src) in frame_rgba
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(photo_rgba.as_chunks::<4>().0)
    {
        if src[3] == 0 {
            continue;
        }
        let inv = 1.0 - a;
        dst[0] = (f32::from(dst[0]) * inv + f32::from(src[0]) * a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        dst[1] = (f32::from(dst[1]) * inv + f32::from(src[1]) * a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        dst[2] = (f32::from(dst[2]) * inv + f32::from(src[2]) * a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        dst[3] = 255;
    }
}

/// Export a 3D Splat scene along a C2 cubic B-spline or preset camera path with optional photo fade.
#[allow(clippy::too_many_arguments)]
pub fn export_camera_path_mp4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    scene_dims: (u32, u32),
    home_pose: CameraPose,
    out_path: &Path,
    opts: &ExportVideoOptions,
    on_frame: &(dyn Fn(u32, u32) + Sync),
    cancel: &AtomicBool,
) -> Result<(), VideoError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(VideoError::Cancelled);
    }
    let (width, height) = resolve_export_dimensions(scene_dims.0, scene_dims.1, opts.max_edge);
    let fps = opts.fps.max(1);
    let sampler = CameraMotionSampler::new(
        opts.camera_motion.clone(),
        cv_to_gltf_pose(home_pose),
        opts.duration_sec.max(1) as f32,
    );
    let total_frames = ((sampler.timeline.total_duration_s * fps as f32).round() as u32).max(1);
    let cfg = VideoConfig {
        duration_ms: (sampler.timeline.total_duration_s * 1000.0).round() as u32,
        fps,
        max_edge: opts.max_edge,
        bitrate: opts.target_bitrate(width, height),
        quality: opts.quality,
    };
    let overlay_rgba = opts
        .overlay_photo
        .as_ref()
        .map(|p| fit_photo_overlay_rgba(p, width, height));

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = temp_mp4_path(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut writer = UnifiedVideoWriter::new(&tmp_path, width, height, &cfg)?;
        for frame_idx in 0..total_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err(VideoError::Cancelled);
            }
            let t_sec = sampler.sample_frame_time_sec(frame_idx, total_frames, fps);
            let pose = gltf_to_cv_pose(sampler.evaluate_at_time(t_sec));
            let mut rgba = renderer
                .render_offscreen_pose_rgba(device, queue, &pose, (width, height))
                .map_err(|e| VideoError::Encode(e.to_string()))?;
            if let Some(ov) = &overlay_rgba {
                let alpha = sampler.overlay_opacity_at_time(t_sec);
                composite_photo_overlay_rgba(&mut rgba, ov, alpha);
            }
            writer.write_rgba_frame(&rgba)?;
            on_frame(frame_idx + 1, total_frames);
        }
        writer.finish()?;
    }

    fs::rename(&tmp_path, out_path)?;
    tmp_guard.disarm();
    Ok(())
}

/// Optional MoGe-3/MoGe-2 point-cloud renderer and style config for Path 1 Hybrid bookends.
pub struct HybridPointCloudBookend<'a> {
    pub renderer: &'a mut PointCloudRenderer,
    pub preset: &'a PointCloudPreset,
    pub continuous_leak: bool,
}

fn composite_bookend_layers_rgba(
    frame_rgba: &mut [u8],
    pc_rgba: Option<&[u8]>,
    photo_rgba: Option<&[u8]>,
    weights: BookendWeights,
) {
    let w_photo = weights.photo_alpha.clamp(0.0, 1.0);
    let w_pc = weights
        .point_cloud_alpha
        .clamp(0.0, (1.0 - w_photo).max(0.0));
    if w_photo <= 1e-4 && w_pc <= 1e-4 {
        return;
    }

    let valid_pc = pc_rgba.filter(|buf| buf.len() == frame_rgba.len());
    let valid_photo = photo_rgba.filter(|buf| buf.len() == frame_rgba.len());
    match (valid_pc, valid_photo) {
        (Some(pc), Some(photo)) if w_photo > 1e-4 && w_pc > 1e-4 => {
            let w_hybrid = (1.0 - w_photo - w_pc).max(0.0);
            for ((dst, pc_px), ph_px) in frame_rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(pc.as_chunks::<4>().0)
                .zip(photo.as_chunks::<4>().0)
            {
                if ph_px[3] == 0 {
                    let denom = w_pc + w_hybrid;
                    let pc_eff = if denom > 1e-4 { w_pc / denom } else { 1.0 };
                    let hy_eff = 1.0 - pc_eff;
                    for c in 0..3 {
                        dst[c] = (f32::from(dst[c]) * hy_eff + f32::from(pc_px[c]) * pc_eff)
                            .clamp(0.0, 255.0)
                            .round_ties_even() as u8;
                    }
                } else {
                    for c in 0..3 {
                        dst[c] = (f32::from(dst[c]) * w_hybrid
                            + f32::from(pc_px[c]) * w_pc
                            + f32::from(ph_px[c]) * w_photo)
                            .clamp(0.0, 255.0)
                            .round_ties_even() as u8;
                    }
                }
                dst[3] = 255;
            }
        }
        (Some(pc), _) if w_pc > 1e-4 => composite_photo_overlay_rgba(frame_rgba, pc, w_pc),
        (_, Some(photo)) if w_photo > 1e-4 => {
            composite_photo_overlay_rgba(frame_rgba, photo, w_photo);
        }
        _ => {}
    }
}

/// Export an animated Hybrid 3D scene (`.glb` + splats + FX) along a C2 camera path with optional
/// photo fade (delegates to [`export_hybrid_mp4_with_bookends`] with `bookend = None`).
#[allow(clippy::too_many_arguments)]
pub fn export_hybrid_mp4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    hybrid: &mut HybridRenderer,
    home_pose: CameraPose,
    out_path: &Path,
    opts: &ExportVideoOptions,
    on_frame: &(dyn Fn(u32, u32) + Sync),
    cancel: &AtomicBool,
) -> Result<(), VideoError> {
    export_hybrid_mp4_with_bookends(
        device, queue, hybrid, home_pose, out_path, opts, None, on_frame, cancel,
    )
}

/// Export an animated Hybrid 3D scene with optional Photo and MoGe-3/MoGe-2 Point-Cloud bookends.
///
/// When `bookend` is `Some`, the point-cloud camera FOV is overridden with `hybrid.default_fov_deg`
/// so projection matches `HybridRenderer` pixel-for-pixel on the cut frame, and non-returning paths
/// ease cleanly from/to exact Home across active `PointCloud` bookend fade windows.
#[allow(clippy::too_many_arguments)]
pub fn export_hybrid_mp4_with_bookends(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    hybrid: &mut HybridRenderer,
    home_pose: CameraPose,
    out_path: &Path,
    opts: &ExportVideoOptions,
    mut bookend: Option<HybridPointCloudBookend<'_>>,
    on_frame: &(dyn Fn(u32, u32) + Sync),
    cancel: &AtomicBool,
) -> Result<(), VideoError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(VideoError::Cancelled);
    }
    let (width, height) =
        resolve_export_dimensions(hybrid.image_hw[1], hybrid.image_hw[0], opts.max_edge);
    let fps = opts.fps.max(1);
    let sampler = CameraMotionSampler::new(
        opts.camera_motion.clone(),
        cv_to_gltf_pose(home_pose),
        opts.duration_sec.max(1) as f32,
    );
    let total_frames = ((sampler.timeline.total_duration_s * fps as f32).round() as u32).max(1);
    let cfg = VideoConfig {
        duration_ms: (sampler.timeline.total_duration_s * 1000.0).round() as u32,
        fps,
        max_edge: opts.max_edge,
        bitrate: opts.target_bitrate(width, height),
        quality: opts.quality,
    };
    let overlay_rgba = opts
        .overlay_photo
        .as_ref()
        .map(|p| fit_photo_overlay_rgba(p, width, height));
    let hybrid_fov = if hybrid.default_fov_deg.is_finite() {
        hybrid.default_fov_deg.clamp(5.0, 140.0)
    } else {
        home_pose.fov_deg.clamp(5.0, 140.0)
    };
    let pc_home_pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, CANONICAL_STAGE_DEPTH_M],
        fov_deg: hybrid_fov,
    };
    let use_bookends = bookend.is_some();
    let saved_loop = hybrid.effects.loop_duration_s;
    let saved_time = hybrid.anim_time_s;
    hybrid.effects.loop_duration_s = sampler.timeline.total_duration_s.max(0.5);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = temp_mp4_path(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let result = (|| -> Result<(), VideoError> {
        let mut writer = UnifiedVideoWriter::new(&tmp_path, width, height, &cfg)?;
        for frame_idx in 0..total_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err(VideoError::Cancelled);
            }
            let t_sec = sampler.sample_frame_time_sec(frame_idx, total_frames, fps);
            hybrid.anim_time_s = t_sec;
            let pose = gltf_to_cv_pose(if use_bookends {
                sampler.evaluate_at_time_with_home_return(t_sec)
            } else {
                sampler.evaluate_at_time(t_sec)
            });
            let mut rgba = hybrid
                .render_offscreen_rgba(device, queue, &pose, (width, height))
                .map_err(|e| VideoError::Encode(e.to_string()))?;

            if use_bookends {
                let weights =
                    evaluate_bookend_weights(t_sec, &sampler.timeline, &opts.camera_motion);
                let pc_rgba = if weights.point_cloud_alpha > 1e-4 {
                    if let Some(bk) = bookend.as_mut() {
                        let pc_frame = PointCloudFrameParams {
                            progress: 0.0,
                            time_s: t_sec,
                            loop_duration_s: sampler.timeline.total_duration_s.max(0.5),
                            endpoint_lock_override: Some(!bk.continuous_leak),
                        };
                        Some(
                            bk.renderer
                                .render_offscreen_rgba(
                                    device,
                                    queue,
                                    &pc_home_pose,
                                    (width, height),
                                    bk.preset,
                                    &pc_frame,
                                )
                                .map_err(|e| VideoError::Encode(e.to_string()))?,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                composite_bookend_layers_rgba(
                    &mut rgba,
                    pc_rgba.as_deref(),
                    overlay_rgba.as_deref(),
                    weights,
                );
            } else if let Some(ov) = &overlay_rgba {
                let alpha = sampler.overlay_opacity_at_time(t_sec);
                composite_photo_overlay_rgba(&mut rgba, ov, alpha);
            }

            if cancel.load(Ordering::Relaxed) {
                return Err(VideoError::Cancelled);
            }
            writer.write_rgba_frame(&rgba)?;
            on_frame(frame_idx + 1, total_frames);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(VideoError::Cancelled);
        }
        writer.finish()?;
        Ok(())
    })();

    hybrid.effects.loop_duration_s = saved_loop;
    hybrid.anim_time_s = saved_time;
    result?;

    fs::rename(&tmp_path, out_path)?;
    tmp_guard.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_temp_mp4_path_uses_tmp_mp4_suffix() {
        assert_eq!(
            temp_mp4_path(Path::new("orbit.mp4")),
            PathBuf::from("orbit.tmp.mp4")
        );
        assert_eq!(
            temp_mp4_path(Path::new("/tmp/out/my.clip.mp4")),
            PathBuf::from("/tmp/out/my.clip.tmp.mp4")
        );
        assert_eq!(
            temp_mp4_path(Path::new("/tmp/out/noext")),
            PathBuf::from("/tmp/out/noext.tmp.mp4")
        );
    }

    #[test]
    fn test_composite_bookend_layers_avoids_hybrid_bleed_mid_photo_to_cloud() {
        let mut frame = vec![255, 0, 0, 255, 255, 0, 0, 255]; // red Hybrid base
        let pc = vec![0, 200, 0, 255, 0, 200, 0, 255]; // green point cloud
        let photo = vec![0, 0, 200, 255, 0, 0, 0, 0]; // blue photo + transparent margin
        composite_bookend_layers_rgba(
            &mut frame,
            Some(&pc),
            Some(&photo),
            BookendWeights {
                photo_alpha: 0.5,
                point_cloud_alpha: 0.5,
            },
        );
        // Pixel 0: 50% green PC + 50% blue photo, 0% red Hybrid bleed.
        assert_eq!(&frame[0..4], &[0, 100, 100, 255]);
        // Pixel 1 (outside photo): renormalized to 100% green PC, 0% red Hybrid bleed.
        assert_eq!(&frame[4..8], &[0, 200, 0, 255]);
    }

    #[test]
    fn test_compute_target_bitrate_scales_with_quality_and_resolution() {
        assert_eq!(
            compute_target_bitrate(1920, 1080, 30, VideoQuality::Standard),
            20_000_000
        );
        assert_eq!(
            compute_target_bitrate(1920, 1080, 30, VideoQuality::High),
            35_000_000
        );
        assert_eq!(
            compute_target_bitrate(1920, 1080, 30, VideoQuality::Master),
            55_000_000
        );
        assert_eq!(
            compute_target_bitrate(3840, 2160, 30, VideoQuality::Master),
            120_000_000
        );
        assert_eq!(MAX_H264_BITRATE_BPS, 120_000_000);
        assert_eq!(
            compute_target_bitrate(3840, 2160, 60, VideoQuality::Master),
            120_000_000
        );
    }
}
