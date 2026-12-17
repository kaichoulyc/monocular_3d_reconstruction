//! Orbit camera sampling and Windows Media Foundation H.264 encoder for Splat Studio.

pub mod mf_writer;
pub mod orbit;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use splat_core::PackedScene;
use splat_render::{max_tilt_angle, CameraState, SplatRenderer};
use thiserror::Error;

pub use mf_writer::{encode_rgba_frames_to_mp4, map_mf_hresult};
pub use orbit::{export_video_size, loop_orbit_angles};

use mf_writer::{temp_mp4_path, MfH264Writer, TempFileGuard};
use orbit::total_frame_count;

/// Configuration for looping orbit H.264 `.mp4` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoConfig {
    pub duration_ms: u32,
    pub fps: u32,
    pub max_edge: u32,
    pub bitrate: u32,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            duration_ms: 4000,
            fps: 30,
            max_edge: 1280,
            bitrate: 8_000_000,
        }
    }
}

/// Errors produced during video configuration, rendering, or Media Foundation encoding.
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

/// Render a looping elliptical orbit of `scene` via `renderer` and encode it to H.264 `.mp4` at `out_path`.
#[allow(clippy::too_many_arguments)]
pub fn export_loop_mp4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &SplatRenderer,
    scene: &PackedScene,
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
    let active_renderer = if renderer.splat_count() == 0 && scene.splat_count > 0 {
        let mut tmp = SplatRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
        tmp.upload_scene(device, queue, scene);
        fallback_renderer = tmp;
        &fallback_renderer
    } else {
        renderer
    };

    let tmp_path = temp_mp4_path(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut writer = MfH264Writer::new(&tmp_path, width, height, cfg)?;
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
