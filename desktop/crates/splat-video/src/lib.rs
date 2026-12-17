//! Orbit camera sampling and platform-native H.264 `.mp4` encoder for Splat Studio.

#[cfg(target_os = "macos")]
mod avf_writer;
#[cfg(target_os = "windows")]
pub mod mf_writer;
pub mod orbit;

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use splat_core::PackedScene;
use splat_render::{max_tilt_angle, CameraState, SplatRenderer};
use thiserror::Error;

#[cfg(target_os = "windows")]
pub use mf_writer::map_mf_hresult;
pub use orbit::{export_video_size, loop_orbit_angles};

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
        let mut writer = PlatformH264Writer::new(&tmp_path, width, height, cfg)?;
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
        let mut writer = PlatformH264Writer::new(&tmp_path, width, height, cfg)?;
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
}
