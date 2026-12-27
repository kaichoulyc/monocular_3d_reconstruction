//! Path 2 MoGe-3 point-cloud transition camera sampling, aspect sizing, and MP4 export.

use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use splat_core::CANONICAL_STAGE_DEPTH_M;
use splat_render::{CameraPose, PointCloudPreset, SplatMorphFrameParams, SplatMorphRenderer};

use crate::camera_path::smootherstep;
use crate::orbit::resolve_export_dimensions;
use crate::{
    compute_target_bitrate, temp_mp4_path, TempFileGuard, UnifiedVideoWriter, VideoConfig,
    VideoError, VideoQuality,
};

const MAX_TRANSITION_ARC_DEG: f32 = 25.0;
const ARC_PITCH_RATIO: f32 = 0.15;

/// Output canvas aspect-ratio preset for Path 2 point-cloud MP4 exports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PointCloudAspectMode {
    #[default]
    MatchA,
    MatchB,
    Ratio16x9,
    Ratio9x16,
    Ratio4x3,
    Ratio1x1,
}

/// Export options for Path 2 point-cloud transition or single-cloud MP4 clips.
#[derive(Debug, Clone)]
pub struct PointCloudExportOptions {
    pub duration_s: f32,
    pub start_hold_s: f32,
    pub end_hold_s: f32,
    pub fps: u32,
    pub max_edge: u32,
    pub quality: VideoQuality,
    pub aspect_mode: PointCloudAspectMode,
    pub preset: PointCloudPreset,
}

impl Default for PointCloudExportOptions {
    fn default() -> Self {
        Self {
            duration_s: 4.0,
            start_hold_s: 0.0,
            end_hold_s: 0.0,
            fps: 30,
            max_edge: 1920,
            quality: VideoQuality::default(),
            aspect_mode: PointCloudAspectMode::MatchA,
            preset: PointCloudPreset::default(),
        }
    }
}

fn finite_clamp(val: f32, fallback: f32, min: f32, max: f32) -> f32 {
    let safe = if val.is_finite() { val } else { fallback };
    safe.clamp(min, max)
}

fn remap_hold_progress(t_sec: f32, start_hold_s: f32, transition_s: f32) -> f32 {
    if t_sec <= start_hold_s {
        0.0
    } else if t_sec >= start_hold_s + transition_s {
        1.0
    } else {
        (t_sec - start_hold_s) / transition_s
    }
}

/// Resolve even output dimensions for a point-cloud export using `mode` and `max_edge`.
pub fn resolve_point_cloud_export_dims(
    dims_a: (u32, u32),
    dims_b: Option<(u32, u32)>,
    mode: PointCloudAspectMode,
    max_edge: u32,
) -> (u32, u32) {
    let (base_w, base_h) = match mode {
        PointCloudAspectMode::MatchA => dims_a,
        PointCloudAspectMode::MatchB => dims_b.unwrap_or(dims_a),
        PointCloudAspectMode::Ratio16x9 => (16, 9),
        PointCloudAspectMode::Ratio9x16 => (9, 16),
        PointCloudAspectMode::Ratio4x3 => (4, 3),
        PointCloudAspectMode::Ratio1x1 => (1, 1),
    };
    resolve_export_dimensions(base_w, base_h, max_edge)
}

/// Evaluate the OpenCV camera pose for transition `progress` in `[0, 1]` with a bell-curved arc.
///
/// Guarantees exact Home framing (`[0, 0, 0]` looking at `[0, 0, CANONICAL_STAGE_DEPTH_M]`)
/// with exact `fov_a` at `progress == 0.0` and exact `fov_b` at `progress == 1.0`.
pub fn evaluate_transition_camera_pose(
    progress: f32,
    fov_a: f32,
    fov_b: f32,
    arc_deg: f32,
) -> CameraPose {
    let p = finite_clamp(progress, 0.0, 0.0, 1.0);
    let fa = finite_clamp(fov_a, 45.0, 5.0, 140.0);
    let fb = finite_clamp(fov_b, fa, 5.0, 140.0);
    let arc = finite_clamp(arc_deg, 0.0, 0.0, MAX_TRANSITION_ARC_DEG);

    let fov_deg = fa + (fb - fa) * smootherstep(p);
    let bell = if p <= 0.0 || p >= 1.0 {
        0.0
    } else {
        (p * PI).sin().max(0.0)
    };
    let d = CANONICAL_STAGE_DEPTH_M;
    let position = if bell <= 0.0 || arc <= 0.0 {
        [0.0, 0.0, 0.0]
    } else {
        let yaw = arc.to_radians() * bell;
        let pitch = (arc * ARC_PITCH_RATIO).to_radians() * bell;
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        [d * cp * sy, -d * sp, d * (1.0 - cp * cy)]
    };

    CameraPose {
        position,
        target: [0.0, 0.0, d],
        fov_deg,
    }
}

/// Render and encode a Path 2 point-cloud transition (or single-cloud clip) to H.264 `.mp4`.
#[allow(clippy::too_many_arguments)]
pub fn export_point_cloud_mp4(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatMorphRenderer,
    dims_a: (u32, u32),
    dims_b: Option<(u32, u32)>,
    fov_a: f32,
    fov_b: f32,
    out_path: &Path,
    opts: &PointCloudExportOptions,
    on_frame: &(dyn Fn(u32, u32) + Sync),
    cancel: &AtomicBool,
) -> Result<(), VideoError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(VideoError::Cancelled);
    }

    let (width, height) =
        resolve_point_cloud_export_dims(dims_a, dims_b, opts.aspect_mode, opts.max_edge);
    let start_hold_s = finite_clamp(opts.start_hold_s, 0.0, 0.0, 10.0);
    let end_hold_s = finite_clamp(opts.end_hold_s, 0.0, 0.0, 10.0);
    let transition_s = finite_clamp(opts.duration_s, 4.0, 0.5, 60.0);
    let total_s = start_hold_s + transition_s + end_hold_s;
    let fps = opts.fps.max(1);
    let total_frames = ((total_s * fps as f32).round() as u32).max(2);
    let effective_fov_b = if dims_b.is_some() { fov_b } else { fov_a };

    let cfg = VideoConfig {
        duration_ms: (total_s * 1000.0).round().max(1.0) as u32,
        fps,
        max_edge: opts.max_edge,
        bitrate: compute_target_bitrate(width, height, fps, opts.quality),
        quality: opts.quality,
    };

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
            let t_sec = (frame_idx as f32 / (total_frames - 1) as f32) * total_s;
            let progress = remap_hold_progress(t_sec, start_hold_s, transition_s);
            let pose = evaluate_transition_camera_pose(
                progress,
                fov_a,
                effective_fov_b,
                opts.preset.camera_arc_deg,
            );
            let frame = SplatMorphFrameParams {
                progress,
                time_s: t_sec,
                loop_duration_s: total_s.max(0.5),
                endpoint_lock_override: None,
                bookend_intensity: 1.0,
            };
            let rgba = renderer
                .render_offscreen_rgba(device, queue, &pose, (width, height), &opts.preset, &frame)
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
    use splat_core::CANONICAL_STAGE_DEPTH_M;

    #[test]
    fn test_transition_camera_pose_locks_exact_home_at_endpoints_and_arcs_at_midpoint() {
        let p0 = evaluate_transition_camera_pose(0.0, 42.0, 58.0, 8.0);
        assert_eq!(p0.position, [0.0, 0.0, 0.0]);
        assert_eq!(p0.target, [0.0, 0.0, CANONICAL_STAGE_DEPTH_M]);
        assert!((p0.fov_deg - 42.0).abs() < 1e-6);

        let p1 = evaluate_transition_camera_pose(1.0, 42.0, 58.0, 8.0);
        assert_eq!(p1.position, [0.0, 0.0, 0.0]);
        assert_eq!(p1.target, [0.0, 0.0, CANONICAL_STAGE_DEPTH_M]);
        assert!((p1.fov_deg - 58.0).abs() < 1e-6);

        let p_mid = evaluate_transition_camera_pose(0.5, 42.0, 58.0, 8.0);
        let disp =
            (p_mid.position[0].powi(2) + p_mid.position[1].powi(2) + p_mid.position[2].powi(2))
                .sqrt();
        assert!(disp > 0.2, "midpoint must arc off-axis, got {disp}");
        assert!((p_mid.fov_deg - 50.0).abs() < 1e-4);

        let p_locked = evaluate_transition_camera_pose(0.5, 42.0, 58.0, 0.0);
        assert_eq!(p_locked.position, [0.0, 0.0, 0.0]);
        assert_eq!(p_locked.target, [0.0, 0.0, CANONICAL_STAGE_DEPTH_M]);
    }

    #[test]
    fn test_resolve_point_cloud_export_dims_even_and_aspect_modes() {
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1280, 720),
                Some((720, 1280)),
                PointCloudAspectMode::MatchA,
                1920
            ),
            (1920, 1080)
        );
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1280, 720),
                Some((720, 1280)),
                PointCloudAspectMode::MatchB,
                1920
            ),
            (1080, 1920)
        );
        assert_eq!(
            resolve_point_cloud_export_dims((1280, 720), None, PointCloudAspectMode::MatchB, 1920),
            (1920, 1080)
        );
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1000, 1000),
                None,
                PointCloudAspectMode::Ratio16x9,
                1920
            ),
            (1920, 1080)
        );
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1000, 1000),
                None,
                PointCloudAspectMode::Ratio9x16,
                1920
            ),
            (1080, 1920)
        );
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1000, 1000),
                None,
                PointCloudAspectMode::Ratio4x3,
                1920
            ),
            (1920, 1440)
        );
        assert_eq!(
            resolve_point_cloud_export_dims(
                (1280, 720),
                None,
                PointCloudAspectMode::Ratio1x1,
                1081
            ),
            (1080, 1080)
        );
    }

    #[test]
    fn test_export_point_cloud_mp4_with_splat_morph_renderer_produces_valid_mp4() {
        use splat_core::{
            import_ply_bytes_to_spv1, normalize_spv1_for_morph, pair_spv1_scenes, PairingStrategy,
            SplatMorphTarget,
        };
        use splat_render::{create_headless_device, SplatMorphRenderer};

        let make_ply = |x: f32, r: f32, g: f32, b: f32| {
            let header = "ply\n\
                format binary_little_endian 1.0\n\
                element vertex 1\n\
                property float x\n\
                property float y\n\
                property float z\n\
                property float f_dc_0\n\
                property float f_dc_1\n\
                property float f_dc_2\n\
                property float opacity\n\
                property float scale_0\n\
                property float scale_1\n\
                property float scale_2\n\
                property float rot_0\n\
                property float rot_1\n\
                property float rot_2\n\
                property float rot_3\n\
                end_header\n";
            let mut bytes = Vec::from(header.as_bytes());
            let vals = [
                x, 0.0, 2.5, r, g, b, 2.5, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0,
            ];
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut spv = import_ply_bytes_to_spv1(&bytes, 64).expect("import ply");
            spv.apply_camera_metadata(Some(128), Some(96), Some(128.0), None);
            spv
        };

        let norm_a = normalize_spv1_for_morph(&make_ply(-0.2, 1.0, 0.2, 0.2)).expect("norm a");
        let norm_b = normalize_spv1_for_morph(&make_ply(0.2, 0.2, 0.6, 1.0)).expect("norm b");
        let paired = pair_spv1_scenes(
            &norm_a,
            &SplatMorphTarget::Scene(norm_b),
            PairingStrategy::SpatialGrid,
            64,
        )
        .expect("pair scenes");

        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = SplatMorphRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        renderer.upload_pair(&device, &queue, &paired);

        let out_dir =
            std::env::temp_dir().join(format!("splat_video_morph_export_{}", std::process::id()));
        let _ = fs::create_dir_all(&out_dir);
        let out_path = out_dir.join("morph_test.mp4");
        let _ = fs::remove_file(&out_path);

        let opts = PointCloudExportOptions {
            duration_s: 0.5,
            start_hold_s: 0.0,
            end_hold_s: 0.0,
            fps: 8,
            max_edge: 128,
            quality: VideoQuality::Standard,
            aspect_mode: PointCloudAspectMode::MatchA,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let frame_calls = std::sync::atomic::AtomicU32::new(0);
        export_point_cloud_mp4(
            &device,
            &queue,
            &mut renderer,
            (paired.width_a, paired.height_a),
            Some((paired.width_b, paired.height_b)),
            45.0,
            45.0,
            &out_path,
            &opts,
            &|_done, _total| {
                frame_calls.fetch_add(1, Ordering::Relaxed);
            },
            &cancel,
        )
        .expect("export_point_cloud_mp4 should succeed");

        let bytes = fs::read(&out_path).expect("read exported mp4");
        assert!(bytes.len() > 512, "mp4 too small: {} bytes", bytes.len());
        assert_eq!(&bytes[4..8], b"ftyp");
        assert_eq!(frame_calls.load(Ordering::Relaxed), 4);

        let _ = fs::remove_dir_all(&out_dir);
    }
}
