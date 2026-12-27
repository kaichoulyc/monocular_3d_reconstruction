use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use splat_core::Spv1Scene;
use splat_render::{create_headless_device, SplatRenderer};

fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn make_test_spv1(
    means: &[[f32; 3]],
    scales: &[[f32; 3]],
    quats: &[[f32; 4]],
    colors_lin: &[[f32; 3]],
    opacities: &[f32],
    cam: (u32, u32, f32),
) -> Spv1Scene {
    let (width, height, focal) = cam;
    let sx = f64::from(width.max(1)) / (2.0 * f64::from(focal.max(1.0)));
    let sy = f64::from(height.max(1)) / (2.0 * f64::from(focal.max(1.0)));
    let sh_c0 = (1.0_f64 / (4.0 * std::f64::consts::PI)).sqrt() as f32;
    let count = means.len();
    let header = format!(
        "ply\n\
         format binary_little_endian 1.0\n\
         element vertex {count}\n\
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
         end_header\n"
    );
    let mut bytes = Vec::with_capacity(header.len() + count * 14 * 4);
    bytes.extend_from_slice(header.as_bytes());
    for i in 0..count {
        let p = means[i];
        let s = scales[i];
        let q = quats[i];
        let c = colors_lin[i];
        let a = opacities[i].clamp(1e-5, 1.0 - 1e-4);
        let vals = [
            (f64::from(p[0]) * sx) as f32,
            (f64::from(p[1]) * sy) as f32,
            p[2],
            (linear_to_srgb_f32(c[0]) - 0.5) / sh_c0,
            (linear_to_srgb_f32(c[1]) - 0.5) / sh_c0,
            (linear_to_srgb_f32(c[2]) - 0.5) / sh_c0,
            (a / (1.0 - a)).ln(),
            (f64::from(s[0].max(1e-6)) * sx).ln() as f32,
            (f64::from(s[1].max(1e-6)) * sy).ln() as f32,
            s[2].max(1e-6).ln(),
            q[0],
            q[1],
            q[2],
            q[3],
        ];
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut spv = splat_core::import_ply_bytes_to_spv1(&bytes, 1024).expect("import test 3dgs ply");
    spv.apply_camera_metadata(Some(width), Some(height), Some(focal), None);
    spv.center_depth = splat_core::center_depth_metric(&spv.pos_alpha, spv.count, 1.0);
    spv
}
#[cfg(target_os = "windows")]
use splat_video::map_mf_hresult;
use splat_video::{
    encode_rgba_frames_to_mp4, export_loop_mp4, export_video_size, loop_orbit_angles, VideoConfig,
    VideoError,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "splat_video_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn synthetic_quadrant_frame(width: u32, height: u32, frame_idx: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (width * height * 4) as usize];
    let shift = (frame_idx * 4) % 16;
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            let (r, g, b) = if x < width / 2 && y < height / 2 {
                (240 - shift as u8, 16, 16)
            } else if x >= width / 2 && y >= height / 2 {
                (16, 16, 240 - shift as u8)
            } else {
                (24, 28, 36)
            };
            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = 255;
        }
    }
    buf
}

#[test]
fn test_odd_and_oversized_dimensions_round_to_even_max_1280() {
    assert_eq!(export_video_size(2561, 1441, 1280), (1280, 720));
    assert_eq!(export_video_size(1, 1, 1280), (2, 2));
    assert_eq!(export_video_size(801, 603, 1280), (802, 604));
    assert_eq!(export_video_size(4000, 3000, 1280), (1280, 960));

    let portrait = export_video_size(1501, 3001, 1280);
    assert_eq!(portrait.1, 1280);
    assert!(portrait.0.is_multiple_of(2));
    assert!((portrait.0 as f64 / portrait.1 as f64 - 1501.0 / 3001.0).abs() < 0.01);
}

#[test]
fn test_loop_orbit_angles_parity() {
    let (y0, p0) = loop_orbit_angles(0.0, 0.1, 0.5);
    let (y1, p1) = loop_orbit_angles(1.0, 0.1, 0.5);
    assert!((y0 - y1).abs() < 1e-6 && (p0 - p1).abs() < 1e-6);
    assert!(y0.abs() < 1e-6 && (p0 + 0.045).abs() < 1e-6);

    let max_angle = std::f32::consts::PI / 20.0;
    let mut max_abs_yaw = 0.0_f32;
    let mut max_abs_pitch = 0.0_f32;
    for i in 0..64 {
        let (yaw, pitch) = loop_orbit_angles(i as f32 / 64.0, max_angle, 0.5);
        assert!(yaw.hypot(pitch) <= max_angle + 1e-6);
        max_abs_yaw = max_abs_yaw.max(yaw.abs());
        max_abs_pitch = max_abs_pitch.max(pitch.abs());
    }
    assert!(max_abs_yaw > 0.1);
    assert!(max_abs_pitch > 0.05);
}

#[test]
fn test_mf_encodes_valid_ftyp_mp4_from_synthetic_frames() {
    let tmp = TempDir::new("synthetic_mp4");
    let out_path = tmp.path().join("orbit.mp4");
    let tmp_file = tmp.path().join("orbit.tmp.mp4");

    let frames: Vec<Vec<u8>> = (0..6)
        .map(|i| synthetic_quadrant_frame(64, 64, i))
        .collect();
    let cfg = VideoConfig {
        duration_ms: 200,
        fps: 30,
        max_edge: 1280,
        bitrate: 1_000_000,
        quality: splat_video::VideoQuality::High,
    };

    match encode_rgba_frames_to_mp4(&frames, 64, 64, &out_path, &cfg) {
        Ok(()) => {
            let bytes = fs::read(&out_path).expect("encoded mp4 should exist");
            assert!(
                bytes.len() > 512,
                "expected >512 bytes, got {}",
                bytes.len()
            );
            assert_eq!(&bytes[4..8], b"ftyp", "expected MP4 ftyp header");
            assert!(
                bytes.windows(4).any(|w| w == b"moov"),
                "expected MP4 moov atom"
            );
            assert!(!tmp_file.exists(), ".tmp.mp4 must be cleaned up");
        }
        Err(VideoError::MediaFeaturePackMissing(_)) => {}
        Err(other) => panic!("unexpected encode error: {other}"),
    }
}

#[cfg(target_os = "windows")]
#[test]
fn test_mf_missing_codec_maps_to_media_feature_pack_error() {
    const MF_E_TOPO_CODEC_NOT_FOUND_RAW: i32 = 0xC00D5212_u32 as i32;
    const REGDB_E_CLASSNOTREG_RAW: i32 = 0x80040154_u32 as i32;
    const MF_E_NO_MORE_TYPES_RAW: i32 = 0xC00D36B9_u32 as i32;
    const E_FAIL_RAW: i32 = 0x80004005_u32 as i32;

    assert!(matches!(
        map_mf_hresult(MF_E_TOPO_CODEC_NOT_FOUND_RAW, "SetInputMediaType"),
        VideoError::MediaFeaturePackMissing(_)
    ));
    assert!(matches!(
        map_mf_hresult(REGDB_E_CLASSNOTREG_RAW, "MFCreateSinkWriterFromURL"),
        VideoError::MediaFeaturePackMissing(_)
    ));
    assert!(matches!(
        map_mf_hresult(MF_E_NO_MORE_TYPES_RAW, "AddStream"),
        VideoError::MediaFeaturePackMissing(_)
    ));
    assert!(matches!(
        map_mf_hresult(E_FAIL_RAW, "WriteSample"),
        VideoError::Encode(_)
    ));
}

#[test]
fn test_export_loop_mp4_with_renderer_and_cancel_cleanup() {
    let (device, queue) = create_headless_device().expect("wgpu device");
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    let scene = make_test_spv1(
        &[[0.0, 0.0, 2.0]],
        &[[0.25, 0.25, 0.05]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[1.0, 0.1, 0.1]],
        &[0.99],
        (129, 97, 128.0),
    );
    renderer.upload_spv1(&device, &queue, &scene);

    let tmp = TempDir::new("export_loop");
    let cancel_path = tmp.path().join("cancelled.mp4");
    let cancel_tmp = tmp.path().join("cancelled.tmp.mp4");
    let cancel_flag = AtomicBool::new(false);
    let cancel_res = export_loop_mp4(
        &device,
        &queue,
        &renderer,
        &scene,
        &cancel_path,
        &VideoConfig {
            duration_ms: 200,
            fps: 15,
            max_edge: 128,
            bitrate: 1_000_000,
            quality: splat_video::VideoQuality::High,
        },
        &|done, _total| {
            if done >= 1 {
                cancel_flag.store(true, Ordering::Relaxed);
            }
        },
        &cancel_flag,
    );
    match cancel_res {
        Err(VideoError::Cancelled) | Err(VideoError::MediaFeaturePackMissing(_)) => {
            assert!(!cancel_path.exists(), "cancelled output must not exist");
            assert!(!cancel_tmp.exists(), "cancelled .tmp.mp4 must be deleted");
        }
        other => panic!("expected Cancelled or MediaFeaturePackMissing, got {other:?}"),
    }

    let ok_path = tmp.path().join("loop.mp4");
    let ok_tmp = tmp.path().join("loop.tmp.mp4");
    let progress = Mutex::new(Vec::new());
    let no_cancel = AtomicBool::new(false);
    let ok_res = export_loop_mp4(
        &device,
        &queue,
        &renderer,
        &scene,
        &ok_path,
        &VideoConfig {
            duration_ms: 200,
            fps: 15,
            max_edge: 128,
            bitrate: 1_000_000,
            quality: splat_video::VideoQuality::High,
        },
        &|done, total| {
            progress.lock().expect("lock").push((done, total));
        },
        &no_cancel,
    );
    match ok_res {
        Ok(()) => {
            let bytes = fs::read(&ok_path).expect("loop mp4 should exist");
            assert!(bytes.len() > 512);
            assert_eq!(&bytes[4..8], b"ftyp");
            assert!(
                bytes.windows(4).any(|w| w == b"moov"),
                "expected MP4 moov atom"
            );
            assert!(!ok_tmp.exists(), ".tmp.mp4 must be renamed away");
            assert_eq!(
                *progress.lock().expect("lock"),
                vec![(1, 3), (2, 3), (3, 3)]
            );
        }
        Err(VideoError::MediaFeaturePackMissing(_)) => {}
        Err(other) => panic!("unexpected export_loop_mp4 error: {other}"),
    }
}

#[test]
fn test_c2_bspline_holds_and_photo_overlay_crossfade() {
    use splat_render::{CameraKeyframeData, CameraMotionData, OverlayTransitionData};
    use splat_video::{
        composite_photo_overlay_rgba, evaluate_overlay_opacity, fit_photo_overlay_rgba,
        remap_hold_time_to_camera_u, resolve_motion_timeline, ArcLengthSpline,
    };

    let kfs = vec![
        CameraKeyframeData {
            id: "k1".into(),
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 10.0],
            fov: 45.0,
        },
        CameraKeyframeData {
            id: "k2".into(),
            position: [2.0, 0.0, 1.0],
            target: [0.0, 0.0, 10.0],
            fov: 40.0,
        },
        CameraKeyframeData {
            id: "k3".into(),
            position: [0.0, 1.0, 3.0],
            target: [0.0, 0.0, 10.0],
            fov: 50.0,
        },
        CameraKeyframeData {
            id: "k4".into(),
            position: [-2.0, 0.0, 1.0],
            target: [0.0, 0.0, 10.0],
            fov: 45.0,
        },
    ];

    // Closed periodic C2 spline pins start/end seam exactly to keyframe #1.
    let closed = ArcLengthSpline::build(&kfs, true, 0.5);
    let p0 = closed.evaluate_fraction(0.0).unwrap();
    let p1 = closed.evaluate_fraction(1.0).unwrap();
    assert!((p0.position[0] - kfs[0].position[0]).abs() < 1e-4);
    assert!((p1.position[0] - kfs[0].position[0]).abs() < 1e-4);
    let p_near_start = closed.evaluate_fraction(0.001).unwrap();
    let p_near_end = closed.evaluate_fraction(0.999).unwrap();
    let seam_jump = ((p_near_start.position[0] - p_near_end.position[0]).powi(2)
        + (p_near_start.position[1] - p_near_end.position[1]).powi(2)
        + (p_near_start.position[2] - p_near_end.position[2]).powi(2))
    .sqrt();
    assert!(
        seam_jump < 0.08,
        "closed seam should be smooth: {seam_jump}"
    );

    // Additive holds: Total = Start Hold + Motion + End Hold.
    let motion = CameraMotionData {
        mode: "custom_path".into(),
        start_hold_s: 1.5,
        end_hold_s: 2.0,
        overlay_transition: OverlayTransitionData {
            enabled: true,
            intro_s: 1.0,
            outro_enabled: true,
            outro_s: 1.0,
            ..Default::default()
        },
        keyframes: kfs,
        ..Default::default()
    };
    let tl = resolve_motion_timeline(6.0, &motion);
    assert!((tl.total_duration_s - 9.5).abs() < 1e-5);
    assert_eq!(remap_hold_time_to_camera_u(0.5, &tl), 0.0);
    assert!((remap_hold_time_to_camera_u(4.5, &tl) - 0.5).abs() < 1e-5);
    assert_eq!(remap_hold_time_to_camera_u(9.0, &tl), 1.0);

    // Overlay fade starts at 1.0, clears to 0.0 mid-shot, returns to 1.0 at outro end.
    assert!((evaluate_overlay_opacity(0.0, &tl, &motion) - 1.0).abs() < 1e-5);
    assert_eq!(evaluate_overlay_opacity(4.5, &tl, &motion), 0.0);
    assert!((evaluate_overlay_opacity(9.5, &tl, &motion) - 1.0).abs() < 1e-5);

    let photo = splat_core::RgbImage {
        width: 8,
        height: 8,
        data: vec![200u8; 8 * 8 * 3],
    };
    let fitted = fit_photo_overlay_rgba(&photo, 16, 8);
    let mut frame = vec![0u8; 16 * 8 * 4];
    composite_photo_overlay_rgba(&mut frame, &fitted, 0.5);
    // Center pixel receives 50% overlay; far side letterbox stays untouched.
    assert_eq!(frame[(4 * 16 + 8) * 4], 100);
    assert_eq!(frame[(4 * 16) * 4], 0);
}

#[test]
fn test_preset_motion_stays_bounded_around_home_pose_in_gltf_and_cv() {
    use splat_render::{cv_to_gltf_pos, gltf_to_cv_pos, CameraMotionData, CameraPose};
    use splat_video::CameraMotionSampler;

    let home_cv = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 93.8],
        fov_deg: 18.6,
    };
    let home_gltf = CameraPose {
        position: cv_to_gltf_pos(home_cv.position),
        target: cv_to_gltf_pos(home_cv.target),
        fov_deg: home_cv.fov_deg,
    };

    for preset in ["subtle_drift", "slow_push", "gentle_arc", "ken_burns"] {
        let motion = CameraMotionData {
            mode: "preset".to_string(),
            preset: preset.to_string(),
            intensity: 0.5,
            loop_mode: "ping_pong".to_string(),
            ..Default::default()
        };
        let sampler = CameraMotionSampler::new(motion, home_gltf, 6.0);
        let dur = sampler.timeline.total_duration_s;
        let p0 = gltf_to_cv_pos(sampler.evaluate_at_time(0.0).position);
        let p_end = gltf_to_cv_pos(sampler.evaluate_at_time(dur).position);
        let close_err =
            ((p0[0] - p_end[0]).powi(2) + (p0[1] - p_end[1]).powi(2) + (p0[2] - p_end[2]).powi(2))
                .sqrt();
        assert!(
            close_err < 1e-2,
            "preset {preset} must loop seamlessly: {close_err}"
        );

        for step in 0..=40 {
            let t = dur * (step as f32 / 40.0);
            let eval_g = sampler.evaluate_at_time(t);
            let pos = gltf_to_cv_pos(eval_g.position);
            let tgt = gltf_to_cv_pos(eval_g.target);
            let disp = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
            assert!(
                disp < 25.0,
                "preset {preset} displaced too far ({disp}m) at t={t}"
            );
            assert!((tgt[2] - 93.8).abs() < 1e-3);
            assert!(
                tgt[2] - pos[2] > 50.0,
                "camera must stay in front of target"
            );
        }
    }
}

#[test]
fn test_one_way_sampler_reaches_exact_end_and_outro_opacity() {
    use splat_render::{CameraMotionData, CameraPose, OverlayTransitionData};
    use splat_video::CameraMotionSampler;

    let home = CameraPose {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        fov_deg: 45.0,
    };
    let motion = CameraMotionData {
        mode: "preset".into(),
        preset: "ken_burns".into(),
        loop_mode: "one_way".into(),
        start_hold_s: 0.0,
        end_hold_s: 0.0,
        overlay_transition: OverlayTransitionData {
            enabled: true,
            intro_s: 1.0,
            outro_enabled: true,
            outro_s: 1.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let sampler = CameraMotionSampler::new(motion, home, 6.0);
    assert!(sampler.is_one_way());
    let fps = 30u32;
    let total_frames = ((sampler.timeline.total_duration_s * fps as f32).round() as u32).max(1);
    let t_first = sampler.sample_frame_time_sec(0, total_frames, fps);
    let t_last = sampler.sample_frame_time_sec(total_frames - 1, total_frames, fps);
    assert_eq!(t_first, 0.0);
    assert_eq!(t_last, sampler.timeline.total_duration_s);
    assert!(
        sampler.overlay_opacity_at_time(t_last) > 0.999,
        "expected final outro opacity > 0.999 at t_last={t_last}, got {}",
        sampler.overlay_opacity_at_time(t_last)
    );

    let loop_sampler = CameraMotionSampler::new(
        CameraMotionData {
            loop_mode: "ping_pong".into(),
            ..Default::default()
        },
        home,
        6.0,
    );
    assert!(!loop_sampler.is_one_way());
    let t_loop_last = loop_sampler.sample_frame_time_sec(total_frames - 1, total_frames, fps);
    assert!((t_loop_last - (total_frames - 1) as f32 / fps as f32).abs() < 1e-6);
}

#[test]
fn test_resolve_export_dimensions_upscales_and_downscales_even() {
    use splat_video::resolve_export_dimensions;

    assert_eq!(resolve_export_dimensions(1280, 720, 3840), (3840, 2160));
    assert_eq!(resolve_export_dimensions(1280, 720, 2560), (2560, 1440));
    assert_eq!(resolve_export_dimensions(4000, 3000, 1920), (1920, 1440));

    for (w, h, max_edge) in [
        (1281, 721, 3840),
        (1, 1, 1280),
        (3, 3, 1),
        (1501, 3001, 2560),
    ] {
        let (ow, oh) = resolve_export_dimensions(w, h, max_edge);
        assert!(ow >= 2 && oh >= 2, "dims must be >= 2: ({ow}, {oh})");
        assert!(
            ow.is_multiple_of(2) && oh.is_multiple_of(2),
            "dims must be even: ({ow}, {oh})"
        );
    }
}

#[test]
fn test_fit_photo_overlay_bilinear_interpolates_smoothly() {
    use splat_video::fit_photo_overlay_rgba;

    // 2x2 step photo: left column black (0), right column white (255).
    let photo = splat_core::RgbImage {
        width: 2,
        height: 2,
        data: vec![
            0, 0, 0, 255, 255, 255, // row 0
            0, 0, 0, 255, 255, 255, // row 1
        ],
    };
    let out = fit_photo_overlay_rgba(&photo, 4, 4);
    assert_eq!(out.len(), 4 * 4 * 4);
    for dy in 0..4 {
        let px1 = out[(dy * 4 + 1) * 4];
        let px2 = out[(dy * 4 + 2) * 4];
        assert!(
            px1 > 0 && px1 < 255,
            "expected smooth interior pixel at ({}, {}), got {px1}",
            1,
            dy
        );
        assert!(
            px2 > 0 && px2 < 255,
            "expected smooth interior pixel at ({}, {}), got {px2}",
            2,
            dy
        );
        assert!(
            px1 < px2,
            "expected monotonic ramp across step edge: {px1} vs {px2}"
        );
        assert_eq!(out[(dy * 4 + 1) * 4 + 3], 255);
    }
}

#[test]
fn test_target_bitrate_capped_at_120_mbps_at_4k_60fps() {
    use splat_video::{ExportVideoOptions, VideoQuality, MAX_H264_BITRATE_BPS};

    assert_eq!(MAX_H264_BITRATE_BPS, 120_000_000);
    let opts = ExportVideoOptions {
        fps: 60,
        quality: VideoQuality::Master,
        ..Default::default()
    };
    assert_eq!(opts.target_bitrate(3840, 2160), 120_000_000);
}
