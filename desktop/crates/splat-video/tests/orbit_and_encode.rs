use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use splat_core::{pack_scene, Gaussians3D};
use splat_render::{create_headless_device, SplatRenderer};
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
    let scene = pack_scene(
        &Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.25, 0.25, 0.05]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[1.0, 0.1, 0.1]],
            opacities: vec![0.99],
        },
        10,
        (1.0, 1.0),
        (129, 97, 128.0),
    );
    renderer.upload_scene(&device, &queue, &scene);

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
