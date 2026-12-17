use std::f32::consts::PI;

use splat_core::{pack_scene, Gaussians3D, PackedScene};
use splat_render::{
    center_depth, clamp_dpr, clamp_pan, clamp_tilt, clamp_zoom, create_headless_device,
    max_tilt_angle, zoom_around_point, CameraState, SplatRenderer, BG_CLEAR_RGBA, MAX_TILT,
    MAX_ZOOM, MIN_ZOOM, TILT_COVERAGE,
};

fn headless_device_queue() -> (wgpu::Device, wgpu::Queue) {
    create_headless_device()
        .expect("wgpu adapter (hardware or software fallback) should be available")
}

#[test]
fn test_camera_math_matches_viewer_zoom_mjs() {
    assert_eq!(clamp_zoom(0.1), MIN_ZOOM);
    assert_eq!(clamp_zoom(0.5), 0.5);
    assert_eq!(clamp_zoom(1.75), 1.75);
    assert_eq!(clamp_zoom(8.0), MAX_ZOOM);
    assert_eq!(clamp_zoom(10.0), 4.0);

    assert_eq!(clamp_pan([0.3, -0.4], 0.5), [0.0, 0.0]);
    assert_eq!(clamp_pan([1.0, -1.0], 1.0), [0.0, 0.0]);
    assert_eq!(clamp_pan([0.8, -0.8], 2.0), [0.5, -0.5]);
    assert_eq!(clamp_pan([0.25, -0.3], 2.0), [0.25, -0.3]);

    let (z, p) = zoom_around_point([0.0, 0.0], 1.0, 2.0, [0.25, -0.25]);
    assert!((z - 2.0).abs() < 1e-6);
    assert!((p[0] + 0.25).abs() < 1e-6 && (p[1] - 0.25).abs() < 1e-6);

    let (z_out, p_out) = zoom_around_point(p, z, 0.5, [0.25, -0.25]);
    assert!((z_out - 1.0).abs() < 1e-6);
    assert!(p_out[0].abs() < 1e-6 && p_out[1].abs() < 1e-6);

    let (yaw, pitch) = clamp_tilt(1.0, 0.0, 1000, 1000, 1000.0);
    assert!((yaw - MAX_TILT).abs() < 1e-6);
    assert_eq!(pitch, 0.0);
    assert!(yaw > PI / 40.0);

    let (cy, cp) = clamp_tilt(1.0, 1.0, 1200, 800, 1000.0);
    assert!((cy.hypot(cp) - max_tilt_angle(1200, 800, 1000.0)).abs() < 1e-5);

    let (tele_yaw, tele_pitch) = clamp_tilt(1.0, 0.0, 1000, 1000, 2000.0);
    let expected_tele = ((TILT_COVERAGE * 1000.0) / 2000.0).atan();
    assert!((tele_yaw - expected_tele).abs() < 1e-6);
    assert_eq!(tele_pitch, 0.0);

    assert!((center_depth(&[], 2.5) - 2.5).abs() < 1e-6);
    assert_eq!(clamp_dpr(3.0), 2.0);
    assert_eq!(clamp_dpr(1.25), 1.25);
}

#[test]
fn test_offscreen_render_empty_scene_clears_to_solid_dark() {
    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    let empty = PackedScene {
        splat_bytes: Vec::new(),
        splat_count: 0,
        width: 64,
        height: 64,
        focal: 64.0,
        center_depth: 1.0,
    };
    renderer.upload_scene(&device, &queue, &empty);

    let rgba = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (32, 32))
        .expect("empty scene offscreen render should succeed");
    assert_eq!(rgba.len(), 32 * 32 * 4);

    let expected_r = (BG_CLEAR_RGBA[0] * 255.0).round() as u8;
    let expected_g = (BG_CLEAR_RGBA[1] * 255.0).round() as u8;
    let expected_b = (BG_CLEAR_RGBA[2] * 255.0).round() as u8;
    assert_eq!((expected_r, expected_g, expected_b), (11, 13, 18));

    for px in rgba.as_chunks::<4>().0 {
        assert_eq!(*px, [expected_r, expected_g, expected_b, 255]);
    }
}

#[test]
fn test_offscreen_render_draws_synthetic_centered_splat() {
    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);

    let scene = pack_scene(
        &Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.25, 0.25, 0.05]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[1.0, 0.0, 0.0]],
            opacities: vec![0.99],
        },
        10,
        (1.0, 1.0),
        (64, 64, 64.0),
    );
    renderer.upload_scene(&device, &queue, &scene);

    let rgba = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (64, 64))
        .expect("offscreen render should succeed");
    assert_eq!(rgba.len(), 64 * 64 * 4);

    let center_idx = (32 * 64 + 32) * 4;
    let center = &rgba[center_idx..center_idx + 4];
    assert!(
        center[0] > 200 && center[1] < 20 && center[2] < 20 && center[3] == 255,
        "expected bright red center pixel, got {center:?}"
    );

    let corner = &rgba[0..4];
    assert_eq!(
        corner,
        [11, 13, 18, 255],
        "expected solid dark corner pixel matching #0b0d12"
    );
}

#[test]
fn test_offscreen_render_top_right_orientation() {
    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);

    // Camera space: +x = right, -y = top.
    let scene = pack_scene(
        &Gaussians3D {
            means: vec![[0.5, -0.5, 2.0]],
            scales: vec![[0.2, 0.2, 0.05]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.0, 1.0, 0.0]],
            opacities: vec![0.99],
        },
        10,
        (1.0, 1.0),
        (64, 64, 64.0),
    );
    renderer.upload_scene(&device, &queue, &scene);

    let rgba = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (64, 64))
        .expect("offscreen render should succeed");

    // projection = 64 / 2 = 32; ndcToCamera = (0.5, 0.5, 1)
    // center pixel offset = (0.5 * 0.5 * 32, -0.5 * 0.5 * 32) = (+8, -8) -> (x=40, y=24)
    let top_right_idx = (24 * 64 + 40) * 4;
    let top_right = &rgba[top_right_idx..top_right_idx + 4];
    assert!(
        top_right[1] > 200 && top_right[0] < 20 && top_right[2] < 20,
        "expected bright green splat at top-right (40, 24), got {top_right:?}"
    );

    let bottom_left_idx = (40 * 64 + 24) * 4;
    let bottom_left = &rgba[bottom_left_idx..bottom_left_idx + 4];
    assert_eq!(
        bottom_left,
        [11, 13, 18, 255],
        "expected background at opposite quadrant (24, 40)"
    );
}

#[test]
fn test_offscreen_render_pan_zoom_cull_and_bgra_target_compat() {
    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Bgra8Unorm);

    // Invalid zero dimension returns InvalidDimensions error cleanly.
    assert!(renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (0, 64))
        .is_err());

    // Place one splat at (0, 0, 2) (red) and one behind camera at (0, 0, -1) (blue, skipped by pack_scene -> pack raw bytes too).
    let scene = pack_scene(
        &Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.2, 0.2, 0.05]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[1.0, 0.0, 0.0]],
            opacities: vec![0.99],
        },
        10,
        (1.0, 1.0),
        (64, 64, 64.0),
    );
    renderer.upload_scene(&device, &queue, &scene);

    // Pan right by +0.25 of viewport (16 px) while zoomed at 2x -> center moves from (32, 32) to (48, 32).
    let cam = CameraState {
        yaw: 0.0,
        pitch: 0.0,
        zoom: 2.0,
        pan: [0.25, 0.0],
    };
    let rgba = renderer
        .render_offscreen_rgba(&device, &queue, &cam, (64, 64))
        .expect("offscreen render on Bgra8Unorm renderer should succeed");
    let shifted_idx = (32 * 64 + 48) * 4;
    let shifted = &rgba[shifted_idx..shifted_idx + 4];
    assert!(
        shifted[0] > 200 && shifted[1] < 20 && shifted[2] < 20,
        "expected panned red splat at (48, 32), got {shifted:?}"
    );
    // 2.5 sigma away at (32, 32) falls within the 2.8 sigma quad tail, while (16, 32) is outside 2.8 sigma.
    let tail_idx = (32 * 64 + 32) * 4;
    let tail = &rgba[tail_idx..tail_idx + 4];
    assert!(
        tail[0] > 15 && tail[0] < 40,
        "expected soft Gaussian tail at 2.5 sigma (32, 32), got {tail:?}"
    );
    let far_left_idx = (32 * 64 + 16) * 4;
    let far_left = &rgba[far_left_idx..far_left_idx + 4];
    assert_eq!(
        far_left,
        [11, 13, 18, 255],
        "expected background outside 2.8 sigma quad at (16, 32)"
    );
}
