use std::f32::consts::PI;

use std::path::Path;

use splat_core::Spv1Scene;
use splat_render::{
    apply_axis_preset, center_depth, clamp_dpr, clamp_pan, clamp_scene_tilt, clamp_tilt,
    clamp_zoom, create_headless_device, fly_move_free_camera, framed_to_free,
    free_orbit_camera_pose, free_to_framed, max_tilt_angle, opencv_look_at_rot, pan_free_camera,
    wrap_angle_delta, zoom_around_point, AxisPreset, CameraState, FreeCameraState, SplatRenderer,
    BG_CLEAR_RGBA, MAX_TILT, MAX_ZOOM, MIN_ZOOM, TILT_COVERAGE,
};

fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn build_test_3dgs_ply(
    means: &[[f32; 3]],
    scales: &[[f32; 3]],
    quats: &[[f32; 4]],
    colors_lin: &[[f32; 3]],
    opacities: &[f32],
    cam: (u32, u32, f32),
) -> Vec<u8> {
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
    bytes
}

fn write_test_3dgs_ply(
    means: &[[f32; 3]],
    scales: &[[f32; 3]],
    colors_lin: &[[f32; 3]],
    opacities: &[f32],
    cam: (u32, u32, f32),
    path: &Path,
) {
    let quats = vec![[1.0, 0.0, 0.0, 0.0]; means.len()];
    let bytes = build_test_3dgs_ply(means, scales, &quats, colors_lin, opacities, cam);
    std::fs::write(path, bytes).expect("write test 3dgs ply");
}

fn make_test_spv1(
    means: &[[f32; 3]],
    scales: &[[f32; 3]],
    quats: &[[f32; 4]],
    colors_lin: &[[f32; 3]],
    opacities: &[f32],
    cam: (u32, u32, f32),
) -> Spv1Scene {
    let bytes = build_test_3dgs_ply(means, scales, quats, colors_lin, opacities, cam);
    let mut spv = splat_core::import_ply_bytes_to_spv1(&bytes, 1024).expect("import test 3dgs ply");
    spv.apply_camera_metadata(Some(cam.0), Some(cam.1), Some(cam.2), None);
    spv.center_depth = splat_core::center_depth_metric(&spv.pos_alpha, spv.count, 1.0);
    spv
}

fn empty_spv1(width: u32, height: u32, focal: f32) -> Spv1Scene {
    Spv1Scene {
        count: 0,
        predicted: 0,
        sh_degree: 0,
        antialiased: false,
        metric: true,
        ewa_filter: 0.15,
        sh_scales: [1.0; 3],
        tex_width: 0,
        tex_height: 0,
        width,
        height,
        focal,
        center_depth: 1.0,
        default_free_camera: false,
        is_lifted: false,
        focus_center: None,
        orbit_distance: None,
        max_tilt_deg: None,
        pos_alpha: Vec::new(),
        geom: Vec::new(),
        sh_bands: Vec::new(),
        layer_flags: Vec::new(),
    }
}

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

    assert!((center_depth(&[], 0, 2.5) - 2.5).abs() < 1e-6);
    assert_eq!(clamp_dpr(3.0), 2.0);
    assert_eq!(clamp_dpr(1.25), 1.25);
}

#[test]
fn test_offscreen_render_empty_scene_clears_to_solid_dark() {
    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    let empty = empty_spv1(64, 64, 64.0);
    renderer.upload_spv1(&device, &queue, &empty);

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

    let scene = make_test_spv1(
        &[[0.0, 0.0, 2.0]],
        &[[0.25, 0.25, 0.05]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[1.0, 0.0, 0.0]],
        &[0.99],
        (64, 64, 64.0),
    );
    renderer.upload_spv1(&device, &queue, &scene);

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
    let scene = make_test_spv1(
        &[[0.5, -0.5, 2.0]],
        &[[0.2, 0.2, 0.05]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[0.0, 1.0, 0.0]],
        &[0.99],
        (64, 64, 64.0),
    );
    renderer.upload_spv1(&device, &queue, &scene);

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

    // Place one splat at (0, 0, 2) (red) for pan/zoom/cull verification.
    let scene = make_test_spv1(
        &[[0.0, 0.0, 2.0]],
        &[[0.2, 0.2, 0.05]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[1.0, 0.0, 0.0]],
        &[0.99],
        (64, 64, 64.0),
    );
    renderer.upload_spv1(&device, &queue, &scene);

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
    // 2.5 sigma away at (32, 32) falls within the 3.33 sigma quad tail, while (8, 32) (4.0 sigma) is outside.
    let tail_idx = (32 * 64 + 32) * 4;
    let tail = &rgba[tail_idx..tail_idx + 4];
    assert!(
        tail[0] > 15 && tail[0] < 45,
        "expected soft Gaussian tail at 2.5 sigma (32, 32), got {tail:?}"
    );
    let far_left_idx = (32 * 64 + 8) * 4;
    let far_left = &rgba[far_left_idx..far_left_idx + 4];
    assert_eq!(
        far_left,
        [11, 13, 18, 255],
        "expected background outside 3.33 sigma quad at (8, 32)"
    );
}

#[test]
fn test_free_camera_continuity_and_depth_sort() {
    use splat_render::{
        apply_axis_preset, compute_fly_to_pose, framed_to_free, free_orbit_camera_pose,
        free_to_framed, sort_splats_depth, AxisPreset, SortScratch,
    };

    let cam = CameraState {
        yaw: 0.08,
        pitch: -0.04,
        zoom: 1.5,
        pan: [0.0, 0.0],
    };
    let free = framed_to_free(&cam, [0.0, 0.0, 3.0], 720, 900.0);
    assert!((free.yaw - cam.yaw).abs() < 1e-6);
    assert!((free.pitch - cam.pitch).abs() < 1e-6);
    let (_rot, cam_pos, dir) = free_orbit_camera_pose(&free);
    assert!(cam_pos[2] < 3.0 && dir[2] > 0.9);

    let back = free_to_framed(&free, [0.0, 0.0, 3.0], 1280, 720, 900.0);
    assert!((back.yaw - cam.yaw).abs() < 1e-5);

    let top = apply_axis_preset(AxisPreset::Top, [0.0, 0.0, 5.0], 4.0);
    assert!(top.pitch > 1.0);

    let fly = compute_fly_to_pose([-1.0, -1.0, 4.0], [1.0, 1.0, 6.0], [0.0, 0.0, 0.0], 45.0);
    assert!((fly.target[2] - 5.0).abs() < 1e-4);
    assert!(fly.position[2] < 4.0);

    // Depth sort: back-to-front ordering and culling behind-camera (d <= 0.01).
    let positions = [
        [0.0, 0.0, -2.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 8.0],
        [0.0, 0.0, 4.0],
    ];
    let mut scratch = SortScratch::default();
    let mut out = Vec::new();
    let vis = sort_splats_depth(
        &positions,
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        &mut scratch,
        &mut out,
    );
    assert_eq!(vis, 3);
    assert_eq!(&out[..vis], &[2, 3, 1]);
}

#[test]
fn test_hybrid_renderer_offscreen_and_raycast_pick() {
    use splat_render::{CameraPose, HybridItemState, HybridRenderer, ObjectDisplayMode};

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.items.push(HybridItemState {
        id: "car_01".to_string(),
        label: "car".to_string(),
        prompt: None,
        prompt_slug: None,
        is_instance: false,
        depth_m: 10.0,
        display: ObjectDisplayMode::Mesh,
        has_mesh: false,
        has_splat: false,
        cutout_applied: false,
        length_factor: 1.0,
        pivot: "bottom".to_string(),
        axis_long: [0.0, 0.0, 1.0],
        z_front: 9.0,
        bounds_min: [-1.0, -1.0, 9.0],
        bounds_max: [1.0, 1.0, 11.0],
        base_pos: [0.0; 3],
        base_scale: [1.0, 1.0, 1.0],
        yaw_deg: 0.0,
        tint_rgb: None,
        sway_amp: None,
        sway_phase: None,
        glb_rel: None,
        splat_rel: None,
    });
    hybrid.selected_id = Some("car_01".to_string());

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };
    let picked = hybrid.pick_object(&pose, (640, 480), [0.5, 0.5]);
    assert_eq!(picked.as_deref(), Some("car_01"));
    assert!(hybrid
        .pick_object(&pose, (640, 480), [0.05, 0.05])
        .is_none());

    let tag = hybrid
        .project_active_tag(&pose, (640, 480))
        .expect("tag visible");
    assert_eq!(tag.id, "car_01");
    assert!(tag.selected);

    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("hybrid offscreen render succeeds");
    assert_eq!(rgba.len(), 64 * 64 * 4);
}

#[test]
fn test_hybrid_manifest_parses_nested_camera_and_aliases() {
    use splat_render::{free_orbit_camera_pose, HybridRenderer};

    let tmp_dir = std::env::temp_dir().join("splat_render_hybrid_camera_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let manifest_path = tmp_dir.join("scene.json");
    let json = r#"{
        "schema_version": 1,
        "camera": {
            "fov_y_deg": 18.612,
            "focal_px": 13962.774,
            "image_hw": [4576, 3664],
            "pivot_depth_m": 93.8353
        },
        "objects": [
            {
                "id": "obj_00_car",
                "label": "car",
                "glb_file": "objects/obj_00_car.glb",
                "splat_file": "objects/obj_00_car_splat.ply",
                "depth_m": 41.185,
                "display": "mesh"
            }
        ],
        "instances": [
            {
                "id": "inst_00",
                "label": "lantern",
                "hero_glb": "objects/hero.glb",
                "splat_file": "objects/hero_splat.ply",
                "position_gltf": [1.5, 2.5, -15.0],
                "scale": [1.2, 1.2, 1.2],
                "rotation_y": 0.5,
                "depth_m": 15.0,
                "display": "mesh"
            }
        ]
    }"#;
    std::fs::write(&manifest_path, json).unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load nested camera scene.json");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!((hybrid.default_fov_deg - 18.612).abs() < 1e-3);
    assert!((hybrid.pivot_depth_m - 93.8353).abs() < 1e-3);
    assert_eq!(hybrid.focal_px as i32, 13962);
    assert_eq!(hybrid.image_hw, [4576, 3664]);

    let home = hybrid.home_free_camera();
    assert!((home.fov_deg - 18.612).abs() < 1e-3);
    assert!((home.distance - 93.8353).abs() < 1e-3);
    let (_, pos, _) = free_orbit_camera_pose(&home);
    assert!(pos[0].abs() < 1e-4 && pos[1].abs() < 1e-4 && pos[2].abs() < 1e-3);

    assert_eq!(hybrid.items.len(), 2);
    assert!(hybrid.items[0].has_mesh);
    assert!(hybrid.items[0].has_splat);
    assert_eq!(hybrid.items[1].base_pos, [1.5, -2.5, 15.0]);
    assert_eq!(hybrid.items[1].base_scale, [1.2, 1.2, 1.2]);
}

fn build_minimal_glb_bytes(positions_gltf: &[[f32; 3]]) -> Vec<u8> {
    let mut bin = Vec::new();
    for p in positions_gltf {
        for v in p {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for i in 0u32..3 {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":12}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-2,-2,-10],"max":[2,2,-10]}},{{"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
        bin.len(),
        idx_offset,
        idx_offset
    );
    let mut json_bytes = json.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

#[test]
fn test_hybrid_lighting_renders_additive_halo_and_cone() {
    use splat_render::{CameraPose, HybridRenderer, LightEmitter};

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.effects.light_boost = 1.5;
    hybrid.effects.lights.push(LightEmitter {
        id: "hl_0".to_string(),
        kind: "headlight".to_string(),
        preset: "headlight_flare".to_string(),
        position_cv: [0.0, 0.0, 20.0],
        color_rgb: [1.0, 0.9, 0.7],
        radius_m: 1.0,
        intensity: 1.6,
        amplitude: 0.15,
        speed: 1.0,
        phase: 0.0,
        halo_size: 2.5,
        cone: true,
        cone_length_m: 8.0,
        cone_angle_rad: 0.35,
        cone_yaw_deg: 0.0,
        cone_pitch_deg: 0.0,
        ray_intensity: 1.2,
        ray_speed: 1.0,
        enabled: true,
        source_label: "test".to_string(),
    });

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 20.0],
        fov_deg: 45.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render lit hybrid scene");
    let bright_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 80 || px[1] > 80 || px[2] > 80)
        .count();
    assert!(
        bright_pixels > 40,
        "expected bright additive halo/cone pixels, got {bright_pixels}"
    );
}

#[test]
fn test_hybrid_mesh_and_splat_toggle_renders_both() {
    use splat_render::{HybridRenderer, ObjectDisplayMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_mesh_splat_toggle_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // Minimal triangle in glTF Y-up at z = -10.0 -> OpenCV z = +10.0.
    let glb_bytes =
        build_minimal_glb_bytes(&[[-2.0, -2.0, -10.0], [2.0, -2.0, -10.0], [0.0, 2.0, -10.0]]);
    std::fs::write(obj_dir.join("obj_0.glb"), glb_bytes).unwrap();

    // Minimal splat PLY at OpenCV z = +10.0 (metric radius ~1.5m via sx = 128 / (2 * 128) = 0.5).
    write_test_3dgs_ply(
        &[[0.0, 0.0, 10.0]],
        &[[3.0, 3.0, 0.5]],
        &[[0.95, 0.2, 0.2]],
        &[0.99],
        (128, 128, 128.0),
        &obj_dir.join("obj_0_splat.ply"),
    );

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 800.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "objects": [{
                "id": "obj_0",
                "label": "car",
                "glb_file": "objects/obj_0.glb",
                "splat_file": "objects/obj_0_splat.ply",
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load mesh+splat scene.json");
    assert_eq!(hybrid.loaded_mesh_count(), 1);
    assert_eq!(hybrid.loaded_object_splat_count(), 0);

    let pose = hybrid.home_camera_pose();
    let count_lit = |buf: &[u8]| {
        buf.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 30 || px[1] > 30 || px[2] > 30)
            .count()
    };

    let mesh_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("mesh render");
    assert!(
        count_lit(&mesh_rgba) > 100,
        "expected visible GLB mesh pixels, got {}",
        count_lit(&mesh_rgba)
    );

    // Switch item from Mesh -> Splat and load per-object splat layer.
    hybrid.items[0].display = ObjectDisplayMode::Splat;
    hybrid.ensure_object_splat_loaded(&device, &queue, "obj_0");
    assert_eq!(hybrid.loaded_object_splat_count(), 1);
    let splat_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("splat render");
    assert!(
        count_lit(&splat_rgba) > 10,
        "expected visible object splat pixels, got {}",
        count_lit(&splat_rgba)
    );

    // Switch item Off -> cleared to black.
    hybrid.items[0].display = ObjectDisplayMode::Off;
    let off_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("off render");
    assert_eq!(count_lit(&off_rgba), 0);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn make_centered_grey_spv1() -> splat_core::Spv1Scene {
    make_test_spv1(
        &[[0.0, 0.0, 2.0]],
        &[[0.25, 0.25, 0.05]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[0.45, 0.45, 0.45]],
        &[0.99],
        (64, 64, 64.0),
    )
}

fn render_single_splat_center_pixel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    spv: &splat_core::Spv1Scene,
    format: wgpu::TextureFormat,
) -> [u8; 4] {
    let (width, height) = (64u32, 64u32);
    let mut renderer = SplatRenderer::new(device, format);
    renderer.upload_spv1(device, queue, spv);
    renderer.prepare_uniforms(queue, &CameraState::default(), (width, height), 1.0);

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("splat-srgb-test-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = (width * 4).div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat-srgb-test-readback"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("splat-srgb-test-encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("splat-srgb-test-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.draw_pass(&mut pass);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range().unwrap();
    let off = (32 * padded_bpr + 32 * 4) as usize;
    let px = [
        mapped[off],
        mapped[off + 1],
        mapped[off + 2],
        mapped[off + 3],
    ];
    drop(mapped);
    staging.unmap();
    px
}

#[test]
fn test_splat_renderer_srgb_and_unorm_targets_match_brightness() {
    // Render one bright grey splat onto Bgra8Unorm vs Bgra8UnormSrgb and verify
    // decoded sRGB byte values match within tolerance (no double gamma washout).
    let (device, queue) = create_headless_device().unwrap();
    let spv = make_centered_grey_spv1();
    let px_unorm =
        render_single_splat_center_pixel(&device, &queue, &spv, wgpu::TextureFormat::Bgra8Unorm);
    let px_srgb = render_single_splat_center_pixel(
        &device,
        &queue,
        &spv,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    );
    for ch in 0..3 {
        let diff = (px_unorm[ch] as i32 - px_srgb[ch] as i32).abs();
        assert!(
            diff <= 6,
            "double-gamma mismatch on channel {ch}: unorm={px_unorm:?} srgb={px_srgb:?}"
        );
    }
}

#[test]
fn test_async_sorter_fires_wake_callback_on_completion() {
    use std::sync::{Arc, Condvar, Mutex};
    let sorter = splat_render::sort::AsyncSplatSorter::spawn();
    let fired = Arc::new((Mutex::new(false), Condvar::new()));
    let f2 = Arc::clone(&fired);
    sorter.set_wake_callback(Some(Arc::new(move || {
        let (lock, cvar) = &*f2;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    })));
    sorter.set_positions(1, Arc::new(vec![[0.0, 0.0, -3.0]]));
    sorter.request_sort(1, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]);
    let (lock, cvar) = &*fired;
    let guard = lock.lock().unwrap();
    let (done, _) = cvar
        .wait_timeout_while(guard, std::time::Duration::from_secs(2), |d| !*d)
        .unwrap();
    assert!(
        *done,
        "wake callback never fired after async sort completed"
    );
    assert!(
        !sorter.is_in_flight(),
        "sorter should not report in-flight after wake callback fired"
    );
    let res = sorter.try_take_result(1).expect("sorted result ready");
    assert_eq!(res.visible_count, 1);
}

#[test]
fn test_axis_preset_top_looks_down_and_left_right_match_web() {
    let top = apply_axis_preset(AxisPreset::Top, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_top, dir_top) = free_orbit_camera_pose(&top);
    assert!(
        pos_top[1] < 0.0 && dir_top[1] > 0.9,
        "Top should be above (-Y) looking down (+Y): pos={pos_top:?} dir={dir_top:?}"
    );
    let bottom = apply_axis_preset(AxisPreset::Bottom, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_bot, dir_bot) = free_orbit_camera_pose(&bottom);
    assert!(
        pos_bot[1] > 0.0 && dir_bot[1] < -0.9,
        "Bottom should be below (+Y) looking up (-Y): pos={pos_bot:?} dir={dir_bot:?}"
    );
    let right = apply_axis_preset(AxisPreset::Right, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_right, _) = free_orbit_camera_pose(&right);
    assert!(
        pos_right[0] > 0.0,
        "Right preset should place camera at +X: {pos_right:?}"
    );
    let left = apply_axis_preset(AxisPreset::Left, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_left, _) = free_orbit_camera_pose(&left);
    assert!(
        pos_left[0] < 0.0,
        "Left preset should place camera at -X: {pos_left:?}"
    );
}

#[test]
fn test_opencv_look_at_rot_no_roll_flip_through_steep_downward_pitch() {
    let mut prev_right = None;
    for deg in (0..=88).step_by(2) {
        let r = (deg as f32).to_radians();
        let target = [0.0, r.sin(), r.cos()];
        let rot = opencv_look_at_rot([0.0, 0.0, 0.0], target);
        let right = rot.row(0);
        if let Some(pr) = prev_right {
            assert!(right.dot(pr) > 0.9, "roll flip at {deg} deg");
        }
        prev_right = Some(right);
    }
    let mut prev_up_right = None;
    for deg in (0..=88).step_by(2) {
        let r = (deg as f32).to_radians();
        let target = [0.0, -r.sin(), r.cos()];
        let rot = opencv_look_at_rot([0.0, 0.0, 0.0], target);
        let right = rot.row(0);
        if let Some(pr) = prev_up_right {
            assert!(right.dot(pr) > 0.9, "upward roll flip at -{deg} deg");
        }
        prev_up_right = Some(right);
    }
}

#[test]
fn test_pan_free_camera_moves_along_camera_right_when_orbited_90() {
    let mut free = FreeCameraState {
        target: [0.0, 0.0, 5.0],
        distance: 5.0,
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.0,
        fov_deg: 45.0,
    };
    pan_free_camera(&mut free, 100.0, 0.0, 500.0);
    assert!(
        free.target[0].abs() < 1e-3,
        "should not pan world X when yaw=90: {:?}",
        free.target
    );
    assert!(
        (free.target[2] - 5.0).abs() > 0.5,
        "should pan along Z when yaw=90: {:?}",
        free.target
    );
}

#[test]
fn test_framed_free_roundtrip_preserves_zoom_and_fov() {
    let cam = CameraState {
        yaw: 0.05,
        pitch: -0.02,
        zoom: 2.0,
        pan: [0.0, 0.0],
    };
    let free = framed_to_free(&cam, [0.0, 0.0, 4.0], 720, 720.0);
    assert!(
        (free.distance - 2.0).abs() < 1e-3,
        "zoom should scale distance, not FOV: {free:?}"
    );
    let back = free_to_framed(&free, [0.0, 0.0, 4.0], 1280, 720, 720.0);
    assert!(
        (back.zoom - 2.0).abs() < 1e-3,
        "roundtrip lost zoom: {back:?}"
    );
    assert!((back.yaw - 0.05).abs() < 1e-3);
    assert!((back.pitch + 0.02).abs() < 1e-3);
}

#[test]
fn test_wrap_angle_delta_takes_shortest_arc() {
    let d = wrap_angle_delta(3.0, -3.0);
    assert!(d > 0.0 && d < 0.5, "expected short positive wrap, got {d}");
    let d_neg = wrap_angle_delta(-3.0, 3.0);
    assert!(
        d_neg < 0.0 && d_neg > -0.5,
        "expected short negative wrap, got {d_neg}"
    );
}

#[test]
fn test_clamp_scene_tilt_respects_max_tilt_deg_and_caps_at_30() {
    let (y_none, p_none) = clamp_scene_tilt(1.0, 0.0, 1000, 1000, 1000.0, None);
    assert!((y_none - MAX_TILT).abs() < 1e-6);
    assert_eq!(p_none, 0.0);

    let (y_20, _) = clamp_scene_tilt(1.0, 0.0, 1000, 1000, 1000.0, Some(20.0));
    assert!((y_20 - 20.0_f32.to_radians()).abs() < 1e-5);

    let (y_cap, _) = clamp_scene_tilt(1.0, 0.0, 1000, 1000, 1000.0, Some(60.0));
    assert!((y_cap - 30.0_f32.to_radians()).abs() < 1e-5);
}

#[test]
fn test_opencv_look_at_rot_no_roll_flip_at_yaw_pi_and_top_orbit() {
    // At yaw = PI, forward.z < 0: right must remain near (-1, 0, 0) up to MAX_FREE_PITCH (89 deg).
    let mut prev_right = None;
    for deg in (0..=89).step_by(2) {
        let r = (deg as f32).to_radians();
        let target = [0.0, r.sin(), -r.cos()];
        let rot = opencv_look_at_rot([0.0, 0.0, 0.0], target);
        let right = rot.row(0);
        assert!(
            right.x < -0.9,
            "expected right.x near -1 at yaw=PI pitch={deg} deg, got {right:?}"
        );
        if let Some(pr) = prev_right {
            assert!(
                right.dot(pr) > 0.9,
                "roll flip at yaw=PI pitch={deg} deg: prev={pr:?} cur={right:?}"
            );
        }
        prev_right = Some(right);
    }
    // Horizontal orbit at AxisPreset::Top (81.88 deg) must stay continuous with no pole snap.
    let top = apply_axis_preset(AxisPreset::Top, [0.0, 0.0, 5.0], 4.0);
    let mut prev_orbit_right = None;
    for step in 0..=72 {
        let yaw = (step as f32) * (2.0 * PI / 72.0);
        let state = FreeCameraState { yaw, ..top };
        let (_, pos, dir) = free_orbit_camera_pose(&state);
        let target = [pos[0] + dir[0], pos[1] + dir[1], pos[2] + dir[2]];
        let rot = opencv_look_at_rot(pos, target);
        let right = rot.row(0);
        if let Some(pr) = prev_orbit_right {
            assert!(
                right.dot(pr) > 0.9,
                "roll snap while orbiting at Top preset yaw={yaw}: prev={pr:?} cur={right:?}"
            );
        }
        prev_orbit_right = Some(right);
    }
}

#[test]
fn test_upload_spv1_with_mode_applies_lifted_ewa_override() {
    let (device, queue) = headless_device_queue();
    let mut spv = make_test_spv1(
        &[[0.0, 0.0, 2.0]],
        &[[0.02, 0.02, 0.02]],
        &[[1.0, 0.0, 0.0, 0.0]],
        &[[1.0, 1.0, 1.0]],
        &[0.99],
        (64, 64, 64.0),
    );
    spv.is_lifted = false;
    spv.sh_degree = 0;
    spv.ewa_filter = 2.0;
    spv.antialiased = true;

    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    let center_idx = (32 * 64 + 32) * 4;

    renderer.upload_spv1_with_mode(&device, &queue, &spv, None);
    let unlifted = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (64, 64))
        .expect("unlifted render");
    renderer.upload_spv1_with_mode(&device, &queue, &spv, Some("layered"));
    let lifted = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (64, 64))
        .expect("lifted render");

    assert!(
        lifted[center_idx] > 70 && unlifted[center_idx] < 40,
        "expected mode_hint=Some(\"layered\") to disable MIP comp & clamp EWA: unlifted={:?} lifted={:?}",
        &unlifted[center_idx..center_idx + 4],
        &lifted[center_idx..center_idx + 4]
    );

    // Also verify mode_hint=Some("full") with SH0 and ewa_filter <= 0.2 triggers lifted override.
    spv.ewa_filter = 0.15;
    renderer.upload_spv1_with_mode(&device, &queue, &spv, Some("full"));
    let full_sh0 = renderer
        .render_offscreen_rgba(&device, &queue, &CameraState::default(), (64, 64))
        .expect("full sh0 lifted render");
    assert!(
        full_sh0[center_idx] > 70,
        "expected full SH0 with ewa<=0.2 to apply lifted override, got {:?}",
        &full_sh0[center_idx..center_idx + 4]
    );
}

#[test]
fn test_update_sort_async_no_stale_wake_when_returning_to_initial_pose() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    let spv = make_test_spv1(
        &[[0.0, 0.0, 2.0], [0.5, 0.0, 4.0]],
        &[[0.1, 0.1, 0.1]; 2],
        &[[1.0, 0.0, 0.0, 0.0]; 2],
        &[[0.8, 0.2, 0.2]; 2],
        &[0.9; 2],
        (64, 64, 64.0),
    );
    let wakes = Arc::new(AtomicUsize::new(0));
    let wakes_cb = Arc::clone(&wakes);
    renderer.set_sort_wake_callback(Some(Arc::new(move || {
        wakes_cb.fetch_add(1, Ordering::SeqCst);
    })));
    renderer.upload_spv1(&device, &queue, &spv);

    // Calling with the already-sorted initial pose must not dispatch a sort or wake callback.
    renderer.update_sort_async(&device, &queue, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 1.0);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(
        wakes.load(Ordering::SeqCst),
        0,
        "returning to or staying at initial sorted pose should not schedule async sort"
    );
}

#[test]
fn test_fly_move_free_camera_scales_with_dt() {
    let mut a = FreeCameraState {
        target: [0.0, 0.0, 5.0],
        distance: 5.0,
        yaw: 0.0,
        pitch: 0.0,
        fov_deg: 45.0,
    };
    let mut b = a;
    fly_move_free_camera(&mut a, 1.0, 0.0, 0.0, 0.02);
    fly_move_free_camera(&mut b, 1.0, 0.0, 0.0, 0.04);
    let da = a.target[2] - 5.0;
    let db = b.target[2] - 5.0;
    assert!(da > 0.0 && (db - 2.0 * da).abs() < 1e-4, "da={da} db={db}");

    let mut c = FreeCameraState::default();
    let start = c.target;
    fly_move_free_camera(&mut c, 1.0, 1.0, 1.0, 0.0);
    assert_eq!(c.target, start);
}

#[test]
fn test_hybrid_manifest_preserves_anisotropic_scale_visible_tint_and_sway() {
    use splat_render::{resolve_initial_display, HybridSceneManifest, ObjectDisplayMode};

    let json = r#"{
        "street_rev": 3,
        "objects": [{
            "id": "obj_0",
            "label": "car",
            "visible": false,
            "cutout": true,
            "pivot": "top",
            "sway_amp": 0.12,
            "sway_phase": 1.5,
            "tint_rgb": [1.0, 0.8, 0.6]
        }],
        "instances": [
            {
                "id": "inst_0",
                "label": "lantern",
                "scale": [1.2, 2.4, 0.8],
                "visible": true,
                "tint_rgb": [1.0, 0.6, 0.2],
                "sway_amp": 0.2,
                "sway_phase": 0.7
            },
            {
                "id": "inst_1",
                "label": "pole",
                "scale": 1.5,
                "display": "splat"
            }
        ]
    }"#;
    let m: HybridSceneManifest = serde_json::from_str(json).unwrap();
    assert_eq!(m.street_rev, Some(3));
    assert_eq!(
        resolve_initial_display(m.objects[0].display.as_deref(), m.objects[0].visible),
        ObjectDisplayMode::Off
    );
    assert!(m.objects[0].cutout_applied);
    assert_eq!(m.objects[0].pivot.as_deref(), Some("top"));
    assert_eq!(m.objects[0].sway_amp, Some(0.12));
    assert_eq!(m.objects[0].sway_phase, Some(1.5));
    assert_eq!(m.objects[0].tint_rgb, Some([1.0, 0.8, 0.6]));
    assert_eq!(m.instances[0].scale, [1.2, 2.4, 0.8]);
    assert_eq!(m.instances[0].tint_rgb, Some([1.0, 0.6, 0.2]));
    assert_eq!(m.instances[0].sway_amp, Some(0.2));
    assert_eq!(m.instances[0].sway_phase, Some(0.7));
    assert_eq!(m.instances[1].scale, [1.5, 1.5, 1.5]);
    assert_eq!(
        resolve_initial_display(m.instances[1].display.as_deref(), m.instances[1].visible),
        ObjectDisplayMode::Splat
    );
    assert_eq!(
        resolve_initial_display(Some(""), Some(false)),
        ObjectDisplayMode::Off
    );
    assert_eq!(
        resolve_initial_display(Some("   "), Some(false)),
        ObjectDisplayMode::Off
    );
    assert_eq!(
        resolve_initial_display(Some("   "), Some(true)),
        ObjectDisplayMode::Mesh
    );
    assert_eq!(
        resolve_initial_display(Some("  "), None),
        ObjectDisplayMode::Mesh
    );
}

#[test]
fn test_hybrid_load_scene_json_propagates_anisotropic_bounds_and_metadata() {
    use splat_render::{HybridRenderer, ObjectDisplayMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_aniso_bounds_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // glTF Y-up triangle in [-1, 1] x [-1, 1] x [-2, 0] -> OpenCV [-1, 1] x [-1, 1] x [0, 2]
    let glb_bytes =
        build_minimal_glb_bytes(&[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, -2.0]]);
    std::fs::write(obj_dir.join("inst.glb"), glb_bytes).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "street_rev": 7,
            "objects": [{
                "id": "obj_0",
                "label": "banner",
                "visible": false,
                "cutout": true,
                "pivot": "top",
                "sway_amp": 0.12,
                "sway_phase": 1.5,
                "tint_rgb": [1.0, 0.8, 0.6]
            }],
            "instances": [{
                "id": "inst_0",
                "label": "lantern",
                "hero_glb": "objects/inst.glb",
                "position_cv": [1.0, 2.0, 10.0],
                "scale": [1.5, 2.0, 3.0],
                "visible": true,
                "tint_rgb": [1.0, 0.6, 0.2],
                "sway_amp": 0.25,
                "sway_phase": 0.9,
                "cutout": true
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load anisotropic scene.json");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(hybrid.items.len(), 2);
    let obj = &hybrid.items[0];
    assert_eq!(obj.display, ObjectDisplayMode::Off);
    assert!(obj.cutout_applied);
    assert_eq!(obj.pivot, "top");
    assert_eq!(obj.sway_amp, Some(0.12));
    assert_eq!(obj.sway_phase, Some(1.5));
    assert_eq!(obj.tint_rgb, Some([1.0, 0.8, 0.6]));

    let inst = &hybrid.items[1];
    assert_eq!(inst.display, ObjectDisplayMode::Mesh);
    assert!(inst.cutout_applied);
    assert_eq!(inst.base_scale, [1.5, 2.0, 3.0]);
    assert_eq!(inst.tint_rgb, Some([1.0, 0.6, 0.2]));
    assert_eq!(inst.sway_amp, Some(0.25));
    assert_eq!(inst.sway_phase, Some(0.9));
    // OpenCV mesh bounds: x in [-1, 1], y in [-1, 1], z in [0, 2]
    // Scaled by [1.5, 2.0, 3.0] and offset by [1.0, 2.0, 10.0]:
    assert_eq!(inst.bounds_min, [1.0 - 1.5, 2.0 - 2.0, 10.0]);
    assert_eq!(inst.bounds_max, [1.0 + 1.5, 2.0 + 2.0, 10.0 + 6.0]);
}

#[test]
fn test_hybrid_negative_cache_skips_missing_splat_retries_until_reload() {
    use splat_render::HybridRenderer;

    let tmp_dir = std::env::temp_dir().join("splat_render_negative_cache_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "street_rev": 1,
            "fused_ply": "fused_missing.ply",
            "objects": [{
                "id": "obj_missing",
                "label": "car",
                "splat_file": "objects/obj_missing_splat.ply",
                "depth_m": 5.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load scene with missing splat paths");

    hybrid.ensure_object_splat_loaded(&device, &queue, "obj_missing");
    hybrid.ensure_fused_loaded(&device, &queue);
    assert!(hybrid.is_splat_path_failed("objects/obj_missing_splat.ply"));
    assert!(hybrid.is_splat_path_failed("fused_missing.ply"));
    assert_eq!(hybrid.failed_splat_load_count(), 2);
    assert_eq!(hybrid.loaded_object_splat_count(), 0);

    // Materialize the object splat on disk AFTER failure: cached entry must skip disk retry.
    write_test_3dgs_ply(
        &[[0.0, 0.0, 5.0]],
        &[[1.0, 1.0, 0.2]],
        &[[0.2, 0.9, 0.2]],
        &[0.99],
        (128, 128, 128.0),
        &obj_dir.join("obj_missing_splat.ply"),
    );
    hybrid.ensure_object_splat_loaded(&device, &queue, "obj_missing");
    hybrid.ensure_fused_loaded(&device, &queue);
    assert_eq!(
        hybrid.loaded_object_splat_count(),
        0,
        "negative load cache must prevent retry before load_scene_json reload"
    );
    assert_eq!(hybrid.failed_splat_load_count(), 2);

    // Reloading scene.json clears failed_splat_paths so newly available files load.
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("reload scene.json");
    assert!(!hybrid.is_splat_path_failed("objects/obj_missing_splat.ply"));
    assert!(!hybrid.is_splat_path_failed("fused_missing.ply"));
    hybrid.ensure_object_splat_loaded(&device, &queue, "obj_missing");
    assert_eq!(hybrid.loaded_object_splat_count(), 1);
    assert_eq!(hybrid.failed_splat_load_count(), 0);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_unified_compositor_closer_street_occludes_farther_object() {
    use splat_render::{CameraPose, HybridRenderer, HybridViewMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_unified_occlusion_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // Closer opaque red street splat at z = 2.0.
    write_test_3dgs_ply(
        &[[0.0, 0.0, 2.0]],
        &[[1.2, 1.2, 0.1]],
        &[[1.0, 0.0, 0.0]],
        &[0.99],
        (128, 128, 128.0),
        &tmp_dir.join("street.ply"),
    );

    // Farther opaque green object splat at z = 5.0 aligned on center pixel.
    write_test_3dgs_ply(
        &[[0.0, 0.0, 5.0]],
        &[[3.0, 3.0, 0.1]],
        &[[0.0, 1.0, 0.0]],
        &[0.99],
        (128, 128, 128.0),
        &obj_dir.join("obj_0_splat.ply"),
    );

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "street_rev": 1,
            "street_ply": "street.ply",
            "camera": { "fov_y_deg": 45.0, "focal_px": 128.0, "image_hw": [128, 128], "pivot_depth_m": 4.0 },
            "objects": [{
                "id": "obj_0",
                "label": "car",
                "splat_file": "objects/obj_0_splat.ply",
                "depth_m": 5.0,
                "display": "splat"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.view_mode = HybridViewMode::Hybrid;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load unified occlusion scene");
    assert_eq!(hybrid.street_splat_count(), 1);
    assert_eq!(hybrid.loaded_object_splat_count(), 1);

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 5.0],
        fov_deg: 45.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render hybrid unified splats");
    let center_idx = (64 * 128 + 64) * 4;
    let center = &rgba[center_idx..center_idx + 4];
    assert!(
        center[0] > 180 && center[1] < 60 && center[2] < 60,
        "closer red street splat should occlude farther green object splat, got {center:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn pack_glb_bytes(json: &str, mut bin: Vec<u8>) -> Vec<u8> {
    let mut json_bytes = json.as_bytes().to_vec();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

fn push_bin_aligned(bin: &mut Vec<u8>, bytes: &[u8]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend_from_slice(bytes);
    (offset, bytes.len())
}

fn push_vec3s(bin: &mut Vec<u8>, vals: &[[f32; 3]]) -> (usize, usize) {
    let mut raw = Vec::with_capacity(vals.len() * 12);
    for v in vals {
        for c in v {
            raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    push_bin_aligned(bin, &raw)
}

fn push_vec2s(bin: &mut Vec<u8>, vals: &[[f32; 2]]) -> (usize, usize) {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        for c in v {
            raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    push_bin_aligned(bin, &raw)
}

fn push_vec4s(bin: &mut Vec<u8>, vals: &[[f32; 4]]) -> (usize, usize) {
    let mut raw = Vec::with_capacity(vals.len() * 16);
    for v in vals {
        for c in v {
            raw.extend_from_slice(&c.to_le_bytes());
        }
    }
    push_bin_aligned(bin, &raw)
}

fn push_u32s(bin: &mut Vec<u8>, vals: &[u32]) -> (usize, usize) {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_bin_aligned(bin, &raw)
}

fn encode_1x1_png_rgba(rgba: [u8; 4]) -> Vec<u8> {
    let mut img = image::RgbaImage::new(1, 1);
    img.put_pixel(0, 0, image::Rgba(rgba));
    let mut cursor = std::io::Cursor::new(Vec::new());
    img.write_to(&mut cursor, image::ImageFormat::Png)
        .expect("encode 1x1 PNG");
    cursor.into_inner()
}

fn build_multi_prim_glb_bytes() -> Vec<u8> {
    let mut bin = Vec::new();
    // Primitive 0: left triangle (indexed, textured pure red, baseColorFactor=[1, 0.5, 0.5, 1], no NORMAL)
    let p0_pos = [[-2.0, -1.0, 0.0], [-0.5, -1.0, 0.0], [-1.25, 1.0, 0.0]];
    let p0_uv = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
    let p0_idx = [0u32, 1, 2];
    // Primitive 1: right triangle (non-indexed, COLOR_0 blue, no texture, no NORMAL)
    let p1_pos = [[0.5, -1.0, 0.0], [2.0, -1.0, 0.0], [1.25, 1.0, 0.0]];
    let p1_col = [[0.0, 0.0, 1.0, 1.0]; 3];
    let png = encode_1x1_png_rgba([255, 255, 0, 255]);

    let (o_p0, l_p0) = push_vec3s(&mut bin, &p0_pos);
    let (o_uv, l_uv) = push_vec2s(&mut bin, &p0_uv);
    let (o_i0, l_i0) = push_u32s(&mut bin, &p0_idx);
    let (o_p1, l_p1) = push_vec3s(&mut bin, &p1_pos);
    let (o_c1, l_c1) = push_vec4s(&mut bin, &p1_col);
    let (o_img, l_img) = push_bin_aligned(&mut bin, &png);

    let json = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {o_p0}, "byteLength": {l_p0}}},
                {{"buffer": 0, "byteOffset": {o_uv}, "byteLength": {l_uv}}},
                {{"buffer": 0, "byteOffset": {o_i0}, "byteLength": {l_i0}}},
                {{"buffer": 0, "byteOffset": {o_p1}, "byteLength": {l_p1}}},
                {{"buffer": 0, "byteOffset": {o_c1}, "byteLength": {l_c1}}},
                {{"buffer": 0, "byteOffset": {o_img}, "byteLength": {l_img}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-2,-1,0], "max": [-0.5,1,0]}},
                {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}},
                {{"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"}},
                {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.5,-1,0], "max": [2,1,0]}},
                {{"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"}}
            ],
            "images": [{{"bufferView": 5, "mimeType": "image/png"}}],
            "samplers": [{{"wrapS": 10497, "wrapT": 33648, "magFilter": 9729, "minFilter": 9987}}],
            "textures": [{{"source": 0, "sampler": 0}}],
            "materials": [
                {{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}, "baseColorFactor": [1.0, 0.0, 0.5, 1.0]}}}},
                {{"pbrMetallicRoughness": {{"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}}}
            ],
            "meshes": [{{
                "primitives": [
                    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}},
                    {{"attributes": {{"POSITION": 3, "COLOR_0": 4}}, "material": 1}}
                ]
            }}],
            "nodes": [
                {{"translation": [2.0, 3.0, -10.0], "children": [1]}},
                {{"mesh": 0}}
            ],
            "scenes": [{{"nodes": [0]}}],
            "scene": 0
        }}"#,
        bin.len()
    );
    pack_glb_bytes(&json, bin)
}

fn build_quad_glb_bytes(
    z_gltf: f32,
    half_extent: f32,
    base_color: [f32; 4],
    alpha_mode: &str,
) -> Vec<u8> {
    let mut bin = Vec::new();
    let e = half_extent;
    let pos = [
        [-e, -e, z_gltf],
        [e, -e, z_gltf],
        [e, e, z_gltf],
        [-e, e, z_gltf],
    ];
    let nrm = [[0.0, 0.0, 1.0]; 4];
    let idx = [0u32, 1, 2, 0, 2, 3];
    let (o_p, l_p) = push_vec3s(&mut bin, &pos);
    let (o_n, l_n) = push_vec3s(&mut bin, &nrm);
    let (o_i, l_i) = push_u32s(&mut bin, &idx);
    let json = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {o_p}, "byteLength": {l_p}}},
                {{"buffer": 0, "byteOffset": {o_n}, "byteLength": {l_n}}},
                {{"buffer": 0, "byteOffset": {o_i}, "byteLength": {l_i}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [{}, {}, {z_gltf}], "max": [{}, {}, {z_gltf}]}},
                {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"}},
                {{"bufferView": 2, "componentType": 5125, "count": 6, "type": "SCALAR"}}
            ],
            "materials": [{{
                "alphaMode": "{alpha_mode}",
                "pbrMetallicRoughness": {{"baseColorFactor": [{}, {}, {}, {}]}}
            }}],
            "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1}}, "indices": 2, "material": 0}}]}}],
            "nodes": [{{"mesh": 0}}],
            "scenes": [{{"nodes": [0]}}],
            "scene": 0
        }}"#,
        bin.len(),
        -e,
        -e,
        e,
        e,
        base_color[0],
        base_color[1],
        base_color[2],
        base_color[3]
    );
    pack_glb_bytes(&json, bin)
}

#[test]
fn test_glb_loader_preserves_node_trs_multi_primitive_materials_and_non_indexed() {
    use splat_render::{CameraPose, HybridRenderer, HybridShading};

    let tmp_dir = std::env::temp_dir().join("splat_render_multi_prim_glb_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    std::fs::write(obj_dir.join("multi.glb"), build_multi_prim_glb_bytes()).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 500.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "objects": [{
                "id": "multi_obj",
                "label": "prop",
                "glb_file": "objects/multi.glb",
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.shading = HybridShading::Unlit;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load multi-primitive GLB scene");

    let summary = hybrid
        .glb_mesh_summary("objects/multi.glb")
        .expect("mesh summary present");
    assert_eq!(summary.primitives.len(), 2);
    // Parent node translation [2, 3, -10] glTF -> [2, -3, 10] OpenCV; child x in [-2, 2], y in [-1, 1]
    assert_eq!(summary.bounds_min, [0.0, -4.0, 10.0]);
    assert_eq!(summary.bounds_max, [4.0, -2.0, 10.0]);

    let p0 = &summary.primitives[0];
    assert_eq!(p0.vertex_count, 3);
    assert_eq!(p0.index_count, 3);
    assert_eq!(p0.wire_index_count, 6);
    assert_eq!(p0.triangle_count, 1);
    assert!(p0.has_texture);
    assert_eq!(p0.base_color_factor, [1.0, 0.0, 0.5, 1.0]);
    assert_eq!(p0.first_normal_cv, [0.0, -1.0, 0.0]);

    let p1 = &summary.primitives[1];
    assert_eq!(p1.vertex_count, 3);
    assert_eq!(p1.index_count, 3);
    assert_eq!(p1.wire_index_count, 6);
    assert_eq!(p1.triangle_count, 1);
    assert!(!p1.has_texture);
    assert_eq!(p1.first_normal_cv, [0.0, -1.0, 0.0]);

    // Render straight at the translated mesh center [2.0, -3.0, 10.0] and confirm both primitives render distinctly.
    let pose = CameraPose {
        position: [2.0, -3.0, 2.0],
        target: [2.0, -3.0, 10.0],
        fov_deg: 45.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render multi-prim GLB");
    let red_px = &rgba[((64 * 128) + 40) * 4..((64 * 128) + 40) * 4 + 4];
    let blue_px = &rgba[((64 * 128) + 88) * 4..((64 * 128) + 88) * 4 + 4];
    assert!(
        red_px[0] > 180 && red_px[1] < 20 && red_px[2] < 20,
        "expected prim 0 textured red triangle on left, got {red_px:?}"
    );
    assert!(
        blue_px[2] > 180 && blue_px[0] < 20 && blue_px[1] < 20,
        "expected prim 1 COLOR_0 blue triangle on right, got {blue_px:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_wireframe_renders_at_transformed_instance_pose_without_selection() {
    use splat_render::{CameraPose, HybridRenderer};

    let tmp_dir = std::env::temp_dir().join("splat_render_transformed_wireframe_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    let glb = build_quad_glb_bytes(0.0, 1.0, [0.8, 0.8, 0.8, 1.0], "OPAQUE");
    std::fs::write(obj_dir.join("inst.glb"), glb).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "instances": [{
                "id": "inst_off_origin",
                "label": "box",
                "hero_glb": "objects/inst.glb",
                "position_cv": [3.0, 0.0, 8.0],
                "scale": [1.0, 1.0, 1.0],
                "depth_m": 8.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.wireframe = true;
    hybrid.selected_id = None;
    hybrid.effects.lights.clear();
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load instanced wireframe scene");

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 8.0],
        fov_deg: 60.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render wireframe");

    let count_lit_in = |x0: usize, x1: usize, y0: usize, y1: usize| -> usize {
        let mut count = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let off = (y * 128 + x) * 4;
                if rgba[off] > 40 || rgba[off + 1] > 40 || rgba[off + 2] > 40 {
                    count += 1;
                }
            }
        }
        count
    };
    let right_lit = count_lit_in(82, 126, 36, 92);
    let origin_lit = count_lit_in(50, 78, 48, 80);
    assert!(
        right_lit > 20,
        "expected wireframe pixels at translated instance region, got {right_lit}"
    );
    assert_eq!(
        origin_lit, 0,
        "wireframe must not render at world origin when instance is translated"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_lit_mode_responds_to_dynamic_point_light() {
    use splat_render::{CameraPose, HybridRenderer, HybridShading, HybridViewMode, LightEmitter};

    let tmp_dir = std::env::temp_dir().join("splat_render_lit_point_light_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    let glb = build_quad_glb_bytes(-10.0, 3.0, [0.2, 0.2, 0.2, 1.0], "OPAQUE");
    std::fs::write(obj_dir.join("wall.glb"), glb).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "objects": [{
                "id": "wall_0",
                "label": "wall",
                "glb_file": "objects/wall.glb",
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.view_mode = HybridViewMode::Meshes;
    hybrid.shading = HybridShading::Lit;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load lit wall scene");

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };
    let unlit_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render baseline lit mesh with no dynamic lights");

    // Place a bright warm point light off to the right edge so its halo billboard never overlaps center pixel (64, 64).
    hybrid.effects.lights.push(LightEmitter {
        id: "warm_pt".to_string(),
        kind: "lantern".to_string(),
        preset: "lantern_flicker".to_string(),
        position_cv: [4.0, 0.0, 8.5],
        color_rgb: [1.0, 0.15, 0.05],
        radius_m: 2.0,
        intensity: 4.0,
        amplitude: 0.0,
        speed: 1.0,
        phase: 0.0,
        halo_size: 0.5,
        cone: false,
        cone_length_m: 0.0,
        cone_angle_rad: 0.2,
        cone_yaw_deg: 0.0,
        cone_pitch_deg: 0.0,
        ray_intensity: 0.0,
        ray_speed: 1.0,
        enabled: true,
        source_label: "test".to_string(),
    });
    let lit_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render lit mesh with dynamic point light");

    let c = (64 * 128 + 64) * 4;
    let base_px = &unlit_rgba[c..c + 4];
    let lit_px = &lit_rgba[c..c + 4];
    assert!(
        lit_px[0] > base_px[0].saturating_add(30),
        "expected dynamic warm point light to strictly brighten red channel: base={base_px:?} lit={lit_px:?}"
    );
    assert!(
        lit_px[0] > lit_px[2].saturating_add(20),
        "expected warm light red boost to exceed blue channel: lit={lit_px:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_blended_mesh_does_not_occlude_opaque_mesh_behind() {
    use splat_render::{CameraPose, HybridRenderer, HybridShading, HybridViewMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_blend_depth_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    // Front semi-transparent red mesh at z_gltf=-8 (OpenCV z=8), back opaque green mesh at z_gltf=-12 (OpenCV z=12).
    std::fs::write(
        obj_dir.join("front.glb"),
        build_quad_glb_bytes(-8.0, 2.5, [1.0, 0.0, 0.0, 0.2], "BLEND"),
    )
    .unwrap();
    std::fs::write(
        obj_dir.join("back.glb"),
        build_quad_glb_bytes(-12.0, 4.0, [0.0, 1.0, 0.0, 1.0], "OPAQUE"),
    )
    .unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    // Deliberately list the blended front mesh BEFORE the opaque back mesh to verify separate blend pass ordering.
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "objects": [
                { "id": "front_glass", "label": "glass", "glb_file": "objects/front.glb", "depth_m": 8.0, "display": "mesh" },
                { "id": "back_wall", "label": "wall", "glb_file": "objects/back.glb", "depth_m": 12.0, "display": "mesh" }
            ]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.view_mode = HybridViewMode::Meshes;
    hybrid.shading = HybridShading::Unlit;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load blended + opaque scene");

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render blend depth scene");
    let c = (64 * 128 + 64) * 4;
    let center = &rgba[c..c + 4];
    assert!(
        center[1] > 180 && center[0] > 35 && center[0] < 160,
        "expected opaque green to shine through alpha=0.2 red glass, got {center:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_blended_mesh_stays_visible_over_farther_street_splat() {
    use splat_render::{CameraPose, HybridRenderer, HybridShading, HybridViewMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_blend_over_splat_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // Front semi-transparent red mesh at z_gltf=-8 (OpenCV z=8).
    std::fs::write(
        obj_dir.join("windshield.glb"),
        build_quad_glb_bytes(-8.0, 2.5, [1.0, 0.0, 0.0, 0.3], "BLEND"),
    )
    .unwrap();

    // Farther opaque green street splat at OpenCV z=12 covering the center pixel.
    write_test_3dgs_ply(
        &[[0.0, 0.0, 12.0]],
        &[[4.0, 4.0, 0.1]],
        &[[0.0, 1.0, 0.0]],
        &[0.99],
        (128, 128, 128.0),
        &tmp_dir.join("street.ply"),
    );

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "street_rev": 1,
            "street_ply": "street.ply",
            "camera": { "fov_y_deg": 45.0, "focal_px": 128.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "objects": [
                { "id": "windshield", "label": "glass", "glb_file": "objects/windshield.glb", "depth_m": 8.0, "display": "mesh" }
            ]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid.view_mode = HybridViewMode::Hybrid;
    hybrid.shading = HybridShading::Unlit;
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load blended mesh over street splat scene");

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };
    let rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("render blend over splat scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let c = (64 * 128 + 64) * 4;
    let center = &rgba[c..c + 4];
    assert!(
        center[1] > 140 && center[0] > 50 && center[0] < 160,
        "expected alpha=0.3 red mesh to composite over farther green street splat, got {center:?}"
    );
}

fn build_box_glb_bytes(lo_gltf: [f32; 3], hi_gltf: [f32; 3]) -> Vec<u8> {
    let [x0, y0, z0] = lo_gltf;
    let [x1, y1, z1] = hi_gltf;
    let pos = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let idx: [u32; 36] = [
        0, 1, 2, 0, 2, 3, // back
        4, 6, 5, 4, 7, 6, // front
        0, 4, 5, 0, 5, 1, // bottom
        3, 2, 6, 3, 6, 7, // top
        0, 3, 7, 0, 7, 4, // left
        1, 5, 6, 1, 6, 2, // right
    ];
    let mut bin = Vec::new();
    let (o_p, l_p) = push_vec3s(&mut bin, &pos);
    let (o_i, l_i) = push_u32s(&mut bin, &idx);
    let json = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {o_p}, "byteLength": {l_p}}},
                {{"buffer": 0, "byteOffset": {o_i}, "byteLength": {l_i}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [{x0}, {y0}, {z0}], "max": [{x1}, {y1}, {z1}]}},
                {{"bufferView": 1, "componentType": 5125, "count": 36, "type": "SCALAR"}}
            ],
            "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
            "nodes": [{{"mesh": 0}}],
            "scenes": [{{"nodes": [0]}}],
            "scene": 0
        }}"#,
        bin.len()
    );
    pack_glb_bytes(&json, bin)
}

fn build_l_shape_glb_bytes() -> Vec<u8> {
    // In glTF Y-up (mapped to OpenCV via y_cv = -y_gltf, z_cv = -z_gltf):
    //   vertical arm:   x in [-1.0, -0.2], y_gltf in [-1.0, 1.0] -> y_cv in [-1.0, 1.0]
    //   horizontal arm: x in [-0.2, 1.0],  y_gltf in [-1.0, -0.2] -> y_cv in [0.2, 1.0]
    //   empty corner:   x in [-0.2, 1.0],  y_gltf in [-0.2, 1.0] -> y_cv in [-1.0, 0.2]
    let pos = [
        // Vertical arm quad
        [-1.0, -1.0, 0.0],
        [-0.2, -1.0, 0.0],
        [-0.2, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        // Horizontal arm quad
        [-0.2, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, -0.2, 0.0],
        [-0.2, -0.2, 0.0],
    ];
    let idx: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let mut bin = Vec::new();
    let (o_p, l_p) = push_vec3s(&mut bin, &pos);
    let (o_i, l_i) = push_u32s(&mut bin, &idx);
    let json = format!(
        r#"{{
            "asset": {{"version": "2.0"}},
            "buffers": [{{"byteLength": {}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {o_p}, "byteLength": {l_p}}},
                {{"buffer": 0, "byteOffset": {o_i}, "byteLength": {l_i}}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]}},
                {{"bufferView": 1, "componentType": 5125, "count": 12, "type": "SCALAR"}}
            ],
            "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}],
            "nodes": [{{"mesh": 0}}],
            "scenes": [{{"nodes": [0]}}],
            "scene": 0
        }}"#,
        bin.len()
    );
    pack_glb_bytes(&json, bin)
}

#[test]
fn test_front_anchored_length_stretch_pins_bounds_min_z() {
    use splat_render::{CameraPose, HybridRenderer};

    let tmp_dir = std::env::temp_dir().join("splat_render_front_anchor_stretch_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // glTF z in [-6.0, -4.0] maps to OpenCV z in [4.0, 6.0].
    std::fs::write(
        obj_dir.join("box.glb"),
        build_box_glb_bytes([-1.0, -1.0, -6.0], [1.0, 1.0, -4.0]),
    )
    .unwrap();
    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "objects": [{
                "id": "box_0",
                "label": "car",
                "glb_file": "objects/box.glb",
                "depth_m": 5.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load box scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        (hybrid.items[0].z_front - 4.0).abs() < 1e-4,
        "missing z_front must anchor at mesh.bounds_min[2]=4.0, got {}",
        hybrid.items[0].z_front
    );

    hybrid.items[0].length_factor = 1.5;
    let (w_lo, w_hi) = hybrid.item_world_bounds(&hybrid.items[0]);
    assert!(
        (w_lo[2] - 4.0).abs() < 1e-4,
        "front face min[2] must stay pinned at 4.0, got {w_lo:?}"
    );
    assert!(
        (w_hi[2] - 7.0).abs() < 1e-4,
        "back face max[2] must extend to 7.0, got {w_hi:?}"
    );

    // Side ray at z = 6.8 must hit the stretched box tail.
    let side_pose = CameraPose {
        position: [5.0, 0.0, 6.8],
        target: [0.0, 0.0, 6.8],
        fov_deg: 45.0,
    };
    assert_eq!(
        hybrid
            .pick_object(&side_pose, (640, 480), [0.5, 0.5])
            .as_deref(),
        Some("box_0")
    );
}

#[test]
fn test_pick_object_triangle_precision_and_mode_gating() {
    use glam::{Mat4, Vec3, Vec4};
    use splat_render::{CameraPose, HybridRenderer, HybridViewMode, ObjectDisplayMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_l_shape_pick_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    std::fs::write(obj_dir.join("l_shape.glb"), build_l_shape_glb_bytes()).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "instances": [{
                "id": "l_shape_0",
                "label": "prop",
                "hero_glb": "objects/l_shape.glb",
                "position_cv": [0.0, 0.0, 10.0],
                "scale": [2.0, 1.0, 1.5],
                "yaw_deg": 35.0,
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load L-shape scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let model = Mat4::from_translation(Vec3::new(0.0, 0.0, 10.0))
        * Mat4::from_rotation_y(35.0_f32.to_radians())
        * Mat4::from_scale(Vec3::new(2.0, 1.0, 1.5));
    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };
    let size = (640, 480);
    let vp = HybridRenderer::view_proj_matrix(&pose, size.0, size.1);
    let project_local = |local_cv: [f32; 3]| -> ([f32; 3], [f32; 2]) {
        let world = model.transform_point3(Vec3::from_array(local_cv));
        let clip: Vec4 = vp * world.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        (world.to_array(), [ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5])
    };

    let (_, vert_arm_xy) = project_local([-0.6, -0.5, 0.0]);
    let (_, horiz_arm_xy) = project_local([0.5, 0.6, 0.0]);
    let (empty_corner_world, empty_corner_xy) = project_local([0.5, -0.5, 0.0]);

    let (w_lo, w_hi) = hybrid.item_world_bounds(&hybrid.items[0]);
    for axis in 0..3 {
        assert!(
            empty_corner_world[axis] >= w_lo[axis] && empty_corner_world[axis] <= w_hi[axis],
            "empty corner {empty_corner_world:?} must lie inside world AABB {w_lo:?}..{w_hi:?}"
        );
    }

    hybrid.selected_id = Some("l_shape_0".to_string());
    assert_eq!(
        hybrid.pick_object(&pose, size, vert_arm_xy).as_deref(),
        Some("l_shape_0"),
        "ray hitting rotated vertical arm must pick l_shape_0"
    );
    assert_eq!(
        hybrid.pick_object(&pose, size, horiz_arm_xy).as_deref(),
        Some("l_shape_0"),
        "ray hitting rotated horizontal arm must pick l_shape_0"
    );
    assert_eq!(
        hybrid.pick_object(&pose, size, empty_corner_xy),
        None,
        "ray through empty concave AABB corner must miss"
    );
    assert!(hybrid.project_active_tag(&pose, size).is_some());
    assert_eq!(hybrid.overlay_line_count(), 24);

    // Meshes mode keeps picking, tag, and AABB overlay active.
    hybrid.view_mode = HybridViewMode::Meshes;
    assert_eq!(
        hybrid.pick_object(&pose, size, vert_arm_xy).as_deref(),
        Some("l_shape_0")
    );
    assert!(hybrid.project_active_tag(&pose, size).is_some());
    assert_eq!(hybrid.overlay_line_count(), 24);

    // Street & Fused view modes gate picking, tag, and object AABB lines.
    for mode in [HybridViewMode::Street, HybridViewMode::Fused] {
        hybrid.view_mode = mode;
        assert_eq!(
            hybrid.pick_object(&pose, size, vert_arm_xy),
            None,
            "view_mode={mode:?} must disable object picking"
        );
        assert!(
            hybrid.project_active_tag(&pose, size).is_none(),
            "view_mode={mode:?} must hide active tag"
        );
        assert_eq!(
            hybrid.overlay_line_count(),
            0,
            "view_mode={mode:?} must hide object AABB lines"
        );
    }

    // Splat & Off display modes gate picking, tag, and object AABB lines even in Hybrid mode.
    hybrid.view_mode = HybridViewMode::Hybrid;
    for disp in [ObjectDisplayMode::Splat, ObjectDisplayMode::Off] {
        hybrid.items[0].display = disp;
        assert_eq!(
            hybrid.pick_object(&pose, size, vert_arm_xy),
            None,
            "display={disp:?} must disable object picking"
        );
        assert!(
            hybrid.project_active_tag(&pose, size).is_none(),
            "display={disp:?} must hide active tag"
        );
        assert_eq!(
            hybrid.overlay_line_count(),
            0,
            "display={disp:?} must hide object AABB lines"
        );
    }
}

fn make_water_test_spv1(
    means: Vec<[f32; 3]>,
    colors_lin: Vec<[f32; 3]>,
    opacities: Vec<f32>,
    layer_flags: Vec<u32>,
) -> splat_core::Spv1Scene {
    let n = means.len();
    let scales = vec![[0.25, 0.25, 0.05]; n];
    let quats = vec![[1.0, 0.0, 0.0, 0.0]; n];
    let mut spv = make_test_spv1(
        &means,
        &scales,
        &quats,
        &colors_lin,
        &opacities,
        (128, 128, 128.0),
    );
    spv.layer_flags = layer_flags;
    spv
}

#[test]
fn test_water_shader_isolates_masked_pixels_below_horizon() {
    use splat_render::{CameraPose, SplatWaterUniforms};

    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_clear_color(wgpu::Color::BLACK);

    // Both splats sit strictly below horizon (world_pos.y > 0 in OpenCV +Y down).
    // With focal=128, img=128x128, z=4.0:
    //   x=-1.0, y=0.5 -> fx_uv = (0.25, 0.625) (left half, unmasked flow_map.a = 0)
    //   x=+1.0, y=0.5 -> fx_uv = (0.75, 0.625) (right half, masked flow_map.a = 255)
    let spv = make_water_test_spv1(
        vec![[-1.0, 0.5, 4.0], [1.0, 0.5, 4.0]],
        vec![[0.85, 0.85, 0.9], [0.85, 0.85, 0.9]],
        vec![0.99, 0.99],
        vec![0, 0],
    );
    renderer.upload_spv1(&device, &queue, &spv);

    // 4x2 RGBA flow map: left half transparent [128,128,0,0], right half masked [255,128,200,255].
    let mut flow_rgba = vec![0u8; 4 * 2 * 4];
    for y in 0..2 {
        for x in 0..4 {
            let off = (y * 4 + x) * 4;
            if x < 2 {
                flow_rgba[off..off + 4].copy_from_slice(&[128, 128, 0, 0]);
            } else {
                flow_rgba[off..off + 4].copy_from_slice(&[255, 128, 200, 255]);
            }
        }
    }
    renderer.upload_flow_map_rgba(&device, &queue, &flow_rgba, 4, 2);

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 4.0],
        fov_deg: (2.0 * (64.0_f32 / 128.0).atan()).to_degrees(),
    };
    let size = (128u32, 128u32);

    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: false,
        mode: 1,
        speed: 2.0,
        amplitude: 1.5,
        advection_blend: 0.75,
        shimmer: 0.5,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 128.0,
        img_w: 128.0,
        img_h: 128.0,
    });
    let img_off = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("render water off");

    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 1,
        speed: 2.0,
        amplitude: 1.5,
        advection_blend: 0.75,
        shimmer: 0.5,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 128.0,
        img_w: 128.0,
        img_h: 128.0,
    });
    let img_t0 = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("render water t=0");

    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 1,
        speed: 2.0,
        amplitude: 1.5,
        advection_blend: 0.75,
        shimmer: 0.5,
        loop_duration_s: 4.0,
        time_s: 1.0,
        focal_px: 128.0,
        img_w: 128.0,
        img_h: 128.0,
    });
    let img_t1 = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("render water t=1");

    // Left half (non-water, below horizon) must be pixel-identical across off, t=0, t=1.
    let mut right_diff_off_t0 = 0usize;
    let mut right_diff_t0_t1 = 0usize;
    for y in 0..size.1 as usize {
        for x in 0..size.0 as usize {
            let off = (y * size.0 as usize + x) * 4;
            let p_off = &img_off[off..off + 4];
            let p_t0 = &img_t0[off..off + 4];
            let p_t1 = &img_t1[off..off + 4];
            if x < 64 {
                assert_eq!(
                    p_off, p_t0,
                    "unmasked left pixel ({x},{y}) changed when water enabled"
                );
                assert_eq!(
                    p_off, p_t1,
                    "unmasked left pixel ({x},{y}) changed between t=0 and t=1"
                );
            } else {
                if p_off != p_t0 {
                    right_diff_off_t0 += 1;
                }
                if p_t0 != p_t1 {
                    right_diff_t0_t1 += 1;
                }
            }
        }
    }
    assert!(
        right_diff_off_t0 > 20,
        "masked right half must visibly change when rippling_river enabled (diff={right_diff_off_t0})"
    );
    assert!(
        right_diff_t0_t1 > 20,
        "masked right half must visibly animate from t=0 to t=1 (diff={right_diff_t0_t1})"
    );

    // Also verify calm_lake preset (mode=0) animates masked right half without touching left half.
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 0,
        speed: 2.0,
        amplitude: 1.5,
        advection_blend: 0.75,
        shimmer: 0.8,
        loop_duration_s: 4.0,
        time_s: 0.5,
        focal_px: 128.0,
        img_w: 128.0,
        img_h: 128.0,
    });
    let img_lake = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("render calm_lake");
    let mut lake_right_diff = 0usize;
    for y in 0..size.1 as usize {
        for x in 0..size.0 as usize {
            let off = (y * size.0 as usize + x) * 4;
            if x < 64 {
                assert_eq!(
                    &img_off[off..off + 4],
                    &img_lake[off..off + 4],
                    "calm_lake must not modify unmasked left pixel ({x},{y})"
                );
            } else if img_off[off..off + 4] != img_lake[off..off + 4] {
                lake_right_diff += 1;
            }
        }
    }
    assert!(
        lake_right_diff > 20,
        "calm_lake must visibly animate masked right half (diff={lake_right_diff})"
    );
}

#[test]
fn test_waterfall_phase_b_splat_hidden_outside_mask_and_fades_in_mask() {
    use splat_render::{CameraPose, SplatWaterUniforms};

    let (device, queue) = headless_device_queue();
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_clear_color(wgpu::Color::BLACK);

    // Single layer_flag == 2u (waterfall phase-B) splat centered at (0, 0, 4).
    let spv = make_water_test_spv1(
        vec![[0.0, 0.0, 4.0]],
        vec![[0.9, 0.9, 1.0]],
        vec![0.99],
        vec![2],
    );
    renderer.upload_spv1(&device, &queue, &spv);

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 4.0],
        fov_deg: (2.0 * (32.0_f32 / 64.0).atan()).to_degrees(),
    };
    let size = (64u32, 64u32);
    let max_luma = |buf: &[u8]| -> u8 {
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0].max(px[1]).max(px[2]))
            .max()
            .unwrap_or(0)
    };

    // Masked flow map [128, 128, 0, 255] (zero velocity so splat stays centered during fade check).
    renderer.upload_flow_map_rgba(&device, &queue, &[128, 128, 0, 255], 1, 1);

    // 1. Water disabled -> phase-B splat must be completely hidden.
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: false,
        mode: 2,
        speed: 1.0,
        amplitude: 0.5,
        advection_blend: 1.0,
        shimmer: 0.0,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let off = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("phase-b disabled");
    assert_eq!(
        max_luma(&off),
        0,
        "phase-B splat must be hidden when water disabled"
    );

    // 2. Water enabled with waterfall_cascade, t=0.0 -> phi=0.5 -> fade=1.0 (peak visible).
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 2,
        speed: 1.0,
        amplitude: 0.5,
        advection_blend: 1.0,
        shimmer: 0.0,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let peak = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("phase-b peak");
    let peak_luma = max_luma(&peak);
    assert!(
        peak_luma > 180,
        "phase-B splat must be brightly visible at phi=0.5 (t=0.0), got luma={peak_luma}"
    );

    // 3. t=1.0 -> phi=0.75 -> fade=0.5 (half faded).
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 2,
        speed: 1.0,
        amplitude: 0.5,
        advection_blend: 1.0,
        shimmer: 0.0,
        loop_duration_s: 4.0,
        time_s: 1.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let mid = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("phase-b mid");
    let mid_luma = max_luma(&mid);
    assert!(
        mid_luma > 60 && mid_luma < peak_luma - 40,
        "phase-B splat must fade at phi=0.75 (t=1.0): peak={peak_luma}, mid={mid_luma}"
    );

    // 4. t=2.0 -> phi=0.0 -> fade=0.0 (hidden).
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 2,
        speed: 1.0,
        amplitude: 0.5,
        advection_blend: 1.0,
        shimmer: 0.0,
        loop_duration_s: 4.0,
        time_s: 2.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let zero = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("phase-b zero");
    assert_eq!(
        max_luma(&zero),
        0,
        "phase-B splat must fade to 0 at phi=0.0 (t=2.0)"
    );

    // 5. Clear flow map (alpha = 0) at peak t=0.0 -> hidden outside mask.
    renderer.clear_flow_map(&device, &queue);
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 2,
        speed: 1.0,
        amplitude: 0.5,
        advection_blend: 1.0,
        shimmer: 0.0,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let unmasked = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, size)
        .expect("phase-b unmasked");
    assert_eq!(
        max_luma(&unmasked),
        0,
        "phase-B splat must be hidden when flow_map.a == 0"
    );
}

#[test]
fn test_water_skips_object_splat_and_hybrid_lazy_loads_flow_and_phase_b() {
    use splat_render::{CameraPose, HybridRenderer, SplatWaterUniforms};

    let (device, queue) = headless_device_queue();

    // 1. layer_flag == 1u (object splat) must NOT be displaced/tinted by water even inside mask.
    let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_clear_color(wgpu::Color::BLACK);
    let spv = make_water_test_spv1(
        vec![[0.0, 0.5, 4.0]],
        vec![[0.9, 0.9, 0.9]],
        vec![0.99],
        vec![1],
    );
    renderer.upload_spv1(&device, &queue, &spv);
    renderer.upload_flow_map_rgba(&device, &queue, &[255, 128, 220, 255], 1, 1);
    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 4.0],
        fov_deg: (2.0 * (32.0_f32 / 64.0).atan()).to_degrees(),
    };
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: false,
        mode: 1,
        speed: 2.0,
        amplitude: 2.0,
        advection_blend: 1.0,
        shimmer: 0.9,
        loop_duration_s: 4.0,
        time_s: 0.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let obj_off = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, (64, 64))
        .expect("object water off");
    renderer.set_water_uniforms(SplatWaterUniforms {
        enabled: true,
        mode: 1,
        speed: 2.0,
        amplitude: 2.0,
        advection_blend: 1.0,
        shimmer: 0.9,
        loop_duration_s: 4.0,
        time_s: 1.0,
        focal_px: 64.0,
        img_w: 64.0,
        img_h: 64.0,
    });
    let obj_on = renderer
        .render_offscreen_pose_rgba(&device, &queue, &pose, (64, 64))
        .expect("object water on");
    assert_eq!(
        obj_off, obj_on,
        "object splat (layer_flag == 1) must be untouched by water FX"
    );

    // 2. HybridRenderer lazily loads phase_b_ply ONLY when water enabled && waterfall_cascade,
    //    and lazily loads/reloads flow_map.png keyed by (path, flow_map_rev).
    let tmp_dir = std::env::temp_dir().join("splat_render_hybrid_lazy_water_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    write_test_3dgs_ply(
        &[[0.0, 0.5, 4.0]],
        &[[1.5, 1.5, 0.1]],
        &[[0.2, 0.5, 0.9]],
        &[0.99],
        (64, 64, 64.0),
        &tmp_dir.join("street.ply"),
    );
    write_test_3dgs_ply(
        &[[0.0, 0.0, 4.0]],
        &[[1.5, 1.5, 0.1]],
        &[[0.95, 0.95, 1.0]],
        &[0.99],
        (64, 64, 64.0),
        &tmp_dir.join("phase_b.ply"),
    );

    // Write transparent flow_map.png initially (mask=0)
    let mut flow_img = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 0, 0]));
    flow_img.save(tmp_dir.join("flow_map.png")).unwrap();

    std::fs::write(
        tmp_dir.join("scene.json"),
        r#"{
            "schema_version": 1,
            "street_ply": "street.ply",
            "camera": { "fov_y_deg": 45.0, "focal_px": 64.0, "image_hw": [64, 64], "pivot_depth_m": 4.0 }
        }"#,
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("effects.json"),
        r#"{
            "schema_version": 1,
            "water": {
                "enabled": true,
                "preset": "rippling_river",
                "flow_map_file": "flow_map.png",
                "phase_b_ply": "phase_b.ply",
                "speed": 1.0,
                "amplitude": 1.2,
                "advection_blend": 1.0,
                "shimmer": 0.4
            }
        }"#,
    )
    .unwrap();

    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid
        .load_scene_json(&device, &queue, &tmp_dir.join("scene.json"))
        .expect("load lazy water scene");
    assert!(
        !hybrid.has_phase_b_loaded(),
        "load_scene_json must NOT eagerly load phase_b_ply"
    );

    // Still rippling_river -> phase_b stays unloaded after render.
    let river_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("render river");
    assert!(
        !hybrid.has_phase_b_loaded(),
        "phase_b_ply must not load while preset is rippling_river"
    );

    // Overwrite flow_map.png with mask=255 and bump flow_map_rev -> reload picks it up.
    flow_img = image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 128, 220, 255]));
    flow_img.save(tmp_dir.join("flow_map.png")).unwrap();
    hybrid.flow_map_rev = 1;
    let river_masked = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("render river masked");
    assert_ne!(
        river_rgba, river_masked,
        "bumping flow_map_rev must reload flow_map.png and animate river"
    );

    // Switch preset to waterfall_cascade -> phase_b lazily loads and activates composed splats.
    hybrid.effects.water.preset = "waterfall_cascade".to_string();
    hybrid.anim_time_s = 0.0;
    let wf_peak = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("render waterfall peak");
    assert!(
        hybrid.has_phase_b_loaded(),
        "phase_b_ply must lazily load when enabled && waterfall_cascade"
    );
    let wf_luma: u8 = wf_peak
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| px[0].max(px[1]).max(px[2]))
        .max()
        .unwrap_or(0);
    assert!(
        wf_luma > 180,
        "waterfall peak should show bright phase-B splat, got luma={wf_luma}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_mist_planes_brighten_dark_scene_when_enabled() {
    use splat_render::{CameraPose, HybridRenderer};

    let mean_luma = |rgba: &[u8]| -> f32 {
        let pixels = rgba.as_chunks::<4>().0;
        let sum: f32 = pixels
            .iter()
            .map(|px| {
                0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
            })
            .sum();
        sum / pixels.len().max(1) as f32
    };

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 20.0],
        fov_deg: 45.0,
    };
    let size = (128, 128);

    hybrid.effects.mist.enabled = false;
    let mist_off = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, size)
        .expect("render mist off");

    hybrid.effects.mist.enabled = true;
    hybrid.effects.mist.density = 0.0;
    hybrid.effects.mist.depth_near_m = 5.0;
    hybrid.effects.mist.depth_far_m = 25.0;
    hybrid.effects.mist.color_rgb = [0.9, 0.92, 0.95];
    let mist_zero = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, size)
        .expect("render mist zero density");
    assert_eq!(
        mist_zero, mist_off,
        "mist with density=0.0 must match mist disabled"
    );

    hybrid.effects.mist.density = 0.8;
    let mist_on = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, size)
        .expect("render mist enabled");
    let luma_off = mean_luma(&mist_off);
    let luma_on = mean_luma(&mist_on);
    assert!(
        luma_on > luma_off + 10.0,
        "expected enabled mist to brighten dark scene by >10 luma: off={luma_off:.2}, on={luma_on:.2}"
    );
}

#[test]
fn test_light_fx_blades_headlight_only_and_full_yaw() {
    use splat_render::{beam_direction_cv, build_fx_geometry_for_test, CameraPose, LightEmitter};

    let make_light = |id: &str, kind: &str, preset: &str, yaw_deg: f32| LightEmitter {
        id: id.to_string(),
        kind: kind.to_string(),
        preset: preset.to_string(),
        position_cv: [0.0, 0.0, 20.0],
        color_rgb: [1.0, 0.9, 0.7],
        radius_m: 1.0,
        intensity: 1.5,
        amplitude: 0.15,
        speed: 1.0,
        phase: 0.0,
        halo_size: 3.2,
        cone: true,
        cone_length_m: 11.0,
        cone_angle_rad: 0.42,
        cone_yaw_deg: yaw_deg,
        cone_pitch_deg: 0.0,
        ray_intensity: 1.25,
        ray_speed: 1.0,
        enabled: true,
        source_label: "test".to_string(),
    };
    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 20.0],
        fov_deg: 45.0,
    };

    let hl = make_light("hl", "headlight", "headlight_flare", 0.0);
    let sl = make_light("sl", "streetlight", "streetlight_shimmer", 0.0);

    let (hl_cones, hl_blades) =
        build_fx_geometry_for_test(std::slice::from_ref(&hl), &pose, 1.0, 1.0, 0.0, 4.0);
    let (sl_cones, sl_blades) = build_fx_geometry_for_test(&[sl], &pose, 1.0, 1.0, 0.0, 4.0);
    assert!(hl_cones > 0, "headlight must emit beam cones");
    assert!(hl_blades > 0, "headlight must emit crossed axial blades");
    assert!(sl_cones > 0, "streetlight must emit beam cones");
    assert_eq!(sl_blades, 0, "streetlight must emit ZERO axial blades");

    // Full ±180° yaw rotation for headlights (no ±75° clamp).
    let d0 = beam_direction_cv(&make_light("hl0", "headlight", "headlight_flare", 0.0));
    let d75 = beam_direction_cv(&make_light("hl75", "headlight", "headlight_flare", 75.0));
    let d150 = beam_direction_cv(&make_light("hl150", "headlight", "headlight_flare", 150.0));
    let d180 = beam_direction_cv(&make_light("hl180", "headlight", "headlight_flare", 180.0));
    let dm180 = beam_direction_cv(&make_light(
        "hlm180",
        "headlight",
        "headlight_flare",
        -180.0,
    ));
    assert!(
        d0[2] < -0.9,
        "0 deg headlight should point toward camera (-Z): {d0:?}"
    );
    assert!(
        d180[2] > 0.9,
        "180 deg headlight should point away (+Z): {d180:?}"
    );
    assert!(
        dm180[2] > 0.9,
        "-180 deg headlight should point away (+Z): {dm180:?}"
    );
    assert!(
        (d150[2] - d75[2]).abs() > 0.5,
        "headlight yaw must not clamp at 75 deg: d75={d75:?} d150={d150:?}"
    );
}

#[test]
fn test_lantern_prop_glow_pulses_with_light_boost() {
    use splat_render::{is_light_prop_type, HybridRenderer};

    for kw in [
        "lantern",
        "lamp",
        "light",
        "neon",
        "candle",
        "torch",
        "bulb",
        "chandelier",
        "glow",
        "headlight",
        "taillight",
    ] {
        assert!(is_light_prop_type(kw), "missing light prop keyword: {kw}");
        assert!(
            is_light_prop_type(&format!("Red {} Prop", kw.to_ascii_uppercase())),
            "case-insensitive substring match failed for: {kw}"
        );
    }
    assert!(!is_light_prop_type("car"));
    assert!(!is_light_prop_type("pine tree"));

    let tmp_dir = std::env::temp_dir().join("splat_render_lantern_glow_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    let glb_bytes =
        build_minimal_glb_bytes(&[[-2.0, -2.0, -10.0], [2.0, -2.0, -10.0], [0.0, 2.0, -10.0]]);
    std::fs::write(obj_dir.join("lantern.glb"), glb_bytes).unwrap();
    std::fs::write(
        tmp_dir.join("scene.json"),
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 128.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "instances": [{
                "id": "inst_lantern_0",
                "label": "paper lantern",
                "hero_glb": "objects/lantern.glb",
                "position_cv": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "tint_rgb": [0.75, 0.40, 0.20],
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid
        .load_scene_json(&device, &queue, &tmp_dir.join("scene.json"))
        .expect("load lantern scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let pose = hybrid.home_camera_pose();
    let mean_luma = |rgba: &[u8]| -> f32 {
        let pixels = rgba.as_chunks::<4>().0;
        let sum: f32 = pixels
            .iter()
            .map(|px| {
                0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
            })
            .sum();
        sum / pixels.len().max(1) as f32
    };

    hybrid.effects.light_boost = 0.2;
    let dim_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("render dim lantern");

    hybrid.effects.light_boost = 2.5;
    let bright_rgba = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("render bright lantern");

    let dim_luma = mean_luma(&dim_rgba);
    let bright_luma = mean_luma(&bright_rgba);
    assert!(
        bright_luma > dim_luma + 1.5,
        "expected lantern glow to brighten with light_boost: dim={dim_luma:.2}, bright={bright_luma:.2}"
    );
}

#[test]
fn test_light_selection_ring_and_pick_world_point_fallback() {
    use splat_render::{HybridRenderer, LightEmitter};

    let tmp_dir = std::env::temp_dir().join("splat_render_light_pick_ring_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    // Triangle at OpenCV z = 10.0 covering center of screen.
    let glb_bytes =
        build_minimal_glb_bytes(&[[-2.0, -2.0, -10.0], [2.0, -2.0, -10.0], [0.0, 2.0, -10.0]]);
    std::fs::write(obj_dir.join("panel.glb"), glb_bytes).unwrap();
    std::fs::write(
        tmp_dir.join("scene.json"),
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 128.0, "image_hw": [128, 128], "pivot_depth_m": 25.0 },
            "objects": [{
                "id": "panel_0",
                "label": "wall",
                "glb_file": "objects/panel.glb",
                "depth_m": 10.0,
                "display": "mesh"
            }]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &tmp_dir.join("scene.json"))
        .expect("load pick scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let baseline_lines = hybrid.overlay_line_count();
    hybrid.effects.lights.push(LightEmitter {
        id: "sel_l1".to_string(),
        kind: "lantern".to_string(),
        preset: "lantern_flicker".to_string(),
        position_cv: [0.0, 0.0, 12.0],
        color_rgb: [1.0, 0.5, 0.2],
        radius_m: 1.0,
        intensity: 1.0,
        amplitude: 0.2,
        speed: 1.0,
        phase: 0.0,
        halo_size: 2.5,
        cone: false,
        cone_length_m: 6.0,
        cone_angle_rad: 0.35,
        cone_yaw_deg: 0.0,
        cone_pitch_deg: 0.0,
        ray_intensity: 1.0,
        ray_speed: 1.0,
        enabled: true,
        source_label: "manual".to_string(),
    });
    assert_eq!(hybrid.overlay_line_count(), baseline_lines);

    hybrid.selected_light_id = Some("sel_l1".to_string());
    assert!(
        hybrid.overlay_line_count() >= baseline_lines + 32,
        "selecting a light must add circular ring overlay lines: before={baseline_lines}, after={}",
        hybrid.overlay_line_count()
    );

    let pose = hybrid.home_camera_pose();
    // Center hits mesh at z = 10.0.
    let hit = hybrid
        .pick_world_point(&pose, (128, 128), (64.0, 64.0))
        .expect("center should hit mesh");
    assert!(
        (hit[2] - 10.0).abs() < 0.2,
        "expected mesh hit at z=10.0, got {hit:?}"
    );
    // Corner misses mesh and falls back to z = pivot_depth_m = 25.0.
    let fallback = hybrid
        .pick_world_point(&pose, (128, 128), (4.0, 4.0))
        .expect("corner should fall back to pivot depth plane");
    assert!(
        (fallback[2] - 25.0).abs() < 0.2,
        "expected fallback hit at z=25.0, got {fallback:?}"
    );
    // Degenerate viewport returns None.
    assert!(hybrid
        .pick_world_point(&pose, (0, 128), (0.0, 0.0))
        .is_none());

    // Grazing horizon ray must clamp fallback distance rather than shooting to infinity.
    let grazing_pose = splat_render::CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [100.0, 0.0, 0.2],
        fov_deg: 45.0,
    };
    let grazing = hybrid
        .pick_world_point(&grazing_pose, (128, 128), (64.0, 64.0))
        .expect("grazing ray should return clamped fallback point");
    let dist = (grazing[0] * grazing[0] + grazing[1] * grazing[1] + grazing[2] * grazing[2]).sqrt();
    let max_t = (25.0_f32 * 4.0).clamp(40.0, 180.0);
    assert!(
        dist <= max_t + 1e-3 && (dist - 25.0).abs() < 0.25,
        "expected grazing fallback distance clamped to pivot depth 25.0 (<= {max_t}), got {dist} at {grazing:?}"
    );
}

#[test]
fn test_wind_sway_pivots_stagger_dual_axis_and_empty_filter() {
    use splat_render::{
        default_sway_params, is_default_wind_type, is_hanging_sway_type, is_object_wind_enabled,
        HybridRenderer, GROUND_SWAY_KEYWORDS, HANGING_SWAY_KEYWORDS,
    };

    assert_eq!(HANGING_SWAY_KEYWORDS.len(), 11);
    assert_eq!(GROUND_SWAY_KEYWORDS.len(), 12);
    for kw in HANGING_SWAY_KEYWORDS {
        assert!(is_hanging_sway_type(kw), "missing hanging keyword: {kw}");
        assert!(
            is_default_wind_type(&format!("Red {} Prop", kw.to_ascii_uppercase())),
            "hanging keyword not in default wind types: {kw}"
        );
    }
    for kw in GROUND_SWAY_KEYWORDS {
        assert!(
            !is_hanging_sway_type(kw),
            "ground keyword misclassified as hanging: {kw}"
        );
        assert!(
            is_default_wind_type(&format!("Tall {} Prop", kw.to_ascii_uppercase())),
            "ground keyword not in default wind types: {kw}"
        );
    }
    assert!(!is_default_wind_type("sedan"));

    // Golden-ratio stagger matches hybridHelpers.js defaultSwayParams(0) vs (1).
    let (a0, p0) = default_sway_params(0);
    let (a1, p1) = default_sway_params(1);
    assert!((a0 - 0.035).abs() < 1e-4 && p0.abs() < 1e-4);
    assert!((a1 - 0.049).abs() < 1e-4 && (p1 - 1.618).abs() < 1e-3);

    let tmp_dir = std::env::temp_dir().join("splat_render_wind_sway_parity_test");
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();
    let glb = build_minimal_glb_bytes(&[[-0.5, -1.0, -5.0], [0.5, -1.0, -5.0], [0.0, 1.0, -5.0]]);
    std::fs::write(obj_dir.join("prop.glb"), glb).unwrap();
    std::fs::write(
        tmp_dir.join("scene.json"),
        r#"{
            "schema_version": 1,
            "objects": [
                { "id": "obj_lantern_0", "label": "prop", "prompt": "hanging lantern", "glb_file": "objects/prop.glb", "depth_m": 5.0, "display": "mesh" },
                { "id": "obj_lantern_1", "label": "lantern", "glb_file": "objects/prop.glb", "depth_m": 5.0, "display": "mesh" },
                { "id": "obj_car_0", "label": "car", "glb_file": "objects/prop.glb", "depth_m": 5.0, "display": "mesh" }
            ],
            "instances": [
                { "id": "inst_tree_0", "label": "pine tree", "hero_glb": "objects/prop.glb", "position_cv": [2.0, 0.0, 8.0], "scale": [1.0, 1.0, 1.0], "depth_m": 8.0, "display": "mesh" }
            ]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid
        .load_scene_json(&device, &queue, &tmp_dir.join("scene.json"))
        .expect("load wind parity scene");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let l0 = hybrid
        .items
        .iter()
        .find(|i| i.id == "obj_lantern_0")
        .unwrap();
    let l1 = hybrid
        .items
        .iter()
        .find(|i| i.id == "obj_lantern_1")
        .unwrap();
    let car = hybrid.items.iter().find(|i| i.id == "obj_car_0").unwrap();
    let tree = hybrid.items.iter().find(|i| i.id == "inst_tree_0").unwrap();

    assert_eq!(
        l0.pivot, "top",
        "unique hanging lantern must resolve top pivot"
    );
    assert_eq!(
        tree.pivot, "bottom",
        "instanced ground tree must resolve bottom pivot"
    );
    assert!(is_object_wind_enabled(l0, None));
    assert!(is_object_wind_enabled(tree, None));
    assert!(!is_object_wind_enabled(car, None));

    // At same phase_rad, two lanterns stagger with distinct Z+X rotations.
    hybrid.effects.wind_sway = 1.0;
    hybrid.effects.wind_object_types = None;
    let phase = 0.8_f32;
    let (z0, x0) = hybrid.item_sway_angles_at(&l0.id, phase).unwrap();
    let (z1, x1) = hybrid.item_sway_angles_at(&l1.id, phase).unwrap();
    assert!(
        z0.abs() > 1e-4 && x0.abs() > 1e-4,
        "expected dual-axis Z+X sway on lantern 0, got ({z0}, {x0})"
    );
    assert!(
        (z0 - z1).abs() > 1e-3 && (x0 - x1).abs() > 1e-3,
        "expected staggered Z+X rotations: l0=({z0},{x0}) l1=({z1},{x1})"
    );
    assert_eq!(
        hybrid.item_sway_angles_at(&car.id, phase),
        Some((0.0, 0.0)),
        "car must not sway in Auto mode"
    );

    // Seamless periodic loop: phase 0 and TAU must match on both Z and X axes.
    for id in [&l0.id, &l1.id, &tree.id] {
        let (az0, ax0) = hybrid.item_sway_angles_at(id, 0.0).unwrap();
        let (az1, ax1) = hybrid
            .item_sway_angles_at(id, std::f32::consts::TAU)
            .unwrap();
        assert!(
            (az0 - az1).abs() < 1e-5 && (ax0 - ax1).abs() < 1e-5,
            "wind sway loop seam on {id}: t=0 ({az0}, {ax0}) != t=TAU ({az1}, {ax1})"
        );
    }

    // wind_sway == 0 yields identity rotation.
    hybrid.effects.wind_sway = 0.0;
    let m0 = hybrid.item_model_matrix_cols(&l0.id, phase).unwrap();
    let id = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for c in 0..4 {
        for r in 0..4 {
            assert!(
                (m0[c][r] - id[c][r]).abs() < 1e-6,
                "expected identity matrix when wind_sway == 0, got {m0:?}"
            );
        }
    }

    // wind_object_types = Some(vec![]) disables sway on ALL items.
    hybrid.effects.wind_sway = 1.5;
    hybrid.effects.wind_object_types = Some(Vec::new());
    for item in &hybrid.items {
        assert!(!is_object_wind_enabled(item, Some(&[])));
        assert_eq!(
            hybrid.item_sway_angles_at(&item.id, phase),
            Some((0.0, 0.0)),
            "empty wind_object_types must disable sway for {}",
            item.id
        );
    }
}

#[test]
fn test_hybrid_fused_splats_receives_flow_map_sync() {
    use splat_render::{CameraPose, HybridRenderer, HybridViewMode};

    let tmp_dir = std::env::temp_dir().join("splat_render_fused_flow_sync_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    write_test_3dgs_ply(
        &[[0.0, 0.5, 4.0]],
        &[[1.5, 1.5, 0.1]],
        &[[0.2, 0.5, 0.9]],
        &[0.99],
        (64, 64, 64.0),
        &tmp_dir.join("street.ply"),
    );
    write_test_3dgs_ply(
        &[[0.0, 0.5, 4.0]],
        &[[1.5, 1.5, 0.1]],
        &[[0.2, 0.5, 0.9]],
        &[0.99],
        (64, 64, 64.0),
        &tmp_dir.join("fused.ply"),
    );
    image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 128, 220, 255]))
        .save(tmp_dir.join("flow_map.png"))
        .unwrap();
    std::fs::write(
        tmp_dir.join("scene.json"),
        r#"{
            "schema_version": 1,
            "street_ply": "street.ply",
            "fused_ply": "fused.ply",
            "camera": { "fov_y_deg": 45.0, "focal_px": 64.0, "image_hw": [64, 64], "pivot_depth_m": 4.0 }
        }"#,
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("effects.json"),
        r#"{
            "schema_version": 1,
            "water": {
                "enabled": true,
                "preset": "rippling_river",
                "flow_map_file": "flow_map.png",
                "speed": 2.0,
                "amplitude": 1.6,
                "advection_blend": 1.0,
                "shimmer": 0.8
            }
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hybrid.clear_color = wgpu::Color::BLACK;
    hybrid
        .load_scene_json(&device, &queue, &tmp_dir.join("scene.json"))
        .expect("load fused flow scene");

    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 4.0],
        fov_deg: (2.0 * (32.0_f32 / 64.0).atan()).to_degrees(),
    };

    // First render in Street mode populates loaded_flow_key before fused_splats exists.
    hybrid.view_mode = HybridViewMode::Street;
    hybrid.anim_time_s = 1.0;
    let _ = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("street render caches flow_map key");

    // Lazily load fused_splats and render with water enabled vs disabled.
    hybrid.view_mode = HybridViewMode::Fused;
    hybrid.ensure_fused_loaded(&device, &queue);
    hybrid.effects.water.enabled = true;
    let fused_on = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("fused render water on");

    hybrid.effects.water.enabled = false;
    let fused_off = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("fused render water off");

    assert_ne!(
        fused_on, fused_off,
        "ensure_fused_loaded + sync_flow_map must upload flow_map.png to fused_splats"
    );

    // Re-enable and clear flow_map via empty mask reload (flow_map_rev bump) to verify clear/update path.
    hybrid.effects.water.enabled = true;
    image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 0, 0]))
        .save(tmp_dir.join("flow_map.png"))
        .unwrap();
    hybrid.flow_map_rev = 1;
    let fused_zero_mask = hybrid
        .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
        .expect("fused render zero mask");
    assert_eq!(
        fused_zero_mask, fused_off,
        "sync_flow_map must update fused_splats when flow_map_rev changes"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_line_and_fx_srgb_unorm_targets_match_brightness() {
    use splat_render::{CameraPose, HybridRenderer, HybridViewMode, LightEmitter};

    let (device, queue) = headless_device_queue();
    let pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, 10.0],
        fov_deg: 45.0,
    };

    let render_line_ring = |format: wgpu::TextureFormat| -> Vec<u8> {
        let mut h = HybridRenderer::new(&device, format);
        h.clear_color = wgpu::Color::BLACK;
        h.view_mode = HybridViewMode::Meshes;
        h.accent_rgb = [0.5, 0.5, 0.5];
        h.effects.lights.push(LightEmitter {
            id: "ring_only".to_string(),
            kind: "lantern".to_string(),
            preset: "steady".to_string(),
            position_cv: [0.0, 0.0, 10.0],
            color_rgb: [0.5, 0.5, 0.5],
            radius_m: 2.0,
            intensity: 1.0,
            amplitude: 0.0,
            speed: 1.0,
            phase: 0.0,
            halo_size: 2.0,
            cone: false,
            cone_length_m: 4.0,
            cone_angle_rad: 0.3,
            cone_yaw_deg: 0.0,
            cone_pitch_deg: 0.0,
            ray_intensity: 0.0,
            ray_speed: 1.0,
            enabled: false,
            source_label: "test".to_string(),
        });
        h.selected_light_id = Some("ring_only".to_string());
        h.render_offscreen_rgba(&device, &queue, &pose, (128, 128))
            .expect("render ring")
    };

    let line_unorm = render_line_ring(wgpu::TextureFormat::Rgba8Unorm);
    let line_srgb = render_line_ring(wgpu::TextureFormat::Rgba8UnormSrgb);
    let (li, _) = line_unorm
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .max_by_key(|(_, px)| px[0])
        .expect("ring pixels");
    let lu = &line_unorm[li * 4..li * 4 + 4];
    let ls = &line_srgb[li * 4..li * 4 + 4];
    assert!(
        lu[0] > 80 && lu[0] < 160,
        "expected mid-tone ring pixel, got {lu:?}"
    );
    for ch in 0..3 {
        let diff = (i32::from(lu[ch]) - i32::from(ls[ch])).abs();
        assert!(
            diff <= 8,
            "fs_line sRGB/Unorm mismatch ch={ch}: unorm={lu:?} srgb={ls:?}"
        );
    }

    let render_fx_halo = |format: wgpu::TextureFormat| -> Vec<u8> {
        let mut h = HybridRenderer::new(&device, format);
        h.clear_color = wgpu::Color::BLACK;
        h.view_mode = HybridViewMode::Meshes;
        h.effects.light_boost = 1.0;
        h.effects.lights.push(LightEmitter {
            id: "fx_only".to_string(),
            kind: "traffic_light".to_string(),
            preset: "steady".to_string(),
            position_cv: [0.0, 0.0, 10.0],
            color_rgb: [0.45, 0.25, 0.70],
            radius_m: 3.0,
            intensity: 0.4,
            amplitude: 0.0,
            speed: 1.0,
            phase: 0.0,
            halo_size: 2.5,
            cone: false,
            cone_length_m: 4.0,
            cone_angle_rad: 0.3,
            cone_yaw_deg: 0.0,
            cone_pitch_deg: 0.0,
            ray_intensity: 0.0,
            ray_speed: 1.0,
            enabled: true,
            source_label: "test".to_string(),
        });
        h.render_offscreen_rgba(&device, &queue, &pose, (128, 128))
            .expect("render fx halo")
    };

    let fx_unorm = render_fx_halo(wgpu::TextureFormat::Rgba8Unorm);
    let fx_srgb = render_fx_halo(wgpu::TextureFormat::Rgba8UnormSrgb);
    let (fi, _) = fx_unorm
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .find(|(_, px)| px[2] >= 120 && px[2] <= 210 && px[0] >= 60 && px[0] <= 170)
        .expect("mid-tone halo pixel");
    let fu = &fx_unorm[fi * 4..fi * 4 + 4];
    let fs_px = &fx_srgb[fi * 4..fi * 4 + 4];
    let lin_to_srgb_byte = |v: u8| -> i32 {
        let l = (f32::from(v) / 255.0).clamp(0.0, 1.0);
        let s = if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as i32
    };
    let srgb_to_lin = |v: u8| -> f32 {
        let s = (f32::from(v) / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    // Because fs_fx linearizes `col` before multiplying by `energy`, linear sRGB output
    // equals `srgb_to_linear(col) * energy`, staying far darker than double-gamma
    // `linear_to_srgb(col * energy)` when energy < 1.0 and preserving channel ratios.
    for ch in 0..3 {
        let double_gamma = lin_to_srgb_byte(fu[ch]);
        assert!(
            i32::from(fs_px[ch]) + 25 <= double_gamma,
            "fs_fx suffered double-gamma washout on ch={ch}: unorm={fu:?} srgb={fs_px:?} double_gamma={double_gamma}"
        );
    }
    let ratio_r = srgb_to_lin(fs_px[0]) / srgb_to_lin(fu[0]).max(1e-4);
    let ratio_b = srgb_to_lin(fs_px[2]) / srgb_to_lin(fu[2]).max(1e-4);
    assert!(
        (ratio_r - ratio_b).abs() < 0.08,
        "fs_fx channel hue shifted across sRGB/Unorm targets: unorm={fu:?} srgb={fs_px:?} ratios=({ratio_r:.3}, {ratio_b:.3})"
    );
}

#[test]
fn test_hybrid_apply_render_snapshot_preserves_display_mode_shading_wireframe_and_length() {
    use std::collections::HashMap;

    use splat_render::{
        HybridRenderSnapshot, HybridRenderer, HybridShading, HybridViewMode, ObjectDisplayMode,
        SceneEffects,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splat_render_snapshot_parity_test_{}",
        std::process::id()
    ));
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    let glb_a =
        build_minimal_glb_bytes(&[[-1.5, -1.5, -10.0], [1.5, -1.5, -10.0], [0.0, 1.5, -10.0]]);
    let glb_b =
        build_minimal_glb_bytes(&[[2.0, -2.0, -10.0], [4.5, -2.0, -10.0], [3.2, 2.0, -10.0]]);
    std::fs::write(obj_dir.join("obj_0.glb"), glb_a).unwrap();
    std::fs::write(obj_dir.join("obj_1.glb"), glb_b).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 800.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "objects": [
                { "id": "obj_0", "label": "car", "glb_file": "objects/obj_0.glb", "depth_m": 10.0, "display": "mesh" },
                { "id": "obj_1", "label": "sign", "glb_file": "objects/obj_1.glb", "depth_m": 10.0, "display": "mesh" }
            ]
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut from_snap = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    from_snap
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load scene for snapshot renderer");

    let mut direct = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    direct
        .load_scene_json(&device, &queue, &manifest_path)
        .expect("load scene for direct renderer");

    let effects = SceneEffects {
        light_boost: 1.5,
        wind_sway: 0.4,
        ..SceneEffects::default()
    };
    let clear_color = wgpu::Color {
        r: 0.05,
        g: 0.07,
        b: 0.1,
        a: 1.0,
    };
    let mut item_overrides = HashMap::new();
    item_overrides.insert("obj_0".to_string(), (ObjectDisplayMode::Off, 1.8));
    let snapshot = HybridRenderSnapshot {
        view_mode: HybridViewMode::Meshes,
        shading: HybridShading::Lit,
        wireframe: true,
        brightness: 1.6,
        accent_rgb: [0.2, 0.8, 0.9],
        clear_color,
        effects: Some(effects.clone()),
        item_overrides,
    };

    from_snap.apply_render_snapshot(&device, &queue, &snapshot);

    assert_eq!(from_snap.view_mode, HybridViewMode::Meshes);
    assert_eq!(from_snap.shading, HybridShading::Lit);
    assert!(from_snap.wireframe);
    assert!((from_snap.brightness - 1.6).abs() < 1e-6);
    assert_eq!(from_snap.accent_rgb, [0.2, 0.8, 0.9]);
    assert_eq!(from_snap.clear_color, clear_color);
    assert!((from_snap.effects.light_boost - 1.5).abs() < 1e-6);
    assert!((from_snap.effects.wind_sway - 0.4).abs() < 1e-6);
    assert_eq!(from_snap.items[0].display, ObjectDisplayMode::Off);
    assert!((from_snap.items[0].length_factor - 1.8).abs() < 1e-6);
    assert_eq!(from_snap.items[1].display, ObjectDisplayMode::Mesh);
    assert!((from_snap.items[1].length_factor - 1.0).abs() < 1e-6);

    direct.view_mode = HybridViewMode::Meshes;
    direct.shading = HybridShading::Lit;
    direct.wireframe = true;
    direct.brightness = 1.6;
    direct.accent_rgb = [0.2, 0.8, 0.9];
    direct.clear_color = clear_color;
    direct.effects = effects;
    direct.items[0].display = ObjectDisplayMode::Off;
    direct.items[0].length_factor = 1.8;

    let pose = from_snap.home_camera_pose();
    let snap_rgba = from_snap
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("snapshot offscreen render");
    let direct_rgba = direct
        .render_offscreen_rgba(&device, &queue, &pose, (128, 128))
        .expect("direct offscreen render");
    assert_eq!(snap_rgba, direct_rgba);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_hybrid_apply_render_snapshot_preserves_loaded_effects_when_none() {
    use std::collections::HashMap;

    use splat_render::{HybridRenderSnapshot, HybridRenderer, HybridShading, HybridViewMode};

    let tmp_dir = std::env::temp_dir().join(format!(
        "splat_render_snapshot_none_effects_test_{}",
        std::process::id()
    ));
    let obj_dir = tmp_dir.join("objects");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&obj_dir).unwrap();

    let glb_a =
        build_minimal_glb_bytes(&[[-1.0, -1.0, -10.0], [1.0, -1.0, -10.0], [0.0, 1.0, -10.0]]);
    std::fs::write(obj_dir.join("obj_0.glb"), glb_a).unwrap();

    let manifest_path = tmp_dir.join("scene.json");
    std::fs::write(
        &manifest_path,
        r#"{
            "schema_version": 1,
            "camera": { "fov_y_deg": 45.0, "focal_px": 800.0, "image_hw": [128, 128], "pivot_depth_m": 10.0 },
            "objects": [
                { "id": "obj_0", "label": "car", "glb_file": "objects/obj_0.glb", "depth_m": 10.0, "display": "mesh" }
            ]
        }"#,
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("effects.json"),
        r#"{
            "light_boost": 1.9,
            "wind_sway": 0.65,
            "camera_motion": {
                "mode": "preset",
                "preset": "slow_push",
                "intensity": 0.75
            }
        }"#,
    )
    .unwrap();

    let (device, queue) = headless_device_queue();
    let mut hyb = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
    hyb.load_scene_json(&device, &queue, &manifest_path)
        .expect("load scene with effects.json");

    let snapshot = HybridRenderSnapshot {
        view_mode: HybridViewMode::Meshes,
        shading: HybridShading::Lit,
        wireframe: true,
        brightness: 1.4,
        accent_rgb: [0.1, 0.7, 0.9],
        clear_color: wgpu::Color::BLACK,
        effects: None,
        item_overrides: HashMap::new(),
    };
    hyb.apply_render_snapshot(&device, &queue, &snapshot);

    assert_eq!(hyb.view_mode, HybridViewMode::Meshes);
    assert_eq!(hyb.shading, HybridShading::Lit);
    assert!(hyb.wireframe);
    assert!((hyb.brightness - 1.4).abs() < 1e-6);
    assert!((hyb.effects.light_boost - 1.9).abs() < 1e-6);
    assert!((hyb.effects.wind_sway - 0.65).abs() < 1e-6);
    assert_eq!(hyb.effects.camera_motion.preset, "slow_push");
    assert!((hyb.effects.camera_motion.intensity - 0.75).abs() < 1e-6);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
