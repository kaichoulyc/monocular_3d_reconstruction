use std::path::PathBuf;
use std::sync::Arc;

use splat_app::worker::{ensure_sample_photo_path, validate_image_header};
use splat_app::{
    apply_brush_stroke, apply_edge_preview, clamp_edge_params, ActiveTask, AppMode, AppState,
    MaskEditorState, MaskTool, MaskView, SamApplyAction, StageView, ViewTab, WorkerCommand,
    WorkerEvent, EXAMPLE_WEBP_BYTES,
};
use splat_core::{
    convert_packed_splat_to_spv1, pack_scene, read_image, read_image_bytes, Gaussians3D, GrayImage,
    MaskSettings, RgbImage,
};
use splat_infer::{ExecutionDevice, PipelineEvent, SceneResult, SegmentResult};
use splat_models::{AccentPreset, ComputeDevice, DownloadProgress, ModelId, ThemeMode};

fn synthetic_rgb(width: u32, height: u32) -> RgbImage {
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 7) % 255) as u8);
            data.push(((y * 11) % 255) as u8);
            data.push(140);
        }
    }
    RgbImage {
        width,
        height,
        data,
    }
}

#[test]
fn test_mask_editor_brush_20_step_undo_reset_and_edge_clamp() {
    assert_eq!(clamp_edge_params(-99, 99), (-10, 30));
    assert_eq!(clamp_edge_params(-25, -5), (-10, 0));
    assert_eq!(clamp_edge_params(25, 18), (10, 18));

    // Direct brush stroke radius parity with tests/mask_editor.test.mjs
    let mut raw = vec![0u8; 5 * 5];
    apply_brush_stroke(&mut raw, 5, 5, 2.0, 2.0, 1.0, MaskTool::Add);
    assert_eq!(raw[2 * 5 + 2], 255);
    assert_eq!(raw[5 + 2], 255);
    assert_eq!(raw[3 * 5 + 2], 255);
    assert_eq!(raw[2 * 5 + 1], 255);
    assert_eq!(raw[2 * 5 + 3], 255);
    assert_eq!(raw[5 + 1], 0);
    apply_brush_stroke(&mut raw, 5, 5, 2.0, 2.0, 0.0, MaskTool::Erase);
    assert_eq!(raw[2 * 5 + 2], 0);
    assert_eq!(raw[5 + 2], 255);

    let width = 32u32;
    let height = 32u32;
    let photo = synthetic_rgb(width, height);
    let mut initial_data = vec![0u8; (width * height) as usize];
    initial_data[0] = 255;
    let initial_alpha = GrayImage {
        width,
        height,
        data: initial_data,
    };

    let mut editor = MaskEditorState::new(photo, initial_alpha.clone());
    assert!(!editor.is_dirty());
    assert!(!editor.can_undo());

    editor.set_tool(MaskTool::Add);
    editor.set_brush_size(1.0); // radius = 0.5 -> touches exact integer pixel

    // Paint 22 distinct strokes at x = 1..=22, y = 10.
    for x in 1..=22 {
        let pt = (x as f32, 10.0);
        editor.apply_stroke_segment(pt, pt);
    }

    assert!(editor.is_dirty());
    assert_eq!(editor.undo_len(), 20);
    for x in 1..=22 {
        assert_eq!(editor.working_alpha()[10 * width as usize + x], 255);
    }

    // Undo 20 times -> stops at state after stroke #2.
    for _ in 0..20 {
        assert!(editor.undo(), "expected undo to succeed for 20 steps");
    }
    assert!(!editor.undo(), "21st undo must return false");
    assert!(!editor.can_undo());

    assert_eq!(editor.working_alpha()[10 * width as usize + 1], 255);
    assert_eq!(editor.working_alpha()[10 * width as usize + 2], 255);
    for x in 3..=22 {
        assert_eq!(
            editor.working_alpha()[10 * width as usize + x],
            0,
            "pixel x={x} should be undone"
        );
    }

    // Interpolated stroke segment paints every pixel along a line without gaps.
    editor.apply_stroke_segment((2.0, 20.0), (20.0, 20.0));
    for x in 2..=20 {
        assert_eq!(
            editor.working_alpha()[20 * width as usize + x],
            255,
            "interpolated segment missed pixel x={x}"
        );
    }

    // Edge param clamping and live preview buffer generation.
    editor.set_edge_params(-99, 99);
    assert_eq!(editor.edge_grow(), -10);
    assert_eq!(editor.edge_feather(), 30);

    editor.set_view(MaskView::Overlay);
    let overlay_len = editor.render_preview_rgba().len();
    assert_eq!(overlay_len, (width * height * 4) as usize);

    editor.set_view(MaskView::Cutout);
    let cutout_rgba = editor.render_preview_rgba().to_vec();
    assert_eq!(cutout_rgba.len(), (width * height * 4) as usize);
    // Unmasked pixel (15, 15) should render checkerboard gray (36 or 52), opaque alpha 255.
    let bg_px = &cutout_rgba[(15 * width as usize + 15) * 4..(15 * width as usize + 15) * 4 + 4];
    assert!(bg_px[0] == 36 || bg_px[0] == 52);
    assert_eq!(bg_px[3], 255);

    // Reset restores initial_alpha and clears dirty/undo.
    editor.reset();
    assert!(!editor.is_dirty());
    assert!(!editor.can_undo());
    assert_eq!(editor.export_mask(), initial_alpha);
}

#[test]
fn test_edge_preview_grow_erode_and_feather() {
    let mut square = vec![0u8; 24 * 24];
    for y in 8..16 {
        for x in 8..16 {
            square[y * 24 + x] = 255;
        }
    }
    let grown = apply_edge_preview(&square, 24, 24, 2, 0);
    let eroded = apply_edge_preview(&square, 24, 24, -2, 0);
    let feathered = apply_edge_preview(&square, 24, 24, 0, 2);

    let orig_area = square.iter().filter(|&&v| v > 127).count();
    let grown_area = grown.iter().filter(|&&v| v > 127).count();
    let eroded_area = eroded.iter().filter(|&&v| v > 127).count();
    assert!(grown_area > orig_area);
    assert!(eroded_area < orig_area);
    assert!(feathered.iter().any(|&v| v > 0 && v < 255));
}

#[test]
fn test_no_subject_state_shows_warning_and_allows_switch_to_full() {
    let mut state = AppState::new();
    state.models_ready = true;
    state.stage = StageView::Empty;

    let photo_path = PathBuf::from("blank_sky.jpg");
    let width = 32u32;
    let height = 24u32;
    let seg = SegmentResult {
        source_rgb: synthetic_rgb(width, height),
        focal: 500.0,
        mask: GrayImage {
            width,
            height,
            data: vec![0u8; (width * height) as usize],
        },
        coverage: 0.0,
        no_subject_detected: true,
        elapsed_s: 0.42,
    };

    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: photo_path.clone(),
        result: seg,
    });

    assert_eq!(state.stage, StageView::MaskEditor);
    assert!(
        state.show_no_subject_banner,
        "no_subject_detected=true must surface warning banner"
    );

    let cmd = state
        .switch_to_full_scene_command()
        .expect("switch_to_full_scene_command must queue ReconstructFull");
    assert_eq!(state.mode, AppMode::FullScene);
    assert!(!state.show_no_subject_banner);
    assert!(
        matches!(cmd, WorkerCommand::ReconstructFull { ref path, .. } if path == &photo_path),
        "expected ReconstructFull({photo_path:?}), got {cmd:?}"
    );

    state.handle_worker_event(WorkerEvent::Pipeline(PipelineEvent::DeviceChanged(
        ExecutionDevice::CpuFallback("DirectML unavailable".to_string()),
    )));
    assert!(matches!(state.device, ExecutionDevice::CpuFallback(_)));
}

#[test]
fn test_reconstruct_cancel_and_media_feature_pack_error_recovery() {
    let mut state = AppState::new();
    state.models_ready = true;
    let photo_path = PathBuf::from("subject.png");
    let mut mask_data = vec![0u8; 32 * 24];
    for y in 6..18 {
        for x in 8..24 {
            mask_data[y * 32 + x] = 255;
        }
    }
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path,
        result: SegmentResult {
            source_rgb: synthetic_rgb(32, 24),
            focal: 400.0,
            mask: GrayImage {
                width: 32,
                height: 24,
                data: mask_data,
            },
            coverage: 0.25,
            no_subject_detected: false,
            elapsed_s: 0.2,
        },
    });
    assert!(!state.show_no_subject_banner);

    {
        let editor = state.mask_editor.as_mut().unwrap();
        editor.set_edge_params(-3, 4);
        editor.set_inpaint_bg(false);
    }
    let cmd = state
        .reconstruct_layered_command()
        .expect("reconstruct_layered_command");
    assert!(matches!(
        cmd,
        WorkerCommand::ReconstructLayered {
            settings: MaskSettings {
                edge_grow: -3,
                edge_feather: 4,
                inpaint_bg: false
            },
            ..
        }
    ));
    assert_eq!(state.busy_task, Some(ActiveTask::Reconstructing));

    // Cancelling Phase 2 returns cleanly to MaskEditor.
    state.handle_worker_event(WorkerEvent::TaskCancelled(ActiveTask::Reconstructing));
    assert_eq!(state.busy_task, None);
    assert_eq!(state.stage, StageView::MaskEditor);

    // Completing reconstruction opens Viewport3D.
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.02]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.8, 0.2, 0.2]],
        opacities: vec![0.95],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (32, 24, 400.0));
    let spv1 = convert_packed_splat_to_spv1(&packed).unwrap();
    state.handle_worker_event(WorkerEvent::SceneFinished {
        mode: AppMode::SubjectFocus,
        result: SceneResult {
            packed,
            spv1: Arc::new(spv1),
            merged: g,
            timings: Vec::new(),
            device: ExecutionDevice::DirectMl,
        },
    });
    assert_eq!(state.stage, StageView::Viewport3D);
    assert_eq!(Arc::strong_count(state.scene_result.as_ref().unwrap()), 1);

    // Missing Media Feature Pack keeps Viewport3D active so .splat/.ply stay usable.
    state.busy_task = Some(ActiveTask::ExportingMp4);
    state.handle_worker_event(WorkerEvent::TaskFailed {
        task: ActiveTask::ExportingMp4,
        error: "H.264 codec unavailable".to_string(),
        media_feature_pack_missing: true,
    });
    assert_eq!(state.busy_task, None);
    assert_eq!(state.stage, StageView::Viewport3D);
    assert!(state
        .error_banner
        .as_deref()
        .unwrap_or("")
        .contains("Media Feature Pack"));
}

#[test]
fn test_embedded_example_webp_and_header_validation() {
    let (rgb, focal) = read_image_bytes(EXAMPLE_WEBP_BYTES).expect("decode embedded example.webp");
    assert_eq!((rgb.width, rgb.height), (512, 512));
    assert!(focal > 400.0);

    let tmp_dir = std::env::temp_dir().join(format!("splat_app_sample_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let sample_path = ensure_sample_photo_path(&tmp_dir).expect("stage sample photo");
    assert_eq!(
        validate_image_header(&sample_path).expect("valid sample header"),
        (512, 512)
    );
    let (disk_rgb, _) = read_image(&sample_path).expect("read staged sample");
    assert_eq!(disk_rgb, rgb);

    let bad_path = tmp_dir.join("not_an_image.bmp");
    std::fs::write(&bad_path, b"BM\x46\x00\x00\x00").unwrap();
    assert!(validate_image_header(&bad_path).is_err());

    let txt_path = tmp_dir.join("notes.txt");
    std::fs::write(&txt_path, b"plain text").unwrap();
    assert!(validate_image_header(&txt_path).is_err());

    // Valid 1x1 JPEG (.jpg and uppercase .JPG) and BMP pass header validation.
    let minimal_bmp: &[u8] = &[
        b'B', b'M', 58, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, // BITMAPFILEHEADER (14 bytes)
        40, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 24, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // BITMAPINFOHEADER (40 bytes)
        255, 0, 0, 0, // 1x1 pixel + padding (4 bytes)
    ];
    let bmp_path = tmp_dir.join("valid.bmp");
    std::fs::write(&bmp_path, minimal_bmp).unwrap();
    assert_eq!(validate_image_header(&bmp_path).unwrap(), (1, 1));

    // Valid 1x1 baseline JPEG (SOI + APP0 + DQT + SOF0 + DHT + SOS + EOI).
    let minimal_jpg: &[u8] = &[
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 72, 0, 72, 0, 0, 255, 225, 0, 76,
        69, 120, 105, 102, 0, 0, 77, 77, 0, 42, 0, 0, 0, 8, 0, 1, 135, 105, 0, 4, 0, 0, 0, 1, 0, 0,
        0, 26, 0, 0, 0, 0, 0, 3, 160, 1, 0, 3, 0, 0, 0, 1, 0, 1, 0, 0, 160, 2, 0, 4, 0, 0, 0, 1, 0,
        0, 0, 1, 160, 3, 0, 4, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 255, 237, 0, 56, 80, 104, 111,
        116, 111, 115, 104, 111, 112, 32, 51, 46, 48, 0, 56, 66, 73, 77, 4, 4, 0, 0, 0, 0, 0, 0,
        56, 66, 73, 77, 4, 37, 0, 0, 0, 0, 0, 16, 212, 29, 140, 217, 143, 0, 178, 4, 233, 128, 9,
        152, 236, 248, 66, 126, 255, 192, 0, 17, 8, 0, 1, 0, 1, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1,
        255, 196, 0, 31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 255, 196, 0, 181, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2,
        3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35,
        66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38,
        39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86,
        87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121,
        122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154,
        162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186,
        194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218,
        225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248,
        249, 250, 255, 196, 0, 31, 1, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3,
        4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 17, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1,
        2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113, 19, 34, 50, 129, 8, 20,
        66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241,
        23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74,
        83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118,
        119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150,
        151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182,
        183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214,
        215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246,
        247, 248, 249, 250, 255, 219, 0, 67, 0, 2, 2, 2, 2, 2, 2, 3, 2, 2, 3, 5, 3, 3, 3, 5, 6, 5,
        5, 5, 5, 6, 8, 6, 6, 6, 6, 6, 8, 10, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 12,
        12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 255, 219,
        0, 67, 1, 2, 2, 2, 4, 4, 4, 7, 4, 4, 7, 16, 11, 9, 11, 16, 16, 16, 16, 16, 16, 16, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 255, 221, 0, 4, 0, 1,
        255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 252, 115, 162, 138, 43, 253, 252, 63, 43,
        63, 255, 217,
    ];
    for name in ["photo.jpg", "PHOTO.JPG"] {
        let p = tmp_dir.join(name);
        std::fs::write(&p, minimal_jpg).unwrap();
        assert_eq!(validate_image_header(&p).unwrap(), (1, 1));
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_panorama_preview_photo_and_rgb_color_image_clamped_to_2048() {
    let mut state = AppState::new();
    state.models_ready = true;
    let photo_path = PathBuf::from("panorama.jpg");

    // Case 1: apply_segment_result without prior PreviewDecoded must downscale preview_photo.
    let pano = synthetic_rgb(9000, 100);
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: photo_path.clone(),
        result: SegmentResult {
            source_rgb: pano.clone(),
            focal: 4500.0,
            mask: GrayImage {
                width: 9000,
                height: 100,
                data: vec![255u8; 9000 * 100],
            },
            coverage: 1.0,
            no_subject_detected: true,
            elapsed_s: 0.5,
        },
    });
    assert_eq!(state.active_photo_dims, Some((9000, 100)));
    let preview = state
        .preview_photo
        .as_ref()
        .expect("preview_photo populated");
    assert!(
        preview.width <= 2048 && preview.height <= 2048,
        "preview_photo must stay <= 2048px, got {}x{}",
        preview.width,
        preview.height
    );

    // Case 2: existing downscaled preview_photo from PreviewDecoded is preserved on SegmentFinished.
    let pano_path_2 = PathBuf::from("panorama2.jpg");
    state.select_photo(pano_path_2.clone(), None, Some((9000, 100)), None);
    let pre_decoded = synthetic_rgb(1400, 16);
    state.handle_worker_event(WorkerEvent::PreviewDecoded {
        photo_path: pano_path_2.clone(),
        preview_rgb: pre_decoded.clone(),
        orig_width: 9000,
        orig_height: 100,
    });
    let rev_before = state.preview_revision;
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: pano_path_2,
        result: SegmentResult {
            source_rgb: pano.clone(),
            focal: 4500.0,
            mask: GrayImage {
                width: 9000,
                height: 100,
                data: vec![0u8; 9000 * 100],
            },
            coverage: 0.0,
            no_subject_detected: true,
            elapsed_s: 0.4,
        },
    });
    let preserved = state
        .preview_photo
        .as_ref()
        .expect("preserved preview_photo");
    assert_eq!((preserved.width, preserved.height), (1400, 16));
    assert_eq!(state.preview_revision, rev_before);

    // Case 3: direct ColorImage upload builder clamps oversized RGB inputs to <= 2048px.
    let color_img = splat_app::ui::build_rgb_color_image(&pano);
    let img_size = color_img.resolution();
    assert!(
        img_size[0] <= 2048 && img_size[1] <= 2048,
        "build_rgb_color_image must clamp to <= 2048px, got {:?}",
        img_size
    );
    assert!(img_size[0] > 0 && img_size[1] > 0);
}

#[test]
fn test_mask_editor_proxy_preview_clamped_and_native_export_preserved() {
    let width = 3000u32;
    let height = 2000u32;
    let photo = synthetic_rgb(width, height);
    let initial_alpha = GrayImage {
        width,
        height,
        data: vec![0u8; (width * height) as usize],
    };

    let mut editor = MaskEditorState::new(photo, initial_alpha);
    assert_eq!((editor.width(), editor.height()), (width, height));

    let (pw, ph) = editor.preview_dims();
    assert!(
        pw <= 2048 && ph <= 2048 && pw > 0 && ph > 0,
        "proxy dims must stay <= 2048px, got {pw}x{ph}"
    );
    assert_eq!(pw, 2048);

    editor.set_tool(MaskTool::Add);
    editor.set_brush_size(24.0);
    editor.apply_stroke_segment((1500.0, 1000.0), (1500.0, 1000.0));
    editor.set_edge_params(6, 4);
    editor.set_view(MaskView::Cutout);

    let center_idx = ((ph as usize / 2) * pw as usize + (pw as usize / 2)) * 4;
    let rgba = editor.render_preview_rgba();
    assert_eq!(rgba.len(), (pw as usize) * (ph as usize) * 4);
    assert!(
        rgba[center_idx + 2] > 100,
        "proxy cutout should display painted foreground pixel (B=140), got {:?}",
        &rgba[center_idx..center_idx + 4]
    );

    assert_eq!(editor.working_alpha().len(), (width * height) as usize);
    assert_eq!(editor.working_alpha()[1000 * width as usize + 1500], 255);
    let exported = editor.export_mask();
    assert_eq!((exported.width, exported.height), (width, height));
    assert_eq!(exported.data.len(), (width * height) as usize);
    assert_eq!(exported.data[1000 * width as usize + 1500], 255);

    // Undo restores both working_alpha and proxy preview back to checkerboard.
    assert!(editor.undo());
    assert_eq!(editor.working_alpha()[1000 * width as usize + 1500], 0);
    let undone_rgba = editor.render_preview_rgba();
    assert!(
        undone_rgba[center_idx + 2] <= 52,
        "undone proxy cutout should return to checkerboard, got {:?}",
        &undone_rgba[center_idx..center_idx + 4]
    );

    // Also verify ultra-wide 9000x100 panorama proxy clamp and native export.
    let pano = synthetic_rgb(9000, 100);
    let pano_mask = GrayImage {
        width: 9000,
        height: 100,
        data: vec![255u8; 9000 * 100],
    };
    let mut pano_editor = MaskEditorState::new(pano, pano_mask);
    let (ppw, pph) = pano_editor.preview_dims();
    assert!(ppw <= 2048 && pph <= 2048 && ppw > 0 && pph > 0);
    pano_editor.set_edge_params(10, 10);
    assert_eq!(
        pano_editor.render_preview_rgba().len(),
        (ppw as usize) * (pph as usize) * 4
    );
    let pano_export = pano_editor.export_mask();
    assert_eq!((pano_export.width, pano_export.height), (9000, 100));
}

#[test]
fn test_switch_to_full_and_scene_finished_clear_mask_editor_and_segment() {
    let mut state = AppState::new();
    state.models_ready = true;
    let photo_path = PathBuf::from("subject.jpg");

    let seg = SegmentResult {
        source_rgb: synthetic_rgb(32, 24),
        focal: 400.0,
        mask: GrayImage {
            width: 32,
            height: 24,
            data: vec![0u8; 32 * 24],
        },
        coverage: 0.0,
        no_subject_detected: true,
        elapsed_s: 0.3,
    };

    // 1. switch_to_full_scene_command clears mask_editor and segment_result.
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: photo_path.clone(),
        result: seg.clone(),
    });
    state
        .mask_editor
        .as_mut()
        .unwrap()
        .apply_stroke_segment((4.0, 4.0), (8.0, 4.0));
    assert!(state.mask_editor.is_some());
    assert!(state.segment_result.is_some());

    let cmd = state
        .switch_to_full_scene_command()
        .expect("switch_to_full_scene_command");
    assert!(matches!(cmd, WorkerCommand::ReconstructFull { .. }));
    assert!(
        state.mask_editor.is_none(),
        "switch_to_full_scene_command must drop mask_editor"
    );
    assert!(
        state.segment_result.is_none(),
        "switch_to_full_scene_command must drop segment_result"
    );

    // 2. WorkerEvent::SceneFinished clears mask_editor and segment_result after extracting timings.
    state.busy_task = None;
    state.mode = AppMode::SubjectFocus;
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path,
        result: seg,
    });
    state
        .mask_editor
        .as_mut()
        .unwrap()
        .apply_stroke_segment((4.0, 4.0), (8.0, 4.0));
    let layered_cmd = state
        .reconstruct_layered_command()
        .expect("reconstruct_layered_command");
    assert!(matches!(
        layered_cmd,
        WorkerCommand::ReconstructLayered { .. }
    ));
    assert!(state.mask_editor.is_some());
    assert!(state.segment_result.is_some());

    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.02]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.8, 0.2, 0.2]],
        opacities: vec![0.95],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (32, 24, 400.0));
    let spv1 = convert_packed_splat_to_spv1(&packed).unwrap();
    state.handle_worker_event(WorkerEvent::SceneFinished {
        mode: AppMode::SubjectFocus,
        result: SceneResult {
            packed,
            spv1: Arc::new(spv1),
            merged: g,
            timings: Vec::new(),
            device: ExecutionDevice::DirectMl,
        },
    });
    assert_eq!(state.stage, StageView::Viewport3D);
    assert!(
        state.mask_editor.is_none(),
        "SceneFinished must drop mask_editor"
    );
    assert!(
        state.segment_result.is_none(),
        "SceneFinished must drop segment_result"
    );
    assert!(state.stage_timings.iter().any(|t| t.stage == "segment"));
}

#[test]
fn test_preview_failed_preserves_model_setup_and_busy_task() {
    let mut state = AppState::new();
    state.stage = StageView::ModelSetup;
    state.models_ready = false;
    state.busy_task = Some(ActiveTask::DownloadingModels);
    state.status_message = "Downloading birefnet…".to_string();

    state.handle_worker_event(WorkerEvent::PreviewFailed(
        "Corrupt WebP header".to_string(),
    ));

    assert_eq!(state.stage, StageView::ModelSetup);
    assert_eq!(state.busy_task, Some(ActiveTask::DownloadingModels));
    assert_eq!(state.error_banner.as_deref(), Some("Corrupt WebP header"));
}

#[test]
fn test_download_cancel_updates_status_message_and_placeholder_allows_retry() {
    let mut state = AppState::new();
    state.handle_worker_event(WorkerEvent::ModelsChecked {
        statuses: Vec::new(),
        all_ready: false,
        download_urls: Vec::new(),
        has_unconfigured_urls: true,
        auto_download_skipped: false,
        models_dir: PathBuf::from("models"),
        config_path: PathBuf::from("config.json"),
        compute_device: ComputeDevice::Auto,
    });

    assert_eq!(state.stage, StageView::ModelSetup);
    assert!(state.has_unconfigured_urls);
    assert!(!state.models_ready);
    assert_eq!(state.busy_task, None);
    assert!(
        !state.can_toggle_model_setup(),
        "Close Setup must be disabled while !models_ready"
    );
    assert!(
        state.can_check_or_retry_download(),
        "Check / Retry Download must remain clickable even when has_unconfigured_urls is true"
    );

    let cmd = state
        .retry_model_check_command()
        .expect("retry_model_check_command must queue CheckOrDownloadModels");
    assert!(matches!(
        cmd,
        WorkerCommand::CheckOrDownloadModels {
            skip_auto_download_if_bridge_ready: false
        }
    ));
    assert_eq!(state.busy_task, Some(ActiveTask::CheckingModels));
    assert!(!state.can_toggle_model_setup());

    // Simulate download progress followed by cancellation.
    state.handle_worker_event(WorkerEvent::DownloadProgress(DownloadProgress {
        model: ModelId::BiRefNet,
        downloaded_bytes: 1024,
        total_bytes: 4096,
    }));
    assert!(state.status_message.contains("Downloading"));
    assert!(!state.can_toggle_model_setup());

    state.handle_worker_event(WorkerEvent::ModelsDownloadFinished {
        statuses: Vec::new(),
        all_ready: false,
        error: None,
        cancelled: true,
    });
    assert_eq!(state.stage, StageView::ModelSetup);
    assert_eq!(state.busy_task, None);
    assert!(
        !state.status_message.contains("Downloading"),
        "cancelled download must update status_message, got {:?}",
        state.status_message
    );
    assert_eq!(state.status_message, "Download paused.");

    // Completing ModelsChecked with all_ready unlocks Close Setup.
    state.handle_worker_event(WorkerEvent::ModelsChecked {
        statuses: Vec::new(),
        all_ready: true,
        download_urls: Vec::new(),
        has_unconfigured_urls: false,
        auto_download_skipped: false,
        models_dir: PathBuf::from("models"),
        config_path: PathBuf::from("config.json"),
        compute_device: ComputeDevice::Auto,
    });
    assert!(state.models_ready);
    assert!(state.can_toggle_model_setup());
}

#[test]
fn test_undo_mask_edit_guarded_when_busy() {
    let mut state = AppState::new();
    state.models_ready = true;
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: PathBuf::from("photo.png"),
        result: SegmentResult {
            source_rgb: synthetic_rgb(16, 16),
            focal: 200.0,
            mask: GrayImage {
                width: 16,
                height: 16,
                data: vec![0u8; 16 * 16],
            },
            coverage: 0.0,
            no_subject_detected: true,
            elapsed_s: 0.1,
        },
    });
    state
        .mask_editor
        .as_mut()
        .unwrap()
        .apply_stroke_segment((4.0, 4.0), (8.0, 4.0));
    assert!(state.mask_editor.as_ref().unwrap().can_undo());

    state.busy_task = Some(ActiveTask::Reconstructing);
    assert!(
        !state.undo_mask_edit(),
        "undo_mask_edit must be blocked while a background task is active"
    );
    assert!(state.mask_editor.as_ref().unwrap().can_undo());

    state.busy_task = None;
    assert!(state.undo_mask_edit());
    assert!(!state.mask_editor.as_ref().unwrap().can_undo());
}

#[test]
fn test_manual_compute_device_selection_propagates_to_commands_and_config_events() {
    let mut state = AppState::new();
    assert_eq!(state.compute_device, ComputeDevice::Auto);
    assert_eq!(state.device, ExecutionDevice::platform_default());

    // Loading config from ModelsChecked applies saved Cpu preference.
    state.handle_worker_event(WorkerEvent::ModelsChecked {
        statuses: Vec::new(),
        all_ready: true,
        download_urls: Vec::new(),
        has_unconfigured_urls: false,
        auto_download_skipped: false,
        models_dir: PathBuf::from("models"),
        config_path: PathBuf::from("config.json"),
        compute_device: ComputeDevice::Cpu,
    });
    assert_eq!(state.compute_device, ComputeDevice::Cpu);
    assert_eq!(state.device, ExecutionDevice::CpuForced);

    // Switching back to Auto while idle returns a persistence command and resets badge.
    let cmd = state
        .set_compute_device(ComputeDevice::Auto)
        .expect("set_compute_device(Auto)");
    assert!(matches!(
        cmd,
        WorkerCommand::SetComputeDevice(ComputeDevice::Auto)
    ));
    assert_eq!(state.compute_device, ComputeDevice::Auto);
    assert_eq!(state.device, ExecutionDevice::platform_default());

    // Blocked while a background task is active.
    state.busy_task = Some(ActiveTask::Segmenting);
    assert!(state.set_compute_device(ComputeDevice::Cpu).is_none());
    assert_eq!(state.compute_device, ComputeDevice::Auto);
    state.busy_task = None;

    // Switching to Cpu carries ComputeDevice::Cpu into SegmentPhoto, ReconstructLayered, ReconstructFull.
    let cmd = state
        .set_compute_device(ComputeDevice::Cpu)
        .expect("set_compute_device(Cpu)");
    assert!(matches!(
        cmd,
        WorkerCommand::SetComputeDevice(ComputeDevice::Cpu)
    ));
    state.select_photo(PathBuf::from("sample.jpg"), None, Some((64, 64)), None);
    let seg_cmd = state
        .generate_scene_command()
        .expect("generate_scene_command");
    assert!(matches!(
        seg_cmd,
        WorkerCommand::SegmentPhoto {
            compute_device: ComputeDevice::Cpu,
            ..
        }
    ));
    state.busy_task = None;

    state.mode = AppMode::FullScene;
    let full_cmd = state
        .generate_scene_command()
        .expect("generate_scene_command full");
    assert!(matches!(
        full_cmd,
        WorkerCommand::ReconstructFull {
            compute_device: ComputeDevice::Cpu,
            ..
        }
    ));
    state.busy_task = None;

    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: PathBuf::from("sample.jpg"),
        result: SegmentResult {
            source_rgb: synthetic_rgb(16, 16),
            focal: 200.0,
            mask: GrayImage {
                width: 16,
                height: 16,
                data: vec![255u8; 16 * 16],
            },
            coverage: 1.0,
            no_subject_detected: false,
            elapsed_s: 0.1,
        },
    });
    let layered_cmd = state
        .reconstruct_layered_command()
        .expect("reconstruct_layered_command");
    assert!(matches!(
        layered_cmd,
        WorkerCommand::ReconstructLayered {
            compute_device: ComputeDevice::Cpu,
            ..
        }
    ));
}

#[test]
fn test_device_badge_copy_covers_coreml_directml_and_fallbacks() {
    let emerald = egui::Color32::from_rgb(52, 211, 153);
    let (color, label, tooltip) = splat_app::ui::device_badge_copy(&ExecutionDevice::CoreMl);
    assert_eq!(color, emerald);
    assert_eq!(label, "GPU: CoreML");
    assert!(
        tooltip.contains("CoreML"),
        "unexpected CoreML tooltip: {tooltip}"
    );

    let (color, label, tooltip) = splat_app::ui::device_badge_copy(&ExecutionDevice::DirectMl);
    assert_eq!(color, emerald);
    assert_eq!(label, "GPU: DirectML");
    assert!(
        tooltip.contains("DirectML"),
        "unexpected DirectML tooltip: {tooltip}"
    );

    let (_color, label, _tooltip) = splat_app::ui::device_badge_copy(&ExecutionDevice::CpuDefault);
    #[cfg(target_os = "macos")]
    {
        assert_eq!(label, "CPU (Apple Silicon)");
        assert!(_tooltip.contains("Metal"), "unexpected tooltip: {_tooltip}");
    }
    #[cfg(not(target_os = "macos"))]
    assert_eq!(label, "CPU");

    let (_color, label, _tooltip) = splat_app::ui::device_badge_copy(&ExecutionDevice::CpuForced);
    assert_eq!(label, "CPU only (manual)");

    let (_color, label, tooltip) =
        splat_app::ui::device_badge_copy(&ExecutionDevice::CpuFallback("reason".to_string()));
    #[cfg(target_os = "macos")]
    assert_eq!(label, "CPU fallback — CoreML unavailable");
    #[cfg(target_os = "windows")]
    assert_eq!(label, "CPU fallback — DirectML unavailable");
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    assert_eq!(label, "CPU fallback — GPU unavailable");
    assert!(
        tooltip.contains("reason"),
        "expected fallback tooltip to include reason, got: {tooltip}"
    );
}

#[test]
fn test_cancelling_flag_resets_on_cancel_and_finish_events() {
    let mut state = AppState::new();
    state.models_ready = true;
    state.select_photo(PathBuf::from("cat.png"), None, Some((64, 64)), None);

    let _cmd = state
        .generate_scene_command()
        .expect("generate_scene_command");
    assert_eq!(state.busy_task, Some(ActiveTask::Segmenting));
    assert!(!state.cancelling);

    state.cancelling = true;
    state.handle_worker_event(WorkerEvent::TaskCancelled(ActiveTask::Segmenting));
    assert_eq!(state.busy_task, None);
    assert!(!state.cancelling);

    let _cmd = state
        .generate_scene_command()
        .expect("generate_scene_command");
    state.cancelling = true;
    state.handle_worker_event(WorkerEvent::TaskFailed {
        task: ActiveTask::Segmenting,
        error: "boom".to_string(),
        media_feature_pack_missing: false,
    });
    assert_eq!(state.busy_task, None);
    assert!(!state.cancelling);
}

#[test]
fn test_multi_source_selection_removal_and_view_tab_guards() {
    let mut state = AppState::new();
    state.models_ready = true;
    assert!(state.switch_view_tab(ViewTab::Photo));
    assert!(!state.switch_view_tab(ViewTab::Mask));
    assert!(!state.switch_view_tab(ViewTab::Scene));
    assert!(!state.switch_view_tab(ViewTab::Hybrid));

    state.select_photo(
        PathBuf::from("a.png"),
        Some("Alpha".into()),
        Some((64, 48)),
        None,
    );
    let id_a = state.selected_source_id.expect("source a");
    state.select_photo(
        PathBuf::from("b.png"),
        Some("Beta".into()),
        Some((80, 60)),
        None,
    );
    let id_b = state.selected_source_id.expect("source b");
    assert_eq!(state.sources.len(), 2);
    assert_ne!(id_a, id_b);

    state.select_source_by_id(id_a);
    assert_eq!(state.active_photo_name, "Alpha");
    assert_eq!(state.active_photo_dims, Some((64, 48)));

    state.remove_source(id_a);
    assert_eq!(state.sources.len(), 1);
    assert_eq!(state.selected_source_id, Some(id_b));
}

#[test]
fn test_user_config_theme_accent_roundtrip() {
    let mut state = AppState::new();
    state.theme = ThemeMode::Light;
    state.accent = AccentPreset::Cyan;
    state.left_dock_open = false;
    state.right_inspector_open = false;
    state.autosave_enabled = false;
    state.bridge_enabled = false;
    state.bridge_url = "http://127.0.0.1:9999".to_string();

    let cfg = state.to_user_config();
    let json = serde_json::to_string(&cfg).expect("serialize user config");
    let decoded: splat_models::UserConfig = serde_json::from_str(&json).expect("deserialize");

    let mut restored = AppState::new();
    restored.apply_user_config(&decoded);
    assert_eq!(restored.theme, ThemeMode::Light);
    assert_eq!(restored.accent, AccentPreset::Cyan);
    assert!(!restored.left_dock_open);
    assert!(!restored.right_inspector_open);
    assert!(!restored.autosave_enabled);
    assert!(!restored.bridge_enabled);
    assert_eq!(restored.bridge_url, "http://127.0.0.1:9999");
}

#[test]
fn test_mask_defocus_preview_and_sam_two_step_apply_undo() {
    let rgb = synthetic_rgb(48, 36);
    let init = GrayImage {
        width: 48,
        height: 36,
        data: vec![0u8; 48 * 36],
    };
    let mut ed = MaskEditorState::from_source(&rgb, &init);

    // Defocus preview renders full opaque RGBA frame without panic.
    ed.set_defocus_strength(0.65);
    ed.set_view(MaskView::Defocus);
    let rgba = ed.render_preview_rgba();
    assert_eq!(rgba.len(), 48 * 36 * 4);
    assert_eq!(rgba[3], 255);

    // Two-step SAM 3: preview -> hover -> apply Add -> Undo restores empty mask.
    let mut sam = vec![0u8; 48 * 36];
    for y in 10..20 {
        for x in 10..20 {
            sam[y * 48 + x] = 255;
        }
    }
    ed.set_sam_preview(GrayImage {
        width: 48,
        height: 36,
        data: sam,
    });
    assert!(ed.has_sam_preview());
    ed.set_sam_hover_action(Some(SamApplyAction::Add));
    let _ = ed.render_preview_rgba();

    assert!(ed.apply_sam_preview(SamApplyAction::Add));
    assert!(!ed.has_sam_preview());
    assert_eq!(ed.working_alpha()[15 * 48 + 15], 255);
    assert!(ed.can_undo());

    assert!(ed.undo());
    assert_eq!(ed.working_alpha()[15 * 48 + 15], 0);
}

#[test]
fn test_home_free_camera_uses_telephoto_spv1_and_hybrid_metadata() {
    let mut state = AppState::new();
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 60.0]],
        scales: vec![[0.1, 0.1, 0.05]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (3664, 4580, 13962.77));
    let mut spv1 = convert_packed_splat_to_spv1(&packed).unwrap();
    spv1.apply_camera_metadata(Some(3664), Some(4580), Some(13962.77), Some(60.25));
    state.imported_spv1 = Some(Arc::new(spv1));
    state.view_tab = ViewTab::Scene;

    let spv_home = state.home_free_camera();
    assert!((spv_home.distance - 60.25).abs() < 1e-3);
    assert!((spv_home.fov_deg - 18.628).abs() < 0.1);

    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.hybrid_ui.home_fov_deg = 18.612;
    state.hybrid_ui.home_pivot_depth_m = 93.8353;
    state.view_tab = ViewTab::Hybrid;

    let hyb_home = state.home_free_camera();
    assert!((hyb_home.distance - 93.8353).abs() < 1e-3);
    assert!((hyb_home.fov_deg - 18.612).abs() < 1e-3);
}

fn make_dummy_scene_result() -> Arc<SceneResult> {
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.02]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.8, 0.2, 0.2]],
        opacities: vec![0.95],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (32, 24, 400.0));
    let spv1 = Arc::new(convert_packed_splat_to_spv1(&packed).unwrap());
    Arc::new(SceneResult {
        packed,
        spv1,
        merged: g,
        timings: Vec::new(),
        device: ExecutionDevice::DirectMl,
    })
}

#[test]
fn test_active_spv1_returns_same_arc_without_cloning() {
    let mut state = AppState::default();
    state.scene_result = Some(make_dummy_scene_result());
    let a = state.active_spv1().expect("spv1 present");
    let b = state.active_spv1().expect("spv1 present");
    assert!(std::sync::Arc::ptr_eq(&a, &b));
}

#[test]
fn test_home_free_camera_uses_world_framing_and_metadata_overrides() {
    let mut positions = vec![[0.0_f32, 0.0, 2.0]; 99];
    for (i, p) in positions.iter_mut().enumerate() {
        p[0] = ((i % 10) as f32 - 4.5) * 0.2;
        p[1] = ((i / 10) as f32 - 4.5) * 0.2;
    }
    positions.push([0.0, 0.0, 10_000.0]);
    let g = Gaussians3D {
        means: positions,
        scales: vec![[0.05, 0.05, 0.05]; 100],
        quats: vec![[1.0, 0.0, 0.0, 0.0]; 100],
        colors_lin: vec![[0.5, 0.5, 0.5]; 100],
        opacities: vec![0.9; 100],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (512, 512, 512.0));
    let mut spv = convert_packed_splat_to_spv1(&packed).unwrap();
    spv.default_free_camera = true;
    let (expected_center, expected_dist) = spv.world_framing();

    let mut state = AppState::new();
    state.imported_spv1 = Some(Arc::new(spv));
    state.view_tab = ViewTab::Scene;

    let home = state.home_free_camera();
    assert_eq!(home.target, expected_center);
    assert!((home.distance - expected_dist).abs() < 1e-4);
    assert!((home.target[2] - 2.0).abs() < 0.5 && home.distance < 10.0);

    // Explicit focus_center / orbit_distance override geometry-derived framing.
    let mut overridden = (*state.imported_spv1.as_ref().unwrap().as_ref()).clone();
    overridden.focus_center = Some([1.0, -2.0, 4.0]);
    overridden.orbit_distance = Some(7.5);
    state.imported_spv1 = Some(Arc::new(overridden));

    let home_ov = state.home_free_camera();
    assert_eq!(home_ov.target, [1.0, -2.0, 4.0]);
    assert!((home_ov.distance - 7.5).abs() < 1e-4);

    // Partial overrides preserve the outlier-resistant framing for whichever field is absent.
    let mut target_only = (*state.imported_spv1.as_ref().unwrap().as_ref()).clone();
    target_only.focus_center = Some([0.25, -0.5, 2.0]);
    target_only.orbit_distance = None;
    let (_, expected_partial_dist) = target_only.world_framing();
    state.imported_spv1 = Some(Arc::new(target_only));
    let home_t = state.home_free_camera();
    assert_eq!(home_t.target, [0.25, -0.5, 2.0]);
    assert!((home_t.distance - expected_partial_dist).abs() < 1e-4);
    assert_eq!(home_t, state.home_free_camera());

    let mut dist_only = (*state.imported_spv1.as_ref().unwrap().as_ref()).clone();
    dist_only.focus_center = None;
    dist_only.orbit_distance = Some(4.5);
    let (expected_partial_center, _) = dist_only.world_framing();
    state.imported_spv1 = Some(Arc::new(dist_only));
    let home_d = state.home_free_camera();
    assert_eq!(home_d.target, expected_partial_center);
    assert!((home_d.distance - 4.5).abs() < 1e-4);
    assert_eq!(home_d, state.home_free_camera());
}

#[test]
fn test_compare_overlay_rect_height_fits_hybrid_on_portrait_viewport() {
    use splat_app::ui::viewport_stage::{compare_overlay_rect, framed_photo_rect};
    use splat_render::{CameraMode, CameraState};

    let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(400.0, 900.0));
    let rect = compare_overlay_rect(
        vp,
        1600,
        900,
        CameraMode::Free3D,
        &CameraState::default(),
        true,
    );
    assert!(
        (rect.height() - 900.0).abs() < 0.5,
        "expected height-fit 900px, got {}",
        rect.height()
    );
    assert!(
        (rect.width() - 1600.0).abs() < 0.5,
        "expected aspect-preserved 1600px, got {}",
        rect.width()
    );

    // Splat Free 3D uses contain-fit matching SplatRenderer's unified focal.
    let free_rect = compare_overlay_rect(
        vp,
        1600,
        900,
        CameraMode::Free3D,
        &CameraState::default(),
        false,
    );
    let base_fit = framed_photo_rect(vp, 1600, 900);
    assert!((free_rect.width() - 400.0).abs() < 0.5);
    assert!((free_rect.height() - 225.0).abs() < 0.5);
    assert_eq!(free_rect, base_fit);

    // Splat Framed applies zoom and pan relative to framed_photo_rect.
    let zoomed_cam = CameraState {
        yaw: 0.0,
        pitch: 0.0,
        zoom: 2.0,
        pan: [0.25, -0.5],
    };
    let framed_rect = compare_overlay_rect(vp, 1600, 900, CameraMode::Framed, &zoomed_cam, false);
    assert!((framed_rect.width() - 800.0).abs() < 0.5);
    assert!((framed_rect.height() - 450.0).abs() < 0.5);
    assert!((framed_rect.center().x - (base_fit.center().x + 100.0)).abs() < 0.5);
    assert!((framed_rect.center().y - (base_fit.center().y - 112.5)).abs() < 0.5);
}

#[test]
fn test_project_axis_gizmo_axes_sorts_back_to_front() {
    use splat_app::ui::viewport_stage::project_axis_gizmo_axes;
    use splat_render::AxisPreset;

    let axes = project_axis_gizmo_axes(0.3, -0.2);
    assert_eq!(axes.len(), 6);
    for w in axes.windows(2) {
        assert!(
            w[0].1[2] <= w[1].1[2] + 1e-6,
            "axes not sorted back-to-front: {axes:?}"
        );
    }

    let id = project_axis_gizmo_axes(0.0, 0.0);
    let find = |preset: AxisPreset| id.iter().find(|(p, _)| *p == preset).unwrap().1;
    assert_eq!(find(AxisPreset::Right), [1.0, 0.0, 0.0]);
    assert_eq!(find(AxisPreset::Left), [-1.0, 0.0, 0.0]);
    assert_eq!(find(AxisPreset::Bottom), [0.0, 1.0, 0.0]);
    assert_eq!(find(AxisPreset::Top), [0.0, -1.0, 0.0]);
    assert_eq!(find(AxisPreset::Front), [0.0, 0.0, -1.0]);
    assert_eq!(find(AxisPreset::Back), [0.0, 0.0, 1.0]);
}

#[test]
fn test_hybrid_telemetry_parts_formats_focal_splats_objects_and_fps() {
    use splat_app::ui::telemetry_bar::{
        format_splat_count, fov_to_35mm_equiv, hybrid_telemetry_parts,
    };

    assert_eq!(fov_to_35mm_equiv(45.0), 29);
    assert_eq!(fov_to_35mm_equiv(18.612), 73);
    assert_eq!(format_splat_count(42_500), "42500 splats");
    assert_eq!(format_splat_count(1_250_000), "1.25M splats");

    let parts = hybrid_telemetry_parts(45.0, 1_250_000, 4, 59.6);
    assert_eq!(parts, vec!["f≈29mm", "1.25M splats", "4 obj", "60 FPS"]);

    let idle_parts = hybrid_telemetry_parts(45.0, 0, 0, 0.0);
    assert_eq!(idle_parts, vec!["f≈29mm", "0 obj"]);
}

fn make_hybrid_item(
    id: &str,
    label: &str,
    has_mesh: bool,
    has_splat: bool,
) -> splat_render::HybridItemState {
    splat_render::HybridItemState {
        id: id.to_string(),
        label: label.to_string(),
        prompt: None,
        prompt_slug: None,
        is_instance: false,
        depth_m: 10.0,
        display: splat_render::ObjectDisplayMode::Mesh,
        has_mesh,
        has_splat,
        cutout_applied: false,
        length_factor: 1.0,
        pivot: "front".to_string(),
        axis_long: [0.0, 0.0, 1.0],
        z_front: 1.0,
        bounds_min: [-0.5, -0.5, -1.0],
        bounds_max: [0.5, 0.5, 1.0],
        base_pos: [0.0, 0.0, 10.0],
        base_scale: [1.0, 1.0, 1.0],
        yaw_deg: 0.0,
        tint_rgb: None,
        sway_amp: None,
        sway_phase: None,
        glb_rel: has_mesh.then(|| format!("{id}.glb")),
        splat_rel: has_splat.then(|| format!("{id}.ply")),
    }
}

fn make_state_with_hybrid_item(
    id: &str,
    has_mesh: bool,
    has_splat: bool,
    bridge_scene_ref: Option<&str>,
) -> AppState {
    let mut state = AppState::new();
    let mut item = make_hybrid_item(id, "car", has_mesh, has_splat);
    item.display = if has_mesh {
        splat_render::ObjectDisplayMode::Mesh
    } else if has_splat {
        splat_render::ObjectDisplayMode::Splat
    } else {
        splat_render::ObjectDisplayMode::Off
    };
    state.hybrid_ui.items.push(item);
    state.hybrid_ui.bridge_scene_ref = bridge_scene_ref.map(str::to_string);
    state
}

#[test]
fn test_hybrid_display_shortcut_guards_capability_and_emits_bridge_patch() {
    use splat_app::state::apply_hybrid_display_shortcut;
    use splat_render::ObjectDisplayMode;

    let mut state = make_state_with_hybrid_item("car_0", true, false, Some("job_1"));
    state.hybrid_ui.selected_id = Some("car_0".into());

    // Mesh-only item ignores Splat shortcut.
    assert!(apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Splat).is_none());
    assert_eq!(state.hybrid_ui.items[0].display, ObjectDisplayMode::Mesh);

    // Repeating active mode is a no-op.
    assert!(apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Mesh).is_none());

    // Hide succeeds and emits BridgePatchPropsVisibility for bridge-backed scene.
    let cmd = apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Off);
    assert_eq!(state.hybrid_ui.items[0].display, ObjectDisplayMode::Off);
    match cmd {
        Some(WorkerCommand::BridgePatchPropsVisibility {
            url,
            scene_ref,
            updates,
        }) => {
            assert_eq!(url, state.bridge_url);
            assert_eq!(scene_ref, "job_1");
            assert_eq!(updates.get("car_0").map(String::as_str), Some("off"));
            assert_eq!(updates.len(), 1);
        }
        other => panic!("expected BridgePatchPropsVisibility, got {other:?}"),
    }

    // Restoring to Mesh works and emits "mesh".
    let mesh_cmd = apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Mesh);
    assert_eq!(state.hybrid_ui.items[0].display, ObjectDisplayMode::Mesh);
    match mesh_cmd {
        Some(WorkerCommand::BridgePatchPropsVisibility { updates, .. }) => {
            assert_eq!(updates.get("car_0").map(String::as_str), Some("mesh"));
        }
        other => panic!("expected BridgePatchPropsVisibility, got {other:?}"),
    }

    // Splat-only item ignores Mesh shortcut and allows Splat/Off without bridge_scene_ref.
    let mut splat_state = make_state_with_hybrid_item("lamp_1", false, true, None);
    splat_state.hybrid_ui.selected_id = Some("lamp_1".into());
    assert!(apply_hybrid_display_shortcut(&mut splat_state, ObjectDisplayMode::Mesh).is_none());
    assert_eq!(
        splat_state.hybrid_ui.items[0].display,
        ObjectDisplayMode::Splat
    );
    assert!(apply_hybrid_display_shortcut(&mut splat_state, ObjectDisplayMode::Off).is_none());
    assert_eq!(
        splat_state.hybrid_ui.items[0].display,
        ObjectDisplayMode::Off
    );
    assert!(apply_hybrid_display_shortcut(&mut splat_state, ObjectDisplayMode::Splat).is_none());
    assert_eq!(
        splat_state.hybrid_ui.items[0].display,
        ObjectDisplayMode::Splat
    );

    // No selection returns None without mutating items.
    splat_state.hybrid_ui.selected_id = None;
    assert!(apply_hybrid_display_shortcut(&mut splat_state, ObjectDisplayMode::Off).is_none());
    assert_eq!(
        splat_state.hybrid_ui.items[0].display,
        ObjectDisplayMode::Splat
    );
}

#[test]
fn test_hybrid_outliner_class_filter_and_summary() {
    use splat_app::ui::right_inspector::{matches_outliner_filter, summarize_object_classes};

    let items = vec![
        make_hybrid_item("car_0", "Car", true, true),
        make_hybrid_item("lantern_2", " lantern ", true, false),
        make_hybrid_item("car_1", "car", true, false),
        make_hybrid_item("misc_0", "", true, false),
    ];

    let summary = summarize_object_classes(&items);
    assert_eq!(
        summary,
        vec![
            ("car".to_string(), 2),
            ("lantern".to_string(), 1),
            ("object".to_string(), 1),
        ]
    );

    assert!(matches_outliner_filter(&items[0], "", "all"));
    assert!(matches_outliner_filter(&items[0], "", "car"));
    assert!(matches_outliner_filter(&items[0], "", "CAR"));
    assert!(!matches_outliner_filter(&items[1], "", "car"));
    assert!(matches_outliner_filter(&items[1], "tern", "lantern"));
    assert!(matches_outliner_filter(&items[2], "car_1", "car"));
    assert!(!matches_outliner_filter(&items[2], "car_0", "car"));
    assert!(matches_outliner_filter(&items[3], "misc", "object"));
}

#[test]
fn test_flow_brush_rgba_roundtrip_and_stationary_drag_guard() {
    use splat_app::flow_brush::{FlowBrushState, FlowBrushTool};

    assert_eq!(splat_app::HybridUiState::default().flow_map_rev, 0);

    let mut fb = FlowBrushState::default();
    fb.resize_for_photo(1600, 800);
    assert_eq!((fb.width, fb.height), (768, 384));
    // Unpainted cell encodes alpha = 0 (NOT 255).
    let empty_png = fb.encode_png().unwrap();
    let img = image::load_from_memory(&empty_png).unwrap().to_rgba8();
    assert_eq!(img.get_pixel(0, 0)[3], 0);
    // Stationary click / <= 0.5px drag does not inject downward (0, 1) flow.
    fb.tool = FlowBrushTool::Flow;
    fb.paint_stroke_step(100.0, 100.0, None);
    fb.paint_stroke_step(100.3, 100.0, Some((100.0, 100.0)));
    let cell = fb.grid[100 * fb.width as usize + 100];
    assert!(
        cell[0].abs() < 1e-4 && cell[1].abs() < 1e-4,
        "stationary drag injected flow: {cell:?}"
    );
    // Strong rightward drag encodes R > 200, G ~ 128, A > 128; load_png round-trips it.
    fb.paint_stroke_step(110.0, 100.0, Some((100.0, 100.0)));
    fb.tool = FlowBrushTool::Foam;
    fb.paint_stroke_step(110.0, 100.0, None);
    let png = fb.encode_png().unwrap();
    let raw_px = image::load_from_memory(&png)
        .unwrap()
        .to_rgba8()
        .get_pixel(110, 100)
        .0;
    assert!(
        raw_px[0] > 200
            && (i16::from(raw_px[1]) - 128).abs() <= 2
            && raw_px[2] > 50
            && raw_px[3] > 128,
        "unexpected encoded RGBA pixel: {raw_px:?}"
    );
    let mut loaded = FlowBrushState::default();
    loaded.load_png(&png).unwrap();
    assert_eq!((loaded.width, loaded.height), (768, 384));
    let c = loaded.grid[100 * loaded.width as usize + 110];
    assert!(
        c[0] > 0.5 && c[1].abs() < 0.15 && c[2] > 0.2 && c[3] > 0.5,
        "bad round-trip: {c:?}"
    );
    assert!(!loaded.undo());
    // AddMask raises mask without altering flow vector.
    fb.tool = FlowBrushTool::AddMask;
    fb.paint_stroke_step(200.0, 200.0, None);
    let added = fb.grid[200 * fb.width as usize + 200];
    assert!(added[0].abs() < 1e-4 && added[1].abs() < 1e-4 && added[3] > 0.5);
    // Erase clears mask and zeroes vx/vy/turbulence below threshold.
    fb.tool = FlowBrushTool::Erase;
    fb.paint_stroke_step(110.0, 100.0, None);
    fb.paint_stroke_step(110.0, 100.0, None);
    let erased = fb.grid[100 * fb.width as usize + 110];
    assert_eq!(erased, [0.0, 0.0, 0.0, 0.0]);
    // Reset + Undo restores previous content.
    fb.tool = FlowBrushTool::AddMask;
    fb.paint_stroke_step(110.0, 100.0, None);
    fb.reset();
    assert_eq!(fb.grid[100 * fb.width as usize + 110][3], 0.0);
    assert!(fb.undo());
    assert!(fb.grid[100 * fb.width as usize + 110][3] > 0.5);
    // Corrupt PNG bytes return Err.
    assert!(loaded.load_png(b"not a png").is_err());
    // Oversized PNG is clamped to MAX_FLOW_EDGE while preserving aspect ratio.
    let mut big = image::RgbaImage::new(1024, 512);
    big.put_pixel(512, 256, image::Rgba([255, 128, 200, 255]));
    let mut big_bytes = Vec::new();
    big.write_to(
        &mut std::io::Cursor::new(&mut big_bytes),
        image::ImageFormat::Png,
    )
    .unwrap();
    loaded.load_png(&big_bytes).unwrap();
    assert_eq!((loaded.width, loaded.height), (768, 384));
    let mid = loaded.grid[192 * 768 + 384];
    assert!(
        mid[0] > 0.9 && mid[2] > 0.7 && mid[3] > 0.9,
        "bad downscaled load: {mid:?}"
    );
}

#[test]
fn test_flow_brush_slow_drag_accumulates_past_threshold() {
    use splat_app::flow_brush::{FlowBrushState, FlowBrushTool};

    let mut fb = FlowBrushState::default();
    fb.resize_for_photo(768, 384);
    fb.tool = FlowBrushTool::Flow;

    // Direct step guard returns false when <= 0.5px and true when > 0.5px.
    assert!(!fb.paint_stroke_step(100.0, 100.0, None));
    assert!(!fb.paint_stroke_step(100.3, 100.0, Some((100.0, 100.0))));

    // Slow drag starting at x=100.0 stepping by +0.3px per frame across 3.0px.
    fb.begin_stroke(100.0, 100.0);
    assert!(!fb.can_undo());
    fb.continue_stroke(100.3, 100.0);
    assert!(!fb.can_undo());
    let before = fb.grid[100 * fb.width as usize + 100];
    assert_eq!(before, [0.0, 0.0, 0.0, 0.0]);

    for step in 2..=10 {
        fb.continue_stroke(100.0 + step as f32 * 0.3, 100.0);
    }
    fb.end_stroke();

    let painted = fb.grid[100 * fb.width as usize + 103];
    assert!(
        painted[0] > 0.9 && painted[1].abs() < 1e-4 && painted[3] > 0.5,
        "slow 0.3px drag failed to paint flow: {painted:?}"
    );
    // Entire slow stroke produced exactly one lazy undo snapshot.
    assert!(fb.undo());
    assert!(!fb.can_undo());
    assert_eq!(fb.grid[100 * fb.width as usize + 103], [0.0, 0.0, 0.0, 0.0]);

    // Stationary click + tiny sub-threshold drag pushes no undo snapshot.
    fb.begin_stroke(120.0, 120.0);
    fb.continue_stroke(120.3, 120.0);
    fb.end_stroke();
    assert!(!fb.can_undo());
}

#[test]
fn test_flow_brush_canvas_fit_preserves_portrait_and_landscape_aspect() {
    use splat_app::flow_brush::fit_flow_canvas_size;

    // Portrait 1:2 inside wide modal fits to height 440 -> width 220 (exact 0.5 aspect).
    let (pw, ph) = fit_flow_canvas_size(680.0, 0.5);
    assert!(
        (ph - 440.0).abs() < 1e-4,
        "expected portrait h=440, got {ph}"
    );
    assert!(
        (pw - 220.0).abs() < 1e-4,
        "expected portrait w=220, got {pw}"
    );
    assert!((pw / ph - 0.5).abs() < 1e-4);

    // Portrait 9:16 photo (0.5625) fits to height 440 -> width 247.5.
    let (pw2, ph2) = fit_flow_canvas_size(680.0, 9.0 / 16.0);
    assert!((ph2 - 440.0).abs() < 1e-4);
    assert!((pw2 / ph2 - 9.0 / 16.0).abs() < 1e-4);

    // Landscape 2:1 inside wide modal fits to width 680 -> height 340 (exact 2.0 aspect).
    let (lw, lh) = fit_flow_canvas_size(800.0, 2.0);
    assert!(
        (lw - 680.0).abs() < 1e-4,
        "expected landscape w=680, got {lw}"
    );
    assert!(
        (lh - 340.0).abs() < 1e-4,
        "expected landscape h=340, got {lh}"
    );
    assert!((lw / lh - 2.0).abs() < 1e-4);
}

#[test]
fn test_apply_light_kind_defaults_covers_traffic_light_and_steady() {
    use splat_app::ui::effects_panel::{apply_light_kind_defaults, LIGHT_KINDS, LIGHT_PRESETS};
    use splat_render::LightEmitter;

    assert!(
        LIGHT_KINDS.iter().any(|(id, _)| *id == "traffic_light"),
        "LIGHT_KINDS must use traffic_light ID"
    );
    assert!(
        !LIGHT_KINDS.iter().any(|(id, _)| *id == "traffic"),
        "LIGHT_KINDS must not contain legacy traffic ID"
    );
    assert!(
        LIGHT_PRESETS.iter().any(|(id, _)| *id == "steady"),
        "LIGHT_PRESETS must include steady"
    );

    let mut light = LightEmitter {
        id: "l1".to_string(),
        kind: "lantern".to_string(),
        preset: "lantern_flicker".to_string(),
        position_cv: [1.0, 2.0, 15.0],
        color_rgb: [0.9, 0.8, 0.7],
        radius_m: 1.0,
        intensity: 1.2,
        amplitude: 0.25,
        speed: 1.0,
        phase: 0.0,
        halo_size: 1.0,
        cone: true,
        cone_length_m: 5.0,
        cone_angle_rad: 0.2,
        cone_yaw_deg: 0.0,
        cone_pitch_deg: 0.0,
        ray_intensity: 0.5,
        ray_speed: 0.5,
        enabled: true,
        source_label: "manual".to_string(),
    };

    apply_light_kind_defaults(&mut light, "traffic_light");
    assert_eq!(light.kind, "traffic_light");
    assert_eq!(light.preset, "traffic_blink");
    assert!(!light.cone);
    assert!((light.halo_size - 2.4).abs() < 1e-5);
    assert_eq!(light.position_cv, [1.0, 2.0, 15.0]);

    apply_light_kind_defaults(&mut light, "headlight");
    assert_eq!(light.kind, "headlight");
    assert_eq!(light.preset, "headlight_flare");
    assert!(light.cone);
    assert!((light.cone_length_m - 11.0).abs() < 1e-5);
    assert!((light.cone_angle_rad - 0.42).abs() < 1e-5);
    assert!((light.ray_intensity - 1.25).abs() < 1e-5);
    assert!((light.ray_speed - 1.0).abs() < 1e-5);
    assert!((light.halo_size - 3.2).abs() < 1e-5);

    apply_light_kind_defaults(&mut light, "streetlight");
    assert_eq!(light.kind, "streetlight");
    assert_eq!(light.preset, "streetlight_shimmer");
    assert!(light.cone);
    assert!((light.cone_length_m - 10.0).abs() < 1e-5);
    assert!((light.cone_angle_rad - 0.45).abs() < 1e-5);
    assert!((light.ray_intensity - 1.0).abs() < 1e-5);
    assert!((light.ray_speed - 1.0).abs() < 1e-5);
    assert!((light.halo_size - 3.4).abs() < 1e-5);

    apply_light_kind_defaults(&mut light, "lantern");
    assert_eq!(light.kind, "lantern");
    assert_eq!(light.preset, "lantern_flicker");
    assert!(!light.cone);
    assert!((light.halo_size - 3.0).abs() < 1e-5);

    apply_light_kind_defaults(&mut light, "taillight");
    assert_eq!(light.kind, "taillight");
    assert_eq!(light.preset, "taillight_glow");
    assert!(!light.cone);
    assert!((light.halo_size - 2.6).abs() < 1e-5);
}

#[test]
fn test_prompt_groups_summary_and_wind_targets_filtering() {
    use splat_app::ui::effects_panel::{
        resolve_active_wind_types, summarize_prompt_groups, summarize_wind_classes,
        toggle_wind_target_type, WATER_PRESETS,
    };
    use splat_app::ui::right_inspector::matches_outliner_filter;
    use splat_render::ObjectDisplayMode;

    assert_eq!(
        WATER_PRESETS.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        vec!["calm_lake", "rippling_river", "waterfall_cascade"]
    );

    let mut l0 = make_hybrid_item("l_0", "lantern", true, true);
    l0.prompt = Some("Red Paper Lantern".to_string());
    l0.prompt_slug = Some("red_paper_lantern".to_string());
    l0.cutout_applied = true;

    let mut l1 = make_hybrid_item("l_1", "lantern", true, false);
    l1.prompt = Some("red paper lantern".to_string());
    l1.prompt_slug = Some("red_paper_lantern".to_string());
    l1.display = ObjectDisplayMode::Off;

    let mut tree = make_hybrid_item("t_0", "pine tree", true, false);
    tree.is_instance = true;
    tree.cutout_applied = false;

    let car = make_hybrid_item("c_0", "car", true, false);
    let items = vec![l0, l1, tree, car];

    // Prompt groups exclude plain non-prompt auto objects like car_0.
    let groups = summarize_prompt_groups(&items);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].key, "pine tree");
    assert_eq!(groups[0].label, "pine tree");
    assert_eq!(groups[0].prompt_slug, "pine_tree");
    assert_eq!(groups[0].total, 1);
    assert_eq!(groups[0].enabled_count, 1);
    assert_eq!(groups[0].cutout_count, 0);
    assert_eq!(groups[0].recon_mode, "instanced");

    assert_eq!(groups[1].key, "red paper lantern");
    assert_eq!(groups[1].prompt_slug, "red_paper_lantern");
    assert_eq!(groups[1].total, 2);
    assert_eq!(groups[1].enabled_count, 1);
    assert_eq!(groups[1].cutout_count, 1);
    assert_eq!(groups[1].recon_mode, "unique");

    // Inspect-in-outliner jump query on prompt text matches both lantern items.
    assert!(matches_outliner_filter(
        &items[0],
        "red paper lantern",
        "all"
    ));
    assert!(matches_outliner_filter(
        &items[1],
        "red paper lantern",
        "all"
    ));
    assert!(!matches_outliner_filter(
        &items[3],
        "red paper lantern",
        "all"
    ));

    // Wind targets: Auto (None), All, None (Some(vec![])), and chip toggle.
    let classes = summarize_wind_classes(&items);
    assert_eq!(
        classes,
        vec![
            ("lantern".to_string(), 2),
            ("car".to_string(), 1),
            ("pine tree".to_string(), 1),
        ]
    );
    assert_eq!(
        resolve_active_wind_types(&items, None),
        vec!["lantern".to_string(), "pine tree".to_string()]
    );
    let all_types: Vec<String> = classes.iter().map(|(k, _)| k.clone()).collect();
    assert_eq!(
        resolve_active_wind_types(&items, Some(&all_types)),
        vec![
            "car".to_string(),
            "lantern".to_string(),
            "pine tree".to_string()
        ]
    );
    assert!(resolve_active_wind_types(&items, Some(&[])).is_empty());

    // Toggling off "lantern" from Auto leaves only "pine tree"; toggling on "car" adds it.
    let after_off = toggle_wind_target_type(&items, None, "lantern");
    assert_eq!(after_off, vec!["pine tree".to_string()]);
    let after_on = toggle_wind_target_type(&items, Some(&after_off), "car");
    assert_eq!(after_on, vec!["car".to_string(), "pine tree".to_string()]);
}

#[test]
fn test_video_keyframe_capture_and_jump_in_framed_and_world_space_modes() {
    use splat_app::ui::video_panel::{current_camera_pose_for_view, home_camera_pose_cv};
    use splat_render::{framed_to_free, free_orbit_camera_pose, CameraMode, FreeCameraState};

    let mut state = AppState::new();
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 4.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let mut spv =
        splat_core::pack_gaussians_to_spv1(&g, 1280, 720, 1000.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    spv.focus_center = Some([0.0, 0.0, 4.0]);
    state.imported_spv1 = Some(Arc::new(spv));
    state.view_tab = ViewTab::Scene;

    // Framed mode capture converts state.camera via framed_to_free instead of stale free_camera.
    state.camera_mode = CameraMode::Framed;
    state.camera.yaw = 0.1;
    state.camera.zoom = 2.0;
    state.free_camera = FreeCameraState::default();

    let expected_free = framed_to_free(&state.camera, [0.0, 0.0, 4.0], 720, 1000.0);
    let (_, expected_pos, _) = free_orbit_camera_pose(&expected_free);
    let captured = current_camera_pose_for_view(&state, false);
    assert_eq!(captured.target, expected_free.target);
    assert!((captured.fov_deg - expected_free.fov_deg).abs() < 1e-4);
    for k in 0..3 {
        assert!(
            (captured.position[k] - expected_pos[k]).abs() < 1e-4,
            "captured position[{k}] mismatch: {:?} vs {:?}",
            captured.position,
            expected_pos
        );
    }
    assert!(
        captured.position[0].abs() > 0.05 && (captured.position[2] - 2.0).abs() < 0.05,
        "expected tilted/zoomed Framed pose, got {:?}",
        captured.position
    );

    // World-space default_free_camera scene home pose is centered on scene, not origin.
    let mut world_spv =
        splat_core::pack_gaussians_to_spv1(&g, 1280, 720, 1000.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    world_spv.default_free_camera = true;
    world_spv.focus_center = Some([10.0, 2.0, -5.0]);
    world_spv.orbit_distance = Some(8.0);
    state.imported_spv1 = Some(Arc::new(world_spv));

    let world_home = home_camera_pose_cv(&state, false);
    assert_ne!(world_home.position, [0.0, 0.0, 0.0]);
    for (a, b) in world_home.target.iter().zip([10.0_f32, 2.0, -5.0]) {
        assert!((a - b).abs() < 1e-4);
    }

    // Carry-over #1: Splat export while on Hybrid tab still gets SPV1 home camera.
    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.hybrid_ui.home_pivot_depth_m = 25.0;
    state.hybrid_ui.home_fov_deg = 60.0;
    state.view_tab = ViewTab::Hybrid;

    let splat_home_from_hybrid_tab = home_camera_pose_cv(&state, false);
    assert_eq!(splat_home_from_hybrid_tab.position, world_home.position);
    assert_eq!(splat_home_from_hybrid_tab.target, world_home.target);
    assert_eq!(splat_home_from_hybrid_tab.fov_deg, world_home.fov_deg);

    let hybrid_home = home_camera_pose_cv(&state, true);
    assert_eq!(hybrid_home.position, [0.0, 0.0, 0.0]);
    assert_eq!(hybrid_home.target, [0.0, 0.0, 25.0]);
    assert_eq!(hybrid_home.fov_deg, 60.0);

    // Carry-over #2: cold Hybrid export with needs_reload omits stale item_overrides and effects.
    state
        .hybrid_ui
        .items
        .push(make_hybrid_item("stale_0", "car", true, false));
    state.hybrid_ui.needs_reload = true;
    let cold_snap = state.hybrid_render_snapshot();
    assert!(
        cold_snap.item_overrides.is_empty(),
        "needs_reload must guard item_overrides against stale IDs"
    );
    assert!(
        cold_snap.effects.is_none(),
        "needs_reload must guard effects against overwriting newly loaded effects.json"
    );
    state.hybrid_ui.needs_reload = false;
    let warm_snap = state.hybrid_render_snapshot();
    assert!(warm_snap.item_overrides.contains_key("stale_0"));
    assert!(warm_snap.effects.is_some());
}

#[test]
fn test_camera_preview_prev_playing_save_and_restore() {
    let mut state = AppState::new();
    assert_eq!(state.camera_preview_prev_playing, None);

    // Paused before preview -> restored to false when stopped.
    state.hybrid_ui.playing = false;
    state.camera_preview_prev_playing = Some(state.hybrid_ui.playing);
    state.hybrid_ui.playing = true;
    state.camera_preview_active = true;
    state.stop_camera_preview(false);
    assert!(!state.hybrid_ui.playing);
    assert_eq!(state.camera_preview_prev_playing, None);

    // Playing before preview -> restored to true when stopped.
    state.hybrid_ui.playing = true;
    state.camera_preview_prev_playing = Some(state.hybrid_ui.playing);
    state.camera_preview_active = true;
    state.stop_camera_preview(false);
    assert!(state.hybrid_ui.playing);
    assert_eq!(state.camera_preview_prev_playing, None);
}

#[test]
fn test_build_mp4_export_command_overlay_fallback_and_ply_gate() {
    use splat_app::ui::video_panel::build_mp4_export_command;

    let mut state = AppState::new();
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 4.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let spv =
        splat_core::pack_gaussians_to_spv1(&g, 640, 480, 500.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    state.imported_spv1 = Some(Arc::new(spv));
    state
        .hybrid_ui
        .effects
        .camera_motion
        .overlay_transition
        .enabled = true;

    // 1. Photo loaded + active_photo_path set: sends BOTH photo_path AND fallback overlay_photo.
    state.preview_photo = Some(synthetic_rgb(16, 12));
    state.active_photo_path = Some(PathBuf::from("photo.jpg"));
    match build_mp4_export_command(&state, PathBuf::from("out.mp4"))
        .expect("should build spv1 export")
    {
        WorkerCommand::ExportCameraPathMp4 {
            photo_path, opts, ..
        } => {
            assert_eq!(photo_path, Some(PathBuf::from("photo.jpg")));
            assert!(
                opts.overlay_photo.is_some(),
                "must pass preview_photo fallback even when photo_path is Some"
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // 2. Imported .ply/.splat (preview_photo is None): neither photo_path nor overlay_photo sent.
    state.preview_photo = None;
    state.active_photo_path = Some(PathBuf::from("imported.ply"));
    match build_mp4_export_command(&state, PathBuf::from("out.mp4"))
        .expect("should build spv1 export")
    {
        WorkerCommand::ExportCameraPathMp4 {
            photo_path, opts, ..
        } => {
            assert_eq!(photo_path, None);
            assert!(opts.overlay_photo.is_none());
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // 3. Cold Hybrid export (needs_reload = true) forwards snapshot.effects = None and fallback
    // overlay_photo even when stale previous-scene overlay_transition.enabled is false.
    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.hybrid_ui.needs_reload = true;
    state.video_source_hybrid = true;
    state
        .hybrid_ui
        .effects
        .camera_motion
        .overlay_transition
        .enabled = false;
    state.preview_photo = Some(synthetic_rgb(16, 12));
    state.active_photo_path = Some(PathBuf::from("new_scene.jpg"));
    match build_mp4_export_command(&state, PathBuf::from("out.mp4"))
        .expect("should build hybrid export")
    {
        WorkerCommand::ExportHybridMp4 {
            snapshot,
            home_pose,
            photo_path,
            opts,
            ..
        } => {
            assert!(snapshot.effects.is_none());
            assert!(home_pose.is_none());
            assert_eq!(photo_path, Some(PathBuf::from("new_scene.jpg")));
            assert!(opts.overlay_photo.is_some());
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn test_stop_camera_preview_on_tab_switch_resets_compare_opacity() {
    let mut state = AppState::new();
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 4.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let mut spv =
        splat_core::pack_gaussians_to_spv1(&g, 1280, 720, 1000.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    spv.default_free_camera = true;
    spv.focus_center = Some([5.0, 1.0, -3.0]);
    spv.orbit_distance = Some(7.0);
    state.imported_spv1 = Some(Arc::new(spv));
    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.view_tab = ViewTab::Hybrid;
    assert!(!state.hybrid_ui.effects_dirty);

    // Stopping when preview is NOT active must preserve manual compare_opacity.
    state
        .hybrid_ui
        .effects
        .camera_motion
        .overlay_transition
        .enabled = true;
    state.compare_opacity = 0.5;
    state.stop_camera_preview(false);
    assert_eq!(state.compare_opacity, 0.5);

    // Active preview stops cleanly on tab switch and resets compare_opacity + restores new tab home.
    state.camera_preview_active = true;
    state.camera_preview_started_at = Some(1.0);
    state.camera_preview_time_s = Some(1.5);
    state.compare_opacity = 0.8;

    assert!(state.switch_view_tab(ViewTab::Scene));
    assert!(!state.camera_preview_active);
    assert!(state.camera_preview_started_at.is_none());
    assert!(state.camera_preview_time_s.is_none());
    assert_eq!(state.compare_opacity, 0.0);
    assert_eq!(state.free_camera.target, [5.0, 1.0, -3.0]);
}

#[test]
fn test_can_save_local_effects_guards_needs_reload() {
    use splat_app::ui::video_panel::can_save_local_effects;

    let mut state = AppState::new();
    assert!(!can_save_local_effects(&state));

    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.hybrid_ui.needs_reload = true;
    assert!(
        !can_save_local_effects(&state),
        "must not overwrite new scene effects.json while needs_reload is true"
    );

    state.hybrid_ui.needs_reload = false;
    assert!(can_save_local_effects(&state));
}

#[test]
fn test_project_splat_path_overlay_projects_in_front_and_culls_behind() {
    use splat_app::ui::viewport_stage::project_splat_path_overlay;
    use splat_render::{view_direction, world_to_camera_matrix};

    let draw_rect =
        egui::Rect::from_min_max(egui::Pos2::new(100.0, 50.0), egui::Pos2::new(500.0, 350.0));
    let center = draw_rect.center();
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let pts = [[0.0, 0.0, 5.0], [2.0, 0.0, 5.0], [0.0, 0.0, -1.0]];

    let projected = project_splat_path_overlay(&pts, identity, [0.0, 0.0, 0.0], 500.0, draw_rect);
    assert_eq!(projected.len(), 2, "behind-camera point must be culled");
    assert!((projected[0].x - center.x).abs() < 1e-4);
    assert!((projected[0].y - center.y).abs() < 1e-4);
    assert!(projected[1].x > center.x);
    assert!((projected[1].x - (center.x + 200.0)).abs() < 1e-4);
    assert!((projected[1].y - center.y).abs() < 1e-4);

    // Rotated camera confirms column-major `Mat3::to_cols_array_2d()` convention.
    let (yaw, pitch) = (0.4_f32, -0.25_f32);
    let rot_cols = world_to_camera_matrix(yaw, pitch).to_cols_array_2d();
    let fwd = view_direction(yaw, pitch);
    let cam_pos = [1.0, -0.5, 2.0];
    let target = [
        cam_pos[0] + fwd[0] * 5.0,
        cam_pos[1] + fwd[1] * 5.0,
        cam_pos[2] + fwd[2] * 5.0,
    ];
    let behind = [
        cam_pos[0] - fwd[0] * 1.0,
        cam_pos[1] - fwd[1] * 1.0,
        cam_pos[2] - fwd[2] * 1.0,
    ];
    let rot_proj =
        project_splat_path_overlay(&[target, behind], rot_cols, cam_pos, 500.0, draw_rect);
    assert_eq!(rot_proj.len(), 1);
    assert!((rot_proj[0].x - center.x).abs() < 1e-3);
    assert!((rot_proj[0].y - center.y).abs() < 1e-3);
}

#[test]
fn test_resolve_export_uses_hybrid_respects_switcher_when_both_available() {
    use splat_app::state::resolve_export_uses_hybrid;

    let mut state = AppState::new();
    assert!(!resolve_export_uses_hybrid(&state));

    // Only SPV1 loaded -> always false regardless of toggle.
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 4.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let spv =
        splat_core::pack_gaussians_to_spv1(&g, 1280, 720, 1000.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    state.imported_spv1 = Some(Arc::new(spv));
    state.video_source_hybrid = true;
    assert!(!resolve_export_uses_hybrid(&state));
    state.video_source_hybrid = false;
    assert!(!resolve_export_uses_hybrid(&state));

    // Only Hybrid loaded -> always true regardless of toggle.
    state.imported_spv1 = None;
    state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
    state.video_source_hybrid = false;
    assert!(resolve_export_uses_hybrid(&state));
    state.video_source_hybrid = true;
    assert!(resolve_export_uses_hybrid(&state));

    // Both loaded -> honors video_source_hybrid switcher.
    let spv2 =
        splat_core::pack_gaussians_to_spv1(&g, 1280, 720, 1000.0, splat_core::DEFAULT_SPV1_LIMIT)
            .unwrap();
    state.imported_spv1 = Some(Arc::new(spv2));
    state.video_source_hybrid = false;
    assert!(!resolve_export_uses_hybrid(&state));
    state.video_source_hybrid = true;
    assert!(resolve_export_uses_hybrid(&state));
}

#[test]
fn test_defocus_preview_single_pass_and_bilinear_upsample() {
    // 1. Single-pass composite avoids double-composite darkening at a semi-transparent boundary.
    let w = 64u32;
    let h = 64u32;
    let mut rgb_data = vec![0u8; (w * h * 3) as usize];
    let mut alpha_data = vec![0u8; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 3;
            if x < 31 {
                rgb_data[idx] = 200;
                rgb_data[idx + 1] = 200;
                rgb_data[idx + 2] = 200;
                alpha_data[y * w as usize + x] = 0;
            } else if x == 31 {
                rgb_data[idx] = 0;
                rgb_data[idx + 1] = 0;
                rgb_data[idx + 2] = 0;
                // alpha = 175 -> bg_weight = (1 - 175/255 * 1.5).max(0) = 0, so pure bg is ~200.
                alpha_data[y * w as usize + x] = 175;
            } else {
                rgb_data[idx] = 0;
                rgb_data[idx + 1] = 0;
                rgb_data[idx + 2] = 0;
                alpha_data[y * w as usize + x] = 255;
            }
        }
    }
    let mut editor = MaskEditorState::new(
        RgbImage {
            width: w,
            height: h,
            data: rgb_data,
        },
        GrayImage {
            width: w,
            height: h,
            data: alpha_data,
        },
    );
    editor.set_edge_params(0, 0);
    editor.set_defocus_strength(0.5);
    editor.set_view(MaskView::Defocus);
    let rgba = editor.render_preview_rgba();
    let edge_px = (32 * w as usize + 31) * 4;
    // Single-pass expected: 0 * (175/255) + 200 * (80/255) ~= 63 (double-composite gave ~20).
    assert!(
        (58..=68).contains(&rgba[edge_px]),
        "expected single-pass composite near 63, got {}",
        rgba[edge_px]
    );

    // 2. Upsampling from <= 512px uses centered bilinear interpolation (no 2px staircase pairs).
    let uw = 1024u32;
    let uh = 16u32;
    let mut step_rgb = vec![0u8; (uw * uh * 3) as usize];
    for y in 0..uh as usize {
        for x in 0..uw as usize {
            let v = if x < 512 { 0u8 } else { 255u8 };
            let idx = (y * uw as usize + x) * 3;
            step_rgb[idx] = v;
            step_rgb[idx + 1] = v;
            step_rgb[idx + 2] = v;
        }
    }
    let mut wide_editor = MaskEditorState::new(
        RgbImage {
            width: uw,
            height: uh,
            data: step_rgb,
        },
        GrayImage {
            width: uw,
            height: uh,
            data: vec![0u8; (uw * uh) as usize],
        },
    );
    wide_editor.set_edge_params(0, 0);
    wide_editor.set_defocus_strength(0.15);
    wide_editor.set_view(MaskView::Defocus);
    let wide_rgba = wide_editor.render_preview_rgba();
    let row = 8 * uw as usize;
    let mut diff_pairs = 0usize;
    for pair in 252..260 {
        let x0 = pair * 2;
        let x1 = x0 + 1;
        if wide_rgba[(row + x0) * 4] != wide_rgba[(row + x1) * 4] {
            diff_pairs += 1;
        }
    }
    assert!(
        diff_pairs >= 4,
        "expected bilinear interpolation across upsampled boundary, only {diff_pairs} pairs differed"
    );
}

#[test]
fn test_sam_hover_action_runs_before_edge_preview() {
    let w = 32u32;
    let h = 32u32;
    let mut green_rgb = vec![0u8; (w * h * 3) as usize];
    for px in green_rgb.as_chunks_mut::<3>().0 {
        px[0] = 0;
        px[1] = 220;
        px[2] = 0;
    }
    let mut sam_data = vec![0u8; (w * h) as usize];
    for y in 12..20 {
        for x in 12..20 {
            sam_data[y * w as usize + x] = 255;
        }
    }
    let sam_mask = GrayImage {
        width: w,
        height: h,
        data: sam_data,
    };

    // Add + edge_grow=2 grows the SAM selection outward to x=10..22.
    let mut add_editor = MaskEditorState::new(
        RgbImage {
            width: w,
            height: h,
            data: green_rgb.clone(),
        },
        GrayImage {
            width: w,
            height: h,
            data: vec![0u8; (w * h) as usize],
        },
    );
    add_editor.set_view(MaskView::Cutout);
    add_editor.set_edge_params(2, 0);
    add_editor.set_sam_preview(sam_mask.clone());
    add_editor.set_sam_hover_action(Some(SamApplyAction::Add));
    let add_rgba = add_editor.render_preview_rgba();
    assert_eq!(
        add_rgba[(16 * w as usize + 10) * 4 + 1],
        220,
        "Add hover preview must grow SAM selection by edge_grow=2"
    );
    assert!(add_rgba[(16 * w as usize + 5) * 4 + 1] <= 52);

    // Replace + edge_grow=2 replaces initial full-mask and grows SAM selection.
    let mut replace_editor = MaskEditorState::new(
        RgbImage {
            width: w,
            height: h,
            data: green_rgb.clone(),
        },
        GrayImage {
            width: w,
            height: h,
            data: vec![255u8; (w * h) as usize],
        },
    );
    replace_editor.set_view(MaskView::Cutout);
    replace_editor.set_edge_params(2, 0);
    replace_editor.set_sam_preview(sam_mask.clone());
    replace_editor.set_sam_hover_action(Some(SamApplyAction::Replace));
    let rep_rgba = replace_editor.render_preview_rgba();
    assert_eq!(
        rep_rgba[(16 * w as usize + 10) * 4 + 1],
        220,
        "Replace hover preview must grow SAM selection by edge_grow=2"
    );
    assert!(rep_rgba[(16 * w as usize + 5) * 4 + 1] <= 52);

    // Remove + edge_grow=2 applies Remove before grow, shrinking the hole inward at x=12.
    let mut remove_editor = MaskEditorState::new(
        RgbImage {
            width: w,
            height: h,
            data: green_rgb,
        },
        GrayImage {
            width: w,
            height: h,
            data: vec![255u8; (w * h) as usize],
        },
    );
    remove_editor.set_view(MaskView::Cutout);
    remove_editor.set_edge_params(2, 0);
    remove_editor.set_sam_preview(sam_mask);
    remove_editor.set_sam_hover_action(Some(SamApplyAction::Remove));
    let rem_rgba = remove_editor.render_preview_rgba();
    assert_eq!(
        rem_rgba[(16 * w as usize + 12) * 4 + 1],
        220,
        "Remove hover preview must apply edge_grow after subtracting SAM selection"
    );
    assert!(rem_rgba[(16 * w as usize + 16) * 4 + 1] <= 52);
}

#[test]
fn test_sam_pins_hit_test_remove_undo_union_and_reset() {
    use splat_app::mask_canvas::union_masks;

    let mut editor = MaskEditorState::new(
        synthetic_rgb(32, 32),
        GrayImage {
            width: 32,
            height: 32,
            data: vec![0u8; 32 * 32],
        },
    );
    editor.add_sam_point(5.0, 5.0, 1);
    editor.add_sam_point(10.0, 10.0, 0);
    editor.add_sam_point(12.0, 10.0, 1);
    assert_eq!(editor.find_sam_point_near(10.5, 10.0, 3.0), Some(1));
    assert_eq!(editor.find_sam_point_near(11.5, 10.0, 3.0), Some(2));
    assert_eq!(editor.find_sam_point_near(25.0, 25.0, 3.0), None);
    assert_eq!(editor.find_sam_point_near(f32::NAN, 5.0, 3.0), None);

    editor.set_sam_preview(GrayImage {
        width: 32,
        height: 32,
        data: vec![200u8; 32 * 32],
    });
    assert!(editor.has_sam_preview());
    assert!(!editor.remove_sam_point(99));
    assert!(editor.remove_sam_point(1));
    assert_eq!(editor.sam_points().len(), 2);
    assert!(editor.has_sam_preview());

    // Undo one pin leaves 1 pin (preview retained); removing last pin clears preview.
    assert!(editor.undo_sam_point());
    assert_eq!(editor.sam_points().len(), 1);
    assert!(editor.has_sam_preview());
    assert!(editor.remove_sam_point(0));
    assert!(editor.sam_points().is_empty());
    assert!(!editor.has_sam_preview());

    // undo_sam_point on last pin also clears preview.
    editor.add_sam_point(4.0, 4.0, 1);
    editor.set_sam_preview(GrayImage {
        width: 32,
        height: 32,
        data: vec![200u8; 32 * 32],
    });
    assert!(editor.undo_sam_point());
    assert!(!editor.has_sam_preview());
    assert!(!editor.undo_sam_point());

    // union_masks combines matching and mismatched dimensions via pixelwise max.
    let mut m1 = vec![0u8; 8 * 8];
    m1[0] = 200;
    let m1 = GrayImage {
        width: 8,
        height: 8,
        data: m1,
    };
    let mut m2 = vec![0u8; 4 * 4];
    m2[3 * 4 + 3] = 250;
    let m2 = GrayImage {
        width: 4,
        height: 4,
        data: m2,
    };
    let u = union_masks(&[&m1, &m2], 8, 8);
    assert_eq!((u.width, u.height), (8, 8));
    assert_eq!(u.data[0], 200);
    assert_eq!(u.data[7 * 8 + 7], 250);
    assert_eq!(u.data[3 * 8 + 3], 0);
    let empty_u = union_masks(&[], 8, 8);
    assert_eq!(empty_u.data, vec![0u8; 64]);

    // reset() restores edge_grow=0, edge_feather=1, defocus_strength=0.5 and clears SAM state.
    editor.add_sam_point(6.0, 6.0, 1);
    editor.set_sam_preview(GrayImage {
        width: 32,
        height: 32,
        data: vec![255u8; 32 * 32],
    });
    editor.set_sam_hover_action(Some(SamApplyAction::Replace));
    editor.set_edge_params(7, 15);
    editor.set_defocus_strength(0.9);
    editor.reset();
    assert_eq!(editor.edge_grow(), 0);
    assert_eq!(editor.edge_feather(), 1);
    assert!((editor.defocus_strength() - 0.5).abs() < 1e-6);
    assert!(editor.sam_points().is_empty());
    assert!(!editor.has_sam_preview());
}

#[test]
fn test_sam_instance_mask_ready_union_and_birefnet_clears_sam_state() {
    use splat_bridge::SamTextInstance;

    let mut state = AppState::new();
    state.models_ready = true;
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: PathBuf::from("photo.png"),
        result: SegmentResult {
            source_rgb: synthetic_rgb(16, 16),
            focal: 200.0,
            mask: GrayImage {
                width: 16,
                height: 16,
                data: vec![0u8; 16 * 16],
            },
            coverage: 0.0,
            no_subject_detected: true,
            elapsed_s: 0.1,
        },
    });
    assert!(state.show_no_subject_banner);

    state.sam_busy = true;
    state.handle_worker_event(WorkerEvent::SamTextResults(vec![
        SamTextInstance {
            index: 0,
            score: 0.92,
            mask_url: None,
        },
        SamTextInstance {
            index: 1,
            score: 0.81,
            mask_url: None,
        },
    ]));
    assert_eq!(state.selected_instance_ids, vec![0]);
    assert!(state.sam_instance_masks.is_empty());
    assert!(state.sam_busy);

    let mut mask0 = vec![0u8; 16 * 16];
    mask0[1] = 255;
    state.handle_worker_event(WorkerEvent::SamInstanceMaskReady {
        index: 0,
        mask: GrayImage {
            width: 16,
            height: 16,
            data: mask0,
        },
    });
    assert!(!state.sam_busy);
    assert!(state.sam_instance_masks.contains_key(&0));
    assert!(state.mask_editor.as_ref().unwrap().has_sam_preview());

    // Select both instance 0 and instance 1, then receive mask 1 -> union includes both pixels.
    state.selected_instance_ids.push(1);
    let mut mask1 = vec![0u8; 16 * 16];
    mask1[15 * 16 + 15] = 255;
    state.handle_worker_event(WorkerEvent::SamInstanceMaskReady {
        index: 1,
        mask: GrayImage {
            width: 16,
            height: 16,
            data: mask1,
        },
    });
    assert_eq!(state.sam_instance_masks.len(), 2);
    {
        let ed = state.mask_editor.as_mut().unwrap();
        assert!(ed.apply_sam_preview(SamApplyAction::Replace));
        assert_eq!(ed.working_alpha()[1], 255);
        assert_eq!(ed.working_alpha()[15 * 16 + 15], 255);
        assert_eq!(ed.working_alpha()[8 * 16 + 8], 0);
    }

    // Repopulate SAM state, then BiRefNetRefineFinished clears it and updates no-subject banner.
    state.sam_instances.push(SamTextInstance {
        index: 0,
        score: 0.9,
        mask_url: None,
    });
    state.selected_instance_ids.push(0);
    state
        .mask_editor
        .as_mut()
        .unwrap()
        .add_sam_point(2.0, 2.0, 1);
    state
        .mask_editor
        .as_mut()
        .unwrap()
        .set_sam_preview(GrayImage {
            width: 16,
            height: 16,
            data: vec![200u8; 16 * 16],
        });
    let mut refined = vec![0u8; 16 * 16];
    for y in 4..12 {
        for x in 4..12 {
            refined[y * 16 + x] = 255;
        }
    }
    state.handle_worker_event(WorkerEvent::BiRefNetRefineFinished(GrayImage {
        width: 16,
        height: 16,
        data: refined,
    }));
    assert!(state.sam_instances.is_empty());
    assert!(state.selected_instance_ids.is_empty());
    assert!(state.sam_instance_masks.is_empty());
    assert!(!state.mask_editor.as_ref().unwrap().has_sam_preview());
    assert!(state.mask_editor.as_ref().unwrap().sam_points().is_empty());
    assert!(
        !state.show_no_subject_banner,
        "BiRefNetRefineFinished with 25% subject mask must clear show_no_subject_banner"
    );
}

#[test]
fn test_autosave_loaded_sets_server_vs_local_bridge_refs_and_reconstruct_layered_metadata() {
    use splat_core::LoadedAutosave;

    let mut state = AppState::new();
    let base_loaded = |folder: &str| LoadedAutosave {
        folder: folder.to_string(),
        dir: PathBuf::from(format!("/autosaves/{folder}")),
        name: "scene.jpg".to_string(),
        mode: "full".to_string(),
        saved_at: Some("2025-01-01T00:00:00Z".to_string()),
        source_path: None,
        mask_path: None,
        spv1_path: None,
        splat_path: None,
        ply_path: None,
        hybrid_scene_json: Some(PathBuf::from(format!("/cache/{folder}/hybrid/scene.json"))),
        width: Some(640),
        height: Some(480),
        focal: Some(500.0),
        depth: Some(2.0),
        focus_center: None,
        orbit_distance: None,
        max_tilt_deg: None,
        ewa_filter: None,
        antialiased: None,
        is_lifted: None,
        default_camera_mode: Some("framed".to_string()),
    };

    // Server autosave binds bridge_scene_ref = autosave:<folder> and leaves local_autosave_dir = None.
    state.handle_worker_event(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(base_loaded("srv-1234")),
        preview_rgb: None,
        spv1: None,
        bridge_scene_ref: Some("autosave:srv-1234".to_string()),
        local_autosave_dir: None,
        ai_water_flow_available: Some(true),
    });
    assert_eq!(
        state.hybrid_ui.bridge_scene_ref.as_deref(),
        Some("autosave:srv-1234")
    );
    assert_eq!(state.hybrid_ui.local_autosave_dir, None);
    assert_eq!(state.hybrid_ui.ai_water_flow_available, Some(true));

    // Local autosave leaves bridge_scene_ref = None and stores local_autosave_dir for Task 4 auto-import.
    let local_dir = PathBuf::from("/local/autosaves/loc-5678");
    state.handle_worker_event(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(base_loaded("loc-5678")),
        preview_rgb: None,
        spv1: None,
        bridge_scene_ref: None,
        local_autosave_dir: Some(local_dir.clone()),
        ai_water_flow_available: None,
    });
    assert_eq!(state.hybrid_ui.bridge_scene_ref, None);
    assert_eq!(state.hybrid_ui.local_autosave_dir, Some(local_dir));
    assert_eq!(state.hybrid_ui.ai_water_flow_available, None);

    // BridgeSceneRefBound updates bridge_scene_ref in place.
    state.handle_worker_event(WorkerEvent::BridgeSceneRefBound(
        "autosave:imported-99".to_string(),
    ));
    assert_eq!(
        state.hybrid_ui.bridge_scene_ref.as_deref(),
        Some("autosave:imported-99")
    );

    // reconstruct_layered_command propagates real source_filename, source_path, and autosave_enabled.
    state.models_ready = true;
    state.autosave_enabled = false;
    let photo_path = PathBuf::from("/photos/portrait_hero.webp");
    state.select_photo(photo_path.clone(), None, Some((16, 16)), None);
    state.handle_worker_event(WorkerEvent::SegmentFinished {
        photo_path: photo_path.clone(),
        result: SegmentResult {
            source_rgb: synthetic_rgb(16, 16),
            focal: 200.0,
            mask: GrayImage {
                width: 16,
                height: 16,
                data: vec![255u8; 16 * 16],
            },
            coverage: 1.0,
            no_subject_detected: false,
            elapsed_s: 0.1,
        },
    });
    let cmd = state
        .reconstruct_layered_command()
        .expect("reconstruct_layered_command");
    assert!(matches!(
        cmd,
        WorkerCommand::ReconstructLayered {
            autosave_enabled: false,
            ref source_filename,
            ref source_path,
            ..
        } if source_filename == "portrait_hero.webp" && source_path.as_ref() == Some(&photo_path)
    ));
}

#[test]
fn test_bridge_status_checked_exits_model_setup_and_mid_session_failure_keeps_mask() {
    use splat_infer::StageTiming;

    let mut state = AppState::new();
    state.stage = StageView::ModelSetup;
    state.models_ready = false;
    state.busy_task = None;
    assert!(!state.can_toggle_model_setup());
    assert!(!state.can_run_pipeline());

    let bridge_url = state.bridge_url.clone();
    state.handle_worker_event(WorkerEvent::BridgeStatusChecked {
        url: bridge_url,
        status: Some(splat_bridge::BridgeStatus {
            ready: true,
            device: Some("cuda".to_string()),
            gs_refine_available: true,
            sam3d_available: true,
            sam3_available: true,
            sam3_detail: None,
            ai_water_flow_available: true,
            ffmpeg_available: true,
        }),
    });
    assert!(state.can_run_pipeline());
    assert!(state.can_toggle_model_setup());
    assert!(state.ai_water_flow_available());
    assert_eq!(state.stage, StageView::Empty);

    // Bridge-first layered segment opens MaskEditor and preserves edited mask on failure.
    let photo_path = PathBuf::from("bridge_subject.png");
    state.busy_task = Some(ActiveTask::Segmenting);
    state.handle_worker_event(WorkerEvent::BridgeLayeredSegmentFinished {
        job_id: "job_lay_1".to_string(),
        photo_path: photo_path.clone(),
        source_rgb: synthetic_rgb(16, 16),
        focal: 16.0,
        mask: GrayImage {
            width: 16,
            height: 16,
            data: vec![0u8; 16 * 16],
        },
        no_subject_detected: true,
        elapsed_s: 0.75,
    });
    assert_eq!(state.stage, StageView::MaskEditor);
    assert_eq!(state.view_tab, ViewTab::Mask);
    assert_eq!(state.bridge_job_id.as_deref(), Some("job_lay_1"));
    let seg = state
        .segment_result
        .as_ref()
        .expect("segment_result must be populated for local ONNX fallback");
    assert!((seg.focal - 16.0).abs() < 1e-4);
    assert!((seg.coverage - 0.0).abs() < 1e-4);
    assert!(state.show_no_subject_banner);
    assert_eq!(state.busy_task, None);
    {
        let ed = state.mask_editor.as_mut().unwrap();
        ed.set_tool(MaskTool::Add);
        ed.set_brush_size(2.0);
        ed.apply_stroke_segment((4.0, 4.0), (8.0, 4.0));
    }

    // Mid-session bridge failure leaves MaskEditor and painted mask intact.
    for task in [
        ActiveTask::BridgeJob,
        ActiveTask::Reconstructing,
        ActiveTask::RefiningEdges,
        ActiveTask::ExportingFocusPng,
    ] {
        state.busy_task = Some(task);
        state.view_tab = ViewTab::Photo;
        state.handle_worker_event(WorkerEvent::TaskFailed {
            task,
            error: "server restarted".to_string(),
            media_feature_pack_missing: false,
        });
        assert_eq!(state.busy_task, None);
        assert_eq!(state.stage, StageView::MaskEditor);
        assert_eq!(state.view_tab, ViewTab::Mask);
        assert_eq!(state.error_banner.as_deref(), Some("server restarted"));
        assert_eq!(
            state.mask_editor.as_ref().unwrap().working_alpha()[4 * 16 + 6],
            255
        );
    }

    // BridgeJobFinished clears mask/local_autosave_dir and populates timings + source metadata.
    state.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/stale/local/autosave"));
    state.select_photo(photo_path, None, Some((16, 16)), None);
    state.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/stale/local/autosave"));
    state.handle_worker_event(WorkerEvent::BridgeJobFinished {
        job_id: "job_full_2".to_string(),
        spv1: None,
        hybrid_scene_json: Some(PathBuf::from("/cache/job_full_2/hybrid/scene.json")),
        source_name: "bridge_subject.png".to_string(),
        stage_timings: vec![StageTiming {
            stage: "predict".to_string(),
            seconds: 3.2,
        }],
        ai_water_flow_available: Some(false),
        is_full_scene: true,
    });
    assert_eq!(state.hybrid_ui.local_autosave_dir, None);
    assert_eq!(state.hybrid_ui.ai_water_flow_available, Some(false));
    assert!(!state.ai_water_flow_available());
    assert!(state.last_pipeline_was_bridge_full);
    assert!(state.mask_editor.is_none());
    assert_eq!(state.view_tab, ViewTab::Hybrid);
    assert_eq!(state.stage, StageView::Viewport3D);
    assert_eq!(state.stage_timings.len(), 1);
    assert_eq!(state.stage_timings[0].stage, "predict");
    let src = state
        .sources
        .iter()
        .find(|s| Some(s.id) == state.selected_source_id)
        .unwrap();
    assert_eq!(src.bridge_job_id.as_deref(), Some("job_full_2"));
    assert_eq!(src.status, "Hybrid");

    // BridgeEffectsMetaLoaded updates ai_water_flow_available override.
    state.handle_worker_event(WorkerEvent::BridgeEffectsMetaLoaded {
        ai_water_flow_available: true,
    });
    assert!(state.ai_water_flow_available());

    // BridgeEffectsUpdated & BridgeHybridReloadNeeded honor done_busy flag.
    state.busy_task = Some(ActiveTask::BridgeJob);
    state.handle_worker_event(WorkerEvent::BridgeEffectsUpdated {
        effects: Default::default(),
        done_busy: false,
    });
    assert_eq!(state.busy_task, Some(ActiveTask::BridgeJob));
    state.handle_worker_event(WorkerEvent::BridgeHybridReloadNeeded { done_busy: true });
    assert_eq!(state.busy_task, None);
    assert!(state.hybrid_ui.needs_reload);
}

#[test]
fn test_bridge_job_finished_clears_stale_hybrid_guards_empty_and_cancel_clears_job_id() {
    use splat_render::SceneEffects;

    let mut state = AppState::new();
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (16, 16, 100.0));
    let spv = convert_packed_splat_to_spv1(&packed).unwrap();

    // Seed stale hybrid_ui fields before receiving a non-hybrid BridgeJobFinished.
    state.select_photo(PathBuf::from("one.png"), None, Some((16, 16)), None);
    state
        .hybrid_ui
        .items
        .push(make_hybrid_item("car_01", "car", true, true));
    state.hybrid_ui.selected_id = Some("car_01".to_string());
    state.hybrid_ui.hovered_id = Some("car_01".to_string());
    state.hybrid_ui.selected_light_id = Some("light_1".to_string());
    state.hybrid_ui.placing_light = true;
    state.hybrid_ui.effects = SceneEffects {
        loop_duration_s: 9.0,
        ..Default::default()
    };
    state.hybrid_ui.street_has_backup = true;
    state.hybrid_ui.has_fused_ply = true;
    state.hybrid_ui.effects_dirty = true;
    state.hybrid_ui.class_filter = "car".to_string();
    state.hybrid_ui.ai_water_flow_available = Some(true);
    state.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/stale"));
    state.hybrid_ui.needs_reload = true;

    state.handle_worker_event(WorkerEvent::BridgeJobFinished {
        job_id: "job_spv_only".to_string(),
        spv1: Some(spv),
        hybrid_scene_json: None,
        source_name: "one.png".to_string(),
        stage_timings: Vec::new(),
        ai_water_flow_available: Some(true),
        is_full_scene: false,
    });
    assert_eq!(state.stage, StageView::Viewport3D);
    assert_eq!(state.view_tab, ViewTab::Scene);
    assert!(state.hybrid_ui.items.is_empty());
    assert_eq!(state.hybrid_ui.selected_id, None);
    assert_eq!(state.hybrid_ui.hovered_id, None);
    assert_eq!(state.hybrid_ui.selected_light_id, None);
    assert!(!state.hybrid_ui.placing_light);
    assert_eq!(state.hybrid_ui.effects, SceneEffects::default());
    assert!(!state.hybrid_ui.street_has_backup);
    assert!(!state.hybrid_ui.has_fused_ply);
    assert!(!state.hybrid_ui.effects_dirty);
    assert_eq!(state.hybrid_ui.class_filter, "all");
    assert_eq!(state.hybrid_ui.ai_water_flow_available, None);
    assert_eq!(state.hybrid_ui.local_autosave_dir, None);
    assert!(!state.hybrid_ui.needs_reload);

    // When both spv1 and hybrid_scene_json are None, do NOT enter empty Viewport3D.
    state.stage = StageView::MaskEditor;
    state.view_tab = ViewTab::Mask;
    state.busy_task = Some(ActiveTask::BridgeJob);
    state.handle_worker_event(WorkerEvent::BridgeJobFinished {
        job_id: "job_empty".to_string(),
        spv1: None,
        hybrid_scene_json: None,
        source_name: "empty.png".to_string(),
        stage_timings: Vec::new(),
        ai_water_flow_available: None,
        is_full_scene: true,
    });
    assert_eq!(state.busy_task, None);
    assert_eq!(state.stage, StageView::MaskEditor);
    assert_eq!(state.view_tab, ViewTab::Mask);
    assert!(state.error_banner.is_some());

    // select_source_by_id syncs bridge_job_id and clears bridge_scene_ref / local_autosave_dir.
    state.select_photo(PathBuf::from("two.png"), None, Some((16, 16)), None);
    let second_id = state.selected_source_id.unwrap();
    let first_id = state.sources[0].id;
    assert_ne!(first_id, second_id);
    state.hybrid_ui.bridge_scene_ref = Some("autosave:stale".to_string());
    state.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/stale"));
    state.select_source_by_id(first_id);
    assert_eq!(state.bridge_job_id.as_deref(), Some("job_spv_only"));
    assert_eq!(state.hybrid_ui.bridge_scene_ref, None);
    assert_eq!(state.hybrid_ui.local_autosave_dir, None);

    // TaskCancelled clears bridge_job_id and surfaces server-job banner when mask_editor is open.
    state.handle_worker_event(WorkerEvent::BridgeLayeredSegmentFinished {
        job_id: "job_cancel_me".to_string(),
        photo_path: PathBuf::from("two.png"),
        source_rgb: synthetic_rgb(16, 16),
        focal: 20.0,
        mask: GrayImage {
            width: 16,
            height: 16,
            data: vec![255u8; 16 * 16],
        },
        no_subject_detected: false,
        elapsed_s: 0.2,
    });
    assert_eq!(state.bridge_job_id.as_deref(), Some("job_cancel_me"));
    state.busy_task = Some(ActiveTask::Reconstructing);
    state.handle_worker_event(WorkerEvent::TaskCancelled(ActiveTask::Reconstructing));
    assert_eq!(state.bridge_job_id, None);
    let seg_after_cancel = state
        .segment_result
        .as_ref()
        .expect("segment_result stays populated after TaskCancelled");
    assert!((seg_after_cancel.focal - 20.0).abs() < 1e-4);
    assert!((seg_after_cancel.coverage - 1.0).abs() < 1e-4);
    assert!(state
        .info_banner
        .as_deref()
        .unwrap_or("")
        .contains("Cancelled server job"));
}

#[test]
fn test_reset_scene_state_on_select_photo_and_remove_source_preserves_ui_prefs() {
    use splat_render::{CameraMode, SceneEffects};

    let mut state = AppState::new();
    state.models_ready = true;
    state.select_photo(
        PathBuf::from("first.png"),
        Some("First".into()),
        Some((16, 16)),
        None,
    );
    let first_id = state.selected_source_id.unwrap();
    state.select_photo(
        PathBuf::from("second.png"),
        Some("Second".into()),
        Some((32, 32)),
        None,
    );
    let second_id = state.selected_source_id.unwrap();

    // Customize general user preferences that must NOT be clobbered by reset_scene_state.
    state.hybrid_ui.sub_tab_effects = false;
    state.hybrid_ui.prompt_list = vec!["neon sign".to_string()];
    state.hybrid_ui.prop_mode = "instanced".to_string();
    state.hybrid_ui.prop_heroes = 3;
    state.hybrid_ui.prop_max_per_prompt = 5;
    state.hybrid_ui.prop_cutout = true;
    state.hybrid_ui.outliner_query = "lantern".to_string();
    state.hybrid_ui.playing = false;

    let seed_dirty = |s: &mut AppState| {
        s.bridge_job_id = Some("job_stale".to_string());
        s.mask_editor = Some(MaskEditorState::new(
            synthetic_rgb(16, 16),
            GrayImage {
                width: 16,
                height: 16,
                data: vec![255u8; 16 * 16],
            },
        ));
        s.sam_instances.push(splat_bridge::SamTextInstance {
            index: 0,
            score: 0.9,
            mask_url: Some("/api/jobs/job_stale/sam-instances/0".to_string()),
        });
        s.selected_instance_ids.push(0);
        s.sam_instance_masks.insert(
            0,
            GrayImage {
                width: 16,
                height: 16,
                data: vec![255u8; 16 * 16],
            },
        );
        s.sam_busy = true;
        s.biref_busy = true;
        s.show_no_subject_banner = true;
        s.hybrid_ui.scene_json_path = Some(PathBuf::from("/stale/hybrid/scene.json"));
        s.hybrid_ui.bridge_scene_ref = Some("job_stale".to_string());
        s.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/stale/autosave"));
        s.hybrid_ui.ai_water_flow_available = Some(true);
        s.hybrid_ui.needs_reload = true;
        s.hybrid_ui.effects_dirty = true;
        s.hybrid_ui
            .items
            .push(make_hybrid_item("car_1", "car", true, true));
        s.hybrid_ui.selected_id = Some("car_1".to_string());
        s.hybrid_ui.hovered_id = Some("car_1".to_string());
        s.hybrid_ui.selected_light_id = Some("light_1".to_string());
        s.hybrid_ui.placing_light = true;
        s.hybrid_ui.class_filter = "car".to_string();
        s.hybrid_ui.effects = SceneEffects {
            loop_duration_s: 12.0,
            ..Default::default()
        };
        s.viewing_photo_in_scene = true;
        s.compare_opacity = 0.7;
        s.camera_preview_active = true;
    };

    let assert_clean_and_prefs_kept = |s: &AppState| {
        assert_eq!(s.bridge_job_id, None);
        assert!(s.mask_editor.is_none());
        assert!(s.segment_result.is_none());
        assert!(s.sam_instances.is_empty());
        assert!(s.selected_instance_ids.is_empty());
        assert!(s.sam_instance_masks.is_empty());
        assert!(!s.sam_busy);
        assert!(!s.biref_busy);
        assert!(!s.show_no_subject_banner);
        assert_eq!(s.hybrid_ui.scene_json_path, None);
        assert_eq!(s.hybrid_ui.bridge_scene_ref, None);
        assert_eq!(s.hybrid_ui.local_autosave_dir, None);
        assert_eq!(s.hybrid_ui.ai_water_flow_available, None);
        assert!(!s.hybrid_ui.needs_reload);
        assert!(!s.hybrid_ui.effects_dirty);
        assert!(s.hybrid_ui.items.is_empty());
        assert_eq!(s.hybrid_ui.selected_id, None);
        assert_eq!(s.hybrid_ui.hovered_id, None);
        assert_eq!(s.hybrid_ui.selected_light_id, None);
        assert!(!s.hybrid_ui.placing_light);
        assert_eq!(s.hybrid_ui.class_filter, "all");
        assert!(!s.viewing_photo_in_scene);
        assert_eq!(s.compare_opacity, 0.0);
        assert!(!s.camera_preview_active);
        // Preserved general preferences:
        assert!(!s.hybrid_ui.sub_tab_effects);
        assert_eq!(s.hybrid_ui.prompt_list, vec!["neon sign".to_string()]);
        assert_eq!(s.hybrid_ui.prop_mode, "instanced");
        assert_eq!(s.hybrid_ui.prop_heroes, 3);
        assert_eq!(s.hybrid_ui.prop_max_per_prompt, 5);
        assert!(s.hybrid_ui.prop_cutout);
        assert_eq!(s.hybrid_ui.outliner_query, "lantern");
        assert!(!s.hybrid_ui.playing);
    };

    // 1. select_photo clears per-scene state and keeps user prefs.
    seed_dirty(&mut state);
    state.select_photo(
        PathBuf::from("second.png"),
        Some("Second".into()),
        Some((32, 32)),
        None,
    );
    assert_clean_and_prefs_kept(&state);

    // 2. remove_source of active source selects remaining source and clears stale state.
    seed_dirty(&mut state);
    state.remove_source(second_id);
    assert_eq!(state.selected_source_id, Some(first_id));
    assert_eq!(state.active_photo_name, "First");
    assert_clean_and_prefs_kept(&state);

    // 3. remove_source of last source resets photo metadata, stage, tab, and scene state.
    seed_dirty(&mut state);
    state.view_tab = ViewTab::Hybrid;
    state.stage = StageView::Viewport3D;
    state.remove_source(first_id);
    assert_eq!(state.selected_source_id, None);
    assert_eq!(state.active_photo_path, None);
    assert_eq!(state.active_photo_name, "No photo selected");
    assert_eq!(state.active_photo_dims, None);
    assert!(state.preview_photo.is_none());
    assert_eq!(state.view_tab, ViewTab::Photo);
    assert_eq!(state.stage, StageView::Empty);
    assert_clean_and_prefs_kept(&state);

    // 4. SceneFinished respects spv.default_free_camera for camera_mode.
    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (16, 16, 100.0));
    let mut spv_world = convert_packed_splat_to_spv1(&packed).unwrap();
    spv_world.default_free_camera = true;
    let spv_framed = convert_packed_splat_to_spv1(&packed).unwrap();
    state.handle_worker_event(WorkerEvent::SceneFinished {
        mode: AppMode::FullScene,
        result: SceneResult {
            packed,
            spv1: Arc::new(spv_world.clone()),
            merged: g,
            timings: Vec::new(),
            device: ExecutionDevice::CpuDefault,
        },
    });
    assert_eq!(state.camera_mode, CameraMode::Free3D);

    // BridgeJobFinished, SceneImported, AutosaveLoaded, and select_source_by_id sync camera_mode.
    state.handle_worker_event(WorkerEvent::BridgeJobFinished {
        job_id: "job_framed".to_string(),
        spv1: Some(spv_framed.clone()),
        hybrid_scene_json: None,
        source_name: "framed.png".to_string(),
        stage_timings: Vec::new(),
        ai_water_flow_available: None,
        is_full_scene: false,
    });
    assert_eq!(state.camera_mode, CameraMode::Framed);

    state.handle_worker_event(WorkerEvent::SceneImported {
        path: PathBuf::from("world.ply"),
        spv1: spv_world.clone(),
    });
    assert_eq!(state.camera_mode, CameraMode::Free3D);
    let world_src_id = state.selected_source_id.unwrap();

    state.handle_worker_event(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(splat_core::LoadedAutosave {
            folder: "saved_framed".to_string(),
            dir: PathBuf::from("/autosaves/saved_framed"),
            name: "saved_framed".to_string(),
            mode: "full".to_string(),
            saved_at: None,
            source_path: None,
            mask_path: None,
            spv1_path: None,
            splat_path: None,
            ply_path: None,
            hybrid_scene_json: None,
            width: None,
            height: None,
            focal: None,
            depth: None,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            ewa_filter: None,
            antialiased: None,
            is_lifted: None,
            default_camera_mode: Some("framed".to_string()),
        }),
        preview_rgb: None,
        spv1: Some(spv_framed),
        bridge_scene_ref: None,
        local_autosave_dir: None,
        ai_water_flow_available: None,
    });
    assert_eq!(state.camera_mode, CameraMode::Framed);

    state.select_source_by_id(world_src_id);
    assert_eq!(state.camera_mode, CameraMode::Free3D);

    // 5. Explicit reset_scene_state works directly.
    seed_dirty(&mut state);
    state.reset_scene_state();
    assert_clean_and_prefs_kept(&state);
}

#[test]
fn test_imported_splat_has_no_photo_and_blocks_photo_tab() {
    use splat_app::state::is_supported_image_path;

    for ok in [
        "a.jpg", "B.JPG", "c.jpeg", "d.webp", "e.HEIC", "f.avif", "g.jp2", "h.png",
    ] {
        assert!(
            is_supported_image_path(std::path::Path::new(ok)),
            "expected image: {ok}"
        );
    }
    for bad in [
        "scene.ply",
        "scene.splat",
        "scene.spv1",
        "notes.txt",
        "noext",
    ] {
        assert!(
            !is_supported_image_path(std::path::Path::new(bad)),
            "expected non-image: {bad}"
        );
    }

    let g = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.1, 0.1, 0.1]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.5, 0.5, 0.5]],
        opacities: vec![0.9],
    };
    let packed = pack_scene(&g, 100, (1.0, 1.0), (16, 16, 100.0));
    let spv = convert_packed_splat_to_spv1(&packed).unwrap();

    for name in ["imported.ply", "imported.splat"] {
        let mut state = AppState::new();
        state.handle_worker_event(WorkerEvent::SceneImported {
            path: PathBuf::from(name),
            spv1: spv.clone(),
        });
        assert!(
            !state.has_photo(),
            "{name} must report has_photo() == false"
        );
        assert!(
            !state.switch_view_tab(ViewTab::Photo),
            "{name} must block Photo tab"
        );
        assert_eq!(state.view_tab, ViewTab::Scene);
    }
}

#[test]
fn test_live_total_seconds_and_bridge_full_stage_definitions() {
    use splat_app::ui::telemetry_bar::compute_live_total_seconds;
    use splat_infer::StageTiming;

    let done = vec![
        StageTiming {
            stage: "objects".to_string(),
            seconds: 4.5,
        },
        StageTiming {
            stage: "geometry".to_string(),
            seconds: 2.0,
        },
    ];
    assert!((compute_live_total_seconds(&done, Some("warm_fit"), Some(1.25)) - 7.75).abs() < 1e-4);
    // Does not double-count a stage already present in completed timings.
    assert!((compute_live_total_seconds(&done, Some("geometry"), Some(9.0)) - 6.5).abs() < 1e-4);
    // Ignores non-finite / negative active elapsed values.
    assert!(
        (compute_live_total_seconds(&done, Some("warm_fit"), Some(f32::NAN)) - 6.5).abs() < 1e-4
    );
    assert!((compute_live_total_seconds(&done, Some("warm_fit"), Some(-3.0)) - 6.5).abs() < 1e-4);
    assert!((compute_live_total_seconds(&done, None, Some(5.0)) - 6.5).abs() < 1e-4);

    let bridge_full = AppState::stage_definitions_for_run(AppMode::FullScene, true);
    let ids: Vec<&str> = bridge_full.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        ids,
        vec!["objects", "geometry", "warm_fit", "refine", "preview"]
    );
    assert_eq!(
        AppState::stage_definitions_for_run(AppMode::FullScene, false),
        AppState::stage_definitions(AppMode::FullScene)
    );
    assert_eq!(
        AppState::stage_definitions_for_run(AppMode::SubjectFocus, true),
        AppState::stage_definitions(AppMode::SubjectFocus)
    );
}

#[test]
fn test_is_autosave_or_hybrid_dir_detection() {
    use splat_app::state::is_autosave_or_hybrid_dir;

    let base = std::env::temp_dir().join(format!("splat_app_dir_check_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let empty = base.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(!is_autosave_or_hybrid_dir(&empty));

    let file_path = base.join("scene.spv1");
    std::fs::write(&file_path, b"x").unwrap();
    assert!(!is_autosave_or_hybrid_dir(&file_path));

    for marker in ["scene.spv1", "scene.splat", "scene.ply", "scene.json"] {
        let dir = base.join(format!("case_{marker}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(marker), b"x").unwrap();
        assert!(
            is_autosave_or_hybrid_dir(&dir),
            "expected true for {marker}"
        );
    }

    let nested = base.join("case_nested_hybrid");
    std::fs::create_dir_all(nested.join("hybrid")).unwrap();
    std::fs::write(nested.join("hybrid").join("scene.json"), b"{}").unwrap();
    assert!(is_autosave_or_hybrid_dir(&nested));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_phase5_final_review_behavioral_regressions() {
    use splat_infer::StageTiming;

    // Critical #2: ModelsChecked { all_ready: false } keeps studio open when bridge_ready() is true.
    let mut state = AppState::new();
    state.stage = StageView::Empty;
    state.busy_task = Some(ActiveTask::CheckingModels);
    state.handle_worker_event(WorkerEvent::BridgeStatusChecked {
        url: state.bridge_url.clone(),
        status: Some(splat_bridge::BridgeStatus {
            ready: true,
            device: Some("cuda".to_string()),
            gs_refine_available: true,
            sam3d_available: true,
            sam3_available: true,
            sam3_detail: None,
            ai_water_flow_available: false,
            ffmpeg_available: true,
        }),
    });
    state.handle_worker_event(WorkerEvent::ModelsChecked {
        statuses: Vec::new(),
        all_ready: false,
        download_urls: Vec::new(),
        has_unconfigured_urls: false,
        auto_download_skipped: true,
        models_dir: PathBuf::from("models"),
        config_path: PathBuf::from("config.json"),
        compute_device: ComputeDevice::Auto,
    });
    assert_eq!(state.stage, StageView::Empty);
    assert_eq!(state.busy_task, None);
    assert!(state.can_toggle_model_setup());
    assert!(state.status_message.contains("local ONNX models optional"));

    // Manual Check / Retry Download while bridge is connected keeps DownloadingModels active.
    state.handle_worker_event(WorkerEvent::ModelsChecked {
        statuses: Vec::new(),
        all_ready: false,
        download_urls: Vec::new(),
        has_unconfigured_urls: false,
        auto_download_skipped: false,
        models_dir: PathBuf::from("models"),
        config_path: PathBuf::from("config.json"),
        compute_device: ComputeDevice::Auto,
    });
    assert_eq!(state.stage, StageView::ModelSetup);
    assert_eq!(state.busy_task, Some(ActiveTask::DownloadingModels));

    // Important #4: ai_water_flow_available() is true for unimported local autosaves when bridge ready.
    state.hybrid_ui.ai_water_flow_available = None;
    state.hybrid_ui.bridge_scene_ref = None;
    state.hybrid_ui.local_autosave_dir = Some(PathBuf::from("/local/autosave"));
    assert!(state.ai_water_flow_available());

    // Important #5: restore_stage_after_abort restores Focus telemetry when mask editor is active.
    state.mode = AppMode::SubjectFocus;
    state.mask_editor = Some(MaskEditorState::from_source(
        &synthetic_rgb(16, 16),
        &GrayImage {
            width: 16,
            height: 16,
            data: vec![255u8; 16 * 16],
        },
    ));
    state.last_pipeline_mode = Some(AppMode::FullScene);
    state.last_pipeline_was_bridge_full = true;
    state.busy_task = Some(ActiveTask::BridgeJob);
    state.handle_worker_event(WorkerEvent::TaskFailed {
        task: ActiveTask::BridgeJob,
        error: "bridge failed".to_string(),
        media_feature_pack_missing: false,
    });
    assert_eq!(state.stage, StageView::MaskEditor);
    assert_eq!(state.last_pipeline_mode, Some(AppMode::SubjectFocus));
    assert!(!state.last_pipeline_was_bridge_full);

    // Minor #6: SceneImported and AutosaveLoaded clear stale stage_timings & error_banner.
    state.stage_timings = vec![StageTiming {
        stage: "predict".to_string(),
        seconds: 1.5,
    }];
    state.current_stage = Some("pack".to_string());
    state.stage_started_at = Some(std::time::Instant::now());
    state.error_banner = Some("stale error".to_string());
    state.handle_worker_event(WorkerEvent::SceneImported {
        path: PathBuf::from("fresh.ply"),
        spv1: (*make_dummy_scene_result().spv1).clone(),
    });
    assert!(state.stage_timings.is_empty());
    assert!(state.current_stage.is_none());
    assert!(state.stage_started_at.is_none());
    assert!(state.error_banner.is_none());

    state.stage_timings = vec![StageTiming {
        stage: "merge".to_string(),
        seconds: 2.0,
    }];
    state.current_stage = Some("merge".to_string());
    state.stage_started_at = Some(std::time::Instant::now());
    state.error_banner = Some("stale autosave error".to_string());
    state.handle_worker_event(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(splat_core::LoadedAutosave {
            folder: "a-12345678".to_string(),
            dir: PathBuf::from("/local/a-12345678"),
            name: "Auto".to_string(),
            mode: "full".to_string(),
            saved_at: None,
            source_path: None,
            mask_path: None,
            spv1_path: None,
            splat_path: None,
            ply_path: None,
            hybrid_scene_json: None,
            width: None,
            height: None,
            focal: None,
            depth: None,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            ewa_filter: None,
            antialiased: None,
            is_lifted: None,
            default_camera_mode: None,
        }),
        preview_rgb: None,
        spv1: Some((*make_dummy_scene_result().spv1).clone()),
        bridge_scene_ref: Some("autosave:a-12345678".to_string()),
        local_autosave_dir: Some(PathBuf::from("/local/a-12345678")),
        ai_water_flow_available: None,
    });
    assert!(state.stage_timings.is_empty());
    assert!(state.current_stage.is_none());
    assert!(state.stage_started_at.is_none());
    assert!(state.error_banner.is_none());

    // Important #1: switching away from Hybrid source and back restores bridge_scene_ref & local_autosave_dir.
    let hyb_id = state.selected_source_id.unwrap();
    state.handle_worker_event(WorkerEvent::BridgeSceneRefBound("bound_ref_9".to_string()));
    state.select_photo(PathBuf::from("other.png"), None, Some((16, 16)), None);
    assert_eq!(state.hybrid_ui.bridge_scene_ref, None);
    assert_eq!(state.hybrid_ui.local_autosave_dir, None);
    state.select_source_by_id(hyb_id);
    assert_eq!(
        state.hybrid_ui.bridge_scene_ref.as_deref(),
        Some("bound_ref_9")
    );
    assert_eq!(
        state.hybrid_ui.local_autosave_dir.as_deref(),
        Some(std::path::Path::new("/local/a-12345678"))
    );
}

#[test]
fn test_saved_scenes_listed_local_refresh_preserves_server_entries() {
    use splat_app::state::{SavedSceneEntry, SavedSceneOrigin};

    let mut state = AppState::new();
    let srv_old = SavedSceneEntry {
        origin: SavedSceneOrigin::Server {
            folder: "srv-old".to_string(),
        },
        folder: "srv-old".to_string(),
        name: "Server Old".to_string(),
        mode: "full".to_string(),
        saved_at: "2026-12-26T10:00:00Z".to_string(),
        splats: Some(100),
        has_hybrid: true,
    };
    let srv_new = SavedSceneEntry {
        origin: SavedSceneOrigin::Server {
            folder: "srv-new".to_string(),
        },
        folder: "srv-new".to_string(),
        name: "Server New".to_string(),
        mode: "full".to_string(),
        saved_at: "2026-12-26T12:00:00.500Z".to_string(),
        splats: Some(200),
        has_hybrid: false,
    };
    state.handle_worker_event(WorkerEvent::SavedScenesListed {
        entries: vec![srv_new.clone(), srv_old.clone()],
        include_server: true,
    });
    assert_eq!(state.autosaves.len(), 2);

    let loc_mid = SavedSceneEntry {
        origin: SavedSceneOrigin::Local(PathBuf::from("/local/loc-mid")),
        folder: "loc-mid".to_string(),
        name: "Local Mid".to_string(),
        mode: "layered".to_string(),
        saved_at: "2026-12-26T11:00:00Z".to_string(),
        splats: Some(50),
        has_hybrid: false,
    };
    state.handle_worker_event(WorkerEvent::SavedScenesListed {
        entries: vec![loc_mid],
        include_server: false,
    });
    let folders: Vec<&str> = state.autosaves.iter().map(|e| e.folder.as_str()).collect();
    assert_eq!(folders, vec!["srv-new", "loc-mid", "srv-old"]);

    // Server-inclusive refresh replaces the full list.
    state.handle_worker_event(WorkerEvent::SavedScenesListed {
        entries: vec![srv_old],
        include_server: true,
    });
    let folders_after: Vec<&str> = state.autosaves.iter().map(|e| e.folder.as_str()).collect();
    assert_eq!(folders_after, vec!["srv-old"]);
}

#[test]
fn test_sam_pending_fetches_keeps_busy_until_last_ready() {
    let mut state = AppState::new();
    state.mask_editor = Some(MaskEditorState::from_source(
        &synthetic_rgb(16, 16),
        &GrayImage {
            width: 16,
            height: 16,
            data: vec![0u8; 16 * 16],
        },
    ));
    state.selected_instance_ids = vec![0, 1];
    state.sam_pending_fetches = 2;
    state.sam_busy = true;

    let mask = GrayImage {
        width: 16,
        height: 16,
        data: vec![255u8; 16 * 16],
    };
    state.handle_worker_event(WorkerEvent::SamInstanceMaskReady {
        index: 0,
        mask: mask.clone(),
    });
    assert_eq!(state.sam_pending_fetches, 1);
    assert!(
        state.sam_busy,
        "sam_busy must stay true while another fetch is in flight"
    );

    state.handle_worker_event(WorkerEvent::SamInstanceMaskReady { index: 1, mask });
    assert_eq!(state.sam_pending_fetches, 0);
    assert!(!state.sam_busy);
}

#[test]
fn test_bridge_auto_start_state_transitions_and_config_roundtrip() {
    let mut state = AppState::new();
    assert!(state.bridge_auto_start);
    assert!(!state.bridge_starting);
    assert_eq!(state.bridge_dir, None);

    let url = state.bridge_url.clone();
    state.handle_worker_event(WorkerEvent::BridgeStarting { url: url.clone() });
    assert!(state.bridge_starting);

    state.handle_worker_event(WorkerEvent::BridgeStartFailed {
        url: url.clone(),
        error: "exit 1".to_string(),
    });
    assert!(!state.bridge_starting);
    assert!(state.bridge_status.is_none());
    assert_eq!(state.info_banner.as_deref(), Some("exit 1"));

    state.handle_worker_event(WorkerEvent::BridgeStarting { url: url.clone() });
    assert!(state.bridge_starting);
    state.handle_worker_event(WorkerEvent::BridgeStatusChecked {
        url,
        status: Some(splat_bridge::BridgeStatus {
            ready: true,
            device: Some("cuda".to_string()),
            gs_refine_available: true,
            sam3d_available: true,
            sam3_available: true,
            sam3_detail: None,
            ai_water_flow_available: false,
            ffmpeg_available: true,
        }),
    });
    assert!(!state.bridge_starting);
    assert!(state.bridge_ready());

    state.bridge_auto_start = false;
    state.bridge_dir = Some("C:/custom/splat_studio".to_string());
    let cfg = state.to_user_config();
    let json = serde_json::to_string(&cfg).unwrap();
    let decoded: splat_models::UserConfig = serde_json::from_str(&json).unwrap();
    let mut restored = AppState::new();
    restored.apply_user_config(&decoded);
    assert!(!restored.bridge_auto_start);
    assert_eq!(
        restored.bridge_dir.as_deref(),
        Some("C:/custom/splat_studio")
    );
}
