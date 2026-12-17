use std::path::PathBuf;
use std::sync::Arc;

use splat_app::worker::{ensure_sample_photo_path, validate_image_header};
use splat_app::{
    apply_brush_stroke, apply_edge_preview, clamp_edge_params, ActiveTask, AppMode, AppState,
    MaskEditorState, MaskTool, MaskView, StageView, WorkerCommand, WorkerEvent, EXAMPLE_WEBP_BYTES,
};
use splat_core::{
    pack_scene, read_image, read_image_bytes, Gaussians3D, GrayImage, MaskSettings, RgbImage,
};
use splat_infer::{ExecutionDevice, PipelineEvent, SceneResult, SegmentResult};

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
    assert_eq!(clamp_edge_params(-99, 99), (-10, 10));
    assert_eq!(clamp_edge_params(-25, -5), (-10, 0));
    assert_eq!(clamp_edge_params(25, 18), (10, 10));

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
    assert_eq!(editor.edge_feather(), 10);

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
        matches!(cmd, WorkerCommand::ReconstructFull(ref p) if p == &photo_path),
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
    state.handle_worker_event(WorkerEvent::SceneFinished {
        mode: AppMode::SubjectFocus,
        result: SceneResult {
            packed,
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

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
