//! C2 Camera Motion & Video Export panel matching `frontend/src/components/studio/CameraMotionPanel.jsx`
//! and `VideoExportPanel.jsx`.

use std::path::PathBuf;

use egui::{Align, Button, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke};
use splat_render::{
    cv_to_gltf_pos, framed_to_free, free_orbit_camera_pose, gltf_to_cv_pos, CameraKeyframeData,
    CameraMode, CameraPose, IntroTransitionMode, OutroTransitionMode, OverlayTransitionData,
    DEFAULT_BOOKEND_PRESET_NAME, DEFAULT_POINT_CLOUD_PRESET_NAME,
};

fn apply_pc_bookend_defaults(ov: &mut OverlayTransitionData) {
    ov.point_cloud_continuous_leak = true;
    if ov.point_cloud_preset == DEFAULT_POINT_CLOUD_PRESET_NAME {
        ov.point_cloud_preset = DEFAULT_BOOKEND_PRESET_NAME.to_string();
    }
}

/// Update `intro_mode` while keeping the legacy photo-fade `enabled` flag synchronized.
///
/// Transitioning from `None`/`Photo` to a 3DGS bookend enables `point_cloud_continuous_leak`
/// and switches an untouched default preset (`"Depth Desat Morph"`) to `"Heritage Leak"`.
pub fn set_bookend_intro_mode(ov: &mut OverlayTransitionData, mode: IntroTransitionMode) {
    let prev = ov.effective_intro_mode();
    ov.intro_mode = Some(mode);
    ov.enabled = matches!(
        mode,
        IntroTransitionMode::Photo | IntroTransitionMode::PhotoToPointCloud
    );
    let was_pc = matches!(
        prev,
        IntroTransitionMode::PointCloud | IntroTransitionMode::PhotoToPointCloud
    );
    let now_pc = matches!(
        mode,
        IntroTransitionMode::PointCloud | IntroTransitionMode::PhotoToPointCloud
    );
    if !was_pc && now_pc {
        apply_pc_bookend_defaults(ov);
    }
}

/// Update `outro_mode` while keeping the legacy photo-fade `outro_enabled` flag synchronized.
///
/// Transitioning from `None`/`Photo` to `PointCloud` enables `point_cloud_continuous_leak`
/// and switches an untouched default preset (`"Depth Desat Morph"`) to `"Heritage Leak"`.
pub fn set_bookend_outro_mode(ov: &mut OverlayTransitionData, mode: OutroTransitionMode) {
    let prev = ov.effective_outro_mode();
    ov.outro_mode = Some(mode);
    ov.outro_enabled = mode == OutroTransitionMode::Photo;
    if prev != OutroTransitionMode::PointCloud && mode == OutroTransitionMode::PointCloud {
        apply_pc_bookend_defaults(ov);
    }
}

const INTRO_MODES: &[(IntroTransitionMode, &str)] = &[
    (IntroTransitionMode::None, "None"),
    (IntroTransitionMode::Photo, "Photo"),
    (IntroTransitionMode::PointCloud, "Point Cloud"),
    (IntroTransitionMode::PhotoToPointCloud, "Photo → Cloud"),
];

const OUTRO_MODES: &[(OutroTransitionMode, &str)] = &[
    (OutroTransitionMode::None, "None"),
    (OutroTransitionMode::Photo, "Photo"),
    (OutroTransitionMode::PointCloud, "Point Cloud"),
];

fn intro_mode_label(mode: IntroTransitionMode) -> &'static str {
    INTRO_MODES
        .iter()
        .find(|(m, _)| *m == mode)
        .map(|(_, l)| *l)
        .unwrap_or("None")
}

fn outro_mode_label(mode: OutroTransitionMode) -> &'static str {
    OUTRO_MODES
        .iter()
        .find(|(m, _)| *m == mode)
        .map(|(_, l)| *l)
        .unwrap_or("None")
}

fn overlay_uses_point_cloud(ov: &OverlayTransitionData) -> bool {
    matches!(
        ov.effective_intro_mode(),
        IntroTransitionMode::PointCloud | IntroTransitionMode::PhotoToPointCloud
    ) || ov.effective_outro_mode() == OutroTransitionMode::PointCloud
}

fn render_hybrid_bookend_controls(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    motion: &mut splat_render::CameraMotionData,
    saved_presets: &[splat_render::PointCloudPreset],
    home_gltf: CameraPose,
    has_photo: bool,
) -> (bool, bool) {
    let mut fx_dirty = false;
    let mut discrete_fx_dirty = false;
    let ov = &mut motion.overlay_transition;
    let intro_mode = ov.effective_intro_mode();
    let outro_mode = ov.effective_outro_mode();

    ui.horizontal(|ui| {
        ui.label(RichText::new("Intro Mode").size(11.0).color(pal.muted));
        egui::ComboBox::from_id_salt("hyb_intro_mode_cb")
            .selected_text(intro_mode_label(intro_mode))
            .width(142.0)
            .show_ui(ui, |ui| {
                for &(mode, lbl) in INTRO_MODES {
                    let needs_photo = matches!(
                        mode,
                        IntroTransitionMode::Photo | IntroTransitionMode::PhotoToPointCloud
                    );
                    let enabled = !needs_photo || has_photo;
                    let resp = ui
                        .add_enabled_ui(enabled, |ui| ui.selectable_label(intro_mode == mode, lbl))
                        .inner;
                    if resp.clicked() {
                        set_bookend_intro_mode(ov, mode);
                        fx_dirty = true;
                        discrete_fx_dirty = true;
                    } else if !enabled {
                        resp.on_disabled_hover_text("Load a source photo to enable Photo intro");
                    }
                }
            });
    });
    if intro_mode != IntroTransitionMode::None {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Intro").size(11.0).color(pal.muted));
            if ui
                .add(
                    egui::Slider::new(&mut ov.intro_s, 0.2..=4.0)
                        .suffix(" s")
                        .max_decimals(1),
                )
                .changed()
            {
                fx_dirty = true;
            }
        });
    }
    if intro_mode == IntroTransitionMode::PhotoToPointCloud {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Photo → Cloud").size(11.0).color(pal.muted));
            if ui
                .add(
                    egui::Slider::new(&mut ov.photo_to_cloud_s, 0.2..=4.0)
                        .suffix(" s")
                        .max_decimals(1),
                )
                .changed()
            {
                fx_dirty = true;
            }
        });
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Outro Mode").size(11.0).color(pal.muted));
        egui::ComboBox::from_id_salt("hyb_outro_mode_cb")
            .selected_text(outro_mode_label(outro_mode))
            .width(142.0)
            .show_ui(ui, |ui| {
                for &(mode, lbl) in OUTRO_MODES {
                    let needs_photo = mode == OutroTransitionMode::Photo;
                    let enabled = !needs_photo || has_photo;
                    let resp = ui
                        .add_enabled_ui(enabled, |ui| ui.selectable_label(outro_mode == mode, lbl))
                        .inner;
                    if resp.clicked() {
                        set_bookend_outro_mode(ov, mode);
                        fx_dirty = true;
                        discrete_fx_dirty = true;
                    } else if !enabled {
                        resp.on_disabled_hover_text("Load a source photo to enable Photo outro");
                    }
                }
            });
    });
    if outro_mode != OutroTransitionMode::None {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Outro").size(11.0).color(pal.muted));
            if ui
                .add(
                    egui::Slider::new(&mut ov.outro_s, 0.2..=4.0)
                        .suffix(" s")
                        .max_decimals(1),
                )
                .changed()
            {
                fx_dirty = true;
            }
        });
    }

    if overlay_uses_point_cloud(ov) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("PC Preset").size(11.0).color(pal.muted));
            egui::ComboBox::from_id_salt("hyb_pc_preset_cb")
                .selected_text(&ov.point_cloud_preset)
                .width(142.0)
                .show_ui(ui, |ui| {
                    for preset in saved_presets {
                        let active = preset.name.eq_ignore_ascii_case(&ov.point_cloud_preset);
                        if ui.selectable_label(active, &preset.name).clicked() {
                            ov.point_cloud_preset = preset.name.clone();
                            fx_dirty = true;
                            discrete_fx_dirty = true;
                        }
                    }
                });
        });
        if ui
            .checkbox(&mut ov.point_cloud_continuous_leak, "Continuous Leak")
            .on_hover_text(
                "Leaving this unchecked locks all modifiers on Path 1 cut frames (endpoint_lock_override: Some(true)). Checking it honors animated leak and noise at the cut.",
            )
            .changed()
        {
            fx_dirty = true;
            discrete_fx_dirty = true;
        }
    }

    if (intro_mode != IntroTransitionMode::None || outro_mode != OutroTransitionMode::None)
        && ui
            .small_button("Insert Home as #1")
            .on_hover_text("Insert exact photo-match camera view at start of Custom Path")
            .clicked()
    {
        motion.mode = "custom_path".to_string();
        motion.keyframes.insert(
            0,
            CameraKeyframeData {
                id: next_keyframe_id(&motion.keyframes),
                position: home_gltf.position,
                target: home_gltf.target,
                fov: home_gltf.fov_deg,
            },
        );
        fx_dirty = true;
        discrete_fx_dirty = true;
    }

    (fx_dirty, discrete_fx_dirty)
}
use splat_video::{
    encoder_badge_label, evaluate_bookend_weights, resolve_motion_timeline, CameraMotionSampler,
    VideoQuality,
};

use crate::state::{
    is_supported_image_path, resolve_export_uses_hybrid, ActiveTask, AppState, WorkerCommand,
};
use crate::theme::{
    accent_button, card_frame, dock_label, seg_track_frame, segmented_option, StudioPalette,
};
use crate::worker::WorkerHandle;

const PRESETS: &[(&str, &str)] = &[
    ("subtle_drift", "Subtle Drift"),
    ("living_still", "Living Still"),
    ("slow_push", "Slow Push"),
    ("gentle_arc", "Gentle Arc"),
    ("ken_burns", "Ken Burns"),
];

const LOOP_MODES: &[(&str, &str)] = &[
    ("ping_pong", "Ping-Pong"),
    ("closed", "Closed Loop"),
    ("one_way", "One-Way"),
];

/// Compute the active camera pose in OpenCV coordinates for the given view source.
///
/// In Splat `Framed` mode, converts `state.camera` via `framed_to_free` so keyframe capture
/// reflects the visible tilt/zoom instead of stale `state.free_camera`.
pub fn current_camera_pose_for_view(state: &AppState, is_hybrid: bool) -> CameraPose {
    let free = if !is_hybrid && state.camera_mode == CameraMode::Framed {
        let (h, focal, focus_center) = if let Some(spv) = state.active_spv1() {
            let fc = spv
                .focus_center
                .filter(|c| c.iter().all(|v| v.is_finite()))
                .unwrap_or([0.0, 0.0, spv.center_depth.max(0.05)]);
            (spv.height, spv.focal, fc)
        } else {
            (720, 1000.0, [0.0, 0.0, 2.0])
        };
        framed_to_free(&state.camera, focus_center, h, focal)
    } else {
        state.free_camera
    };
    let (_, pos, _) = free_orbit_camera_pose(&free);
    CameraPose {
        position: pos,
        target: free.target,
        fov_deg: free.fov_deg,
    }
}

/// Compute the home camera pose in OpenCV coordinates for the given export/preview source.
pub fn home_camera_pose_cv(state: &AppState, is_hybrid: bool) -> CameraPose {
    let home_free = state.home_free_camera_for_source(is_hybrid);
    let (_, pos, _) = free_orbit_camera_pose(&home_free);
    CameraPose {
        position: pos,
        target: home_free.target,
        fov_deg: home_free.fov_deg,
    }
}

fn pose_cv_to_gltf(pose: CameraPose) -> CameraPose {
    CameraPose {
        position: cv_to_gltf_pos(pose.position),
        target: cv_to_gltf_pos(pose.target),
        fov_deg: pose.fov_deg,
    }
}

fn pose_gltf_to_cv(pose: CameraPose) -> CameraPose {
    CameraPose {
        position: gltf_to_cv_pos(pose.position),
        target: gltf_to_cv_pos(pose.target),
        fov_deg: pose.fov_deg,
    }
}

fn next_keyframe_id(kfs: &[CameraKeyframeData]) -> String {
    let mut max_n = kfs.len();
    for k in kfs {
        if let Some(num) =
            k.id.strip_prefix("kf_")
                .and_then(|s| s.parse::<usize>().ok())
        {
            max_n = max_n.max(num);
        }
    }
    format!("kf_{}", max_n + 1)
}

fn jump_free_camera_to(state: &mut AppState, pos: [f32; 3], target: [f32; 3], fov_deg: f32) {
    let dx = target[0] - pos[0];
    let dy = target[1] - pos[1];
    let dz = target[2] - pos[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.05);
    let pitch = (dy / dist).clamp(-0.99, 0.99).asin();
    let yaw = dx.atan2(dz);
    state.free_camera.target = target;
    state.free_camera.distance = dist;
    state.free_camera.yaw = yaw;
    state.free_camera.pitch = pitch;
    state.free_camera.fov_deg = fov_deg.clamp(5.0, 140.0);
}

/// Return whether `state.hybrid_ui.effects` is safe to persist to the active scene directory.
///
/// Guards against overwriting a newly selected scene's `effects.json` with stale effects
/// from the previous scene while `state.hybrid_ui.needs_reload` is still `true`.
pub fn can_save_local_effects(state: &AppState) -> bool {
    state.hybrid_ui.scene_json_path.is_some() && !state.hybrid_ui.needs_reload
}

/// Render the shared `Export Source` (`Hybrid 3D | 3D Splat`) toggle when both sources exist.
pub fn render_export_source_toggle(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    idle: bool,
) {
    if !(state.has_hybrid() && state.active_spv1().is_some()) {
        return;
    }
    dock_label(ui, pal, "Export Source");
    ui.add_space(2.0);
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut state.video_source_hybrid,
                true,
                "Hybrid 3D",
                idle,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut state.video_source_hybrid,
                false,
                "3D Splat",
                idle,
            );
        });
    });
    ui.add_space(4.0);
}

/// Build the MP4 export [`WorkerCommand`] for the active export source.
///
/// Gates `photo_path` and `opts.overlay_photo` on `state.preview_photo.is_some()` so imported
/// `.ply`/`.splat` paths are never passed to `read_image()`, while still forwarding
/// `preview_photo` alongside `photo_path` so worker fallback works when the disk file fails.
pub fn build_mp4_export_command(state: &AppState, out_path: PathBuf) -> Option<WorkerCommand> {
    let uses_hybrid = resolve_export_uses_hybrid(state);
    let mut opts = state.video_options.clone();
    opts.camera_motion = state.hybrid_ui.effects.camera_motion.clone();
    let has_photo = state.preview_photo.is_some();
    let photo_path = has_photo.then(|| state.active_photo_path.clone()).flatten();
    // On a cold Hybrid export (needs_reload), the new scene's effects.json may enable overlay fade
    // even when stale previous-scene state has it disabled; worker filters by loaded enabled flag.
    let ov = &opts.camera_motion.overlay_transition;
    let overlay_wanted = ov.enabled
        || matches!(
            ov.effective_intro_mode(),
            IntroTransitionMode::Photo
                | IntroTransitionMode::PointCloud
                | IntroTransitionMode::PhotoToPointCloud
        )
        || matches!(
            ov.effective_outro_mode(),
            OutroTransitionMode::Photo | OutroTransitionMode::PointCloud
        )
        || (uses_hybrid && state.hybrid_ui.needs_reload);
    opts.overlay_photo = if has_photo && overlay_wanted {
        state.preview_photo.clone()
    } else {
        None
    };
    if uses_hybrid {
        let hyb_path = state.hybrid_ui.scene_json_path.clone()?;
        let home_pose = (!state.hybrid_ui.needs_reload).then(|| home_camera_pose_cv(state, true));
        let point_cloud_preset = Some(
            state
                .point_cloud_ui
                .resolve_preset_by_name(&ov.point_cloud_preset),
        );
        let source_photo_path = photo_path
            .as_deref()
            .filter(|p| is_supported_image_path(p))
            .or_else(|| {
                state
                    .active_photo_path
                    .as_deref()
                    .filter(|p| is_supported_image_path(p))
            })
            .map(PathBuf::from);
        Some(WorkerCommand::ExportHybridMp4 {
            scene_json_path: hyb_path,
            snapshot: Box::new(state.hybrid_render_snapshot()),
            home_pose,
            photo_path,
            point_cloud_preset,
            source_photo_path,
            out_path,
            opts,
        })
    } else {
        let spv1 = state.active_spv1()?;
        let home_pose = home_camera_pose_cv(state, false);
        Some(WorkerCommand::ExportCameraPathMp4 {
            spv1,
            home_pose,
            photo_path,
            out_path,
            opts,
        })
    }
}

/// Prompt for an MP4 save path and dispatch the active source export when idle.
///
/// Sets `busy_task = Some(ActiveTask::ExportingMp4)` and `progress_pct = Some(0)` strictly
/// when a command is actually dispatched to the worker.
pub fn dispatch_mp4_export(state: &mut AppState, worker: &mut WorkerHandle, file_suffix: &str) {
    if state.busy_task.is_some() {
        return;
    }
    let uses_hybrid = resolve_export_uses_hybrid(state);
    let has_source = if uses_hybrid {
        state.has_hybrid()
    } else {
        state.active_spv1().is_some()
    };
    if !has_source {
        return;
    }
    let stem = state
        .active_photo_path
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("scene");
    let Some(out) = rfd::FileDialog::new()
        .set_file_name(format!("{stem}{file_suffix}"))
        .add_filter("MP4 Video", &["mp4"])
        .save_file()
    else {
        return;
    };
    if let Some(cmd) = build_mp4_export_command(state, out) {
        state.busy_task = Some(ActiveTask::ExportingMp4);
        state.progress_pct = Some(0);
        worker.send(cmd);
    }
}

/// Render the embedded Camera Motion & MP4 Export controls.
pub fn render_video_panel(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    is_hybrid: bool,
) {
    let mut fx_dirty = false;
    let mut discrete_fx_dirty = false;
    let has_photo = state.preview_photo.is_some();
    let local_scene_dir = can_save_local_effects(state)
        .then(|| {
            state
                .hybrid_ui
                .scene_json_path
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        })
        .flatten();
    let motion_dur = state.video_options.duration_sec.max(1) as f32;
    let cur_pose_gltf = pose_cv_to_gltf(current_camera_pose_for_view(state, is_hybrid));
    let home_gltf = pose_cv_to_gltf(home_camera_pose_cv(state, is_hybrid));
    let motion = &mut state.hybrid_ui.effects.camera_motion;

    dock_label(ui, pal, "Camera Motion");
    ui.add_space(4.0);

    // Auto Preset | Custom Path
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            let is_preset = motion.mode != "custom_path";
            if cols[0]
                .add(
                    Button::new(RichText::new("Auto Preset").size(11.0).color(if is_preset {
                        pal.accent
                    } else {
                        pal.muted
                    }))
                    .fill(if is_preset {
                        pal.accent_soft
                    } else {
                        egui::Color32::TRANSPARENT
                    })
                    .stroke(if is_preset {
                        Stroke::new(1.0, pal.accent_border)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(5)),
                )
                .clicked()
            {
                motion.mode = "preset".to_string();
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
            let is_custom = !is_preset;
            if cols[1]
                .add(
                    Button::new(RichText::new("Custom Path").size(11.0).color(if is_custom {
                        pal.accent
                    } else {
                        pal.muted
                    }))
                    .fill(if is_custom {
                        pal.accent_soft
                    } else {
                        egui::Color32::TRANSPARENT
                    })
                    .stroke(if is_custom {
                        Stroke::new(1.0, pal.accent_border)
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(5)),
                )
                .clicked()
            {
                motion.mode = "custom_path".to_string();
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
        });
    });

    ui.add_space(6.0);
    if motion.mode != "custom_path" {
        let cur_label = PRESETS
            .iter()
            .find(|(id, _)| *id == motion.preset)
            .map(|(_, l)| *l)
            .unwrap_or("Subtle Drift");
        ui.horizontal(|ui| {
            ui.label(RichText::new("Preset").size(11.0).color(pal.muted));
            egui::ComboBox::from_id_salt("cam_preset_cb")
                .selected_text(cur_label)
                .width(150.0)
                .show_ui(ui, |ui| {
                    for &(id, lbl) in PRESETS {
                        if ui.selectable_label(motion.preset == id, lbl).clicked() {
                            motion.preset = id.to_string();
                            fx_dirty = true;
                            discrete_fx_dirty = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Intensity").size(11.0).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut motion.intensity, 0.05..=1.0).max_decimals(2))
                .changed()
            {
                fx_dirty = true;
            }
        });
    } else {
        // Custom keyframe list & actions
        ui.horizontal(|ui| {
            if ui.small_button("+ Add View").clicked() {
                let id = next_keyframe_id(&motion.keyframes);
                motion.keyframes.push(CameraKeyframeData {
                    id,
                    position: cur_pose_gltf.position,
                    target: cur_pose_gltf.target,
                    fov: cur_pose_gltf.fov_deg,
                });
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
            if ui
                .add_enabled(!motion.keyframes.is_empty(), Button::new("Clear").small())
                .clicked()
            {
                motion.keyframes.clear();
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} pts", motion.keyframes.len()))
                        .monospace()
                        .size(10.0)
                        .color(pal.muted),
                );
            });
        });
        ui.add_space(4.0);

        let mut jump_to: Option<([f32; 3], [f32; 3], f32)> = None;
        let mut update_idx: Option<usize> = None;
        let mut delete_idx: Option<usize> = None;
        let mut swap_pair: Option<(usize, usize)> = None;

        let kf_len = motion.keyframes.len();
        for (i, kf) in motion.keyframes.iter().enumerate() {
            card_frame(pal, false).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("#{}", i + 1))
                            .monospace()
                            .size(10.5)
                            .strong()
                            .color(pal.accent),
                    );
                    ui.label(
                        RichText::new(format!("fov {:.0}°", kf.fov))
                            .monospace()
                            .size(10.0)
                            .color(pal.muted),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .small_button("×")
                            .on_hover_text("Delete keyframe")
                            .clicked()
                        {
                            delete_idx = Some(i);
                        }
                        if i + 1 < kf_len
                            && ui.small_button("↓").on_hover_text("Move down").clicked()
                        {
                            swap_pair = Some((i, i + 1));
                        }
                        if i > 0 && ui.small_button("↑").on_hover_text("Move up").clicked() {
                            swap_pair = Some((i - 1, i));
                        }
                        if ui
                            .small_button("Set")
                            .on_hover_text("Update with current view")
                            .clicked()
                        {
                            update_idx = Some(i);
                        }
                        if ui
                            .small_button("Go")
                            .on_hover_text("Jump camera here")
                            .clicked()
                        {
                            jump_to = Some((kf.position, kf.target, kf.fov));
                        }
                    });
                });
            });
            ui.add_space(2.0);
        }

        if let Some(i) = update_idx {
            motion.keyframes[i].position = cur_pose_gltf.position;
            motion.keyframes[i].target = cur_pose_gltf.target;
            motion.keyframes[i].fov = cur_pose_gltf.fov_deg;
            fx_dirty = true;
            discrete_fx_dirty = true;
        }
        if let Some(i) = delete_idx {
            motion.keyframes.remove(i);
            fx_dirty = true;
            discrete_fx_dirty = true;
        }
        if let Some((a, b)) = swap_pair {
            motion.keyframes.swap(a, b);
            fx_dirty = true;
            discrete_fx_dirty = true;
        }

        let loop_lbl = LOOP_MODES
            .iter()
            .find(|(id, _)| *id == motion.loop_mode)
            .map(|(_, l)| *l)
            .unwrap_or("Ping-Pong");
        ui.horizontal(|ui| {
            ui.label(RichText::new("Loop").size(11.0).color(pal.muted));
            egui::ComboBox::from_id_salt("cam_loop_mode_cb")
                .selected_text(loop_lbl)
                .width(120.0)
                .show_ui(ui, |ui| {
                    for &(id, lbl) in LOOP_MODES {
                        if ui.selectable_label(motion.loop_mode == id, lbl).clicked() {
                            motion.loop_mode = id.to_string();
                            fx_dirty = true;
                            discrete_fx_dirty = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Smoothness").size(11.0).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut motion.smoothness, 0.0..=1.0).max_decimals(2))
                .changed()
            {
                fx_dirty = true;
            }
        });
        ui.checkbox(&mut state.show_path_overlay, "Show path overlay");

        if let Some((p, t, f)) = jump_to {
            state.stop_camera_preview(false);
            if !is_hybrid {
                state.camera_mode = CameraMode::Free3D;
            }
            jump_free_camera_to(state, gltf_to_cv_pos(p), gltf_to_cv_pos(t), f);
        }
    }

    // Additive Start / End Holds
    let motion = &mut state.hybrid_ui.effects.camera_motion;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Start Hold").size(11.0).color(pal.muted));
        if ui
            .add(
                egui::Slider::new(&mut motion.start_hold_s, 0.0..=6.0)
                    .suffix(" s")
                    .max_decimals(1),
            )
            .changed()
        {
            fx_dirty = true;
        }
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("End Hold").size(11.0).color(pal.muted));
        if ui
            .add(
                egui::Slider::new(&mut motion.end_hold_s, 0.0..=6.0)
                    .suffix(" s")
                    .max_decimals(1),
            )
            .changed()
        {
            fx_dirty = true;
        }
    });

    // Bookend intro/outro transitions (Path 1 Hybrid modes or legacy Photo fade for 3D Splat).
    ui.add_space(4.0);
    if is_hybrid {
        let (bk_dirty, bk_discrete) = render_hybrid_bookend_controls(
            ui,
            pal,
            motion,
            &state.point_cloud_ui.saved_presets,
            home_gltf,
            has_photo,
        );
        fx_dirty |= bk_dirty;
        discrete_fx_dirty |= bk_discrete;
    } else {
        let ov = &mut motion.overlay_transition;
        if ui
            .add_enabled(
                has_photo,
                egui::Checkbox::new(&mut ov.enabled, "Photo → Scene Fade"),
            )
            .on_disabled_hover_text("Load a source photo to enable fade")
            .changed()
        {
            let mode = if ov.enabled {
                IntroTransitionMode::Photo
            } else {
                IntroTransitionMode::None
            };
            set_bookend_intro_mode(ov, mode);
            fx_dirty = true;
            discrete_fx_dirty = true;
        }
        if has_photo && ov.enabled {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Intro").size(11.0).color(pal.muted));
                if ui
                    .add(
                        egui::Slider::new(&mut ov.intro_s, 0.2..=4.0)
                            .suffix(" s")
                            .max_decimals(1),
                    )
                    .changed()
                {
                    fx_dirty = true;
                }
            });
            if ui
                .checkbox(&mut ov.outro_enabled, "Outro fade back to photo")
                .changed()
            {
                let mode = if ov.outro_enabled {
                    OutroTransitionMode::Photo
                } else {
                    OutroTransitionMode::None
                };
                set_bookend_outro_mode(ov, mode);
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
            if ov.outro_enabled {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Outro").size(11.0).color(pal.muted));
                    if ui
                        .add(
                            egui::Slider::new(&mut ov.outro_s, 0.2..=4.0)
                                .suffix(" s")
                                .max_decimals(1),
                        )
                        .changed()
                    {
                        fx_dirty = true;
                    }
                });
            }
            if ui
                .small_button("Insert Home as #1")
                .on_hover_text("Insert exact photo-match camera view at start of Custom Path")
                .clicked()
            {
                motion.mode = "custom_path".to_string();
                motion.keyframes.insert(
                    0,
                    CameraKeyframeData {
                        id: next_keyframe_id(&motion.keyframes),
                        position: home_gltf.position,
                        target: home_gltf.target,
                        fov: home_gltf.fov_deg,
                    },
                );
                fx_dirty = true;
                discrete_fx_dirty = true;
            }
        }
    }

    let tl = resolve_motion_timeline(motion_dur, motion);
    EguiFrame::new()
        .fill(pal.bg)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Total duration").size(10.5).color(pal.muted));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{:.1}s", tl.total_duration_s))
                            .monospace()
                            .size(11.0)
                            .color(pal.accent),
                    );
                });
            });
        });

    ui.add_space(6.0);
    // Preview Motion toggle & Export Settings
    let now_s = ui.input(|i| i.time);
    ui.horizontal(|ui| {
        let preview_lbl = if state.camera_preview_active {
            "Stop Preview"
        } else {
            "Preview Motion"
        };
        if ui.button(preview_lbl).clicked() {
            if !state.camera_preview_active {
                state.camera_preview_active = true;
                state.camera_preview_started_at = Some(now_s);
                state.camera_preview_time_s = Some(0.0);
                if is_hybrid {
                    if state.camera_preview_prev_playing.is_none() {
                        state.camera_preview_prev_playing = Some(state.hybrid_ui.playing);
                    }
                    state.hybrid_ui.playing = true;
                } else if state.camera_mode == CameraMode::Framed {
                    state.camera_mode = CameraMode::Free3D;
                }
            } else {
                state.stop_camera_preview(true);
                if is_hybrid {
                    state.compare_opacity = 0.0;
                }
            }
        }
    });
    if state.camera_preview_active {
        let started = *state.camera_preview_started_at.get_or_insert(now_s);
        let sampler = CameraMotionSampler::new(
            state.hybrid_ui.effects.camera_motion.clone(),
            home_gltf,
            motion_dur,
        );
        let t = ((now_s - started).max(0.0) as f32)
            .rem_euclid(sampler.timeline.total_duration_s.max(0.5));
        state.camera_preview_time_s = Some(t);
        let ov = &state.hybrid_ui.effects.camera_motion.overlay_transition;
        let ov_enabled = ov.enabled;
        let use_bookend_pose = is_hybrid && overlay_uses_point_cloud(ov);
        let p_cv = pose_gltf_to_cv(if use_bookend_pose {
            sampler.evaluate_at_time_with_home_return(t)
        } else {
            sampler.evaluate_at_time(t)
        });
        jump_free_camera_to(state, p_cv.position, p_cv.target, p_cv.fov_deg);
        if is_hybrid {
            let weights = evaluate_bookend_weights(
                t,
                &sampler.timeline,
                &state.hybrid_ui.effects.camera_motion,
            );
            state.compare_opacity = if has_photo { weights.photo_alpha } else { 0.0 };
        } else if has_photo && ov_enabled {
            state.compare_opacity = sampler.overlay_opacity_at_time(t);
        }
        ui.ctx().request_repaint();
    }

    ui.add_space(8.0);
    ui.separator();
    ui.add_space(6.0);
    dock_label(ui, pal, "Export Video (MP4)");
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        ui.label(RichText::new("Motion").size(11.0).color(pal.muted));
        if ui
            .add(egui::Slider::new(&mut state.video_options.duration_sec, 2..=30).suffix(" s"))
            .changed()
        {
            fx_dirty = true;
        }
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Res").size(11.0).color(pal.muted));
        for &(edge, lbl) in &[(1920u32, "1080p"), (2560, "1440p"), (3840, "4K")] {
            if ui
                .selectable_label(state.video_options.max_edge == edge, lbl)
                .clicked()
            {
                state.video_options.max_edge = edge;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("FPS").size(11.0).color(pal.muted));
        for &fps in &[24u32, 30, 60] {
            if ui
                .selectable_label(state.video_options.fps == fps, format!("{fps}"))
                .clicked()
            {
                state.video_options.fps = fps;
            }
        }
    });
    ui.add_space(4.0);
    ui.label(RichText::new("Quality").size(11.0).color(pal.muted));
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(3, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut state.video_options.quality,
                VideoQuality::Standard,
                VideoQuality::Standard.label(),
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut state.video_options.quality,
                VideoQuality::High,
                VideoQuality::High.label(),
                true,
            );
            segmented_option(
                &mut cols[2],
                pal,
                &mut state.video_options.quality,
                VideoQuality::Master,
                VideoQuality::Master.label(),
                true,
            );
        });
    });
    ui.label(
        RichText::new(encoder_badge_label(state.video_options.quality))
            .monospace()
            .size(9.5)
            .color(pal.muted),
    );

    render_export_source_toggle(ui, pal, state, state.busy_task.is_none());

    let uses_hybrid = resolve_export_uses_hybrid(state);
    ui.add_space(6.0);
    let can_export = state.busy_task.is_none()
        && if uses_hybrid {
            state.has_hybrid()
        } else {
            state.active_spv1().is_some()
        };
    if accent_button(ui, pal, "Export MP4", can_export, true).clicked() {
        dispatch_mp4_export(state, worker, "-motion.mp4");
    }

    if fx_dirty {
        state.hybrid_ui.effects.loop_duration_s = state.video_options.duration_sec.max(1) as f32;
        state.hybrid_ui.effects_dirty = true;
    }
    let pointer_down = ui.input(|i| i.pointer.any_down());
    let should_flush_effects =
        discrete_fx_dirty || (state.hybrid_ui.effects_dirty && !pointer_down);
    if should_flush_effects && !state.hybrid_ui.needs_reload {
        if let Some(dir) = local_scene_dir {
            worker.send(WorkerCommand::SaveLocalEffects {
                scene_dir: dir,
                effects: state.hybrid_ui.effects.clone(),
            });
        }
        if can_save_local_effects(state) && state.bridge_ready() {
            if let Some(sref) = &state.hybrid_ui.bridge_scene_ref {
                worker.send(WorkerCommand::BridgeSaveEffects {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                    effects: state.hybrid_ui.effects.clone(),
                });
            }
        }
        state.hybrid_ui.effects_dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_mp4_export_command_filters_non_image_source_photo_path() {
        let mut state = AppState::new();
        state.hybrid_ui.scene_json_path = Some(PathBuf::from("hybrid/scene.json"));
        state.video_source_hybrid = true;
        state.preview_photo = Some(splat_core::RgbImage {
            width: 4,
            height: 4,
            data: vec![128; 4 * 4 * 3],
        });
        state.active_photo_path = Some(PathBuf::from("imported/scene.ply"));

        match build_mp4_export_command(&state, PathBuf::from("out.mp4"))
            .expect("hybrid export command should build")
        {
            WorkerCommand::ExportHybridMp4 {
                source_photo_path, ..
            } => {
                assert!(source_photo_path.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        state.active_photo_path = Some(PathBuf::from("photos/shot.jpg"));
        match build_mp4_export_command(&state, PathBuf::from("out.mp4"))
            .expect("hybrid export command should build")
        {
            WorkerCommand::ExportHybridMp4 {
                source_photo_path, ..
            } => {
                assert_eq!(source_photo_path, Some(PathBuf::from("photos/shot.jpg")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn test_enabling_point_cloud_bookend_defaults_to_heritage_leak_and_continuous_leak() {
        // Intro: None -> PointCloud defaults preset to Heritage Leak and enables continuous leak.
        let mut ov = OverlayTransitionData::default();
        assert_eq!(
            ov.point_cloud_preset,
            splat_render::DEFAULT_POINT_CLOUD_PRESET_NAME
        );
        assert!(!ov.point_cloud_continuous_leak);

        set_bookend_intro_mode(&mut ov, IntroTransitionMode::PointCloud);
        assert!(ov.point_cloud_continuous_leak);
        assert_eq!(
            ov.point_cloud_preset,
            splat_render::DEFAULT_BOOKEND_PRESET_NAME
        );

        // Intro: Photo -> PhotoToPointCloud also upgrades untouched default preset and sets continuous leak.
        let mut ov2 = OverlayTransitionData::default();
        set_bookend_intro_mode(&mut ov2, IntroTransitionMode::Photo);
        assert!(!ov2.point_cloud_continuous_leak);
        set_bookend_intro_mode(&mut ov2, IntroTransitionMode::PhotoToPointCloud);
        assert!(ov2.point_cloud_continuous_leak);
        assert_eq!(
            ov2.point_cloud_preset,
            splat_render::DEFAULT_BOOKEND_PRESET_NAME
        );

        // Outro: None -> PointCloud upgrades untouched default preset and sets continuous leak.
        let mut ov3 = OverlayTransitionData::default();
        set_bookend_outro_mode(&mut ov3, OutroTransitionMode::PointCloud);
        assert!(ov3.point_cloud_continuous_leak);
        assert_eq!(
            ov3.point_cloud_preset,
            splat_render::DEFAULT_BOOKEND_PRESET_NAME
        );

        // Custom user-selected preset is preserved when enabling PointCloud bookend.
        let mut ov4 = OverlayTransitionData {
            point_cloud_preset: "Nebula Drift".to_string(),
            ..Default::default()
        };
        set_bookend_intro_mode(&mut ov4, IntroTransitionMode::PointCloud);
        assert!(ov4.point_cloud_continuous_leak);
        assert_eq!(ov4.point_cloud_preset, "Nebula Drift");

        // Switching away and back preserves custom preset and does not crash.
        set_bookend_outro_mode(&mut ov4, OutroTransitionMode::Photo);
        set_bookend_outro_mode(&mut ov4, OutroTransitionMode::PointCloud);
        assert!(ov4.point_cloud_continuous_leak);
        assert_eq!(ov4.point_cloud_preset, "Nebula Drift");
    }
}
