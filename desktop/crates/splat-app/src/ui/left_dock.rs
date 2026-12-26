//! 248px collapsible Optical Darkroom LeftDock matching `frontend/src/components/studio/LeftDock.jsx`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use egui::{
    Align, Button, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke, Vec2,
};
use splat_bridge::BridgeJobOptions;
use splat_models::ComputeDevice;

use crate::state::{
    is_supported_image_path, resolve_export_uses_hybrid, ActiveTask, AppMode, AppState,
    SavedSceneOrigin, StageView, WorkerCommand, POINT_CLOUD_SLOT_A, POINT_CLOUD_SLOT_B,
};
use crate::theme::{
    accent_button, dock_label, paint_active_source_bar, seg_track_frame, segmented_option,
    StudioPalette,
};
use crate::ui::point_cloud_panel::{assign_point_cloud_slot, find_autosave_source_image};
use crate::ui::video_panel::{dispatch_mp4_export, render_export_source_toggle};
use crate::worker::WorkerHandle;

pub struct LeftDockActions {
    pub open_photo_path: Option<PathBuf>,
    pub load_sample: bool,
    pub open_splat_path: Option<PathBuf>,
    pub open_autosave_dir: Option<PathBuf>,
}

pub fn render_left_dock(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) -> LeftDockActions {
    let mut actions = LeftDockActions {
        open_photo_path: None,
        load_sample: false,
        open_splat_path: None,
        open_autosave_dir: None,
    };

    if !state.left_dock_open || state.zen_mode {
        return actions;
    }

    egui::Panel::left("optical_left_dock")
        .resizable(true)
        .default_size(248.0)
        .min_size(220.0)
        .max_size(320.0)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border))
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let idle = state.busy_task.is_none();

                    // Sources section
                    ui.horizontal(|ui| {
                        dock_label(ui, pal, "Sources");
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(state.sources.len().to_string())
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.muted),
                            );
                        });
                    });
                    ui.add_space(5.0);
                    ui.columns(3, |cols| {
                        if cols[0]
                            .add_enabled(
                                idle,
                                Button::new(RichText::new("Photo").size(11.0))
                                    .min_size(Vec2::new(cols[0].available_width(), 28.0)),
                            )
                            .on_hover_text("Open photo (JPEG, PNG, WebP, HEIC, TIFF, BMP)")
                            .clicked()
                        {
                            actions.open_photo_path = crate::ui::open_image_dialog();
                        }
                        if cols[1]
                            .add_enabled(
                                idle,
                                Button::new(RichText::new("Splat").size(11.0))
                                    .min_size(Vec2::new(cols[1].available_width(), 28.0)),
                            )
                            .on_hover_text("Import .ply, .splat, or .spv1")
                            .clicked()
                        {
                            actions.open_splat_path = rfd::FileDialog::new()
                                .add_filter("3D Splat", &["ply", "splat", "spv1"])
                                .pick_file();
                        }
                        if cols[2]
                            .add_enabled(
                                idle,
                                Button::new(RichText::new("Folder").size(11.0))
                                    .min_size(Vec2::new(cols[2].available_width(), 28.0)),
                            )
                            .on_hover_text("Load autosave or hybrid bundle folder")
                            .clicked()
                        {
                            actions.open_autosave_dir = rfd::FileDialog::new().pick_folder();
                        }
                    });
                    ui.add_space(4.0);
                    if ui
                        .add_enabled(
                            idle,
                            Button::new(RichText::new("Try Eileen Collins Sample").size(11.0))
                                .min_size(Vec2::new(ui.available_width(), 24.0)),
                        )
                        .clicked()
                    {
                        actions.load_sample = true;
                    }

                    // Active source cards
                    if !state.sources.is_empty() {
                        ui.add_space(6.0);
                        let mut select_id = None;
                        let mut remove_id = None;
                        let mut assign_pc_slot: Option<(u8, PathBuf)> = None;
                        let slot_a_busy = state.point_cloud_ui.slot_a.loading;
                        let slot_b_busy = state.point_cloud_ui.slot_b.loading;
                        for src in &state.sources {
                            let active = state.selected_source_id == Some(src.id);
                            let src_img_path = src
                                .path
                                .as_deref()
                                .filter(|p| is_supported_image_path(p))
                                .map(PathBuf::from);
                            let resp = EguiFrame::new()
                                .fill(if active {
                                    pal.accent_soft
                                } else {
                                    pal.elevated
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if active {
                                        pal.accent_border
                                    } else {
                                        pal.border
                                    },
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(8, 5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.label(
                                                RichText::new(&src.name)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(pal.text),
                                            );
                                            ui.label(
                                                RichText::new(&src.status)
                                                    .size(10.0)
                                                    .color(pal.muted),
                                            );
                                        });
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if src.removable && ui.small_button("×").clicked() {
                                                    remove_id = Some(src.id);
                                                }
                                                let can_assign_b =
                                                    src_img_path.is_some() && !slot_b_busy;
                                                let can_assign_a =
                                                    src_img_path.is_some() && !slot_a_busy;
                                                if ui
                                                    .add_enabled(can_assign_b, Button::new("B").small())
                                                    .on_hover_text("Assign to Point Cloud Slot B")
                                                    .clicked()
                                                {
                                                    if let Some(p) = &src_img_path {
                                                        assign_pc_slot =
                                                            Some((POINT_CLOUD_SLOT_B, p.clone()));
                                                    }
                                                }
                                                if ui
                                                    .add_enabled(can_assign_a, Button::new("A").small())
                                                    .on_hover_text("Assign to Point Cloud Slot A")
                                                    .clicked()
                                                {
                                                    if let Some(p) = &src_img_path {
                                                        assign_pc_slot =
                                                            Some((POINT_CLOUD_SLOT_A, p.clone()));
                                                    }
                                                }
                                            },
                                        );
                                    });
                                })
                                .response;
                            if active {
                                paint_active_source_bar(ui.painter(), resp.rect, pal.accent);
                            }
                            if resp.interact(egui::Sense::click()).clicked()
                                && remove_id.is_none()
                                && assign_pc_slot.is_none()
                            {
                                select_id = Some(src.id);
                            }
                            ui.add_space(3.0);
                        }
                        if let Some((slot_idx, path)) = assign_pc_slot {
                            assign_point_cloud_slot(state, worker, slot_idx, path);
                        } else if let Some(id) = remove_id {
                            state.remove_source(id);
                        } else if let Some(id) = select_id {
                            state.select_source_by_id(id);
                        }
                    }

                    // Saved scenes (Autosave browser)
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        dock_label(ui, pal, "Saved Scenes");
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button("↻")
                                .on_hover_text("Refresh saved scenes")
                                .clicked()
                            {
                                worker.send(WorkerCommand::RefreshAutosaves {
                                    bridge_url: state
                                        .bridge_ready()
                                        .then(|| state.bridge_url.clone()),
                                });
                            }
                        });
                    });
                    ui.add_space(4.0);
                    if state.autosaves.is_empty() {
                        ui.label(
                            RichText::new("Generated scenes autosave here.")
                                .size(10.5)
                                .color(pal.muted),
                        );
                    } else {
                        let mut load_origin: Option<SavedSceneOrigin> = None;
                        let mut assign_pc_slot: Option<(u8, PathBuf)> = None;
                        let slot_a_busy = state.point_cloud_ui.slot_a.loading;
                        let slot_b_busy = state.point_cloud_ui.slot_b.loading;
                        egui::ScrollArea::vertical()
                            .id_salt("autosaves_scroll")
                            .max_height(150.0)
                            .show(ui, |ui| {
                                for item in &state.autosaves {
                                    let is_server =
                                        matches!(item.origin, SavedSceneOrigin::Server { .. });
                                    let saved_img_path = match &item.origin {
                                        SavedSceneOrigin::Local(dir) => {
                                            find_autosave_source_image(dir)
                                        }
                                        SavedSceneOrigin::Server { .. } => None,
                                    };
                                    let resp = EguiFrame::new()
                                        .fill(pal.elevated)
                                        .stroke(Stroke::new(1.0, pal.border))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(8, 4))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.vertical(|ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.label(
                                                            RichText::new(&item.name)
                                                                .size(11.0)
                                                                .color(pal.text),
                                                        );
                                                        ui.label(
                                                            RichText::new(if is_server {
                                                                "Server"
                                                            } else {
                                                                "Local"
                                                            })
                                                            .size(8.5)
                                                            .strong()
                                                            .color(if is_server {
                                                                egui::Color32::from_rgb(
                                                                    96, 165, 250,
                                                                )
                                                            } else {
                                                                pal.muted
                                                            }),
                                                        );
                                                        if item.has_hybrid {
                                                            ui.label(
                                                                RichText::new("HYB")
                                                                    .size(9.0)
                                                                    .strong()
                                                                    .color(pal.accent),
                                                            );
                                                        }
                                                    });
                                                    let mode_t = if item.mode == "layered" {
                                                        "Focus"
                                                    } else {
                                                        "Full"
                                                    };
                                                    let spl = item
                                                        .splats
                                                        .map(|c| format!(" · {c}"))
                                                        .unwrap_or_default();
                                                    ui.label(
                                                        RichText::new(format!("{mode_t}{spl}"))
                                                            .monospace()
                                                            .size(9.5)
                                                            .color(pal.muted),
                                                    );
                                                });
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        let tip_b = if is_server {
                                                            "Open server scene locally first to assign"
                                                        } else {
                                                            "Assign source photo to Point Cloud Slot B"
                                                        };
                                                        let tip_a = if is_server {
                                                            "Open server scene locally first to assign"
                                                        } else {
                                                            "Assign source photo to Point Cloud Slot A"
                                                        };
                                                        if ui
                                                            .add_enabled(
                                                                saved_img_path.is_some()
                                                                    && !slot_b_busy,
                                                                Button::new("B").small(),
                                                            )
                                                            .on_hover_text(tip_b)
                                                            .clicked()
                                                        {
                                                            if let Some(p) = &saved_img_path {
                                                                assign_pc_slot = Some((
                                                                    POINT_CLOUD_SLOT_B,
                                                                    p.clone(),
                                                                ));
                                                            }
                                                        }
                                                        if ui
                                                            .add_enabled(
                                                                saved_img_path.is_some()
                                                                    && !slot_a_busy,
                                                                Button::new("A").small(),
                                                            )
                                                            .on_hover_text(tip_a)
                                                            .clicked()
                                                        {
                                                            if let Some(p) = &saved_img_path {
                                                                assign_pc_slot = Some((
                                                                    POINT_CLOUD_SLOT_A,
                                                                    p.clone(),
                                                                ));
                                                            }
                                                        }
                                                    },
                                                );
                                            });
                                        })
                                        .response
                                        .interact(egui::Sense::click());
                                    if resp.clicked() && idle && assign_pc_slot.is_none() {
                                        load_origin = Some(item.origin.clone());
                                    }
                                    ui.add_space(2.0);
                                }
                            });
                        if let Some((slot_idx, path)) = assign_pc_slot {
                            assign_point_cloud_slot(state, worker, slot_idx, path);
                        } else {
                            match load_origin {
                                Some(SavedSceneOrigin::Local(dir)) => {
                                    actions.open_autosave_dir = Some(dir);
                                }
                                Some(SavedSceneOrigin::Server { folder }) => {
                                    state.busy_task = Some(ActiveTask::LoadingAutosave);
                                    worker.send(WorkerCommand::LoadServerAutosave {
                                        url: state.bridge_url.clone(),
                                        folder,
                                        cache_dir: worker.data_dir().join("bridge_cache"),
                                    });
                                }
                                None => {}
                            }
                        }
                    }

                    // Reconstruction section
                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(8.0);
                    dock_label(ui, pal, "Reconstruction");
                    ui.add_space(5.0);

                    let mode_locked =
                        state.busy_task.is_some() || state.stage == StageView::MaskEditor;
                    seg_track_frame(pal).show(ui, |ui| {
                        ui.columns(2, |cols| {
                            segmented_option(
                                &mut cols[0],
                                pal,
                                &mut state.mode,
                                AppMode::SubjectFocus,
                                "Focus",
                                !mode_locked,
                            );
                            segmented_option(
                                &mut cols[1],
                                pal,
                                &mut state.mode,
                                AppMode::FullScene,
                                "Full Scene",
                                !mode_locked,
                            );
                        });
                    });

                    let bridge_ok = state.bridge_ready();
                    let gs_ok = bridge_ok
                        && state
                            .bridge_status
                            .as_ref()
                            .is_some_and(|s| s.gs_refine_available);
                    let sam3d_ok = bridge_ok
                        && state
                            .bridge_status
                            .as_ref()
                            .is_some_and(|s| s.sam3d_available);

                    if state.mode == AppMode::FullScene {
                        ui.add_space(6.0);
                        seg_track_frame(pal).show(ui, |ui| {
                            ui.columns(3, |cols| {
                                for (i, q) in ["fast", "high", "full"].into_iter().enumerate() {
                                    let lbl = match q {
                                        "fast" => "Fast",
                                        "high" => "High",
                                        _ => "Full",
                                    };
                                    let active = state.full_quality == q;
                                    if cols[i]
                                        .add_enabled(
                                            gs_ok && !mode_locked,
                                            Button::new(RichText::new(lbl).size(10.5).color(
                                                if active { pal.accent } else { pal.muted },
                                            ))
                                            .fill(
                                                if active {
                                                    pal.accent_soft
                                                } else {
                                                    egui::Color32::TRANSPARENT
                                                },
                                            ),
                                        )
                                        .clicked()
                                    {
                                        state.full_quality = q.to_string();
                                    }
                                }
                            });
                        });
                        ui.add_enabled(
                            sam3d_ok && !mode_locked,
                            egui::Checkbox::new(&mut state.full_auto_objects, "SAM 3D Objects"),
                        )
                        .on_disabled_hover_text(
                            "Requires local Python/CUDA backend with SAM 3D Objects",
                        );
                        if state.full_auto_objects && sam3d_ok {
                            ui.add_enabled(
                                !mode_locked,
                                egui::Checkbox::new(&mut state.full_export_meshes, "UV PNG Meshes"),
                            );
                            ui.add_space(4.0);
                            dock_label(ui, pal, "Object Preset");
                            ui.add_space(3.0);
                            seg_track_frame(pal).show(ui, |ui| {
                                ui.columns(3, |cols| {
                                    for (i, (val, lbl)) in [
                                        ("vehicles", "Vehicles"),
                                        ("street", "Street"),
                                        ("all", "All"),
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    {
                                        let active = state.full_object_preset == val;
                                        if cols[i]
                                            .add_enabled(
                                                !mode_locked,
                                                Button::new(RichText::new(lbl).size(10.5).color(
                                                    if active { pal.accent } else { pal.muted },
                                                ))
                                                .fill(if active {
                                                    pal.accent_soft
                                                } else {
                                                    egui::Color32::TRANSPARENT
                                                }),
                                            )
                                            .clicked()
                                        {
                                            state.full_object_preset = val.to_string();
                                        }
                                    }
                                });
                            });
                        }
                        ui.label(
                            RichText::new(if gs_ok {
                                "MoGe-3 · Full-SH 3DGS · Tiled Difix (Bridge)"
                            } else {
                                "Standalone ONNX MoGe-2 (start Python server for gs-refine)"
                            })
                            .size(10.0)
                            .color(pal.muted),
                        );
                    }

                    ui.add_space(6.0);
                    dock_label(ui, pal, "Compute Device");
                    ui.add_space(3.0);
                    let mut dev = state.compute_device;
                    seg_track_frame(pal).show(ui, |ui| {
                        ui.columns(2, |cols| {
                            segmented_option(
                                &mut cols[0],
                                pal,
                                &mut dev,
                                ComputeDevice::Auto,
                                "Auto GPU",
                                idle,
                            );
                            segmented_option(
                                &mut cols[1],
                                pal,
                                &mut dev,
                                ComputeDevice::Cpu,
                                "CPU Only",
                                idle,
                            );
                        });
                    });
                    if dev != state.compute_device {
                        if let Some(cmd) = state.set_compute_device(dev) {
                            worker.send(cmd);
                        }
                    }

                    ui.add_space(8.0);
                    if let Some(active) = state.busy_task {
                        let lbl = format!("{active:?}…");
                        ui.label(RichText::new(lbl).size(11.0).color(pal.accent));
                        if let Some(pct) = state.progress_pct {
                            ui.add(
                                egui::ProgressBar::new(f32::from(pct) / 100.0).show_percentage(),
                            );
                        } else {
                            ui.add(egui::ProgressBar::new(0.0).animate(true));
                        }
                        if ui
                            .add_enabled(
                                !state.cancelling,
                                Button::new(if state.cancelling {
                                    "Cancelling…"
                                } else {
                                    "Cancel"
                                }),
                            )
                            .clicked()
                        {
                            worker.cancel_active();
                            state.cancelling = true;
                        }
                    } else {
                        let use_bridge_focus =
                            state.mode == AppMode::SubjectFocus && state.bridge_ready();
                        let use_bridge_full = state.mode == AppMode::FullScene && gs_ok;
                        let can_gen = state.active_photo_path.is_some()
                            && state.stage != StageView::MaskEditor
                            && (use_bridge_focus || use_bridge_full || state.models_ready);
                        let cta_label = if use_bridge_full || use_bridge_focus {
                            "Generate (CUDA Bridge)"
                        } else {
                            "Generate Scene"
                        };
                        if accent_button(ui, pal, cta_label, can_gen, true).clicked() {
                            if use_bridge_focus {
                                if let Some(photo_path) = state.active_photo_path.clone() {
                                    let filename = photo_path
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .filter(|s| !s.is_empty())
                                        .map(str::to_string)
                                        .unwrap_or_else(|| state.active_photo_name.clone());
                                    state.error_banner = None;
                                    state.info_banner = None;
                                    state.scene_result = None;
                                    state.imported_spv1 = None;
                                    state.mask_editor = None;
                                    state.segment_result = None;
                                    state.show_no_subject_banner = false;
                                    state.viewing_photo_in_scene = false;
                                    state.busy_task = Some(ActiveTask::Segmenting);
                                    state.current_stage = Some("segment".to_string());
                                    state.stage_started_at = Some(Instant::now());
                                    state.progress_pct = Some(5);
                                    state.last_pipeline_mode = Some(AppMode::SubjectFocus);
                                    state.last_pipeline_was_bridge_full = false;
                                    state.stage_timings.clear();
                                    state.segment_elapsed_s = None;
                                    state.cancelling = false;
                                    state.status_message =
                                        "Segmenting subject (CUDA Bridge)…".to_string();
                                    worker.send(WorkerCommand::BridgeCreateLayeredJob {
                                        url: state.bridge_url.clone(),
                                        photo_path,
                                        filename,
                                    });
                                }
                            } else if use_bridge_full {
                                if let Some(photo_path) = state.active_photo_path.clone() {
                                    state.error_banner = None;
                                    state.info_banner = None;
                                    state.current_stage = None;
                                    state.video_progress = None;
                                    state.mask_editor = None;
                                    state.segment_result = None;
                                    state.show_no_subject_banner = false;
                                    state.viewing_photo_in_scene = false;
                                    state.segment_elapsed_s = None;
                                    state.busy_task = Some(ActiveTask::BridgeJob);
                                    state.progress_pct = Some(5);
                                    state.last_pipeline_mode = Some(AppMode::FullScene);
                                    state.last_pipeline_was_bridge_full = true;
                                    state.stage_started_at = Some(Instant::now());
                                    state.stage_timings.clear();
                                    state.cancelling = false;
                                    state.status_message =
                                        "Starting full-scene reconstruction (CUDA Bridge)…"
                                            .to_string();
                                    let cache_dir = worker.data_dir().join("bridge_cache");
                                    worker.send(WorkerCommand::BridgeCreateFullJob {
                                        url: state.bridge_url.clone(),
                                        photo_path,
                                        opts: BridgeJobOptions {
                                            mode: "full".to_string(),
                                            quality: state.full_quality.clone(),
                                            auto_objects: state.full_auto_objects && sam3d_ok,
                                            export_meshes: state.full_export_meshes && sam3d_ok,
                                            object_preset: state.full_object_preset.clone(),
                                            filename: state.active_photo_name.clone(),
                                        },
                                        cache_dir,
                                    });
                                }
                            } else if let Some(cmd) = state.generate_scene_command() {
                                worker.send(cmd);
                            }
                        }
                    }

                    // Exports section
                    if state.has_scene() || state.has_hybrid() {
                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(8.0);
                        dock_label(ui, pal, "Exports");
                        ui.add_space(4.0);
                        let stem = state
                            .active_photo_path
                            .as_ref()
                            .and_then(|p| p.file_stem())
                            .and_then(|s| s.to_str())
                            .unwrap_or("scene");

                        if let Some(scene) = state.scene_result.clone() {
                            if ui
                                .add_enabled(
                                    idle,
                                    Button::new("Download .splat")
                                        .min_size(Vec2::new(ui.available_width(), 26.0)),
                                )
                                .clicked()
                            {
                                if let Some(out) = rfd::FileDialog::new()
                                    .set_file_name(format!("{stem}.splat"))
                                    .add_filter("3D Splat", &["splat"])
                                    .save_file()
                                {
                                    state.busy_task = Some(ActiveTask::ExportingSplat);
                                    worker.send(WorkerCommand::ExportSplat {
                                        scene: Arc::new(scene.packed.clone()),
                                        out_path: out,
                                    });
                                }
                            }
                            if ui
                                .add_enabled(
                                    idle,
                                    Button::new("Download .ply")
                                        .min_size(Vec2::new(ui.available_width(), 26.0)),
                                )
                                .clicked()
                            {
                                if let Some(out) = rfd::FileDialog::new()
                                    .set_file_name(format!("{stem}.ply"))
                                    .add_filter("3DGS PLY", &["ply"])
                                    .save_file()
                                {
                                    state.busy_task = Some(ActiveTask::ExportingPly);
                                    worker.send(WorkerCommand::ExportPly {
                                        merged: Arc::new(scene.merged.clone()),
                                        width: scene.packed.width,
                                        height: scene.packed.height,
                                        focal: scene.packed.focal,
                                        out_path: out,
                                    });
                                }
                            }
                        }

                        if state.has_hybrid() && state.active_spv1().is_some() {
                            ui.add_space(4.0);
                        }
                        render_export_source_toggle(ui, pal, state, idle);

                        let uses_hybrid = resolve_export_uses_hybrid(state);
                        let can_export = idle
                            && if uses_hybrid {
                                state.has_hybrid()
                            } else {
                                state.active_spv1().is_some()
                            };
                        if ui
                            .add_enabled(
                                can_export,
                                Button::new(if uses_hybrid {
                                    "Export Hybrid MP4"
                                } else {
                                    "Export Loop MP4"
                                })
                                .min_size(Vec2::new(ui.available_width(), 26.0)),
                            )
                            .clicked()
                        {
                            dispatch_mp4_export(state, worker, "-loop.mp4");
                        }
                    }
                });
        });

    actions
}
