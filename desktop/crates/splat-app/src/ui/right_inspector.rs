//! 300px collapsible Optical Darkroom RightInspector switching contextually on `ViewTab`.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use egui::{
    Align, Button, Color32, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke,
};
use image::{ExtendedColorType, ImageEncoder};
use splat_bridge::BridgeJobOptions;
use splat_core::{DefocusSettings, GrayImage, MAX_EDGE_FEATHER};
use splat_render::{CameraMode, HybridItemState, HybridShading, HybridViewMode, ObjectDisplayMode};

use crate::mask_canvas::{union_masks, MaskInteractionMode, MaskTool, MaskView, SamApplyAction};
use crate::state::{ActiveTask, AppMode, AppState, ViewTab, WorkerCommand};
use crate::theme::{
    accent_button, card_frame, dock_label, seg_track_frame, segmented_option, StudioPalette,
};
use crate::ui::effects_panel::render_effects_panel;
use crate::ui::point_cloud_panel::render_point_cloud_inspector;
use crate::ui::video_panel::render_video_panel;
use crate::worker::WorkerHandle;

pub struct InspectorActions {
    pub sync_hybrid_modes: bool,
    pub fly_to_item: Option<String>,
    pub load_splat_for_item: Option<String>,
}

fn normalized_item_label(item: &HybridItemState) -> String {
    let trimmed = item.label.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        "object".to_string()
    } else {
        trimmed
    }
}

/// Summarize normalized object class labels with counts sorted descending, then alphabetically.
pub fn summarize_object_classes(items: &[HybridItemState]) -> Vec<(String, usize)> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for item in items {
        *counts.entry(normalized_item_label(item)).or_insert(0) += 1;
    }
    let mut entries: Vec<(String, usize)> = counts.into_iter().collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    entries
}

/// Summary of a prompt-extracted or instanced prop group matching `hybridHelpers.js::summarizePromptGroups`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptGroupSummary {
    pub key: String,
    pub label: String,
    pub prompt_slug: String,
    pub total: usize,
    pub enabled_count: usize,
    pub cutout_count: usize,
    pub recon_mode: &'static str,
}

fn is_prompt_item(item: &HybridItemState) -> bool {
    item.prompt.as_deref().is_some_and(|s| !s.trim().is_empty())
        || item
            .prompt_slug
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        || item.is_instance
}

fn prompt_group_label(item: &HybridItemState) -> &str {
    item.prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let trimmed = item.label.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .unwrap_or("prop")
}

pub(crate) fn prompt_group_key(item: &HybridItemState) -> String {
    prompt_group_label(item).to_ascii_lowercase()
}

fn slugify_prompt(text: &str) -> String {
    let mut out = String::new();
    let mut prev_underscore = false;
    for ch in text.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "prop".to_string()
    } else {
        out
    }
}

/// Group prompt-extracted and instanced items alphabetically matching `hybridHelpers.js::summarizePromptGroups`.
pub fn summarize_prompt_groups(items: &[HybridItemState]) -> Vec<PromptGroupSummary> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut groups: HashMap<String, PromptGroupSummary> = HashMap::new();
    for item in items {
        if !is_prompt_item(item) {
            continue;
        }
        let label = prompt_group_label(item);
        let key = label.to_ascii_lowercase();
        let entry = groups.entry(key.clone()).or_insert_with(|| {
            let slug = item
                .prompt_slug
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| slugify_prompt(label));
            PromptGroupSummary {
                key,
                label: label.to_string(),
                prompt_slug: slug,
                total: 0,
                enabled_count: 0,
                cutout_count: 0,
                recon_mode: if item.is_instance {
                    "instanced"
                } else {
                    "unique"
                },
            }
        });
        entry.total += 1;
        if item.display != ObjectDisplayMode::Off {
            entry.enabled_count += 1;
        }
        if item.cutout_applied {
            entry.cutout_count += 1;
        }
    }
    let mut out: Vec<PromptGroupSummary> = groups.into_values().collect();
    out.sort_by(|a, b| {
        a.label
            .to_ascii_lowercase()
            .cmp(&b.label.to_ascii_lowercase())
            .then_with(|| a.label.cmp(&b.label))
    });
    out
}

/// Return `true` when `item` matches the outliner search query and class filter chip.
pub fn matches_outliner_filter(item: &HybridItemState, query: &str, class_filter: &str) -> bool {
    let label = normalized_item_label(item);
    let norm_class = class_filter.trim().to_ascii_lowercase();
    if !norm_class.is_empty() && norm_class != "all" && label != norm_class {
        return false;
    }
    let norm_query = query.trim().to_ascii_lowercase();
    norm_query.is_empty()
        || item.id.to_ascii_lowercase().contains(&norm_query)
        || label.contains(&norm_query)
        || item
            .prompt
            .as_deref()
            .is_some_and(|p| p.to_ascii_lowercase().contains(&norm_query))
}

pub(crate) fn outliner_badge(ui: &mut egui::Ui, text: &str, fill: Color32, fg: Color32) {
    EguiFrame::new()
        .fill(fill)
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(4, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(8.5).strong().color(fg));
        });
}

pub fn render_right_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    flow_brush_open: &mut bool,
) -> InspectorActions {
    let mut actions = InspectorActions {
        sync_hybrid_modes: false,
        fly_to_item: None,
        load_splat_for_item: None,
    };

    if !state.right_inspector_open || state.zen_mode {
        return actions;
    }

    egui::Panel::right("optical_right_inspector")
        .resizable(true)
        .default_size(300.0)
        .min_size(260.0)
        .max_size(380.0)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border))
                .inner_margin(Margin::same(10)),
        )
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| match state.view_tab {
                    ViewTab::Photo => render_photo_inspector(ui, pal, state, worker),
                    ViewTab::Mask => render_mask_inspector(ui, pal, state, worker),
                    ViewTab::Scene => render_scene_inspector(ui, pal, state, worker),
                    ViewTab::Hybrid => {
                        actions = render_hybrid_inspector(ui, pal, state, worker, flow_brush_open);
                    }
                    ViewTab::PointCloud => {
                        render_point_cloud_inspector(ui, pal, state, worker);
                    }
                });
        });

    actions
}

fn render_photo_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    dock_label(ui, pal, "Photo Inspector");
    ui.add_space(6.0);
    card_frame(pal, false).show(ui, |ui| {
        ui.label(
            RichText::new("Quick Workflow")
                .strong()
                .size(11.5)
                .color(pal.text),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "1. Pick a photo or drag & drop an image (or .ply/.splat/.spv1) onto the canvas.\n\
                 2. Choose Focus (layered subject + background) or Full Scene in the left dock.\n\
                 3. Click Generate Scene to reconstruct 3D Gaussians locally.",
            )
            .size(11.0)
            .color(pal.muted),
        );
    });

    ui.add_space(10.0);
    dock_label(ui, pal, "Optional Python / CUDA Bridge");
    ui.add_space(4.0);
    ui.label(
        RichText::new(
            "Connect to a local splat_studio server for SAM 3, Full Scene gs-refine, SAM 3D UV meshes, and Scene Effects.",
        )
        .size(10.5)
        .color(pal.muted),
    );
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.checkbox(&mut state.bridge_enabled, "Enabled").changed() {
            worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
        }
        if ui
            .add_enabled(
                state.bridge_enabled,
                egui::Checkbox::new(&mut state.bridge_auto_start, "Auto-start"),
            )
            .on_hover_text("Automatically launch local splat_studio backend on app start")
            .changed()
        {
            worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
        }
    });
    ui.add(
        egui::TextEdit::singleline(&mut state.bridge_url)
            .desired_width(ui.available_width())
            .hint_text("http://127.0.0.1:8765"),
    );
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.button("Probe Bridge").clicked() {
            worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
            worker.send(WorkerCommand::ProbePythonBridge {
                url: state.bridge_url.clone(),
            });
        }
        if ui
            .add_enabled(
                state.bridge_enabled && !state.bridge_ready() && !state.bridge_starting,
                Button::new("Start Backend"),
            )
            .on_hover_text("Start local Python/CUDA backend (uvicorn splat_studio.server:app)")
            .clicked()
        {
            worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
            worker.send(WorkerCommand::StartPythonBridge {
                url: state.bridge_url.clone(),
                explicit_dir: state.bridge_dir.as_deref().map(std::path::PathBuf::from),
            });
        }
    });
    if state.bridge_starting {
        ui.label(
            RichText::new("Starting local Python/CUDA backend…")
                .size(10.0)
                .color(pal.signal_warn),
        );
    } else if let Some(st) = &state.bridge_status {
        let col = if st.ready {
            pal.signal_ok
        } else {
            pal.signal_warn
        };
        ui.label(
            RichText::new(format!(
                "Ready: {} · gs-refine: {} · SAM 3D: {} · SAM 3: {}",
                st.ready, st.gs_refine_available, st.sam3d_available, st.sam3_available
            ))
            .size(10.0)
            .color(col),
        );
    } else {
        ui.label(
            RichText::new("Running standalone (ONNX Runtime + wgpu).")
                .size(10.0)
                .color(pal.muted),
        );
    }
}

fn encode_gray_png(mask: &GrayImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(Cursor::new(&mut out));
    enc.write_image(&mask.data, mask.width, mask.height, ExtendedColorType::L8)
        .map_err(|e| format!("mask PNG encode failed: {e}"))?;
    Ok(out)
}

fn render_mask_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    let idle = state.busy_task.is_none();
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
    let bridge_sam = bridge_ok
        && state
            .bridge_status
            .as_ref()
            .is_some_and(|s| s.sam3_available);
    let bridge_mask_active = bridge_ok && state.bridge_job_id.is_some();
    let can_sam_job = bridge_sam && state.bridge_job_id.is_some();

    let Some(editor) = state.mask_editor.as_mut() else {
        ui.label(RichText::new("No active mask.").color(pal.muted));
        return;
    };
    let mut refresh_no_subject = false;

    dock_label(ui, pal, "Preview View");
    ui.add_space(4.0);
    let mut view = editor.view();
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(3, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut view,
                MaskView::Overlay,
                "Overlay",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut view,
                MaskView::Cutout,
                "Cutout",
                true,
            );
            segmented_option(
                &mut cols[2],
                pal,
                &mut view,
                MaskView::Defocus,
                "Defocus",
                true,
            );
        });
    });
    if view != editor.view() {
        editor.set_view(view);
    }

    ui.add_space(8.0);
    dock_label(ui, pal, "Selection Mode");
    ui.add_space(4.0);
    let mut imode = editor.interaction_mode();
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut imode,
                MaskInteractionMode::Brush,
                "Brush",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut imode,
                MaskInteractionMode::Sam,
                "SAM 3",
                can_sam_job,
            )
            .on_disabled_hover_text("Requires local Python/CUDA bridge with SAM 3 job");
        });
    });
    if imode != editor.interaction_mode() {
        editor.set_interaction_mode(imode);
    }

    ui.add_space(6.0);
    if editor.interaction_mode() == MaskInteractionMode::Brush {
        let mut tool = editor.tool();
        seg_track_frame(pal).show(ui, |ui| {
            ui.columns(2, |cols| {
                segmented_option(
                    &mut cols[0],
                    pal,
                    &mut tool,
                    MaskTool::Add,
                    "Add Subject",
                    true,
                );
                segmented_option(&mut cols[1], pal, &mut tool, MaskTool::Erase, "Erase", true);
            });
        });
        if tool != editor.tool() {
            editor.set_tool(tool);
        }
        let mut size = editor.brush_size();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Brush").size(11.0).color(pal.muted));
            if ui
                .add(egui::Slider::new(&mut size, 1.0..=200.0).suffix(" px"))
                .changed()
            {
                editor.set_brush_size(size);
            }
        });
    } else {
        let mut lbl = editor.sam_click_label();
        seg_track_frame(pal).show(ui, |ui| {
            ui.columns(2, |cols| {
                segmented_option(&mut cols[0], pal, &mut lbl, 1, "Pick (+)", true);
                segmented_option(&mut cols[1], pal, &mut lbl, 0, "Trim (−)", true);
            });
        });
        editor.set_sam_click_label(lbl);
        ui.label(
            RichText::new(format!(
                "{} pins placed on image",
                editor.sam_points().len()
            ))
            .size(10.5)
            .color(pal.muted),
        );
        ui.horizontal(|ui| {
            if ui.small_button("Undo Pin").clicked()
                && editor.undo_sam_point()
                && !editor.sam_points().is_empty()
            {
                if let Some(job_id) = state.bridge_job_id.clone() {
                    let points: Vec<(f32, f32, i32)> = editor
                        .sam_points()
                        .iter()
                        .map(|sp| (sp.x, sp.y, sp.label))
                        .collect();
                    state.sam_busy = true;
                    worker.send(WorkerCommand::BridgeSamPoints {
                        url: state.bridge_url.clone(),
                        job_id,
                        points,
                    });
                }
            }
            if ui.small_button("Clear Pins").clicked() {
                editor.clear_sam();
                state.selected_instance_ids.clear();
                state.sam_instance_masks.clear();
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.sam_text)
                    .desired_width(175.0)
                    .hint_text("concept e.g. lantern"),
            );
            if ui
                .add_enabled(!state.sam_busy && can_sam_job, Button::new("Find").small())
                .clicked()
            {
                if let Some(job_id) = state.bridge_job_id.clone() {
                    state.sam_busy = true;
                    worker.send(WorkerCommand::BridgeSamText {
                        url: state.bridge_url.clone(),
                        job_id,
                        prompt: state.sam_text.clone(),
                    });
                }
            }
        });
        if !state.sam_instances.is_empty() {
            let mut toggle_idx: Option<usize> = None;
            let mut select_all = false;
            let mut select_none = false;
            ui.horizontal(|ui| {
                if ui.small_button("All").clicked() {
                    select_all = true;
                }
                if ui.small_button("None").clicked() {
                    select_none = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                for inst in &state.sam_instances {
                    let selected = state.selected_instance_ids.contains(&inst.index);
                    let mut btn =
                        Button::new(format!("#{} ({:.0}%)", inst.index + 1, inst.score * 100.0))
                            .small();
                    if selected {
                        btn = btn
                            .fill(pal.accent_soft)
                            .stroke(Stroke::new(1.0, pal.accent_border));
                    }
                    if ui.add(btn).clicked() {
                        toggle_idx = Some(inst.index);
                    }
                }
            });
            let mut needs_sync = false;
            if let Some(idx) = toggle_idx {
                if let Some(pos) = state.selected_instance_ids.iter().position(|&id| id == idx) {
                    state.selected_instance_ids.remove(pos);
                } else {
                    state.selected_instance_ids.push(idx);
                }
                needs_sync = true;
            } else if select_all {
                state.selected_instance_ids = state.sam_instances.iter().map(|i| i.index).collect();
                needs_sync = true;
            } else if select_none {
                state.selected_instance_ids.clear();
                editor.clear_sam();
            }
            if needs_sync {
                if state.selected_instance_ids.is_empty() {
                    editor.clear_sam_preview();
                } else {
                    let mut cached_masks = Vec::new();
                    let mut uncached = Vec::new();
                    for &id in &state.selected_instance_ids {
                        if let Some(mask) = state.sam_instance_masks.get(&id) {
                            cached_masks.push(mask);
                        } else {
                            uncached.push(id);
                        }
                    }
                    if !cached_masks.is_empty() {
                        let union = union_masks(&cached_masks, editor.width(), editor.height());
                        editor.set_sam_preview(union);
                    }
                    if !uncached.is_empty() {
                        if let Some(job_id) = state.bridge_job_id.clone() {
                            state.sam_pending_fetches += uncached.len();
                            state.sam_busy = true;
                            for idx in uncached {
                                worker.send(WorkerCommand::BridgeFetchSamInstance {
                                    url: state.bridge_url.clone(),
                                    job_id: job_id.clone(),
                                    index: idx,
                                });
                            }
                        }
                    }
                }
            }
        }

        if editor.has_sam_preview() {
            ui.add_space(4.0);
            let mut hovered: Option<SamApplyAction> = None;
            let mut clicked: Option<SamApplyAction> = None;
            ui.horizontal(|ui| {
                for (act, title) in [
                    (SamApplyAction::Add, "Add"),
                    (SamApplyAction::Remove, "Remove"),
                    (SamApplyAction::Replace, "Replace"),
                ] {
                    let r = ui.button(title);
                    if r.hovered() {
                        hovered = Some(act);
                    }
                    if r.clicked() {
                        clicked = Some(act);
                    }
                }
                if ui.small_button("Clear").clicked() {
                    editor.clear_sam();
                    state.selected_instance_ids.clear();
                }
            });
            editor.set_sam_hover_action(hovered);
            if let Some(act) = clicked {
                if editor.apply_sam_preview(act) {
                    state.sam_instances.clear();
                    state.selected_instance_ids.clear();
                    state.sam_instance_masks.clear();
                    refresh_no_subject = true;
                }
            }
        }
    }

    // Edge controls & BiRefNet refine
    ui.add_space(8.0);
    ui.separator();
    ui.add_space(6.0);
    dock_label(ui, pal, "Edge Refinement");
    ui.add_space(4.0);
    let mut grow = editor.edge_grow();
    let mut feather = editor.edge_feather();
    let mut inpaint = editor.inpaint_bg();
    ui.checkbox(&mut inpaint, "Inpaint background behind subject");
    editor.set_inpaint_bg(inpaint);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Grow").size(11.0).color(pal.muted));
        ui.add(egui::Slider::new(&mut grow, -10..=10).suffix(" px"));
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Softness").size(11.0).color(pal.muted));
        ui.add(egui::Slider::new(&mut feather, 0..=MAX_EDGE_FEATHER).suffix(" px"));
    });
    editor.set_edge_params(grow, feather);

    // Background Defocus (Standalone Rust!)
    ui.add_space(6.0);
    dock_label(ui, pal, "Background Defocus");
    ui.add_space(3.0);
    let mut defocus = editor.defocus_strength();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Strength").size(11.0).color(pal.muted));
        if ui
            .add(egui::Slider::new(&mut defocus, 0.0..=1.0).max_decimals(2))
            .changed()
        {
            editor.set_defocus_strength(defocus);
            if editor.view() != MaskView::Defocus && defocus > 0.01 {
                editor.set_view(MaskView::Defocus);
            }
        }
    });

    let export_focus_req = ui
        .add_enabled(
            idle && (bridge_mask_active || state.segment_result.is_some()),
            Button::new("Export Focus PNG").min_size(egui::vec2(ui.available_width(), 26.0)),
        )
        .clicked();
    let refine_req = ui
        .add_enabled(
            idle && (bridge_mask_active || (state.models_ready && state.segment_result.is_some())),
            Button::new(if state.biref_busy {
                "Refining Edges…"
            } else {
                "Refine Edges (BiRefNet)"
            })
            .min_size(egui::vec2(ui.available_width(), 26.0)),
        )
        .clicked();

    let undo_req = ui.horizontal(|ui| {
        let u = ui
            .add_enabled(idle && editor.can_undo(), Button::new("Undo"))
            .clicked();
        if ui
            .add_enabled(idle && editor.is_dirty(), Button::new("Reset Mask"))
            .clicked()
        {
            editor.reset();
            state.sam_instances.clear();
            state.selected_instance_ids.clear();
            state.sam_instance_masks.clear();
            refresh_no_subject = true;
        }
        u
    });

    if refresh_no_subject {
        state.update_no_subject_from_editor();
    }
    if undo_req.inner {
        state.undo_mask_edit();
    }
    if export_focus_req {
        if let Some(ed) = state.mask_editor.as_ref() {
            let mask = ed.export_mask();
            let settings =
                DefocusSettings::new(ed.defocus_strength(), ed.edge_grow(), ed.edge_feather());
            let stem = state
                .active_photo_path
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("photo");
            if bridge_mask_active {
                if let Some(job_id) = state.bridge_job_id.clone() {
                    if let Some(out) = rfd::FileDialog::new()
                        .set_file_name(format!("{stem}-focus.png"))
                        .add_filter("PNG Image", &["png"])
                        .save_file()
                    {
                        match encode_gray_png(&mask) {
                            Ok(mask_png) => {
                                state.busy_task = Some(ActiveTask::ExportingFocusPng);
                                worker.send(WorkerCommand::BridgeExportFocusPng {
                                    url: state.bridge_url.clone(),
                                    job_id,
                                    mask_png,
                                    settings,
                                    out_path: out,
                                });
                            }
                            Err(err) => state.error_banner = Some(err),
                        }
                    }
                }
            } else if let Some(seg) = state.segment_result.clone() {
                if let Some(out) = rfd::FileDialog::new()
                    .set_file_name(format!("{stem}-focus.png"))
                    .add_filter("PNG Image", &["png"])
                    .save_file()
                {
                    state.busy_task = Some(ActiveTask::ExportingFocusPng);
                    worker.send(WorkerCommand::ExportFocusPng {
                        source_rgb: Arc::new(seg.source_rgb.clone()),
                        mask,
                        settings,
                        out_path: out,
                    });
                }
            }
        }
    }
    if refine_req {
        if let Some(ed) = state.mask_editor.as_ref() {
            let mask = ed.export_mask();
            if bridge_mask_active {
                if let Some(job_id) = state.bridge_job_id.clone() {
                    match encode_gray_png(&mask) {
                        Ok(mask_png) => {
                            state.biref_busy = true;
                            state.busy_task = Some(ActiveTask::RefiningEdges);
                            worker.send(WorkerCommand::BridgeRefineBiRefNet {
                                url: state.bridge_url.clone(),
                                job_id,
                                mask_png,
                            });
                        }
                        Err(err) => state.error_banner = Some(err),
                    }
                }
            } else if let Some(seg) = state.segment_result.clone() {
                state.biref_busy = true;
                state.busy_task = Some(ActiveTask::RefiningEdges);
                worker.send(WorkerCommand::RefineBiRefNet {
                    source_rgb: Arc::new(seg.source_rgb.clone()),
                    current_mask: mask,
                    compute_device: state.compute_device,
                });
            }
        }
    }

    ui.add_space(10.0);
    if accent_button(
        ui,
        pal,
        "Reconstruct 3D",
        idle && (bridge_mask_active || (state.models_ready && state.segment_result.is_some())),
        true,
    )
    .clicked()
    {
        if bridge_mask_active {
            if let (Some(job_id), Some(ed)) =
                (state.bridge_job_id.clone(), state.mask_editor.as_ref())
            {
                let mask = ed.export_mask();
                let settings = ed.mask_settings();
                match encode_gray_png(&mask) {
                    Ok(mask_png) => {
                        state.mode = AppMode::SubjectFocus;
                        state.last_pipeline_mode = Some(AppMode::SubjectFocus);
                        state.last_pipeline_was_bridge_full = false;
                        state.error_banner = None;
                        state.info_banner = None;
                        state.busy_task = Some(ActiveTask::Reconstructing);
                        state.cancelling = false;
                        state.current_stage = Some(if settings.inpaint_bg {
                            "inpaint".to_string()
                        } else {
                            "predict_bg".to_string()
                        });
                        state.stage_started_at = Some(Instant::now());
                        state.progress_pct = Some(10);
                        state.status_message = if settings.inpaint_bg {
                            "Inpainting background (CUDA Bridge)…".to_string()
                        } else {
                            "Reconstructing background 3D (CUDA Bridge)…".to_string()
                        };
                        let cache_dir = worker.data_dir().join("bridge_cache");
                        let source_name = state.active_photo_name.clone();
                        worker.send(WorkerCommand::BridgeReconstructLayered {
                            url: state.bridge_url.clone(),
                            job_id,
                            mask_png,
                            settings,
                            cache_dir,
                            source_name,
                        });
                    }
                    Err(err) => state.error_banner = Some(err),
                }
            }
        } else if let Some(cmd) = state.reconstruct_layered_command() {
            worker.send(cmd);
        }
    }
    if !bridge_mask_active && !state.models_ready {
        ui.add_space(6.0);
        let note = if state.show_no_subject_banner && bridge_ok && gs_ok {
            "Server job is no longer active — return to Photo to run Generate again, or click Switch to Full Scene."
        } else if bridge_ok {
            "Server job is no longer active — return to Photo to run Generate again (or Export Focus PNG)."
        } else {
            "Server job is no longer active and bridge is disconnected — reconnect the bridge, download local ONNX models, or return to Photo."
        };
        ui.label(RichText::new(note).size(10.5).color(pal.signal_warn));
        ui.add_space(4.0);
        if ui
            .add_enabled(
                idle,
                Button::new("Back to Photo").min_size(egui::vec2(ui.available_width(), 26.0)),
            )
            .clicked()
        {
            state.switch_view_tab(ViewTab::Photo);
        }
    }
    if state.show_no_subject_banner {
        ui.add_space(4.0);
        if ui
            .add_enabled(
                idle && ((bridge_ok && gs_ok) || state.models_ready),
                Button::new("Switch to Full Scene"),
            )
            .clicked()
        {
            if bridge_mask_active && gs_ok {
                if let Some(job_id) = state.bridge_job_id.clone() {
                    state.error_banner = None;
                    state.info_banner = None;
                    state.busy_task = Some(ActiveTask::BridgeJob);
                    state.cancelling = false;
                    state.last_pipeline_mode = Some(AppMode::FullScene);
                    state.last_pipeline_was_bridge_full = true;
                    state.current_stage = None;
                    state.stage_started_at = Some(Instant::now());
                    state.progress_pct = Some(5);
                    state.status_message =
                        "Switching to Full Scene reconstruction (CUDA Bridge)…".to_string();
                    let cache_dir = worker.data_dir().join("bridge_cache");
                    worker.send(WorkerCommand::BridgeSwitchJobToFull {
                        url: state.bridge_url.clone(),
                        job_id,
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
            } else if bridge_ok && gs_ok {
                if let Some(photo_path) = state.active_photo_path.clone() {
                    state.error_banner = None;
                    state.info_banner = None;
                    state.busy_task = Some(ActiveTask::BridgeJob);
                    state.cancelling = false;
                    state.last_pipeline_mode = Some(AppMode::FullScene);
                    state.last_pipeline_was_bridge_full = true;
                    state.current_stage = None;
                    state.stage_started_at = Some(Instant::now());
                    state.progress_pct = Some(5);
                    state.status_message =
                        "Switching to Full Scene reconstruction (CUDA Bridge)…".to_string();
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
            } else if let Some(cmd) = state.switch_to_full_scene_command() {
                worker.send(cmd);
            }
        }
    }
}

fn render_scene_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    dock_label(ui, pal, "Camera Mode");
    ui.add_space(4.0);
    let mut cmode = state.camera_mode;
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut cmode,
                CameraMode::Framed,
                "Framed",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut cmode,
                CameraMode::Free3D,
                "Free 3D",
                true,
            );
        });
    });
    if cmode != state.camera_mode {
        crate::ui::viewport_stage::switch_splat_camera_mode(state, cmode);
    }

    // Scene Details KPI cards
    ui.add_space(10.0);
    dock_label(ui, pal, "Scene Details");
    ui.add_space(4.0);
    let spv = state.active_spv1();
    let count = spv.as_ref().map(|s| s.count).unwrap_or(0);
    let sh_deg = spv.as_ref().map(|s| s.sh_degree).unwrap_or(0);
    let total_s: f32 = state.stage_timings.iter().map(|t| t.seconds).sum();

    ui.columns(2, |cols| {
        kpi_card(&mut cols[0], pal, "SPLATS", &format!("{count}"));
        kpi_card(&mut cols[1], pal, "SH DEGREE", &format!("SH{sh_deg}"));
    });
    ui.add_space(4.0);
    ui.columns(2, |cols| {
        let pred = state
            .scene_result
            .as_ref()
            .map(|r| format!("{}", r.merged.means.len()))
            .unwrap_or_else(|| "—".to_string());
        kpi_card(&mut cols[0], pal, "PREDICTED", &pred);
        let t_lbl = if total_s > 0.01 {
            format!("{total_s:.1}s")
        } else {
            "—".to_string()
        };
        kpi_card(&mut cols[1], pal, "BUILD TIME", &t_lbl);
    });

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    render_video_panel(ui, pal, state, worker, false);
}

fn kpi_card(ui: &mut egui::Ui, pal: &StudioPalette, label: &str, value: &str) {
    EguiFrame::new()
        .fill(pal.elevated)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new(label).size(9.0).strong().color(pal.muted));
                ui.label(
                    RichText::new(value)
                        .monospace()
                        .size(13.0)
                        .strong()
                        .color(pal.text),
                );
            });
        });
}

fn render_hybrid_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    flow_brush_open: &mut bool,
) -> InspectorActions {
    let mut actions = InspectorActions {
        sync_hybrid_modes: false,
        fly_to_item: None,
        load_splat_for_item: None,
    };

    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut state.hybrid_ui.sub_tab_effects,
                false,
                "Objects",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut state.hybrid_ui.sub_tab_effects,
                true,
                "Effects & FX",
                true,
            );
        });
    });
    ui.add_space(8.0);

    if state.hybrid_ui.sub_tab_effects {
        render_effects_panel(ui, pal, state, worker, flow_brush_open);
        return actions;
    }

    // ─── Objects Outliner ───────────────────────────────────────────────────
    dock_label(ui, pal, "View Mode");
    ui.add_space(4.0);
    egui::Grid::new("hybrid_vm_grid")
        .num_columns(2)
        .spacing([4.0, 4.0])
        .show(ui, |ui| {
            for (i, (vm, lbl)) in [
                (HybridViewMode::Hybrid, "Hybrid"),
                (HybridViewMode::Meshes, "Meshes"),
                (HybridViewMode::Street, "Street"),
                (HybridViewMode::Fused, "Fused"),
            ]
            .into_iter()
            .enumerate()
            {
                let mut cur = state.hybrid_ui.view_mode;
                let enabled = vm != HybridViewMode::Fused || state.hybrid_ui.has_fused_ply;
                let resp = segmented_option(ui, pal, &mut cur, vm, lbl, enabled);
                if resp.clicked() {
                    state.hybrid_ui.view_mode = vm;
                    actions.sync_hybrid_modes = true;
                }
                if vm == HybridViewMode::Fused && !enabled {
                    resp.on_disabled_hover_text("No fused_ply in scene.json");
                }
                if i == 1 {
                    ui.end_row();
                }
            }
        });
    ui.add_space(6.0);
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                &mut state.hybrid_ui.shading,
                HybridShading::Unlit,
                "Unlit",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                &mut state.hybrid_ui.shading,
                HybridShading::Lit,
                "Lit PBR",
                true,
            );
        });
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut state.hybrid_ui.wireframe, "Wireframe");
        ui.label(RichText::new("Bright").size(10.5).color(pal.muted));
        ui.add(egui::Slider::new(
            &mut state.hybrid_ui.brightness,
            0.2..=2.5,
        ));
    });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        dock_label(
            ui,
            pal,
            &format!("Scene Outliner ({})", state.hybrid_ui.items.len()),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let has_non_instance = state.hybrid_ui.items.iter().any(|it| !it.is_instance);
            if has_non_instance
                && ui
                    .small_button("Reset len")
                    .on_hover_text("Reset all non-instanced object lengths to 1.00×")
                    .clicked()
            {
                for item in &mut state.hybrid_ui.items {
                    if !item.is_instance && (item.length_factor - 1.0).abs() > 1e-4 {
                        item.length_factor = 1.0;
                        actions.sync_hybrid_modes = true;
                    }
                }
            }
        });
    });
    ui.add(
        egui::TextEdit::singleline(&mut state.hybrid_ui.outliner_query)
            .desired_width(ui.available_width())
            .hint_text("Filter by id or class…"),
    );

    let classes = summarize_object_classes(&state.hybrid_ui.items);
    if !classes.is_empty() {
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            let mut draw_chip = |key: &str, text: String| {
                let active = state
                    .hybrid_ui
                    .class_filter
                    .trim()
                    .eq_ignore_ascii_case(key);
                let fill = if active { pal.accent_soft } else { pal.bg };
                let stroke = Stroke::new(
                    1.0,
                    if active {
                        pal.accent_border
                    } else {
                        pal.border
                    },
                );
                let fg = if active { pal.accent } else { pal.muted };
                if ui
                    .add(
                        Button::new(RichText::new(text).size(10.0).color(fg))
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(10))
                            .small(),
                    )
                    .clicked()
                {
                    state.hybrid_ui.class_filter = key.to_string();
                }
            };
            draw_chip("all", "All".to_string());
            for (label, count) in &classes {
                draw_chip(label, format!("{label} ({count})"));
            }
        });
    }

    // Batch visibility buttons
    ui.add_space(4.0);
    let mut batch_mode: Option<ObjectDisplayMode> = None;
    ui.horizontal(|ui| {
        if ui.small_button("All Mesh").clicked() {
            batch_mode = Some(ObjectDisplayMode::Mesh);
        }
        if ui.small_button("All Splat").clicked() {
            batch_mode = Some(ObjectDisplayMode::Splat);
        }
        if ui.small_button("All Off").clicked() {
            batch_mode = Some(ObjectDisplayMode::Off);
        }
    });

    let mut patch_updates: HashMap<String, String> = HashMap::new();
    if let Some(bm) = batch_mode {
        for item in &mut state.hybrid_ui.items {
            let allowed = match bm {
                ObjectDisplayMode::Mesh => item.has_mesh,
                ObjectDisplayMode::Splat => item.has_splat,
                ObjectDisplayMode::Off => true,
            };
            if allowed {
                item.display = bm;
                patch_updates.insert(item.id.clone(), bm.as_str().to_string());
            }
        }
        actions.sync_hybrid_modes = true;
    }

    ui.add_space(4.0);
    let query = state.hybrid_ui.outliner_query.clone();
    let class_filter = state.hybrid_ui.class_filter.clone();
    let mut visible_count = 0usize;
    for item in &mut state.hybrid_ui.items {
        if !matches_outliner_filter(item, &query, &class_filter) {
            continue;
        }
        visible_count += 1;
        let selected = state.hybrid_ui.selected_id.as_deref() == Some(item.id.as_str());
        card_frame(pal, selected).show(ui, |ui| {
            ui.horizontal(|ui| {
                let lbl_resp =
                    ui.selectable_label(selected, RichText::new(&item.label).strong().size(11.0));
                if lbl_resp.double_clicked() {
                    state.hybrid_ui.selected_id = Some(item.id.clone());
                    actions.fly_to_item = Some(item.id.clone());
                } else if lbl_resp.clicked() {
                    state.hybrid_ui.selected_id = Some(item.id.clone());
                }
                if item.is_instance {
                    outliner_badge(ui, "Inst", pal.bg, pal.muted);
                }
                if item.cutout_applied {
                    outliner_badge(ui, "Cut", pal.accent_soft, pal.accent);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("Focus")
                        .on_hover_text("Fly to object (F)")
                        .clicked()
                    {
                        state.hybrid_ui.selected_id = Some(item.id.clone());
                        actions.fly_to_item = Some(item.id.clone());
                    }
                    ui.label(
                        RichText::new(format!("{:.1}m", item.depth_m))
                            .monospace()
                            .size(9.5)
                            .color(pal.muted),
                    );
                });
            });
            ui.label(
                RichText::new(&item.id)
                    .monospace()
                    .size(9.5)
                    .color(pal.muted),
            );
            ui.horizontal(|ui| {
                for (m, lbl, avail) in [
                    (ObjectDisplayMode::Mesh, "M", item.has_mesh),
                    (ObjectDisplayMode::Splat, "S", item.has_splat),
                    (ObjectDisplayMode::Off, "H", true),
                ] {
                    if ui
                        .add_enabled(
                            avail,
                            Button::new(RichText::new(lbl).size(10.0).color(
                                if item.display == m {
                                    pal.accent
                                } else {
                                    pal.muted
                                },
                            ))
                            .small(),
                        )
                        .clicked()
                    {
                        state.hybrid_ui.selected_id = Some(item.id.clone());
                        item.display = m;
                        patch_updates.insert(item.id.clone(), m.as_str().to_string());
                        if m == ObjectDisplayMode::Splat {
                            actions.load_splat_for_item = Some(item.id.clone());
                        }
                        actions.sync_hybrid_modes = true;
                    }
                }
                if !item.is_instance {
                    ui.label(RichText::new("Len").size(9.5).color(pal.muted));
                    if ui
                        .add(
                            egui::Slider::new(&mut item.length_factor, 0.5..=2.5).show_value(false),
                        )
                        .changed()
                    {
                        actions.sync_hybrid_modes = true;
                    }
                    ui.label(
                        RichText::new(format!("{:.2}×", item.length_factor))
                            .monospace()
                            .size(9.5)
                            .color(pal.accent),
                    );
                    if (item.length_factor - 1.0).abs() > 0.005
                        && ui
                            .small_button("1×")
                            .on_hover_text("Reset object length to 1.00×")
                            .clicked()
                    {
                        item.length_factor = 1.0;
                        actions.sync_hybrid_modes = true;
                    }
                }
            });
        });
        ui.add_space(2.0);
    }

    if visible_count == 0 {
        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new("No matching objects.")
                    .size(11.0)
                    .color(pal.muted),
            );
        });
    }

    let bridge_ok = state.bridge_ready();
    let scene_ref = state.hybrid_ui.bridge_scene_ref.clone();
    let local_import_dir = state.hybrid_ui.local_autosave_dir.clone();
    let local_hybrid_dir = state
        .hybrid_ui
        .scene_json_path
        .as_ref()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let can_bridge_action = bridge_ok
        && state.busy_task.is_none()
        && (scene_ref.is_some() || local_import_dir.is_some());
    let has_prompt_items = state
        .hybrid_ui
        .items
        .iter()
        .any(|it| it.prompt.is_some() || it.prompt_slug.is_some() || it.is_instance);
    if has_prompt_items || state.hybrid_ui.street_has_backup {
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(4.0);
        if has_prompt_items
            && ui
                .add_enabled(
                    can_bridge_action,
                    Button::new("Cut out & Inpaint Active")
                        .min_size(egui::vec2(ui.available_width(), 24.0)),
                )
                .on_disabled_hover_text("Requires local Python/CUDA bridge")
                .clicked()
        {
            state.busy_task = Some(ActiveTask::BridgeJob);
            state.progress_pct = None;
            state.cancelling = false;
            worker.send(WorkerCommand::BridgeCutoutInpaint {
                url: state.bridge_url.clone(),
                scene_ref: scene_ref.clone(),
                local_import_dir: local_import_dir.clone(),
                local_hybrid_dir: local_hybrid_dir.clone(),
            });
        }
        if state.hybrid_ui.street_has_backup
            && ui
                .add_enabled(
                    can_bridge_action,
                    Button::new("Restore Street").min_size(egui::vec2(ui.available_width(), 24.0)),
                )
                .on_disabled_hover_text("Requires local Python/CUDA bridge")
                .clicked()
        {
            state.busy_task = Some(ActiveTask::BridgeJob);
            state.progress_pct = None;
            state.cancelling = false;
            worker.send(WorkerCommand::BridgeRestoreStreet {
                url: state.bridge_url.clone(),
                scene_ref: scene_ref.clone(),
                local_import_dir: local_import_dir.clone(),
                local_hybrid_dir: local_hybrid_dir.clone(),
            });
        }
    }

    if !patch_updates.is_empty() && bridge_ok {
        if let Some(sref) = &scene_ref {
            worker.send(WorkerCommand::BridgePatchPropsVisibility {
                url: state.bridge_url.clone(),
                scene_ref: sref.clone(),
                updates: patch_updates,
            });
        }
    }

    actions
}
