//! Path 2 Point Cloud transition studio right-inspector panel and shared helpers.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use egui::{Align, Button, Color32, CornerRadius, Layout, RichText, Stroke};
use splat_core::{PairingStrategy, CANONICAL_STAGE_DEPTH_M};
use splat_render::{
    builtin_point_cloud_presets, DecimateParams, FreeCameraState, LeakParams, ModifierSlot,
    MorphParams, MotionEnvelope, NoiseParams, PointCloudBlendMode, PointCloudModifierKind,
    PointCloudPreset, PreviewBudgetCap, StaggerMode, WindParams, MAX_MODIFIER_SLOTS,
    MAX_POINT_BUDGET, MIN_POINT_BUDGET,
};
use splat_video::{encoder_badge_label, evaluate_transition_camera_pose, VideoQuality};

use crate::state::{
    is_supported_image_path, AppState, PointCloudSlot, PointCloudUiState, SavedSceneOrigin,
    ViewTab, WorkerCommand, POINT_CLOUD_SLOT_A, POINT_CLOUD_SLOT_B,
};
use crate::theme::{
    card_frame, dock_label, seg_track_frame, segmented_option, status_pill, StudioPalette,
};
use crate::worker::WorkerHandle;

const AUTOSAVE_SOURCE_CANDIDATES: &[&str] = &[
    "source.jpg",
    "source.jpeg",
    "source.png",
    "source.webp",
    "source.img",
];

const PAIRING_STRATEGIES: &[(PairingStrategy, &str)] = &[
    (PairingStrategy::SpatialGrid, "Spatial Grid"),
    (PairingStrategy::DepthSorted, "Depth Sorted"),
    (PairingStrategy::LuminanceSorted, "Luminance Sorted"),
    (PairingStrategy::ColorCluster, "Color Cluster"),
    (PairingStrategy::Random, "Random"),
];

const STAGGER_MODES: &[(StaggerMode, &str)] = &[
    (StaggerMode::Uniform, "Uniform"),
    (StaggerMode::DepthNearToFar, "Depth Near → Far"),
    (StaggerMode::DepthFarToNear, "Depth Far → Near"),
    (StaggerMode::RadialOut, "Radial Out"),
    (StaggerMode::Luminance, "Luminance"),
    (StaggerMode::Noise, "Noise"),
];

/// Move modifier slot at `index` by `delta` positions if both endpoints are in bounds.
///
/// Returns `true` when the stack order changed.
pub fn reorder_modifier_slot(modifiers: &mut [ModifierSlot], index: usize, delta: isize) -> bool {
    if delta == 0 || index >= modifiers.len() {
        return false;
    }
    let Some(target) = index.checked_add_signed(delta) else {
        return false;
    };
    if target >= modifiers.len() {
        return false;
    }
    modifiers.swap(index, target);
    true
}

/// Append a modifier slot if the stack has fewer than [`MAX_MODIFIER_SLOTS`] entries.
pub fn add_modifier_slot(modifiers: &mut Vec<ModifierSlot>, kind: PointCloudModifierKind) -> bool {
    if modifiers.len() >= MAX_MODIFIER_SLOTS {
        return false;
    }
    modifiers.push(ModifierSlot {
        enabled: true,
        kind,
    });
    true
}

/// Pick the target slot for drag-and-drop in `ViewTab::PointCloud` (Slot A, or Slot B if A is occupied).
pub fn choose_point_cloud_drop_slot(pc: &PointCloudUiState) -> u8 {
    let slot_a_empty =
        pc.slot_a.source_path.is_none() && pc.slot_a.scene.is_none() && !pc.slot_a.loading;
    if slot_a_empty {
        POINT_CLOUD_SLOT_A
    } else {
        POINT_CLOUD_SLOT_B
    }
}

/// Locate a local autosave directory's saved source image, matching `splat_core::autosave`.
pub fn find_autosave_source_image(dir: &Path) -> Option<PathBuf> {
    AUTOSAVE_SOURCE_CANDIDATES
        .iter()
        .map(|name| dir.join(name))
        .find(|cand| cand.is_file())
}

/// Compute vertical FOV in degrees from image height and focal length in pixels.
pub fn vertical_fov_deg_from_focal(height: u32, focal_px: f32) -> f32 {
    if height == 0 || !focal_px.is_finite() || focal_px <= 0.0 {
        return 45.0;
    }
    (2.0 * (height as f32 * 0.5 / focal_px).atan())
        .to_degrees()
        .clamp(5.0, 140.0)
}

/// Return `(fov_a, fov_b)` derived from the active paired scene (or `(45.0, 45.0)` when empty).
pub fn paired_fovs(pc: &PointCloudUiState) -> (f32, f32) {
    let Some(pair) = pc.paired.as_deref() else {
        return (45.0, 45.0);
    };
    let fov_a = vertical_fov_deg_from_focal(pair.height_a, pair.focal_a);
    let fov_b = if pc.slot_b.scene.is_some() {
        vertical_fov_deg_from_focal(pair.height_b, pair.focal_b)
    } else {
        fov_a
    };
    (fov_a, fov_b)
}

/// Reset the Point Cloud viewport camera back to exact photo-matched Home for the current progress.
pub fn reset_point_cloud_camera_to_home(pc: &mut PointCloudUiState) {
    let (fov_a, fov_b) = paired_fovs(pc);
    let pose = evaluate_transition_camera_pose(pc.progress, fov_a, fov_b, pc.preset.camera_arc_deg);
    pc.camera = FreeCameraState {
        target: [0.0, 0.0, CANONICAL_STAGE_DEPTH_M],
        distance: CANONICAL_STAGE_DEPTH_M,
        yaw: 0.0,
        pitch: 0.0,
        fov_deg: pose.fov_deg,
    };
    pc.camera_override = false;
}

/// Clear Slot B to enter Single Scene Mode and re-pair Slot A with itself.
pub fn clear_point_cloud_slot_b(pc: &mut PointCloudUiState) {
    pc.slot_b = PointCloudSlot {
        label: "Scene B".to_string(),
        ..Default::default()
    };
    let _ = pc.recompute_paired_scenes();
}

/// Classification for files or folders dropped onto or picked for a Transition Studio slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionDropTarget {
    Scene,
    RawPhoto,
}

/// Classify a path as a 3DGS scene bundle/file, a raw photo, or unsupported.
pub fn classify_transition_drop_path(path: &Path) -> Option<TransitionDropTarget> {
    if path.is_dir() {
        return Some(TransitionDropTarget::Scene);
    }
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("scene.json"))
    {
        return Some(TransitionDropTarget::Scene);
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "spv1" | "ply" | "splat"))
    {
        return Some(TransitionDropTarget::Scene);
    }
    if is_supported_image_path(path) {
        return Some(TransitionDropTarget::RawPhoto);
    }
    None
}

/// Open a native file dialog accepting both 3DGS scene files and raw photos.
pub fn open_transition_slot_dialog() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter(
            "3DGS Scenes & Photos",
            &[
                "spv1", "ply", "splat", "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff",
            ],
        )
        .add_filter("3DGS Scenes", &["spv1", "ply", "splat"])
        .add_filter(
            "Photos",
            &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
        )
        .pick_file()
}

/// Assign a photo, saved scene folder, or 3DGS scene file to Slot A (`0`) or Slot B (`1`).
pub fn assign_point_cloud_slot(
    state: &mut AppState,
    worker: &mut WorkerHandle,
    slot_index: u8,
    path: PathBuf,
) {
    let fallback_lbl = if slot_index == POINT_CLOUD_SLOT_B {
        "Scene B"
    } else {
        "Scene A"
    };
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_lbl)
        .to_string();
    let target = classify_transition_drop_path(&path);
    let Some(slot) = state.point_cloud_ui.slot_mut(slot_index) else {
        return;
    };
    let Some(target) = target else {
        slot.loading = false;
        slot.progress_text = None;
        slot.error = Some(format!(
            "Unsupported file for {fallback_lbl}: {label}. Pick a .spv1/.ply/.splat scene, scene.json, saved scene folder, or photo."
        ));
        return;
    };
    slot.label = label.clone();
    slot.source_path = Some(path.clone());
    slot.loading = true;
    slot.progress_text = None;
    slot.error = None;
    state.switch_view_tab(ViewTab::PointCloud);
    match target {
        TransitionDropTarget::Scene => {
            state.status_message = format!("Loading 3DGS scene {label}…");
            worker.send(WorkerCommand::LoadTransitionSlotScene { slot_index, path });
        }
        TransitionDropTarget::RawPhoto => {
            state.status_message = format!("Reconstructing 3DGS for {label}…");
            worker.send(WorkerCommand::ReconstructTransitionSlotPhoto { slot_index, path });
        }
    }
}

/// Assign a server-saved autosave scene directly to Transition Studio Slot A (`0`) or Slot B (`1`).
pub fn assign_point_cloud_server_slot(
    state: &mut AppState,
    worker: &mut WorkerHandle,
    slot_index: u8,
    folder: String,
    display_name: String,
) {
    let url = state.bridge_url.trim().to_string();
    let Some(slot) = state.point_cloud_ui.slot_mut(slot_index) else {
        return;
    };
    if !state.bridge_enabled || url.is_empty() {
        slot.loading = false;
        slot.progress_text = None;
        slot.error = Some(
            "Local Python backend is disabled or unconfigured — enable it to load server scenes."
                .to_string(),
        );
        return;
    }
    let cache_dir = worker.data_dir().join("bridge_cache");
    slot.label = display_name.clone();
    slot.source_path = None;
    slot.loading = true;
    slot.progress_text = Some("Loading server scene…".to_string());
    slot.error = None;
    state.switch_view_tab(ViewTab::PointCloud);
    state.status_message = format!("Loading server 3DGS scene {display_name}…");
    worker.send(WorkerCommand::LoadTransitionSlotServerScene {
        slot_index,
        url,
        folder,
        cache_dir,
    });
}

fn format_point_budget(budget: usize) -> String {
    if budget >= 1_000_000 {
        format!("{:.1}M", budget as f32 / 1_000_000.0)
    } else {
        format!("{}k", budget / 1_000)
    }
}

fn pairing_label(strategy: PairingStrategy) -> &'static str {
    PAIRING_STRATEGIES
        .iter()
        .find(|(s, _)| *s == strategy)
        .map(|(_, l)| *l)
        .unwrap_or("Spatial Grid")
}

fn stagger_label(mode: StaggerMode) -> &'static str {
    STAGGER_MODES
        .iter()
        .find(|(m, _)| *m == mode)
        .map(|(_, l)| *l)
        .unwrap_or("Uniform")
}

fn is_builtin_preset_name(name: &str) -> bool {
    builtin_point_cloud_presets()
        .iter()
        .any(|p| p.name.eq_ignore_ascii_case(name.trim()))
}

fn unique_preset_copy_name(base: &str, existing: &[PointCloudPreset]) -> String {
    let stem = base.trim();
    let root = if stem.is_empty() { "Preset" } else { stem };
    let candidate = format!("{root} Copy");
    if !existing
        .iter()
        .any(|p| p.name.eq_ignore_ascii_case(&candidate))
    {
        return candidate;
    }
    for n in 2..1000 {
        let next = format!("{root} Copy {n}");
        if !existing.iter().any(|p| p.name.eq_ignore_ascii_case(&next)) {
            return next;
        }
    }
    format!("{root} Copy")
}

fn f32_rgb_to_srgb_u8(rgb: [f32; 3]) -> [u8; 3] {
    rgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8)
}

fn srgb_u8_to_f32_rgb(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|c| f32::from(c) / 255.0)
}

/// Return `(dot_color, label, tooltip)` for a slot's 3DGS source badge.
pub(crate) fn point_cloud_model_badge<'a>(
    pal: &StudioPalette,
    badge: Option<&'a str>,
    loading: bool,
) -> (Color32, &'a str, &'static str) {
    if loading {
        return (
            pal.signal_warn,
            "Loading…",
            "Loading or reconstructing 3D Gaussian Splat scene…",
        );
    }
    match badge {
        Some(lbl) => (
            pal.signal_ok,
            lbl,
            "3D Gaussian Splat scene normalized for transition morphing.",
        ),
        None => (
            pal.muted,
            "Empty",
            "Drop a photo or 3DGS scene onto the viewport or pick one below.",
        ),
    }
}

/// Render the Path 2 Point Cloud right-inspector stack.
pub fn render_point_cloud_inspector(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    dock_label(ui, pal, "Scene Inputs");
    ui.add_space(4.0);
    render_slot_card(ui, pal, state, worker, POINT_CLOUD_SLOT_A);
    ui.add_space(4.0);
    render_slot_card(ui, pal, state, worker, POINT_CLOUD_SLOT_B);

    if let Some(warn) = state.point_cloud_ui.aspect_mismatch_warning() {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(pal.elevated)
            .stroke(Stroke::new(1.0, pal.signal_warn))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(7))
            .show(ui, |ui| {
                ui.label(RichText::new(warn).size(10.0).color(pal.signal_warn));
            });
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    let mut needs_repair = render_preset_bar(ui, pal, &mut state.point_cloud_ui, worker);

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    needs_repair |= render_pairing_and_camera_card(ui, pal, &mut state.point_cloud_ui);

    if needs_repair {
        if let Err(err) = state.point_cloud_ui.recompute_paired_scenes() {
            state.status_message = format!("3DGS pairing failed: {err}");
        }
    }

    ui.add_space(8.0);
    render_point_style_card(ui, pal, &mut state.point_cloud_ui);

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    render_modifier_stack(ui, pal, &mut state.point_cloud_ui.preset);

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    render_export_quality_card(ui, pal, &mut state.point_cloud_ui);
}

fn render_export_quality_card(ui: &mut egui::Ui, pal: &StudioPalette, pc: &mut PointCloudUiState) {
    dock_label(ui, pal, "Export Video");
    ui.add_space(4.0);
    card_frame(pal, false).show(ui, |ui| {
        ui.label(RichText::new("Quality").size(11.0).color(pal.muted));
        seg_track_frame(pal).show(ui, |ui| {
            ui.columns(3, |cols| {
                segmented_option(
                    &mut cols[0],
                    pal,
                    &mut pc.video_quality,
                    VideoQuality::Standard,
                    VideoQuality::Standard.label(),
                    true,
                );
                segmented_option(
                    &mut cols[1],
                    pal,
                    &mut pc.video_quality,
                    VideoQuality::High,
                    VideoQuality::High.label(),
                    true,
                );
                segmented_option(
                    &mut cols[2],
                    pal,
                    &mut pc.video_quality,
                    VideoQuality::Master,
                    VideoQuality::Master.label(),
                    true,
                );
            });
        });
        ui.add_space(2.0);
        ui.label(
            RichText::new(encoder_badge_label(pc.video_quality))
                .monospace()
                .size(9.5)
                .color(pal.muted),
        );
    });
}

fn render_slot_card(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    slot_index: u8,
) {
    let is_b = slot_index == POINT_CLOUD_SLOT_B;
    let title = if is_b { "Scene B" } else { "Scene A" };
    let (label, has_content, badge, progress_text, loading, error) = {
        let slot = if is_b {
            &state.point_cloud_ui.slot_b
        } else {
            &state.point_cloud_ui.slot_a
        };
        (
            slot.label.clone(),
            slot.scene.is_some() || slot.source_path.is_some(),
            slot.source_kind_badge.clone(),
            slot.progress_text.clone(),
            slot.loading,
            slot.error.clone(),
        )
    };
    let (dot, badge_lbl, badge_tip) = point_cloud_model_badge(pal, badge.as_deref(), loading);
    let mut picked: Option<PathBuf> = None;
    let mut picked_server: Option<(String, String)> = None;
    let mut clear_b = false;
    let autosaves = &state.autosaves;

    card_frame(pal, false).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).strong().size(11.0).color(pal.text));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                status_pill(ui, pal, dot, badge_lbl, badge_tip);
            });
        });
        let subtitle = if has_content {
            label
        } else if is_b {
            "Optional — empty for Single Scene".to_string()
        } else {
            "Drop or pick a 3DGS scene or photo".to_string()
        };
        ui.label(RichText::new(subtitle).size(10.5).color(pal.muted));
        if loading {
            let status_txt = progress_text.as_deref().unwrap_or("Reconstructing 3DGS…");
            ui.label(RichText::new(status_txt).size(10.0).color(pal.signal_warn));
        }
        if let Some(err) = error {
            ui.label(RichText::new(err).size(10.0).color(pal.signal_err));
        }
        ui.add_space(4.0);
        ui.add_enabled_ui(!loading && !autosaves.is_empty(), |ui| {
            egui::ComboBox::from_id_salt(("pc_saved_scene_cb", slot_index))
                .selected_text("Saved Scene…")
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for entry in autosaves {
                        match &entry.origin {
                            SavedSceneOrigin::Local(dir) => {
                                if ui.selectable_label(false, &entry.name).clicked() {
                                    picked = Some(dir.clone());
                                }
                            }
                            SavedSceneOrigin::Server { folder } => {
                                if ui
                                    .selectable_label(false, format!("{} (Server)", entry.name))
                                    .clicked()
                                {
                                    picked_server = Some((folder.clone(), entry.name.clone()));
                                }
                            }
                        }
                    }
                });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let pick_lbl = if is_b { "Pick B" } else { "Pick A" };
            if ui
                .add_enabled(!loading, Button::new(pick_lbl).small())
                .on_hover_text("Open a .spv1 / .ply / .splat scene or raw photo")
                .clicked()
            {
                picked = open_transition_slot_dialog();
            }
            if is_b
                && ui
                    .add_enabled(has_content && !loading, Button::new("Clear B").small())
                    .on_hover_text("Clear Scene B for Single Scene Mode")
                    .clicked()
            {
                clear_b = true;
            }
        });
    });

    if let Some((folder, name)) = picked_server {
        assign_point_cloud_server_slot(state, worker, slot_index, folder, name);
    } else if let Some(path) = picked {
        assign_point_cloud_slot(state, worker, slot_index, path);
    } else if clear_b {
        clear_point_cloud_slot_b(&mut state.point_cloud_ui);
    }
}

fn render_preset_bar(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    pc: &mut PointCloudUiState,
    worker: &mut WorkerHandle,
) -> bool {
    let mut needs_repair = false;
    dock_label(ui, pal, "Preset");
    ui.add_space(4.0);

    let prev_pairing = pc.preset.pairing;
    let prev_budget = pc.preset.point_budget;
    let mut selected_preset: Option<PointCloudPreset> = None;
    egui::ComboBox::from_id_salt("pc_preset_selector_cb")
        .selected_text(&pc.preset.name)
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for cand in &pc.saved_presets {
                let active = cand.name.eq_ignore_ascii_case(&pc.preset.name);
                if ui.selectable_label(active, &cand.name).clicked() {
                    selected_preset = Some(cand.clone());
                }
            }
        });
    if let Some(chosen) = selected_preset {
        pc.preset = chosen;
        needs_repair = pc.preset.pairing != prev_pairing || pc.preset.point_budget != prev_budget;
    }

    ui.add_space(4.0);
    ui.add(
        egui::TextEdit::singleline(&mut pc.preset.name)
            .desired_width(ui.available_width())
            .hint_text("Preset name…"),
    );
    ui.add_space(4.0);
    let can_save = !pc.preset.name.trim().is_empty();
    let can_delete = can_save && !is_builtin_preset_name(&pc.preset.name);
    ui.horizontal(|ui| {
        if ui
            .add_enabled(can_save, Button::new("Save").small())
            .on_hover_text("Save preset JSON shared with Hybrid 3D bookends")
            .clicked()
        {
            worker.send(WorkerCommand::SavePointCloudPreset(pc.preset.clone()));
        }
        if ui
            .button("Duplicate")
            .on_hover_text("Duplicate active preset as a new custom preset")
            .clicked()
        {
            let mut copy = pc.preset.clone();
            copy.name = unique_preset_copy_name(&copy.name, &pc.saved_presets);
            pc.preset = copy.clone();
            worker.send(WorkerCommand::SavePointCloudPreset(copy));
        }
        if ui
            .add_enabled(can_delete, Button::new("Delete").small())
            .on_hover_text("Delete custom preset (built-ins cannot be deleted)")
            .clicked()
        {
            let target = pc.preset.name.trim().to_string();
            worker.send(WorkerCommand::DeletePointCloudPreset(target));
            let next = PointCloudPreset::default();
            needs_repair |= next.pairing != prev_pairing || next.point_budget != prev_budget;
            pc.preset = next;
        }
    });
    needs_repair
}

fn render_pairing_and_camera_card(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    pc: &mut PointCloudUiState,
) -> bool {
    let mut needs_repair = false;
    dock_label(ui, pal, "Pairing & Camera");
    ui.add_space(4.0);
    card_frame(pal, false).show(ui, |ui| {
        let prev_pairing = pc.preset.pairing;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Pairing").size(11.0).color(pal.muted));
            egui::ComboBox::from_id_salt("pc_pairing_cb")
                .selected_text(pairing_label(pc.preset.pairing))
                .width(150.0)
                .show_ui(ui, |ui| {
                    for &(strategy, lbl) in PAIRING_STRATEGIES {
                        if ui
                            .selectable_label(pc.preset.pairing == strategy, lbl)
                            .clicked()
                        {
                            pc.preset.pairing = strategy;
                        }
                    }
                });
        });
        if pc.preset.pairing != prev_pairing {
            needs_repair = true;
        }

        let mut budget_k = (pc.preset.point_budget / 1_000) as u32;
        let min_k = (MIN_POINT_BUDGET / 1_000) as u32;
        let max_k = (MAX_POINT_BUDGET / 1_000) as u32;
        let mut budget_resp = None;
        ui.horizontal(|ui| {
            ui.label(RichText::new("Splat Budget").size(11.0).color(pal.muted));
            budget_resp = Some(
                ui.add(
                    egui::Slider::new(&mut budget_k, min_k..=max_k)
                        .step_by(50.0)
                        .custom_formatter(|v, _| format_point_budget((v.round() as usize) * 1_000)),
                ),
            );
        });
        if let Some(resp) = budget_resp {
            let next_budget =
                ((budget_k as usize) * 1_000).clamp(MIN_POINT_BUDGET, MAX_POINT_BUDGET);
            let pointer_down = ui.input(|i| i.pointer.any_down());
            if resp.changed() {
                pc.preset.point_budget = next_budget;
                if !pointer_down {
                    needs_repair = true;
                }
            }
            if resp.drag_stopped() {
                needs_repair = true;
            }
        }

        ui.horizontal(|ui| {
            ui.label(RichText::new("Camera Arc").size(11.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut pc.preset.camera_arc_deg, 0.0..=25.0)
                    .suffix("°")
                    .max_decimals(1),
            );
        });
    });
    needs_repair
}

fn render_point_style_card(ui: &mut egui::Ui, pal: &StudioPalette, pc: &mut PointCloudUiState) {
    let preset = &mut pc.preset;
    dock_label(ui, pal, "Splat Style");
    ui.add_space(4.0);
    card_frame(pal, false).show(ui, |ui| {
        ui.label(RichText::new("Preview Quality").size(11.0).color(pal.muted));
        seg_track_frame(pal).show(ui, |ui| {
            ui.columns(3, |cols| {
                segmented_option(
                    &mut cols[0],
                    pal,
                    &mut pc.preview_cap,
                    PreviewBudgetCap::Fast500k,
                    PreviewBudgetCap::Fast500k.label(),
                    true,
                );
                segmented_option(
                    &mut cols[1],
                    pal,
                    &mut pc.preview_cap,
                    PreviewBudgetCap::Balanced1M,
                    PreviewBudgetCap::Balanced1M.label(),
                    true,
                );
                segmented_option(
                    &mut cols[2],
                    pal,
                    &mut pc.preview_cap,
                    PreviewBudgetCap::Full,
                    PreviewBudgetCap::Full.label(),
                    true,
                );
            });
        });
        ui.add_space(4.0);
        seg_track_frame(pal).show(ui, |ui| {
            ui.columns(2, |cols| {
                segmented_option(
                    &mut cols[0],
                    pal,
                    &mut preset.style.blend_mode,
                    PointCloudBlendMode::SoftSolid,
                    "Soft Solid",
                    true,
                );
                segmented_option(
                    &mut cols[1],
                    pal,
                    &mut preset.style.blend_mode,
                    PointCloudBlendMode::AdditiveGlow,
                    "Additive Glow",
                    true,
                );
            });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bokeh Blend").size(11.0).color(pal.muted))
                .on_hover_text(
                    "0.0 keeps crisp 3DGS ellipses during motion; 1.0 morphs fully into glowing bokeh/ember discs",
                );
            ui.add(egui::Slider::new(&mut preset.style.bokeh_blend, 0.0..=1.0).max_decimals(2))
                .on_hover_text(
                    "0.0 keeps crisp 3DGS ellipses during motion; 1.0 morphs fully into glowing bokeh/ember discs",
                );
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Size (Radius)").size(11.0).color(pal.muted))
                .on_hover_text("Dot radius (half-extent) in px at 1080p reference height");
            ui.add(
                egui::Slider::new(&mut preset.style.size_px, 0.5..=12.0)
                    .suffix(" px")
                    .max_decimals(1),
            )
            .on_hover_text("Dot radius (half-extent) in px at 1080p reference height");
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Motion Size").size(11.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut preset.style.motion_size_scale, 0.5..=3.0)
                    .suffix("×")
                    .max_decimals(2),
            );
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Softness").size(11.0).color(pal.muted));
            ui.add(egui::Slider::new(&mut preset.style.softness, 0.0..=1.0).max_decimals(2));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Bokeh Near").size(11.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut preset.style.bokeh_near_boost, 0.0..=2.0).max_decimals(2),
            );
        });
        if preset.style.blend_mode == PointCloudBlendMode::AdditiveGlow {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Glow Boost").size(11.0).color(pal.muted));
                ui.add(egui::Slider::new(&mut preset.style.glow_boost, 0.2..=3.0).max_decimals(2));
            });
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Background").size(11.0).color(pal.muted));
            let mut rgb = f32_rgb_to_srgb_u8(preset.style.bg_rgb);
            if ui.color_edit_button_srgb(&mut rgb).changed() {
                preset.style.bg_rgb = srgb_u8_to_f32_rgb(rgb);
            }
        });
    });
}

fn render_modifier_stack(ui: &mut egui::Ui, pal: &StudioPalette, preset: &mut PointCloudPreset) {
    ui.horizontal(|ui| {
        dock_label(
            ui,
            pal,
            &format!(
                "Modifiers ({}/{MAX_MODIFIER_SLOTS})",
                preset.modifiers.len()
            ),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let can_add = preset.modifiers.len() < MAX_MODIFIER_SLOTS;
            let mut add_kind: Option<PointCloudModifierKind> = None;
            ui.add_enabled_ui(can_add, |ui| {
                egui::ComboBox::from_id_salt("pc_add_mod_cb")
                    .selected_text("+ Add")
                    .width(74.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(false, "Morph").clicked() {
                            add_kind = Some(PointCloudModifierKind::Morph(MorphParams::default()));
                        }
                        if ui.selectable_label(false, "Leak").clicked() {
                            add_kind = Some(PointCloudModifierKind::Leak(LeakParams::default()));
                        }
                        if ui.selectable_label(false, "Noise").clicked() {
                            add_kind = Some(PointCloudModifierKind::Noise(NoiseParams::default()));
                        }
                        if ui.selectable_label(false, "Wind").clicked() {
                            add_kind = Some(PointCloudModifierKind::Wind(WindParams::default()));
                        }
                        if ui.selectable_label(false, "Decimate").clicked() {
                            add_kind =
                                Some(PointCloudModifierKind::Decimate(DecimateParams::default()));
                        }
                    });
            });
            if let Some(kind) = add_kind {
                add_modifier_slot(&mut preset.modifiers, kind);
            }
        });
    });
    ui.add_space(4.0);

    let len = preset.modifiers.len();
    let mut move_req: Option<(usize, isize)> = None;
    let mut delete_idx: Option<usize> = None;

    for (idx, slot) in preset.modifiers.iter_mut().enumerate() {
        let title = format!("#{} {}", idx + 1, slot.kind.label());
        card_frame(pal, slot.enabled).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut slot.enabled, RichText::new(title).strong().size(11.0));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .small_button("×")
                        .on_hover_text("Remove modifier")
                        .clicked()
                    {
                        delete_idx = Some(idx);
                    }
                    if ui
                        .add_enabled(idx + 1 < len, Button::new("↓").small())
                        .on_hover_text("Move modifier down")
                        .clicked()
                    {
                        move_req = Some((idx, 1));
                    }
                    if ui
                        .add_enabled(idx > 0, Button::new("↑").small())
                        .on_hover_text("Move modifier up")
                        .clicked()
                    {
                        move_req = Some((idx, -1));
                    }
                });
            });
            if slot.enabled {
                ui.add_space(2.0);
                render_modifier_body(ui, pal, idx, &mut slot.kind);
            }
        });
        ui.add_space(3.0);
    }

    if let Some(idx) = delete_idx {
        preset.modifiers.remove(idx);
    } else if let Some((idx, delta)) = move_req {
        reorder_modifier_slot(&mut preset.modifiers, idx, delta);
    }
}

fn render_envelope_toggle(ui: &mut egui::Ui, pal: &StudioPalette, envelope: &mut MotionEnvelope) {
    seg_track_frame(pal).show(ui, |ui| {
        ui.columns(2, |cols| {
            segmented_option(
                &mut cols[0],
                pal,
                envelope,
                MotionEnvelope::MidTransitionBell,
                "Mid-Bell",
                true,
            );
            segmented_option(
                &mut cols[1],
                pal,
                envelope,
                MotionEnvelope::Always,
                "Always",
                true,
            );
        });
    });
}

fn render_dir_cv_row(ui: &mut egui::Ui, pal: &StudioPalette, dir: &mut [f32; 3]) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Dir").size(10.5).color(pal.muted));
        for (axis, val) in ["X", "Y", "Z"].into_iter().zip(dir.iter_mut()) {
            ui.label(RichText::new(axis).size(9.5).color(pal.muted));
            ui.add(egui::DragValue::new(val).speed(0.02).range(-1.0..=1.0));
        }
    });
}

fn render_modifier_body(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    idx: usize,
    kind: &mut PointCloudModifierKind,
) {
    match kind {
        PointCloudModifierKind::Morph(p) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Stagger").size(10.5).color(pal.muted));
                egui::ComboBox::from_id_salt(("pc_morph_stagger", idx))
                    .selected_text(stagger_label(p.stagger_mode))
                    .width(136.0)
                    .show_ui(ui, |ui| {
                        for &(mode, lbl) in STAGGER_MODES {
                            if ui.selectable_label(p.stagger_mode == mode, lbl).clicked() {
                                p.stagger_mode = mode;
                            }
                        }
                    });
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Spread").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.stagger_amount, 0.0..=0.7).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Z Arc").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.z_arc, -2.0..=2.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Swirl").size(10.5).color(pal.muted));
                ui.add(
                    egui::Slider::new(&mut p.swirl_rad, -PI..=PI)
                        .suffix(" rad")
                        .max_decimals(2),
                );
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Mid Desat").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.mid_desaturation, 0.0..=1.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Mid Bright").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.mid_brightness, 0.2..=2.5).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Color Ret").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.color_return_start, 0.05..=0.99).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Mid Tint").size(10.5).color(pal.muted));
                let mut rgb = f32_rgb_to_srgb_u8(p.mid_tint_rgb);
                if ui.color_edit_button_srgb(&mut rgb).changed() {
                    p.mid_tint_rgb = srgb_u8_to_f32_rgb(rgb);
                }
            });
        }
        PointCloudModifierKind::Leak(p) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Fraction").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.fraction, 0.0..=1.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Edge Bias").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.edge_bias, 0.0..=1.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Distance").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.distance, 0.0..=4.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Speed").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.speed, 0.0..=3.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Curl").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.curl_strength, 0.0..=2.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Fade Out").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.fade_out, 0.0..=1.0).max_decimals(2));
            });
            render_dir_cv_row(ui, pal, &mut p.direction_cv);
            ui.checkbox(&mut p.endpoint_lock, "Lock at endpoints (A / B)");
        }
        PointCloudModifierKind::Noise(p) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Amplitude").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.amplitude, 0.0..=1.5).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Frequency").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.frequency, 0.05..=4.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Speed").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.speed, 0.0..=3.0).max_decimals(2));
            });
            render_envelope_toggle(ui, pal, &mut p.motion_envelope);
        }
        PointCloudModifierKind::Wind(p) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Strength").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.strength, 0.0..=3.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Turbulence").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.turbulence, 0.0..=2.0).max_decimals(2));
            });
            render_dir_cv_row(ui, pal, &mut p.direction_cv);
            render_envelope_toggle(ui, pal, &mut p.motion_envelope);
        }
        PointCloudModifierKind::Decimate(p) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Density").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.density, 0.05..=1.0).max_decimals(2));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Edge Keep").size(10.5).color(pal.muted));
                ui.add(egui::Slider::new(&mut p.edge_preserve, 0.0..=1.0).max_decimals(2));
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::video_panel::{set_bookend_intro_mode, set_bookend_outro_mode};
    use splat_render::{IntroTransitionMode, OutroTransitionMode, OverlayTransitionData};

    fn sample_modifiers() -> Vec<ModifierSlot> {
        vec![
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Morph(MorphParams::default()),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Noise(NoiseParams::default()),
            },
            ModifierSlot {
                enabled: false,
                kind: PointCloudModifierKind::Leak(LeakParams::default()),
            },
            ModifierSlot {
                enabled: true,
                kind: PointCloudModifierKind::Decimate(DecimateParams::default()),
            },
        ]
    }

    #[test]
    fn test_reorder_modifier_slot_moves_up_and_down_safely() {
        let mut mods = sample_modifiers();

        // Moving index 0 up or last index down or out-of-bounds must be safe no-ops.
        assert!(!reorder_modifier_slot(&mut mods, 0, -1));
        let last = mods.len() - 1;
        assert!(!reorder_modifier_slot(&mut mods, last, 1));
        assert!(!reorder_modifier_slot(&mut mods, 99, -1));
        assert!(!reorder_modifier_slot(&mut mods, 1, 0));
        assert!(!reorder_modifier_slot(&mut mods, 1, isize::MAX));
        assert!(!reorder_modifier_slot(&mut mods, 1, isize::MIN));

        // Move Noise (1) up past Morph (0).
        assert!(reorder_modifier_slot(&mut mods, 1, -1));
        assert_eq!(mods[0].kind.label(), "Noise");
        assert_eq!(mods[1].kind.label(), "Morph");

        // Move Morph (1) down past Leak (2).
        assert!(reorder_modifier_slot(&mut mods, 1, 1));
        assert_eq!(mods[1].kind.label(), "Leak");
        assert_eq!(mods[2].kind.label(), "Morph");
        assert!(!mods[1].enabled);
    }

    #[test]
    fn test_bookend_intro_outro_mode_syncs_legacy_enabled_flags() {
        let mut ov = OverlayTransitionData::default();

        set_bookend_intro_mode(&mut ov, IntroTransitionMode::Photo);
        assert_eq!(ov.intro_mode, Some(IntroTransitionMode::Photo));
        assert_eq!(ov.effective_intro_mode(), IntroTransitionMode::Photo);
        assert!(ov.enabled);

        set_bookend_intro_mode(&mut ov, IntroTransitionMode::PointCloud);
        assert_eq!(ov.intro_mode, Some(IntroTransitionMode::PointCloud));
        assert_eq!(ov.effective_intro_mode(), IntroTransitionMode::PointCloud);
        assert!(!ov.enabled);

        set_bookend_intro_mode(&mut ov, IntroTransitionMode::PhotoToPointCloud);
        assert_eq!(ov.intro_mode, Some(IntroTransitionMode::PhotoToPointCloud));
        assert_eq!(
            ov.effective_intro_mode(),
            IntroTransitionMode::PhotoToPointCloud
        );
        assert!(ov.enabled);

        set_bookend_intro_mode(&mut ov, IntroTransitionMode::None);
        assert_eq!(ov.intro_mode, Some(IntroTransitionMode::None));
        assert_eq!(ov.effective_intro_mode(), IntroTransitionMode::None);
        assert!(!ov.enabled);

        set_bookend_outro_mode(&mut ov, OutroTransitionMode::Photo);
        assert_eq!(ov.outro_mode, Some(OutroTransitionMode::Photo));
        assert_eq!(ov.effective_outro_mode(), OutroTransitionMode::Photo);
        assert!(ov.outro_enabled);

        set_bookend_outro_mode(&mut ov, OutroTransitionMode::PointCloud);
        assert_eq!(ov.outro_mode, Some(OutroTransitionMode::PointCloud));
        assert_eq!(ov.effective_outro_mode(), OutroTransitionMode::PointCloud);
        assert!(!ov.outro_enabled);

        set_bookend_outro_mode(&mut ov, OutroTransitionMode::None);
        assert_eq!(ov.outro_mode, Some(OutroTransitionMode::None));
        assert_eq!(ov.effective_outro_mode(), OutroTransitionMode::None);
        assert!(!ov.outro_enabled);
    }

    #[test]
    fn test_classify_transition_drop_path_routes_scenes_vs_raw_photos() {
        let tmp = std::env::temp_dir().join(format!(
            "splat_app_drop_classify_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp autosave dir");

        assert_eq!(
            classify_transition_drop_path(Path::new("scene.spv1")),
            Some(TransitionDropTarget::Scene)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("export.PLY")),
            Some(TransitionDropTarget::Scene)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("cloud.splat")),
            Some(TransitionDropTarget::Scene)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("hybrid/scene.json")),
            Some(TransitionDropTarget::Scene)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("hybrid/SCENE.JSON")),
            Some(TransitionDropTarget::Scene)
        );
        assert_eq!(
            classify_transition_drop_path(&tmp),
            Some(TransitionDropTarget::Scene)
        );

        assert_eq!(
            classify_transition_drop_path(Path::new("photo.jpg")),
            Some(TransitionDropTarget::RawPhoto)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("frame.PNG")),
            Some(TransitionDropTarget::RawPhoto)
        );
        assert_eq!(
            classify_transition_drop_path(Path::new("shot.webp")),
            Some(TransitionDropTarget::RawPhoto)
        );

        // Non-scene JSON (e.g., effects.json) and unsupported files must not route to either.
        assert_eq!(
            classify_transition_drop_path(Path::new("hybrid/effects.json")),
            None
        );
        assert_eq!(classify_transition_drop_path(Path::new("notes.txt")), None);
        assert_eq!(classify_transition_drop_path(Path::new("clip.mp4")), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
