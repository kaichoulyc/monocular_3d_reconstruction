//! Restyled Optical Darkroom Model Setup & optional Python/CUDA Bridge configuration view.

use egui::{CornerRadius, Frame as EguiFrame, Margin, OpenUrl, RichText, Stroke};
use splat_models::ModelState;

use crate::state::{ActiveTask, AppState, StageView, WorkerCommand};
use crate::theme::{accent_button, dock_label, StudioPalette};
use crate::ui::telemetry_bar::fmt_duration;
use crate::worker::WorkerHandle;

pub fn render_model_setup(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.set_max_width(780.0);
        ui.heading(
            RichText::new("Model Setup & Runtime")
                .size(20.0)
                .color(pal.text),
        );
        ui.label(
            RichText::new(
                "Standalone mode runs BiRefNet, LaMa, and MoGe-2 locally via ONNX Runtime — zero Python or CUDA required.",
            )
            .size(12.0)
            .color(pal.muted),
        );
        ui.add_space(12.0);

        if state.has_unconfigured_urls && !state.models_ready {
            EguiFrame::new()
                .fill(pal.accent_soft)
                .stroke(Stroke::new(1.0, pal.accent_border))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "No download URLs configured in manifest.json. Import a local ONNX folder or configure config.json.",
                        )
                        .color(pal.text),
                    );
                });
            ui.add_space(8.0);
        }

        let ctx = ui.ctx().clone();
        EguiFrame::new()
            .fill(pal.elevated)
            .stroke(Stroke::new(1.0, pal.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                dock_label(ui, pal, "Local ONNX Weights");
                ui.add_space(6.0);
                egui::Grid::new("model_setup_grid_v2")
                    .num_columns(4)
                    .spacing([20.0, 10.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Model").strong());
                        ui.label(RichText::new("Size").strong());
                        ui.label(RichText::new("Status").strong());
                        ui.label(RichText::new("Manual Link").strong());
                        ui.end_row();

                        for (entry, st) in &state.model_statuses {
                            ui.label(RichText::new(&entry.filename).monospace());
                            ui.label(format_bytes(entry.bytes));
                            match st {
                                ModelState::Ready => {
                                    ui.label(RichText::new("Ready").color(pal.signal_ok));
                                }
                                ModelState::Missing => {
                                    ui.label(RichText::new("Missing").color(pal.signal_warn));
                                }
                                ModelState::Corrupted(msg) => {
                                    ui.label(RichText::new("Corrupted").color(pal.signal_err))
                                        .on_hover_text(msg);
                                }
                            }
                            let url = state
                                .download_urls
                                .iter()
                                .find(|(id, _)| *id == entry.id)
                                .map(|(_, u)| u.as_str())
                                .unwrap_or("");
                            if url.is_empty() {
                                ui.label(RichText::new("—").color(pal.muted));
                            } else if ui.button("Browser Download").clicked() {
                                ctx.open_url(OpenUrl::new_tab(url.to_string()));
                            }
                            ui.end_row();
                        }
                    });
            });

        if let Some(prog) = state.download_progress {
            ui.add_space(10.0);
            let frac = if prog.total_bytes > 0 {
                (prog.downloaded_bytes as f32 / prog.total_bytes as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ui.add(egui::ProgressBar::new(frac).show_percentage());
            let speed = state
                .download_speed_bps
                .map(|bps| format!("{:.1} MB/s", bps / (1024.0 * 1024.0)))
                .unwrap_or_else(|| "—".to_string());
            let eta = state
                .download_eta_s
                .map(|s| fmt_duration(s as f32))
                .unwrap_or_else(|| "—".to_string());
            ui.label(
                RichText::new(format!(
                    "{}: {} / {} · {} · ETA {}",
                    prog.model,
                    format_bytes(prog.downloaded_bytes),
                    format_bytes(prog.total_bytes),
                    speed,
                    eta
                ))
                .monospace()
                .size(11.5)
                .color(pal.muted),
            );
        }

        ui.add_space(10.0);
        let idle = state.busy_task.is_none();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    state.can_check_or_retry_download(),
                    egui::Button::new("Check / Retry Download"),
                )
                .clicked()
            {
                if let Some(cmd) = state.retry_model_check_command() {
                    worker.send(cmd);
                }
            }
            if ui
                .add_enabled(idle, egui::Button::new("Import Local Folder"))
                .clicked()
            {
                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                    state.busy_task = Some(ActiveTask::ImportingModels);
                    state.cancelling = false;
                    state.error_banner = None;
                    worker.send(WorkerCommand::ImportModelsFolder(folder));
                }
            }
            if state.busy_task == Some(ActiveTask::DownloadingModels) {
                let lbl = if state.cancelling {
                    "Cancelling…"
                } else {
                    "Cancel Download"
                };
                if ui
                    .add_enabled(!state.cancelling, egui::Button::new(lbl))
                    .clicked()
                {
                    worker.cancel_active();
                    state.cancelling = true;
                }
            }
            if state.can_run_pipeline()
                && accent_button(ui, pal, "Continue to Studio", true, false).clicked()
            {
                state.stage = if state.has_scene() {
                    StageView::Viewport3D
                } else if state.has_mask() {
                    StageView::MaskEditor
                } else {
                    StageView::Empty
                };
            }
        });

        ui.add_space(16.0);
        EguiFrame::new()
            .fill(pal.elevated)
            .stroke(Stroke::new(1.0, pal.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                dock_label(ui, pal, "Optional Local Python / CUDA Backend Bridge");
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Connect to a running `splat_studio` Python server to unlock SAM 3, Full Scene gs-refine, SAM 3D UV meshes, Scene Effects, and AI Water Flow.",
                    )
                    .size(11.5)
                    .color(pal.muted),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut state.bridge_enabled, "Enable bridge")
                        .changed()
                    {
                        worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
                    }
                    ui.label("URL:");
                    ui.add(
                        egui::TextEdit::singleline(&mut state.bridge_url)
                            .desired_width(240.0)
                            .hint_text("http://127.0.0.1:8765"),
                    );
                    if ui.button("Save & Test").clicked() {
                        worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
                        worker.send(WorkerCommand::ProbePythonBridge {
                            url: state.bridge_url.clone(),
                        });
                    }
                });
                ui.add_space(4.0);
                let (dot, txt) = if let Some(st) = &state.bridge_status {
                    if st.ready {
                        (
                            pal.signal_ok,
                            format!(
                                "Connected ({}) · gs-refine: {} · SAM 3D: {} · SAM 3: {}",
                                st.device.as_deref().unwrap_or("ready"),
                                yn(st.gs_refine_available),
                                yn(st.sam3d_available),
                                yn(st.sam3_available)
                            ),
                        )
                    } else {
                        (pal.signal_warn, "Server reachable but not ready".to_string())
                    }
                } else {
                    (
                        pal.muted,
                        "Standalone mode (local Python bridge not detected)".to_string(),
                    )
                };
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 3.5, dot);
                    ui.label(RichText::new(txt).size(11.0).color(pal.muted));
                });
            });

        ui.add_space(10.0);
        if let Some(dir) = &state.models_dir {
            ui.label(
                RichText::new(format!("Models folder: {}", dir.display()))
                    .monospace()
                    .size(10.5)
                    .color(pal.muted),
            );
        }
        if let Some(cfg) = &state.config_path {
            ui.label(
                RichText::new(format!("Config file: {}", cfg.display()))
                    .monospace()
                    .size(10.5)
                    .color(pal.muted),
            );
        }
    });
}

fn yn(v: bool) -> &'static str {
    if v {
        "yes"
    } else {
        "no"
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * MB;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if bytes >= 1024 {
        format!("{:.0} KB", b / 1024.0)
    } else {
        format!("{bytes} B")
    }
}
