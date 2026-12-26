//! 44px Optical Darkroom TopBar matching `frontend/src/components/studio/TopBar.jsx`.

use egui::{
    Align, Button, Color32, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke,
    Vec2,
};
use splat_models::{AccentPreset, ThemeMode};

use crate::state::{AppState, StageView, ViewTab, WorkerCommand};
use crate::theme::{
    accent_colors, accent_label, dock_label, seg_track_frame, segmented_option, status_pill,
    StudioPalette,
};
use crate::ui::device_badge_copy;
use crate::worker::WorkerHandle;

pub fn render_top_bar(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
) {
    egui::Panel::top("optical_top_bar")
        .exact_size(44.0)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border))
                .inner_margin(Margin::symmetric(10, 6)),
        )
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                // Left: Dock toggle, Brand mark, active source pill
                if icon_toggle(
                    ui,
                    pal,
                    "◧",
                    state.left_dock_open && !state.zen_mode,
                    "Toggle sources dock ([)",
                )
                .clicked()
                {
                    state.left_dock_open = !state.left_dock_open;
                    worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
                }

                let (mark_rect, _) = ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
                ui.painter().rect_filled(mark_rect, 6.0, pal.accent_soft);
                ui.painter().rect_stroke(
                    mark_rect,
                    6.0,
                    Stroke::new(1.0, pal.accent_border),
                    egui::StrokeKind::Inside,
                );
                ui.painter().circle_stroke(
                    mark_rect.center(),
                    5.5,
                    Stroke::new(1.5, pal.accent),
                );
                ui.painter().circle_filled(mark_rect.center(), 2.0, pal.accent);

                ui.label(
                    RichText::new("Splat Studio")
                        .strong()
                        .size(13.5)
                        .color(pal.text),
                );

                if !state.active_photo_name.is_empty() && state.active_photo_name != "No photo selected" {
                    EguiFrame::new()
                        .fill(pal.bg)
                        .stroke(Stroke::new(1.0, pal.border))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(Margin::symmetric(7, 2))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(&state.active_photo_name)
                                    .size(11.0)
                                    .color(pal.muted),
                            );
                        });
                }

                ui.add_space(16.0);
                // Center: Unified 1–5 View Mode Switcher
                let mut cur_tab = state.view_tab;
                let has_photo = state.has_photo();
                let has_mask = state.has_mask();
                let has_scene = state.has_scene();
                let has_hybrid = state.has_hybrid();
                seg_track_frame(pal).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        segmented_option(ui, pal, &mut cur_tab, ViewTab::Photo, "Photo", has_photo)
                            .on_hover_text("Photo (1)");
                        segmented_option(ui, pal, &mut cur_tab, ViewTab::Mask, "Mask", has_mask)
                            .on_hover_text("Mask Editor (2)");
                        segmented_option(
                            ui,
                            pal,
                            &mut cur_tab,
                            ViewTab::Scene,
                            "3D Splat",
                            has_scene,
                        )
                        .on_hover_text("3D Splat Viewer (3)");
                        segmented_option(
                            ui,
                            pal,
                            &mut cur_tab,
                            ViewTab::Hybrid,
                            "Hybrid 3D",
                            has_hybrid,
                        )
                        .on_hover_text("Hybrid 3D Review (4)");
                        segmented_option(
                            ui,
                            pal,
                            &mut cur_tab,
                            ViewTab::PointCloud,
                            "Point Cloud",
                            true,
                        )
                        .on_hover_text("Point Cloud Transitions (5)");
                    });
                });
                if cur_tab != state.view_tab {
                    state.switch_view_tab(cur_tab);
                }

                // Right: Runtime/Bridge badge, Models, Zen, Shortcuts, Appearance popover, Right dock
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_toggle(
                        ui,
                        pal,
                        "◨",
                        state.right_inspector_open && !state.zen_mode,
                        "Toggle inspector (])",
                    )
                    .clicked()
                    {
                        state.right_inspector_open = !state.right_inspector_open;
                        worker.send(WorkerCommand::SaveUserConfig(state.to_user_config()));
                    }

                    // Appearance popover (4 live accents + Dark/Light toggle)
                    let pop_btn = ui
                        .add(
                            Button::new(RichText::new("◉").size(13.0).color(pal.accent))
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE)
                                .min_size(Vec2::splat(26.0)),
                        )
                        .on_hover_text("Appearance & Accent Color");
                    egui::Popup::menu(&pop_btn)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(196.0);
                            dock_label(ui, pal, "Accent Color");
                            ui.add_space(6.0);
                            egui::Grid::new("accent_swatch_grid")
                                .num_columns(2)
                                .spacing([6.0, 6.0])
                                .show(ui, |ui| {
                                    for (idx, preset) in [
                                        AccentPreset::Amber,
                                        AccentPreset::Cyan,
                                        AccentPreset::Mint,
                                        AccentPreset::Vermilion,
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    {
                                        let active = state.accent == preset;
                                        let (sw, _, _, _) = accent_colors(pal.dark, preset);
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
                                            .corner_radius(CornerRadius::same(5))
                                            .inner_margin(Margin::symmetric(8, 5))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    let (r, _) = ui.allocate_exact_size(
                                                        Vec2::splat(10.0),
                                                        egui::Sense::hover(),
                                                    );
                                                    ui.painter().circle_filled(r.center(), 5.0, sw);
                                                    ui.label(
                                                        RichText::new(accent_label(preset))
                                                            .size(11.0)
                                                            .color(pal.text),
                                                    );
                                                });
                                            })
                                            .response
                                            .interact(egui::Sense::click());
                                        if resp.clicked() {
                                            state.accent = preset;
                                            worker.send(WorkerCommand::SaveUserConfig(
                                                state.to_user_config(),
                                            ));
                                        }
                                        if idx == 1 {
                                            ui.end_row();
                                        }
                                    }
                                });
                            ui.add_space(8.0);
                            ui.separator();
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Surface").size(11.0).color(pal.muted));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let lbl = if state.theme == ThemeMode::Dark {
                                        "Dark ☾"
                                    } else {
                                        "Light ☀"
                                    };
                                    if ui.button(lbl).clicked() {
                                        state.theme = match state.theme {
                                            ThemeMode::Dark => ThemeMode::Light,
                                            ThemeMode::Light => ThemeMode::Dark,
                                        };
                                        worker.send(WorkerCommand::SaveUserConfig(
                                            state.to_user_config(),
                                        ));
                                    }
                                });
                            });
                        });

                    if icon_toggle(ui, pal, "?", state.shortcuts_open, "Keyboard shortcuts (?)")
                        .clicked()
                    {
                        state.shortcuts_open = !state.shortcuts_open;
                    }

                    if icon_toggle(
                        ui,
                        pal,
                        if state.zen_mode { "⤡" } else { "⤢" },
                        state.zen_mode,
                        "Zen mode (Z)",
                    )
                    .clicked()
                    {
                        state.zen_mode = !state.zen_mode;
                    }

                    let setup_lbl = if state.stage == StageView::ModelSetup {
                        "Close"
                    } else {
                        "Models"
                    };
                    if ui
                        .add_enabled(
                            state.can_toggle_model_setup(),
                            Button::new(RichText::new(setup_lbl).size(11.0).color(pal.text))
                                .fill(pal.elevated)
                                .stroke(Stroke::new(1.0, pal.border))
                                .corner_radius(CornerRadius::same(5)),
                        )
                        .clicked()
                    {
                        if state.stage == StageView::ModelSetup && state.can_run_pipeline() {
                            state.stage = if state.has_scene() {
                                StageView::Viewport3D
                            } else if state.has_mask() {
                                StageView::MaskEditor
                            } else {
                                StageView::Empty
                            };
                        } else {
                            state.stage = StageView::ModelSetup;
                        }
                    }

                    // Device / Bridge pill
                    if state.bridge_ready() {
                        let dev = state
                            .bridge_status
                            .as_ref()
                            .and_then(|s| s.device.as_deref())
                            .unwrap_or("CUDA")
                            .to_ascii_uppercase();
                        status_pill(
                            ui,
                            pal,
                            pal.signal_ok,
                            &format!("BRIDGE · {dev}"),
                            "Connected to local Python/CUDA backend bridge (SAM 3, gs-refine, SAM 3D, Effects unlocked).",
                        );
                    } else if state.bridge_starting {
                        status_pill(
                            ui,
                            pal,
                            pal.signal_warn,
                            "BRIDGE · STARTING…",
                            "Starting local Python/CUDA backend (cold PyTorch/CUDA startup takes ~15–25s)…",
                        );
                    } else {
                        let (dot, lbl, tip) = device_badge_copy(&state.device);
                        status_pill(ui, pal, dot, &lbl, &tip);
                    }
                });
            });
        });
}

fn icon_toggle(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    glyph: &str,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    ui.add(
        Button::new(RichText::new(glyph).size(13.0).color(if active {
            pal.accent
        } else {
            pal.muted
        }))
        .fill(if active {
            pal.accent_soft
        } else {
            Color32::TRANSPARENT
        })
        .stroke(if active {
            Stroke::new(1.0, pal.accent_border)
        } else {
            Stroke::NONE
        })
        .corner_radius(CornerRadius::same(5))
        .min_size(Vec2::splat(26.0)),
    )
    .on_hover_text(tooltip)
}
