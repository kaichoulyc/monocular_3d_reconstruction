//! 32px bottom Optical Darkroom TelemetryBar with proportional stage meter & expandable cards.

use egui::{Align, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke, Vec2};
use splat_infer::StageTiming;

use crate::state::{AppMode, AppState, ViewTab};
use crate::theme::{dock_label, StudioPalette};

/// Compute total elapsed seconds across completed `stage_timings` plus the live running stage
/// without double-counting any stage already present in `stage_timings`.
pub fn compute_live_total_seconds(
    stage_timings: &[StageTiming],
    current_stage: Option<&str>,
    active_elapsed_s: Option<f32>,
) -> f32 {
    let completed: f32 = stage_timings
        .iter()
        .filter(|t| t.seconds.is_finite() && t.seconds > 0.0)
        .map(|t| t.seconds)
        .sum();
    let live = match (current_stage, active_elapsed_s) {
        (Some(stage), Some(secs))
            if secs.is_finite()
                && secs > 0.0
                && !stage_timings.iter().any(|t| t.stage == stage) =>
        {
            secs
        }
        _ => 0.0,
    };
    completed + live
}

pub fn render_telemetry_bar(ui: &mut egui::Ui, pal: &StudioPalette, state: &mut AppState) {
    if state.zen_mode {
        return;
    }

    let display_mode = state.last_pipeline_mode.unwrap_or(state.mode);
    let stages =
        AppState::stage_definitions_for_run(display_mode, state.last_pipeline_was_bridge_full);
    let active_elapsed_s = state
        .current_stage
        .as_ref()
        .and_then(|_| state.stage_started_at.map(|t0| t0.elapsed().as_secs_f32()));
    let total_s = compute_live_total_seconds(
        &state.stage_timings,
        state.current_stage.as_deref(),
        active_elapsed_s,
    );
    let hybrid_fps = active_hybrid_fps(state);
    let slowest_stage = state
        .stage_timings
        .iter()
        .max_by(|a, b| a.seconds.total_cmp(&b.seconds))
        .map(|t| t.stage.as_str());

    egui::Panel::bottom("optical_telemetry_bar")
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border))
                .inner_margin(Margin::symmetric(12, 0)),
        )
        .show(ui, |ui| {
            if state.telemetry_expanded {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let mode_label = match (display_mode, state.last_pipeline_was_bridge_full) {
                        (AppMode::SubjectFocus, _) => "Processing Stages (Focus)",
                        (AppMode::FullScene, true) => {
                            "Processing Stages (Full Scene · CUDA Bridge)"
                        }
                        (AppMode::FullScene, false) => "Processing Stages (Full Scene)",
                    };
                    dock_label(ui, pal, mode_label);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("Total {}", fmt_duration(total_s)))
                                .monospace()
                                .size(11.0)
                                .color(pal.accent),
                        );
                    });
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    for &(id, label) in stages {
                        let done = state.stage_timings.iter().find(|t| t.stage == id);
                        let is_active = state.current_stage.as_deref() == Some(id);
                        let is_slowest = done.is_some() && slowest_stage == Some(id);
                        let secs = done
                            .map(|t| t.seconds)
                            .or_else(|| {
                                is_active
                                    .then(|| {
                                        state.stage_started_at.map(|t0| t0.elapsed().as_secs_f32())
                                    })
                                    .flatten()
                            })
                            .unwrap_or(0.0);
                        let share = if total_s > 0.001 {
                            (secs / total_s).clamp(0.0, 1.0)
                        } else if is_active {
                            0.4
                        } else {
                            0.0
                        };
                        EguiFrame::new()
                            .fill(if is_active || is_slowest {
                                pal.accent_soft
                            } else {
                                pal.elevated
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if is_active || is_slowest {
                                    pal.accent_border
                                } else {
                                    pal.border
                                },
                            ))
                            .corner_radius(CornerRadius::same(5))
                            .inner_margin(Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.set_min_width(126.0);
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(label).size(10.5).color(pal.muted));
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                let t_str = if done.is_some() || is_active {
                                                    fmt_duration(secs)
                                                } else {
                                                    "—".to_string()
                                                };
                                                ui.label(
                                                    RichText::new(t_str)
                                                        .monospace()
                                                        .size(10.5)
                                                        .color(pal.text),
                                                );
                                            },
                                        );
                                    });
                                    let (bar_rect, _) = ui.allocate_exact_size(
                                        Vec2::new(116.0, 3.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(bar_rect, 2.0, pal.control);
                                    if share > 0.0 {
                                        let fill = egui::Rect::from_min_size(
                                            bar_rect.min,
                                            Vec2::new(bar_rect.width() * share, bar_rect.height()),
                                        );
                                        ui.painter().rect_filled(fill, 2.0, pal.accent);
                                    }
                                });
                            });
                    }
                });
                ui.add_space(6.0);
                ui.separator();
            }

            ui.set_min_height(30.0);
            ui.horizontal(|ui| {
                let (notice_text, notice_color) = if let Some(err) = &state.error_banner {
                    (err.as_str(), pal.signal_err)
                } else if let Some(info) = &state.info_banner {
                    (info.as_str(), pal.text)
                } else {
                    (state.status_message.as_str(), pal.muted)
                };
                ui.label(RichText::new(notice_text).size(11.0).color(notice_color));
                if state.error_banner.is_some() && ui.small_button("×").clicked() {
                    state.error_banner = None;
                } else if state.info_banner.is_some() && ui.small_button("×").clicked() {
                    state.info_banner = None;
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let toggle_lbl = if state.telemetry_expanded {
                        "Stages ▾"
                    } else {
                        "Stages ▴"
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(toggle_lbl).size(10.5).color(pal.muted),
                            )
                            .fill(pal.elevated)
                            .stroke(Stroke::new(1.0, pal.border))
                            .corner_radius(CornerRadius::same(4)),
                        )
                        .clicked()
                    {
                        state.telemetry_expanded = !state.telemetry_expanded;
                    }
                    if let Some(fps) = hybrid_fps {
                        ui.label(
                            RichText::new(format!("{:.0} FPS", fps.round()))
                                .monospace()
                                .size(10.5)
                                .color(pal.muted),
                        );
                    }
                    if total_s > 0.001 {
                        ui.label(
                            RichText::new(fmt_duration(total_s))
                                .monospace()
                                .size(11.0)
                                .color(pal.text),
                        );
                        let (meter, _) =
                            ui.allocate_exact_size(Vec2::new(110.0, 5.0), egui::Sense::hover());
                        ui.painter().rect_filled(meter, 3.0, pal.control);
                        let mut x = meter.left();
                        for t in &state.stage_timings {
                            let seg_w = (t.seconds / total_s) * meter.width();
                            if seg_w >= 1.0 {
                                let col = if slowest_stage == Some(t.stage.as_str()) {
                                    pal.accent
                                } else {
                                    pal.muted.gamma_multiply(0.5)
                                };
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x, meter.top()),
                                        Vec2::new(seg_w, meter.height()),
                                    ),
                                    0.0,
                                    col,
                                );
                                x += seg_w;
                            }
                        }
                        if let (Some(cur), Some(secs)) =
                            (state.current_stage.as_deref(), active_elapsed_s)
                        {
                            if secs.is_finite()
                                && secs > 0.0
                                && !state.stage_timings.iter().any(|t| t.stage == cur)
                            {
                                let seg_w =
                                    ((secs / total_s) * meter.width()).min(meter.right() - x);
                                if seg_w >= 1.0 {
                                    ui.painter().rect_filled(
                                        egui::Rect::from_min_size(
                                            egui::pos2(x, meter.top()),
                                            Vec2::new(seg_w, meter.height()),
                                        ),
                                        0.0,
                                        pal.accent,
                                    );
                                }
                            }
                        }
                    }
                });
            });
        });
}

pub fn fmt_duration(seconds: f32) -> String {
    if !seconds.is_finite() {
        return "—".to_string();
    }
    if seconds < 0.1 {
        "<0.1s".to_string()
    } else if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else {
        let mins = (seconds / 60.0).floor() as u32;
        format!("{mins}m {:.1}s", seconds - mins as f32 * 60.0)
    }
}

/// Convert vertical FOV in degrees to 35mm full-frame (24mm sensor height) equivalent focal length.
pub fn fov_to_35mm_equiv(fov_y_deg: f32) -> u32 {
    let half_rad = (fov_y_deg.clamp(5.0, 140.0) * 0.5).to_radians();
    (12.0 / half_rad.tan().max(1e-4)).round().clamp(1.0, 2000.0) as u32
}

/// Format splat count compactly (`1.23M splats` or `12345 splats`).
pub fn format_splat_count(count: u32) -> String {
    if count >= 1_000_000 {
        format!("{:.2}M splats", count as f32 / 1_000_000.0)
    } else {
        format!("{count} splats")
    }
}

pub(crate) fn active_hybrid_fps(state: &AppState) -> Option<f32> {
    (state.view_tab == ViewTab::Hybrid
        && state.has_hybrid()
        && state.hybrid_ui.fps.is_finite()
        && state.hybrid_ui.fps > 0.0)
        .then_some(state.hybrid_ui.fps)
}

/// Build the telemetry segments shown in the Hybrid 3D viewport pill.
pub fn hybrid_telemetry_parts(
    fov_y_deg: f32,
    splat_count: u32,
    object_count: usize,
    fps: f32,
) -> Vec<String> {
    let mut parts = vec![format!("f≈{}mm", fov_to_35mm_equiv(fov_y_deg))];
    if splat_count > 0 {
        parts.push(format_splat_count(splat_count));
    }
    parts.push(format!("{object_count} obj"));
    if fps.is_finite() && fps > 0.0 {
        parts.push(format!("{:.0} FPS", fps.round()));
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_hybrid_fps_rejects_nan_and_non_positive() {
        let mut state = AppState::new();
        state.view_tab = ViewTab::Hybrid;
        state.hybrid_ui.scene_json_path = Some(std::path::PathBuf::from("scene.json"));

        state.hybrid_ui.fps = f32::NAN;
        assert_eq!(active_hybrid_fps(&state), None);
        state.hybrid_ui.fps = f32::INFINITY;
        assert_eq!(active_hybrid_fps(&state), None);
        state.hybrid_ui.fps = 0.0;
        assert_eq!(active_hybrid_fps(&state), None);
        state.hybrid_ui.fps = 59.4;
        assert_eq!(active_hybrid_fps(&state), Some(59.4));
    }
}
