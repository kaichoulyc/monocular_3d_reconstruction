//! Keyboard Shortcuts dialog (`?`) matching `frontend/src/components/studio/ShortcutsDialog.jsx`.

use egui::{CornerRadius, Frame as EguiFrame, Margin, RichText, Stroke};

use crate::theme::{dock_label, StudioPalette};

const GROUPS: &[(&str, &[(&str, &str)])] = &[
    (
        "Workspace",
        &[
            ("1 – 4", "Switch view: Photo / Mask / 3D Splat / Hybrid 3D"),
            ("Z", "Toggle Zen mode (hide all chrome)"),
            ("[ / ]", "Toggle Left dock / Right inspector"),
            ("?", "Open keyboard shortcuts"),
            ("Esc", "Exit Zen mode or clear selection"),
        ],
    ),
    (
        "Mask Editor",
        &[("Ctrl/Cmd + Z", "Undo last mask stroke or refinement")],
    ),
    (
        "3D Viewport",
        &[
            ("R", "Reset camera view"),
            ("C", "Toggle 50% Original Photo Compare overlay"),
            ("Shift + Drag", "Pan camera (or right / middle drag)"),
            ("WASD / QE", "Fly camera in Free 3D mode"),
            ("Shift / RMB + WASD / QE", "Fly camera in Hybrid 3D mode"),
            ("Scroll", "Zoom / Dolly"),
        ],
    ),
    (
        "Hybrid 3D Review",
        &[
            ("Click", "Select object in 3D viewport"),
            ("F", "Smooth fly-to selected object"),
            ("W", "Toggle mesh wireframe"),
            ("M / S / H", "Switch selected object to Mesh / Splat / Off"),
        ],
    ),
];

pub fn show_shortcuts_dialog(ctx: &egui::Context, pal: &StudioPalette, open: &mut bool) {
    if !*open {
        return;
    }
    let mut is_open = *open;
    egui::Window::new("Keyboard Shortcuts")
        .open(&mut is_open)
        .collapsible(false)
        .resizable(false)
        .default_width(420.0)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border_strong))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(14)),
        )
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Fast controls across 3D Splat, Mask Editor, and Hybrid 3D Review.")
                    .size(11.5)
                    .color(pal.muted),
            );
            ui.add_space(10.0);
            for &(title, items) in GROUPS {
                dock_label(ui, pal, title);
                ui.add_space(4.0);
                for &(keys, desc) in items {
                    EguiFrame::new()
                        .fill(pal.elevated)
                        .stroke(Stroke::new(1.0, pal.border))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(desc).size(11.5).color(pal.muted));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        EguiFrame::new()
                                            .fill(pal.bg)
                                            .stroke(Stroke::new(1.0, pal.border_strong))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(Margin::symmetric(6, 2))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    RichText::new(keys)
                                                        .monospace()
                                                        .size(10.5)
                                                        .color(pal.text),
                                                );
                                            });
                                    },
                                );
                            });
                        });
                    ui.add_space(3.0);
                }
                ui.add_space(6.0);
            }
        });
    *open = is_open;
}
