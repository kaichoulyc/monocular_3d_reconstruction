//! Optical Darkroom color tokens, Dark/Light surface palettes, 4 live accent presets,
//! and reusable `egui` widget styling helpers matching `frontend/src/styles.css`.

use egui::{
    Align, Button, Color32, CornerRadius, Frame as EguiFrame, Layout, Margin, RichText, Stroke,
    StrokeKind, Ui, Vec2,
};
use splat_models::{AccentPreset, ThemeMode};

/// Complete Optical Darkroom palette for the active `(ThemeMode, AccentPreset)`.
#[derive(Debug, Clone, Copy)]
pub struct StudioPalette {
    pub dark: bool,
    pub bg: Color32,
    pub panel: Color32,
    pub elevated: Color32,
    pub control: Color32,
    pub glass: Color32,
    pub border: Color32,
    pub border_strong: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub tick: Color32,
    pub signal_ok: Color32,
    pub signal_warn: Color32,
    pub signal_err: Color32,
    pub accent: Color32,
    pub accent_fg: Color32,
    pub accent_soft: Color32,
    pub accent_border: Color32,
}

impl StudioPalette {
    pub fn from_config(theme: ThemeMode, accent: AccentPreset) -> Self {
        let dark = theme == ThemeMode::Dark;
        let (acc, acc_fg, acc_soft, acc_border) = accent_colors(dark, accent);
        if dark {
            Self {
                dark: true,
                bg: Color32::from_rgb(11, 12, 15),
                panel: Color32::from_rgb(19, 21, 26),
                elevated: Color32::from_rgb(27, 30, 37),
                control: Color32::from_rgb(42, 47, 58),
                glass: Color32::from_rgba_unmultiplied(19, 21, 26, 218),
                border: Color32::from_rgba_unmultiplied(255, 255, 255, 22),
                border_strong: Color32::from_rgba_unmultiplied(255, 255, 255, 42),
                text: Color32::from_rgb(238, 241, 245),
                muted: Color32::from_rgb(139, 147, 161),
                tick: Color32::from_rgba_unmultiplied(255, 255, 255, 62),
                signal_ok: Color32::from_rgb(52, 211, 153),
                signal_warn: Color32::from_rgb(251, 191, 36),
                signal_err: Color32::from_rgb(248, 113, 113),
                accent: acc,
                accent_fg: acc_fg,
                accent_soft: acc_soft,
                accent_border: acc_border,
            }
        } else {
            Self {
                dark: false,
                bg: Color32::from_rgb(231, 233, 237),
                panel: Color32::from_rgb(255, 255, 255),
                elevated: Color32::from_rgb(243, 244, 246),
                control: Color32::from_rgb(214, 218, 225),
                glass: Color32::from_rgba_unmultiplied(255, 255, 255, 228),
                border: Color32::from_rgba_unmultiplied(15, 23, 42, 28),
                border_strong: Color32::from_rgba_unmultiplied(15, 23, 42, 52),
                text: Color32::from_rgb(20, 23, 29),
                muted: Color32::from_rgb(92, 100, 114),
                tick: Color32::from_rgba_unmultiplied(20, 23, 29, 72),
                signal_ok: Color32::from_rgb(5, 150, 105),
                signal_warn: Color32::from_rgb(180, 83, 9),
                signal_err: Color32::from_rgb(220, 38, 38),
                accent: acc,
                accent_fg: acc_fg,
                accent_soft: acc_soft,
                accent_border: acc_border,
            }
        }
    }

    pub fn wgpu_clear_color(&self, target_is_srgb: bool) -> wgpu::Color {
        let to_channel = |v: u8| {
            let c = f64::from(v) / 255.0;
            if target_is_srgb {
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            } else {
                c
            }
        };
        wgpu::Color {
            r: to_channel(self.bg.r()),
            g: to_channel(self.bg.g()),
            b: to_channel(self.bg.b()),
            a: 1.0,
        }
    }

    pub fn accent_rgb_f32(&self) -> [f32; 3] {
        [
            f32::from(self.accent.r()) / 255.0,
            f32::from(self.accent.g()) / 255.0,
            f32::from(self.accent.b()) / 255.0,
        ]
    }
}

pub fn accent_colors(dark: bool, accent: AccentPreset) -> (Color32, Color32, Color32, Color32) {
    match (dark, accent) {
        (true, AccentPreset::Amber) => (
            Color32::from_rgb(245, 166, 35),
            Color32::from_rgb(20, 17, 11),
            Color32::from_rgba_unmultiplied(245, 166, 35, 38),
            Color32::from_rgba_unmultiplied(245, 166, 35, 122),
        ),
        (false, AccentPreset::Amber) => (
            Color32::from_rgb(180, 83, 9),
            Color32::WHITE,
            Color32::from_rgba_unmultiplied(180, 83, 9, 30),
            Color32::from_rgba_unmultiplied(180, 83, 9, 115),
        ),
        (true, AccentPreset::Cyan) => (
            Color32::from_rgb(34, 211, 238),
            Color32::from_rgb(6, 24, 28),
            Color32::from_rgba_unmultiplied(34, 211, 238, 36),
            Color32::from_rgba_unmultiplied(34, 211, 238, 122),
        ),
        (false, AccentPreset::Cyan) => (
            Color32::from_rgb(14, 116, 144),
            Color32::WHITE,
            Color32::from_rgba_unmultiplied(14, 116, 144, 30),
            Color32::from_rgba_unmultiplied(14, 116, 144, 115),
        ),
        (true, AccentPreset::Mint) => (
            Color32::from_rgb(52, 211, 153),
            Color32::from_rgb(6, 26, 19),
            Color32::from_rgba_unmultiplied(52, 211, 153, 36),
            Color32::from_rgba_unmultiplied(52, 211, 153, 122),
        ),
        (false, AccentPreset::Mint) => (
            Color32::from_rgb(5, 150, 105),
            Color32::WHITE,
            Color32::from_rgba_unmultiplied(5, 150, 105, 30),
            Color32::from_rgba_unmultiplied(5, 150, 105, 108),
        ),
        (true, AccentPreset::Vermilion) => (
            Color32::from_rgb(255, 85, 34),
            Color32::WHITE,
            Color32::from_rgba_unmultiplied(255, 85, 34, 38),
            Color32::from_rgba_unmultiplied(255, 85, 34, 128),
        ),
        (false, AccentPreset::Vermilion) => (
            Color32::from_rgb(220, 56, 14),
            Color32::WHITE,
            Color32::from_rgba_unmultiplied(220, 56, 14, 30),
            Color32::from_rgba_unmultiplied(220, 56, 14, 108),
        ),
    }
}

pub fn accent_label(accent: AccentPreset) -> &'static str {
    match accent {
        AccentPreset::Amber => "Amber",
        AccentPreset::Cyan => "Cyan",
        AccentPreset::Mint => "Mint",
        AccentPreset::Vermilion => "Vermilion",
    }
}

/// Apply the full Optical Darkroom palette onto `egui::Context`.
pub fn apply_optical_darkroom_theme(ctx: &egui::Context, theme: ThemeMode, accent: AccentPreset) {
    let p = StudioPalette::from_config(theme, accent);
    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.window_fill = p.panel;
    visuals.panel_fill = p.panel;
    visuals.extreme_bg_color = p.bg;
    visuals.faint_bg_color = p.elevated;
    visuals.widgets.noninteractive.bg_fill = p.elevated;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.inactive.bg_fill = p.elevated;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.hovered.bg_fill = p.control;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.active.bg_fill = p.accent_soft;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent_border);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.accent);
    visuals.selection.bg_fill = p.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, p.accent_border);
    visuals.window_stroke = Stroke::new(1.0, p.border_strong);
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.menu_corner_radius = CornerRadius::same(8);
    ctx.set_visuals(visuals);
}

/// Uppercase tracked section heading matching `.dock-label`.
pub fn dock_label(ui: &mut Ui, pal: &StudioPalette, text: &str) {
    ui.label(
        RichText::new(text.to_ascii_uppercase())
            .size(10.0)
            .strong()
            .color(pal.muted),
    );
}

/// Frosted floating HUD pill frame matching `.studio-glass-pill`.
pub fn glass_pill_frame(pal: &StudioPalette, radius: u8, pad_x: i8, pad_y: i8) -> EguiFrame {
    EguiFrame::new()
        .fill(pal.glass)
        .stroke(Stroke::new(1.0, pal.border_strong))
        .corner_radius(CornerRadius::same(radius))
        .inner_margin(Margin::symmetric(pad_x, pad_y))
}

/// Subtle elevated card container matching `.outliner-card`.
pub fn card_frame(pal: &StudioPalette, selected: bool) -> EguiFrame {
    EguiFrame::new()
        .fill(if selected {
            pal.accent_soft
        } else {
            pal.elevated
        })
        .stroke(Stroke::new(
            1.0,
            if selected {
                pal.accent_border
            } else {
                pal.border
            },
        ))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(8))
}

/// Primary accent CTA button (`Generate Scene`, `Reconstruct 3D`, `Export MP4`).
pub fn accent_button(
    ui: &mut Ui,
    pal: &StudioPalette,
    label: &str,
    enabled: bool,
    full_width: bool,
) -> egui::Response {
    let min_w = if full_width {
        ui.available_width()
    } else {
        0.0
    };
    let fill = if enabled { pal.accent } else { pal.control };
    let fg = if enabled { pal.accent_fg } else { pal.muted };
    ui.add_enabled(
        enabled,
        Button::new(RichText::new(label).strong().size(12.0).color(fg))
            .fill(fill)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(min_w, 30.0)),
    )
}

/// Draw a segmented pill tab bar matching `.seg-track` / `.seg-btn`.
pub fn segmented_option<T: Copy + PartialEq>(
    ui: &mut Ui,
    pal: &StudioPalette,
    current: &mut T,
    value: T,
    label: &str,
    enabled: bool,
) -> egui::Response {
    let active = *current == value;
    let fill = if active {
        pal.accent_soft
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0, pal.accent_border)
    } else {
        Stroke::NONE
    };
    let fg = if !enabled {
        pal.muted.gamma_multiply(0.5)
    } else if active {
        pal.accent
    } else {
        pal.muted
    };
    let resp = ui.add_enabled(
        enabled,
        Button::new(RichText::new(label).size(11.5).color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(5)),
    );
    if resp.clicked() {
        *current = value;
    }
    resp
}

/// Draw a subtle segmented container frame.
pub fn seg_track_frame(pal: &StudioPalette) -> EguiFrame {
    EguiFrame::new()
        .fill(pal.bg)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::same(2))
}

/// Paint Optical Darkroom corner viewfinder ticks inside `rect`.
pub fn paint_viewfinder_ticks(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    let inset = 14.0;
    let len = 14.0;
    let r = rect.shrink(inset);
    if r.width() < 60.0 || r.height() < 60.0 {
        return;
    }
    let st = Stroke::new(1.5, color);
    // TL
    painter.line_segment([r.left_top(), r.left_top() + Vec2::new(len, 0.0)], st);
    painter.line_segment([r.left_top(), r.left_top() + Vec2::new(0.0, len)], st);
    // TR
    painter.line_segment([r.right_top(), r.right_top() + Vec2::new(-len, 0.0)], st);
    painter.line_segment([r.right_top(), r.right_top() + Vec2::new(0.0, len)], st);
    // BL
    painter.line_segment([r.left_bottom(), r.left_bottom() + Vec2::new(len, 0.0)], st);
    painter.line_segment(
        [r.left_bottom(), r.left_bottom() + Vec2::new(0.0, -len)],
        st,
    );
    // BR
    painter.line_segment(
        [r.right_bottom(), r.right_bottom() + Vec2::new(-len, 0.0)],
        st,
    );
    painter.line_segment(
        [r.right_bottom(), r.right_bottom() + Vec2::new(0.0, -len)],
        st,
    );
}

/// Draw a small status dot + text pill.
pub fn status_pill(ui: &mut Ui, pal: &StudioPalette, dot: Color32, text: &str, tooltip: &str) {
    let resp = EguiFrame::new()
        .fill(pal.bg)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.0, dot);
                ui.label(RichText::new(text).monospace().size(10.5).color(pal.text));
            });
        })
        .response;
    resp.on_hover_text(tooltip);
}

/// Draw an accent left bar on an active source card.
pub fn paint_active_source_bar(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    let bar = egui::Rect::from_min_max(
        egui::pos2(rect.left() - 1.0, rect.top() + 6.0),
        egui::pos2(rect.left() + 2.0, rect.bottom() - 6.0),
    );
    painter.rect_filled(bar, 2.0, color);
}

/// Draw a crisp border rectangle stroke inside `rect`.
pub fn stroke_inside(painter: &egui::Painter, rect: egui::Rect, radius: f32, stroke: Stroke) {
    painter.rect_stroke(rect, radius, stroke, StrokeKind::Inside);
}
