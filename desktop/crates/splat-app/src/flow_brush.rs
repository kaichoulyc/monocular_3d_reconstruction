//! Native `egui` 2D Flow Brush editor for painting water flow directions & mask (`flow_map.png`).

use std::io::Cursor;

use egui::{
    Color32, ColorImage, CornerRadius, CursorIcon, Frame as EguiFrame, Margin, PointerButton, Pos2,
    Rect, RichText, Sense, Stroke, TextureHandle, TextureOptions,
};
use splat_core::RgbImage;
use splat_render::{MistEffect, WaterEffect};

use crate::theme::StudioPalette;

const MAX_FLOW_EDGE: u32 = 256;

/// Persistent state for the 2D Flow Brush modal.
pub struct FlowBrushState {
    pub open: bool,
    pub brush_radius: f32,
    pub width: u32,
    pub height: u32,
    /// Flow vectors packed as `(vx, vy, mask)` where `vx, vy` are in `[-1, 1]` and `mask` in `[0, 1]`.
    pub grid: Vec<[f32; 3]>,
    pub erase: bool,
    last_pt: Option<(f32, f32)>,
    texture: Option<TextureHandle>,
    dirty_tex: bool,
}

impl Default for FlowBrushState {
    fn default() -> Self {
        Self::new(128, 96)
    }
}

impl FlowBrushState {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(16, MAX_FLOW_EDGE);
        let h = height.clamp(16, MAX_FLOW_EDGE);
        Self {
            open: false,
            brush_radius: 14.0,
            width: w,
            height: h,
            grid: vec![[0.0, 0.0, 0.0]; (w * h) as usize],
            erase: false,
            last_pt: None,
            texture: None,
            dirty_tex: true,
        }
    }

    pub fn clear(&mut self) {
        self.grid.fill([0.0, 0.0, 0.0]);
        self.dirty_tex = true;
    }

    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let mut rgba = vec![0u8; (self.width * self.height * 4) as usize];
        for (i, &[vx, vy, m]) in self.grid.iter().enumerate() {
            let base = i * 4;
            rgba[base] = ((vx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 1] = ((vy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 2] = (m.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 3] = 255;
        }
        let mut out = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(Cursor::new(&mut out));
        use image::ImageEncoder;
        enc.write_image(
            &rgba,
            self.width,
            self.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("flow_map PNG encode failed: {e}"))?;
        Ok(out)
    }

    fn paint_dab(&mut self, x: f32, y: f32, vx: f32, vy: f32) {
        let w = self.width as usize;
        let h = self.height as usize;
        let r = self.brush_radius.max(1.0);
        let r2 = r * r;
        let x0 = ((x - r).floor() as isize).max(0) as usize;
        let x1 = ((x + r).ceil() as isize).min(w as isize - 1).max(0) as usize;
        let y0 = ((y - r).floor() as isize).max(0) as usize;
        let y1 = ((y + r).ceil() as isize).min(h as isize - 1).max(0) as usize;
        for py in y0..=y1 {
            let dy = py as f32 - y;
            for px in x0..=x1 {
                let dx = px as f32 - x;
                let d2 = dx * dx + dy * dy;
                if d2 <= r2 {
                    let falloff = (1.0 - (d2 / r2).sqrt()).clamp(0.0, 1.0);
                    let cell = &mut self.grid[py * w + px];
                    if self.erase {
                        cell[2] = (cell[2] - falloff * 0.6).max(0.0);
                        if cell[2] < 0.02 {
                            cell[0] = 0.0;
                            cell[1] = 0.0;
                        }
                    } else {
                        cell[0] = (cell[0] * (1.0 - falloff) + vx * falloff).clamp(-1.0, 1.0);
                        cell[1] = (cell[1] * (1.0 - falloff) + vy * falloff).clamp(-1.0, 1.0);
                        cell[2] = cell[2].max(falloff.max(0.55));
                    }
                }
            }
        }
        self.dirty_tex = true;
    }

    fn refresh_texture(&mut self, ctx: &egui::Context, bg_photo: Option<&RgbImage>) {
        if !self.dirty_tex && self.texture.is_some() {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let mut pixels = vec![Color32::from_rgb(18, 22, 30); w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let base = if let Some(photo) = bg_photo {
                    let sx = (x * photo.width as usize) / w;
                    let sy = (y * photo.height as usize) / h;
                    let o = (sy * photo.width as usize + sx) * 3;
                    if o + 2 < photo.data.len() {
                        [photo.data[o], photo.data[o + 1], photo.data[o + 2]]
                    } else {
                        [18, 22, 30]
                    }
                } else {
                    [18, 22, 30]
                };
                let [vx, vy, m] = self.grid[idx];
                if m > 0.02 {
                    let r = ((vx * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0);
                    let g = ((vy * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0);
                    let b = 220.0;
                    let a = (m * 0.65).clamp(0.0, 0.75);
                    let inv = 1.0 - a;
                    pixels[idx] = Color32::from_rgb(
                        (f32::from(base[0]) * inv + r * a) as u8,
                        (f32::from(base[1]) * inv + g * a) as u8,
                        (f32::from(base[2]) * inv + b * a) as u8,
                    );
                } else {
                    pixels[idx] = Color32::from_rgb(base[0], base[1], base[2]);
                }
            }
        }
        let img = ColorImage::new([w, h], pixels);
        if let Some(tex) = &mut self.texture {
            tex.set(img, TextureOptions::LINEAR);
        } else {
            self.texture = Some(ctx.load_texture("flow_brush_tex", img, TextureOptions::LINEAR));
        }
        self.dirty_tex = false;
    }
}

/// Actions returned from the Flow Brush modal to the studio app.
#[derive(Debug, Default)]
pub struct FlowBrushActions {
    pub save_flow_map: bool,
    pub trigger_ai_flow: bool,
    pub water_changed: bool,
}

/// Render the Flow Brush modal window when `state.open` is true.
pub fn show_flow_brush_modal(
    ctx: &egui::Context,
    pal: &StudioPalette,
    state: &mut FlowBrushState,
    photo: Option<&RgbImage>,
    water: &mut WaterEffect,
    mist: &mut MistEffect,
    ai_available: bool,
) -> FlowBrushActions {
    let mut actions = FlowBrushActions::default();
    if !state.open {
        return actions;
    }
    state.refresh_texture(ctx, photo);

    let mut open = state.open;
    egui::Window::new("Water Flow Brush")
        .open(&mut open)
        .resizable(true)
        .default_width(560.0)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border_strong))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut state.erase, false, "Paint Flow");
                ui.selectable_value(&mut state.erase, true, "Erase");
                ui.separator();
                ui.label("Radius");
                ui.add(egui::Slider::new(&mut state.brush_radius, 4.0..=48.0).suffix(" px"));
                if ui.button("Clear").clicked() {
                    state.clear();
                }
            });
            ui.add_space(6.0);

            let aspect = state.width as f32 / state.height.max(1) as f32;
            let draw_w = ui.available_width().clamp(200.0, 520.0);
            let draw_h = (draw_w / aspect).clamp(160.0, 340.0);
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(draw_w, draw_h), Sense::click_and_drag());
            ui.painter().rect_filled(rect, 6.0, pal.bg);
            if let Some(tex) = &state.texture {
                ui.painter().image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }
            if resp.dragged_by(PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let gx = ((pos.x - rect.left()) / rect.width().max(1.0)) * state.width as f32;
                    let gy = ((pos.y - rect.top()) / rect.height().max(1.0)) * state.height as f32;
                    let (vx, vy) = if let Some((lx, ly)) = state.last_pt {
                        let dx = gx - lx;
                        let dy = gy - ly;
                        let len = dx.hypot(dy);
                        if len > 0.25 {
                            (dx / len, dy / len)
                        } else {
                            (0.0, 1.0)
                        }
                    } else {
                        (0.0, 1.0)
                    };
                    state.paint_dab(gx, gy, vx, vy);
                    state.last_pt = Some((gx, gy));
                }
            } else {
                state.last_pt = None;
            }

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label("Speed");
                if ui
                    .add(egui::Slider::new(&mut water.speed, 0.2..=4.0))
                    .changed()
                {
                    actions.water_changed = true;
                }
                ui.label("Amp");
                if ui
                    .add(egui::Slider::new(&mut water.amplitude, 0.0..=2.0))
                    .changed()
                {
                    actions.water_changed = true;
                }
                ui.label("Mist");
                if ui
                    .add(egui::Slider::new(&mut mist.density, 0.0..=1.0))
                    .changed()
                {
                    actions.water_changed = true;
                }
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(ai_available, egui::Button::new("Extract AI Flow"))
                    .on_disabled_hover_text(
                        "Requires local Python/CUDA backend with tools/water_flow",
                    )
                    .clicked()
                {
                    actions.trigger_ai_flow = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(
                            RichText::new("Save flow_map.png")
                                .strong()
                                .color(pal.accent),
                        )
                        .clicked()
                    {
                        actions.save_flow_map = true;
                    }
                });
            });
        });
    state.open = open;
    actions
}
