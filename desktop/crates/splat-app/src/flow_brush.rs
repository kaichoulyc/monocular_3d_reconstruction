//! Native `egui` 2D Flow Brush editor for painting water flow directions & mask (`flow_map.png`).
//!
//! `flow_map.png` RGBA contract (shared with `splat_studio/` and `frontend/`):
//! - `R`: horizontal flow velocity `vx` (`[-1, 1]` mapped to `[0, 255]`, `128` = zero)
//! - `G`: vertical flow velocity `vy` (`[-1, 1]` mapped to `[0, 255]`, `128` = zero)
//! - `B`: turbulence / foam (`[0, 1]` mapped to `[0, 255]`)
//! - `A`: water mask (`[0, 1]` mapped to `[0, 255]`)

use std::io::Cursor;

use egui::{
    Color32, ColorImage, CornerRadius, CursorIcon, Frame as EguiFrame, Margin, PointerButton, Pos2,
    Rect, RichText, Sense, Shape, Stroke, TextureHandle, TextureOptions,
};
use image::ImageEncoder;
use splat_core::RgbImage;
use splat_render::{MistEffect, WaterEffect};

use crate::theme::StudioPalette;

const MIN_FLOW_EDGE: u32 = 16;
const MAX_FLOW_EDGE: u32 = 768;
const MAX_UNDO_STEPS: usize = 20;

const WATER_PRESETS: &[(&str, &str)] = &[
    ("calm_lake", "Calm Lake"),
    ("rippling_river", "Rippling River"),
    ("waterfall_cascade", "Waterfall Cascade"),
];

/// Active painting tool inside the 2D Flow Brush modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlowBrushTool {
    #[default]
    Flow,
    AddMask,
    Foam,
    Erase,
}

/// Persistent state for the 2D Flow Brush modal.
pub struct FlowBrushState {
    pub open: bool,
    pub brush_radius: f32,
    pub width: u32,
    pub height: u32,
    /// Flow cells packed as `[vx, vy, turbulence, mask]`:
    /// `vx, vy` in `[-1, 1]`, `turbulence` in `[0, 1]`, `mask` in `[0, 1]`.
    pub grid: Vec<[f32; 4]>,
    pub tool: FlowBrushTool,
    undo_stack: Vec<Vec<[f32; 4]>>,
    pending_undo: bool,
    last_pt: Option<(f32, f32)>,
    texture: Option<TextureHandle>,
    dirty_tex: bool,
}

impl Default for FlowBrushState {
    fn default() -> Self {
        Self::new(512, 384)
    }
}

impl FlowBrushState {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(MIN_FLOW_EDGE, MAX_FLOW_EDGE);
        let h = height.clamp(MIN_FLOW_EDGE, MAX_FLOW_EDGE);
        Self {
            open: false,
            brush_radius: 24.0,
            width: w,
            height: h,
            grid: vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize],
            tool: FlowBrushTool::Flow,
            undo_stack: Vec::new(),
            pending_undo: false,
            last_pt: None,
            texture: None,
            dirty_tex: true,
        }
    }

    /// Resize the editing grid to match a photo's aspect ratio with longest edge `<= 768px`.
    pub fn resize_for_photo(&mut self, width: u32, height: u32) {
        let (w, h) = clamped_flow_dims(width, height);
        if w != self.width || h != self.height {
            self.width = w;
            self.height = h;
            self.grid = vec![[0.0, 0.0, 0.0, 0.0]; (w * h) as usize];
            self.undo_stack.clear();
            self.pending_undo = false;
            self.last_pt = None;
            self.dirty_tex = true;
        }
    }

    /// Whether at least one undo snapshot is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    fn push_undo_snapshot(&mut self, snapshot: Vec<[f32; 4]>) {
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
    }

    fn push_undo(&mut self) {
        let snapshot = self.grid.clone();
        self.push_undo_snapshot(snapshot);
    }

    /// Restore the most recent undo snapshot, returning `false` if history is empty.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.grid = prev;
        self.pending_undo = false;
        self.last_pt = None;
        self.dirty_tex = true;
        true
    }

    /// Clear all cells to empty `(0, 0, 0, 0)` while saving an undo snapshot.
    pub fn reset(&mut self) {
        self.push_undo();
        self.grid.fill([0.0, 0.0, 0.0, 0.0]);
        self.pending_undo = false;
        self.last_pt = None;
        self.dirty_tex = true;
    }

    /// Clear grid and undo history without pushing an undo entry (e.g., switching scenes).
    pub(crate) fn clear_for_new_scene(&mut self) {
        self.grid.fill([0.0, 0.0, 0.0, 0.0]);
        self.undo_stack.clear();
        self.pending_undo = false;
        self.last_pt = None;
        self.dirty_tex = true;
    }

    /// Encode the grid as an RGBA PNG matching `R=vx, G=vy, B=turbulence, A=mask`.
    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let mut rgba = vec![0u8; (self.width * self.height * 4) as usize];
        for (i, &[vx, vy, turb, mask]) in self.grid.iter().enumerate() {
            let base = i * 4;
            rgba[base] = ((vx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 1] = ((vy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 2] = (turb.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgba[base + 3] = (mask.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let mut out = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(Cursor::new(&mut out));
        enc.write_image(
            &rgba,
            self.width,
            self.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| format!("flow_map PNG encode failed: {e}"))?;
        Ok(out)
    }

    /// Decode an RGBA `flow_map.png` matching `R=vx, G=vy, B=turbulence, A=mask`, clamping to `MAX_FLOW_EDGE`.
    pub fn load_png(&mut self, bytes: &[u8]) -> Result<(), String> {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
            .map_err(|e| format!("flow_map PNG decode failed: {e}"))?
            .to_rgba8();
        let src_w = img.width();
        let src_h = img.height();
        if src_w == 0 || src_h == 0 {
            return Err("flow_map PNG has zero dimensions".to_string());
        }
        let (dst_w, dst_h) = clamped_flow_dims(src_w, src_h);
        let mut grid = Vec::with_capacity((dst_w * dst_h) as usize);
        for dy in 0..dst_h {
            let sy = ((u64::from(dy) * u64::from(src_h)) / u64::from(dst_h)) as u32;
            for dx in 0..dst_w {
                let sx = ((u64::from(dx) * u64::from(src_w)) / u64::from(dst_w)) as u32;
                let [r, g, b, a] = img.get_pixel(sx, sy).0;
                let vx = ((f32::from(r) / 255.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
                let vy = ((f32::from(g) / 255.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
                let turb = f32::from(b) / 255.0;
                let mask = f32::from(a) / 255.0;
                grid.push([vx, vy, turb, mask]);
            }
        }
        self.width = dst_w;
        self.height = dst_h;
        self.grid = grid;
        self.undo_stack.clear();
        self.pending_undo = false;
        self.last_pt = None;
        self.dirty_tex = true;
        Ok(())
    }

    /// Anchor a new interactive stroke and lazily defer the undo snapshot until a dab applies.
    pub fn begin_stroke(&mut self, x: f32, y: f32) {
        self.pending_undo = true;
        self.last_pt = Some((x, y));
        self.apply_with_pending_undo(x, y, None);
    }

    /// Continue an active interactive stroke, keeping `last_pt` anchored until a dab applies.
    pub fn continue_stroke(&mut self, x: f32, y: f32) {
        if self.last_pt.is_none() {
            self.pending_undo = true;
            self.last_pt = Some((x, y));
            self.apply_with_pending_undo(x, y, None);
            return;
        }
        let prev = self.last_pt;
        if self.apply_with_pending_undo(x, y, prev) {
            self.last_pt = Some((x, y));
        }
    }

    /// Clear stroke anchor and any unused pending undo marker.
    pub fn end_stroke(&mut self) {
        self.last_pt = None;
        self.pending_undo = false;
    }

    fn apply_with_pending_undo(&mut self, x: f32, y: f32, prev: Option<(f32, f32)>) -> bool {
        if self.pending_undo
            && self.tool == FlowBrushTool::Flow
            && flow_dir_from_prev(x, y, prev).is_none()
        {
            return false;
        }
        let snapshot = self.pending_undo.then(|| self.grid.clone());
        let applied = self.paint_stroke_step(x, y, prev);
        if applied {
            if let Some(snap) = snapshot {
                self.push_undo_snapshot(snap);
                self.pending_undo = false;
            }
        }
        applied
    }

    /// Apply one brush dab using the active tool, returning `true` if the dab was applied.
    ///
    /// For [`FlowBrushTool::Flow`], velocity is updated only when `prev` is present
    /// and the drag delta exceeds `0.5` grid pixels so stationary clicks never inject flow.
    pub fn paint_stroke_step(&mut self, x: f32, y: f32, prev: Option<(f32, f32)>) -> bool {
        let flow_dir = flow_dir_from_prev(x, y, prev);
        if self.tool == FlowBrushTool::Flow && flow_dir.is_none() {
            return false;
        }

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
                if d2 > r2 {
                    continue;
                }
                let falloff = (1.0 - (d2 / r2).sqrt()).clamp(0.0, 1.0);
                let cell = &mut self.grid[py * w + px];
                match self.tool {
                    FlowBrushTool::Flow => {
                        if let Some((vx, vy)) = flow_dir {
                            cell[0] = (cell[0] * (1.0 - falloff) + vx * falloff).clamp(-1.0, 1.0);
                            cell[1] = (cell[1] * (1.0 - falloff) + vy * falloff).clamp(-1.0, 1.0);
                            cell[3] = cell[3].max((falloff * 0.75).clamp(0.0, 1.0));
                        }
                    }
                    FlowBrushTool::AddMask => {
                        cell[3] = (cell[3] + falloff * 0.70).clamp(0.0, 1.0);
                    }
                    FlowBrushTool::Foam => {
                        cell[2] = (cell[2] + falloff * 0.45).clamp(0.0, 1.0);
                        if cell[3] < 0.04 {
                            cell[3] = (falloff * 0.78).clamp(0.0, 1.0);
                        }
                    }
                    FlowBrushTool::Erase => {
                        cell[3] = (cell[3] - falloff * 0.85).clamp(0.0, 1.0);
                        if cell[3] < 0.02 {
                            cell[0] = 0.0;
                            cell[1] = 0.0;
                            cell[2] = 0.0;
                        }
                    }
                }
            }
        }
        self.dirty_tex = true;
        true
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
                let [_vx, _vy, turb, mask] = self.grid[idx];
                if mask > 0.04 {
                    let r = (20.0 + turb * 217.0).clamp(0.0, 255.0);
                    let g = (145.0 + turb * 89.0).clamp(0.0, 255.0);
                    let b = 225.0;
                    let a = (mask * 0.42).clamp(0.0, 0.72);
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

fn flow_dir_from_prev(x: f32, y: f32, prev: Option<(f32, f32)>) -> Option<(f32, f32)> {
    let (lx, ly) = prev?;
    let dx = x - lx;
    let dy = y - ly;
    let len = dx.hypot(dy);
    (len > 0.5).then_some((dx / len, dy / len))
}

fn clamped_flow_dims(width: u32, height: u32) -> (u32, u32) {
    let pw = width.max(1) as f32;
    let ph = height.max(1) as f32;
    let scale = (MAX_FLOW_EDGE as f32 / pw.max(ph)).min(1.0);
    let w = (pw * scale)
        .round()
        .clamp(MIN_FLOW_EDGE as f32, MAX_FLOW_EDGE as f32) as u32;
    let h = (ph * scale)
        .round()
        .clamp(MIN_FLOW_EDGE as f32, MAX_FLOW_EDGE as f32) as u32;
    (w, h)
}

fn draw_flow_arrows(painter: &egui::Painter, rect: Rect, state: &FlowBrushState) {
    let w = state.width as usize;
    let h = state.height as usize;
    if w == 0 || h == 0 {
        return;
    }
    let step = ((w.min(h) as f32 / 18.0).round() as usize).max(24);
    let scale_x = rect.width() / state.width as f32;
    let scale_y = rect.height() / state.height as f32;
    let screen_step = step as f32 * scale_x.min(scale_y);
    let color = Color32::from_rgba_unmultiplied(56, 189, 248, 230);
    let stroke = Stroke::new(1.6, color);
    let head = (screen_step * 0.22).clamp(3.5, 6.0);
    let clipped = painter.with_clip_rect(rect);

    let mut gy = step / 2;
    while gy < h {
        let mut gx = step / 2;
        while gx < w {
            let [vx, vy, _turb, mask] = state.grid[gy * w + gx];
            let mag = vx.hypot(vy);
            if mask > 0.05 && mag > 0.1 {
                let len = (mag * screen_step * 0.48).min(screen_step * 0.44);
                let start = Pos2::new(
                    rect.left() + (gx as f32 + 0.5) * scale_x,
                    rect.top() + (gy as f32 + 0.5) * scale_y,
                );
                let ux = vx / mag;
                let uy = vy / mag;
                let end = Pos2::new(start.x + ux * len, start.y + uy * len);
                clipped.line_segment([start, end], stroke);
                let ang = uy.atan2(ux);
                let p1 = Pos2::new(
                    end.x - head * (ang - 0.55).cos(),
                    end.y - head * (ang - 0.55).sin(),
                );
                let p2 = Pos2::new(
                    end.x - head * (ang + 0.55).cos(),
                    end.y - head * (ang + 0.55).sin(),
                );
                clipped.add(Shape::convex_polygon(
                    vec![end, p1, p2],
                    color,
                    Stroke::NONE,
                ));
            }
            gx += step;
        }
        gy += step;
    }
}

/// Actions returned from the Flow Brush modal to the studio app.
#[derive(Debug, Default)]
pub struct FlowBrushActions {
    pub save_flow_map: bool,
    pub trigger_ai_flow: bool,
    pub water_changed: bool,
}

/// Fit the Flow Brush canvas uniformly inside `(clamp(available_width, 240, 680), 440)`.
pub fn fit_flow_canvas_size(available_width: f32, aspect: f32) -> (f32, f32) {
    let max_w = available_width.clamp(240.0, 680.0);
    let max_h = 440.0_f32;
    if max_w / aspect > max_h {
        ((max_h * aspect).max(160.0), max_h)
    } else {
        (max_w, (max_w / aspect).max(160.0))
    }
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
        .default_width(720.0)
        .frame(
            EguiFrame::new()
                .fill(pal.panel)
                .stroke(Stroke::new(1.0, pal.border_strong))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.tool, FlowBrushTool::Flow, "Flow Dir");
                ui.selectable_value(&mut state.tool, FlowBrushTool::AddMask, "Add Mask");
                ui.selectable_value(&mut state.tool, FlowBrushTool::Foam, "Foam");
                ui.selectable_value(&mut state.tool, FlowBrushTool::Erase, "Erase Mask");
                ui.separator();
                ui.label("Radius");
                ui.add(egui::Slider::new(&mut state.brush_radius, 4.0..=96.0).suffix(" px"));
                ui.separator();
                if ui
                    .add_enabled(state.can_undo(), egui::Button::new("Undo"))
                    .clicked()
                {
                    state.undo();
                }
                if ui.button("Reset").clicked() {
                    state.reset();
                }
            });
            ui.add_space(6.0);

            let aspect = state.width as f32 / state.height.max(1) as f32;
            let (draw_w, draw_h) = fit_flow_canvas_size(ui.available_width(), aspect);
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
            draw_flow_arrows(ui.painter(), rect, state);
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }
            let pointer_to_grid = |pos: Pos2| {
                let gx = ((pos.x - rect.left()) / rect.width().max(1.0)) * state.width as f32;
                let gy = ((pos.y - rect.top()) / rect.height().max(1.0)) * state.height as f32;
                (gx, gy)
            };
            if resp.drag_started_by(PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let (gx, gy) = pointer_to_grid(pos);
                    state.begin_stroke(gx, gy);
                }
            } else if resp.dragged_by(PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let (gx, gy) = pointer_to_grid(pos);
                    state.continue_stroke(gx, gy);
                }
            } else if resp.clicked_by(PointerButton::Primary) && state.tool != FlowBrushTool::Flow {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let (gx, gy) = pointer_to_grid(pos);
                    state.begin_stroke(gx, gy);
                    state.end_stroke();
                }
            } else {
                state.end_stroke();
            }

            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Preset");
                for &(preset_id, label) in WATER_PRESETS {
                    if ui
                        .selectable_label(water.preset == preset_id, label)
                        .clicked()
                    {
                        water.preset = preset_id.to_string();
                        water.enabled = true;
                        actions.water_changed = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Speed");
                if ui
                    .add(
                        egui::Slider::new(&mut water.speed, 1.0..=4.0)
                            .step_by(1.0)
                            .suffix("×"),
                    )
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
                    mist.enabled = mist.density > 0.0;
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
