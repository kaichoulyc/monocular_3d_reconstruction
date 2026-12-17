//! Interactive 2D subject mask editor state, brush strokes, undo stack, and preview rendering.

use std::collections::VecDeque;

use splat_core::{GrayImage, MaskSettings, RgbImage};

/// Maximum number of undo snapshots retained by [`MaskEditorState`].
pub const MAX_UNDO_STEPS: usize = 20;

const DEFAULT_BRUSH_SIZE: f32 = 24.0;
const MIN_BRUSH_SIZE: f32 = 1.0;
const MAX_BRUSH_SIZE: f32 = 200.0;

/// Active brush operation in the 2D Mask Editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskTool {
    Add,
    Erase,
}

/// Preview visualization mode for the 2D Mask Editor canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskView {
    Overlay,
    Cutout,
}

/// Clamp `edge_grow` to `[-10, 10]` and `edge_feather` to `[0, 10]`, matching `web/mask_editor.js`.
pub fn clamp_edge_params(grow: i32, feather: i32) -> (i32, i32) {
    (grow.clamp(-10, 10), feather.clamp(0, 10))
}

/// Apply a circular brush dab (`255` for `Add`, `0` for `Erase`) onto a row-major 8-bit alpha slice.
pub fn apply_brush_stroke(
    alpha: &mut [u8],
    width: u32,
    height: u32,
    cx: f32,
    cy: f32,
    radius: f32,
    tool: MaskTool,
) {
    if width == 0 || height == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if alpha.len() < w * h {
        return;
    }

    let value = match tool {
        MaskTool::Add => 255u8,
        MaskTool::Erase => 0u8,
    };
    let r = radius.max(0.0);
    let r2 = r * r;

    let min_x = ((cx - r).floor() as isize).max(0);
    let max_x = ((cx + r).ceil() as isize).min(w as isize - 1);
    let min_y = ((cy - r).floor() as isize).max(0);
    let max_y = ((cy + r).ceil() as isize).min(h as isize - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }

    for y in min_y..=max_y {
        let dy = y as f32 - cy;
        let row = (y as usize) * w;
        for x in min_x..=max_x {
            let dx = x as f32 - cx;
            if dx * dx + dy * dy <= r2 {
                alpha[row + x as usize] = value;
            }
        }
    }
}

/// Compute separable 1D box grow/erode and blur for responsive live 2D mask preview.
pub fn apply_edge_preview(
    alpha: &[u8],
    width: u32,
    height: u32,
    grow: i32,
    feather: i32,
) -> Vec<u8> {
    let (g, f) = clamp_edge_params(grow, feather);
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || alpha.len() < w * h || (g == 0 && f == 0) {
        return alpha.to_vec();
    }

    let mut current = alpha[..w * h].to_vec();
    if g != 0 {
        let r = g.unsigned_abs() as usize;
        let dilate = g > 0;
        let horiz = morph_1d_horizontal(&current, w, h, r, dilate);
        current = morph_1d_vertical(&horiz, w, h, r, dilate);
    }
    if f > 0 {
        let r = f as usize;
        let horiz = blur_1d_horizontal(&current, w, h, r);
        current = blur_1d_vertical(&horiz, w, h, r);
    }
    current
}

fn morph_1d_horizontal(src: &[u8], w: usize, h: usize, radius: usize, dilate: bool) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        let src_row = &src[row..row + w];
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let slice = &src_row[x0..=x1];
            dst[row + x] = if dilate {
                slice.iter().copied().max().unwrap_or(0)
            } else {
                slice.iter().copied().min().unwrap_or(255)
            };
        }
    }
    dst
}

fn morph_1d_vertical(src: &[u8], w: usize, h: usize, radius: usize, dilate: bool) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        let dst_row = y * w;
        for x in 0..w {
            let mut best = if dilate { 0u8 } else { 255u8 };
            for sy in y0..=y1 {
                let val = src[sy * w + x];
                if dilate {
                    if val > best {
                        best = val;
                    }
                } else if val < best {
                    best = val;
                }
            }
            dst[dst_row + x] = best;
        }
    }
    dst
}

fn blur_1d_horizontal(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let win = (radius * 2 + 1) as u32;
    let half = win / 2;
    for y in 0..h {
        let row = y * w;
        let src_row = &src[row..row + w];
        let mut sum = u32::from(src_row[0]) * (radius as u32 + 1);
        for k in 1..=radius {
            sum += u32::from(src_row[k.min(w - 1)]);
        }
        for x in 0..w {
            dst[row + x] = ((sum + half) / win).min(255) as u8;
            let out_idx = x.saturating_sub(radius);
            let in_idx = (x + radius + 1).min(w - 1);
            sum = sum + u32::from(src_row[in_idx]) - u32::from(src_row[out_idx]);
        }
    }
    dst
}

fn blur_1d_vertical(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let win = (radius * 2 + 1) as u32;
    let half = win / 2;
    let mut sums = vec![0u32; w];
    for x in 0..w {
        let mut acc = u32::from(src[x]) * (radius as u32 + 1);
        for k in 1..=radius {
            let sy = k.min(h - 1);
            acc += u32::from(src[sy * w + x]);
        }
        sums[x] = acc;
    }

    for y in 0..h {
        let dst_row = y * w;
        for (x, &sum) in sums.iter().enumerate() {
            dst[dst_row + x] = ((sum + half) / win).min(255) as u8;
        }
        let out_y = y.saturating_sub(radius);
        let in_y = (y + radius + 1).min(h - 1);
        let out_row = out_y * w;
        let in_row = in_y * w;
        for x in 0..w {
            sums[x] = sums[x] + u32::from(src[in_row + x]) - u32::from(src[out_row + x]);
        }
    }
    dst
}

/// Interactive state for the 2D subject mask editor.
#[derive(Debug, Clone)]
pub struct MaskEditorState {
    photo: RgbImage,
    initial_alpha: Vec<u8>,
    working_alpha: Vec<u8>,
    undo_stack: VecDeque<Vec<u8>>,
    tool: MaskTool,
    view: MaskView,
    brush_size: f32,
    edge_grow: i32,
    edge_feather: i32,
    inpaint_bg: bool,
    dirty: bool,
    drawing: bool,
    last_pt: Option<(f32, f32)>,
    pub hover_pt: Option<(f32, f32)>,
    cached_rgba: Option<Vec<u8>>,
    preview_revision: u64,
}

impl MaskEditorState {
    /// Construct a new 2D mask editor over `photo` and initial BiRefNet `initial_alpha`.
    pub fn new(photo: RgbImage, initial_alpha: GrayImage) -> Self {
        let expected = (photo.width as usize) * (photo.height as usize);
        let mut alpha = initial_alpha.data;
        if alpha.len() != expected {
            alpha.resize(expected, 0);
        }
        Self {
            photo,
            initial_alpha: alpha.clone(),
            working_alpha: alpha,
            undo_stack: VecDeque::with_capacity(MAX_UNDO_STEPS),
            tool: MaskTool::Add,
            view: MaskView::Overlay,
            brush_size: DEFAULT_BRUSH_SIZE,
            edge_grow: 0,
            edge_feather: 1,
            inpaint_bg: true,
            dirty: false,
            drawing: false,
            last_pt: None,
            hover_pt: None,
            cached_rgba: None,
            preview_revision: 1,
        }
    }

    /// Source image width in pixels.
    pub fn width(&self) -> u32 {
        self.photo.width
    }

    /// Source image height in pixels.
    pub fn height(&self) -> u32 {
        self.photo.height
    }

    /// Active brush tool (`Add` or `Erase`).
    pub fn tool(&self) -> MaskTool {
        self.tool
    }

    /// Switch the active brush tool.
    pub fn set_tool(&mut self, tool: MaskTool) {
        self.tool = tool;
    }

    /// Active mask preview mode (`Overlay` or `Cutout`).
    pub fn view(&self) -> MaskView {
        self.view
    }

    /// Switch the preview visualization mode.
    pub fn set_view(&mut self, view: MaskView) {
        if self.view != view {
            self.view = view;
            self.invalidate_cache();
        }
    }

    /// Current brush diameter in image pixels.
    pub fn brush_size(&self) -> f32 {
        self.brush_size
    }

    /// Set brush diameter clamped to `[1.0, 200.0]`.
    pub fn set_brush_size(&mut self, px: f32) {
        self.brush_size = if px.is_finite() {
            px.clamp(MIN_BRUSH_SIZE, MAX_BRUSH_SIZE)
        } else {
            DEFAULT_BRUSH_SIZE
        };
    }

    /// Current morphological grow/erode radius in `[-10, 10]`.
    pub fn edge_grow(&self) -> i32 {
        self.edge_grow
    }

    /// Current Gaussian/box softness radius in `[0, 10]`.
    pub fn edge_feather(&self) -> i32 {
        self.edge_feather
    }

    /// Update edge grow and feather parameters (clamped to `[-10, 10]` and `[0, 10]`).
    pub fn set_edge_params(&mut self, grow: i32, feather: i32) {
        let (clamped_grow, clamped_feather) = clamp_edge_params(grow, feather);
        if self.edge_grow != clamped_grow || self.edge_feather != clamped_feather {
            self.edge_grow = clamped_grow;
            self.edge_feather = clamped_feather;
            self.invalidate_cache();
        }
    }

    /// Whether LaMa background inpainting is enabled for Phase 2.
    pub fn inpaint_bg(&self) -> bool {
        self.inpaint_bg
    }

    /// Toggle LaMa background inpainting for Phase 2.
    pub fn set_inpaint_bg(&mut self, inpaint: bool) {
        self.inpaint_bg = inpaint;
    }

    /// Build [`MaskSettings`] matching the current edge and inpaint controls.
    pub fn mask_settings(&self) -> MaskSettings {
        MaskSettings::new(self.edge_grow, self.edge_feather, self.inpaint_bg)
    }

    /// Returns `true` if the user has painted edits relative to the initial auto-mask.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns `true` if at least one undo snapshot is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Number of stored undo steps (at most `20`).
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Borrow the working 8-bit mask alpha buffer.
    pub fn working_alpha(&self) -> &[u8] {
        &self.working_alpha
    }

    /// Borrow the initial BiRefNet 8-bit mask alpha buffer.
    pub fn initial_alpha(&self) -> &[u8] {
        &self.initial_alpha
    }

    /// Borrow the underlying RGB source image.
    pub fn photo(&self) -> &RgbImage {
        &self.photo
    }

    /// Monotonically increasing revision incremented whenever preview RGBA pixels change.
    pub fn preview_revision(&self) -> u64 {
        self.preview_revision
    }

    /// Start a pointer drag stroke at image coordinates `(x, y)`, pushing an undo snapshot.
    pub fn begin_stroke(&mut self, x: f32, y: f32) {
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(self.working_alpha.clone());
        self.drawing = true;
        self.last_pt = Some((x, y));
        self.paint_at(x, y);
        self.dirty = true;
        self.invalidate_cache();
    }

    /// Continue an active stroke from the last position to `(x, y)`.
    pub fn stroke_to(&mut self, x: f32, y: f32) {
        if !self.drawing {
            return;
        }
        let prev = self.last_pt.unwrap_or((x, y));
        let dx = x - prev.0;
        let dy = y - prev.1;
        let dist = dx.hypot(dy);
        let radius = (self.brush_size * 0.5).max(0.5);
        let step = (radius * 0.35).max(1.0);
        let steps = ((dist / step).ceil() as usize).max(1);
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            self.paint_at(prev.0 + dx * t, prev.1 + dy * t);
        }
        self.last_pt = Some((x, y));
        self.invalidate_cache();
    }

    /// End the active pointer drag stroke.
    pub fn end_stroke(&mut self) {
        self.drawing = false;
        self.last_pt = None;
    }

    /// Apply a complete atomic stroke segment from `from` to `to` (pushes 1 undo step).
    pub fn apply_stroke_segment(&mut self, from: (f32, f32), to: (f32, f32)) {
        self.begin_stroke(from.0, from.1);
        if (to.0 - from.0).abs() > f32::EPSILON || (to.1 - from.1).abs() > f32::EPSILON {
            self.stroke_to(to.0, to.1);
        }
        self.end_stroke();
    }

    /// Undo the most recent stroke, returning `false` when the undo stack is empty.
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop_back() else {
            return false;
        };
        self.working_alpha = prev;
        self.drawing = false;
        self.last_pt = None;
        self.dirty = !self.undo_stack.is_empty() || self.working_alpha != self.initial_alpha;
        self.invalidate_cache();
        true
    }

    /// Restore the initial BiRefNet mask and clear undo history.
    pub fn reset(&mut self) {
        self.working_alpha = self.initial_alpha.clone();
        self.undo_stack.clear();
        self.dirty = false;
        self.drawing = false;
        self.last_pt = None;
        self.invalidate_cache();
    }

    /// Export the un-feathered working mask as a [`GrayImage`] ready for Phase 2 post-processing.
    pub fn export_mask(&self) -> GrayImage {
        GrayImage {
            width: self.photo.width,
            height: self.photo.height,
            data: self.working_alpha.clone(),
        }
    }

    /// Render (or return cached) RGBA8 preview pixels for the current `view` and edge parameters.
    pub fn render_preview_rgba(&mut self) -> &[u8] {
        if self.cached_rgba.is_none() {
            let w = self.photo.width;
            let h = self.photo.height;
            let display_alpha =
                apply_edge_preview(&self.working_alpha, w, h, self.edge_grow, self.edge_feather);
            let n = (w as usize) * (h as usize);
            let mut out = vec![0u8; n * 4];
            let src = &self.photo.data;

            match self.view {
                MaskView::Cutout => {
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            let i = y * w as usize + x;
                            let rgb_off = i * 3;
                            let rgba_off = i * 4;
                            let a = f32::from(display_alpha[i]) / 255.0;
                            let checker = if (((x >> 4) + (y >> 4)) & 1) != 0 {
                                36.0_f32
                            } else {
                                52.0_f32
                            };
                            let inv = 1.0 - a;
                            out[rgba_off] =
                                (f32::from(src[rgb_off]) * a + checker * inv).round() as u8;
                            out[rgba_off + 1] =
                                (f32::from(src[rgb_off + 1]) * a + checker * inv).round() as u8;
                            out[rgba_off + 2] =
                                (f32::from(src[rgb_off + 2]) * a + checker * inv).round() as u8;
                            out[rgba_off + 3] = 255;
                        }
                    }
                }
                MaskView::Overlay => {
                    for (i, &alpha_u8) in display_alpha.iter().enumerate() {
                        let rgb_off = i * 3;
                        let rgba_off = i * 4;
                        let a = f32::from(alpha_u8) / 255.0;
                        let tint = (1.0 - a) * 0.58;
                        let keep = 1.0 - tint;
                        out[rgba_off] =
                            (f32::from(src[rgb_off]) * keep + 165.0 * tint).round() as u8;
                        out[rgba_off + 1] =
                            (f32::from(src[rgb_off + 1]) * keep + 28.0 * tint).round() as u8;
                        out[rgba_off + 2] =
                            (f32::from(src[rgb_off + 2]) * keep + 46.0 * tint).round() as u8;
                        out[rgba_off + 3] = 255;
                    }
                }
            }
            self.cached_rgba = Some(out);
        }
        self.cached_rgba.as_deref().unwrap_or(&[])
    }

    fn paint_at(&mut self, x: f32, y: f32) {
        let radius = (self.brush_size * 0.5).max(0.5);
        apply_brush_stroke(
            &mut self.working_alpha,
            self.photo.width,
            self.photo.height,
            x,
            y,
            radius,
            self.tool,
        );
    }

    fn invalidate_cache(&mut self) {
        self.cached_rgba = None;
        self.preview_revision = self.preview_revision.wrapping_add(1);
    }
}
