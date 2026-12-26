//! Interactive 2D subject mask editor state, brush strokes, undo stack, and preview rendering.

use std::collections::VecDeque;

use splat_core::{GrayImage, MaskSettings, RgbImage, MAX_EDGE_FEATHER};

/// Maximum number of undo snapshots retained by [`MaskEditorState`].
pub const MAX_UNDO_STEPS: usize = 20;

/// Maximum edge length in pixels for interactive 2D mask and UI preview textures.
pub const MAX_PREVIEW_EDGE: u32 = 2048;

const DEFAULT_BRUSH_SIZE: f32 = 24.0;
const MIN_BRUSH_SIZE: f32 = 1.0;
const MAX_BRUSH_SIZE: f32 = 200.0;
const MAX_DEFOCUS_PREVIEW_EDGE: u32 = 512;

/// Active brush operation in the 2D Mask Editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskTool {
    Add,
    Erase,
}

/// Interactive tool mode (`Brush` painting vs. `SAM 3` two-step select-then-apply).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MaskInteractionMode {
    #[default]
    Brush,
    Sam,
}

/// Two-step SAM 3 mask application action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamApplyAction {
    Add,
    Remove,
    Replace,
}

/// Point prompt pinned in image pixel coordinates for SAM 3 selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamPoint {
    pub x: f32,
    pub y: f32,
    /// `1` = Pick (positive), `0` = Trim (negative).
    pub label: i32,
}

/// Preview visualization mode for the 2D Mask Editor canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskView {
    Overlay,
    Cutout,
    Defocus,
}

/// Clamp `edge_grow` to `[-10, 10]` and `edge_feather` to `[0, 30]`, matching `web/mask_editor.js`.
pub fn clamp_edge_params(grow: i32, feather: i32) -> (i32, i32) {
    (grow.clamp(-10, 10), feather.clamp(0, MAX_EDGE_FEATHER))
}

/// Compute aspect-preserving `(width, height)` clamped so `max(w, h) <= max_edge`.
pub fn compute_preview_dims(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    if width == 0 || height == 0 || max_edge == 0 {
        return (width, height);
    }
    let longest = width.max(height);
    if longest <= max_edge {
        return (width, height);
    }
    let scale = f64::from(max_edge) / f64::from(longest);
    let dst_w = ((f64::from(width) * scale).round() as u32).clamp(1, max_edge);
    let dst_h = ((f64::from(height) * scale).round() as u32).clamp(1, max_edge);
    (dst_w, dst_h)
}

/// Downscale an [`RgbImage`] so its longest edge is at most `max_edge` pixels.
pub fn downscale_rgb_preview(rgb: &RgbImage, max_edge: u32) -> RgbImage {
    let (dst_w, dst_h) = compute_preview_dims(rgb.width, rgb.height, max_edge);
    let sw = rgb.width as usize;
    let sh = rgb.height as usize;
    if (dst_w, dst_h) == (rgb.width, rgb.height) || sw == 0 || sh == 0 {
        return rgb.clone();
    }
    if rgb.data.len() < sw * sh * 3 {
        return RgbImage {
            width: 0,
            height: 0,
            data: Vec::new(),
        };
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut data = Vec::with_capacity(dw * dh * 3);
    for dy in 0..dh {
        let sy = ((dy * sh) / dh).min(sh - 1);
        let row = sy * sw;
        for dx in 0..dw {
            let sx = ((dx * sw) / dw).min(sw - 1);
            let idx = (row + sx) * 3;
            data.extend_from_slice(&rgb.data[idx..idx + 3]);
        }
    }
    RgbImage {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn downsample_alpha_into(src: &[u8], sw: u32, sh: u32, dst: &mut [u8], pw: u32, ph: u32) {
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    let pw_u = pw as usize;
    let ph_u = ph as usize;
    if sw_u == 0
        || sh_u == 0
        || pw_u == 0
        || ph_u == 0
        || src.len() < sw_u * sh_u
        || dst.len() < pw_u * ph_u
    {
        return;
    }
    for dy in 0..ph_u {
        let sy = ((dy * sh_u) / ph_u).min(sh_u - 1);
        let src_row = sy * sw_u;
        let dst_row = dy * pw_u;
        for dx in 0..pw_u {
            let sx = ((dx * sw_u) / pw_u).min(sw_u - 1);
            dst[dst_row + dx] = src[src_row + sx];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_proxy_brush_region(
    working_alpha: &[u8],
    sw: u32,
    sh: u32,
    proxy: &mut [u8],
    pw: u32,
    ph: u32,
    cx: f32,
    cy: f32,
    radius: f32,
) {
    if sw == 0 || sh == 0 || pw == 0 || ph == 0 || !cx.is_finite() || !cy.is_finite() {
        return;
    }
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    let pw_u = pw as usize;
    let ph_u = ph as usize;
    if working_alpha.len() < sw_u * sh_u || proxy.len() < pw_u * ph_u {
        return;
    }
    let r = radius.max(0.0);
    let min_x = ((cx - r).floor() as isize).max(0) as usize;
    let max_x = ((cx + r).ceil() as isize).min(sw as isize - 1);
    let min_y = ((cy - r).floor() as isize).max(0) as usize;
    let max_y = ((cy + r).ceil() as isize).min(sh as isize - 1);
    if min_x as isize > max_x || min_y as isize > max_y {
        return;
    }
    let max_x = max_x as usize;
    let max_y = max_y as usize;

    let p_min_x = ((min_x * pw_u) / sw_u).saturating_sub(1);
    let p_max_x = ((((max_x + 1) * pw_u) / sw_u) + 1).min(pw_u - 1);
    let p_min_y = ((min_y * ph_u) / sh_u).saturating_sub(1);
    let p_max_y = ((((max_y + 1) * ph_u) / sh_u) + 1).min(ph_u - 1);

    for py in p_min_y..=p_max_y {
        let sy = ((py * sh_u) / ph_u).min(sh_u - 1);
        let src_row = sy * sw_u;
        let dst_row = py * pw_u;
        for px in p_min_x..=p_max_x {
            let sx = ((px * sw_u) / pw_u).min(sw_u - 1);
            proxy[dst_row + px] = working_alpha[src_row + sx];
        }
    }
}

/// Combine multiple masks via pixelwise maximum at `(width, height)`, resizing mismatched inputs.
pub fn union_masks(masks: &[&GrayImage], width: u32, height: u32) -> GrayImage {
    let n = (width as usize) * (height as usize);
    if n == 0 {
        return GrayImage {
            width,
            height,
            data: Vec::new(),
        };
    }
    let mut out = vec![0u8; n];
    let mut resized = Vec::new();
    for mask in masks {
        let expected = (mask.width as usize) * (mask.height as usize);
        if expected == 0 || mask.data.len() < expected {
            continue;
        }
        let src = if mask.width == width && mask.height == height {
            &mask.data[..n]
        } else {
            resized.resize(n, 0);
            downsample_alpha_into(
                &mask.data,
                mask.width,
                mask.height,
                &mut resized,
                width,
                height,
            );
            &resized[..n]
        };
        for (dst, &s) in out.iter_mut().zip(src.iter()) {
            if s > *dst {
                *dst = s;
            }
        }
    }
    GrayImage {
        width,
        height,
        data: out,
    }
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
    if width == 0 || height == 0 || !cx.is_finite() || !cy.is_finite() {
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
        // Two-pass O(1) sliding-window box blur matching `web/mask_editor.js` for wide 10-30px feathers.
        let r = ((f as f32) * 0.65).round().max(1.0) as usize;
        let h1 = blur_1d_horizontal(&current, w, h, r);
        let v1 = blur_1d_vertical(&h1, w, h, r);
        let h2 = blur_1d_horizontal(&v1, w, h, r);
        current = blur_1d_vertical(&h2, w, h, r);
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
    source_width: u32,
    source_height: u32,
    preview_photo: RgbImage,
    initial_alpha: Vec<u8>,
    working_alpha: Vec<u8>,
    proxy_alpha: Option<Vec<u8>>,
    undo_stack: VecDeque<Vec<u8>>,
    tool: MaskTool,
    view: MaskView,
    brush_size: f32,
    edge_grow: i32,
    edge_feather: i32,
    defocus_strength: f32,
    inpaint_bg: bool,
    interaction_mode: MaskInteractionMode,
    sam_click_label: i32,
    sam_points: Vec<SamPoint>,
    sam_preview_alpha: Option<Vec<u8>>,
    sam_hover_action: Option<SamApplyAction>,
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
        Self::from_parts(&photo, initial_alpha.data)
    }

    /// Construct a new 2D mask editor by borrowing `photo` and `initial_alpha`, avoiding
    /// retaining a full-resolution RGB clone when building the `<= 2048px` preview proxy.
    pub fn from_source(photo: &RgbImage, initial_alpha: &GrayImage) -> Self {
        Self::from_parts(photo, initial_alpha.data.clone())
    }

    fn from_parts(photo: &RgbImage, mut alpha: Vec<u8>) -> Self {
        let source_width = photo.width;
        let source_height = photo.height;
        let expected = (source_width as usize) * (source_height as usize);
        if alpha.len() != expected {
            alpha.resize(expected, 0);
        }
        let preview_photo = downscale_rgb_preview(photo, MAX_PREVIEW_EDGE);
        let proxy_alpha = if (preview_photo.width, preview_photo.height)
            != (source_width, source_height)
            && preview_photo.width > 0
            && preview_photo.height > 0
        {
            let mut proxy =
                vec![0u8; (preview_photo.width as usize) * (preview_photo.height as usize)];
            downsample_alpha_into(
                &alpha,
                source_width,
                source_height,
                &mut proxy,
                preview_photo.width,
                preview_photo.height,
            );
            Some(proxy)
        } else {
            None
        };
        Self {
            source_width,
            source_height,
            preview_photo,
            initial_alpha: alpha.clone(),
            working_alpha: alpha,
            proxy_alpha,
            undo_stack: VecDeque::with_capacity(MAX_UNDO_STEPS),
            tool: MaskTool::Add,
            view: MaskView::Overlay,
            brush_size: DEFAULT_BRUSH_SIZE,
            edge_grow: 0,
            edge_feather: 1,
            defocus_strength: 0.5,
            inpaint_bg: true,
            interaction_mode: MaskInteractionMode::Brush,
            sam_click_label: 1,
            sam_points: Vec::new(),
            sam_preview_alpha: None,
            sam_hover_action: None,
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
        self.source_width
    }

    /// Source image height in pixels.
    pub fn height(&self) -> u32 {
        self.source_height
    }

    /// Preview proxy dimensions `(width, height)`, clamped to `<= 2048px`.
    pub fn preview_dims(&self) -> (u32, u32) {
        (self.preview_photo.width, self.preview_photo.height)
    }

    /// Borrow the downscaled (`<= 2048px`) RGB image used for interactive mask previews.
    pub fn preview_photo(&self) -> &RgbImage {
        &self.preview_photo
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

    /// Current Gaussian/box softness radius in `[0, 30]`.
    pub fn edge_feather(&self) -> i32 {
        self.edge_feather
    }

    /// Update edge grow and feather parameters (clamped to `[-10, 10]` and `[0, 30]`).
    pub fn set_edge_params(&mut self, grow: i32, feather: i32) {
        let (clamped_grow, clamped_feather) = clamp_edge_params(grow, feather);
        if self.edge_grow != clamped_grow || self.edge_feather != clamped_feather {
            self.edge_grow = clamped_grow;
            self.edge_feather = clamped_feather;
            self.invalidate_cache();
        }
    }

    /// Current background defocus strength in `[0.0, 1.0]`.
    pub fn defocus_strength(&self) -> f32 {
        self.defocus_strength
    }

    /// Update background defocus strength clamped to `[0.0, 1.0]`.
    pub fn set_defocus_strength(&mut self, strength: f32) {
        let s = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if (self.defocus_strength - s).abs() > 1e-4 {
            self.defocus_strength = s;
            if self.view == MaskView::Defocus {
                self.invalidate_cache();
            }
        }
    }

    pub fn interaction_mode(&self) -> MaskInteractionMode {
        self.interaction_mode
    }

    pub fn set_interaction_mode(&mut self, mode: MaskInteractionMode) {
        if self.interaction_mode != mode {
            self.interaction_mode = mode;
            self.invalidate_cache();
        }
    }

    pub fn sam_click_label(&self) -> i32 {
        self.sam_click_label
    }

    pub fn set_sam_click_label(&mut self, label: i32) {
        self.sam_click_label = if label == 0 { 0 } else { 1 };
    }

    pub fn sam_points(&self) -> &[SamPoint] {
        &self.sam_points
    }

    pub fn add_sam_point(&mut self, x: f32, y: f32, label: i32) {
        self.sam_points.push(SamPoint {
            x: x.clamp(0.0, (self.source_width.saturating_sub(1)) as f32),
            y: y.clamp(0.0, (self.source_height.saturating_sub(1)) as f32),
            label: if label == 0 { 0 } else { 1 },
        });
        self.invalidate_cache();
    }

    pub fn undo_sam_point(&mut self) -> bool {
        let popped = self.sam_points.pop().is_some();
        if popped {
            if self.sam_points.is_empty() {
                self.sam_preview_alpha = None;
                self.sam_hover_action = None;
            }
            self.invalidate_cache();
        }
        popped
    }

    /// Return the index of the closest SAM pin within `radius_px`, or `None`.
    pub fn find_sam_point_near(&self, x: f32, y: f32, radius_px: f32) -> Option<usize> {
        if !x.is_finite() || !y.is_finite() || !radius_px.is_finite() || radius_px < 0.0 {
            return None;
        }
        let r2 = radius_px * radius_px;
        let mut best: Option<(usize, f32)> = None;
        for (i, sp) in self.sam_points.iter().enumerate() {
            let dx = sp.x - x;
            let dy = sp.y - y;
            let d2 = dx * dx + dy * dy;
            if d2 <= r2 && best.is_none_or(|(_, best_d2)| d2 < best_d2) {
                best = Some((i, d2));
            }
        }
        best.map(|(i, _)| i)
    }

    /// Remove the SAM pin at `idx`, clearing preview and hover state if no pins remain.
    pub fn remove_sam_point(&mut self, idx: usize) -> bool {
        if idx >= self.sam_points.len() {
            return false;
        }
        self.sam_points.remove(idx);
        if self.sam_points.is_empty() {
            self.sam_preview_alpha = None;
            self.sam_hover_action = None;
        }
        self.invalidate_cache();
        true
    }

    /// Clear only the active SAM selection preview and hover action, keeping placed pins intact.
    pub fn clear_sam_preview(&mut self) {
        if self.sam_preview_alpha.is_some() || self.sam_hover_action.is_some() {
            self.sam_preview_alpha = None;
            self.sam_hover_action = None;
            self.invalidate_cache();
        }
    }

    pub fn has_sam_preview(&self) -> bool {
        self.sam_preview_alpha.is_some()
    }

    pub fn set_sam_preview(&mut self, mask: GrayImage) {
        let expected = (self.source_width as usize) * (self.source_height as usize);
        let mut data = mask.data;
        if mask.width != self.source_width || mask.height != self.source_height {
            let sw = mask.width.max(1) as usize;
            let sh = mask.height.max(1) as usize;
            let dw = self.source_width.max(1) as usize;
            let dh = self.source_height.max(1) as usize;
            let mut resized = vec![0u8; expected];
            for dy in 0..dh {
                let sy = ((dy * sh) / dh).min(sh - 1);
                for dx in 0..dw {
                    let sx = ((dx * sw) / dw).min(sw - 1);
                    resized[dy * dw + dx] = data.get(sy * sw + sx).copied().unwrap_or(0);
                }
            }
            data = resized;
        }
        if data.len() == expected {
            self.sam_preview_alpha = Some(data);
            self.invalidate_cache();
        }
    }

    pub fn set_sam_hover_action(&mut self, action: Option<SamApplyAction>) {
        if self.sam_hover_action != action {
            self.sam_hover_action = action;
            self.invalidate_cache();
        }
    }

    pub fn clear_sam(&mut self) {
        if !self.sam_points.is_empty()
            || self.sam_preview_alpha.is_some()
            || self.sam_hover_action.is_some()
        {
            self.sam_points.clear();
            self.sam_preview_alpha = None;
            self.sam_hover_action = None;
            self.invalidate_cache();
        }
    }

    /// Commit the active two-step SAM 3 selection preview onto the working mask as one undo step.
    pub fn apply_sam_preview(&mut self, action: SamApplyAction) -> bool {
        let Some(sel) = self.sam_preview_alpha.take() else {
            return false;
        };
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(self.working_alpha.clone());
        match action {
            SamApplyAction::Add => {
                for (dst, &s) in self.working_alpha.iter_mut().zip(sel.iter()) {
                    if s > *dst {
                        *dst = s;
                    }
                }
            }
            SamApplyAction::Remove => {
                for (dst, &s) in self.working_alpha.iter_mut().zip(sel.iter()) {
                    let inv = 255u8.saturating_sub(s);
                    *dst = ((u16::from(*dst) * u16::from(inv)) / 255) as u8;
                }
            }
            SamApplyAction::Replace => {
                self.working_alpha = sel;
            }
        }
        self.sam_points.clear();
        self.sam_hover_action = None;
        self.dirty = true;
        self.refresh_proxy_alpha();
        self.invalidate_cache();
        true
    }

    /// Replace the working mask atomically as a single undo step (used by BiRefNet edge refine).
    pub fn replace_working_mask(&mut self, new_mask: GrayImage) -> bool {
        let expected = (self.source_width as usize) * (self.source_height as usize);
        if new_mask.width != self.source_width
            || new_mask.height != self.source_height
            || new_mask.data.len() != expected
        {
            return false;
        }
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(self.working_alpha.clone());
        self.working_alpha = new_mask.data;
        self.dirty = true;
        self.refresh_proxy_alpha();
        self.invalidate_cache();
        true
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
        self.refresh_proxy_alpha();
        self.invalidate_cache();
        true
    }

    /// Restore the initial BiRefNet mask, clear undo/SAM state, and reset edge/defocus controls.
    pub fn reset(&mut self) {
        self.working_alpha = self.initial_alpha.clone();
        self.undo_stack.clear();
        self.sam_points.clear();
        self.sam_preview_alpha = None;
        self.sam_hover_action = None;
        self.edge_grow = 0;
        self.edge_feather = 1;
        self.defocus_strength = 0.5;
        self.dirty = false;
        self.drawing = false;
        self.last_pt = None;
        self.refresh_proxy_alpha();
        self.invalidate_cache();
    }

    /// Export the un-feathered working mask as a [`GrayImage`] ready for Phase 2 post-processing.
    pub fn export_mask(&self) -> GrayImage {
        GrayImage {
            width: self.source_width,
            height: self.source_height,
            data: self.working_alpha.clone(),
        }
    }

    /// Render (or return cached) RGBA8 preview pixels (at `preview_dims()`) for the current `view` and edge parameters.
    pub fn render_preview_rgba(&mut self) -> &[u8] {
        if self.cached_rgba.is_none() {
            let w = self.preview_photo.width;
            let h = self.preview_photo.height;
            let n = (w as usize) * (h as usize);
            let src = &self.preview_photo.data;
            if w == 0 || h == 0 || src.len() < n * 3 {
                self.cached_rgba = Some(Vec::new());
                return self.cached_rgba.as_deref().unwrap_or(&[]);
            }
            let (proxy_grow, proxy_feather) = self.scaled_preview_edge_params();
            let sam_proxy = self.sam_preview_alpha.as_ref().map(|full| {
                if (w, h) == (self.source_width, self.source_height) {
                    full.clone()
                } else {
                    let mut p = vec![0u8; n];
                    downsample_alpha_into(
                        full,
                        self.source_width,
                        self.source_height,
                        &mut p,
                        w,
                        h,
                    );
                    p
                }
            });
            let mut base_alpha = self
                .proxy_alpha
                .as_deref()
                .unwrap_or(&self.working_alpha)
                .to_vec();

            // Apply active SAM 3 hover action before edge grow/feather preview so edits match commit.
            if let (Some(action), Some(sel)) = (self.sam_hover_action, sam_proxy.as_deref()) {
                match action {
                    SamApplyAction::Add => {
                        for (dst, &s) in base_alpha.iter_mut().zip(sel.iter()) {
                            *dst = (*dst).max(s);
                        }
                    }
                    SamApplyAction::Remove => {
                        for (dst, &s) in base_alpha.iter_mut().zip(sel.iter()) {
                            let inv = 255u8.saturating_sub(s);
                            *dst = ((u16::from(*dst) * u16::from(inv)) / 255) as u8;
                        }
                    }
                    SamApplyAction::Replace => {
                        base_alpha.copy_from_slice(sel);
                    }
                }
            }

            let display_alpha = apply_edge_preview(&base_alpha, w, h, proxy_grow, proxy_feather);
            let mut out = vec![0u8; n * 4];

            match self.view {
                MaskView::Defocus => {
                    let (dw, dh) = compute_preview_dims(w, h, MAX_DEFOCUS_PREVIEW_EDGE);
                    let small_rgb =
                        downscale_rgb_preview(&self.preview_photo, MAX_DEFOCUS_PREVIEW_EDGE);
                    let mut small_mask = vec![0u8; (dw as usize) * (dh as usize)];
                    downsample_alpha_into(&display_alpha, w, h, &mut small_mask, dw, dh);
                    let small_alpha_f32: Vec<f32> = small_mask
                        .into_iter()
                        .map(|v| f32::from(v) / 255.0)
                        .collect();
                    let blurred_bg = splat_core::compute_defocused_background(
                        &small_rgb,
                        &small_alpha_f32,
                        self.defocus_strength,
                    );
                    let wu = w as usize;
                    let hu = h as usize;
                    let dw_u = dw as usize;
                    let dh_u = dh as usize;
                    let sx_scale = dw as f64 / w as f64;
                    let sy_scale = dh as f64 / h as f64;
                    let max_sx = dw_u.saturating_sub(1);
                    let max_sy = dh_u.saturating_sub(1);
                    let mut x_coords = Vec::with_capacity(wu);
                    for x in 0..wu {
                        let sx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx as f64);
                        let ix = sx.floor() as usize;
                        let fx = (sx - ix as f64) as f32;
                        x_coords.push((ix.min(max_sx), (ix + 1).min(max_sx), fx));
                    }
                    for y in 0..hu {
                        let sy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy as f64);
                        let iy = sy.floor() as usize;
                        let fy = (sy - iy as f64) as f32;
                        let wy0 = 1.0 - fy;
                        let y0 = iy.min(max_sy) * dw_u;
                        let y1 = (iy + 1).min(max_sy) * dw_u;
                        let row_off = y * wu;
                        for (x, &(x0, x1, fx)) in x_coords.iter().enumerate() {
                            let wx0 = 1.0 - fx;
                            let p00 = (y0 + x0) * 3;
                            let p01 = (y0 + x1) * 3;
                            let p10 = (y1 + x0) * 3;
                            let p11 = (y1 + x1) * 3;
                            let bg_r = (f32::from(blurred_bg.data[p00]) * wx0
                                + f32::from(blurred_bg.data[p01]) * fx)
                                * wy0
                                + (f32::from(blurred_bg.data[p10]) * wx0
                                    + f32::from(blurred_bg.data[p11]) * fx)
                                    * fy;
                            let bg_g = (f32::from(blurred_bg.data[p00 + 1]) * wx0
                                + f32::from(blurred_bg.data[p01 + 1]) * fx)
                                * wy0
                                + (f32::from(blurred_bg.data[p10 + 1]) * wx0
                                    + f32::from(blurred_bg.data[p11 + 1]) * fx)
                                    * fy;
                            let bg_b = (f32::from(blurred_bg.data[p00 + 2]) * wx0
                                + f32::from(blurred_bg.data[p01 + 2]) * fx)
                                * wy0
                                + (f32::from(blurred_bg.data[p10 + 2]) * wx0
                                    + f32::from(blurred_bg.data[p11 + 2]) * fx)
                                    * fy;
                            let i = row_off + x;
                            let a = f32::from(display_alpha[i]) / 255.0;
                            let inv = 1.0 - a;
                            let rgb_off = i * 3;
                            let rgba_off = i * 4;
                            out[rgba_off] = (f32::from(src[rgb_off]) * a + bg_r * inv)
                                .clamp(0.0, 255.0)
                                .round() as u8;
                            out[rgba_off + 1] = (f32::from(src[rgb_off + 1]) * a + bg_g * inv)
                                .clamp(0.0, 255.0)
                                .round() as u8;
                            out[rgba_off + 2] = (f32::from(src[rgb_off + 2]) * a + bg_b * inv)
                                .clamp(0.0, 255.0)
                                .round() as u8;
                            out[rgba_off + 3] = 255;
                        }
                    }
                }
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

            // Composite cyan SAM 3 selection highlight when no hover preview overrides it.
            if self.sam_hover_action.is_none() {
                if let Some(sel) = sam_proxy.as_deref() {
                    let wu = w as usize;
                    let hu = h as usize;
                    for y in 0..hu {
                        for x in 0..wu {
                            let i = y * wu + x;
                            if sel[i] < 128 {
                                continue;
                            }
                            let is_edge = x == 0
                                || y == 0
                                || x + 1 >= wu
                                || y + 1 >= hu
                                || sel[i - 1] < 128
                                || sel[i + 1] < 128
                                || sel[i - wu] < 128
                                || sel[i + wu] < 128;
                            let rgba_off = i * 4;
                            let blend = if is_edge { 0.85_f32 } else { 0.32_f32 };
                            let inv = 1.0 - blend;
                            out[rgba_off] =
                                (f32::from(out[rgba_off]) * inv + 34.0 * blend).round() as u8;
                            out[rgba_off + 1] =
                                (f32::from(out[rgba_off + 1]) * inv + 211.0 * blend).round() as u8;
                            out[rgba_off + 2] =
                                (f32::from(out[rgba_off + 2]) * inv + 238.0 * blend).round() as u8;
                        }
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
            self.source_width,
            self.source_height,
            x,
            y,
            radius,
            self.tool,
        );
        if let Some(proxy) = &mut self.proxy_alpha {
            sync_proxy_brush_region(
                &self.working_alpha,
                self.source_width,
                self.source_height,
                proxy,
                self.preview_photo.width,
                self.preview_photo.height,
                x,
                y,
                radius,
            );
        }
    }

    fn refresh_proxy_alpha(&mut self) {
        if let Some(proxy) = &mut self.proxy_alpha {
            downsample_alpha_into(
                &self.working_alpha,
                self.source_width,
                self.source_height,
                proxy,
                self.preview_photo.width,
                self.preview_photo.height,
            );
        }
    }

    fn scaled_preview_edge_params(&self) -> (i32, i32) {
        let src_max = self.source_width.max(self.source_height);
        let prev_max = self.preview_photo.width.max(self.preview_photo.height);
        if src_max == 0 || prev_max >= src_max {
            return clamp_edge_params(self.edge_grow, self.edge_feather);
        }
        let scale = prev_max as f32 / src_max as f32;
        let grow = if self.edge_grow == 0 {
            0
        } else {
            let mag = ((self.edge_grow.abs() as f32) * scale).round() as i32;
            if self.edge_grow > 0 {
                mag.max(1)
            } else {
                -mag.max(1)
            }
        };
        let feather = if self.edge_feather <= 0 {
            0
        } else {
            (((self.edge_feather as f32) * scale).round() as i32).max(1)
        };
        clamp_edge_params(grow, feather)
    }

    fn invalidate_cache(&mut self) {
        self.cached_rgba = None;
        self.preview_revision = self.preview_revision.wrapping_add(1);
    }
}
