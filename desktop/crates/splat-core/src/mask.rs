//! Mask post-processing, coverage heuristics, and tilt-matched border padding.

use std::f64::consts::PI;

use crate::image_io::{GrayImage, RgbImage};

/// Maximum Gaussian feather radius in pixels, matching `splat_studio/layered/matting.py`.
pub const MAX_EDGE_FEATHER: i32 = 30;
/// Maximum viewer tilt angle in radians (`9°`), matching `VIEWER_MAX_TILT_RAD`.
pub const VIEWER_MAX_TILT_RAD: f64 = PI / 20.0;
/// Viewer tilt coverage fraction, matching `VIEWER_TILT_COVERAGE`.
pub const VIEWER_TILT_COVERAGE: f64 = 0.2;
const BORDER_PAD_SAFETY: f64 = 1.15;
const MAX_PAD_RATIO: f64 = 0.28;

/// Normalized `[0.0, 1.0]` floating-point 2D alpha matte.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskF32 {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

/// User-adjustable mask refinement and inpainting parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskSettings {
    pub edge_grow: i32,
    pub edge_feather: i32,
    pub inpaint_bg: bool,
}

impl Default for MaskSettings {
    fn default() -> Self {
        Self {
            edge_grow: 0,
            edge_feather: 1,
            inpaint_bg: true,
        }
    }
}

impl MaskSettings {
    /// Construct clamped `MaskSettings` (`edge_grow` in `[-10, 10]`, `edge_feather` in `[0, 30]`).
    pub fn new(edge_grow: i32, edge_feather: i32, inpaint_bg: bool) -> Self {
        Self {
            edge_grow: edge_grow.clamp(-10, 10),
            edge_feather: edge_feather.clamp(0, MAX_EDGE_FEATHER),
            inpaint_bg,
        }
    }
}

/// Apply morphological grow/shrink and Gaussian feathering to an 8-bit mask.
pub fn postprocess_mask(mask: &GrayImage, settings: &MaskSettings) -> MaskF32 {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut data: Vec<f32> = mask
        .data
        .iter()
        .map(|&v| (f32::from(v) / 255.0).clamp(0.0, 1.0))
        .collect();

    if w == 0 || h == 0 {
        return MaskF32 {
            width: mask.width,
            height: mask.height,
            data,
        };
    }

    let edge_grow = settings.edge_grow.clamp(-10, 10);
    if edge_grow != 0 {
        data = morph_f32(&data, w, h, edge_grow);
    }

    let edge_feather = settings.edge_feather.clamp(0, MAX_EDGE_FEATHER);
    if edge_feather > 0 {
        data = gaussian_blur_f32(&data, w, h, edge_feather as usize);
    }

    for v in &mut data {
        *v = v.clamp(0.0, 1.0);
    }

    MaskF32 {
        width: mask.width,
        height: mask.height,
        data,
    }
}

/// Build a dilated binary `{0, 255}` inpainting mask from a soft alpha matte (`alpha > 0.05`).
pub fn dilate_inpaint_mask(alpha: &MaskF32) -> GrayImage {
    let w = alpha.width as usize;
    let h = alpha.height as usize;
    if w == 0 || h == 0 {
        return GrayImage {
            width: alpha.width,
            height: alpha.height,
            data: Vec::new(),
        };
    }

    let max_dim = alpha.width.max(alpha.height) as f64;
    let radius = ((max_dim * 0.01).round_ties_even() as i32).clamp(8, 32) as usize;
    let fg: Vec<bool> = alpha.data.iter().map(|&v| v > 0.05).collect();
    let dilated = dilate_mask_ellipse(&fg, w, h, radius);
    let out = dilated
        .into_iter()
        .map(|flag| if flag { 255 } else { 0 })
        .collect();

    GrayImage {
        width: alpha.width,
        height: alpha.height,
        data: out,
    }
}

pub fn dilate_mask_ellipse(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return src[..w * h].to_vec();
    }
    let half_widths = ellipse_row_half_widths(radius);

    // Precompute horizontal distance in each row to nearest true pixel.
    let inf = usize::MAX;
    let mut h_dist = vec![inf; w * h];
    for y in 0..h {
        let row_off = y * w;
        let mut last_fg: Option<usize> = None;
        for x in 0..w {
            if src[row_off + x] {
                last_fg = Some(x);
                h_dist[row_off + x] = 0;
            } else if let Some(px) = last_fg {
                h_dist[row_off + x] = x - px;
            }
        }
        let mut next_fg: Option<usize> = None;
        for x in (0..w).rev() {
            if src[row_off + x] {
                next_fg = Some(x);
            } else if let Some(nx) = next_fg {
                h_dist[row_off + x] = h_dist[row_off + x].min(nx - x);
            }
        }
    }

    let mut out = vec![false; w * h];
    let r = radius as isize;
    for y in 0..h {
        let out_row = y * w;
        for (idx, &dx) in half_widths.iter().enumerate() {
            let sy = y as isize + idx as isize - r;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let src_row = (sy as usize) * w;
            for x in 0..w {
                if h_dist[src_row + x] <= dx {
                    out[out_row + x] = true;
                }
            }
        }
    }
    out
}

/// Erode a binary mask using an elliptical structuring element of `radius`.
pub fn erode_mask_ellipse(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return src[..w * h].to_vec();
    }
    let inv: Vec<bool> = src[..w * h].iter().map(|&v| !v).collect();
    // Erode treating out-of-bounds pixels as foreground (OpenCV BORDER_CONSTANT=1 default).
    let half_widths = ellipse_row_half_widths(radius);
    let inf = usize::MAX;
    let mut h_dist = vec![inf; w * h];
    for y in 0..h {
        let row_off = y * w;
        let mut last_bg: Option<usize> = None;
        for x in 0..w {
            if inv[row_off + x] {
                last_bg = Some(x);
                h_dist[row_off + x] = 0;
            } else if let Some(px) = last_bg {
                h_dist[row_off + x] = x - px;
            }
        }
        let mut next_bg: Option<usize> = None;
        for x in (0..w).rev() {
            if inv[row_off + x] {
                next_bg = Some(x);
            } else if let Some(nx) = next_bg {
                h_dist[row_off + x] = h_dist[row_off + x].min(nx - x);
            }
        }
    }

    let mut out = vec![true; w * h];
    let r = radius as isize;
    for y in 0..h {
        let out_row = y * w;
        for (idx, &dx) in half_widths.iter().enumerate() {
            let sy = y as isize + idx as isize - r;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let src_row = (sy as usize) * w;
            for x in 0..w {
                if h_dist[src_row + x] <= dx {
                    out[out_row + x] = false;
                }
            }
        }
    }
    out
}

/// Apply separable Gaussian blur with an explicit `sigma` and replicate border handling
/// (matching `cv2.GaussianBlur(..., (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)`).
pub fn gaussian_blur_sigma_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if w == 0 || h == 0 || !sigma.is_finite() || sigma <= 0.0 {
        return src[..w * h].to_vec();
    }
    let radius = ((sigma * 3.0).ceil() as usize).max(1);
    let ksize = 2 * radius + 1;
    let denom = 2.0 * f64::from(sigma) * f64::from(sigma);
    let mut kernel = Vec::with_capacity(ksize);
    let mut sum = 0.0_f64;
    for i in 0..ksize {
        let d = (i as isize - radius as isize) as f64;
        let wt = (-d * d / denom).exp();
        sum += wt;
        kernel.push(wt);
    }
    let kernel: Vec<f32> = kernel.into_iter().map(|wt| (wt / sum) as f32).collect();
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - r).clamp(0, w as isize - 1) as usize;
                acc += src[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - r).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * kw;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// Compute foreground coverage fraction in `[0.0, 1.0]` (`v / 255 > 0.5`, i.e. `v > 127`).
pub fn compute_coverage(mask: &GrayImage) -> f32 {
    if mask.data.is_empty() {
        return 0.0;
    }
    let fg = mask.data.iter().filter(|&&v| v > 127).count();
    (fg as f64 / mask.data.len() as f64) as f32
}

/// Return `true` when foreground coverage is `< 1%` or `> 95%`.
pub fn is_no_subject(mask: &GrayImage) -> bool {
    let cov = compute_coverage(mask);
    cov < 0.01 || cov > 0.95
}

/// Compute symmetric pixel border padding matching maximum viewer tilt.
pub fn compute_tilt_border_pad(width: u32, height: u32, focal_px: f32) -> u32 {
    let short_edge = width.min(height);
    if short_edge == 0 || !focal_px.is_finite() || focal_px <= 0.0 {
        return 0;
    }
    let short_f = f64::from(short_edge);
    let focal_f = f64::from(focal_px);
    let coverage = (VIEWER_TILT_COVERAGE * short_f / focal_f).atan();
    let max_tilt = VIEWER_MAX_TILT_RAD.min(coverage);
    let raw_pad = (focal_f * max_tilt.tan() * BORDER_PAD_SAFETY).ceil() as i64;
    let max_pad = 1_i64.max((short_f * MAX_PAD_RATIO).round_ties_even() as i64);
    raw_pad.min(max_pad).max(0) as u32
}

/// Symmetrically pad RGB (edge-replicated) and hole mask (255-filled) for border outpainting.
pub fn pad_for_outpaint(rgb: &RgbImage, hole_mask: &GrayImage, pad: u32) -> (RgbImage, GrayImage) {
    if pad == 0 || rgb.width == 0 || rgb.height == 0 {
        return (rgb.clone(), hole_mask.clone());
    }

    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let p = pad as usize;
    let out_w = w + 2 * p;
    let out_h = h + 2 * p;

    let mut out_rgb = vec![0u8; out_w * out_h * 3];
    for oy in 0..out_h {
        let sy = (oy as isize - p as isize).clamp(0, h as isize - 1) as usize;
        for ox in 0..out_w {
            let sx = (ox as isize - p as isize).clamp(0, w as isize - 1) as usize;
            let dst_idx = (oy * out_w + ox) * 3;
            let src_idx = (sy * w + sx) * 3;
            out_rgb[dst_idx..dst_idx + 3].copy_from_slice(&rgb.data[src_idx..src_idx + 3]);
        }
    }

    let mut out_mask = vec![255u8; out_w * out_h];
    let mw = hole_mask.width as usize;
    let mh = hole_mask.height as usize;
    for y in 0..mh {
        let dst_start = (y + p) * out_w + p;
        let src_start = y * mw;
        out_mask[dst_start..dst_start + mw]
            .copy_from_slice(&hole_mask.data[src_start..src_start + mw]);
    }

    (
        RgbImage {
            width: out_w as u32,
            height: out_h as u32,
            data: out_rgb,
        },
        GrayImage {
            width: out_w as u32,
            height: out_h as u32,
            data: out_mask,
        },
    )
}

/// Pad an RGB image on bottom/right to multiples of 8, returning `(padded, (orig_h, orig_w))`.
pub fn pad_to_multiple_8_rgb(img: &RgbImage) -> (RgbImage, (u32, u32)) {
    let (data, width, height, orig_hw) =
        pad_to_multiple_8_channels(&img.data, img.width, img.height, 3);
    (
        RgbImage {
            width,
            height,
            data,
        },
        orig_hw,
    )
}

/// Pad a grayscale image on bottom/right to multiples of 8, returning `(padded, (orig_h, orig_w))`.
pub fn pad_to_multiple_8_gray(img: &GrayImage) -> (GrayImage, (u32, u32)) {
    let (data, width, height, orig_hw) =
        pad_to_multiple_8_channels(&img.data, img.width, img.height, 1);
    (
        GrayImage {
            width,
            height,
            data,
        },
        orig_hw,
    )
}

/// Crop a padded RGB image back to `orig_hw` (`(orig_height, orig_width)`).
pub fn unpad_rgb(img: &RgbImage, orig_hw: (u32, u32)) -> RgbImage {
    let (data, width, height) = unpad_channels(&img.data, img.width, img.height, 3, orig_hw);
    RgbImage {
        width,
        height,
        data,
    }
}

/// Crop a padded grayscale image back to `orig_hw` (`(orig_height, orig_width)`).
pub fn unpad_gray(img: &GrayImage, orig_hw: (u32, u32)) -> GrayImage {
    let (data, width, height) = unpad_channels(&img.data, img.width, img.height, 1, orig_hw);
    GrayImage {
        width,
        height,
        data,
    }
}

fn pad_to_multiple_8_channels(
    src: &[u8],
    width: u32,
    height: u32,
    channels: usize,
) -> (Vec<u8>, u32, u32, (u32, u32)) {
    let orig_hw = (height, width);
    if width == 0 || height == 0 {
        return (src.to_vec(), width, height, orig_hw);
    }
    let pad_h = (8 - (height % 8)) % 8;
    let pad_w = (8 - (width % 8)) % 8;
    if pad_h == 0 && pad_w == 0 {
        return (src.to_vec(), width, height, orig_hw);
    }

    let use_reflect = pad_h < height && pad_w < width;
    let w = width as usize;
    let out_w = (width + pad_w) as usize;
    let out_h = (height + pad_h) as usize;
    let mut data = vec![0u8; out_w * out_h * channels];

    for oy in 0..out_h {
        let sy = border_bottom_right_idx(oy as u32, height, use_reflect) as usize;
        for ox in 0..out_w {
            let sx = border_bottom_right_idx(ox as u32, width, use_reflect) as usize;
            let dst = (oy * out_w + ox) * channels;
            let src_idx = (sy * w + sx) * channels;
            data[dst..dst + channels].copy_from_slice(&src[src_idx..src_idx + channels]);
        }
    }

    (data, out_w as u32, out_h as u32, orig_hw)
}

fn unpad_channels(
    src: &[u8],
    width: u32,
    height: u32,
    channels: usize,
    orig_hw: (u32, u32),
) -> (Vec<u8>, u32, u32) {
    let orig_h = orig_hw.0.min(height) as usize;
    let orig_w = orig_hw.1.min(width) as usize;
    let src_w = width as usize;
    let row_bytes = orig_w * channels;
    let mut data = vec![0u8; orig_h * row_bytes];
    for y in 0..orig_h {
        let src_start = y * src_w * channels;
        let dst_start = y * row_bytes;
        data[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src[src_start..src_start + row_bytes]);
    }
    (data, orig_w as u32, orig_h as u32)
}

fn border_bottom_right_idx(idx: u32, len: u32, use_reflect: bool) -> u32 {
    if idx < len {
        idx
    } else if use_reflect {
        2 * len - 2 - idx
    } else {
        len - 1
    }
}

fn ellipse_row_half_widths(radius: usize) -> Vec<usize> {
    let r_f = radius as f64;
    let ksize = 2 * radius + 1;
    let mut half_widths = Vec::with_capacity(ksize);
    for i in 0..ksize {
        let dy = (i as isize - radius as isize) as f64;
        let inside = (1.0 - (dy * dy) / (r_f * r_f)).max(0.0);
        let dx = (r_f * inside.sqrt()).round_ties_even() as usize;
        half_widths.push(dx);
    }
    half_widths
}

pub(crate) fn morph_f32(src: &[f32], w: usize, h: usize, edge_grow: i32) -> Vec<f32> {
    let dilate = edge_grow > 0;
    let radius = edge_grow.unsigned_abs() as usize;
    let half_widths = ellipse_row_half_widths(radius);
    let r = radius as isize;
    let mut dst = vec![0.0_f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let mut acc = if dilate {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            for (idx, &dx) in half_widths.iter().enumerate() {
                let sy = y as isize + idx as isize - r;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                let x_start = x.saturating_sub(dx);
                let x_end = (x + dx).min(w - 1);
                let row = (sy as usize) * w;
                for sx in x_start..=x_end {
                    let val = src[row + sx];
                    if dilate {
                        if val > acc {
                            acc = val;
                        }
                    } else if val < acc {
                        acc = val;
                    }
                }
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

fn opencv_gaussian_kernel_1d(radius: usize) -> Vec<f32> {
    match radius {
        1 => vec![0.25, 0.5, 0.25],
        2 => vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
        3 => vec![
            0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
        ],
        4 => vec![
            0.015625, 0.05078125, 0.1171875, 0.19921875, 0.234375, 0.19921875, 0.1171875,
            0.05078125, 0.015625,
        ],
        _ => {
            let ksize = 2 * radius + 1;
            let sigma = 0.3 * (((ksize - 1) as f64) * 0.5 - 1.0) + 0.8;
            let denom = 2.0 * sigma * sigma;
            let mut weights = Vec::with_capacity(ksize);
            let mut sum = 0.0_f64;
            for i in 0..ksize {
                let d = (i as isize - radius as isize) as f64;
                let w = (-d * d / denom).exp();
                sum += w;
                weights.push(w);
            }
            weights.into_iter().map(|w| (w / sum) as f32).collect()
        }
    }
}

pub(crate) fn reflect_101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let kernel = opencv_gaussian_kernel_1d(radius);
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = reflect_101(x as isize + ki as isize - r, w);
                sum += src[row + sx] * kw;
            }
            tmp[row + x] = sum;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = reflect_101(y as isize + ki as isize - r, h);
                sum += tmp[sy * w + x] * kw;
            }
            dst[y * w + x] = sum;
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_settings_clamps_and_tilt_pad_matches_python() {
        let s = MaskSettings::new(-99, 99, false);
        assert_eq!(
            (s.edge_grow, s.edge_feather, s.inpaint_bg),
            (-10, MAX_EDGE_FEATHER, false)
        );
        let s2 = MaskSettings::new(99, -5, true);
        assert_eq!(
            (s2.edge_grow, s2.edge_feather, s2.inpaint_bg),
            (10, 0, true)
        );
        let def = MaskSettings::default();
        assert_eq!(
            (def.edge_grow, def.edge_feather, def.inpaint_bg),
            (0, 1, true)
        );

        assert_eq!(compute_tilt_border_pad(1200, 800, 1000.0), 183);
        assert_eq!(compute_tilt_border_pad(0, 512, 500.0), 0);
        assert_eq!(compute_tilt_border_pad(512, 512, 0.0), 0);
        assert_eq!(compute_tilt_border_pad(512, 512, 2000.0), 118);
    }

    #[test]
    fn test_postprocess_mask_grow_shrink_and_feather() {
        let mut data = vec![0u8; 64 * 64];
        for y in 16..48 {
            for x in 16..48 {
                data[y * 64 + x] = 255;
            }
        }
        let mask = GrayImage {
            width: 64,
            height: 64,
            data,
        };

        let base = postprocess_mask(&mask, &MaskSettings::new(0, 0, true));
        let grown = postprocess_mask(&mask, &MaskSettings::new(2, 0, true));
        let shrunk = postprocess_mask(&mask, &MaskSettings::new(-2, 0, true));
        let feathered = postprocess_mask(&mask, &MaskSettings::new(0, 2, true));

        let base_area = base.data.iter().filter(|&&v| v > 0.5).count();
        let grown_area = grown.data.iter().filter(|&&v| v > 0.5).count();
        let shrunk_area = shrunk.data.iter().filter(|&&v| v > 0.5).count();

        assert!(grown_area > base_area);
        assert!(shrunk_area < base_area);
        assert!(feathered.data.iter().any(|&v| v > 0.0 && v < 1.0));
        assert!(feathered.data.iter().all(|&v| (0.0..=1.0).contains(&v)));

        // Numerical parity with OpenCV (edge_grow=1, edge_feather=2 on 12x12 mask).
        let mut small = GrayImage {
            width: 12,
            height: 12,
            data: vec![0u8; 144],
        };
        for y in 3..9 {
            for x in 3..9 {
                small.data[y * 12 + x] = 255;
            }
        }
        let py_out = postprocess_mask(&small, &MaskSettings::new(1, 2, true));
        let expected_row0 = [0.0f32, 0.007812, 0.039062, 0.085938, 0.117188, 0.125];
        let expected_row3 = [0.085938f32, 0.230469, 0.550781, 0.816406, 0.921875, 0.9375];
        for x in 0..6 {
            assert!((py_out.data[x] - expected_row0[x]).abs() < 1e-5);
            assert!((py_out.data[3 * 12 + x] - expected_row3[x]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_dilate_inpaint_mask_scales_and_clamps() {
        let mut small = MaskF32 {
            width: 100,
            height: 100,
            data: vec![0.0; 100 * 100],
        };
        small.data[50 * 100 + 50] = 0.5;
        let small_dilated = dilate_inpaint_mask(&small);
        assert!(small_dilated.data.iter().all(|&v| v == 0 || v == 255));
        let max_x_small = (0..100)
            .filter(|&x| small_dilated.data[50 * 100 + x] == 255)
            .max()
            .unwrap();
        assert_eq!(max_x_small - 50, 8);

        let mut large = MaskF32 {
            width: 4000,
            height: 80,
            data: vec![0.0; 4000 * 80],
        };
        large.data[40 * 4000 + 2000] = 0.5;
        let large_dilated = dilate_inpaint_mask(&large);
        let max_x_large = (0..4000)
            .filter(|&x| large_dilated.data[40 * 4000 + x] == 255)
            .max()
            .unwrap();
        assert_eq!(max_x_large - 2000, 32);
    }

    #[test]
    fn test_dilate_inpaint_mask_narrow_all_zero_stays_zero() {
        let narrow_small = MaskF32 {
            width: 4,
            height: 100,
            data: vec![0.0; 4 * 100],
        };
        let out_small = dilate_inpaint_mask(&narrow_small);
        assert!(out_small.data.iter().all(|&v| v == 0));

        let narrow_tall = MaskF32 {
            width: 24,
            height: 3200,
            data: vec![0.0; 24 * 3200],
        };
        let out_tall = dilate_inpaint_mask(&narrow_tall);
        assert!(out_tall.data.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_coverage_and_is_no_subject() {
        let empty = GrayImage {
            width: 100,
            height: 100,
            data: vec![0; 100 * 100],
        };
        assert_eq!(compute_coverage(&empty), 0.0);
        assert!(is_no_subject(&empty));

        let mut almost_full = empty.clone();
        almost_full.data[..98 * 100].fill(255);
        assert!(is_no_subject(&almost_full));

        let mut quarter = empty.clone();
        quarter.data[..25 * 100].fill(255);
        assert!((compute_coverage(&quarter) - 0.25).abs() < 1e-6);
        assert!(!is_no_subject(&quarter));
    }

    #[test]
    fn test_pad_for_outpaint_and_multiple_8_roundtrip() {
        let w = 127u32;
        let h = 103u32;
        let rgb = RgbImage {
            width: w,
            height: h,
            data: (0..(w * h * 3) as usize).map(|i| (i % 251) as u8).collect(),
        };
        let mut hole = GrayImage {
            width: w,
            height: h,
            data: vec![0; (w * h) as usize],
        };
        hole.data[50 * w as usize + 60] = 255;

        let (no_rgb, no_hole) = pad_for_outpaint(&rgb, &hole, 0);
        assert_eq!(no_rgb, rgb);
        assert_eq!(no_hole, hole);

        let pad = 6u32;
        let (ext_rgb, ext_hole) = pad_for_outpaint(&rgb, &hole, pad);
        assert_eq!((ext_rgb.width, ext_rgb.height), (w + 12, h + 12));
        assert_eq!((ext_hole.width, ext_hole.height), (w + 12, h + 12));
        assert_eq!(ext_hole.data[0], 255);
        assert_eq!(
            ext_hole.data[(pad as usize) * ext_hole.width as usize + pad as usize],
            0
        );

        let (padded_rgb, orig_hw) = pad_to_multiple_8_rgb(&rgb);
        assert_eq!(orig_hw, (h, w));
        assert_eq!(padded_rgb.width % 8, 0);
        assert_eq!(padded_rgb.height % 8, 0);
        assert_eq!(unpad_rgb(&padded_rgb, orig_hw), rgb);

        let (padded_hole, orig_hole_hw) = pad_to_multiple_8_gray(&hole);
        assert_eq!(orig_hole_hw, (h, w));
        assert_eq!(padded_hole.width % 8, 0);
        assert_eq!(padded_hole.height % 8, 0);
        assert_eq!(unpad_gray(&padded_hole, orig_hole_hw), hole);
    }
}
