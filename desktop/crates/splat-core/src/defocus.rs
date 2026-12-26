//! Halo-free background defocus rendering for Subject Focus exports.
//!
//! Direct port of `splat_studio/layered/defocus.py`.

use std::io::Cursor;

use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};

use crate::image_io::{CoreError, GrayImage, RgbImage};
use crate::mask::{gaussian_blur_sigma_f32, postprocess_mask, MaskSettings, MAX_EDGE_FEATHER};

pub const MAX_SIGMA_FRACTION: f32 = 0.025;
pub const STRENGTH_GAMMA: f32 = 1.35;
pub const FAST_BLUR_SIGMA_CAP: f32 = 8.0;
const MIN_WORK_EDGE: usize = 16;
const FG_WEIGHT_SUPPRESS: f32 = 1.5;
const FALLBACK_EPS: f32 = 1e-3;
const SAFE_DEN_MIN: f32 = 1e-4;

/// User-adjustable background defocus and mask edge parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefocusSettings {
    pub strength: f32,
    pub edge_grow: i32,
    pub edge_feather: i32,
}

impl Default for DefocusSettings {
    fn default() -> Self {
        Self {
            strength: 0.5,
            edge_grow: 0,
            edge_feather: 1,
        }
    }
}

impl DefocusSettings {
    /// Construct clamped `DefocusSettings` (`strength` in `[0, 1]`, `edge_grow` in `[-10, 10]`, `edge_feather` in `[0, 30]`).
    pub fn new(strength: f32, edge_grow: i32, edge_feather: i32) -> Self {
        let safe_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            strength: safe_strength,
            edge_grow: edge_grow.clamp(-10, 10),
            edge_feather: edge_feather.clamp(0, MAX_EDGE_FEATHER),
        }
    }
}

/// Compute resolution-independent Gaussian blur sigma in pixels.
pub fn compute_defocus_sigma(width: u32, height: u32, strength: f32) -> f32 {
    if width == 0 || height == 0 || !strength.is_finite() || strength <= 0.0 {
        return 0.0;
    }
    let clamped = strength.clamp(0.0, 1.0);
    let raw = width.max(height) as f32 * MAX_SIGMA_FRACTION * clamped.powf(STRENGTH_GAMMA);
    raw.max(0.5)
}

fn resize_area_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src[..sw * sh].to_vec();
    }
    let sx = sw as f64 / dw as f64;
    let sy = sh as f64 / dh as f64;
    let mut tmp = vec![0.0_f64; sh * dw];
    for dx in 0..dw {
        let x0 = dx as f64 * sx;
        let x1 = (dx + 1) as f64 * sx;
        let ix0 = (x0.floor() as usize).min(sw - 1);
        let ix1 = (x1.ceil() as usize).min(sw);
        let mut w_sum = 0.0_f64;
        for ix in ix0..ix1 {
            let wx = x1.min((ix + 1) as f64) - x0.max(ix as f64);
            if wx <= 0.0 {
                continue;
            }
            w_sum += wx;
            for y in 0..sh {
                tmp[y * dw + dx] += f64::from(src[y * sw + ix]) * wx;
            }
        }
        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            for y in 0..sh {
                tmp[y * dw + dx] *= inv;
            }
        }
    }

    let mut dst = vec![0.0_f32; dw * dh];
    for dy in 0..dh {
        let y0 = dy as f64 * sy;
        let y1 = (dy + 1) as f64 * sy;
        let iy0 = (y0.floor() as usize).min(sh - 1);
        let iy1 = (y1.ceil() as usize).min(sh);
        let mut acc = vec![0.0_f64; dw];
        let mut w_sum = 0.0_f64;
        for iy in iy0..iy1 {
            let wy = y1.min((iy + 1) as f64) - y0.max(iy as f64);
            if wy <= 0.0 {
                continue;
            }
            w_sum += wy;
            let row = iy * dw;
            for dx in 0..dw {
                acc[dx] += tmp[row + dx] * wy;
            }
        }
        let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
        let dst_row = dy * dw;
        for dx in 0..dw {
            dst[dst_row + dx] = (acc[dx] * inv) as f32;
        }
    }
    dst
}

fn resize_bilinear_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src[..sw * sh].to_vec();
    }
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    let mut x_coords = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx = (dx as f64 + 0.5) * sx_scale - 0.5;
        let ix = sx.floor() as isize;
        let fx = (sx - ix as f64) as f32;
        let x0 = ix.clamp(0, sw as isize - 1) as usize;
        let x1 = (ix + 1).clamp(0, sw as isize - 1) as usize;
        x_coords.push((x0, x1, fx));
    }

    let mut dst = vec![0.0_f32; dw * dh];
    for dy in 0..dh {
        let sy = (dy as f64 + 0.5) * sy_scale - 0.5;
        let iy = sy.floor() as isize;
        let fy = (sy - iy as f64) as f32;
        let wy0 = 1.0 - fy;
        let y0 = iy.clamp(0, sh as isize - 1) as usize;
        let y1 = (iy + 1).clamp(0, sh as isize - 1) as usize;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let dst_row = dy * dw;
        for (dx, &(x0, x1, fx)) in x_coords.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let top = src[row0 + x0] * wx0 + src[row0 + x1] * fx;
            let bot = src[row1 + x0] * wx0 + src[row1 + x1] * fx;
            dst[dst_row + dx] = top * wy0 + bot * fy;
        }
    }
    dst
}

fn gaussian_blur_fast_plane(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || w == 0 || h == 0 {
        return src[..w * h].to_vec();
    }
    if sigma <= FAST_BLUR_SIGMA_CAP {
        return gaussian_blur_sigma_f32(src, w, h, sigma);
    }
    let scale = FAST_BLUR_SIGMA_CAP / sigma;
    let work_w = ((w as f32 * scale).round() as usize).clamp(MIN_WORK_EDGE.min(w), w);
    let work_h = ((h as f32 * scale).round() as usize).clamp(MIN_WORK_EDGE.min(h), h);
    if work_w == w && work_h == h {
        return gaussian_blur_sigma_f32(src, w, h, sigma);
    }
    let down = resize_area_plane(src, w, h, work_w, work_h);
    let eff_scale = ((work_w as f32 / w as f32) * (work_h as f32 / h as f32)).sqrt();
    let sigma_work = (sigma * eff_scale).max(0.5);
    let blurred = gaussian_blur_sigma_f32(&down, work_w, work_h, sigma_work);
    resize_bilinear_plane(&blurred, work_w, work_h, w, h)
}

fn resize_mask_to(mask: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    if mask.width == dst_w && mask.height == dst_h {
        return mask.clone();
    }
    let sw = mask.width as usize;
    let sh = mask.height as usize;
    if sw == 0 || sh == 0 || dst_w == 0 || dst_h == 0 {
        return GrayImage {
            width: dst_w,
            height: dst_h,
            data: vec![0u8; (dst_w as usize) * (dst_h as usize)],
        };
    }
    let src_f: Vec<f32> = mask.data.iter().map(|&v| f32::from(v)).collect();
    let dst_f = resize_bilinear_plane(&src_f, sw, sh, dst_w as usize, dst_h as usize);
    GrayImage {
        width: dst_w,
        height: dst_h,
        data: dst_f
            .into_iter()
            .map(|v| v.clamp(0.0, 255.0).round_ties_even() as u8)
            .collect(),
    }
}

/// Compute the halo-free normalized-convolution blurred background RGB image without compositing
/// the sharp foreground back over it.
pub fn compute_defocused_background(rgb: &RgbImage, alpha_f32: &[f32], strength: f32) -> RgbImage {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let n = w * h;
    if !strength.is_finite()
        || strength <= 0.0
        || n == 0
        || rgb.data.len() < n * 3
        || alpha_f32.len() < n
    {
        return rgb.clone();
    }

    let sigma = compute_defocus_sigma(rgb.width, rgb.height, strength);
    let mut bg_weight = vec![0.0_f32; n];
    let mut r_num = vec![0.0_f32; n];
    let mut g_num = vec![0.0_f32; n];
    let mut b_num = vec![0.0_f32; n];
    for i in 0..n {
        let wt = (1.0 - alpha_f32[i] * FG_WEIGHT_SUPPRESS).clamp(0.0, 1.0);
        bg_weight[i] = wt;
        let base = i * 3;
        r_num[i] = f32::from(rgb.data[base]) * wt;
        g_num[i] = f32::from(rgb.data[base + 1]) * wt;
        b_num[i] = f32::from(rgb.data[base + 2]) * wt;
    }

    let blur_den = gaussian_blur_fast_plane(&bg_weight, w, h, sigma);
    let blur_r = gaussian_blur_fast_plane(&r_num, w, h, sigma);
    let blur_g = gaussian_blur_fast_plane(&g_num, w, h, sigma);
    let blur_b = gaussian_blur_fast_plane(&b_num, w, h, sigma);

    let mut out = vec![0u8; n * 3];
    for i in 0..n {
        let base = i * 3;
        let src_r = f32::from(rgb.data[base]);
        let src_g = f32::from(rgb.data[base + 1]);
        let src_b = f32::from(rgb.data[base + 2]);
        let den = blur_den[i];
        let safe_den = den.max(SAFE_DEN_MIN);
        let mix = (den / FALLBACK_EPS).clamp(0.0, 1.0);
        let inv_mix = 1.0 - mix;
        let bg_r = (blur_r[i] / safe_den) * mix + src_r * inv_mix;
        let bg_g = (blur_g[i] / safe_den) * mix + src_g * inv_mix;
        let bg_b = (blur_b[i] / safe_den) * mix + src_b * inv_mix;
        out[base] = bg_r.clamp(0.0, 255.0).round_ties_even() as u8;
        out[base + 1] = bg_g.clamp(0.0, 255.0).round_ties_even() as u8;
        out[base + 2] = bg_b.clamp(0.0, 255.0).round_ties_even() as u8;
    }

    RgbImage {
        width: rgb.width,
        height: rgb.height,
        data: out,
    }
}

/// Composite a sharp subject over a halo-free defocused background using normalized convolution.
pub fn apply_background_defocus(
    rgb: &RgbImage,
    mask: &GrayImage,
    settings: &DefocusSettings,
) -> RgbImage {
    let clamped =
        DefocusSettings::new(settings.strength, settings.edge_grow, settings.edge_feather);
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let n = w * h;
    if clamped.strength <= 0.0 || n == 0 || rgb.data.len() < n * 3 {
        return rgb.clone();
    }

    let sized_mask = resize_mask_to(mask, rgb.width, rgb.height);
    let alpha = postprocess_mask(
        &sized_mask,
        &MaskSettings::new(clamped.edge_grow, clamped.edge_feather, false),
    );
    let bg = compute_defocused_background(rgb, &alpha.data, clamped.strength);

    let mut out = vec![0u8; n * 3];
    for (i, &a) in alpha.data.iter().enumerate().take(n) {
        let base = i * 3;
        let inv_a = 1.0 - a;
        out[base] = (f32::from(rgb.data[base]) * a + f32::from(bg.data[base]) * inv_a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        out[base + 1] = (f32::from(rgb.data[base + 1]) * a + f32::from(bg.data[base + 1]) * inv_a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
        out[base + 2] = (f32::from(rgb.data[base + 2]) * a + f32::from(bg.data[base + 2]) * inv_a)
            .clamp(0.0, 255.0)
            .round_ties_even() as u8;
    }

    RgbImage {
        width: rgb.width,
        height: rgb.height,
        data: out,
    }
}

/// Render a lossless full-resolution RGB Focus PNG from in-memory image and mask buffers.
pub fn render_focus_png_bytes(
    rgb: &RgbImage,
    mask: &GrayImage,
    settings: &DefocusSettings,
) -> Result<Vec<u8>, CoreError> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err(CoreError::InvalidInput(
            "cannot export empty Focus PNG".into(),
        ));
    }
    let result = apply_background_defocus(rgb, mask, settings);
    let mut buf = Vec::new();
    let encoder = PngEncoder::new(Cursor::new(&mut buf));
    encoder
        .write_image(
            &result.data,
            result.width,
            result.height,
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| CoreError::InvalidInput(format!("PNG encode failed: {e}")))?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_defocus_sigma_matches_python() {
        assert_eq!(compute_defocus_sigma(0, 100, 0.5), 0.0);
        assert_eq!(compute_defocus_sigma(100, 100, 0.0), 0.0);
        let expected = (1000.0_f32 * 0.025 * 0.5_f32.powf(1.35)).max(0.5);
        assert!((compute_defocus_sigma(1000, 600, 0.5) - expected).abs() < 1e-4);
        assert!((compute_defocus_sigma(10, 10, 0.01) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_defocus_zero_strength_and_halo_free_background() {
        let w = 64u32;
        let h = 64u32;
        let mut rgb_data = vec![0u8; (w * h * 3) as usize];
        let mut mask_data = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 3;
                if (20..44).contains(&x) && (20..44).contains(&y) {
                    // Bright red foreground
                    rgb_data[idx] = 255;
                    rgb_data[idx + 1] = 0;
                    rgb_data[idx + 2] = 0;
                    mask_data[y * w as usize + x] = 255;
                } else {
                    // Dark blue background
                    rgb_data[idx] = 10;
                    rgb_data[idx + 1] = 20;
                    rgb_data[idx + 2] = 180;
                }
            }
        }
        let rgb = RgbImage {
            width: w,
            height: h,
            data: rgb_data,
        };
        let mask = GrayImage {
            width: w,
            height: h,
            data: mask_data,
        };

        let untouched = apply_background_defocus(&rgb, &mask, &DefocusSettings::new(0.0, 0, 1));
        assert_eq!(untouched, rgb);

        let defocused = apply_background_defocus(&rgb, &mask, &DefocusSettings::new(0.8, 0, 0));
        // Background pixels right next to the red subject must NOT pick up red bleeding.
        let adj_idx = (32 * w as usize + 19) * 3;
        assert!(
            defocused.data[adj_idx] <= 12,
            "unexpected red bleed into BG: {}",
            defocused.data[adj_idx]
        );
        // Center of subject remains crisp red.
        let fg_idx = (32 * w as usize + 32) * 3;
        assert_eq!(defocused.data[fg_idx], 255);
        assert_eq!(defocused.data[fg_idx + 2], 0);
    }

    #[test]
    fn test_render_focus_png_roundtrip() {
        let rgb = RgbImage {
            width: 16,
            height: 12,
            data: vec![128u8; 16 * 12 * 3],
        };
        let mask = GrayImage {
            width: 16,
            height: 12,
            data: vec![255u8; 16 * 12],
        };
        let png = render_focus_png_bytes(&rgb, &mask, &DefocusSettings::default()).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let (decoded, _) = crate::image_io::read_image_bytes(&png).unwrap();
        assert_eq!((decoded.width, decoded.height), (16, 12));
    }

    #[test]
    fn test_compute_defocused_background_suppresses_fg_bleed_without_compositing_fg() {
        let w = 64u32;
        let h = 64u32;
        let mut rgb_data = vec![0u8; (w * h * 3) as usize];
        let mut alpha_f32 = vec![0.0_f32; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 3;
                if (20..44).contains(&x) && (20..44).contains(&y) {
                    // Bright red foreground
                    rgb_data[idx] = 255;
                    rgb_data[idx + 1] = 0;
                    rgb_data[idx + 2] = 0;
                    alpha_f32[y * w as usize + x] = 1.0;
                } else {
                    // Dark blue background
                    rgb_data[idx] = 10;
                    rgb_data[idx + 1] = 20;
                    rgb_data[idx + 2] = 180;
                }
            }
        }
        let rgb = RgbImage {
            width: w,
            height: h,
            data: rgb_data,
        };

        assert_eq!(compute_defocused_background(&rgb, &alpha_f32, 0.0), rgb);
        assert_eq!(compute_defocused_background(&rgb, &[], 0.8), rgb);

        let bg = compute_defocused_background(&rgb, &alpha_f32, 0.8);
        // Background pixel adjacent to bright red foreground must not pick up red bleed.
        let adj_bg_idx = (32 * w as usize + 19) * 3;
        assert!(
            bg.data[adj_bg_idx] <= 12,
            "unexpected red bleed into BG: {}",
            bg.data[adj_bg_idx]
        );
        // Foreground boundary pixel (x=20, y=32) must receive pure blurred background,
        // NOT the sharp red foreground composited back.
        let fg_edge_idx = (32 * w as usize + 20) * 3;
        assert!(
            bg.data[fg_edge_idx] <= 20 && bg.data[fg_edge_idx + 2] >= 160,
            "expected blurred background under FG edge, got {:?}",
            &bg.data[fg_edge_idx..fg_edge_idx + 3]
        );
    }
}
