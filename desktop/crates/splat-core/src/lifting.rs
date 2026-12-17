//! Rim cleaning, color decontamination, and 3D Gaussian lifting.

use std::borrow::Cow;

use crate::bg_align::{median_f64, percentile_f64, resize_area_f32};
use crate::image_io::RgbImage;
use crate::mask::{morph_f32, reflect_101, MaskF32};
use crate::moge_post::{normalize_vec3, NormalMap, PointMap};

const MIN_DEPTH: f32 = 1e-4;
const MAX_OPACITY: f32 = 1.0 - 1e-4;
const DECONTAM_KERNEL_RADIUS: usize = 5;
const DECONTAM_SIGMA: f64 = 3.0;

/// Collection of 3D Gaussians in NDC-scaled or metric camera space.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Gaussians3D {
    pub means: Vec<[f32; 3]>,
    pub scales: Vec<[f32; 3]>,
    pub quats: Vec<[f32; 4]>,
    pub colors_lin: Vec<[f32; 3]>,
    pub opacities: Vec<f32>,
}

impl Gaussians3D {
    /// Number of Gaussians stored across all attribute vectors.
    pub fn len(&self) -> usize {
        self.means
            .len()
            .min(self.scales.len())
            .min(self.quats.len())
            .min(self.colors_lin.len())
            .min(self.opacities.len())
    }

    /// Returns `true` when there are zero Gaussians.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Configuration for lifting image pixels into 3D Gaussians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiftConfig {
    pub max_long_edge: u32,
    pub alpha_threshold: f32,
    pub radius_factor: f32,
    pub normal_thickness: f32,
    pub max_grazing_stretch: f32,
    pub opacity_overlap: f32,
}

impl LiftConfig {
    /// Default foreground lifting configuration matching `_DEFAULT_FG_CONFIG`.
    pub fn default_fg() -> Self {
        Self {
            max_long_edge: 4096,
            alpha_threshold: 0.08,
            radius_factor: 1.25,
            normal_thickness: 0.15,
            max_grazing_stretch: 3.0,
            opacity_overlap: 2.5,
        }
    }

    /// Budget-sized background lifting configuration matching `_lift_moge_background`.
    pub fn default_bg(budget: usize, orig_hw: (u32, u32)) -> Self {
        let target_px = budget.clamp(4096, 200_000) as f64;
        let pixels = (u64::from(orig_hw.0) * u64::from(orig_hw.1)).max(1) as f64;
        let scale = (target_px / pixels).sqrt().min(1.0);
        let long_edge = f64::from(orig_hw.0.max(orig_hw.1));
        let max_long_edge = ((long_edge * scale).round_ties_even() as u32).max(64);
        Self {
            max_long_edge,
            alpha_threshold: 0.5,
            radius_factor: 1.3,
            normal_thickness: 0.15,
            max_grazing_stretch: 12.0,
            opacity_overlap: 1.0,
        }
    }

    /// Size foreground lifting resolution to fit `fg_budget` matching `_budget_fg_config`.
    pub fn budget_fg(&self, alpha: &MaskF32, fg_budget: usize) -> Self {
        let native_long = alpha.width.max(alpha.height);
        let fg_px = alpha
            .data
            .iter()
            .filter(|&&a| a >= self.alpha_threshold)
            .count();
        if fg_px <= fg_budget || fg_budget == 0 {
            return Self {
                max_long_edge: native_long.min(self.max_long_edge).max(1),
                ..*self
            };
        }
        let target_px = ((fg_budget as f64 * 0.97).floor() as usize).max(1);
        let scale = (target_px as f64 / fg_px as f64).sqrt();
        let scaled_edge = ((f64::from(native_long) * scale).floor() as u32)
            .max(64)
            .min(native_long);
        Self {
            max_long_edge: self.max_long_edge.min(scaled_edge),
            ..*self
        }
    }

    /// Full-scene lifting configuration sized to `limit` matching `_full_scene_config`.
    pub fn full_scene(work_hw: (u32, u32), limit: usize) -> Self {
        let target_px = ((limit as f64 * 0.97).floor() as usize).max(4096);
        let pixels = (u64::from(work_hw.0) * u64::from(work_hw.1)).max(1) as f64;
        let scale = (target_px as f64 / pixels).sqrt().min(1.0);
        let long_edge = f64::from(work_hw.0.max(work_hw.1));
        let max_long_edge = ((long_edge * scale).floor() as u32).clamp(64, 4096);
        Self {
            max_long_edge,
            alpha_threshold: 0.5,
            radius_factor: 1.25,
            normal_thickness: 0.15,
            max_grazing_stretch: 12.0,
            opacity_overlap: 1.0,
        }
    }
}

impl Default for LiftConfig {
    fn default() -> Self {
        Self::default_fg()
    }
}

/// Snap flying rim/edge depths and normals to the nearest reliable interior foreground pixel.
pub fn clean_foreground_edge_depth(
    pts: &PointMap,
    nrm: &NormalMap,
    alpha: &MaskF32,
) -> (PointMap, NormalMap) {
    let w = pts.width as usize;
    let h = pts.height as usize;
    if w == 0 || h == 0 {
        return (pts.clone(), nrm.clone());
    }
    assert_eq!((pts.width, pts.height), (nrm.width, nrm.height));
    assert_eq!((pts.width, pts.height), (alpha.width, alpha.height));
    let n = w * h;
    assert_eq!(pts.xyz.len(), n);
    assert_eq!(nrm.nrm.len(), n);
    assert_eq!(alpha.data.len(), n);

    let mut out_pts = pts.clone();
    let mut out_nrm = nrm.clone();

    let reliable = reliable_interior_mask(&pts.xyz, &alpha.data, w, h);
    if !reliable.iter().any(|&b| b) {
        return (out_pts, out_nrm);
    }

    let has_rim = alpha
        .data
        .iter()
        .zip(reliable.iter())
        .any(|(&a, &rel)| a >= 0.02 && !rel);
    if !has_rim {
        return (out_pts, out_nrm);
    }

    let nearest = edt_nearest_coords(&reliable, w, h);
    for i in 0..n {
        if alpha.data[i] < 0.02 || reliable[i] {
            continue;
        }
        let (ny, nx) = nearest[i];
        let ni = ny * w + nx;
        let src_p = pts.xyz[i];
        let tgt_p = pts.xyz[ni];
        if src_p[0].is_finite()
            && src_p[1].is_finite()
            && src_p[2].is_finite()
            && src_p[2] > MIN_DEPTH
        {
            let scale = tgt_p[2] / src_p[2].max(MIN_DEPTH);
            out_pts.xyz[i] = [src_p[0] * scale, src_p[1] * scale, src_p[2] * scale];
        } else {
            out_pts.xyz[i] = tgt_p;
        }
        out_nrm.nrm[i] = nrm.nrm[ni];
    }

    (out_pts, out_nrm)
}

fn reliable_interior_mask(xyz: &[[f32; 3]], alpha: &[f32], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let solid: Vec<bool> = (0..n)
        .map(|i| {
            let z = xyz[i][2];
            alpha[i] >= 0.85 && z.is_finite() && z > MIN_DEPTH
        })
        .collect();
    if !solid.iter().any(|&b| b) {
        return solid;
    }

    let radius = (f64::from(w.max(h) as u32) * 0.002)
        .round_ties_even()
        .clamp(1.0, 4.0) as i32;
    let solid_f32: Vec<f32> = solid.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let eroded_f32 = morph_f32(&solid_f32, w, h, -radius);
    let mut eroded: Vec<bool> = eroded_f32.into_iter().map(|v| v > 0.5).collect();
    if !eroded.iter().any(|&b| b) {
        eroded = solid;
    }

    let vals_f32: Vec<f32> = (0..n)
        .filter_map(|i| eroded[i].then_some(xyz[i][2]))
        .collect();
    let vals_f64: Vec<f64> = vals_f32.iter().map(|&v| f64::from(v)).collect();
    let med_z = median_f64(vals_f64);
    let iqr = percentile_f64(&vals_f32, 75.0) - percentile_f64(&vals_f32, 25.0);
    let tol = (0.35 * med_z).max(3.0 * iqr.max(0.05 * med_z));

    let reliable: Vec<bool> = (0..n)
        .map(|i| eroded[i] && (f64::from(xyz[i][2]) - med_z).abs() <= tol)
        .collect();
    if reliable.iter().any(|&b| b) {
        reliable
    } else {
        eroded
    }
}

/// Exact O(W*H) 2D Euclidean distance transform returning `(nearest_y, nearest_x)` for each pixel.
fn edt_nearest_coords(feature: &[bool], w: usize, h: usize) -> Vec<(usize, usize)> {
    let n = w * h;
    let mut best_y = vec![u32::MAX; n];

    // Pass 1: exact vertical 1D distance per column.
    for x in 0..w {
        let mut last_y: Option<usize> = None;
        for y in 0..h {
            let idx = y * w + x;
            if feature[idx] {
                last_y = Some(y);
                best_y[idx] = y as u32;
            } else if let Some(ly) = last_y {
                best_y[idx] = ly as u32;
            }
        }
        let mut next_y: Option<usize> = None;
        for y in (0..h).rev() {
            let idx = y * w + x;
            if feature[idx] {
                next_y = Some(y);
            } else if let Some(ny) = next_y {
                let cur = best_y[idx];
                if cur == u32::MAX || (ny - y) < (y - cur as usize) {
                    best_y[idx] = ny as u32;
                }
            }
        }
    }

    // Pass 2: Felzenszwalb & Huttenlocher lower envelope per row.
    let mut out = vec![(0usize, 0usize); n];
    let mut v = vec![0usize; w];
    let mut z = vec![0.0_f64; w + 1];
    let mut f = vec![0.0_f64; w];

    for y in 0..h {
        let row = y * w;
        for q in 0..w {
            let by = best_y[row + q];
            if by == u32::MAX {
                f[q] = f64::INFINITY;
            } else {
                let dy = y as isize - by as isize;
                f[q] = (dy * dy) as f64;
            }
        }

        let mut k = 0usize;
        for q in 0..w {
            if !f[q].is_finite() {
                continue;
            }
            let qf = q as f64;
            let q2_fq = qf * qf + f[q];
            let mut s = f64::NEG_INFINITY;
            while k > 0 {
                let vk = v[k - 1] as f64;
                s = (q2_fq - (vk * vk + f[v[k - 1]])) / (2.0 * (qf - vk));
                if s <= z[k - 1] {
                    k -= 1;
                } else {
                    break;
                }
            }
            if k == 0 {
                z[0] = f64::NEG_INFINITY;
            } else {
                z[k] = s;
            }
            v[k] = q;
            z[k + 1] = f64::INFINITY;
            k += 1;
        }

        if k == 0 {
            continue;
        }
        let mut cur = 0usize;
        for x in 0..w {
            let xf = x as f64;
            while z[cur + 1] < xf {
                cur += 1;
            }
            let nx = v[cur];
            let ny = best_y[row + nx] as usize;
            out[row + x] = (ny, nx);
        }
    }

    out
}

/// Reduce background color bleed at semi-transparent foreground edges.
pub fn decontaminate_edge_colors(rgb: &RgbImage, alpha: &MaskF32) -> RgbImage {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    if w == 0 || h == 0 {
        return rgb.clone();
    }
    assert_eq!((rgb.width, rgb.height), (alpha.width, alpha.height));
    let n = w * h;
    assert_eq!(rgb.data.len(), n * 3);
    assert_eq!(alpha.data.len(), n);

    let kernel = gaussian_kernel_1d_sigma(DECONTAM_KERNEL_RADIUS, DECONTAM_SIGMA);
    let mut planes = vec![0.0_f32; n * 4];
    for i in 0..n {
        let solid = if alpha.data[i] >= 0.95 { 1.0 } else { 0.0 };
        let base = i * 4;
        planes[base] = solid;
        planes[base + 1] = f32::from(rgb.data[i * 3]) * solid;
        planes[base + 2] = f32::from(rgb.data[i * 3 + 1]) * solid;
        planes[base + 3] = f32::from(rgb.data[i * 3 + 2]) * solid;
    }

    let blurred = separable_blur_4ch(&planes, w, h, &kernel, DECONTAM_KERNEL_RADIUS);
    let mut out = rgb.data.clone();
    for i in 0..n {
        let a = alpha.data[i];
        if a >= 0.95 {
            continue;
        }
        let base = i * 4;
        let est_s = blurred[base];
        if est_s <= MIN_DEPTH {
            continue;
        }
        let blend = (a / 0.95).clamp(0.0, 1.0);
        let denom = est_s.max(MIN_DEPTH);
        for c in 0..3 {
            let orig = f32::from(rgb.data[i * 3 + c]);
            let fg_est = blurred[base + 1 + c] / denom;
            let blended = orig * (1.0 - blend) + fg_est * blend;
            out[i * 3 + c] = blended.clamp(0.0, 255.0).round_ties_even() as u8;
        }
    }

    RgbImage {
        width: rgb.width,
        height: rgb.height,
        data: out,
    }
}

fn gaussian_kernel_1d_sigma(radius: usize, sigma: f64) -> Vec<f32> {
    let ksize = 2 * radius + 1;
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

fn separable_blur_4ch(src: &[f32], w: usize, h: usize, kernel: &[f32], radius: usize) -> Vec<f32> {
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; w * h * 4];
    let mut dst = vec![0.0_f32; w * h * 4];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 4];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = reflect_101(x as isize + ki as isize - r, w);
                let base = (row + sx) * 4;
                for c in 0..4 {
                    acc[c] += src[base + c] * kw;
                }
            }
            let out_base = (row + x) * 4;
            tmp[out_base..out_base + 4].copy_from_slice(&acc);
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 4];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = reflect_101(y as isize + ki as isize - r, h);
                let base = (sy * w + x) * 4;
                for c in 0..4 {
                    acc[c] += tmp[base + c] * kw;
                }
            }
            let out_base = (y * w + x) * 4;
            dst[out_base..out_base + 4].copy_from_slice(&acc);
        }
    }
    dst
}

/// Lift masked image pixels into NDC-scaled `Gaussians3D`.
pub fn lift_gaussians(
    rgb: &RgbImage,
    alpha: &MaskF32,
    pts: &PointMap,
    nrm: &NormalMap,
    focal_px: f32,
    ndc_size: Option<(f32, f32)>,
    cfg: &LiftConfig,
) -> Gaussians3D {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    if w == 0 || h == 0 {
        return Gaussians3D::default();
    }
    assert_eq!((rgb.width, rgb.height), (alpha.width, alpha.height));
    assert_eq!((rgb.width, rgb.height), (pts.width, pts.height));
    assert_eq!((rgb.width, rgb.height), (nrm.width, nrm.height));
    let n = w * h;
    assert_eq!(rgb.data.len(), n * 3);
    assert_eq!(alpha.data.len(), n);
    assert_eq!(pts.xyz.len(), n);
    assert_eq!(nrm.nrm.len(), n);

    let (work_rgb, work_alpha, work_pts, work_nrm, work_focal, work_ndc) =
        downsample_inputs(rgb, alpha, pts, nrm, focal_px, ndc_size, cfg.max_long_edge);

    let work_w = work_rgb.width as usize;
    let work_h = work_rgb.height as usize;
    let (ndc_w, ndc_h) = work_ndc;
    let work_n = work_w * work_h;

    let mut means = Vec::new();
    let mut scales = Vec::new();
    let mut quats = Vec::new();
    let mut colors_lin = Vec::new();
    let mut opacities = Vec::new();

    let s_vec = [
        2.0 * f64::from(work_focal) / f64::from(ndc_w.max(1e-6)),
        2.0 * f64::from(work_focal) / f64::from(ndc_h.max(1e-6)),
        1.0,
    ];
    let safe_focal = work_focal.max(1e-3);

    for i in 0..work_n {
        let a = work_alpha.data[i];
        if a < cfg.alpha_threshold {
            continue;
        }
        let p = work_pts.xyz[i];
        let nr = work_nrm.nrm[i];
        if !p[0].is_finite()
            || !p[1].is_finite()
            || !p[2].is_finite()
            || p[2] <= MIN_DEPTH
            || !nr[0].is_finite()
            || !nr[1].is_finite()
            || !nr[2].is_finite()
        {
            continue;
        }

        let z = p[2];
        means.push([
            p[0] * (2.0 * work_focal) / ndc_w.max(1e-6),
            p[1] * (2.0 * work_focal) / ndc_h.max(1e-6),
            z,
        ]);

        let (scale_ndc, quat_ndc) = ndc_scale_and_quat(p, nr, z, safe_focal, s_vec, cfg);
        scales.push(scale_ndc);
        quats.push(quat_ndc);

        let rgb_off = i * 3;
        colors_lin.push([
            srgb_to_linear_u8(work_rgb.data[rgb_off]),
            srgb_to_linear_u8(work_rgb.data[rgb_off + 1]),
            srgb_to_linear_u8(work_rgb.data[rgb_off + 2]),
        ]);

        let clamped = a.clamp(0.0, MAX_OPACITY);
        let opac = if cfg.opacity_overlap > 1.0 {
            1.0 - (1.0 - clamped).powf(1.0 / cfg.opacity_overlap)
        } else {
            clamped
        };
        opacities.push(opac);
    }

    Gaussians3D {
        means,
        scales,
        quats,
        colors_lin,
        opacities,
    }
}

type DownsampledInputs<'a> = (
    Cow<'a, RgbImage>,
    Cow<'a, MaskF32>,
    Cow<'a, PointMap>,
    Cow<'a, NormalMap>,
    f32,
    (f32, f32),
);

fn downsample_inputs<'a>(
    rgb: &'a RgbImage,
    alpha: &'a MaskF32,
    pts: &'a PointMap,
    nrm: &'a NormalMap,
    focal_px: f32,
    ndc_size: Option<(f32, f32)>,
    max_long_edge: u32,
) -> DownsampledInputs<'a> {
    let w = rgb.width;
    let h = rgb.height;
    let long_edge = w.max(h);
    let base_ndc = ndc_size.unwrap_or((w as f32, h as f32));
    if long_edge <= max_long_edge || max_long_edge == 0 {
        return (
            Cow::Borrowed(rgb),
            Cow::Borrowed(alpha),
            Cow::Borrowed(pts),
            Cow::Borrowed(nrm),
            focal_px,
            base_ndc,
        );
    }

    let scale = f64::from(max_long_edge) / f64::from(long_edge);
    let w_ds = ((f64::from(w) * scale).round_ties_even() as usize).max(1);
    let h_ds = ((f64::from(h) * scale).round_ties_even() as usize).max(1);
    let src_w = w as usize;
    let src_h = h as usize;
    let src_n = src_w * src_h;
    let dst_n = w_ds * h_ds;

    // Area-resize RGB channels matching cv2.INTER_AREA.
    let mut rgb_ds_data = vec![0_u8; dst_n * 3];
    let mut chan_buf = vec![0.0_f32; src_n];
    for c in 0..3 {
        for (dst, px) in chan_buf.iter_mut().zip(rgb.data.as_chunks::<3>().0.iter()) {
            *dst = f32::from(px[c]);
        }
        let resized = resize_area_f32(&chan_buf, src_w, src_h, w_ds, h_ds);
        for (dst, &val) in rgb_ds_data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(resized.iter())
        {
            dst[c] = val.clamp(0.0, 255.0).round_ties_even() as u8;
        }
    }

    let alpha_ds_data = resize_area_f32(&alpha.data, src_w, src_h, w_ds, h_ds);

    // Nearest-neighbor resize of depth Z matching cv2.INTER_NEAREST, then uniform pinhole ray XYZ.
    let denom = f64::from(focal_px.max(1e-3));
    let mut pts_ds_xyz = Vec::with_capacity(dst_n);
    for dy in 0..h_ds {
        let sy = ((dy * src_h) / h_ds).min(src_h - 1);
        let y_px = (dy as f64 + 0.5) * (src_h as f64 / h_ds as f64);
        let y_ray = (y_px - src_h as f64 * 0.5) / denom;
        let src_row = sy * src_w;
        for dx in 0..w_ds {
            let sx = ((dx * src_w) / w_ds).min(src_w - 1);
            let x_px = (dx as f64 + 0.5) * (src_w as f64 / w_ds as f64);
            let x_ray = (x_px - src_w as f64 * 0.5) / denom;
            let z = pts.xyz[src_row + sx][2];
            let z_f64 = f64::from(z);
            pts_ds_xyz.push([(z_f64 * x_ray) as f32, (z_f64 * y_ray) as f32, z]);
        }
    }

    // Area-resize normals and re-normalize.
    let mut nrm_chans = [Vec::new(), Vec::new(), Vec::new()];
    for (c, slot) in nrm_chans.iter_mut().enumerate() {
        for (dst, nr) in chan_buf.iter_mut().zip(nrm.nrm.iter()) {
            *dst = nr[c];
        }
        *slot = resize_area_f32(&chan_buf, src_w, src_h, w_ds, h_ds);
    }
    let nrm_ds_vec: Vec<[f32; 3]> = nrm_chans[0]
        .iter()
        .zip(nrm_chans[1].iter())
        .zip(nrm_chans[2].iter())
        .map(|((&nx, &ny), &nz)| normalize_vec3([nx, ny, nz], [0.0, 0.0, 1.0]))
        .collect();

    (
        Cow::Owned(RgbImage {
            width: w_ds as u32,
            height: h_ds as u32,
            data: rgb_ds_data,
        }),
        Cow::Owned(MaskF32 {
            width: w_ds as u32,
            height: h_ds as u32,
            data: alpha_ds_data,
        }),
        Cow::Owned(PointMap {
            width: w_ds as u32,
            height: h_ds as u32,
            xyz: pts_ds_xyz,
        }),
        Cow::Owned(NormalMap {
            width: w_ds as u32,
            height: h_ds as u32,
            nrm: nrm_ds_vec,
        }),
        (f64::from(focal_px) * scale) as f32,
        (
            (f64::from(base_ndc.0) * scale) as f32,
            (f64::from(base_ndc.1) * scale) as f32,
        ),
    )
}

fn srgb_to_linear_u8(c: u8) -> f32 {
    let srgb = f32::from(c) / 255.0;
    if srgb <= 0.04045 {
        srgb / 12.92
    } else {
        ((srgb + 0.055) / 1.055).powf(2.4)
    }
}

fn tangent_frame_and_stretch(
    p: [f32; 3],
    normal: [f32; 3],
    max_stretch: f32,
) -> ([[f64; 3]; 3], f64) {
    let n32 = normalize_vec3(normal, [0.0, 0.0, 1.0]);
    let n = [f64::from(n32[0]), f64::from(n32[1]), f64::from(n32[2])];

    if max_stretch <= 1.0 {
        let q = normal_to_quaternion(n32);
        return (rot_from_quat_f64(q), 1.0);
    }

    let p64 = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
    let p_norm = norm3(p64).max(1e-6);
    let v = [p64[0] / p_norm, p64[1] / p_norm, p64[2] / p_norm];
    let ndotv = dot3(n, v);
    let cos_angle = ndotv.abs();
    let stretch = f64::from(max_stretch).min(1.0 / cos_angle.max(1e-3));

    let u = [
        v[0] - ndotv * n[0],
        v[1] - ndotv * n[1],
        v[2] - ndotv * n[2],
    ];
    let u_norm = norm3(u);
    let ref_ax = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1_fb = normalize3_f64(cross3(ref_ax, n), [1.0, 0.0, 0.0]);
    let t1 = if u_norm > 1e-4 {
        [u[0] / u_norm, u[1] / u_norm, u[2] / u_norm]
    } else {
        t1_fb
    };
    let t2 = normalize3_f64(cross3(n, t1), [0.0, 1.0, 0.0]);

    // Columns are [t1, t2, n].
    let rot = [
        [t1[0], t2[0], n[0]],
        [t1[1], t2[1], n[1]],
        [t1[2], t2[2], n[2]],
    ];
    (rot, stretch)
}

fn ndc_scale_and_quat(
    p: [f32; 3],
    normal: [f32; 3],
    z: f32,
    safe_focal: f32,
    s_vec: [f64; 3],
    cfg: &LiftConfig,
) -> ([f32; 3], [f32; 4]) {
    let r_xy = f64::from((z / (2.0 * safe_focal)) * cfg.radius_factor);
    let r_z = r_xy * f64::from(cfg.normal_thickness);
    let (rot_cam, stretch) = tangent_frame_and_stretch(p, normal, cfg.max_grazing_stretch);
    let radii = [r_xy * stretch, r_xy, r_z];

    let mut transform = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            transform[r][c] = s_vec[r] * rot_cam[r][c] * radii[c];
        }
    }

    let (singular_vals, u_mat) = svd_3x3(transform);
    let quat = quat_from_rot_f64(u_mat);
    (
        [
            singular_vals[0] as f32,
            singular_vals[1] as f32,
            singular_vals[2] as f32,
        ],
        quat,
    )
}

/// Convert a single unit normal into a `(w, x, y, z)` unit quaternion rotating `+Z` onto `normal`.
pub(crate) fn normal_to_quaternion(normal: [f32; 3]) -> [f32; 4] {
    let n = normalize_vec3(normal, [0.0, 0.0, 1.0]);
    let w = 1.0 + n[2];
    let (qw, qx, qy, qz) = if w < 1e-6 {
        (0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32)
    } else {
        (w, -n[1], n[0], 0.0_f32)
    };
    let qn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt().max(1e-6);
    [qw / qn, qx / qn, qy / qn, qz / qn]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3_f64(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n.is_finite() && n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        fallback
    }
}

/// One-sided Hestenes-Jacobi SVD for a 3x3 matrix `M = U * diag(s) * V^T`,
/// returning descending `(s, U)` with `det(U) = +1`.
pub(crate) fn svd_3x3(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut cols = [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ];

    for _ in 0..24 {
        let mut converged = true;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let alpha = dot3(cols[p], cols[p]);
            let beta = dot3(cols[q], cols[q]);
            let gamma = dot3(cols[p], cols[q]);
            let thresh = 1e-15 * (alpha * beta).sqrt();
            if gamma.abs() <= thresh {
                continue;
            }
            converged = false;
            let zeta = (beta - alpha) / (2.0 * gamma);
            let t = if zeta >= 0.0 {
                1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
            } else {
                -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;

            let ap = cols[p];
            let aq = cols[q];
            for r in 0..3 {
                cols[p][r] = c * ap[r] - s * aq[r];
                cols[q][r] = s * ap[r] + c * aq[r];
            }
        }
        if converged {
            break;
        }
    }

    let mut pairs = [
        (norm3(cols[0]), cols[0]),
        (norm3(cols[1]), cols[1]),
        (norm3(cols[2]), cols[2]),
    ];
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let s = [pairs[0].0, pairs[1].0, pairs[2].0];
    if s[0] <= 1e-15 {
        return (
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
    }

    let u0 = normalize3_f64(pairs[0].1, [1.0, 0.0, 0.0]);
    let u1_raw = if s[1] > 1e-15 {
        let proj = dot3(pairs[1].1, u0);
        [
            pairs[1].1[0] - proj * u0[0],
            pairs[1].1[1] - proj * u0[1],
            pairs[1].1[2] - proj * u0[2],
        ]
    } else {
        let ref_ax = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        cross3(ref_ax, u0)
    };
    let u1 = normalize3_f64(u1_raw, {
        let ref_ax = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3_f64(cross3(ref_ax, u0), [0.0, 1.0, 0.0])
    });
    // u2 = u0 x u1 ensures exact right-handed basis (det(U) = +1),
    // matching torch SVD + `if det(U) < 0: U[:, -1] *= -1`.
    let u2 = normalize3_f64(cross3(u0, u1), [0.0, 0.0, 1.0]);

    let u_mat = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];
    (s, u_mat)
}

/// Convert a `(w, x, y, z)` quaternion to a `3x3` rotation matrix in `f64`.
pub(crate) fn rot_from_quat_f64(q: [f32; 4]) -> [[f64; 3]; 3] {
    let q0 = f64::from(q[0]);
    let q1 = f64::from(q[1]);
    let q2 = f64::from(q[2]);
    let q3 = f64::from(q[3]);
    let norm = (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt();
    let (w, x, y, z) = if norm.is_finite() && norm > 1e-8 {
        (q0 / norm, q1 / norm, q2 / norm, q3 / norm)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Convert a `3x3` proper rotation matrix into a unit `(w, x, y, z)` quaternion.
pub(crate) fn quat_from_rot_f64(r: [[f64; 3]; 3]) -> [f32; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1e-12 {
        [
            (q[0] / n) as f32,
            (q[1] / n) as f32,
            (q[2] / n) as f32,
            (q[3] / n) as f32,
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svd_3x3_and_quat_roundtrip_covariance() {
        let m = [[0.4, -0.15, 0.02], [0.1, 0.35, -0.05], [-0.03, 0.08, 0.25]];
        let (s, u) = svd_3x3(m);
        assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] > 0.0);
        let q = quat_from_rot_f64(u);
        let r_back = rot_from_quat_f64(q);

        // Verify M @ M^T == R_back @ diag(s^2) @ R_back^T.
        for i in 0..3 {
            for j in 0..3 {
                let mmt = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
                let rsr = r_back[i][0] * s[0] * s[0] * r_back[j][0]
                    + r_back[i][1] * s[1] * s[1] * r_back[j][1]
                    + r_back[i][2] * s[2] * s[2] * r_back[j][2];
                assert!(
                    (mmt - rsr).abs() < 1e-5,
                    "cov mismatch ({i},{j}): {mmt} vs {rsr}"
                );
            }
        }
    }

    #[test]
    fn test_edt_nearest_coords_matches_bruteforce() {
        let (w, h) = (17usize, 13usize);
        let mut feat = vec![false; w * h];
        feat[2 * w + 3] = true;
        feat[9 * w + 14] = true;
        feat[6 * w + 8] = true;

        let got = edt_nearest_coords(&feat, w, h);
        for y in 0..h {
            for x in 0..w {
                let (gy, gx) = got[y * w + x];
                assert!(feat[gy * w + gx]);
                let got_d2 = (y as isize - gy as isize).pow(2) + (x as isize - gx as isize).pow(2);
                let mut best_d2 = isize::MAX;
                for fy in 0..h {
                    for fx in 0..w {
                        if feat[fy * w + fx] {
                            let d2 = (y as isize - fy as isize).pow(2)
                                + (x as isize - fx as isize).pow(2);
                            best_d2 = best_d2.min(d2);
                        }
                    }
                }
                assert_eq!(got_d2, best_d2, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn test_lift_configs_match_python_formulas() {
        let fg = LiftConfig::default_fg();
        assert_eq!(fg.max_long_edge, 4096);
        assert!((fg.alpha_threshold - 0.08).abs() < 1e-6);
        assert!((fg.opacity_overlap - 2.5).abs() < 1e-6);

        // Example.webp: 696x696 padded BG with budget 330_000 -> max_long_edge = 447.
        let bg = LiftConfig::default_bg(330_000, (696, 696));
        assert_eq!(bg.max_long_edge, 447);
        assert!((bg.max_grazing_stretch - 12.0).abs() < 1e-6);

        let mut alpha = MaskF32 {
            width: 100,
            height: 200,
            data: vec![0.0; 100 * 200],
        };
        for y in 80..120 {
            for x in 30..70 {
                alpha.data[y * 100 + x] = 1.0;
            }
        }
        assert_eq!(fg.budget_fg(&alpha, 2000).max_long_edge, 200);
        let scaled = fg.budget_fg(&alpha, 400);
        assert!((90..=100).contains(&scaled.max_long_edge));
    }

    #[test]
    fn test_downsample_pinhole_grid_uniformity_and_grazing_stretch() {
        let (w, h) = (195u32, 293u32);
        let focal = 600.0f32;
        let n = (w * h) as usize;
        let rgb = RgbImage {
            width: w,
            height: h,
            data: vec![180; n * 3],
        };
        let mut alpha = MaskF32 {
            width: w,
            height: h,
            data: vec![0.0; n],
        };
        let mut xyz = Vec::with_capacity(n);
        for y in 0..h {
            let y_ray = (y as f32 + 0.5 - h as f32 * 0.5) / focal;
            for x in 0..w {
                let x_ray = (x as f32 + 0.5 - w as f32 * 0.5) / focal;
                xyz.push([2.0 * x_ray, 2.0 * y_ray, 2.0]);
                if (80..220).contains(&y) && (60..140).contains(&x) {
                    alpha.data[(y * w + x) as usize] = 1.0;
                }
            }
        }
        let pts = PointMap {
            width: w,
            height: h,
            xyz,
        };
        let nrm = NormalMap {
            width: w,
            height: h,
            nrm: vec![[0.0, 0.0, 1.0]; n],
        };
        let mut cfg = LiftConfig::default_fg();
        cfg.max_long_edge = 153;
        let g = lift_gaussians(&rgb, &alpha, &pts, &nrm, focal, None, &cfg);
        assert!(!g.is_empty());

        let mut xs: Vec<f32> = g.means.iter().map(|m| m[0] / m[2]).collect();
        xs.sort_by(f32::total_cmp);
        xs.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        assert!(xs.len() > 10);
        let diffs: Vec<f32> = xs.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let var = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / diffs.len() as f32;
        assert!(
            var.sqrt() < 1e-4,
            "non-uniform x spacing std={}",
            var.sqrt()
        );
    }
}
