//! Hybrid inverse-depth Poisson stitching, border extrapolation, and normal recomputation.

use crate::image_io::GrayImage;
use crate::mask::{dilate_mask_ellipse, reflect_101};
use crate::moge_post::{normalize_vec3, resize_linear_channels, NormalMap, PointMap};

const MIN_DEPTH: f32 = 1e-4;
const MAX_POISSON_EDGE: usize = 256;
const POISSON_GUIDANCE_WEIGHT: f64 = 0.5;
const SCALE_MIN: f64 = 0.25;
const SCALE_MAX: f64 = 4.0;
const SLOPE_GAUSSIAN_9_SIGMA2: [f64; 9] = [
    0.028_532_347_733_707_14,
    0.067_234_488_903_306_6,
    0.124_009_327_539_394_4,
    0.179_043_861_775_241,
    0.202_359_948_096_701_63,
    0.179_043_861_775_241,
    0.124_009_327_539_394_4,
    0.067_234_488_903_306_6,
    0.028_532_347_733_707_14,
];

/// Align MoGe-2 hole and border depth/normals seamlessly to the real foreground pass.
///
/// Uses damped Poisson `1 / Z` stitching inside `hole_mask`, damped `1 / Z` edge-slope
/// extrapolation on the four `pad` borders, finite-difference surface normal recomputation in
/// filled zones, and exact `fg_pts` / `fg_nrm` on all valid unmasked interior pixels.
pub fn align_moge_background(
    bg_pts: &PointMap,
    bg_nrm: &NormalMap,
    fg_pts: &PointMap,
    fg_nrm: &NormalMap,
    hole_mask: &GrayImage,
    pad: u32,
) -> (PointMap, NormalMap) {
    let w = fg_pts.width as usize;
    let h = fg_pts.height as usize;
    let pad_u = pad as usize;
    let ext_w = w + 2 * pad_u;
    let ext_h = h + 2 * pad_u;

    if w == 0 || h == 0 {
        return (
            PointMap {
                width: ext_w as u32,
                height: ext_h as u32,
                xyz: Vec::new(),
            },
            NormalMap {
                width: ext_w as u32,
                height: ext_h as u32,
                nrm: Vec::new(),
            },
        );
    }

    let n = w * h;
    assert_eq!(fg_pts.xyz.len(), n);
    assert_eq!(fg_nrm.nrm.len(), n);

    let fg_z: Vec<f32> = fg_pts.xyz.iter().map(|p| p[2]).collect();
    let bg_z = extract_bg_depth(bg_pts, w, h, pad_u);
    let hole_bool = extract_hole_bool(hole_mask, w, h);

    let inner_inv = fill_hole_inv_depth(&fg_z, &bg_z, &hole_bool, w, h);
    let ext_inv = extrapolate_border_inv_depth(&inner_inv, w as u32, h as u32, pad);
    let z_ext: Vec<f32> = ext_inv
        .iter()
        .map(|&inv| 1.0 / inv.max(MIN_DEPTH))
        .collect();

    let focal_px = recover_focal_px_from_points(fg_pts);
    let mut pts_ext = points_from_depth(&z_ext, ext_w, ext_h, focal_px);
    let z_sign = normal_z_sign(fg_nrm, bg_nrm, &hole_bool);
    let mut nrm_ext = normals_from_points(&pts_ext, ext_w, ext_h, z_sign);

    for y in 0..h {
        let in_row = y * w;
        let out_row = (y + pad_u) * ext_w + pad_u;
        for x in 0..w {
            let i_in = in_row + x;
            if hole_bool[i_in] {
                continue;
            }
            let p = fg_pts.xyz[i_in];
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > MIN_DEPTH {
                pts_ext[out_row + x] = p;
            }
            let nr = fg_nrm.nrm[i_in];
            if nr[0].is_finite() && nr[1].is_finite() && nr[2].is_finite() {
                nrm_ext[out_row + x] = nr;
            }
        }
    }

    (
        PointMap {
            width: ext_w as u32,
            height: ext_h as u32,
            xyz: pts_ext,
        },
        NormalMap {
            width: ext_w as u32,
            height: ext_h as u32,
            nrm: nrm_ext,
        },
    )
}

/// Continue inverse depth outward across all four `pad` borders using damped edge slopes.
pub fn extrapolate_border_inv_depth(
    inv_depth: &[f32],
    width: u32,
    height: u32,
    pad: u32,
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let p = pad as usize;
    if p == 0 || w == 0 || h == 0 {
        return inv_depth.to_vec();
    }
    assert_eq!(inv_depth.len(), w * h);

    let p1 = percentile_f64(inv_depth, 1.0);
    let p99 = percentile_f64(inv_depth, 99.0);
    let d_floor = (f64::from(MIN_DEPTH)).max(p1 * 0.5) as f32;
    let d_ceil = f64::from(d_floor).max(p99 * 1.5) as f32;

    let horiz = extrapolate_1d_edges(inv_depth, h, w, p, d_floor, d_ceil);
    let horiz_w = w + 2 * p;
    let horiz_t = transpose_f32(&horiz, h, horiz_w);
    let ext_t = extrapolate_1d_edges(&horiz_t, horiz_w, h, p, d_floor, d_ceil);
    transpose_f32(&ext_t, horiz_w, h + 2 * p)
}

fn extract_bg_depth(bg_pts: &PointMap, w: usize, h: usize, pad: usize) -> Vec<f32> {
    let bw = bg_pts.width as usize;
    let bh = bg_pts.height as usize;
    if bw == 0 || bh == 0 || bg_pts.xyz.len() < bw * bh {
        return vec![f32::NAN; w * h];
    }
    if bw == w && bh == h {
        return bg_pts.xyz[..w * h].iter().map(|p| p[2]).collect();
    }
    if pad > 0 && bw == w + 2 * pad && bh == h + 2 * pad {
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            let row = (y + pad) * bw + pad;
            for x in 0..w {
                out.push(bg_pts.xyz[row + x][2]);
            }
        }
        return out;
    }
    let raw_z: Vec<f32> = bg_pts.xyz[..bw * bh].iter().map(|p| p[2]).collect();
    resize_linear_channels(&raw_z, bw, bh, w, h, 1)
}

fn extract_hole_bool(hole_mask: &GrayImage, w: usize, h: usize) -> Vec<bool> {
    let mw = hole_mask.width as usize;
    let mh = hole_mask.height as usize;
    if mw == 0 || mh == 0 || hole_mask.data.len() < mw * mh {
        return vec![false; w * h];
    }
    if mw == w && mh == h {
        return hole_mask.data[..w * h].iter().map(|&v| v > 0).collect();
    }
    resize_nearest_pred(&hole_mask.data[..mw * mh], mw, mh, w, h, |v| v > 0)
}

pub(crate) fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let n = vals.len();
    let mid = n / 2;
    let (_, hi_ref, _) = vals.select_nth_unstable_by(mid, f64::total_cmp);
    let hi = *hi_ref;
    if n % 2 == 1 {
        hi
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(hi);
        0.5 * (lo + hi)
    }
}

pub(crate) fn percentile_f64(vals: &[f32], q: f64) -> f64 {
    let mut finite: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .collect();
    if finite.is_empty() {
        return f64::from(MIN_DEPTH);
    }
    let n = finite.len();
    let pos = (q / 100.0) * (n - 1) as f64;
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    let frac = pos - lo_idx as f64;
    let (_, lo_val_ref, right) = finite.select_nth_unstable_by(lo_idx, f64::total_cmp);
    let lo_val = *lo_val_ref;
    if hi_idx == lo_idx {
        lo_val
    } else {
        let hi_val = right
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(lo_val);
        lo_val * (1.0 - frac) + hi_val * frac
    }
}

fn safe_inv_depth(z: &[f32]) -> Vec<f32> {
    let valid_vals: Vec<f64> = z
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > MIN_DEPTH)
        .map(f64::from)
        .collect();
    let fill = if valid_vals.is_empty() {
        2.0_f32
    } else {
        median_f64(valid_vals) as f32
    };
    z.iter()
        .map(|&v| {
            let safe_z = if v.is_finite() && v > MIN_DEPTH {
                v
            } else {
                fill
            };
            1.0 / safe_z.max(MIN_DEPTH)
        })
        .collect()
}

fn boundary_inv_depth_scale(
    fg_inv: &[f32],
    bg_inv: &[f32],
    hole_bool: &[bool],
    ring: &[bool],
) -> f32 {
    let mut ratios = Vec::new();
    for i in 0..hole_bool.len() {
        if ring[i]
            && fg_inv[i].is_finite()
            && fg_inv[i] > 0.0
            && bg_inv[i].is_finite()
            && bg_inv[i] > 0.0
        {
            ratios.push(f64::from(fg_inv[i]) / f64::from(bg_inv[i]));
        }
    }
    if ratios.len() < 16 {
        ratios.clear();
        for i in 0..hole_bool.len() {
            if !hole_bool[i]
                && fg_inv[i].is_finite()
                && fg_inv[i] > 0.0
                && bg_inv[i].is_finite()
                && bg_inv[i] > 0.0
            {
                ratios.push(f64::from(fg_inv[i]) / f64::from(bg_inv[i]));
            }
        }
    }
    if ratios.is_empty() {
        return 1.0;
    }
    median_f64(ratios).clamp(SCALE_MIN, SCALE_MAX) as f32
}

fn hole_inv_bounds(fg_inv: &[f32], hole_bool: &[bool], ring: &[bool]) -> (f32, f32) {
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    let mut found = false;

    for i in 0..hole_bool.len() {
        if ring[i] {
            low = low.min(fg_inv[i]);
            high = high.max(fg_inv[i]);
            found = true;
        }
    }
    if !found {
        for i in 0..hole_bool.len() {
            if !hole_bool[i] {
                low = low.min(fg_inv[i]);
                high = high.max(fg_inv[i]);
                found = true;
            }
        }
    }
    if !found {
        for &v in fg_inv {
            low = low.min(v);
            high = high.max(v);
        }
    }

    let clamped_low = low.max(MIN_DEPTH);
    let clamped_high = high.max(clamped_low);
    (clamped_low, clamped_high)
}

fn fill_hole_inv_depth(
    fg_z: &[f32],
    bg_z: &[f32],
    hole_bool: &[bool],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let fg_inv = safe_inv_depth(fg_z);
    let bg_inv = safe_inv_depth(bg_z);

    let radius = ((w.max(h) as f64 * 0.03).round_ties_even() as usize).max(4);
    let dilated = dilate_mask_ellipse(hole_bool, w, h, radius);
    let ring: Vec<bool> = dilated
        .iter()
        .zip(hole_bool.iter())
        .map(|(&d, &hole)| d && !hole)
        .collect();

    let scale = boundary_inv_depth_scale(&fg_inv, &bg_inv, hole_bool, &ring);
    let guide_inv: Vec<f32> = bg_inv.iter().map(|&v| v * scale).collect();

    let long_edge = w.max(h);
    let solved = if long_edge > MAX_POISSON_EDGE {
        let ds_scale = MAX_POISSON_EDGE as f64 / long_edge as f64;
        let w_ds = ((w as f64 * ds_scale).round_ties_even() as usize).max(2);
        let h_ds = ((h as f64 * ds_scale).round_ties_even() as usize).max(2);
        let fg_w = resize_area_f32(&fg_inv, w, h, w_ds, h_ds);
        let guide_w = resize_area_f32(&guide_inv, w, h, w_ds, h_ds);
        let hole_w = resize_nearest_pred(hole_bool, w, h, w_ds, h_ds, |b| b);
        let solved_w = solve_poisson_inv_depth(&fg_w, &guide_w, &hole_w, w_ds, h_ds);
        resize_linear_channels(&solved_w, w_ds, h_ds, w, h, 1)
    } else {
        solve_poisson_inv_depth(&fg_inv, &guide_inv, hole_bool, w, h)
    };

    let (low, high) = hole_inv_bounds(&fg_inv, hole_bool, &ring);
    (0..hole_bool.len())
        .map(|i| {
            if hole_bool[i] {
                solved[i].clamp(low, high)
            } else {
                fg_inv[i]
            }
        })
        .collect()
}

fn solve_poisson_inv_depth(
    fg_inv: &[f32],
    guide_inv: &[f32],
    hole_bool: &[bool],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let total = w * h;
    let num_unknowns = hole_bool.iter().filter(|&&b| b).count();
    if num_unknowns == 0 || num_unknowns == total {
        return fg_inv.to_vec();
    }

    let mut idx_map = vec![-1_i32; total];
    let mut unknown_pixels = Vec::with_capacity(num_unknowns);
    for (p_idx, &is_hole) in hole_bool.iter().enumerate() {
        if is_hole {
            idx_map[p_idx] = unknown_pixels.len() as i32;
            unknown_pixels.push(p_idx);
        }
    }

    let mut diag = vec![0.0_f64; num_unknowns];
    let mut rhs = vec![0.0_f64; num_unknowns];
    let mut nbrs = vec![[-1_i32; 4]; num_unknowns];
    let offsets = [(-1_isize, 0_isize), (1, 0), (0, -1), (0, 1)];

    for (u, &p_idx) in unknown_pixels.iter().enumerate() {
        let py = (p_idx / w) as isize;
        let px = (p_idx % w) as isize;
        let g_self = f64::from(guide_inv[p_idx]);
        let mut d_acc = 0.0_f64;
        let mut r_acc = 0.0_f64;
        for (k, &(dy, dx)) in offsets.iter().enumerate() {
            let ny = py + dy;
            let nx = px + dx;
            if ny < 0 || ny >= h as isize || nx < 0 || nx >= w as isize {
                continue;
            }
            let n_idx = ny as usize * w + nx as usize;
            d_acc += 1.0;
            r_acc += POISSON_GUIDANCE_WEIGHT * (g_self - f64::from(guide_inv[n_idx]));
            let n_id = idx_map[n_idx];
            if n_id >= 0 {
                nbrs[u][k] = n_id;
            } else {
                r_acc += f64::from(fg_inv[n_idx]);
            }
        }
        diag[u] = d_acc.max(1.0);
        rhs[u] = r_acc;
    }

    let mut x: Vec<f64> = unknown_pixels
        .iter()
        .map(|&p_idx| f64::from(fg_inv[p_idx]))
        .collect();
    let mut ax = vec![0.0_f64; num_unknowns];
    apply_poisson_stencil(&diag, &nbrs, &x, &mut ax);

    let mut r = vec![0.0_f64; num_unknowns];
    let mut z = vec![0.0_f64; num_unknowns];
    let mut p = vec![0.0_f64; num_unknowns];
    let mut rz = 0.0_f64;
    let mut rhs_sq = 0.0_f64;
    for u in 0..num_unknowns {
        r[u] = rhs[u] - ax[u];
        z[u] = r[u] / diag[u];
        p[u] = z[u];
        rz += r[u] * z[u];
        rhs_sq += rhs[u] * rhs[u];
    }

    let tol_sq = 1e-20 * rhs_sq.max(1e-24);
    let max_iters = 2000.max(4 * (w + h));
    for _ in 0..max_iters {
        let r_sq: f64 = r.iter().map(|&v| v * v).sum();
        if r_sq <= tol_sq || rz <= 1e-30 {
            break;
        }
        apply_poisson_stencil(&diag, &nbrs, &p, &mut ax);
        let p_ap: f64 = p.iter().zip(ax.iter()).map(|(&pi, &api)| pi * api).sum();
        if p_ap <= 1e-30 {
            break;
        }
        let alpha = rz / p_ap;
        let mut rz_new = 0.0_f64;
        for u in 0..num_unknowns {
            x[u] += alpha * p[u];
            r[u] -= alpha * ax[u];
            z[u] = r[u] / diag[u];
            rz_new += r[u] * z[u];
        }
        let beta = rz_new / rz;
        for u in 0..num_unknowns {
            p[u] = z[u] + beta * p[u];
        }
        rz = rz_new;
    }

    let mut out = fg_inv.to_vec();
    for (u, &p_idx) in unknown_pixels.iter().enumerate() {
        out[p_idx] = x[u] as f32;
    }
    out
}

fn apply_poisson_stencil(diag: &[f64], nbrs: &[[i32; 4]], x: &[f64], out: &mut [f64]) {
    for u in 0..x.len() {
        let mut acc = diag[u] * x[u];
        for &n_id in &nbrs[u] {
            if n_id >= 0 {
                acc -= x[n_id as usize];
            }
        }
        out[u] = acc;
    }
}

pub(crate) fn resize_area_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let sx = src_w as f64 / dst_w as f64;
    let sy = src_h as f64 / dst_h as f64;

    let mut tmp = vec![0.0_f64; src_h * dst_w];
    for dx in 0..dst_w {
        let x0 = dx as f64 * sx;
        let x1 = (dx + 1) as f64 * sx;
        let ix0 = (x0.floor() as usize).min(src_w - 1);
        let ix1 = (x1.ceil() as usize).min(src_w);
        let mut w_sum = 0.0_f64;
        for ix in ix0..ix1 {
            let w_x = x1.min((ix + 1) as f64) - x0.max(ix as f64);
            if w_x <= 0.0 {
                continue;
            }
            w_sum += w_x;
            for y in 0..src_h {
                tmp[y * dst_w + dx] += f64::from(src[y * src_w + ix]) * w_x;
            }
        }
        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            for y in 0..src_h {
                tmp[y * dst_w + dx] *= inv;
            }
        }
    }

    let mut dst = vec![0.0_f32; dst_w * dst_h];
    for dy in 0..dst_h {
        let y0 = dy as f64 * sy;
        let y1 = (dy + 1) as f64 * sy;
        let iy0 = (y0.floor() as usize).min(src_h - 1);
        let iy1 = (y1.ceil() as usize).min(src_h);
        let mut w_sum = 0.0_f64;
        let dst_row = dy * dst_w;
        for iy in iy0..iy1 {
            let w_y = y1.min((iy + 1) as f64) - y0.max(iy as f64);
            if w_y <= 0.0 {
                continue;
            }
            w_sum += w_y;
            let src_row = iy * dst_w;
            for dx in 0..dst_w {
                dst[dst_row + dx] += (tmp[src_row + dx] * w_y) as f32;
            }
        }
        if w_sum > 0.0 {
            let inv = (1.0 / w_sum) as f32;
            for dx in 0..dst_w {
                dst[dst_row + dx] *= inv;
            }
        }
    }
    dst
}

fn resize_nearest_pred<T: Copy>(
    src: &[T],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    pred: impl Fn(T) -> bool,
) -> Vec<bool> {
    let mut out = Vec::with_capacity(dst_w * dst_h);
    for dy in 0..dst_h {
        let sy = ((dy * src_h) / dst_h).min(src_h - 1);
        let row = sy * src_w;
        for dx in 0..dst_w {
            let sx = ((dx * src_w) / dst_w).min(src_w - 1);
            out.push(pred(src[row + sx]));
        }
    }
    out
}

fn smooth_and_clamp_slope(slope: &[f32], max_slope: f32) -> Vec<f32> {
    let len = slope.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let mut acc = 0.0_f64;
        for (ki, &kw) in SLOPE_GAUSSIAN_9_SIGMA2.iter().enumerate() {
            let idx = reflect_101(i as isize + ki as isize - 4, len);
            acc += f64::from(slope[idx]) * kw;
        }
        out.push((acc as f32).clamp(-max_slope, max_slope));
    }
    out
}

fn extrapolate_1d_edges(
    inv_depth: &[f32],
    rows: usize,
    cols: usize,
    pad: usize,
    d_floor: f32,
    d_ceil: f32,
) -> Vec<f32> {
    let strip = (cols / 8).clamp(2, 8).min(cols);
    let denom = (strip.saturating_sub(1)).max(1) as f32;
    let max_slope = 1e-5_f32.max((d_ceil - d_floor) / (cols as f32 * 0.25).max(4.0));

    let mut raw_left = Vec::with_capacity(rows);
    let mut raw_right = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &inv_depth[r * cols..(r + 1) * cols];
        raw_left.push((row[0] - row[strip - 1]) / denom);
        raw_right.push((row[cols - 1] - row[cols - strip]) / denom);
    }

    let s_left = smooth_and_clamp_slope(&raw_left, max_slope);
    let s_right = smooth_and_clamp_slope(&raw_right, max_slope);

    let tau = (pad as f32 * 0.6).max(8.0);
    let step: Vec<f32> = (1..=pad)
        .map(|k| tau * (1.0 - (-(k as f32) / tau).exp()))
        .collect();

    let out_cols = cols + 2 * pad;
    let mut out = vec![0.0_f32; rows * out_cols];
    for r in 0..rows {
        let src_row = &inv_depth[r * cols..(r + 1) * cols];
        let dst_row = &mut out[r * out_cols..(r + 1) * out_cols];
        let v0 = src_row[0];
        let v1 = src_row[cols - 1];
        let sl = s_left[r];
        let sr = s_right[r];
        for j in 0..pad {
            dst_row[j] = (v0 + sl * step[pad - 1 - j]).clamp(d_floor, d_ceil);
            dst_row[pad + cols + j] = (v1 + sr * step[j]).clamp(d_floor, d_ceil);
        }
        dst_row[pad..pad + cols].copy_from_slice(src_row);
    }
    out
}

fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let src_row = r * cols;
        for c in 0..cols {
            out[c * rows + r] = src[src_row + c];
        }
    }
    out
}

fn recover_focal_px_from_points(pts: &PointMap) -> f32 {
    let w = pts.width as usize;
    let h = pts.height as usize;
    let min_offset = (w.max(h) as f64 * 0.1).max(1.0);
    let mut estimates = Vec::new();
    for y in 0..h {
        let v_off = y as f64 + 0.5 - h as f64 * 0.5;
        let row = y * w;
        for x in 0..w {
            let u_off = x as f64 + 0.5 - w as f64 * 0.5;
            let p = pts.xyz[row + x];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || p[2] <= MIN_DEPTH {
                continue;
            }
            if u_off.abs() >= min_offset && p[0].abs() > 1e-4 {
                let f_est = u_off * f64::from(p[2]) / f64::from(p[0]);
                if f_est.is_finite() && f_est > 1e-3 {
                    estimates.push(f_est);
                }
            }
            if v_off.abs() >= min_offset && p[1].abs() > 1e-4 {
                let f_est = v_off * f64::from(p[2]) / f64::from(p[1]);
                if f_est.is_finite() && f_est > 1e-3 {
                    estimates.push(f_est);
                }
            }
        }
    }
    if estimates.is_empty() {
        return (w.max(h) as f32).max(1.0);
    }
    (median_f64(estimates) as f32).max(1e-3)
}

fn points_from_depth(z_ext: &[f32], ext_w: usize, ext_h: usize, focal_px: f32) -> Vec<[f32; 3]> {
    let f_safe = focal_px.max(1e-3);
    let mut pts = Vec::with_capacity(ext_w * ext_h);
    for y in 0..ext_h {
        let v = (y as f32 + 0.5 - ext_h as f32 * 0.5) / f_safe;
        let row = y * ext_w;
        for x in 0..ext_w {
            let u = (x as f32 + 0.5 - ext_w as f32 * 0.5) / f_safe;
            let z = z_ext[row + x];
            pts.push([u * z, v * z, z]);
        }
    }
    pts
}

fn normal_z_sign(fg_nrm: &NormalMap, bg_nrm: &NormalMap, hole_bool: &[bool]) -> f32 {
    let mut zs: Vec<f64> = fg_nrm
        .nrm
        .iter()
        .zip(hole_bool.iter())
        .filter(|(n, &hole)| !hole && n[0].is_finite() && n[1].is_finite() && n[2].is_finite())
        .map(|(n, _)| f64::from(n[2]))
        .collect();
    if zs.is_empty() {
        zs = fg_nrm
            .nrm
            .iter()
            .filter(|n| n[0].is_finite() && n[1].is_finite() && n[2].is_finite())
            .map(|n| f64::from(n[2]))
            .collect();
    }
    if zs.is_empty() {
        zs = bg_nrm
            .nrm
            .iter()
            .filter(|n| n[0].is_finite() && n[1].is_finite() && n[2].is_finite())
            .map(|n| f64::from(n[2]))
            .collect();
    }
    if zs.is_empty() || median_f64(zs) < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn axis_gradient_x(pts: &[[f32; 3]], y: usize, x: usize, w: usize) -> [f32; 3] {
    let row = y * w;
    if w < 2 {
        return [0.0, 0.0, 0.0];
    }
    let (a, b, scale) = if x == 0 {
        (pts[row], pts[row + 1], 1.0_f32)
    } else if x + 1 == w {
        (pts[row + x - 1], pts[row + x], 1.0_f32)
    } else {
        (pts[row + x - 1], pts[row + x + 1], 0.5_f32)
    };
    [
        (b[0] - a[0]) * scale,
        (b[1] - a[1]) * scale,
        (b[2] - a[2]) * scale,
    ]
}

fn axis_gradient_y(pts: &[[f32; 3]], y: usize, x: usize, w: usize, h: usize) -> [f32; 3] {
    if h < 2 {
        return [0.0, 0.0, 0.0];
    }
    let (a, b, scale) = if y == 0 {
        (pts[x], pts[w + x], 1.0_f32)
    } else if y + 1 == h {
        (pts[(y - 1) * w + x], pts[y * w + x], 1.0_f32)
    } else {
        (pts[(y - 1) * w + x], pts[(y + 1) * w + x], 0.5_f32)
    };
    [
        (b[0] - a[0]) * scale,
        (b[1] - a[1]) * scale,
        (b[2] - a[2]) * scale,
    ]
}

fn normals_from_points(pts: &[[f32; 3]], w: usize, h: usize, z_sign: f32) -> Vec<[f32; 3]> {
    let fallback = [0.0_f32, 0.0, z_sign];
    let mut nrm = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let du = axis_gradient_x(pts, y, x, w);
            let dv = axis_gradient_y(pts, y, x, w, h);
            let mut raw = [
                du[1] * dv[2] - du[2] * dv[1],
                du[2] * dv[0] - du[0] * dv[2],
                du[0] * dv[1] - du[1] * dv[0],
            ];
            if raw[2] * z_sign < 0.0 {
                raw = [-raw[0], -raw[1], -raw[2]];
            }
            nrm.push(normalize_vec3(raw, fallback));
        }
    }
    nrm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_io::GrayImage;
    use crate::moge_post::{NormalMap, PointMap};

    fn make_pinhole_grid(
        w: u32,
        h: u32,
        focal_px: f32,
        depth_fn: impl Fn(usize, usize) -> f32,
    ) -> PointMap {
        let mut xyz = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let gy = (y as f32 + 0.5 - h as f32 * 0.5) / focal_px;
            for x in 0..w as usize {
                let gx = (x as f32 + 0.5 - w as f32 * 0.5) / focal_px;
                let z = depth_fn(x, y);
                xyz.push([gx * z, gy * z, z]);
            }
        }
        PointMap {
            width: w,
            height: h,
            xyz,
        }
    }

    fn approx_normals(pts: &PointMap) -> NormalMap {
        let w = pts.width as usize;
        let h = pts.height as usize;
        let mut nrm = vec![[0.0f32, 0.0, -1.0]; w * h];
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let px0 = pts.xyz[y * w + x0];
                let px1 = pts.xyz[y * w + x1];
                let py0 = pts.xyz[y0 * w + x];
                let py1 = pts.xyz[y1 * w + x];
                let du = [px1[0] - px0[0], px1[1] - px0[1], px1[2] - px0[2]];
                let dv = [py1[0] - py0[0], py1[1] - py0[1], py1[2] - py0[2]];
                let mut c = [
                    du[1] * dv[2] - du[2] * dv[1],
                    du[2] * dv[0] - du[0] * dv[2],
                    du[0] * dv[1] - du[1] * dv[0],
                ];
                if c[2] > 0.0 {
                    c = [-c[0], -c[1], -c[2]];
                }
                let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-6);
                nrm[y * w + x] = [c[0] / len, c[1] / len, c[2] / len];
            }
        }
        NormalMap {
            width: pts.width,
            height: pts.height,
            nrm,
        }
    }

    #[test]
    fn test_align_moge_background_stitches_hole_seam_and_extrapolates_border() {
        let (w, h, pad) = (64u32, 64u32, 8u32);
        let focal_px = 60.0f32;
        let depth_fn = |x: f32, y: f32| 2.2 + 0.25 * (x * 0.08).sin() + 0.2 * (y * 0.08).cos();

        let fg_pts = make_pinhole_grid(w, h, focal_px, |x, y| depth_fn(x as f32, y as f32));
        let fg_nrm = approx_normals(&fg_pts);

        let mut hole_data = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                if dx * dx + dy * dy <= 12.0 * 12.0 {
                    hole_data[y * w as usize + x] = 255;
                }
            }
        }
        let hole_mask = GrayImage {
            width: w,
            height: h,
            data: hole_data,
        };

        let ext_w = w + 2 * pad;
        let ext_h = h + 2 * pad;
        let bg_pts_padded = make_pinhole_grid(ext_w, ext_h, focal_px, |x, y| {
            1.8 * depth_fn(x as f32 - pad as f32, y as f32 - pad as f32) + 0.4
        });
        let bg_nrm_padded = approx_normals(&bg_pts_padded);

        let bg_pts_inner = make_pinhole_grid(w, h, focal_px, |x, y| {
            1.8 * depth_fn(x as f32, y as f32) + 0.4
        });
        let bg_nrm_inner = approx_normals(&bg_pts_inner);

        for (bg_pts, bg_nrm) in [
            (&bg_pts_padded, &bg_nrm_padded),
            (&bg_pts_inner, &bg_nrm_inner),
        ] {
            let (out_pts, out_nrm) =
                align_moge_background(bg_pts, bg_nrm, &fg_pts, &fg_nrm, &hole_mask, pad);
            assert_eq!((out_pts.width, out_pts.height), (ext_w, ext_h));
            assert_eq!((out_nrm.width, out_nrm.height), (ext_w, ext_h));

            // 1. Outside hole (pad..pad+64), output xyz matches fg_pts within 1e-5.
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let idx = y * w as usize + x;
                    if hole_mask.data[idx] == 0 {
                        let o_idx = (y + pad as usize) * ext_w as usize + (x + pad as usize);
                        for c in 0..3 {
                            assert!(
                                (out_pts.xyz[o_idx][c] - fg_pts.xyz[idx][c]).abs() < 1e-5,
                                "xyz mismatch at ({x}, {y}) c={c}"
                            );
                            assert!(
                                (out_nrm.nrm[o_idx][c] - fg_nrm.nrm[idx][c]).abs() < 1e-5,
                                "nrm mismatch at ({x}, {y}) c={c}"
                            );
                        }
                    }
                }
            }

            // 2. Maximum |1/Z_out - 1/Z_fg| jump across the 1-pixel hole boundary is < 1e-2.
            let mut max_jump = 0.0f32;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let idx = y * w as usize + x;
                    if hole_mask.data[idx] == 0 {
                        continue;
                    }
                    let o_idx = (y + pad as usize) * ext_w as usize + (x + pad as usize);
                    let inv_out = 1.0 / out_pts.xyz[o_idx][2];
                    for (dy, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ny = y as isize + dy;
                        let nx = x as isize + dx;
                        if ny >= 0 && ny < h as isize && nx >= 0 && nx < w as isize {
                            let n_idx = ny as usize * w as usize + nx as usize;
                            if hole_mask.data[n_idx] == 0 {
                                let inv_fg = 1.0 / fg_pts.xyz[n_idx][2];
                                max_jump = max_jump.max((inv_out - inv_fg).abs());
                            }
                        }
                    }
                }
            }
            assert!(
                max_jump < 1e-2,
                "1-pixel hole boundary 1/Z jump {max_jump} >= 1e-2"
            );

            // 3. All border pad pixels are finite, positive Z > 1e-4, and all normals have length ~1.0.
            for (i, p) in out_pts.xyz.iter().enumerate() {
                assert!(
                    p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > 1e-4,
                    "invalid point at {i}: {p:?}"
                );
            }
            for (i, n) in out_nrm.nrm.iter().enumerate() {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!(
                    n[0].is_finite()
                        && n[1].is_finite()
                        && n[2].is_finite()
                        && (len - 1.0).abs() < 1e-4,
                    "invalid normal at {i}: {n:?} len={len}"
                );
            }
        }
    }

    #[test]
    fn test_align_moge_background_no_hole_and_zero_pad() {
        let (w, h) = (32u32, 24u32);
        let fg_pts = make_pinhole_grid(w, h, 35.0, |x, y| 1.8 + 0.02 * (x + y) as f32);
        let fg_nrm = approx_normals(&fg_pts);
        let zero_hole = GrayImage {
            width: w,
            height: h,
            data: vec![0u8; (w * h) as usize],
        };

        let (pts0, nrm0) = align_moge_background(&fg_pts, &fg_nrm, &fg_pts, &fg_nrm, &zero_hole, 0);
        assert_eq!((pts0.width, pts0.height), (w, h));
        for i in 0..fg_pts.xyz.len() {
            for c in 0..3 {
                assert!((pts0.xyz[i][c] - fg_pts.xyz[i][c]).abs() < 1e-6);
                assert!((nrm0.nrm[i][c] - fg_nrm.nrm[i][c]).abs() < 1e-6);
            }
        }

        let pad = 6u32;
        let (pts_ext, nrm_ext) =
            align_moge_background(&fg_pts, &fg_nrm, &fg_pts, &fg_nrm, &zero_hole, pad);
        assert_eq!((pts_ext.width, pts_ext.height), (w + 12, h + 12));
        assert!(pts_ext
            .xyz
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()) && p[2] > 1e-4));
        assert!(nrm_ext
            .nrm
            .iter()
            .all(|n| ((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() - 1.0).abs() < 1e-4));
    }
}
