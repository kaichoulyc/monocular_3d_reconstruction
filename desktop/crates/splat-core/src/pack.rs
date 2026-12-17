//! Layer merging, in-hole occlusion safety, budgeted `.splat` packing, and center-ray depth.

use crate::bg_align::{median_f64, percentile_f64};
use crate::image_io::GrayImage;
use crate::lifting::Gaussians3D;

/// Fraction of the splat budget reserved for foreground splats when background fills its quota.
pub const FG_BUDGET_FRACTION: f64 = 0.67;

const MIN_DEPTH: f32 = 1e-4;
const MIN_OPACITY: f32 = 1e-5;
const MAX_OPACITY: f32 = 1.0 - 1e-4;
const MIN_PACK_OPACITY: f32 = 1.0 / 255.0;

/// Packed 32-byte-per-splat scene ready for GPU upload or `.splat` file export.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedScene {
    pub splat_bytes: Vec<u8>,
    pub splat_count: usize,
    pub width: u32,
    pub height: u32,
    pub focal: f32,
    pub center_depth: f32,
}

/// Convert a linear RGB channel in `[0, 1]` to sRGB in `[0, 1]`.
pub(crate) fn linear_to_srgb_f32(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn valid_splat_indices(g: &Gaussians3D) -> Vec<usize> {
    let n = g.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = g.means[i];
        let s = g.scales[i];
        let q = g.quats[i];
        let c = g.colors_lin[i];
        let o = g.opacities[i];
        let valid = p[0].is_finite()
            && p[1].is_finite()
            && p[2].is_finite()
            && s[0].is_finite()
            && s[1].is_finite()
            && s[2].is_finite()
            && q[0].is_finite()
            && q[1].is_finite()
            && q[2].is_finite()
            && q[3].is_finite()
            && c[0].is_finite()
            && c[1].is_finite()
            && c[2].is_finite()
            && o.is_finite()
            && p[2] > 0.0
            && s[0] > 0.0
            && s[1] > 0.0
            && s[2] > 0.0
            && o >= MIN_PACK_OPACITY;
        if valid {
            out.push(i);
        }
    }
    out
}

fn slice_gaussians(g: &Gaussians3D, indices: &[usize], scale_xy: f32) -> Gaussians3D {
    let count = indices.len();
    let mut means = Vec::with_capacity(count);
    let mut scales = Vec::with_capacity(count);
    let mut quats = Vec::with_capacity(count);
    let mut colors_lin = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);
    let scale_changed = (scale_xy - 1.0).abs() > f32::EPSILON;

    for &idx in indices {
        means.push(g.means[idx]);
        let mut s = g.scales[idx];
        if scale_changed {
            s[0] *= scale_xy;
            s[1] *= scale_xy;
        }
        scales.push(s);
        quats.push(g.quats[idx]);
        colors_lin.push(g.colors_lin[idx]);
        opacities.push(g.opacities[idx]);
    }

    Gaussians3D {
        means,
        scales,
        quats,
        colors_lin,
        opacities,
    }
}

fn select_fg_subset(fg: &Gaussians3D, fg_budget: usize) -> Gaussians3D {
    let valid_idx = valid_splat_indices(fg);
    let fg_valid = valid_idx.len();
    let fg_kept = fg_valid.min(fg_budget);
    if fg_kept == 0 {
        return Gaussians3D::default();
    }
    if fg_valid <= fg_kept {
        return slice_gaussians(fg, &valid_idx, 1.0);
    }

    let mut selected = Vec::with_capacity(fg_kept);
    if fg_kept == 1 {
        selected.push(valid_idx[0]);
    } else {
        let step = (fg_valid - 1) as f64 / (fg_kept - 1) as f64;
        for i in 0..fg_kept {
            let pos = if i + 1 == fg_kept {
                fg_valid - 1
            } else {
                ((i as f64) * step).floor() as usize
            };
            selected.push(valid_idx[pos]);
        }
    }
    let scale_xy = (fg_valid as f64 / fg_kept as f64).sqrt() as f32;
    slice_gaussians(fg, &selected, scale_xy)
}

fn select_bg_subset(bg: &Gaussians3D, bg_budget: usize) -> Gaussians3D {
    let valid_idx = valid_splat_indices(bg);
    let bg_valid = valid_idx.len();
    let bg_kept = bg_valid.min(bg_budget);
    if bg_kept == 0 {
        return Gaussians3D::default();
    }
    if bg_valid <= bg_kept {
        return slice_gaussians(bg, &valid_idx, 1.0);
    }

    let mut scored: Vec<(f32, usize)> = valid_idx
        .iter()
        .map(|&idx| (bg.opacities[idx], idx))
        .collect();
    let nth = bg_kept - 1;
    scored.select_nth_unstable_by(nth, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut selected: Vec<usize> = scored[..bg_kept].iter().map(|&(_, idx)| idx).collect();
    selected.sort_unstable();
    slice_gaussians(bg, &selected, 1.0)
}

/// Return outlier-safe far `(Z, R)` bounds from valid foreground splats, or `None` if empty.
pub fn fg_far_bounds(fg: &Gaussians3D, camera_xy: (f32, f32)) -> Option<(f32, f32)> {
    let mut z_vals = Vec::new();
    let mut r_vals = Vec::new();
    let scale_x = f64::from(camera_xy.0);
    let scale_y = f64::from(camera_xy.1);

    for p in fg.means.iter().take(fg.len()) {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > MIN_DEPTH {
            let z = f64::from(p[2]);
            let r =
                ((f64::from(p[0]) * scale_x).powi(2) + (f64::from(p[1]) * scale_y).powi(2) + z * z)
                    .sqrt();
            z_vals.push(p[2]);
            r_vals.push(r as f32);
        }
    }

    if z_vals.is_empty() {
        return None;
    }

    let max_z = z_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let p99_z = percentile_f64(&z_vals, 99.0);
    let far_z = (max_z.min(p99_z * 1.25) * 1.05) as f32;

    let max_r = r_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let p99_r = percentile_f64(&r_vals, 99.0);
    let far_r = (max_r.min(p99_r * 1.25) * 1.05) as f32;

    Some((far_z, far_r))
}

/// Push close in-hole background splats radially behind foreground `(far_z, far_r)`.
pub fn push_in_hole_bg_behind_fg(
    bg: &mut Gaussians3D,
    fg: &Gaussians3D,
    hole_mask: &GrayImage,
    camera_xy: (f32, f32),
) {
    let Some((far_z, far_r)) = fg_far_bounds(fg, camera_xy) else {
        return;
    };
    let mw = hole_mask.width as usize;
    let mh = hole_mask.height as usize;
    if mw == 0 || mh == 0 || hole_mask.data.len() < mw * mh {
        return;
    }

    let n = bg.len();
    let w_span = (mw.saturating_sub(1)).max(1) as f64;
    let h_span = (mh.saturating_sub(1)).max(1) as f64;
    let scale_x = f64::from(camera_xy.0);
    let scale_y = f64::from(camera_xy.1);

    for i in 0..n {
        let p = bg.means[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || p[2] <= MIN_DEPTH {
            continue;
        }
        let z = f64::from(p[2]);
        let x_ndc = f64::from(p[0]) / z;
        let y_ndc = f64::from(p[1]) / z;
        if !(-1.0..=1.0).contains(&x_ndc) || !(-1.0..=1.0).contains(&y_ndc) {
            continue;
        }
        let u = ((x_ndc + 1.0) * 0.5 * w_span)
            .round_ties_even()
            .clamp(0.0, (mw - 1) as f64) as usize;
        let v = ((y_ndc + 1.0) * 0.5 * h_span)
            .round_ties_even()
            .clamp(0.0, (mh - 1) as f64) as usize;
        if hole_mask.data[v * mw + u] == 0 {
            continue;
        }

        let r = ((f64::from(p[0]) * scale_x).powi(2) + (f64::from(p[1]) * scale_y).powi(2) + z * z)
            .sqrt();
        let needed = (f64::from(far_z) / z.max(f64::from(MIN_DEPTH)))
            .max(f64::from(far_r) / r.max(f64::from(MIN_DEPTH)));
        if needed > 1.0 {
            let f = needed as f32;
            bg.means[i][0] *= f;
            bg.means[i][1] *= f;
            bg.means[i][2] *= f;
            bg.scales[i][0] *= f;
            bg.scales[i][1] *= f;
            bg.scales[i][2] *= f;
        }
    }
}

/// Concatenate `fg` and `bg` Gaussians and clamp opacities into `[1e-5, 1.0 - 1e-4]`.
pub fn merge_gaussians(fg: &Gaussians3D, bg: &Gaussians3D) -> Gaussians3D {
    let fg_n = fg.len();
    let bg_n = bg.len();
    let total = fg_n + bg_n;

    let mut means = Vec::with_capacity(total);
    means.extend_from_slice(&fg.means[..fg_n]);
    means.extend_from_slice(&bg.means[..bg_n]);

    let mut scales = Vec::with_capacity(total);
    scales.extend_from_slice(&fg.scales[..fg_n]);
    scales.extend_from_slice(&bg.scales[..bg_n]);

    let mut quats = Vec::with_capacity(total);
    quats.extend_from_slice(&fg.quats[..fg_n]);
    quats.extend_from_slice(&bg.quats[..bg_n]);

    let mut colors_lin = Vec::with_capacity(total);
    colors_lin.extend_from_slice(&fg.colors_lin[..fg_n]);
    colors_lin.extend_from_slice(&bg.colors_lin[..bg_n]);

    let mut opacities = Vec::with_capacity(total);
    opacities.extend(
        fg.opacities[..fg_n]
            .iter()
            .chain(bg.opacities[..bg_n].iter())
            .map(|&o| o.clamp(MIN_OPACITY, MAX_OPACITY)),
    );

    Gaussians3D {
        means,
        scales,
        quats,
        colors_lin,
        opacities,
    }
}

/// Reserve at least 67% of `limit` for foreground and assign any unused background slots to foreground.
pub fn resolve_fg_budget(bg: &Gaussians3D, limit: usize) -> usize {
    let base_fg = ((limit as f64) * FG_BUDGET_FRACTION).round_ties_even() as usize;
    let bg_valid = valid_splat_indices(bg).len();
    let unused_bg = limit.saturating_sub(bg_valid);
    limit.min(base_fg.max(unused_bg))
}

/// Filter, budget, distance-sort back-to-front, and serialize a single `Gaussians3D` into 32-byte `.splat` records.
pub fn pack_scene(
    gaussians: &Gaussians3D,
    limit: usize,
    camera_xy: (f32, f32),
    dims: (u32, u32, f32),
) -> PackedScene {
    let (width, height, focal) = dims;
    let mut indices = valid_splat_indices(gaussians);
    if indices.is_empty() || limit == 0 {
        return PackedScene {
            splat_bytes: Vec::new(),
            splat_count: 0,
            width,
            height,
            focal,
            center_depth: 0.0,
        };
    }

    if indices.len() > limit {
        let mut scored: Vec<(f32, usize)> = indices
            .iter()
            .map(|&idx| (gaussians.opacities[idx], idx))
            .collect();
        let nth = limit - 1;
        scored.select_nth_unstable_by(nth, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        indices = scored[..limit].iter().map(|&(_, idx)| idx).collect();
        indices.sort_unstable();
    }

    let (sx, sy) = camera_xy;
    let mut keyed: Vec<(f32, usize)> = indices
        .into_iter()
        .map(|idx| {
            let p = gaussians.means[idx];
            let dx = p[0] * sx;
            let dy = p[1] * sy;
            let dist_sq = dx * dx + dy * dy + p[2] * p[2];
            (dist_sq, idx)
        })
        .collect();
    // Stable descending sort: draws farthest first and preserves earlier records on ties.
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0));

    let splat_count = keyed.len();
    let mut splat_bytes = Vec::with_capacity(splat_count * 32);
    let mut z_vals = Vec::with_capacity(splat_count);

    for &(_, idx) in &keyed {
        let p = gaussians.means[idx];
        let s = gaussians.scales[idx];
        let c = gaussians.colors_lin[idx];
        let q = gaussians.quats[idx];
        let opac = gaussians.opacities[idx];

        z_vals.push(f64::from(p[2]));

        for v in p {
            splat_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in s {
            splat_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for ch in c {
            let srgb = linear_to_srgb_f32(ch);
            splat_bytes.push((srgb * 255.0).round_ties_even().clamp(0.0, 255.0) as u8);
        }
        let a_u8 = (opac.clamp(0.0, 1.0) * 255.0)
            .round_ties_even()
            .clamp(0.0, 255.0) as u8;
        splat_bytes.push(a_u8);

        for qv in q {
            let q_u8 = (qv * 127.0 + 128.0).round_ties_even().clamp(1.0, 255.0) as u8;
            splat_bytes.push(q_u8);
        }
    }

    let median_z = median_f64(z_vals) as f32;
    let c_depth = center_depth(&splat_bytes, median_z);
    PackedScene {
        splat_bytes,
        splat_count,
        width,
        height,
        focal,
        center_depth: c_depth,
    }
}

/// Budget, merge (BG before FG on distance ties), and pack `fg` and `bg` into a `.splat` scene.
pub fn pack_budgeted_scene(
    fg: &Gaussians3D,
    bg: &Gaussians3D,
    limit: usize,
    camera_xy: (f32, f32),
    dims: (u32, u32, f32),
) -> PackedScene {
    let fg_budget = resolve_fg_budget(bg, limit);
    let fg_sub = select_fg_subset(fg, fg_budget);
    let bg_budget = limit.saturating_sub(fg_sub.len());
    let bg_sub = select_bg_subset(bg, bg_budget);

    // BG precedes FG before stable back-to-front sort so equal-distance ties draw FG on top of BG.
    let combined = merge_gaussians(&bg_sub, &fg_sub);
    pack_scene(&combined, limit, camera_xy, dims)
}

/// Compute opaque center-ray focus depth matching `web/viewer.js::centerDepth`.
pub fn center_depth(splat_bytes: &[u8], fallback: f32) -> f32 {
    let splat_count = splat_bytes.len() / 32;
    if splat_count == 0 {
        return fallback;
    }

    let stride = (splat_count / 150_000).max(1);
    let mut samples: Vec<(f32, f64)> = Vec::new();
    let mut weight = 0.0_f64;

    let mut index = 0usize;
    while index < splat_count {
        let rec = &splat_bytes[index * 32..(index + 1) * 32];
        let alpha = rec[27];
        if alpha >= 64 {
            let depth = f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
            if depth.is_finite() && depth > 0.0 {
                let x = f32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                let y = f32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
                if x.is_finite() && y.is_finite() {
                    let radius = f64::from(x).hypot(f64::from(y)) / f64::from(depth);
                    if radius < 0.085 {
                        let contribution = f64::from(alpha) * (1.0 - radius / 0.085);
                        samples.push((depth, contribution));
                        weight += contribution;
                    }
                }
            }
        }
        index += stride;
    }

    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cumulative = 0.0_f64;
    let target = weight * 0.35;
    for (depth, contribution) in samples {
        cumulative += contribution;
        if cumulative >= target {
            return depth;
        }
    }
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_gaussians(count: usize, z: f32, color: [f32; 3], opacity: f32) -> Gaussians3D {
        let mut means = Vec::with_capacity(count);
        for i in 0..count {
            let x = if count <= 1 {
                0.0
            } else {
                -0.5 + (i as f32) / ((count - 1) as f32)
            };
            means.push([x, 0.0, z]);
        }
        Gaussians3D {
            means,
            scales: vec![[0.01, 0.01, 0.0015]; count],
            quats: vec![[1.0, 0.0, 0.0, 0.0]; count],
            colors_lin: vec![color; count],
            opacities: vec![opacity; count],
        }
    }

    #[test]
    fn test_budget_reserves_fg_floor_and_reassigns_unused_bg() {
        let mut fg = make_test_gaussians(1000, 1.5, [1.0, 0.0, 0.0], 0.9);
        for o in &mut fg.opacities[..200] {
            *o = 0.1;
        }
        let bg = make_test_gaussians(1000, 3.0, [0.0, 0.0, 1.0], 0.95);
        let packed = pack_budgeted_scene(&fg, &bg, 600, (1.0, 1.0), (512, 512, 500.0));
        assert_eq!(packed.splat_count, 600);

        let mut fg_count = 0usize;
        let mut has_low_alpha_fg = false;
        let expected_scale = 0.01 * (1000.0_f32 / 402.0).sqrt();
        for rec in packed.splat_bytes.as_chunks::<32>().0 {
            if rec[24] > 200 && rec[26] < 50 {
                fg_count += 1;
                if rec[27] <= 30 {
                    has_low_alpha_fg = true;
                }
                let sx = f32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]);
                assert!((sx - expected_scale).abs() < 1e-4);
            }
        }
        assert_eq!(fg_count, 402);
        assert!(has_low_alpha_fg);

        let sparse_bg = make_test_gaussians(200, 3.0, [0.0, 0.0, 1.0], 0.9);
        let sparse_fg = make_test_gaussians(900, 1.5, [1.0, 0.0, 0.0], 0.9);
        let sparse_packed =
            pack_budgeted_scene(&sparse_fg, &sparse_bg, 1000, (1.0, 1.0), (512, 512, 500.0));
        assert_eq!(sparse_packed.splat_count, 1000);
        let sparse_fg_count = sparse_packed
            .splat_bytes
            .as_chunks::<32>()
            .0
            .iter()
            .filter(|r| r[24] > 200 && r[26] < 50)
            .count();
        assert_eq!(sparse_fg_count, 800);
    }

    #[test]
    fn test_center_depth_prefers_opaque_center_ray_and_falls_back() {
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 1.25], [0.0, 0.0, 5.0], [0.4, 0.4, 0.8]],
            scales: vec![[0.01, 0.01, 0.002]; 3],
            quats: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            colors_lin: vec![[0.5, 0.5, 0.5]; 3],
            opacities: vec![0.9, 0.9, 0.9],
        };
        let packed = pack_scene(&g, 10, (1.0, 1.0), (64, 64, 64.0));
        assert!((packed.center_depth - 1.25).abs() < 1e-6);
        assert!((center_depth(&[], 2.5) - 2.5).abs() < 1e-6);
    }
}
