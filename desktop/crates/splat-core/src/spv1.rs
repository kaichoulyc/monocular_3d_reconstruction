//! Compact GPU-ready `SPV1` binary packer, parser, and serializer.
//!
//! Binary-compatible with `splat_studio/viewer_pack.py` and `web/viewer.js`.

use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use half::f16;

use crate::bg_align::percentile_f64;
use crate::image_io::CoreError;
use crate::lifting::{quat_from_rot_f64, rot_from_quat_f64, svd_3x3, Gaussians3D};
use crate::pack::{linear_to_srgb_f32, PackedScene};

pub const SPV1_MAGIC: [u8; 4] = *b"SPV1";
pub const SPV1_VERSION: u32 = 1;
pub const SPV1_HEADER_BYTES: usize = 64;
pub const SPV1_TEX_WIDTH: u32 = 2048;
pub const SPV1_FLAG_ANTIALIASED: u32 = 1;
pub const SPV1_FLAG_METRIC: u32 = 2;
pub const DEFAULT_SPV1_LIMIT: usize = 2_500_000;
pub const MAX_COMPOSED_SPLATS: usize = 4_000_000;

const SQRT2: f32 = std::f32::consts::SQRT_2;
const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const MIN_LOG_SCALE: f32 = -15.0;
const MAX_LOG_SCALE: f32 = 10.0;
const MAX_DC_VAL: f32 = 32.0;
const MIN_OPACITY_U8: f32 = 1.0 / 255.0;
const SH_BAND_SLICES: [(usize, usize); 3] = [(0, 3), (3, 8), (8, 15)];

/// In-memory representation of a GPU-ready `SPV1` scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Spv1Scene {
    pub count: usize,
    pub predicted: usize,
    pub sh_degree: u8,
    pub antialiased: bool,
    pub metric: bool,
    pub ewa_filter: f32,
    pub sh_scales: [f32; 3],
    pub tex_width: u32,
    pub tex_height: u32,
    pub width: u32,
    pub height: u32,
    pub focal: f32,
    pub center_depth: f32,
    pub default_free_camera: bool,
    pub is_lifted: bool,
    pub focus_center: Option<[f32; 3]>,
    pub orbit_distance: Option<f32>,
    pub max_tilt_deg: Option<f32>,
    /// `RGBA32F` metric positions (`xyz`) and linear opacity (`w`).
    pub pos_alpha: Vec<[f32; 4]>,
    /// `RGBA32UI` packed `half2(ls0, ls1)`, `half2(ls2, dc_r)`, `half2(dc_g, dc_b)`, `quat_s3`.
    pub geom: Vec<[u32; 4]>,
    /// Optional 0..3 quantized SH1–SH3 band buffers (`RGBA32UI` per splat, signed-norm bytes + 128).
    pub sh_bands: Vec<Vec<[u32; 4]>>,
    /// Optional per-splat compositor layer flags (`0` = street/phase-A, `1` = object, `2` = phase-B water).
    /// Empty by default (treated as `0` for all splats); not serialized into `SPV1` binary files.
    pub layer_flags: Vec<u32>,
}

impl Spv1Scene {
    /// Extract flat metric `[x, y, z]` positions for the active `count` splats.
    pub fn positions(&self) -> Vec<[f32; 3]> {
        self.pos_alpha
            .iter()
            .take(self.count)
            .map(|p| [p[0], p[1], p[2]])
            .collect()
    }

    /// Return median positive depth across active splats (fallback `1.0`).
    pub fn median_depth(&self) -> f32 {
        let mut depths: Vec<f32> = self
            .pos_alpha
            .iter()
            .take(self.count)
            .filter_map(|p| (p[2].is_finite() && p[2] > 0.0).then_some(p[2]))
            .collect();
        if depths.is_empty() {
            depths = self
                .pos_alpha
                .iter()
                .take(self.count)
                .filter_map(|p| {
                    let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    (d.is_finite() && d > 0.0).then_some(d)
                })
                .collect();
        }
        if depths.is_empty() {
            1.0
        } else {
            percentile_f64(&depths, 50.0) as f32
        }
    }

    /// Compute bounding box `(min, max)` across active splats.
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        if self.count == 0 {
            return ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in self.pos_alpha.iter().take(self.count) {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                continue;
            }
            for c in 0..3 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
        if !lo[0].is_finite() {
            ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        } else {
            (lo, hi)
        }
    }

    /// Compute vertical FOV in degrees from `(height, focal)`.
    pub fn vertical_fov_deg(&self) -> f32 {
        (2.0 * (0.5 * self.height.max(1) as f32 / self.focal.max(1.0)).atan())
            .to_degrees()
            .clamp(5.0, 140.0)
    }

    /// Compute effective `(ewa_filter, antialiased)` matching `web/viewer.js` lifted-scene rules.
    pub fn effective_ewa_and_aa(&self, mode_hint: Option<&str>) -> (f32, bool) {
        let lifted = self.is_lifted
            || mode_hint == Some("layered")
            || (mode_hint == Some("full") && self.sh_degree == 0 && self.ewa_filter <= 0.2);
        if lifted {
            (self.ewa_filter.min(0.1), false)
        } else {
            (self.ewa_filter, self.antialiased)
        }
    }

    /// Compute outlier-resistant `(center, orbit_distance)` from median position and `2.2 * p90` radius.
    pub fn world_framing(&self) -> ([f32; 3], f32) {
        let mut xs = Vec::with_capacity(self.count);
        let mut ys = Vec::with_capacity(self.count);
        let mut zs = Vec::with_capacity(self.count);
        for p in self.pos_alpha.iter().take(self.count) {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                xs.push(p[0]);
                ys.push(p[1]);
                zs.push(p[2]);
            }
        }
        if xs.is_empty() {
            return ([0.0, 0.0, 0.0], 1.0);
        }
        let center = [
            percentile_f64(&xs, 50.0) as f32,
            percentile_f64(&ys, 50.0) as f32,
            percentile_f64(&zs, 50.0) as f32,
        ];
        let dists: Vec<f32> = xs
            .iter()
            .zip(ys.iter())
            .zip(zs.iter())
            .map(|((&x, &y), &z)| {
                let dx = f64::from(x) - f64::from(center[0]);
                let dy = f64::from(y) - f64::from(center[1]);
                let dz = f64::from(z) - f64::from(center[2]);
                dx.hypot(dy).hypot(dz) as f32
            })
            .collect();
        let orbit_dist = (2.2 * percentile_f64(&dists, 90.0)).max(0.5) as f32;
        let orbit_dist = if orbit_dist.is_finite() {
            orbit_dist
        } else {
            1.0
        };
        (center, orbit_dist)
    }

    /// Override inferred camera framing using saved metadata (`width`, `height`, `focal`, `depth`).
    pub fn apply_camera_metadata(
        &mut self,
        width: Option<u32>,
        height: Option<u32>,
        focal: Option<f32>,
        depth: Option<f32>,
    ) {
        let has_width = width.is_some_and(|w| w > 0);
        let has_height = height.is_some_and(|h| h > 0);
        let has_focal = focal.is_some_and(|f| f.is_finite() && f > 0.0);
        if let Some(w) = width.filter(|&v| v > 0) {
            self.width = w;
        }
        if let Some(h) = height.filter(|&v| v > 0) {
            self.height = h;
        }
        if let Some(f) = focal.filter(|v| v.is_finite() && *v > 0.0) {
            self.focal = f;
        }
        if let Some(d) = depth.filter(|v| v.is_finite() && *v > 0.05) {
            self.center_depth = d;
        }
        if has_width && has_height && has_focal {
            self.default_free_camera = false;
        }
    }
}

/// Pack a unit `(w, x, y, z)` quaternion into smallest-3 `u32` (matching `viewer_pack.py`).
pub fn encode_smallest_three_quat(q_wxyz: [f32; 4]) -> u32 {
    let norm = (q_wxyz[0] * q_wxyz[0]
        + q_wxyz[1] * q_wxyz[1]
        + q_wxyz[2] * q_wxyz[2]
        + q_wxyz[3] * q_wxyz[3])
        .sqrt();
    let mut q = if norm > 1e-8 && norm.is_finite() {
        [
            q_wxyz[0] / norm,
            q_wxyz[1] / norm,
            q_wxyz[2] / norm,
            q_wxyz[3] / norm,
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };

    let mut largest = 0usize;
    let mut max_abs = q[0].abs();
    for (i, &val) in q.iter().enumerate().skip(1) {
        if val.abs() > max_abs {
            max_abs = val.abs();
            largest = i;
        }
    }
    if q[largest] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }

    let mut rem = [0.0_f32; 3];
    let mut out_i = 0usize;
    for (i, &val) in q.iter().enumerate() {
        if i != largest {
            rem[out_i] = val;
            out_i += 1;
        }
    }
    let qa = ((rem[0] * SQRT2 * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round_ties_even() as u32;
    let qb = ((rem[1] * SQRT2 * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round_ties_even() as u32;
    let qc = ((rem[2] * SQRT2 * 0.5 + 0.5).clamp(0.0, 1.0) * 1023.0).round_ties_even() as u32;
    ((largest as u32) << 30) | (qc << 20) | (qb << 10) | qa
}

/// Decode a smallest-3 `u32` quaternion back to unit `(w, x, y, z)`.
pub fn decode_smallest_three_quat(packed: u32) -> [f32; 4] {
    let largest = (packed >> 30) & 3;
    let a = ((packed & 1023) as f32 / 1023.0 * 2.0 - 1.0) * INV_SQRT2;
    let b = (((packed >> 10) & 1023) as f32 / 1023.0 * 2.0 - 1.0) * INV_SQRT2;
    let c = (((packed >> 20) & 1023) as f32 / 1023.0 * 2.0 - 1.0) * INV_SQRT2;
    let w = (1.0 - (a * a + b * b + c * c)).max(0.0).sqrt();
    match largest {
        0 => [w, a, b, c],
        1 => [a, w, b, c],
        2 => [a, b, w, c],
        _ => [a, b, c, w],
    }
}

pub(crate) fn pack_half2x16(a: f32, b: f32) -> u32 {
    let lo = u32::from(f16::from_f32(a).to_bits());
    let hi = u32::from(f16::from_f32(b).to_bits());
    lo | (hi << 16)
}

pub(crate) fn pack_geom_entry(
    log_scales: [f32; 3],
    dc_srgb: [f32; 3],
    quat_wxyz: [f32; 4],
) -> [u32; 4] {
    let ls = [
        log_scales[0].clamp(MIN_LOG_SCALE, MAX_LOG_SCALE),
        log_scales[1].clamp(MIN_LOG_SCALE, MAX_LOG_SCALE),
        log_scales[2].clamp(MIN_LOG_SCALE, MAX_LOG_SCALE),
    ];
    let dc = [
        dc_srgb[0].clamp(-MAX_DC_VAL, MAX_DC_VAL),
        dc_srgb[1].clamp(-MAX_DC_VAL, MAX_DC_VAL),
        dc_srgb[2].clamp(-MAX_DC_VAL, MAX_DC_VAL),
    ];
    [
        pack_half2x16(ls[0], ls[1]),
        pack_half2x16(ls[2], dc[0]),
        pack_half2x16(dc[1], dc[2]),
        encode_smallest_three_quat(quat_wxyz),
    ]
}

/// Compute opaque center-ray focus depth directly from metric `pos_alpha`.
pub fn center_depth_metric(pos_alpha: &[[f32; 4]], count: usize, fallback: f32) -> f32 {
    if count == 0 {
        return fallback;
    }
    let stride = (count / 150_000).max(1);
    let mut samples: Vec<(f32, f64)> = Vec::new();
    let mut weight = 0.0_f64;
    let mut i = 0usize;
    while i < count {
        let p = pos_alpha[i];
        if p[3] >= 0.25 && p[2].is_finite() && p[2] > 0.0 {
            let radius = f64::from(p[0]).hypot(f64::from(p[1])) / f64::from(p[2]);
            if radius < 0.35 {
                let c = f64::from(p[3]) * (1.0 - radius / 0.35);
                samples.push((p[2], c));
                weight += c;
            }
        }
        i += stride;
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cumulative = 0.0_f64;
    let target = weight * 0.35;
    for (d, c) in samples {
        cumulative += c;
        if cumulative >= target {
            return d;
        }
    }
    fallback
}

/// Raw metric Gaussian attribute arrays used internally by `ply_import` and `spv1`.
pub(crate) struct RawSpv1Input {
    pub xyz: Vec<[f32; 3]>,
    pub log_scales: Vec<[f32; 3]>,
    pub quats_wxyz: Vec<[f32; 4]>,
    pub dc_srgb: Vec<[f32; 3]>,
    pub opacities: Vec<f32>,
    /// Basis-major SH rest coefficients: per-splat 15 RGB triplets (padded with 0 for degree < 3).
    pub sh_rest: Option<Vec<[[f32; 3]; 15]>>,
    pub sh_degree: u8,
    pub ewa_filter: f32,
    pub antialiased: bool,
    pub allow_negative_z: bool,
    pub width: u32,
    pub height: u32,
    pub focal: f32,
    pub default_free_camera: bool,
    pub limit: usize,
}

pub(crate) fn pack_raw_to_spv1(raw: RawSpv1Input) -> Result<Spv1Scene, CoreError> {
    let total = raw.xyz.len();
    let mut valid_idx = Vec::with_capacity(total);
    for i in 0..total {
        let p = raw.xyz[i];
        let ls = raw.log_scales[i];
        let q = raw.quats_wxyz[i];
        let dc = raw.dc_srgb[i];
        let o = raw.opacities[i];
        let ok = p.iter().all(|v| v.is_finite())
            && ls.iter().all(|v| v.is_finite())
            && q.iter().all(|v| v.is_finite())
            && dc.iter().all(|v| v.is_finite())
            && o.is_finite()
            && o >= MIN_OPACITY_U8
            && (raw.allow_negative_z || p[2] > 0.0);
        if ok {
            valid_idx.push(i);
        }
    }
    if valid_idx.is_empty() {
        return Err(CoreError::InvalidInput(
            "cannot pack an empty scene into SPV1".into(),
        ));
    }

    if raw.limit > 0 && valid_idx.len() > raw.limit {
        let mut scored: Vec<(f32, usize)> = valid_idx
            .iter()
            .map(|&idx| {
                let s_max = raw.log_scales[idx]
                    .into_iter()
                    .fold(f32::NEG_INFINITY, f32::max)
                    .clamp(MIN_LOG_SCALE, MAX_LOG_SCALE)
                    .exp();
                let p = raw.xyz[idx];
                let dist = if p[2] > 0.0 {
                    p[2].max(1e-3)
                } else {
                    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-3)
                };
                let ratio = s_max / dist;
                (raw.opacities[idx] * ratio * ratio, idx)
            })
            .collect();
        let nth = raw.limit - 1;
        scored.select_nth_unstable_by(nth, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        valid_idx = scored[..raw.limit].iter().map(|&(_, idx)| idx).collect();
        valid_idx.sort_unstable();
    }

    let count = valid_idx.len();
    let tex_height = count.div_ceil(SPV1_TEX_WIDTH as usize).max(1) as u32;
    let texels = (SPV1_TEX_WIDTH as usize) * (tex_height as usize);
    let mut pos_alpha = vec![[0.0_f32; 4]; texels];
    let mut geom = vec![[0_u32; 4]; texels];

    for (out_i, &src_i) in valid_idx.iter().enumerate() {
        let p = raw.xyz[src_i];
        pos_alpha[out_i] = [p[0], p[1], p[2], raw.opacities[src_i].clamp(0.0, 1.0)];
        geom[out_i] = pack_geom_entry(
            raw.log_scales[src_i],
            raw.dc_srgb[src_i],
            raw.quats_wxyz[src_i],
        );
    }

    let sh_degree = raw.sh_degree.min(3);
    let (sh_scales, sh_bands) = match (sh_degree, raw.sh_rest.as_deref()) {
        (deg, Some(sh_rest)) if deg > 0 => quantize_sh_bands(sh_rest, &valid_idx, deg, texels),
        _ => ([0.0_f32; 3], Vec::new()),
    };

    let mut scene = Spv1Scene {
        count,
        predicted: total,
        sh_degree: sh_bands.len() as u8,
        antialiased: raw.antialiased,
        metric: true,
        ewa_filter: raw.ewa_filter,
        sh_scales,
        tex_width: SPV1_TEX_WIDTH,
        tex_height,
        width: raw.width.max(1),
        height: raw.height.max(1),
        focal: raw.focal.max(1.0),
        center_depth: 1.0,
        default_free_camera: raw.default_free_camera,
        is_lifted: false,
        focus_center: None,
        orbit_distance: None,
        max_tilt_deg: None,
        pos_alpha,
        geom,
        sh_bands,
        layer_flags: Vec::new(),
    };
    let med = scene.median_depth();
    scene.center_depth = center_depth_metric(&scene.pos_alpha, scene.count, med);
    Ok(scene)
}

const SH_BYTE_RANGES: [(usize, std::ops::Range<usize>); 3] = [(0, 0..9), (1, 9..24), (2, 24..45)];

fn allocate_layer_counts(counts: &[usize], budget: usize) -> Vec<usize> {
    let total: usize = counts.iter().sum();
    if budget == 0 || counts.is_empty() {
        return vec![0; counts.len()];
    }
    if total <= budget {
        return counts.to_vec();
    }
    let mut alloc: Vec<usize> = counts
        .iter()
        .map(|&n| ((n as u128 * budget as u128) / total as u128) as usize)
        .collect();
    let mut used: usize = alloc.iter().sum();
    for (a, &n) in alloc.iter_mut().zip(counts) {
        if used >= budget {
            break;
        }
        if *a < n {
            *a += 1;
            used += 1;
        }
    }
    alloc
}

fn copy_rescaled_sh_splat(
    layer: &Spv1Scene,
    src_idx: usize,
    dst_scales: [f32; 3],
    max_deg: usize,
    sh_bands: &mut [Vec<[u32; 4]>],
    dst_idx: usize,
) {
    let layer_deg = (layer.sh_degree as usize).min(layer.sh_bands.len()).min(3);
    let mut flat = [128u8; 48];
    for (tex_idx, band) in layer.sh_bands.iter().take(layer_deg).enumerate() {
        if let Some(words) = band.get(src_idx) {
            for (w_idx, &word) in words.iter().enumerate() {
                let off = tex_idx * 16 + w_idx * 4;
                flat[off..off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    for (band_idx, range) in SH_BYTE_RANGES {
        if band_idx >= max_deg {
            break;
        }
        let old_scale = layer.sh_scales[band_idx];
        let new_scale = dst_scales[band_idx];
        let valid = band_idx < layer_deg
            && old_scale.is_finite()
            && old_scale > 0.0
            && new_scale.is_finite()
            && new_scale > 0.0;
        if !valid {
            for b in &mut flat[range] {
                *b = 128;
            }
        } else if (old_scale - new_scale).abs() > 1e-12 {
            let ratio = old_scale / new_scale;
            for b in &mut flat[range] {
                let scaled = (f32::from(*b) - 128.0) * ratio + 128.0;
                *b = scaled.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    for (tex_idx, band) in sh_bands.iter_mut().enumerate().take(max_deg) {
        let off = tex_idx * 16;
        let mut words = [0x8080_8080_u32; 4];
        for (w_idx, word) in words.iter_mut().enumerate() {
            let bo = off + w_idx * 4;
            *word = u32::from_le_bytes([flat[bo], flat[bo + 1], flat[bo + 2], flat[bo + 3]]);
        }
        band[dst_idx] = words;
    }
}

/// Merge multiple [`Spv1Scene`] layers tagged with `layer_flags` into a single GPU-ready scene.
///
/// When total active splats exceed `max_splats` (`0` means unlimited), non-street layers
/// (`flag != 0`) are preserved intact up to `max_splats` and street layers (`flag == 0`) are
/// uniformly stride-subsampled to fit the remaining budget. SH degrees and scales are harmonized
/// across all contributing layers; SH0 layers are padded with neutral `0x8080_8080` words.
pub fn merge_spv1_layers(layers: &[(&Spv1Scene, u32)], max_splats: usize) -> Spv1Scene {
    let active: Vec<(&Spv1Scene, u32, usize)> = layers
        .iter()
        .filter_map(|&(scene, flag)| {
            let n = scene.count.min(scene.pos_alpha.len()).min(scene.geom.len());
            (n > 0).then_some((scene, flag, n))
        })
        .collect();

    if active.is_empty() {
        return Spv1Scene {
            count: 0,
            predicted: 0,
            sh_degree: 0,
            antialiased: false,
            metric: true,
            ewa_filter: 0.15,
            sh_scales: [0.0; 3],
            tex_width: SPV1_TEX_WIDTH,
            tex_height: 1,
            width: 1,
            height: 1,
            focal: 1.0,
            center_depth: 1.0,
            default_free_camera: false,
            is_lifted: false,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            pos_alpha: Vec::new(),
            geom: Vec::new(),
            sh_bands: Vec::new(),
            layer_flags: Vec::new(),
        };
    }

    let cap = if max_splats == 0 {
        usize::MAX
    } else {
        max_splats
    };
    let non_street_counts: Vec<usize> = active
        .iter()
        .filter_map(|&(_, flag, n)| (flag != 0).then_some(n))
        .collect();
    let street_counts: Vec<usize> = active
        .iter()
        .filter_map(|&(_, flag, n)| (flag == 0).then_some(n))
        .collect();
    let non_street_total: usize = non_street_counts.iter().sum();
    let non_street_alloc = allocate_layer_counts(&non_street_counts, cap);
    let street_budget = cap.saturating_sub(non_street_total);
    let street_alloc = allocate_layer_counts(&street_counts, street_budget);

    let mut ns_cursor = 0usize;
    let mut st_cursor = 0usize;
    let mut plan: Vec<(&Spv1Scene, u32, usize, usize)> = Vec::with_capacity(active.len());
    let mut total_out = 0usize;
    let mut predicted = 0usize;
    for &(scene, flag, n) in &active {
        predicted = predicted.saturating_add(scene.predicted.max(n));
        let keep = if flag == 0 {
            let k = street_alloc[st_cursor];
            st_cursor += 1;
            k
        } else {
            let k = non_street_alloc[ns_cursor];
            ns_cursor += 1;
            k
        };
        if keep > 0 {
            plan.push((scene, flag, n, keep));
            total_out += keep;
        }
    }

    let primary = active
        .iter()
        .find(|&&(_, flag, _)| flag == 0)
        .unwrap_or(&active[0])
        .0;

    let max_deg = plan
        .iter()
        .map(|&(s, _, _, _)| (s.sh_degree as usize).min(s.sh_bands.len()).min(3))
        .max()
        .unwrap_or(0);
    let mut sh_scales = [0.0_f32; 3];
    for &(scene, _, _, _) in &plan {
        let deg = (scene.sh_degree as usize).min(scene.sh_bands.len()).min(3);
        for (b, scale) in sh_scales.iter_mut().enumerate().take(deg) {
            let s = scene.sh_scales[b];
            if s.is_finite() && s > 0.0 {
                *scale = scale.max(s);
            }
        }
    }

    let tex_height = total_out.div_ceil(SPV1_TEX_WIDTH as usize).max(1) as u32;
    let texels = (SPV1_TEX_WIDTH as usize) * (tex_height as usize);
    let mut pos_alpha = vec![[0.0_f32; 4]; texels];
    let mut geom = vec![[0_u32; 4]; texels];
    let mut sh_bands = vec![vec![[0x8080_8080_u32; 4]; texels]; max_deg];
    let mut layer_flags = Vec::with_capacity(total_out);

    let mut out_i = 0usize;
    for (scene, flag, src_len, keep) in plan {
        for k in 0..keep {
            let src_i = if keep == src_len {
                k
            } else {
                ((k as u128 * src_len as u128) / keep as u128) as usize
            };
            pos_alpha[out_i] = scene.pos_alpha[src_i];
            geom[out_i] = scene.geom[src_i];
            if max_deg > 0 {
                copy_rescaled_sh_splat(scene, src_i, sh_scales, max_deg, &mut sh_bands, out_i);
            }
            layer_flags.push(flag);
            out_i += 1;
        }
    }

    let mut merged = Spv1Scene {
        count: total_out,
        predicted: predicted.max(total_out),
        sh_degree: max_deg as u8,
        antialiased: primary.antialiased,
        metric: primary.metric,
        ewa_filter: primary.ewa_filter,
        sh_scales,
        tex_width: SPV1_TEX_WIDTH,
        tex_height,
        width: primary.width,
        height: primary.height,
        focal: primary.focal,
        center_depth: primary.center_depth,
        default_free_camera: primary.default_free_camera,
        is_lifted: primary.is_lifted,
        focus_center: primary.focus_center,
        orbit_distance: primary.orbit_distance,
        max_tilt_deg: primary.max_tilt_deg,
        pos_alpha,
        geom,
        sh_bands,
        layer_flags,
    };
    let med = merged.median_depth();
    merged.center_depth = center_depth_metric(&merged.pos_alpha, merged.count, med);
    merged
}

fn quantize_sh_bands(
    sh_rest: &[[[f32; 3]; 15]],
    valid_idx: &[usize],
    sh_degree: u8,
    texels: usize,
) -> ([f32; 3], Vec<Vec<[u32; 4]>>) {
    let mut scales = [0.0_f32; 3];
    let deg = sh_degree as usize;
    for (band_idx, &(start, end)) in SH_BAND_SLICES.iter().enumerate().take(deg) {
        let mut max_abs = 0.0_f32;
        for &src_i in valid_idx {
            for basis in &sh_rest[src_i][start..end] {
                for &ch in basis {
                    if ch.is_finite() {
                        max_abs = max_abs.max(ch.abs());
                    }
                }
            }
        }
        scales[band_idx] = if max_abs >= 1e-8 { max_abs } else { 0.0 };
    }

    let mut bands = vec![vec![[0x8080_8080_u32; 4]; texels]; deg];
    let max_bytes = match deg {
        1 => 9usize,
        2 => 24usize,
        _ => 45usize,
    };

    for (out_i, &src_i) in valid_idx.iter().enumerate() {
        let mut flat = [128u8; 48];
        let mut byte_pos = 0usize;
        for (band_idx, &(start, end)) in SH_BAND_SLICES.iter().enumerate().take(deg) {
            let scale = scales[band_idx];
            for basis in &sh_rest[src_i][start..end] {
                for &ch in basis {
                    let norm = if scale > 0.0 && ch.is_finite() {
                        (ch / scale).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    flat[byte_pos] =
                        (norm * 127.0 + 128.0).round_ties_even().clamp(0.0, 255.0) as u8;
                    byte_pos += 1;
                }
            }
        }
        for b in &mut flat[byte_pos..48] {
            *b = 128;
        }
        for (tex_idx, band) in bands.iter_mut().enumerate().take(deg) {
            let start = tex_idx * 16;
            let end = (start + 16).min(max_bytes);
            if end <= start {
                continue;
            }
            let mut words = [0x8080_8080_u32; 4];
            for (w_idx, word) in words.iter_mut().enumerate() {
                let off = start + w_idx * 4;
                *word =
                    u32::from_le_bytes([flat[off], flat[off + 1], flat[off + 2], flat[off + 3]]);
            }
            band[out_i] = words;
        }
    }

    (scales, bands)
}

/// Unproject NDC `Gaussians3D` to metric space and pack into `Spv1Scene`.
pub fn pack_gaussians_to_spv1(
    gaussians: &Gaussians3D,
    width: u32,
    height: u32,
    focal: f32,
    limit: usize,
) -> Result<Spv1Scene, CoreError> {
    let n = gaussians.len();
    let sx = f64::from(width) / (2.0 * f64::from(focal.max(1e-3)));
    let sy = f64::from(height) / (2.0 * f64::from(focal.max(1e-3)));
    let lin_scale = [sx, sy, 1.0_f64];

    let mut xyz = Vec::with_capacity(n);
    let mut log_scales = Vec::with_capacity(n);
    let mut quats_wxyz = Vec::with_capacity(n);
    let mut dc_srgb = Vec::with_capacity(n);
    let mut opacities = Vec::with_capacity(n);

    for i in 0..n {
        let m = gaussians.means[i];
        let s = gaussians.scales[i];
        let q = gaussians.quats[i];
        let c = gaussians.colors_lin[i];
        let o = gaussians.opacities[i];
        if !(m[0].is_finite()
            && m[1].is_finite()
            && m[2].is_finite()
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
            && m[2] > 0.0
            && s[0] > 0.0
            && s[1] > 0.0
            && s[2] > 0.0)
        {
            continue;
        }
        let rot = rot_from_quat_f64(q);
        let mut cov_factor = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for col in 0..3 {
                cov_factor[r][col] = lin_scale[r] * rot[r][col] * f64::from(s[col]).abs();
            }
        }
        let (s_metric, u_metric) = svd_3x3(cov_factor);
        let q_metric = quat_from_rot_f64(u_metric);
        xyz.push([
            (f64::from(m[0]) * sx) as f32,
            (f64::from(m[1]) * sy) as f32,
            m[2],
        ]);
        log_scales.push([
            (s_metric[0].max(1e-8).ln()) as f32,
            (s_metric[1].max(1e-8).ln()) as f32,
            (s_metric[2].max(1e-8).ln()) as f32,
        ]);
        quats_wxyz.push(q_metric);
        dc_srgb.push([
            linear_to_srgb_f32(c[0]),
            linear_to_srgb_f32(c[1]),
            linear_to_srgb_f32(c[2]),
        ]);
        opacities.push(o.clamp(0.0, 1.0));
    }

    let mut scene = pack_raw_to_spv1(RawSpv1Input {
        xyz,
        log_scales,
        quats_wxyz,
        dc_srgb,
        opacities,
        sh_rest: None,
        sh_degree: 0,
        ewa_filter: 0.1,
        antialiased: false,
        allow_negative_z: false,
        width,
        height,
        focal,
        default_free_camera: false,
        limit,
    })?;
    scene.is_lifted = true;
    Ok(scene)
}

struct ParsedSplatRecord {
    pos: [f32; 3],
    scale: [f32; 3],
    dc_srgb: [f32; 3],
    opacity: f32,
    quat_wxyz: [f32; 4],
}

fn parse_splat_record(rec: &[u8; 32]) -> Option<ParsedSplatRecord> {
    let px = f32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
    let py = f32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
    let pz = f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
    let scx = f32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]);
    let scy = f32::from_le_bytes([rec[16], rec[17], rec[18], rec[19]]);
    let scz = f32::from_le_bytes([rec[20], rec[21], rec[22], rec[23]]);
    let r = f32::from(rec[24]) / 255.0;
    let g = f32::from(rec[25]) / 255.0;
    let b = f32::from(rec[26]) / 255.0;
    let a = f32::from(rec[27]) / 255.0;
    let q = [
        (f32::from(rec[28]) - 128.0) / 127.0,
        (f32::from(rec[29]) - 128.0) / 127.0,
        (f32::from(rec[30]) - 128.0) / 127.0,
        (f32::from(rec[31]) - 128.0) / 127.0,
    ];
    if !(px.is_finite()
        && py.is_finite()
        && pz.is_finite()
        && scx.is_finite()
        && scy.is_finite()
        && scz.is_finite()
        && scx > 0.0
        && scy > 0.0
        && scz > 0.0
        && a >= MIN_OPACITY_U8)
    {
        return None;
    }
    Some(ParsedSplatRecord {
        pos: [px, py, pz],
        scale: [scx, scy, scz],
        dc_srgb: [r, g, b],
        opacity: a,
        quat_wxyz: q,
    })
}

/// Convert a legacy 32-byte-per-splat [`PackedScene`] into a metric [`Spv1Scene`].
pub fn convert_packed_splat_to_spv1(packed: &PackedScene) -> Result<Spv1Scene, CoreError> {
    let mut scene = convert_splat_bytes_to_spv1(
        &packed.splat_bytes,
        packed.width,
        packed.height,
        packed.focal,
    )?;
    scene.ewa_filter = 0.1;
    scene.antialiased = false;
    scene.is_lifted = true;
    Ok(scene)
}

/// Convert raw 32-byte-per-splat NDC `.splat` bytes into a metric [`Spv1Scene`].
pub fn convert_splat_bytes_to_spv1(
    bytes: &[u8],
    width: u32,
    height: u32,
    focal: f32,
) -> Result<Spv1Scene, CoreError> {
    let count = bytes.len() / 32;
    if count == 0 {
        return Err(CoreError::InvalidInput("empty .splat buffer".into()));
    }
    let eff_w = width.max(1);
    let eff_h = height.max(1);
    let eff_f = if focal.is_finite() && focal > 0.0 {
        focal
    } else {
        eff_w.max(eff_h) as f32
    };
    let sx = f64::from(eff_w) / (2.0 * f64::from(eff_f));
    let sy = f64::from(eff_h) / (2.0 * f64::from(eff_f));
    let lin_scale = [sx, sy, 1.0_f64];

    let mut xyz = Vec::with_capacity(count);
    let mut log_scales = Vec::with_capacity(count);
    let mut quats_wxyz = Vec::with_capacity(count);
    let mut dc_srgb = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);

    for rec in bytes.as_chunks::<32>().0 {
        let Some(r) = parse_splat_record(rec) else {
            continue;
        };
        if r.pos[2] <= 0.0 {
            continue;
        }
        let rot = rot_from_quat_f64(r.quat_wxyz);
        let mut cov_factor = [[0.0_f64; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                cov_factor[row][col] =
                    lin_scale[row] * rot[row][col] * f64::from(r.scale[col]).abs();
            }
        }
        let (s_metric, u_metric) = svd_3x3(cov_factor);
        xyz.push([
            (f64::from(r.pos[0]) * sx) as f32,
            (f64::from(r.pos[1]) * sy) as f32,
            r.pos[2],
        ]);
        log_scales.push([
            (s_metric[0].max(1e-8).ln()) as f32,
            (s_metric[1].max(1e-8).ln()) as f32,
            (s_metric[2].max(1e-8).ln()) as f32,
        ]);
        quats_wxyz.push(quat_from_rot_f64(u_metric));
        dc_srgb.push(r.dc_srgb);
        opacities.push(r.opacity);
    }

    pack_raw_to_spv1(RawSpv1Input {
        xyz,
        log_scales,
        quats_wxyz,
        dc_srgb,
        opacities,
        sh_rest: None,
        sh_degree: 0,
        ewa_filter: 0.15,
        antialiased: true,
        allow_negative_z: false,
        width: eff_w,
        height: eff_h,
        focal: eff_f,
        default_free_camera: false,
        limit: DEFAULT_SPV1_LIMIT,
    })
}

/// Import a standalone 32-byte-per-splat `.splat` buffer into an [`Spv1Scene`] with isotropic coordinates.
pub fn import_splat_bytes_to_spv1(bytes: &[u8], limit: usize) -> Result<Spv1Scene, CoreError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(32) {
        return Err(CoreError::InvalidInput(
            "invalid .splat buffer length (expected non-empty multiple of 32 bytes)".into(),
        ));
    }
    let count = bytes.len() / 32;
    let mut xyz = Vec::with_capacity(count);
    let mut log_scales = Vec::with_capacity(count);
    let mut quats_wxyz = Vec::with_capacity(count);
    let mut dc_srgb = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);
    let mut pos_z = 0usize;

    for rec in bytes.as_chunks::<32>().0 {
        let Some(r) = parse_splat_record(rec) else {
            continue;
        };
        if r.pos[2] > 0.0 {
            pos_z += 1;
        }
        xyz.push(r.pos);
        log_scales.push([
            r.scale[0].max(1e-8).ln(),
            r.scale[1].max(1e-8).ln(),
            r.scale[2].max(1e-8).ln(),
        ]);
        quats_wxyz.push(r.quat_wxyz);
        dc_srgb.push(r.dc_srgb);
        opacities.push(r.opacity);
    }

    let valid_count = xyz.len();
    let default_free_camera = pos_z * 10 < valid_count * 9;
    pack_raw_to_spv1(RawSpv1Input {
        xyz,
        log_scales,
        quats_wxyz,
        dc_srgb,
        opacities,
        sh_rest: None,
        sh_degree: 0,
        ewa_filter: 0.1,
        antialiased: false,
        allow_negative_z: true,
        width: 1024,
        height: 1024,
        focal: 512.0,
        default_free_camera,
        limit: if limit == 0 {
            DEFAULT_SPV1_LIMIT
        } else {
            limit
        },
    })
}

/// Parse an `SPV1` binary buffer into an [`Spv1Scene`].
pub fn parse_spv1_bytes(bytes: &[u8]) -> Result<Spv1Scene, CoreError> {
    if bytes.len() < SPV1_HEADER_BYTES {
        return Err(CoreError::InvalidInput("SPV1 header truncated".into()));
    }
    if bytes[0..4] != SPV1_MAGIC {
        return Err(CoreError::InvalidInput("invalid SPV1 magic bytes".into()));
    }
    let u32_at = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let f32_at = |off: usize| {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };

    let version = u32_at(4);
    if version != SPV1_VERSION {
        return Err(CoreError::InvalidInput(format!(
            "unsupported SPV1 version {version}"
        )));
    }
    let count = u32_at(8) as usize;
    let sh_degree = u32_at(12);
    let flags = u32_at(16);
    let predicted = u32_at(20) as usize;
    let ewa_filter = f32_at(24);
    let sh_scales = [f32_at(28), f32_at(32), f32_at(36)];
    let tex_width = u32_at(40);
    let tex_height = u32_at(44);
    if count == 0
        || sh_degree > 3
        || tex_width == 0
        || tex_height == 0
        || !tex_width.is_power_of_two()
    {
        return Err(CoreError::InvalidInput("invalid SPV1 header fields".into()));
    }
    let texels = (tex_width as usize)
        .checked_mul(tex_height as usize)
        .ok_or_else(|| CoreError::InvalidInput("SPV1 dimensions overflow".into()))?;
    let expected_len = SPV1_HEADER_BYTES
        .checked_add(
            texels
                .saturating_mul(16)
                .saturating_mul(2 + sh_degree as usize),
        )
        .ok_or_else(|| CoreError::InvalidInput("SPV1 payload size overflow".into()))?;
    if bytes.len() != expected_len {
        return Err(CoreError::InvalidInput(format!(
            "SPV1 size mismatch: expected {expected_len} bytes, got {}",
            bytes.len()
        )));
    }

    let mut offset = SPV1_HEADER_BYTES;
    let mut pos_alpha = Vec::with_capacity(texels);
    for _ in 0..texels {
        pos_alpha.push([
            f32_at(offset),
            f32_at(offset + 4),
            f32_at(offset + 8),
            f32_at(offset + 12),
        ]);
        offset += 16;
    }
    let mut geom = Vec::with_capacity(texels);
    for _ in 0..texels {
        geom.push([
            u32_at(offset),
            u32_at(offset + 4),
            u32_at(offset + 8),
            u32_at(offset + 12),
        ]);
        offset += 16;
    }
    let mut sh_bands = Vec::with_capacity(sh_degree as usize);
    for _ in 0..sh_degree {
        let mut band = Vec::with_capacity(texels);
        for _ in 0..texels {
            band.push([
                u32_at(offset),
                u32_at(offset + 4),
                u32_at(offset + 8),
                u32_at(offset + 12),
            ]);
            offset += 16;
        }
        sh_bands.push(band);
    }

    let positions: Vec<[f32; 3]> = pos_alpha
        .iter()
        .take(count)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let opacities: Vec<f32> = pos_alpha.iter().take(count).map(|p| p[3]).collect();
    let (inf_w, inf_h, inf_focal, default_free_camera) =
        crate::ply_import::infer_camera_framing(&positions, Some(&opacities), None);

    let mut scene = Spv1Scene {
        count,
        predicted: predicted.max(count),
        sh_degree: sh_degree as u8,
        antialiased: (flags & SPV1_FLAG_ANTIALIASED) != 0,
        metric: (flags & SPV1_FLAG_METRIC) != 0,
        ewa_filter: if ewa_filter.is_finite() && ewa_filter >= 0.0 {
            ewa_filter
        } else {
            0.15
        },
        sh_scales,
        tex_width,
        tex_height,
        width: inf_w,
        height: inf_h,
        focal: inf_focal,
        center_depth: 1.0,
        default_free_camera,
        is_lifted: false,
        focus_center: None,
        orbit_distance: None,
        max_tilt_deg: None,
        pos_alpha,
        geom,
        sh_bands,
        layer_flags: Vec::new(),
    };
    let med = scene.median_depth();
    scene.center_depth = center_depth_metric(&scene.pos_alpha, scene.count, med);
    Ok(scene)
}

/// Serialize an [`Spv1Scene`] to exact `SPV1` binary bytes.
pub fn serialize_spv1_bytes(scene: &Spv1Scene) -> Vec<u8> {
    let texels = (scene.tex_width as usize) * (scene.tex_height as usize);
    let deg = scene.sh_bands.len().min(3);
    let total_bytes = SPV1_HEADER_BYTES + texels * 16 * (2 + deg);
    let mut out = Vec::with_capacity(total_bytes);

    let flags = if scene.metric { SPV1_FLAG_METRIC } else { 0 }
        | if scene.antialiased {
            SPV1_FLAG_ANTIALIASED
        } else {
            0
        };

    out.extend_from_slice(&SPV1_MAGIC);
    out.extend_from_slice(&SPV1_VERSION.to_le_bytes());
    out.extend_from_slice(&(scene.count as u32).to_le_bytes());
    out.extend_from_slice(&(deg as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(scene.predicted.max(scene.count) as u32).to_le_bytes());
    out.extend_from_slice(&scene.ewa_filter.to_le_bytes());
    for sc in scene.sh_scales {
        out.extend_from_slice(&sc.to_le_bytes());
    }
    out.extend_from_slice(&scene.tex_width.to_le_bytes());
    out.extend_from_slice(&scene.tex_height.to_le_bytes());
    for _ in 0..4 {
        out.extend_from_slice(&0_u32.to_le_bytes());
    }

    for p in scene.pos_alpha.iter().take(texels) {
        for v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for g in scene.geom.iter().take(texels) {
        for v in g {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for band in scene.sh_bands.iter().take(deg) {
        for entry in band.iter().take(texels) {
            for v in entry {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

/// Atomically serialize and write an [`Spv1Scene`] to disk.
pub fn write_spv1_atomic(scene: &Spv1Scene, out_path: &Path) -> Result<(), CoreError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = out_path.with_extension("spv1.tmp");
    let bytes = serialize_spv1_bytes(scene);
    let write_res = (|| -> Result<(), std::io::Error> {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        w.write_all(&bytes)?;
        w.flush()?;
        w.into_inner()?.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::Io(e));
    }
    if let Err(e) = fs::rename(&tmp, out_path) {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::Io(e));
    }
    Ok(())
}

/// Convert SH0 coefficient `f_dc` to sRGB `(f_dc * sqrt(1/(4*pi)) + 0.5)`.
pub(crate) fn sh0_to_srgb(f_dc: [f32; 3]) -> [f32; 3] {
    let c0 = (1.0_f64 / (4.0 * PI)).sqrt() as f32;
    [f_dc[0] * c0 + 0.5, f_dc[1] * c0 + 0.5, f_dc[2] * c0 + 0.5]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::pack_scene;

    fn make_test_spv1(
        count: usize,
        sh_degree: u8,
        antialiased: bool,
        ewa_filter: f32,
    ) -> Spv1Scene {
        let positions = vec![[0.0, 0.0, 2.0]; count];
        let mut spv = make_spv1_from_positions(&positions);
        spv.sh_degree = sh_degree;
        spv.antialiased = antialiased;
        spv.ewa_filter = ewa_filter;
        spv
    }

    fn make_spv1_from_positions(positions: &[[f32; 3]]) -> Spv1Scene {
        let count = positions.len();
        let tex_height = count.div_ceil(SPV1_TEX_WIDTH as usize).max(1) as u32;
        let texels = (SPV1_TEX_WIDTH as usize) * (tex_height as usize);
        let mut pos_alpha = vec![[0.0_f32; 4]; texels];
        for (i, p) in positions.iter().enumerate() {
            pos_alpha[i] = [p[0], p[1], p[2], 0.9];
        }
        Spv1Scene {
            count,
            predicted: count,
            sh_degree: 0,
            antialiased: true,
            metric: true,
            ewa_filter: 0.15,
            sh_scales: [0.0; 3],
            tex_width: SPV1_TEX_WIDTH,
            tex_height,
            width: 800,
            height: 600,
            focal: 700.0,
            center_depth: 2.0,
            default_free_camera: true,
            is_lifted: false,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            pos_alpha,
            geom: vec![[0; 4]; texels],
            sh_bands: Vec::new(),
            layer_flags: Vec::new(),
        }
    }

    #[test]
    fn test_effective_ewa_and_aa_matches_web_lifted_rule() {
        let mut spv = make_test_spv1(4, 0, true, 0.15);
        spv.is_lifted = false;
        assert_eq!(spv.effective_ewa_and_aa(Some("layered")), (0.1, false));
        assert_eq!(spv.effective_ewa_and_aa(Some("full")), (0.1, false));

        let mut full_wide = make_test_spv1(4, 0, true, 0.25);
        full_wide.is_lifted = false;
        assert_eq!(full_wide.effective_ewa_and_aa(Some("full")), (0.25, true));

        let mut sh3 = make_test_spv1(4, 3, true, 0.3);
        sh3.is_lifted = false;
        assert_eq!(sh3.effective_ewa_and_aa(None), (0.3, true));
        assert_eq!(sh3.effective_ewa_and_aa(Some("full")), (0.3, true));

        let mut lifted = make_test_spv1(4, 0, true, 0.25);
        lifted.is_lifted = true;
        assert_eq!(lifted.effective_ewa_and_aa(None), (0.1, false));

        let mut lifted_tight = make_test_spv1(4, 0, true, 0.05);
        lifted_tight.is_lifted = true;
        assert_eq!(lifted_tight.effective_ewa_and_aa(None), (0.05, false));
    }

    #[test]
    fn test_world_framing_ignores_distant_floater_outlier() {
        let mut pos = vec![[0.0, 0.0, 0.0]; 99];
        for (i, p) in pos.iter_mut().enumerate() {
            p[0] = ((i % 10) as f32 - 4.5) * 0.2;
            p[1] = ((i / 10) as f32 - 4.5) * 0.2;
        }
        pos.push([0.0, 0.0, 10_000.0]);
        let spv = make_spv1_from_positions(&pos);
        let (center, dist) = spv.world_framing();
        assert!(center[2].abs() < 0.5, "center z blown out: {}", center[2]);
        assert!(dist > 0.5 && dist < 10.0, "dist blown out: {dist}");
    }

    #[test]
    fn test_world_framing_empty_scene_returns_safe_fallback() {
        let spv = make_spv1_from_positions(&[]);
        let (center, dist) = spv.world_framing();
        assert_eq!(center, [0.0, 0.0, 0.0]);
        assert!(dist.is_finite() && dist >= 0.5);
    }

    #[test]
    fn test_pack_gaussians_to_spv1_sets_lifted_defaults() {
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.05, 0.05, 0.01]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![0.9],
        };
        let spv = pack_gaussians_to_spv1(&g, 640, 480, 500.0, DEFAULT_SPV1_LIMIT).unwrap();
        assert!(spv.is_lifted);
        assert!(!spv.antialiased);
        assert!((spv.ewa_filter - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_smallest_three_quat_roundtrip_all_components() {
        let cases = [
            [0.9238795, 0.3826834, 0.0, 0.0],
            [0.1, 0.9, -0.3, 0.2],
            [0.2, -0.1, 0.95, 0.15],
            [-0.25, 0.1, -0.2, 0.94],
        ];
        for raw in cases {
            let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
            let unit = raw.map(|v| v / norm);
            let packed = encode_smallest_three_quat(unit);
            let decoded = decode_smallest_three_quat(packed);
            let dot: f32 = unit.iter().zip(decoded.iter()).map(|(a, b)| a * b).sum();
            assert!(
                dot.abs() > 0.9999,
                "quat mismatch: unit={unit:?} decoded={decoded:?} dot={dot}"
            );
        }
    }

    #[test]
    fn test_spv1_serialize_parse_roundtrip_and_splat_conversion() {
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 2.0], [0.25, -0.1, 4.0]],
            scales: vec![[0.05, 0.05, 0.01], [0.1, 0.08, 0.02]],
            quats: vec![[1.0, 0.0, 0.0, 0.0], [INV_SQRT2, INV_SQRT2, 0.0, 0.0]],
            colors_lin: vec![[0.8, 0.2, 0.1], [0.1, 0.7, 0.9]],
            opacities: vec![0.95, 0.8],
        };
        let spv = pack_gaussians_to_spv1(&g, 800, 600, 700.0, DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert_eq!(spv.tex_width, SPV1_TEX_WIDTH);
        assert_eq!(spv.tex_height, 1);

        let bytes = serialize_spv1_bytes(&spv);
        assert_eq!(bytes.len(), SPV1_HEADER_BYTES + 2048 * 16 * 2);
        assert_eq!(&bytes[0..4], b"SPV1");

        let parsed = parse_spv1_bytes(&bytes).unwrap();
        assert_eq!(parsed.count, 2);
        assert_eq!(parsed.sh_degree, 0);
        assert!(parsed.metric);
        assert!(!parsed.antialiased);
        assert!((parsed.ewa_filter - 0.1).abs() < 1e-6);
        assert!((parsed.pos_alpha[0][2] - 2.0).abs() < 1e-6);

        let packed = pack_scene(&g, 100, (800.0 / 1400.0, 600.0 / 1400.0), (800, 600, 700.0));
        let conv = convert_packed_splat_to_spv1(&packed).unwrap();
        assert_eq!(conv.count, 2);
        assert!(!conv.default_free_camera);
        assert!(conv.is_lifted);
        assert!(!conv.antialiased);
        assert!((conv.ewa_filter - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_spv1_infers_telephoto_fov_and_applies_metadata_override() {
        let g = Gaussians3D {
            means: vec![[-0.1, -0.1, 60.0], [0.1, 0.1, 60.0]],
            scales: vec![[0.05, 0.05, 0.05], [0.05, 0.05, 0.05]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]; 2],
            colors_lin: vec![[0.5, 0.5, 0.5]; 2],
            opacities: vec![0.9, 0.9],
        };
        let spv = pack_gaussians_to_spv1(&g, 3664, 4580, 13962.77, DEFAULT_SPV1_LIMIT).unwrap();
        let bytes = serialize_spv1_bytes(&spv);
        let mut parsed = parse_spv1_bytes(&bytes).unwrap();
        assert!(!parsed.default_free_camera);
        assert!(parsed.vertical_fov_deg() < 25.0);

        parsed.apply_camera_metadata(Some(3664), Some(4580), Some(13962.77), Some(60.25));
        assert_eq!((parsed.width, parsed.height), (3664, 4580));
        assert!((parsed.focal - 13962.77).abs() < 1e-2);
        assert!((parsed.center_depth - 60.25).abs() < 1e-3);
        assert!((parsed.vertical_fov_deg() - 18.628).abs() < 0.05);
    }

    #[test]
    fn test_world_framing_guards_infinite_orbit_distance() {
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
            scales: vec![[0.05, 0.05, 0.05]; 2],
            quats: vec![[1.0, 0.0, 0.0, 0.0]; 2],
            colors_lin: vec![[0.5, 0.5, 0.5]; 2],
            opacities: vec![0.9, 0.9],
        };
        let mut spv = pack_gaussians_to_spv1(&g, 64, 64, 64.0, DEFAULT_SPV1_LIMIT).unwrap();
        // Force extreme finite f32 coordinates whose spread * 2.2 overflows f32::MAX.
        spv.pos_alpha[0] = [3e38, 0.0, 1.0, 0.9];
        spv.pos_alpha[1] = [-3e38, 0.0, 1.0, 0.9];
        let (_center, orbit_dist) = spv.world_framing();
        assert!(
            orbit_dist.is_finite() && (orbit_dist - 1.0).abs() < 1e-6,
            "expected finite fallback orbit_dist=1.0, got {orbit_dist}"
        );
    }

    #[test]
    fn test_merge_spv1_layers_harmonizes_sh_sets_flags_and_subsamples_street() {
        let street_pos: Vec<[f32; 3]> = (0..10).map(|i| [i as f32, 0.0, 2.0]).collect();
        let street = make_spv1_from_positions(&street_pos);

        let obj_pos: Vec<[f32; 3]> = (0..4).map(|i| [100.0 + i as f32, 1.0, 5.0]).collect();
        let mut obj = make_spv1_from_positions(&obj_pos);
        let obj_texels = (SPV1_TEX_WIDTH as usize) * (obj.tex_height as usize);
        obj.sh_degree = 3;
        obj.sh_scales = [2.0, 1.0, 0.5];
        let mut band0 = vec![[0x8080_8080_u32; 4]; obj_texels];
        let mut band1 = vec![[0x8080_8080_u32; 4]; obj_texels];
        let mut band2 = vec![[0x8080_8080_u32; 4]; obj_texels];
        for i in 0..4 {
            band0[i] = [0x9090_9090, 0xA0A0_A0A0, 0x8080_8080, 0x7070_7070];
            band1[i] = [0x8888_8888, 0x8080_8080, 0x7878_7878, 0x8080_8080];
            band2[i] = [0x8484_8484, 0x8080_8080, 0x7C7C_7C7C, 0x8080_8080];
        }
        obj.sh_bands = vec![band0.clone(), band1.clone(), band2.clone()];

        let pb_pos: Vec<[f32; 3]> = (0..3).map(|i| [200.0 + i as f32, 2.0, 8.0]).collect();
        let phase_b = make_spv1_from_positions(&pb_pos);

        let merged = merge_spv1_layers(&[(&street, 0), (&obj, 1), (&phase_b, 2)], 12);
        const { assert!(MAX_COMPOSED_SPLATS == 4_000_000) };
        assert_eq!(merged.count, 12);
        assert_eq!(merged.layer_flags.len(), 12);
        assert_eq!(merged.sh_degree, 3);
        assert_eq!(merged.sh_bands.len(), 3);
        assert_eq!(merged.sh_scales, [2.0, 1.0, 0.5]);

        let street_indices: Vec<usize> = merged
            .layer_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f == 0).then_some(i))
            .collect();
        let obj_indices: Vec<usize> = merged
            .layer_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f == 1).then_some(i))
            .collect();
        let pb_indices: Vec<usize> = merged
            .layer_flags
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f == 2).then_some(i))
            .collect();

        assert_eq!(street_indices.len(), 5);
        assert_eq!(obj_indices.len(), 4);
        assert_eq!(pb_indices.len(), 3);

        // Street uniformly stride-subsampled: 0, 2, 4, 6, 8.
        for (k, &idx) in street_indices.iter().enumerate() {
            assert_eq!(merged.pos_alpha[idx][0], (k * 2) as f32);
            for band in &merged.sh_bands {
                assert_eq!(band[idx], [0x8080_8080_u32; 4]);
            }
        }
        // Object splats preserved intact including SH bands.
        for (k, &idx) in obj_indices.iter().enumerate() {
            assert_eq!(merged.pos_alpha[idx][0], 100.0 + k as f32);
            assert_eq!(merged.sh_bands[0][idx], band0[k]);
            assert_eq!(merged.sh_bands[1][idx], band1[k]);
            assert_eq!(merged.sh_bands[2][idx], band2[k]);
        }
        // Phase-B splats preserved intact with neutral SH bytes.
        for (k, &idx) in pb_indices.iter().enumerate() {
            assert_eq!(merged.pos_alpha[idx][0], 200.0 + k as f32);
            for band in &merged.sh_bands {
                assert_eq!(band[idx], [0x8080_8080_u32; 4]);
            }
        }
    }

    #[test]
    fn test_merge_spv1_layers_rescales_sh_and_handles_empty() {
        let empty = merge_spv1_layers(&[], 100);
        assert_eq!(empty.count, 0);
        assert!(empty.layer_flags.is_empty());

        let mut a = make_spv1_from_positions(&[[0.0, 0.0, 2.0]]);
        let texels = (SPV1_TEX_WIDTH as usize) * (a.tex_height as usize);
        a.sh_degree = 1;
        a.sh_scales = [1.0, 0.0, 0.0];
        let mut a_b0 = vec![[0x8080_8080_u32; 4]; texels];
        // First byte of band 0 (SH1): +127 -> value +1.0 at scale 1.0 -> +64 offset (+128 = 192 = 0xC0) at scale 2.0.
        a_b0[0][0] = u32::from_le_bytes([255, 1, 128, 128]);
        a.sh_bands = vec![a_b0];

        let mut b = make_spv1_from_positions(&[[1.0, 0.0, 2.0]]);
        b.sh_degree = 1;
        b.sh_scales = [2.0, 0.0, 0.0];
        let mut b_b0 = vec![[0x8080_8080_u32; 4]; texels];
        b_b0[0][0] = u32::from_le_bytes([200, 56, 128, 128]);
        b.sh_bands = vec![b_b0];

        let merged = merge_spv1_layers(&[(&a, 0), (&b, 1)], 10);
        assert_eq!(merged.sh_scales[0], 2.0);
        let rescaled = merged.sh_bands[0][0][0].to_le_bytes();
        // (255 - 128) * 0.5 + 128 = 191.5 -> round_ties_even -> 192
        // (1 - 128) * 0.5 + 128 = 64.5 -> round_ties_even -> 64
        assert_eq!(rescaled, [192, 64, 128, 128]);
        // Layer B keeps exact bytes because old_scale == new_scale.
        assert_eq!(merged.sh_bands[0][1][0].to_le_bytes(), [200, 56, 128, 128]);
    }

    #[test]
    fn test_apply_camera_metadata_clears_default_free_camera() {
        let mut spv = make_spv1_from_positions(&[[0.0, 0.0, 2.0]]);
        spv.default_free_camera = true;

        // Incomplete or invalid camera metadata keeps default_free_camera = true.
        spv.apply_camera_metadata(Some(800), Some(600), Some(f32::NAN), Some(2.0));
        assert!(spv.default_free_camera);
        spv.apply_camera_metadata(Some(0), Some(600), Some(500.0), Some(2.0));
        assert!(spv.default_free_camera);
        spv.apply_camera_metadata(Some(800), Some(600), None, Some(2.0));
        assert!(spv.default_free_camera);

        // Explicit positive width, height, and finite focal clears default_free_camera.
        spv.apply_camera_metadata(Some(800), Some(600), Some(525.0), Some(2.5));
        assert!(!spv.default_free_camera);
        assert_eq!((spv.width, spv.height), (800, 600));
        assert!((spv.focal - 525.0).abs() < 1e-6);
        assert!((spv.center_depth - 2.5).abs() < 1e-6);
    }
}
