//! `Spv1Scene` normalization, screen-space edge weighting, and zero-opacity-doubling
//! pairing for `SplatMorphRenderer`.

use half::f16;

use crate::image_io::CoreError;
use crate::point_cloud::{PairingStrategy, CANONICAL_STAGE_DEPTH_M};
use crate::spv1::{center_depth_metric, pack_geom_entry, Spv1Scene};

pub const DEFAULT_SPLAT_MORPH_BUDGET: usize = 1_500_000;
pub const MAX_SPLAT_MORPH_BUDGET: usize = 2_500_000;
pub const MIN_SPLAT_MORPH_BUDGET: usize = 100_000;

const MIN_LOG_SCALE: f32 = -15.0;
const MAX_LOG_SCALE: f32 = 10.0;
const WORLD_MIN_Z: f32 = 0.25;
const WORLD_ORBIT_SCALE_FACTOR: f32 = 0.75;
const SYNTHETIC_HALF_FOV_DEG: f32 = 22.5;
const EDGE_GRID_SIZE: usize = 256;
const EDGE_LUMA_WEIGHT: f32 = 0.6;
const EDGE_DEPTH_CAP: f32 = 2.0;
const NEUTRAL_SH_WORD: u32 = 0x8080_8080;
const NEUTRAL_SH_WORD4: [u32; 4] = [NEUTRAL_SH_WORD; 4];

const SEED_SALT_A: u32 = 0x243F_6A88;
const SEED_SALT_B: u32 = 0x85A3_08D3;
const SEED_SALT_META: u32 = 0x1319_8A2E;

/// An [`Spv1Scene`] normalized into canonical stage coordinates with per-splat edge weights.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedSpv1 {
    pub scene: Spv1Scene,
    pub edge_weights: Vec<f32>,
    pub normalized_depth_m: f32,
}

/// Destination target for a 3DGS morph animation.
#[derive(Debug, Clone, PartialEq)]
pub enum SplatMorphTarget {
    Scene(NormalizedSpv1),
    SinglePoint {
        position_cv: [f32; 3],
        color_srgb: [f32; 3],
        spread: f32,
    },
}

/// Equalized, paired `SPV1` Gaussian buffers ready for GPU upload by `SplatMorphRenderer`.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedSplatScenes {
    pub count: usize,
    pub width_a: u32,
    pub height_a: u32,
    pub focal_a: f32,
    pub width_b: u32,
    pub height_b: u32,
    pub focal_b: f32,
    pub sh_degree: u8,
    pub sh_scales_a: [f32; 3],
    pub sh_scales_b: [f32; 3],
    pub ewa_filter_a: f32,
    pub ewa_filter_b: f32,
    pub antialiased_a: bool,
    pub antialiased_b: bool,
    pub a_pos_alpha: Vec<[f32; 4]>,
    pub a_geom: Vec<[u32; 4]>,
    pub b_pos_alpha: Vec<[f32; 4]>,
    pub b_geom: Vec<[u32; 4]>,
    /// Per-splat metadata: `[edge_a, edge_b, seed_01, flags]`.
    /// `flags` bit 0 (`1.0`): A slot is a zero-alpha cloned anchor;
    /// `flags` bit 1 (`2.0`): B slot is a zero-alpha cloned anchor.
    pub pair_meta: Vec<[f32; 4]>,
    pub a_sh_bands: Vec<Vec<[u32; 4]>>,
    pub b_sh_bands: Vec<Vec<[u32; 4]>>,
}

#[inline]
fn unpack_half2(word: u32) -> (f32, f32) {
    (
        f16::from_bits((word & 0xFFFF) as u16).to_f32(),
        f16::from_bits((word >> 16) as u16).to_f32(),
    )
}

#[inline]
fn pack_half_bits(val: f32) -> u32 {
    u32::from(f16::from_f32(val).to_bits())
}

#[inline]
fn shift_geom_log_scales(geom: [u32; 4], log_scale_delta: f32) -> [u32; 4] {
    let (ls0, ls1) = unpack_half2(geom[0]);
    let (ls2, _dc_r) = unpack_half2(geom[1]);
    let shift = |ls: f32| {
        if ls.is_finite() {
            (ls + log_scale_delta).clamp(MIN_LOG_SCALE, MAX_LOG_SCALE)
        } else {
            MIN_LOG_SCALE
        }
    };
    let new_ls0 = pack_half_bits(shift(ls0));
    let new_ls1 = pack_half_bits(shift(ls1));
    let new_ls2 = pack_half_bits(shift(ls2));
    [
        new_ls0 | (new_ls1 << 16),
        (geom[1] & 0xFFFF_0000) | new_ls2,
        geom[2],
        geom[3],
    ]
}

#[inline]
fn max_log_scale(geom: [u32; 4]) -> f32 {
    let (ls0, ls1) = unpack_half2(geom[0]);
    let (ls2, _) = unpack_half2(geom[1]);
    let clamp_or_min = |v: f32| {
        if v.is_finite() {
            v.clamp(MIN_LOG_SCALE, MAX_LOG_SCALE)
        } else {
            MIN_LOG_SCALE
        }
    };
    clamp_or_min(ls0)
        .max(clamp_or_min(ls1))
        .max(clamp_or_min(ls2))
}

#[inline]
fn dc_rgb_01(geom: [u32; 4]) -> [f32; 3] {
    let (_, dc_r) = unpack_half2(geom[1]);
    let (dc_g, dc_b) = unpack_half2(geom[2]);
    let clamp01 = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    [clamp01(dc_r), clamp01(dc_g), clamp01(dc_b)]
}

#[inline]
fn rgb_luma_01(rgb: [f32; 3]) -> f32 {
    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
}

#[inline]
fn synthetic_focal(height: u32) -> f32 {
    0.5 * height.max(1) as f32 / SYNTHETIC_HALF_FOV_DEG.to_radians().tan()
}

fn validate_spv1_scene(scene: &Spv1Scene) -> Result<(), CoreError> {
    if scene.count == 0 {
        return Err(CoreError::InvalidInput("SPV1 scene has no splats".into()));
    }
    if scene.pos_alpha.len() < scene.count || scene.geom.len() < scene.count {
        return Err(CoreError::InvalidInput(
            "SPV1 scene buffers shorter than count".into(),
        ));
    }
    if scene.width == 0 || scene.height == 0 {
        return Err(CoreError::InvalidInput(
            "SPV1 scene image dimensions must be non-zero".into(),
        ));
    }
    if scene
        .pos_alpha
        .iter()
        .take(scene.count)
        .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(CoreError::InvalidInput(
            "SPV1 scene contains non-finite coordinates".into(),
        ));
    }
    Ok(())
}

#[inline]
fn project_to_uv(pos: [f32; 3], focal: f32, width: f32, height: f32) -> Option<(f32, f32)> {
    let z = pos[2];
    if !z.is_finite() || z <= 1e-4 {
        return None;
    }
    let u = (pos[0] / z) * (focal / width) + 0.5;
    let v = (pos[1] / z) * (focal / height) + 0.5;
    if u.is_finite() && v.is_finite() {
        Some((u, v))
    } else {
        None
    }
}

/// Compute per-splat screen-space discontinuity weights in `[0.0, 1.0]` on a coarse 256×256 grid.
fn compute_splat_edge_weights(scene: &Spv1Scene) -> Vec<f32> {
    let count = scene.count;
    let w = scene.width.max(1) as f32;
    let h = scene.height.max(1) as f32;
    let focal = if scene.focal.is_finite() && scene.focal > 0.0 {
        scene.focal
    } else {
        synthetic_focal(scene.height)
    };

    let grid_len = EDGE_GRID_SIZE * EDGE_GRID_SIZE;
    let mut sum_z = vec![0.0_f64; grid_len];
    let mut sum_luma = vec![0.0_f64; grid_len];
    let mut cell_count = vec![0_u32; grid_len];

    let max_coord = (EDGE_GRID_SIZE - 1) as f32;
    for i in 0..count {
        let p = scene.pos_alpha[i];
        let alpha = p[3];
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let Some((u, v)) = project_to_uv([p[0], p[1], p[2]], focal, w, h) else {
            continue;
        };
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            continue;
        }
        let gx = (u * max_coord).round() as usize;
        let gy = (v * max_coord).round() as usize;
        let cell = gy * EDGE_GRID_SIZE + gx;
        sum_z[cell] += f64::from(p[2]);
        sum_luma[cell] += f64::from(rgb_luma_01(dc_rgb_01(scene.geom[i])));
        cell_count[cell] += 1;
    }

    let mut mean_z = vec![0.0_f32; grid_len];
    let mut mean_luma = vec![0.0_f32; grid_len];
    for c in 0..grid_len {
        let n = cell_count[c];
        if n > 0 {
            let inv = 1.0 / f64::from(n);
            mean_z[c] = (sum_z[c] * inv) as f32;
            mean_luma[c] = (sum_luma[c] * inv) as f32;
        }
    }

    let mut scores = vec![0.0_f32; count];
    let mut max_score = 0.0_f32;
    let mut has_neighbor_sample = false;

    for i in 0..count {
        let p = scene.pos_alpha[i];
        let alpha = p[3];
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let Some((u, v)) = project_to_uv([p[0], p[1], p[2]], focal, w, h) else {
            continue;
        };
        let gx = (u.clamp(0.0, 1.0) * max_coord).round() as usize;
        let gy = (v.clamp(0.0, 1.0) * max_coord).round() as usize;
        let z = p[2].max(1e-4);
        let luma = rgb_luma_01(dc_rgb_01(scene.geom[i]));

        let mut depth_jump = 0.0_f32;
        let mut luma_grad = 0.0_f32;
        let neighbors = [
            (gx > 0).then(|| (gx - 1, gy)),
            (gx + 1 < EDGE_GRID_SIZE).then(|| (gx + 1, gy)),
            (gy > 0).then(|| (gx, gy - 1)),
            (gy + 1 < EDGE_GRID_SIZE).then(|| (gx, gy + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let nc = ny * EDGE_GRID_SIZE + nx;
            if cell_count[nc] == 0 {
                continue;
            }
            has_neighbor_sample = true;
            let dz = ((z - mean_z[nc]).abs() / z).min(EDGE_DEPTH_CAP);
            let dl = (luma - mean_luma[nc]).abs();
            depth_jump = depth_jump.max(dz);
            luma_grad = luma_grad.max(dl);
        }

        let raw = depth_jump + EDGE_LUMA_WEIGHT * luma_grad;
        if raw.is_finite() {
            scores[i] = raw;
            max_score = max_score.max(raw);
        }
    }

    if !has_neighbor_sample || !max_score.is_finite() || max_score < 1e-6 {
        return vec![0.5_f32; count];
    }

    let inv_max = 1.0 / max_score;
    for s in &mut scores {
        *s = (*s * inv_max).clamp(0.0, 1.0);
    }
    scores
}

/// Normalize an [`Spv1Scene`] to canonical stage depth with perspective-invariant scaling.
///
/// Camera-space scenes (`!default_free_camera`) scale uniformly around the camera origin so
/// projected positions and `exp(log_scale) / z` remain invariant. External world-space scenes
/// (`default_free_camera == true`) are recentered, scaled using `world_framing()`, and placed
/// in `+Z` centered at `[0, 0, CANONICAL_STAGE_DEPTH_M]`.
pub fn normalize_spv1_for_morph(scene: &Spv1Scene) -> Result<NormalizedSpv1, CoreError> {
    validate_spv1_scene(scene)?;
    let count = scene.count;
    let mut out = scene.clone();

    if !out.focal.is_finite() || out.focal <= 0.0 {
        out.focal = synthetic_focal(out.height);
    }

    if scene.default_free_camera {
        let (center, orbit_dist) = scene.world_framing();
        let scale = (CANONICAL_STAGE_DEPTH_M * WORLD_ORBIT_SCALE_FACTOR) / orbit_dist.max(0.05);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(CoreError::InvalidInput(
                "invalid world-space normalization scale for SPV1 scene".into(),
            ));
        }
        let log_scale_delta = scale.ln();
        for i in 0..count {
            let p = scene.pos_alpha[i];
            let x = (p[0] - center[0]) * scale;
            let y = (p[1] - center[1]) * scale;
            let z = ((p[2] - center[2]) * scale + CANONICAL_STAGE_DEPTH_M).max(WORLD_MIN_Z);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(CoreError::InvalidInput(
                    "normalized world-space SPV1 coordinates overflowed".into(),
                ));
            }
            let alpha = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.pos_alpha[i] = [x, y, z, alpha];
            out.geom[i] = shift_geom_log_scales(scene.geom[i], log_scale_delta);
        }
        out.default_free_camera = false;
    } else {
        let median_z = scene.median_depth();
        if !median_z.is_finite() || median_z <= 1e-6 {
            return Err(CoreError::InvalidInput(
                "SPV1 scene median depth must be finite and positive".into(),
            ));
        }
        let scale = CANONICAL_STAGE_DEPTH_M / median_z;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(CoreError::InvalidInput(
                "invalid camera-space normalization scale for SPV1 scene".into(),
            ));
        }
        let log_scale_delta = scale.ln();
        for i in 0..count {
            let p = scene.pos_alpha[i];
            let x = p[0] * scale;
            let y = p[1] * scale;
            let z = p[2] * scale;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(CoreError::InvalidInput(
                    "normalized camera-space SPV1 coordinates overflowed".into(),
                ));
            }
            let alpha = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.pos_alpha[i] = [x, y, z, alpha];
            out.geom[i] = shift_geom_log_scales(scene.geom[i], log_scale_delta);
        }
    }

    let normalized_depth_m = out.median_depth();
    out.center_depth = center_depth_metric(&out.pos_alpha, count, normalized_depth_m);
    let edge_weights = compute_splat_edge_weights(&out);

    Ok(NormalizedSpv1 {
        scene: out,
        edge_weights,
        normalized_depth_m,
    })
}

#[inline]
fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_seed_01(index: u32, salt: u32) -> f32 {
    let h = mix_u32(index ^ salt);
    (h >> 8) as f32 * (1.0 / (1_u32 << 24) as f32)
}

#[inline]
fn part1_by1(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    (x | (x << 1)) & 0x5555_5555
}

fn morton_code_for_splat(scene: &Spv1Scene, idx: usize) -> u32 {
    let p = scene.pos_alpha[idx];
    let z = if p[2].is_finite() && p[2] > 1e-6 {
        p[2]
    } else {
        (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6)
    };
    let focal = if scene.focal.is_finite() && scene.focal > 0.0 {
        scene.focal
    } else {
        synthetic_focal(scene.height)
    };
    let u = ((p[0] / z) * focal / scene.width.max(1) as f32 + 0.5).clamp(0.0, 1.0);
    let v = ((p[1] / z) * focal / scene.height.max(1) as f32 + 0.5).clamp(0.0, 1.0);
    let qx = (u * 65_535.0).round() as u32;
    let qy = (v * 65_535.0).round() as u32;
    part1_by1(qx) | (part1_by1(qy) << 1)
}

#[inline]
fn ordered_f32_bits(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn color_cluster_bucket(rgb: [f32; 3]) -> u8 {
    let [r, g, b] = rgb;
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let sat = if max_c > 1e-6 { delta / max_c } else { 0.0 };
    if sat < 0.15 || delta <= 1e-6 {
        let luma = rgb_luma_01(rgb);
        return if luma < 0.33 {
            0
        } else if luma < 0.66 {
            1
        } else {
            2
        };
    }
    let hue_deg = if (max_c - r).abs() <= 1e-6 {
        60.0 * ((g - b) / delta).rem_euclid(6.0)
    } else if (max_c - g).abs() <= 1e-6 {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    3 + ((hue_deg / 30.0).floor() as u8).min(11)
}

/// Importance-stratified selection keeping up to `budget` splats while preserving
/// both salient hero detail and uniform spatial silhouette density.
fn select_splat_indices(scene: &Spv1Scene, budget: usize) -> Vec<usize> {
    let count = scene.count;
    if count <= budget {
        return (0..count).collect();
    }

    let mut scored: Vec<(f32, usize)> = (0..count)
        .map(|i| {
            let p = scene.pos_alpha[i];
            let alpha = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let z = if p[2].is_finite() && p[2] > 0.05 {
                p[2]
            } else {
                (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(0.05)
            };
            let radius = max_log_scale(scene.geom[i]).exp();
            let score = alpha * (radius / z);
            (if score.is_finite() { score } else { 0.0 }, i)
        })
        .collect();

    let top_k = budget / 2;
    let rem_k = budget - top_k;
    let mut selected = Vec::with_capacity(budget);

    if top_k > 0 {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        selected.extend(scored[..top_k].iter().map(|&(_, idx)| idx));
    }

    if rem_k > 0 {
        let mut rest: Vec<usize> = scored[top_k..].iter().map(|&(_, idx)| idx).collect();
        rest.sort_by_cached_key(|&i| (morton_code_for_splat(scene, i), i));
        let rest_len = rest.len();
        for k in 0..rem_k {
            let pos = ((k as u128 * rest_len as u128) / rem_k as u128) as usize;
            selected.push(rest[pos.min(rest_len - 1)]);
        }
    }

    selected
}

fn order_spv1_indices(
    scene: &Spv1Scene,
    indices: &[usize],
    strategy: PairingStrategy,
    salt: u32,
) -> Vec<usize> {
    let mut ordered = indices.to_vec();
    match strategy {
        PairingStrategy::SpatialGrid => {
            ordered.sort_by_cached_key(|&i| (morton_code_for_splat(scene, i), i));
        }
        PairingStrategy::DepthSorted => {
            let inv_center = 1.0 / scene.center_depth.max(1e-4);
            ordered.sort_by_cached_key(|&i| {
                let z_norm = scene.pos_alpha[i][2] * inv_center;
                (
                    ordered_f32_bits(if z_norm.is_finite() { z_norm } else { 0.0 }),
                    morton_code_for_splat(scene, i),
                    i,
                )
            });
        }
        PairingStrategy::LuminanceSorted => {
            ordered.sort_by_cached_key(|&i| {
                let luma = rgb_luma_01(dc_rgb_01(scene.geom[i]));
                (ordered_f32_bits(luma), morton_code_for_splat(scene, i), i)
            });
        }
        PairingStrategy::ColorCluster => {
            ordered.sort_by_cached_key(|&i| {
                let rgb = dc_rgb_01(scene.geom[i]);
                (
                    color_cluster_bucket(rgb),
                    ordered_f32_bits(rgb_luma_01(rgb)),
                    morton_code_for_splat(scene, i),
                    i,
                )
            });
        }
        PairingStrategy::Random => {
            ordered.sort_by_cached_key(|&i| (mix_u32(i as u32 ^ salt), i));
        }
    }
    ordered
}

struct EqualizedSide {
    pos_alpha: Vec<[f32; 4]>,
    geom: Vec<[u32; 4]>,
    sh_bands: Vec<Vec<[u32; 4]>>,
    edges: Vec<f32>,
    is_anchor: Vec<bool>,
    sh_scales: [f32; 3],
}

fn effective_sh_degree(scene: &Spv1Scene) -> usize {
    (scene.sh_degree as usize).min(scene.sh_bands.len()).min(3)
}

fn sanitized_sh_scales(scene: &Spv1Scene, eff_deg: usize) -> [f32; 3] {
    let mut scales = [0.0_f32; 3];
    for (b, dst) in scales.iter_mut().enumerate().take(eff_deg) {
        let s = scene.sh_scales[b];
        if s.is_finite() && s > 0.0 {
            *dst = s;
        }
    }
    scales
}

/// Expand an ordered slice of `m <= target_n` splats into `target_n` slots without doubling
/// resting opacity: the `m` real splats spread evenly across `0..target_n`, and every
/// intervening slot clones the nearest real anchor's geometry/SH with `pos_alpha[3] = 0.0`.
fn equalize_side(
    scene: &Spv1Scene,
    edge_weights: &[f32],
    ordered: &[usize],
    target_n: usize,
    max_deg: usize,
) -> EqualizedSide {
    let m = ordered.len();
    let eff_deg = effective_sh_degree(scene);
    let sh_scales = sanitized_sh_scales(scene, eff_deg);

    let mut slot_src = vec![ordered[0]; target_n];
    let mut slot_real = vec![false; target_n];
    if m == target_n {
        slot_src.copy_from_slice(ordered);
        slot_real.fill(true);
    } else {
        for (i, &src) in ordered.iter().enumerate() {
            let slot = ((i as u128 * target_n as u128) / m as u128) as usize;
            slot_src[slot] = src;
            slot_real[slot] = true;
        }
        let mut last_real = ordered[0];
        for slot in 0..target_n {
            if slot_real[slot] {
                last_real = slot_src[slot];
            } else {
                slot_src[slot] = last_real;
            }
        }
    }

    let mut pos_alpha = Vec::with_capacity(target_n);
    let mut geom = Vec::with_capacity(target_n);
    let mut edges = Vec::with_capacity(target_n);
    let mut is_anchor = Vec::with_capacity(target_n);
    let mut sh_bands = vec![vec![NEUTRAL_SH_WORD4; target_n]; max_deg];

    for slot in 0..target_n {
        let src = slot_src[slot];
        let real = slot_real[slot];
        let p = scene.pos_alpha[src];
        let alpha = if real && p[3].is_finite() {
            p[3].clamp(0.0, 1.0)
        } else {
            0.0
        };
        pos_alpha.push([p[0], p[1], p[2], alpha]);
        geom.push(scene.geom[src]);
        let ew = edge_weights
            .get(src)
            .copied()
            .filter(|w| w.is_finite())
            .unwrap_or(0.5)
            .clamp(0.0, 1.0);
        edges.push(ew);
        is_anchor.push(!real);

        for (b, dst_band) in sh_bands.iter_mut().enumerate().take(eff_deg) {
            if let Some(&word4) = scene.sh_bands[b].get(src) {
                dst_band[slot] = word4;
            }
        }
    }

    EqualizedSide {
        pos_alpha,
        geom,
        sh_bands,
        edges,
        is_anchor,
        sh_scales,
    }
}

fn single_point_offset(index: u32, spread: f32) -> [f32; 3] {
    if spread <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let u1 = hash_seed_01(index, 0x1319_8A2E);
    let u2 = hash_seed_01(index, 0x0370_7344);
    let u3 = hash_seed_01(index, 0xA409_3822);
    let cos_theta = 2.0 * u1 - 1.0;
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = std::f32::consts::TAU * u2;
    let radius = spread * u3.cbrt();
    [
        radius * sin_theta * phi.cos(),
        radius * sin_theta * phi.sin(),
        radius * cos_theta,
    ]
}

/// Equalize and pair normalized scene `a` against borrowed normalized scene `b` without cloning `b`.
pub fn pair_spv1_scene_ref(
    a: &NormalizedSpv1,
    b: &NormalizedSpv1,
    strategy: PairingStrategy,
    budget: usize,
) -> Result<PairedSplatScenes, CoreError> {
    validate_spv1_scene(&a.scene)?;
    validate_spv1_scene(&b.scene)?;
    let budget = budget.clamp(1, MAX_SPLAT_MORPH_BUDGET);

    let sel_a = select_splat_indices(&a.scene, budget);
    let ord_a = order_spv1_indices(&a.scene, &sel_a, strategy, SEED_SALT_A);
    let sel_b = select_splat_indices(&b.scene, budget);
    let ord_b = order_spv1_indices(&b.scene, &sel_b, strategy, SEED_SALT_B);
    let target_n = ord_a.len().max(ord_b.len()).min(budget);
    let max_deg = effective_sh_degree(&a.scene).max(effective_sh_degree(&b.scene));

    let side_a = equalize_side(&a.scene, &a.edge_weights, &ord_a, target_n, max_deg);
    let side_b = equalize_side(&b.scene, &b.edge_weights, &ord_b, target_n, max_deg);
    let (ewa_filter_a, antialiased_a) = a.scene.effective_ewa_and_aa(None);
    let (ewa_filter_b, antialiased_b) = b.scene.effective_ewa_and_aa(None);

    let mut pair_meta = Vec::with_capacity(target_n);
    for slot in 0..target_n {
        let flags =
            (u8::from(side_a.is_anchor[slot]) | (u8::from(side_b.is_anchor[slot]) << 1)) as f32;
        pair_meta.push([
            side_a.edges[slot],
            side_b.edges[slot],
            hash_seed_01(slot as u32, SEED_SALT_META),
            flags,
        ]);
    }

    Ok(PairedSplatScenes {
        count: target_n,
        width_a: a.scene.width,
        height_a: a.scene.height,
        focal_a: a.scene.focal,
        width_b: b.scene.width,
        height_b: b.scene.height,
        focal_b: b.scene.focal,
        sh_degree: max_deg as u8,
        sh_scales_a: side_a.sh_scales,
        sh_scales_b: side_b.sh_scales,
        ewa_filter_a,
        ewa_filter_b,
        antialiased_a,
        antialiased_b,
        a_pos_alpha: side_a.pos_alpha,
        a_geom: side_a.geom,
        b_pos_alpha: side_b.pos_alpha,
        b_geom: side_b.geom,
        pair_meta,
        a_sh_bands: side_a.sh_bands,
        b_sh_bands: side_b.sh_bands,
    })
}

/// Equalize and pair normalized scene `a` against `target` using `strategy` and `budget`.
///
/// `budget` is clamped to `1..=MAX_SPLAT_MORPH_BUDGET`. When `count_a != count_b`, the shorter
/// side pads missing slots with zero-opacity (`alpha == 0.0`) cloned spatial anchors so resting
/// frames at `t = 0` and `t = 1` exhibit zero opacity doubling.
pub fn pair_spv1_scenes(
    a: &NormalizedSpv1,
    target: &SplatMorphTarget,
    strategy: PairingStrategy,
    budget: usize,
) -> Result<PairedSplatScenes, CoreError> {
    match target {
        SplatMorphTarget::Scene(b) => pair_spv1_scene_ref(a, b, strategy, budget),
        SplatMorphTarget::SinglePoint {
            position_cv,
            color_srgb,
            spread,
        } => {
            validate_spv1_scene(&a.scene)?;
            let budget = budget.clamp(1, MAX_SPLAT_MORPH_BUDGET);
            let sel_a = select_splat_indices(&a.scene, budget);
            let ord_a = order_spv1_indices(&a.scene, &sel_a, strategy, SEED_SALT_A);
            if !position_cv.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidInput(
                    "SinglePoint position_cv must be finite".into(),
                ));
            }
            if !color_srgb.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidInput(
                    "SinglePoint color_srgb must be finite".into(),
                ));
            }
            if !spread.is_finite() || *spread < 0.0 {
                return Err(CoreError::InvalidInput(
                    "SinglePoint spread must be finite and non-negative".into(),
                ));
            }

            let target_n = ord_a.len().min(budget);
            let max_deg = effective_sh_degree(&a.scene);
            let side_a = equalize_side(&a.scene, &a.edge_weights, &ord_a, target_n, max_deg);
            let (ewa_filter_a, antialiased_a) = a.scene.effective_ewa_and_aa(None);

            let clamped_rgb = [
                color_srgb[0].clamp(0.0, 1.0),
                color_srgb[1].clamp(0.0, 1.0),
                color_srgb[2].clamp(0.0, 1.0),
            ];
            let target_geom =
                pack_geom_entry([-5.0, -5.0, -5.0], clamped_rgb, [1.0, 0.0, 0.0, 0.0]);

            let mut b_pos_alpha = Vec::with_capacity(target_n);
            let b_geom = vec![target_geom; target_n];
            let b_sh_bands = vec![vec![NEUTRAL_SH_WORD4; target_n]; max_deg];
            let mut pair_meta = Vec::with_capacity(target_n);

            for slot in 0..target_n {
                let off = single_point_offset(slot as u32, *spread);
                b_pos_alpha.push([
                    position_cv[0] + off[0],
                    position_cv[1] + off[1],
                    position_cv[2] + off[2],
                    side_a.pos_alpha[slot][3],
                ]);
                pair_meta.push([
                    side_a.edges[slot],
                    0.0,
                    hash_seed_01(slot as u32, SEED_SALT_META),
                    0.0,
                ]);
            }

            Ok(PairedSplatScenes {
                count: target_n,
                width_a: a.scene.width,
                height_a: a.scene.height,
                focal_a: a.scene.focal,
                width_b: a.scene.width,
                height_b: a.scene.height,
                focal_b: a.scene.focal,
                sh_degree: max_deg as u8,
                sh_scales_a: side_a.sh_scales,
                sh_scales_b: [0.0; 3],
                ewa_filter_a,
                ewa_filter_b: ewa_filter_a,
                antialiased_a,
                antialiased_b: antialiased_a,
                a_pos_alpha: side_a.pos_alpha,
                a_geom: side_a.geom,
                b_pos_alpha,
                b_geom,
                pair_meta,
                a_sh_bands: side_a.sh_bands,
                b_sh_bands,
            })
        }
    }
}

impl PairedSplatScenes {
    /// Wrap a single unscaled [`Spv1Scene`] in native world coordinates (`A == B`).
    ///
    /// Used by Path 1 Hybrid 3D bookends so `SplatMorphRenderer` renders in exact native
    /// Hybrid coordinates without `CANONICAL_STAGE_DEPTH_M` rescaling.
    pub fn from_native_single(scene: &Spv1Scene, budget: usize) -> Result<Self, CoreError> {
        validate_spv1_scene(scene)?;
        let budget = budget.clamp(1, MAX_SPLAT_MORPH_BUDGET);
        let edge_weights = compute_splat_edge_weights(scene);

        let mut indices = select_splat_indices(scene, budget);
        if scene.count > budget {
            indices.sort_unstable();
        }
        let target_n = indices.len();
        let eff_deg = effective_sh_degree(scene);
        let sh_scales = sanitized_sh_scales(scene, eff_deg);

        let mut pos_alpha = Vec::with_capacity(target_n);
        let mut geom = Vec::with_capacity(target_n);
        let mut pair_meta = Vec::with_capacity(target_n);
        let mut sh_bands = vec![vec![NEUTRAL_SH_WORD4; target_n]; eff_deg];

        for (slot, &src) in indices.iter().enumerate() {
            let p = scene.pos_alpha[src];
            let alpha = if p[3].is_finite() {
                p[3].clamp(0.0, 1.0)
            } else {
                0.0
            };
            pos_alpha.push([p[0], p[1], p[2], alpha]);
            geom.push(scene.geom[src]);
            let ew = edge_weights
                .get(src)
                .copied()
                .filter(|w| w.is_finite())
                .unwrap_or(0.5)
                .clamp(0.0, 1.0);
            pair_meta.push([ew, ew, hash_seed_01(slot as u32, SEED_SALT_META), 0.0]);
            for (b, dst_band) in sh_bands.iter_mut().enumerate().take(eff_deg) {
                if let Some(&word4) = scene.sh_bands[b].get(src) {
                    dst_band[slot] = word4;
                }
            }
        }

        let b_pos_alpha = pos_alpha.clone();
        let b_geom = geom.clone();
        let b_sh_bands = sh_bands.clone();
        let (ewa_filter, antialiased) = scene.effective_ewa_and_aa(None);

        Ok(PairedSplatScenes {
            count: target_n,
            width_a: scene.width,
            height_a: scene.height,
            focal_a: scene.focal,
            width_b: scene.width,
            height_b: scene.height,
            focal_b: scene.focal,
            sh_degree: eff_deg as u8,
            sh_scales_a: sh_scales,
            sh_scales_b: sh_scales,
            ewa_filter_a: ewa_filter,
            ewa_filter_b: ewa_filter,
            antialiased_a: antialiased,
            antialiased_b: antialiased,
            a_pos_alpha: pos_alpha,
            a_geom: geom,
            b_pos_alpha,
            b_geom,
            pair_meta,
            a_sh_bands: sh_bands,
            b_sh_bands,
        })
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;
    use crate::point_cloud::CANONICAL_STAGE_DEPTH_M;
    use crate::spv1::{pack_geom_entry, SPV1_TEX_WIDTH};

    fn unpack_half2(word: u32) -> (f32, f32) {
        (
            f16::from_bits((word & 0xFFFF) as u16).to_f32(),
            f16::from_bits((word >> 16) as u16).to_f32(),
        )
    }

    fn make_scene(
        pos_alpha: Vec<[f32; 4]>,
        log_scales: [f32; 3],
        dc_srgb: [f32; 3],
        default_free_camera: bool,
        focal: f32,
        sh_degree: u8,
    ) -> Spv1Scene {
        let count = pos_alpha.len();
        let tex_height = count.div_ceil(SPV1_TEX_WIDTH as usize).max(1) as u32;
        let texels = (SPV1_TEX_WIDTH as usize) * (tex_height as usize);
        let mut pa = vec![[0.0_f32; 4]; texels];
        let mut geom = vec![[0_u32; 4]; texels];
        for i in 0..count {
            pa[i] = pos_alpha[i];
            let color = [
                (dc_srgb[0] + (i % 7) as f32 * 0.05).clamp(0.0, 1.0),
                (dc_srgb[1] + (i % 5) as f32 * 0.07).clamp(0.0, 1.0),
                (dc_srgb[2] + (i % 3) as f32 * 0.1).clamp(0.0, 1.0),
            ];
            geom[i] = pack_geom_entry(log_scales, color, [1.0, 0.0, 0.0, 0.0]);
        }
        let mut sh_scales = [0.0_f32; 3];
        let mut sh_bands = Vec::new();
        if sh_degree > 0 {
            for (b, scale) in sh_scales.iter_mut().enumerate().take(sh_degree as usize) {
                *scale = 0.25 + b as f32 * 0.1;
                let mut band = vec![[0x8080_8080_u32; 4]; texels];
                for (i, word4) in band.iter_mut().enumerate().take(count) {
                    let v = ((i % 200) as u32).wrapping_add(20) & 0xFF;
                    let w = v | (v << 8) | (v << 16) | (v << 24);
                    *word4 = [w, 0x8080_8080, 0x8080_8080, 0x8080_8080];
                }
                sh_bands.push(band);
            }
        }
        Spv1Scene {
            count,
            predicted: count,
            sh_degree,
            antialiased: true,
            metric: true,
            ewa_filter: 0.15,
            sh_scales,
            tex_width: SPV1_TEX_WIDTH,
            tex_height,
            width: 1280,
            height: 720,
            focal,
            center_depth: 6.0,
            default_free_camera,
            is_lifted: false,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            pos_alpha: pa,
            geom,
            sh_bands,
            layer_flags: Vec::new(),
        }
    }

    #[test]
    fn test_normalize_camera_space_preserves_screen_projection_and_scale() {
        let mut pts = Vec::new();
        for i in 0..101 {
            let frac = i as f32 / 100.0;
            let z = 4.0 + frac * 4.0; // median = 6.0
            let x = (frac - 0.5) * 2.0;
            let y = ((i % 11) as f32 / 10.0 - 0.5) * 1.5;
            pts.push([x, y, z, 0.85]);
        }
        let log_scales = [-3.0, -2.5, -2.0];
        let scene = make_scene(pts, log_scales, [0.4, 0.5, 0.6], false, 800.0, 0);
        let norm = normalize_spv1_for_morph(&scene).expect("normalize camera-space scene");

        assert!(
            (norm.scene.median_depth() - CANONICAL_STAGE_DEPTH_M).abs() < 1e-3,
            "median depth {} != {}",
            norm.scene.median_depth(),
            CANONICAL_STAGE_DEPTH_M
        );
        assert!((norm.normalized_depth_m - CANONICAL_STAGE_DEPTH_M).abs() < 1e-3);
        assert_eq!(norm.edge_weights.len(), scene.count);

        for i in 0..scene.count {
            let old_p = scene.pos_alpha[i];
            let new_p = norm.scene.pos_alpha[i];
            assert!(((new_p[0] / new_p[2]) - (old_p[0] / old_p[2])).abs() < 1e-5);
            assert!(((new_p[1] / new_p[2]) - (old_p[1] / old_p[2])).abs() < 1e-5);

            let (old_ls0, old_ls1) = unpack_half2(scene.geom[i][0]);
            let (old_ls2, _) = unpack_half2(scene.geom[i][1]);
            let (new_ls0, new_ls1) = unpack_half2(norm.scene.geom[i][0]);
            let (new_ls2, _) = unpack_half2(norm.scene.geom[i][1]);
            for (ols, nls) in [(old_ls0, new_ls0), (old_ls1, new_ls1), (old_ls2, new_ls2)] {
                let old_ratio = ols.exp() / old_p[2];
                let new_ratio = nls.exp() / new_p[2];
                assert!(
                    (new_ratio - old_ratio).abs() < 1e-3,
                    "scale/z mismatch: old={old_ratio} new={new_ratio}"
                );
            }
            assert!(norm.edge_weights[i].is_finite());
            assert!((0.0..=1.0).contains(&norm.edge_weights[i]));
        }
    }

    #[test]
    fn test_normalize_world_space_places_all_splats_in_front_of_home_camera() {
        let mut pts = Vec::new();
        for ix in 0..5 {
            for iy in 0..5 {
                for iz in 0..5 {
                    let x = -2.0 + ix as f32;
                    let y = -2.0 + iy as f32;
                    let z = -2.0 + iz as f32;
                    pts.push([x, y, z, 0.9]);
                }
            }
        }
        let scene = make_scene(pts, [-2.5, -2.5, -2.5], [0.2, 0.4, 0.7], true, 0.0, 0);
        let norm = normalize_spv1_for_morph(&scene).expect("normalize world-space scene");

        assert!(!norm.scene.default_free_camera);
        assert!(norm.scene.focal.is_finite() && norm.scene.focal > 0.0);
        for (i, p) in norm
            .scene
            .pos_alpha
            .iter()
            .enumerate()
            .take(norm.scene.count)
        {
            assert!(p[2] > 0.1, "splat {i} has non-front z={}", p[2]);
            assert!(p.iter().all(|v| v.is_finite()));
        }
        let med_z = norm.scene.median_depth();
        assert!(
            (med_z - CANONICAL_STAGE_DEPTH_M).abs() < 0.25,
            "median z={med_z} should be near {CANONICAL_STAGE_DEPTH_M}"
        );
    }

    #[test]
    fn test_pair_spv1_unequal_counts_zero_resting_alpha_doubling() {
        let pts_a: Vec<[f32; 4]> = (0..100)
            .map(|i| {
                let t = i as f32 / 99.0;
                [(t - 0.5) * 1.5, ((i % 10) as f32 - 4.5) * 0.2, 2.5 + t, 0.8]
            })
            .collect();
        let mut pts_b: Vec<[f32; 4]> = (0..498)
            .map(|i| {
                let t = i as f32 / 497.0;
                [
                    (t - 0.5) * 2.0,
                    ((i % 20) as f32 - 9.5) * 0.15,
                    2.0 + t * 2.0,
                    0.7,
                ]
            })
            .collect();
        pts_b.push([0.1, 0.2, 3.0, 0.0]);
        pts_b.push([-0.1, -0.2, 3.0, 0.0]);

        let norm_a = normalize_spv1_for_morph(&make_scene(
            pts_a,
            [-3.0; 3],
            [0.8, 0.3, 0.2],
            false,
            700.0,
            0,
        ))
        .expect("norm a");
        let norm_b = normalize_spv1_for_morph(&make_scene(
            pts_b,
            [-3.0; 3],
            [0.2, 0.5, 0.9],
            false,
            700.0,
            0,
        ))
        .expect("norm b");
        let target = SplatMorphTarget::Scene(norm_b);

        let strategies = [
            PairingStrategy::SpatialGrid,
            PairingStrategy::DepthSorted,
            PairingStrategy::LuminanceSorted,
            PairingStrategy::ColorCluster,
            PairingStrategy::Random,
        ];
        for strategy in strategies {
            let paired = pair_spv1_scenes(&norm_a, &target, strategy, DEFAULT_SPLAT_MORPH_BUDGET)
                .expect("pair unequal scenes");
            assert_eq!(paired.count, 500, "strategy {strategy:?}");
            assert_eq!(paired.a_pos_alpha.len(), 500);
            assert_eq!(paired.b_pos_alpha.len(), 500);
            assert_eq!(paired.pair_meta.len(), 500);

            let nonzero_a = paired.a_pos_alpha.iter().filter(|p| p[3] > 0.0).count();
            let zero_a = paired.a_pos_alpha.iter().filter(|p| p[3] == 0.0).count();
            assert_eq!(nonzero_a, 100, "strategy {strategy:?}: real A splats");
            assert_eq!(zero_a, 400, "strategy {strategy:?}: zero-alpha anchors");

            for i in 0..paired.count {
                assert!(paired.a_pos_alpha[i].iter().all(|v| v.is_finite()));
                assert!(paired.b_pos_alpha[i].iter().all(|v| v.is_finite()));
                assert!(paired.pair_meta[i].iter().all(|v| v.is_finite()));
                assert!((0.0..1.0).contains(&paired.pair_meta[i][2]));
            }
        }
    }

    #[test]
    fn test_pair_spv1_sh_degree_mismatch_zero_pads_higher_bands() {
        let pts_a: Vec<[f32; 4]> = (0..16)
            .map(|i| [(i as f32 - 8.0) * 0.1, 0.0, 3.0, 0.9])
            .collect();
        let pts_b: Vec<[f32; 4]> = (0..24)
            .map(|i| [(i as f32 - 12.0) * 0.1, 0.1, 3.2, 0.8])
            .collect();
        let norm_a =
            normalize_spv1_for_morph(&make_scene(pts_a, [-3.0; 3], [0.5; 3], false, 600.0, 3))
                .expect("norm a sh3");
        let norm_b =
            normalize_spv1_for_morph(&make_scene(pts_b, [-3.0; 3], [0.5; 3], false, 600.0, 0))
                .expect("norm b sh0");

        let paired = pair_spv1_scenes(
            &norm_a,
            &SplatMorphTarget::Scene(norm_b),
            PairingStrategy::SpatialGrid,
            DEFAULT_SPLAT_MORPH_BUDGET,
        )
        .expect("pair sh mismatch");

        assert_eq!(paired.sh_degree, 3);
        assert_eq!(paired.a_sh_bands.len(), 3);
        assert_eq!(paired.b_sh_bands.len(), 3);
        for band in &paired.b_sh_bands {
            assert_eq!(band.len(), paired.count);
            for word4 in band {
                assert_eq!(*word4, [0x8080_8080; 4]);
            }
        }
        assert_eq!(paired.sh_scales_b, [0.0; 3]);
    }

    #[test]
    fn test_pair_spv1_downsampling_respects_budget_and_native_single_preserves_world_coords() {
        let pts: Vec<[f32; 4]> = (0..120)
            .map(|i| {
                let x = (i as f32 - 60.0) * 0.1;
                let y = ((i % 12) as f32 - 6.0) * 0.15;
                let z = 5.0 + (i % 5) as f32;
                [x, y, z, 0.8]
            })
            .collect();
        let scene = make_scene(pts.clone(), [-2.5; 3], [0.3, 0.6, 0.8], false, 720.0, 1);

        let norm = normalize_spv1_for_morph(&scene).expect("norm");
        let target = SplatMorphTarget::SinglePoint {
            position_cv: [1.0, -2.0, 4.0],
            color_srgb: [0.9, 0.8, 0.2],
            spread: 0.0,
        };
        let paired = pair_spv1_scenes(&norm, &target, PairingStrategy::SpatialGrid, 50)
            .expect("downsample single point");
        assert_eq!(paired.count, 50);
        for p in &paired.b_pos_alpha {
            assert!((p[0] - 1.0).abs() < 1e-6);
            assert!((p[1] + 2.0).abs() < 1e-6);
            assert!((p[2] - 4.0).abs() < 1e-6);
        }

        let native = PairedSplatScenes::from_native_single(&scene, DEFAULT_SPLAT_MORPH_BUDGET)
            .expect("from_native_single");
        assert_eq!(native.count, scene.count);
        assert_eq!(native.a_pos_alpha, native.b_pos_alpha);
        assert_eq!(native.a_geom, native.b_geom);
        assert_eq!(native.a_sh_bands, native.b_sh_bands);
        for i in 0..scene.count {
            assert!((native.a_pos_alpha[i][0] - pts[i][0]).abs() < 1e-6);
            assert!((native.a_pos_alpha[i][1] - pts[i][1]).abs() < 1e-6);
            assert!((native.a_pos_alpha[i][2] - pts[i][2]).abs() < 1e-6);
        }

        let native_capped = PairedSplatScenes::from_native_single(&scene, 40).expect("capped");
        assert_eq!(native_capped.count, 40);
    }

    #[test]
    fn test_lifted_scene_uses_effective_ewa_and_aa_across_pairing_paths() {
        let pts = vec![[0.0, 0.0, 3.0, 0.9], [0.2, -0.1, 3.5, 0.85]];
        let mut lifted = make_scene(pts.clone(), [-2.5; 3], [0.5, 0.5, 0.5], false, 720.0, 0);
        lifted.is_lifted = true;
        lifted.ewa_filter = 0.3;
        lifted.antialiased = true;

        let mut regular = make_scene(pts, [-2.5; 3], [0.5, 0.5, 0.5], false, 720.0, 0);
        regular.is_lifted = false;
        regular.ewa_filter = 0.3;
        regular.antialiased = true;

        let norm_lifted = normalize_spv1_for_morph(&lifted).expect("norm lifted");
        let norm_regular = normalize_spv1_for_morph(&regular).expect("norm regular");

        let paired = pair_spv1_scene_ref(
            &norm_lifted,
            &norm_regular,
            PairingStrategy::SpatialGrid,
            100,
        )
        .expect("pair lifted ref");
        assert!(paired.ewa_filter_a <= 0.1);
        assert!(!paired.antialiased_a);
        assert!((paired.ewa_filter_b - 0.3).abs() < 1e-6);
        assert!(paired.antialiased_b);

        let single = pair_spv1_scenes(
            &norm_lifted,
            &SplatMorphTarget::SinglePoint {
                position_cv: [0.0, 0.0, 3.0],
                color_srgb: [1.0, 1.0, 1.0],
                spread: 0.0,
            },
            PairingStrategy::SpatialGrid,
            100,
        )
        .expect("pair lifted single point");
        assert!(single.ewa_filter_a <= 0.1);
        assert!(!single.antialiased_a);
        assert_eq!(single.ewa_filter_b, single.ewa_filter_a);
        assert!(!single.antialiased_b);

        let native = PairedSplatScenes::from_native_single(&lifted, 100).expect("native lifted");
        assert!(native.ewa_filter_a <= 0.1);
        assert!(!native.antialiased_a);
        assert_eq!(native.ewa_filter_b, native.ewa_filter_a);
        assert!(!native.antialiased_b);
    }
}
