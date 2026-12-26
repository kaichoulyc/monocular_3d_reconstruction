//! Compact `MGP1` point-cloud binary codec, content-hashed disk cache,
//! perspective-invariant depth normalization, and swappable point pairing.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::image_io::{CoreError, RgbImage};

pub const MGP1_MAGIC: [u8; 4] = *b"MGP1";
pub const MGP1_VERSION: u32 = 1;
pub const MGP1_HEADER_BYTES: usize = 64;
pub const MGP1_POINT_STRIDE: usize = 20;
pub const CANONICAL_STAGE_DEPTH_M: f32 = 3.0;

const MAX_PAIRED_POINTS: usize = 1_000_000;
const SEED_SALT_A: u32 = 0x243F_6A88;
const SEED_SALT_B: u32 = 0x85A3_08D3;
const DEPTH_EDGE_SCALE: f32 = 0.35;
const LUMA_EDGE_SCALE: f32 = 0.25;
const LUMA_EDGE_WEIGHT: f32 = 0.6;
const CACHE_MODEL_PRECEDENCE: [u32; 2] = [3, 2];

/// Single point entry stored in an `MGP1` binary cloud (OpenCV camera space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCloudPoint {
    pub pos: [f32; 3],
    pub rgb: [u8; 3],
    pub edge_weight: u8,
    pub normal: [i8; 3],
}

/// In-memory representation of a decoded `MGP1` point cloud.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCloudData {
    pub width: u32,
    pub height: u32,
    pub focal_px: f32,
    pub center_depth_m: f32,
    pub model_tag: u32,
    pub flags: u32,
    pub points: Vec<PointCloudPoint>,
}

/// Strategy used to order points before pairing cloud A to a target cloud.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PairingStrategy {
    #[default]
    SpatialGrid,
    DepthSorted,
    LuminanceSorted,
    ColorCluster,
    Random,
}

/// Destination target for a point-cloud morph animation.
#[derive(Debug, Clone, PartialEq)]
pub enum MorphTarget {
    Cloud(PointCloudData),
    SinglePoint {
        position_cv: [f32; 3],
        color_srgb: [f32; 3],
        spread: f32,
    },
}

/// Unpacked GPU vertex representation split across two 16-byte storage buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuPointVertex {
    pub pos_edge: [f32; 4],
    pub col_seed: [f32; 4],
}

/// Equalized, paired point-cloud buffers ready for split 16-byte GPU upload.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedPointClouds {
    pub count: usize,
    pub width_a: u32,
    pub height_a: u32,
    pub focal_a: f32,
    pub width_b: u32,
    pub height_b: u32,
    pub focal_b: f32,
    pub a_pos_edge: Vec<[f32; 4]>,
    pub a_col_seed: Vec<[f32; 4]>,
    pub b_pos_edge: Vec<[f32; 4]>,
    pub b_col_seed: Vec<[f32; 4]>,
}

fn validate_cloud(cloud: &PointCloudData) -> Result<(), CoreError> {
    if cloud.points.is_empty() {
        return Err(CoreError::InvalidInput("point cloud has no points".into()));
    }
    if cloud.points.len() > u32::MAX as usize {
        return Err(CoreError::InvalidInput(
            "point cloud exceeds u32 point count".into(),
        ));
    }
    if cloud.width == 0 || cloud.height == 0 {
        return Err(CoreError::InvalidInput(
            "point cloud image dimensions must be non-zero".into(),
        ));
    }
    if !cloud.focal_px.is_finite() || cloud.focal_px <= 0.0 {
        return Err(CoreError::InvalidInput(
            "point cloud focal_px must be finite and positive".into(),
        ));
    }
    if !cloud.center_depth_m.is_finite() || cloud.center_depth_m <= 0.0 {
        return Err(CoreError::InvalidInput(
            "point cloud center_depth_m must be finite and positive".into(),
        ));
    }
    if cloud
        .points
        .iter()
        .any(|p| !p.pos[0].is_finite() || !p.pos[1].is_finite() || !p.pos[2].is_finite())
    {
        return Err(CoreError::InvalidInput(
            "point cloud contains non-finite coordinates".into(),
        ));
    }
    Ok(())
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn is_valid_cache_hash(hash16: &str) -> bool {
    !hash16.is_empty() && hash16.bytes().all(|b| b.is_ascii_hexdigit())
}

fn mgp1_cache_filename(hash16: &str, model_tag: u32, max_edge: u32) -> String {
    format!("{hash16}_m{model_tag}_e{max_edge}.mgp1")
}

/// Serialize a [`PointCloudData`] into exact little-endian `MGP1` bytes.
pub fn serialize_mgp1_bytes(cloud: &PointCloudData) -> Result<Vec<u8>, CoreError> {
    validate_cloud(cloud)?;
    let count = cloud.points.len();
    let total = MGP1_HEADER_BYTES
        .checked_add(
            count
                .checked_mul(MGP1_POINT_STRIDE)
                .ok_or_else(|| CoreError::InvalidInput("MGP1 payload size overflow".into()))?,
        )
        .ok_or_else(|| CoreError::InvalidInput("MGP1 buffer size overflow".into()))?;
    let mut out = Vec::with_capacity(total);

    out.extend_from_slice(&MGP1_MAGIC);
    out.extend_from_slice(&MGP1_VERSION.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&cloud.width.to_le_bytes());
    out.extend_from_slice(&cloud.height.to_le_bytes());
    out.extend_from_slice(&cloud.focal_px.to_le_bytes());
    out.extend_from_slice(&cloud.center_depth_m.to_le_bytes());
    out.extend_from_slice(&cloud.model_tag.to_le_bytes());
    out.extend_from_slice(&cloud.flags.to_le_bytes());
    out.resize(MGP1_HEADER_BYTES, 0);

    for p in &cloud.points {
        out.extend_from_slice(&p.pos[0].to_le_bytes());
        out.extend_from_slice(&p.pos[1].to_le_bytes());
        out.extend_from_slice(&p.pos[2].to_le_bytes());
        out.extend_from_slice(&p.rgb);
        out.push(p.edge_weight);
        out.extend_from_slice(&[p.normal[0] as u8, p.normal[1] as u8, p.normal[2] as u8]);
        out.push(0);
    }
    Ok(out)
}

/// Parse and strictly validate an `MGP1` binary buffer.
pub fn parse_mgp1_bytes(bytes: &[u8]) -> Result<PointCloudData, CoreError> {
    if bytes.len() < MGP1_HEADER_BYTES {
        return Err(CoreError::InvalidInput("MGP1 header truncated".into()));
    }
    if bytes[0..4] != MGP1_MAGIC {
        return Err(CoreError::InvalidInput("invalid MGP1 magic bytes".into()));
    }
    let version = read_u32_le(bytes, 4);
    if version != MGP1_VERSION {
        return Err(CoreError::InvalidInput(format!(
            "unsupported MGP1 version {version}"
        )));
    }
    let count = read_u32_le(bytes, 8) as usize;
    let width = read_u32_le(bytes, 12);
    let height = read_u32_le(bytes, 16);
    let focal_px = read_f32_le(bytes, 20);
    let center_depth_m = read_f32_le(bytes, 24);
    let model_tag = read_u32_le(bytes, 28);
    let flags = read_u32_le(bytes, 32);

    if count == 0 || width == 0 || height == 0 {
        return Err(CoreError::InvalidInput("invalid MGP1 header fields".into()));
    }
    if !focal_px.is_finite() || focal_px <= 0.0 {
        return Err(CoreError::InvalidInput(
            "invalid MGP1 focal_px header field".into(),
        ));
    }
    if !center_depth_m.is_finite() || center_depth_m <= 0.0 {
        return Err(CoreError::InvalidInput(
            "invalid MGP1 center_depth_m header field".into(),
        ));
    }

    let expected_len = MGP1_HEADER_BYTES
        .checked_add(
            count
                .checked_mul(MGP1_POINT_STRIDE)
                .ok_or_else(|| CoreError::InvalidInput("MGP1 payload size overflow".into()))?,
        )
        .ok_or_else(|| CoreError::InvalidInput("MGP1 buffer size overflow".into()))?;
    if bytes.len() != expected_len {
        return Err(CoreError::InvalidInput(format!(
            "MGP1 size mismatch: expected {expected_len} bytes, got {}",
            bytes.len()
        )));
    }

    let mut points = Vec::with_capacity(count);
    let mut off = MGP1_HEADER_BYTES;
    for _ in 0..count {
        let x = read_f32_le(bytes, off);
        let y = read_f32_le(bytes, off + 4);
        let z = read_f32_le(bytes, off + 8);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(CoreError::InvalidInput(
                "MGP1 payload contains non-finite coordinate".into(),
            ));
        }
        points.push(PointCloudPoint {
            pos: [x, y, z],
            rgb: [bytes[off + 12], bytes[off + 13], bytes[off + 14]],
            edge_weight: bytes[off + 15],
            normal: [
                bytes[off + 16] as i8,
                bytes[off + 17] as i8,
                bytes[off + 18] as i8,
            ],
        });
        off += MGP1_POINT_STRIDE;
    }

    Ok(PointCloudData {
        width,
        height,
        focal_px,
        center_depth_m,
        model_tag,
        flags,
        points,
    })
}

fn valid_depth(depth: &[f32], idx: usize) -> Option<f32> {
    let z = depth[idx];
    (z.is_finite() && z > 0.0).then_some(z)
}

fn axis_log_depth_diff(center: f32, prev: Option<f32>, next: Option<f32>) -> (f32, bool) {
    match (prev, next) {
        (Some(a), Some(b)) => ((b.ln() - a.ln()).abs(), false),
        (Some(a), None) => ((center.ln() - a.ln()).abs(), true),
        (None, Some(b)) => ((b.ln() - center.ln()).abs(), true),
        (None, None) => (0.0, true),
    }
}

fn pixel_luma_01(rgb: &RgbImage, idx: usize) -> f32 {
    let base = idx * 3;
    let r = f32::from(rgb.data[base]);
    let g = f32::from(rgb.data[base + 1]);
    let b = f32::from(rgb.data[base + 2]);
    (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
}

/// Compute per-pixel silhouette/discontinuity weights (`0..=255`) from depth and RGB.
pub fn compute_edge_weight_from_depth_rgb(depth: &[f32], rgb: &RgbImage) -> Vec<u8> {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    let Some(pixels) = w.checked_mul(h) else {
        return Vec::new();
    };
    if pixels == 0 || depth.len() != pixels || rgb.data.len() != pixels.saturating_mul(3) {
        return vec![0; pixels];
    }

    let mut out = vec![0_u8; pixels];
    for y in 0..h {
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            let Some(center_z) = valid_depth(depth, idx) else {
                continue;
            };
            let x_l = x.saturating_sub(1);
            let x_r = (x + 1).min(w - 1);

            let (gx_z, inv_x) = axis_log_depth_diff(
                center_z,
                valid_depth(depth, y * w + x_l),
                valid_depth(depth, y * w + x_r),
            );
            let (gy_z, inv_y) = axis_log_depth_diff(
                center_z,
                valid_depth(depth, y_up * w + x),
                valid_depth(depth, y_dn * w + x),
            );
            let depth_edge = if inv_x || inv_y {
                1.0
            } else {
                (gx_z.hypot(gy_z) / DEPTH_EDGE_SCALE).clamp(0.0, 1.0)
            };

            let gx_l = pixel_luma_01(rgb, y * w + x_r) - pixel_luma_01(rgb, y * w + x_l);
            let gy_l = pixel_luma_01(rgb, y_dn * w + x) - pixel_luma_01(rgb, y_up * w + x);
            let luma_edge = (gx_l.hypot(gy_l) / LUMA_EDGE_SCALE).clamp(0.0, 1.0);

            let combined = depth_edge.max(luma_edge * LUMA_EDGE_WEIGHT).clamp(0.0, 1.0);
            out[idx] = (combined * 255.0).round() as u8;
        }
    }
    out
}

/// Return the 16-character lowercase hex SHA-256 prefix for raw image bytes.
pub fn point_cloud_cache_hash(image_bytes: &[u8]) -> String {
    let digest = Sha256::digest(image_bytes);
    hex::encode(&digest[..8])
}

/// Look up a cached `MGP1` cloud, preferring `m3` (MoGe-3) over `m2` (MoGe-2).
///
/// Corrupt, truncated, or non-finite cache entries are skipped cleanly so callers
/// can fall back to `m2` or transparently re-extract the cloud.
pub fn lookup_cached_mgp1(cache_dir: &Path, hash16: &str, max_edge: u32) -> Option<PointCloudData> {
    if !is_valid_cache_hash(hash16) {
        return None;
    }
    for model_tag in CACHE_MODEL_PRECEDENCE {
        let path = cache_dir.join(mgp1_cache_filename(hash16, model_tag, max_edge));
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if let Ok(cloud) = parse_mgp1_bytes(&bytes) {
            return Some(cloud);
        }
    }
    None
}

/// Atomically serialize and write a cached `MGP1` cloud under `cache_dir`.
pub fn write_mgp1_atomic(
    cache_dir: &Path,
    hash16: &str,
    max_edge: u32,
    cloud: &PointCloudData,
) -> Result<PathBuf, CoreError> {
    if !is_valid_cache_hash(hash16) {
        return Err(CoreError::InvalidInput(
            "invalid point-cloud cache hash".into(),
        ));
    }
    let bytes = serialize_mgp1_bytes(cloud)?;
    fs::create_dir_all(cache_dir)?;

    let out_path = cache_dir.join(mgp1_cache_filename(hash16, cloud.model_tag, max_edge));
    let tmp_path = cache_dir.join(format!(
        "{hash16}_m{}_e{max_edge}.{}.mgp1.tmp",
        cloud.model_tag,
        uuid::Uuid::new_v4()
    ));

    let write_res = (|| -> Result<(), std::io::Error> {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        w.write_all(&bytes)?;
        w.flush()?;
        w.into_inner()?.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CoreError::Io(err));
    }
    if let Err(err) = fs::rename(&tmp_path, &out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CoreError::Io(err));
    }
    Ok(out_path)
}

/// Uniformly scale a cloud around `(0, 0, 0)` so `center_depth_m == 3.0`.
///
/// Pinhole projections `(x / z) * f` remain invariant under uniform scaling about
/// the camera origin. Rejects empty clouds, non-positive/non-finite `center_depth_m`,
/// or non-positive point depths instead of dividing by zero.
pub fn normalize_point_cloud(cloud: &PointCloudData) -> Result<PointCloudData, CoreError> {
    validate_cloud(cloud)?;
    let scale = CANONICAL_STAGE_DEPTH_M / cloud.center_depth_m;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoreError::InvalidInput(
            "invalid normalization scale for point cloud".into(),
        ));
    }

    let mut points = Vec::with_capacity(cloud.points.len());
    for p in &cloud.points {
        if p.pos[2] <= 0.0 {
            return Err(CoreError::InvalidInput(
                "point cloud contains non-positive depth".into(),
            ));
        }
        let pos = [p.pos[0] * scale, p.pos[1] * scale, p.pos[2] * scale];
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return Err(CoreError::InvalidInput(
                "normalized point coordinates overflowed".into(),
            ));
        }
        points.push(PointCloudPoint {
            pos,
            rgb: p.rgb,
            edge_weight: p.edge_weight,
            normal: p.normal,
        });
    }

    Ok(PointCloudData {
        width: cloud.width,
        height: cloud.height,
        focal_px: cloud.focal_px,
        center_depth_m: CANONICAL_STAGE_DEPTH_M,
        model_tag: cloud.model_tag,
        flags: cloud.flags,
        points,
    })
}

fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

fn hash_seed_01(index: u32, salt: u32) -> f32 {
    let h = mix_u32(index ^ salt);
    (h >> 8) as f32 * (1.0 / (1_u32 << 24) as f32)
}

fn part1_by1(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    (x | (x << 1)) & 0x5555_5555
}

fn morton_code_for_point(p: &PointCloudPoint, cloud: &PointCloudData) -> u32 {
    let z = p.pos[2].max(1e-6);
    let u = ((p.pos[0] / z) * cloud.focal_px / cloud.width as f32 + 0.5).clamp(0.0, 1.0);
    let v = ((p.pos[1] / z) * cloud.focal_px / cloud.height as f32 + 0.5).clamp(0.0, 1.0);
    let qx = (u * 65_535.0).round() as u32;
    let qy = (v * 65_535.0).round() as u32;
    part1_by1(qx) | (part1_by1(qy) << 1)
}

fn rgb_luma_01(rgb: [u8; 3]) -> f32 {
    (0.299 * f32::from(rgb[0]) + 0.587 * f32::from(rgb[1]) + 0.114 * f32::from(rgb[2])) / 255.0
}

fn color_cluster_bucket(rgb: [u8; 3]) -> u8 {
    let r = f32::from(rgb[0]) / 255.0;
    let g = f32::from(rgb[1]) / 255.0;
    let b = f32::from(rgb[2]) / 255.0;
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

type SplitCloudBuffers = (Vec<[f32; 4]>, Vec<[f32; 4]>);

fn ordered_f32_bits(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn order_cloud_indices(cloud: &PointCloudData, strategy: PairingStrategy, salt: u32) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..cloud.points.len()).collect();
    match strategy {
        PairingStrategy::SpatialGrid => {
            indices.sort_by_cached_key(|&i| (morton_code_for_point(&cloud.points[i], cloud), i));
        }
        PairingStrategy::DepthSorted => {
            indices.sort_by_cached_key(|&i| {
                let p = &cloud.points[i];
                let z_norm = p.pos[2] / cloud.center_depth_m;
                (ordered_f32_bits(z_norm), morton_code_for_point(p, cloud), i)
            });
        }
        PairingStrategy::LuminanceSorted => {
            indices.sort_by_cached_key(|&i| {
                let p = &cloud.points[i];
                (
                    ordered_f32_bits(rgb_luma_01(p.rgb)),
                    morton_code_for_point(p, cloud),
                    i,
                )
            });
        }
        PairingStrategy::ColorCluster => {
            indices.sort_by_cached_key(|&i| {
                let p = &cloud.points[i];
                (
                    color_cluster_bucket(p.rgb),
                    ordered_f32_bits(rgb_luma_01(p.rgb)),
                    morton_code_for_point(p, cloud),
                    i,
                )
            });
        }
        PairingStrategy::Random => {
            indices.sort_by_cached_key(|&i| (mix_u32(i as u32 ^ salt), i));
        }
    }
    indices
}

fn resample_ordered_cloud(
    cloud: &PointCloudData,
    order: &[usize],
    count: usize,
    salt: u32,
) -> SplitCloudBuffers {
    let len = order.len();
    let mut pos_edge = Vec::with_capacity(count);
    let mut col_seed = Vec::with_capacity(count);
    for out_idx in 0..count {
        let src_idx = if len == count {
            order[out_idx]
        } else {
            let pos = ((out_idx as f64 + 0.5) * (len as f64) / (count as f64)).floor() as usize;
            order[pos.min(len - 1)]
        };
        let p = &cloud.points[src_idx];
        pos_edge.push([
            p.pos[0],
            p.pos[1],
            p.pos[2],
            f32::from(p.edge_weight) / 255.0,
        ]);
        col_seed.push([
            f32::from(p.rgb[0]) / 255.0,
            f32::from(p.rgb[1]) / 255.0,
            f32::from(p.rgb[2]) / 255.0,
            hash_seed_01(out_idx as u32, salt),
        ]);
    }
    (pos_edge, col_seed)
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

fn build_single_point_target(
    position_cv: [f32; 3],
    color_srgb: [f32; 3],
    spread: f32,
    count: usize,
) -> Result<SplitCloudBuffers, CoreError> {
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
    if !spread.is_finite() || spread < 0.0 {
        return Err(CoreError::InvalidInput(
            "SinglePoint spread must be finite and non-negative".into(),
        ));
    }
    let c = [
        color_srgb[0].clamp(0.0, 1.0),
        color_srgb[1].clamp(0.0, 1.0),
        color_srgb[2].clamp(0.0, 1.0),
    ];
    let mut pos_edge = Vec::with_capacity(count);
    let mut col_seed = Vec::with_capacity(count);
    for out_idx in 0..count {
        let off = single_point_offset(out_idx as u32, spread);
        pos_edge.push([
            position_cv[0] + off[0],
            position_cv[1] + off[1],
            position_cv[2] + off[2],
            0.0,
        ]);
        col_seed.push([c[0], c[1], c[2], hash_seed_01(out_idx as u32, SEED_SALT_B)]);
    }
    Ok((pos_edge, col_seed))
}

/// Equalize and pair cloud `a` against `target` using `strategy` and `target_count`.
///
/// `target_count` is clamped to `1..=1_000_000`. Each output slot receives a
/// deterministic `seed_01` in `[0.0, 1.0)` so duplicated points animate uniquely.
pub fn pair_point_clouds(
    a: &PointCloudData,
    target: &MorphTarget,
    strategy: PairingStrategy,
    target_count: usize,
) -> Result<PairedPointClouds, CoreError> {
    validate_cloud(a)?;
    let count = target_count.clamp(1, MAX_PAIRED_POINTS);
    let order_a = order_cloud_indices(a, strategy, SEED_SALT_A);
    let (a_pos_edge, a_col_seed) = resample_ordered_cloud(a, &order_a, count, SEED_SALT_A);

    let (width_b, height_b, focal_b, b_pos_edge, b_col_seed) = match target {
        MorphTarget::Cloud(b) => {
            validate_cloud(b)?;
            let order_b = order_cloud_indices(b, strategy, SEED_SALT_B);
            let (pos_b, col_b) = resample_ordered_cloud(b, &order_b, count, SEED_SALT_B);
            (b.width, b.height, b.focal_px, pos_b, col_b)
        }
        MorphTarget::SinglePoint {
            position_cv,
            color_srgb,
            spread,
        } => {
            let (pos_b, col_b) =
                build_single_point_target(*position_cv, *color_srgb, *spread, count)?;
            (a.width, a.height, a.focal_px, pos_b, col_b)
        }
    };

    Ok(PairedPointClouds {
        count,
        width_a: a.width,
        height_a: a.height,
        focal_a: a.focal_px,
        width_b,
        height_b,
        focal_b,
        a_pos_edge,
        a_col_seed,
        b_pos_edge,
        b_col_seed,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn sample_cloud(model_tag: u32, center_depth_m: f32) -> PointCloudData {
        PointCloudData {
            width: 640,
            height: 480,
            focal_px: 520.0,
            center_depth_m,
            model_tag,
            flags: 0,
            points: vec![
                PointCloudPoint {
                    pos: [0.1, -0.2, center_depth_m * 0.8],
                    rgb: [255, 128, 0],
                    edge_weight: 0,
                    normal: [0, 0, -127],
                },
                PointCloudPoint {
                    pos: [0.5, 0.3, center_depth_m * 1.2],
                    rgb: [10, 20, 30],
                    edge_weight: 255,
                    normal: [127, 0, 0],
                },
                PointCloudPoint {
                    pos: [-0.4, 0.25, center_depth_m],
                    rgb: [40, 200, 110],
                    edge_weight: 128,
                    normal: [-64, 64, -90],
                },
            ],
        }
    }

    fn temp_cache_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "splat_core_mgp1_test_{label}_{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).expect("create temp cache dir");
        dir
    }

    #[test]
    fn test_mgp1_round_trip_exact_header_and_points() {
        let cloud = sample_cloud(3, 3.25);
        let bytes = serialize_mgp1_bytes(&cloud).expect("serialize MGP1");
        assert_eq!(
            bytes.len(),
            MGP1_HEADER_BYTES + cloud.points.len() * MGP1_POINT_STRIDE
        );
        assert_eq!(&bytes[0..4], &MGP1_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            MGP1_VERSION
        );
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            cloud.points.len()
        );
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 640);
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 480);
        assert!((f32::from_le_bytes(bytes[20..24].try_into().unwrap()) - 520.0).abs() < 1e-6);
        assert!((f32::from_le_bytes(bytes[24..28].try_into().unwrap()) - 3.25).abs() < 1e-6);
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 0);
        assert!(bytes[36..64].iter().all(|&b| b == 0));

        let decoded = parse_mgp1_bytes(&bytes).expect("parse MGP1");
        assert_eq!(decoded, cloud);
    }

    #[test]
    fn test_mgp1_rejects_corrupt_truncated_or_nan_payload() {
        let cloud = sample_cloud(3, 3.0);
        let valid = serialize_mgp1_bytes(&cloud).expect("serialize valid");

        // Corrupt magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(parse_mgp1_bytes(&bad_magic).is_err());

        // Unsupported version.
        let mut bad_ver = valid.clone();
        bad_ver[4..8].copy_from_slice(&2_u32.to_le_bytes());
        assert!(parse_mgp1_bytes(&bad_ver).is_err());

        // Truncated header and truncated payload.
        assert!(parse_mgp1_bytes(&valid[..32]).is_err());
        assert!(parse_mgp1_bytes(&valid[..valid.len() - 1]).is_err());

        // Trailing extra byte.
        let mut extra = valid.clone();
        extra.push(0);
        assert!(parse_mgp1_bytes(&extra).is_err());

        // NaN coordinate in point payload.
        let mut nan_pos = valid.clone();
        nan_pos[MGP1_HEADER_BYTES..MGP1_HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_mgp1_bytes(&nan_pos).is_err());

        // Infinite coordinate in point payload.
        let mut inf_pos = valid;
        inf_pos[MGP1_HEADER_BYTES + 8..MGP1_HEADER_BYTES + 12]
            .copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(parse_mgp1_bytes(&inf_pos).is_err());
    }

    #[test]
    fn test_normalize_rejects_empty_or_non_positive_center_depth() {
        let mut empty = sample_cloud(3, 3.0);
        empty.points.clear();
        assert!(normalize_point_cloud(&empty).is_err());

        let zero_depth = sample_cloud(3, 0.0);
        assert!(normalize_point_cloud(&zero_depth).is_err());

        let neg_depth = sample_cloud(3, -5.0);
        assert!(normalize_point_cloud(&neg_depth).is_err());

        let nan_depth = sample_cloud(3, f32::NAN);
        assert!(normalize_point_cloud(&nan_depth).is_err());
    }

    #[test]
    fn test_normalize_preserves_home_pinhole_projection_exact() {
        let raw = sample_cloud(3, 25.0);
        let norm = normalize_point_cloud(&raw).expect("normalize cloud");
        assert!((norm.center_depth_m - CANONICAL_STAGE_DEPTH_M).abs() < 1e-6);
        assert_eq!(norm.points.len(), raw.points.len());

        for (p_raw, p_norm) in raw.points.iter().zip(norm.points.iter()) {
            let ux_raw = (p_raw.pos[0] / p_raw.pos[2]) * raw.focal_px;
            let uy_raw = (p_raw.pos[1] / p_raw.pos[2]) * raw.focal_px;
            let ux_norm = (p_norm.pos[0] / p_norm.pos[2]) * norm.focal_px;
            let uy_norm = (p_norm.pos[1] / p_norm.pos[2]) * norm.focal_px;
            assert!((ux_raw - ux_norm).abs() < 1e-5);
            assert!((uy_raw - uy_norm).abs() < 1e-5);
            assert_eq!(p_raw.rgb, p_norm.rgb);
            assert_eq!(p_raw.edge_weight, p_norm.edge_weight);
            assert_eq!(p_raw.normal, p_norm.normal);
        }
    }

    #[test]
    fn test_cache_lookup_prefers_m3_over_m2_and_skips_corrupt_m3() {
        let dir = temp_cache_dir("precedence");
        let hash = point_cloud_cache_hash(b"sample-photo-bytes");
        assert_eq!(hash.len(), 16);
        assert!(hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));

        let m2 = sample_cloud(2, 3.0);
        let m3 = sample_cloud(3, 4.5);
        write_mgp1_atomic(&dir, &hash, 1024, &m2).expect("write m2");
        assert_eq!(lookup_cached_mgp1(&dir, &hash, 1024), Some(m2.clone()));

        let m3_path = write_mgp1_atomic(&dir, &hash, 1024, &m3).expect("write m3");
        assert_eq!(lookup_cached_mgp1(&dir, &hash, 1024), Some(m3));

        // Corrupt m3 on disk; lookup must skip it and fall back to m2.
        fs::write(&m3_path, b"corrupt-mgp1-payload").expect("corrupt m3");
        assert_eq!(lookup_cached_mgp1(&dir, &hash, 1024), Some(m2));

        // Corrupt m2 as well; lookup must cleanly return None.
        let m2_path = dir.join(format!("{hash}_m2_e1024.mgp1"));
        fs::write(&m2_path, b"bad").expect("corrupt m2");
        assert_eq!(lookup_cached_mgp1(&dir, &hash, 1024), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pair_point_clouds_equalizes_counts_for_all_strategies_and_single_point_target() {
        let a = sample_cloud(3, 3.0);
        let b = PointCloudData {
            width: 800,
            height: 600,
            focal_px: 700.0,
            center_depth_m: 3.0,
            model_tag: 3,
            flags: 0,
            points: (0..7)
                .map(|i| {
                    let t = i as f32;
                    PointCloudPoint {
                        pos: [(t - 3.0) * 0.2, (t - 2.0) * 0.1, 2.0 + t * 0.4],
                        rgb: [(i * 35) as u8, (255 - i * 30) as u8, (i * 20) as u8],
                        edge_weight: (i * 30) as u8,
                        normal: [0, 0, -127],
                    }
                })
                .collect(),
        };

        let strategies = [
            PairingStrategy::SpatialGrid,
            PairingStrategy::DepthSorted,
            PairingStrategy::LuminanceSorted,
            PairingStrategy::ColorCluster,
            PairingStrategy::Random,
        ];

        for strategy in strategies {
            let paired = pair_point_clouds(&a, &MorphTarget::Cloud(b.clone()), strategy, 12)
                .expect("pair cloud target");
            assert_eq!(paired.count, 12);
            assert_eq!(paired.width_a, 640);
            assert_eq!(paired.height_a, 480);
            assert!((paired.focal_a - 520.0).abs() < 1e-6);
            assert_eq!(paired.width_b, 800);
            assert_eq!(paired.height_b, 600);
            assert!((paired.focal_b - 700.0).abs() < 1e-6);
            assert_eq!(paired.a_pos_edge.len(), 12);
            assert_eq!(paired.a_col_seed.len(), 12);
            assert_eq!(paired.b_pos_edge.len(), 12);
            assert_eq!(paired.b_col_seed.len(), 12);

            let paired_again = pair_point_clouds(&a, &MorphTarget::Cloud(b.clone()), strategy, 12)
                .expect("pair deterministic");
            assert_eq!(paired, paired_again);

            // Downsampling to fewer points than cloud A also works cleanly.
            let down = pair_point_clouds(&a, &MorphTarget::Cloud(b.clone()), strategy, 2)
                .expect("downsample pair");
            assert_eq!(down.count, 2);
            assert_eq!(down.a_pos_edge.len(), 2);
            assert_eq!(down.b_pos_edge.len(), 2);
        }

        // Single-point morph target collapses deterministically to target position/color.
        let single = MorphTarget::SinglePoint {
            position_cv: [1.0, -2.0, 5.0],
            color_srgb: [0.9, 0.7, 0.2],
            spread: 0.0,
        };
        let collapsed =
            pair_point_clouds(&a, &single, PairingStrategy::SpatialGrid, 6).expect("single target");
        assert_eq!(collapsed.count, 6);
        assert_eq!(collapsed.b_pos_edge.len(), 6);
        assert_eq!(collapsed.b_col_seed.len(), 6);
        for (pos, col) in collapsed.b_pos_edge.iter().zip(collapsed.b_col_seed.iter()) {
            assert_eq!(*pos, [1.0, -2.0, 5.0, 0.0]);
            assert!((col[0] - 0.9).abs() < 1e-6);
            assert!((col[1] - 0.7).abs() < 1e-6);
            assert!((col[2] - 0.2).abs() < 1e-6);
            assert!((0.0..1.0).contains(&col[3]));
        }

        // Duplicated slots from smaller cloud A receive distinct seed_01 values.
        let mut seeds: Vec<u32> = collapsed
            .a_col_seed
            .iter()
            .map(|c| c[3].to_bits())
            .collect();
        seeds.sort_unstable();
        seeds.dedup();
        assert_eq!(seeds.len(), 6);
    }

    #[test]
    fn test_compute_edge_weight_highlights_depth_discontinuity() {
        let mut depth = vec![2.0_f32; 16 * 16];
        for y in 0..16 {
            for x in 8..16 {
                depth[y * 16 + x] = 10.0;
            }
        }
        let rgb = RgbImage {
            width: 16,
            height: 16,
            data: vec![120_u8; 16 * 16 * 3],
        };
        let weights = compute_edge_weight_from_depth_rgb(&depth, &rgb);
        assert_eq!(weights.len(), 256);
        let seam_max = (0..16)
            .flat_map(|y| [weights[y * 16 + 7], weights[y * 16 + 8]])
            .max()
            .unwrap();
        let flat_max = (0..16)
            .flat_map(|y| [weights[y * 16], weights[y * 16 + 1], weights[y * 16 + 2]])
            .max()
            .unwrap();
        assert!(seam_max > 200);
        assert!(flat_max < 25);
    }
}
