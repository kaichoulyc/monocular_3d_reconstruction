//! MoGe-2 preprocessing and `.infer()` known-`fov_x` focal/shift recovery.

use crate::image_io::RgbImage;

/// Default MoGe-2 ViT base token count matching Python `MOGE_DEFAULT_TOKENS`.
pub const MOGE_DEFAULT_TOKENS: u32 = 3600;
const SHIFT_DOWNSAMPLE_SIZE: usize = 64;

/// Metric 3D camera-space point map (`(H, W, 3)` in row-major order).
#[derive(Debug, Clone, PartialEq)]
pub struct PointMap {
    pub width: u32,
    pub height: u32,
    pub xyz: Vec<[f32; 3]>,
}

/// Unit surface normal map (`(H, W, 3)` in row-major order).
#[derive(Debug, Clone, PartialEq)]
pub struct NormalMap {
    pub width: u32,
    pub height: u32,
    pub nrm: Vec<[f32; 3]>,
}

/// Preprocessed MoGe-2 ONNX input tensor (`[1, 3, H, W]` CHW in `[0.0, 1.0]`).
#[derive(Debug, Clone, PartialEq)]
pub struct MogeInput {
    pub tensor_chw: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub num_tokens: u32,
}

/// Convert an 8-bit RGB image into `[1, 3, H, W]` float32 CHW in `[0.0, 1.0]`.
pub fn moge_preprocess(rgb: &RgbImage, num_tokens: u32) -> MogeInput {
    let tokens = if num_tokens == 0 {
        MOGE_DEFAULT_TOKENS
    } else {
        num_tokens
    };
    let n = (rgb.width as usize) * (rgb.height as usize);
    if n == 0 {
        return MogeInput {
            tensor_chw: Vec::new(),
            width: rgb.width,
            height: rgb.height,
            num_tokens: tokens,
        };
    }
    assert_eq!(
        rgb.data.len(),
        n * 3,
        "RGB buffer length {} does not match {}x{}x3",
        rgb.data.len(),
        rgb.width,
        rgb.height
    );

    let mut tensor_chw = vec![0.0_f32; n * 3];
    let (r_plane, rest) = tensor_chw.split_at_mut(n);
    let (g_plane, b_plane) = rest.split_at_mut(n);
    for i in 0..n {
        let base = i * 3;
        r_plane[i] = f32::from(rgb.data[base]) / 255.0;
        g_plane[i] = f32::from(rgb.data[base + 1]) / 255.0;
        b_plane[i] = f32::from(rgb.data[base + 2]) / 255.0;
    }

    MogeInput {
        tensor_chw,
        width: rgb.width,
        height: rgb.height,
        num_tokens: tokens,
    }
}

/// Post-process raw MoGe-2 ONNX tensors (`points`, `normal`, `mask`, `metric_scale`)
/// matching `MoGeModel.infer(fov_x=fov_x_deg, apply_mask=False, force_projection=True)`.
///
/// `raw_hw` and `target_hw` follow `(height, width)` order.
pub fn moge_postprocess(
    raw_points: &[f32],
    raw_normals: &[f32],
    raw_mask: &[f32],
    raw_hw: (u32, u32),
    metric_scale: f32,
    target_hw: (u32, u32),
    fov_x_deg: f32,
) -> (PointMap, NormalMap) {
    let raw_h = raw_hw.0 as usize;
    let raw_w = raw_hw.1 as usize;
    let target_h = target_hw.0 as usize;
    let target_w = target_hw.1 as usize;

    if raw_h == 0 || raw_w == 0 || target_h == 0 || target_w == 0 {
        return (
            PointMap {
                width: target_hw.1,
                height: target_hw.0,
                xyz: Vec::new(),
            },
            NormalMap {
                width: target_hw.1,
                height: target_hw.0,
                nrm: Vec::new(),
            },
        );
    }

    let raw_n = raw_h * raw_w;
    assert!(
        raw_points.len() >= raw_n * 3,
        "raw_points len {} < expected {}",
        raw_points.len(),
        raw_n * 3
    );
    assert!(
        raw_normals.len() >= raw_n * 3,
        "raw_normals len {} < expected {}",
        raw_normals.len(),
        raw_n * 3
    );
    let has_mask = !raw_mask.is_empty();
    if has_mask {
        assert!(
            raw_mask.len() >= raw_n,
            "raw_mask len {} < expected {}",
            raw_mask.len(),
            raw_n
        );
    }

    let fov_clamped = if fov_x_deg.is_finite() {
        fov_x_deg.clamp(1.0, 179.0)
    } else {
        55.0
    };
    let fov_rad = f64::from(fov_clamped).to_radians();
    let shift = recover_shift_known_fov(
        &raw_points[..raw_n * 3],
        if has_mask {
            Some(&raw_mask[..raw_n])
        } else {
            None
        },
        raw_w,
        raw_h,
        fov_rad,
    );

    let depth_raw: Vec<f32> = (0..raw_n)
        .map(|i| raw_points[i * 3 + 2] + shift as f32)
        .collect();

    let (depth_target, normals_target) = if (raw_h, raw_w) != (target_h, target_w) {
        (
            resize_linear_channels(&depth_raw, raw_w, raw_h, target_w, target_h, 1),
            resize_linear_channels(
                &raw_normals[..raw_n * 3],
                raw_w,
                raw_h,
                target_w,
                target_h,
                3,
            ),
        )
    } else {
        (depth_raw, raw_normals[..raw_n * 3].to_vec())
    };

    let scale = if metric_scale.is_finite() && metric_scale > 0.0 {
        f64::from(metric_scale)
    } else {
        1.0
    };
    let xyz = project_depth_to_points(&depth_target, target_w, target_h, fov_rad, scale);
    let nrm: Vec<[f32; 3]> = normals_target
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&c| normalize_vec3(c, [0.0, 0.0, 1.0]))
        .collect();

    (
        PointMap {
            width: target_hw.1,
            height: target_hw.0,
            xyz,
        },
        NormalMap {
            width: target_hw.1,
            height: target_hw.0,
            nrm,
        },
    )
}

#[derive(Clone, Copy)]
struct ShiftSample {
    u: f64,
    v: f64,
    x: f64,
    y: f64,
    z: f64,
}

fn recover_shift_known_fov(
    raw_points: &[f32],
    raw_mask: Option<&[f32]>,
    width: usize,
    height: usize,
    fov_rad: f64,
) -> f64 {
    let aspect = width as f64 / height as f64;
    let diag = (1.0 + aspect * aspect).sqrt();
    let span_x = aspect / diag;
    let span_y = 1.0 / diag;
    let focal = span_x / (fov_rad * 0.5).tan();

    let ds = SHIFT_DOWNSAMPLE_SIZE;
    let mut samples = Vec::with_capacity(ds * ds);
    for iy in 0..ds {
        let sy = (iy * height) / ds;
        let v = ((sy as f64 + 0.5) / height as f64 - 0.5) * 2.0 * span_y;
        for ix in 0..ds {
            let sx = (ix * width) / ds;
            let sidx = sy * width + sx;
            if let Some(mask) = raw_mask {
                if !mask[sidx].is_finite() || mask[sidx] <= 0.5 {
                    continue;
                }
            }
            let base = sidx * 3;
            let px = f64::from(raw_points[base]);
            let py = f64::from(raw_points[base + 1]);
            let pz = f64::from(raw_points[base + 2]);
            if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
                continue;
            }
            let u = ((sx as f64 + 0.5) / width as f64 - 0.5) * 2.0 * span_x;
            samples.push(ShiftSample {
                u,
                v,
                x: px,
                y: py,
                z: pz,
            });
        }
    }

    if samples.len() < 2 {
        return 0.0;
    }
    solve_optimal_shift_lm(&samples, focal)
}

fn eval_shift_lm(samples: &[ShiftSample], focal: f64, shift: f64) -> (f64, f64, f64) {
    let mut cost = 0.0_f64;
    let mut jtj = 0.0_f64;
    let mut jtr = 0.0_f64;
    for s in samples {
        let d = s.z + shift;
        let safe_d = if d.abs() < 1e-8 {
            if d >= 0.0 {
                1e-8
            } else {
                -1e-8
            }
        } else {
            d
        };
        let inv_d = 1.0 / safe_d;
        let inv_d2 = inv_d * inv_d;
        let rx = focal * s.x * inv_d - s.u;
        let ry = focal * s.y * inv_d - s.v;
        let jx = -focal * s.x * inv_d2;
        let jy = -focal * s.y * inv_d2;
        cost += 0.5 * (rx * rx + ry * ry);
        jtj += jx * jx + jy * jy;
        jtr += jx * rx + jy * ry;
    }
    (cost, jtj, jtr)
}

fn solve_optimal_shift_lm(samples: &[ShiftSample], focal: f64) -> f64 {
    let mut shift = 0.0_f64;
    let mut lambda = 1e-3_f64;
    let (mut cost, mut jtj, mut jtr) = eval_shift_lm(samples, focal, shift);

    for _ in 0..100 {
        if jtr.abs() < 1e-12 {
            break;
        }
        let step = -jtr / (jtj + lambda * jtj.max(1.0));
        if step.abs() <= 1e-8 * (shift.abs() + 1e-8) {
            break;
        }
        let cand = shift + step;
        let (cand_cost, cand_jtj, cand_jtr) = eval_shift_lm(samples, focal, cand);
        if cand_cost.is_finite() && cand_cost < cost {
            let rel_imp = (cost - cand_cost) / cost.max(1e-12);
            shift = cand;
            cost = cand_cost;
            jtj = cand_jtj;
            jtr = cand_jtr;
            lambda = (lambda * 0.3).max(1e-9);
            if rel_imp < 1e-6 {
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
    }
    shift
}

fn project_depth_to_points(
    depth: &[f32],
    width: usize,
    height: usize,
    fov_rad: f64,
    metric_scale: f64,
) -> Vec<[f32; 3]> {
    let aspect = width as f64 / height as f64;
    let diag = (1.0 + aspect * aspect).sqrt();
    let focal = (aspect / diag) / (fov_rad * 0.5).tan();
    let fx = focal * 0.5 * diag / aspect;
    let fy = focal * 0.5 * diag;

    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        let vy = ((y as f64 + 0.5) / height as f64 - 0.5) / fy;
        let row_off = y * width;
        for x in 0..width {
            let ux = ((x as f64 + 0.5) / width as f64 - 0.5) / fx;
            let z = f64::from(depth[row_off + x]) * metric_scale;
            xyz.push([(ux * z) as f32, (vy * z) as f32, z as f32]);
        }
    }
    xyz
}

pub(crate) fn normalize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return fallback;
    }
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm > 1e-6 {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    } else {
        fallback
    }
}

pub(crate) fn resize_linear_channels(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<f32> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src[..src_w * src_h * channels].to_vec();
    }

    let mut x_coords = Vec::with_capacity(dst_w);
    let sx_scale = src_w as f64 / dst_w as f64;
    for dx in 0..dst_w {
        let sx = (dx as f64 + 0.5) * sx_scale - 0.5;
        let ix = sx.floor() as isize;
        let fx = (sx - ix as f64) as f32;
        let x0 = ix.clamp(0, src_w as isize - 1) as usize;
        let x1 = (ix + 1).clamp(0, src_w as isize - 1) as usize;
        x_coords.push((x0, x1, fx));
    }

    let mut dst = vec![0.0_f32; dst_w * dst_h * channels];
    let sy_scale = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let sy = (dy as f64 + 0.5) * sy_scale - 0.5;
        let iy = sy.floor() as isize;
        let fy = (sy - iy as f64) as f32;
        let wy0 = 1.0 - fy;
        let y0 = iy.clamp(0, src_h as isize - 1) as usize;
        let y1 = (iy + 1).clamp(0, src_h as isize - 1) as usize;
        let row0 = y0 * src_w * channels;
        let row1 = y1 * src_w * channels;
        let dst_row = dy * dst_w * channels;
        for (dx, &(x0, x1, fx)) in x_coords.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let i00 = row0 + x0 * channels;
            let i01 = row0 + x1 * channels;
            let i10 = row1 + x0 * channels;
            let i11 = row1 + x1 * channels;
            let out_base = dst_row + dx * channels;
            for c in 0..channels {
                let top = src[i00 + c] * wx0 + src[i01 + c] * fx;
                let bot = src[i10 + c] * wx0 + src[i11 + c] * fx;
                dst[out_base + c] = top * wy0 + bot * fy;
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_io::RgbImage;

    fn make_raw_affine_scene(
        w: u32,
        h: u32,
        fov_x_deg: f32,
        shift: f32,
        depth_fn: impl Fn(u32, u32) -> f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let aspect = f64::from(w) / f64::from(h);
        let half_fov = f64::from(fov_x_deg).to_radians() * 0.5;
        let focal = aspect / (1.0 + aspect * aspect).sqrt() / half_fov.tan();
        let fx = focal * 0.5 * (1.0 + aspect * aspect).sqrt() / aspect;
        let fy = focal * 0.5 * (1.0 + aspect * aspect).sqrt();

        let mut pts = Vec::with_capacity((w * h * 3) as usize);
        let mut z_true = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let v = (f64::from(y) + 0.5) / f64::from(h);
            for x in 0..w {
                let u = (f64::from(x) + 0.5) / f64::from(w);
                let z = depth_fn(x, y);
                z_true.push(z);
                let px = (((u - 0.5) / fx) * f64::from(z)) as f32;
                let py = (((v - 0.5) / fy) * f64::from(z)) as f32;
                pts.push(px);
                pts.push(py);
                pts.push(z - shift);
            }
        }
        (pts, z_true)
    }

    #[test]
    fn test_moge_preprocess_chw_layout_normalization_and_default_tokens() {
        let rgb = RgbImage {
            width: 3,
            height: 2,
            data: vec![
                0, 51, 102, 153, 204, 255, 10, 20, 30, // row 0
                40, 50, 60, 70, 80, 90, 100, 110, 120, // row 1
            ],
        };
        let inp = moge_preprocess(&rgb, 2400);
        assert_eq!((inp.width, inp.height, inp.num_tokens), (3, 2, 2400));
        assert_eq!(inp.tensor_chw.len(), 18);
        assert!((inp.tensor_chw[0] - 0.0).abs() < 1e-6);
        assert!((inp.tensor_chw[1] - 153.0 / 255.0).abs() < 1e-6);
        assert!((inp.tensor_chw[6] - 51.0 / 255.0).abs() < 1e-6);
        assert!((inp.tensor_chw[12] - 102.0 / 255.0).abs() < 1e-6);
        assert!((inp.tensor_chw[17] - 120.0 / 255.0).abs() < 1e-6);

        let def = moge_preprocess(&rgb, 0);
        assert_eq!(def.num_tokens, MOGE_DEFAULT_TOKENS);
        assert_eq!(def.num_tokens, 3600);
    }

    #[test]
    fn test_moge_postprocess_applies_known_fov_x_and_normalizes_normals() {
        let (w, h) = (64u32, 48u32);
        let fov_x_deg = 60.0f32;
        let shift = 0.75f32;
        let metric_scale = 1.5f32;
        let (mut raw_pts, z_true) = make_raw_affine_scene(w, h, fov_x_deg, shift, |x, y| {
            2.0 + 0.3 * (x as f32 / w as f32) - 0.15 * (y as f32 / h as f32)
        });
        let mut raw_mask = vec![0.9f32; (w * h) as usize];
        for y in 0..4usize {
            for x in 0..4usize {
                let idx = y * w as usize + x;
                raw_mask[idx] = 0.1;
                raw_pts[idx * 3] = 99.0;
                raw_pts[idx * 3 + 1] = -99.0;
                raw_pts[idx * 3 + 2] = -10.0;
            }
        }
        let mut raw_nrm = vec![0.0f32; (w * h * 3) as usize];
        for i in 0..(w * h) as usize {
            if i == 100 {
                raw_nrm[i * 3..i * 3 + 3].copy_from_slice(&[0.0, 0.0, 0.0]);
            } else {
                raw_nrm[i * 3..i * 3 + 3].copy_from_slice(&[2.0, -4.0, -4.0]);
            }
        }

        let (pts, nrm) = moge_postprocess(
            &raw_pts,
            &raw_nrm,
            &raw_mask,
            (h, w),
            metric_scale,
            (h, w),
            fov_x_deg,
        );
        assert_eq!((pts.width, pts.height), (w, h));
        assert_eq!((nrm.width, nrm.height), (w, h));

        let mid_y = 24usize;
        let left = pts.xyz[mid_y * w as usize];
        let right = pts.xyz[mid_y * w as usize + (w as usize - 1)];
        let tan_half = (fov_x_deg.to_radians() * 0.5).tan();
        let expected_edge_ratio = ((w - 1) as f32 / w as f32) * tan_half;
        assert!(
            ((left[0] / left[2]) + expected_edge_ratio).abs() < 1e-4,
            "left X/Z={} expected={}",
            left[0] / left[2],
            -expected_edge_ratio
        );
        assert!(
            ((right[0] / right[2]) - expected_edge_ratio).abs() < 1e-4,
            "right X/Z={} expected={}",
            right[0] / right[2],
            expected_edge_ratio
        );

        let check_idx = mid_y * w as usize + 32;
        assert!(
            (pts.xyz[check_idx][2] - z_true[check_idx] * metric_scale).abs() < 1e-3,
            "z={} expected={}",
            pts.xyz[check_idx][2],
            z_true[check_idx] * metric_scale
        );

        for (i, v) in nrm.nrm.iter().enumerate() {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "idx {i} normal len {len}");
            if i != 100 {
                assert!((v[0] - (1.0 / 3.0)).abs() < 1e-5);
                assert!((v[1] - (-2.0 / 3.0)).abs() < 1e-5);
                assert!((v[2] - (-2.0 / 3.0)).abs() < 1e-5);
            }
        }

        // Also check wide image edge X/Z matches tan(fov_x_deg / 2) within 1e-3 directly.
        let (wide_w, wide_h) = (2048u32, 8u32);
        let (wide_pts, _) = make_raw_affine_scene(wide_w, wide_h, fov_x_deg, 0.25, |_, _| 3.0);
        let wide_nrm = vec![0.0f32; (wide_w * wide_h * 3) as usize];
        let wide_msk = vec![1.0f32; (wide_w * wide_h) as usize];
        let (wide_out, _) = moge_postprocess(
            &wide_pts,
            &wide_nrm,
            &wide_msk,
            (wide_h, wide_w),
            1.0,
            (wide_h, wide_w),
            fov_x_deg,
        );
        let edge = wide_out.xyz[wide_w as usize - 1];
        assert!(
            ((edge[0] / edge[2]) - tan_half).abs() < 1e-3,
            "wide edge X/Z={} tan_half={tan_half}",
            edge[0] / edge[2]
        );
    }

    #[test]
    fn test_moge_postprocess_resizes_to_target_hw() {
        let raw_hw = (32u32, 48u32);
        let target_hw = (64u32, 96u32);
        let fov_x_deg = 50.0f32;
        let (raw_pts, _) = make_raw_affine_scene(raw_hw.1, raw_hw.0, fov_x_deg, 0.35, |x, _| {
            2.5 + 0.2 * (x as f32 / raw_hw.1 as f32)
        });
        let raw_nrm: Vec<f32> = (0..(raw_hw.0 * raw_hw.1))
            .flat_map(|_| [0.0f32, 0.0, -3.0])
            .collect();
        let raw_msk = vec![1.0f32; (raw_hw.0 * raw_hw.1) as usize];

        let (pts, nrm) = moge_postprocess(
            &raw_pts, &raw_nrm, &raw_msk, raw_hw, 2.0, target_hw, fov_x_deg,
        );
        assert_eq!((pts.width, pts.height), (target_hw.1, target_hw.0));
        assert_eq!((nrm.width, nrm.height), (target_hw.1, target_hw.0));
        assert_eq!(pts.xyz.len(), (target_hw.0 * target_hw.1) as usize);
        let center = pts.xyz[32 * 96 + 48];
        assert!((center[2] - 5.2).abs() < 0.05, "center z={}", center[2]);
        let right = pts.xyz[32 * 96 + 95];
        let expected_ratio = (95.0 / 96.0) * (fov_x_deg.to_radians() * 0.5).tan();
        assert!(((right[0] / right[2]) - expected_ratio).abs() < 1e-4);
        assert!(nrm
            .nrm
            .iter()
            .all(|v| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 1e-5));
    }

    #[test]
    fn test_recover_shift_ignores_nan_mask_pixels() {
        let (w, h) = (64u32, 48u32);
        let fov_x_deg = 60.0f32;
        let shift = 0.75f32;
        let (mut raw_pts, z_true) = make_raw_affine_scene(w, h, fov_x_deg, shift, |x, y| {
            2.0 + 0.3 * (x as f32 / w as f32) - 0.15 * (y as f32 / h as f32)
        });
        let mut raw_mask = vec![0.9f32; (w * h) as usize];
        // Corrupt a sampled corner patch with NaN mask and extreme invalid point values.
        for y in 0..4usize {
            for x in 0..4usize {
                let idx = y * w as usize + x;
                raw_mask[idx] = f32::NAN;
                raw_pts[idx * 3] = 500.0;
                raw_pts[idx * 3 + 1] = -500.0;
                raw_pts[idx * 3 + 2] = -50.0;
            }
        }
        let raw_nrm: Vec<f32> = (0..(w * h)).flat_map(|_| [0.0f32, 0.0, -1.0]).collect();

        let (pts, _) = moge_postprocess(
            &raw_pts,
            &raw_nrm,
            &raw_mask,
            (h, w),
            1.0,
            (h, w),
            fov_x_deg,
        );
        let check_idx = 24usize * w as usize + 32;
        assert!(
            (pts.xyz[check_idx][2] - z_true[check_idx]).abs() < 1e-3,
            "NaN mask pixels corrupted shift recovery: z={} expected={}",
            pts.xyz[check_idx][2],
            z_true[check_idx]
        );
    }
}
