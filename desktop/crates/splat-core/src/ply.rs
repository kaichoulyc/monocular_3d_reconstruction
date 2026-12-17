//! Metric-space unprojection and binary little-endian 3DGS `.ply` export.

use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::bg_align::percentile_f64;
use crate::image_io::CoreError;
use crate::lifting::{quat_from_rot_f64, rot_from_quat_f64, svd_3x3, Gaussians3D};
use crate::pack::linear_to_srgb_f32;

const MIN_DEPTH: f32 = 1e-4;
const MIN_SCALE: f64 = 1e-8;
const MIN_OPACITY: f32 = 1e-5;
const MAX_OPACITY: f32 = 1.0 - 1e-4;

/// Unproject NDC-scaled `merged` Gaussians into metric camera space and write a binary 3DGS `.ply` file.
pub fn export_metric_ply(
    merged: &Gaussians3D,
    focal: f32,
    width: u32,
    height: u32,
    out_path: &Path,
) -> Result<(), CoreError> {
    if width == 0 || height == 0 || !focal.is_finite() || focal <= 0.0 {
        return Err(CoreError::InvalidInput(format!(
            "Invalid camera parameters for PLY export: width={width}, height={height}, focal={focal}"
        )));
    }

    let n = merged.len();
    let mut valid_indices = Vec::with_capacity(n);
    let mut disparity_vals = Vec::with_capacity(n);
    for i in 0..n {
        let m = merged.means[i];
        let s = merged.scales[i];
        let q = merged.quats[i];
        let c = merged.colors_lin[i];
        let o = merged.opacities[i];
        let finite = m[0].is_finite()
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
            && o.is_finite();
        if finite {
            valid_indices.push(i);
            disparity_vals.push(1.0_f32 / m[2].max(MIN_DEPTH));
        }
    }

    let count = valid_indices.len();
    let disp_q = if disparity_vals.is_empty() {
        [0.0_f32, 0.0_f32]
    } else {
        [
            percentile_f64(&disparity_vals, 10.0) as f32,
            percentile_f64(&disparity_vals, 90.0) as f32,
        ]
    };

    let file = File::create(out_path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    write_ply_header(&mut writer, count)?;

    let sx = f64::from(width) / (2.0 * f64::from(focal));
    let sy = f64::from(height) / (2.0 * f64::from(focal));
    let lin_scale = [sx, sy, 1.0_f64];
    let sh0_coeff = (1.0_f64 / (4.0 * PI)).sqrt() as f32;

    for idx in valid_indices {
        let m_ndc = merged.means[idx];
        let s_ndc = merged.scales[idx];
        let q_ndc = merged.quats[idx];
        let c_lin = merged.colors_lin[idx];
        let opac = merged.opacities[idx].clamp(MIN_OPACITY, MAX_OPACITY);

        let x = (f64::from(m_ndc[0]) * sx) as f32;
        let y = (f64::from(m_ndc[1]) * sy) as f32;
        let z = m_ndc[2];

        let rot_ndc = rot_from_quat_f64(q_ndc);
        let mut cov_factor = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                cov_factor[r][c] = lin_scale[r] * rot_ndc[r][c] * f64::from(s_ndc[c]).abs();
            }
        }
        let (s_metric, u_metric) = svd_3x3(cov_factor);
        let q_metric = quat_from_rot_f64(u_metric);

        let scale_logits = [
            s_metric[0].max(MIN_SCALE).ln() as f32,
            s_metric[1].max(MIN_SCALE).ln() as f32,
            s_metric[2].max(MIN_SCALE).ln() as f32,
        ];
        let f_dc = [
            (linear_to_srgb_f32(c_lin[0]) - 0.5) / sh0_coeff,
            (linear_to_srgb_f32(c_lin[1]) - 0.5) / sh0_coeff,
            (linear_to_srgb_f32(c_lin[2]) - 0.5) / sh0_coeff,
        ];
        let opacity_logit = (opac / (1.0 - opac)).ln();

        let attrs: [f32; 14] = [
            x,
            y,
            z,
            f_dc[0],
            f_dc[1],
            f_dc[2],
            opacity_logit,
            scale_logits[0],
            scale_logits[1],
            scale_logits[2],
            q_metric[0],
            q_metric[1],
            q_metric[2],
            q_metric[3],
        ];
        for val in attrs {
            writer.write_all(&val.to_le_bytes())?;
        }
    }

    write_ply_supplemental(&mut writer, focal, width, height, count, disp_q)?;
    writer.flush()?;
    Ok(())
}

fn write_ply_header<W: Write>(writer: &mut W, vertex_count: usize) -> Result<(), CoreError> {
    let header = format!(
        "ply\n\
         format binary_little_endian 1.0\n\
         element vertex {vertex_count}\n\
         property float x\n\
         property float y\n\
         property float z\n\
         property float f_dc_0\n\
         property float f_dc_1\n\
         property float f_dc_2\n\
         property float opacity\n\
         property float scale_0\n\
         property float scale_1\n\
         property float scale_2\n\
         property float rot_0\n\
         property float rot_1\n\
         property float rot_2\n\
         property float rot_3\n\
         element extrinsic 16\n\
         property float extrinsic\n\
         element intrinsic 9\n\
         property float intrinsic\n\
         element image_size 2\n\
         property uint image_size\n\
         element frame 2\n\
         property int frame\n\
         element disparity 2\n\
         property float disparity\n\
         element color_space 1\n\
         property uchar color_space\n\
         element version 3\n\
         property uchar version\n\
         end_header\n"
    );
    writer.write_all(header.as_bytes())?;
    Ok(())
}

fn write_ply_supplemental<W: Write>(
    writer: &mut W,
    focal: f32,
    width: u32,
    height: u32,
    count: usize,
    disp_q: [f32; 2],
) -> Result<(), CoreError> {
    const EXTRINSIC: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    for val in EXTRINSIC {
        writer.write_all(&val.to_le_bytes())?;
    }

    let intrinsic: [f32; 9] = [
        focal,
        0.0,
        width as f32 * 0.5,
        0.0,
        focal,
        height as f32 * 0.5,
        0.0,
        0.0,
        1.0,
    ];
    for val in intrinsic {
        writer.write_all(&val.to_le_bytes())?;
    }

    writer.write_all(&width.to_le_bytes())?;
    writer.write_all(&height.to_le_bytes())?;

    writer.write_all(&1_i32.to_le_bytes())?;
    let frame_count = i32::try_from(count).unwrap_or(i32::MAX);
    writer.write_all(&frame_count.to_le_bytes())?;

    writer.write_all(&disp_q[0].to_le_bytes())?;
    writer.write_all(&disp_q[1].to_le_bytes())?;

    writer.write_all(&[1_u8])?;
    writer.write_all(&[1_u8, 5_u8, 0_u8])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_metric_ply_unprojects_and_rejects_invalid_camera() {
        let g = Gaussians3D {
            means: vec![[0.5, -0.25, 2.0]],
            scales: vec![[0.1, 0.05, 0.02]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![1.0],
        };
        let bad_path = std::env::temp_dir().join("splat_core_bad_cam.ply");
        assert!(export_metric_ply(&g, 0.0, 100, 80, &bad_path).is_err());
        assert!(export_metric_ply(&g, 500.0, 0, 80, &bad_path).is_err());

        let ok_path = std::env::temp_dir().join("splat_core_unproj_unit.ply");
        export_metric_ply(&g, 500.0, 100, 80, &ok_path).expect("export valid ply");
        let raw = std::fs::read(&ok_path).expect("read ply");
        let _ = std::fs::remove_file(&ok_path);

        let end = b"end_header\n";
        let off = raw.windows(end.len()).position(|w| w == end).unwrap() + end.len();
        let x = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let y = f32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
        let z = f32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap());
        let opac = f32::from_le_bytes(raw[off + 24..off + 28].try_into().unwrap());
        let s0 = f32::from_le_bytes(raw[off + 28..off + 32].try_into().unwrap());
        let s1 = f32::from_le_bytes(raw[off + 32..off + 36].try_into().unwrap());
        let s2 = f32::from_le_bytes(raw[off + 36..off + 40].try_into().unwrap());

        assert!((x - 0.5 * (100.0 / 1000.0)).abs() < 1e-5);
        assert!((y - (-0.25 * (80.0 / 1000.0))).abs() < 1e-5);
        assert!((z - 2.0).abs() < 1e-5);
        assert!(opac.is_finite());
        // Sorted descending metric scales: 0.02 (Z), 0.1*0.1=0.01 (X), 0.05*0.08=0.004 (Y).
        assert!((s0.exp() - 0.02).abs() < 1e-5);
        assert!((s1.exp() - 0.01).abs() < 1e-5);
        assert!((s2.exp() - 0.004).abs() < 1e-5);
    }
}
