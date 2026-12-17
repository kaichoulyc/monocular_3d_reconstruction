use std::path::{Path, PathBuf};

use splat_core::{
    align_moge_background, compute_coverage, compute_tilt_border_pad, dilate_inpaint_mask,
    is_no_subject, moge_postprocess, postprocess_mask, GrayImage, MaskSettings, NormalMap,
    PointMap,
};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn read_u8_bin(path: &Path, expected_len: usize) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("read fixture bin");
    assert_eq!(bytes.len(), expected_len, "fixture len mismatch: {path:?}");
    bytes
}

fn read_f32_vec3_bin(path: &Path, expected_pixels: usize) -> Vec<[f32; 3]> {
    let bytes = std::fs::read(path).expect("read f32 fixture");
    assert_eq!(
        bytes.len(),
        expected_pixels * 3 * 4,
        "f32x3 fixture len mismatch: {path:?}"
    );
    bytes
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            ]
        })
        .collect()
}

struct FixtureMeta {
    width: u32,
    height: u32,
    pad: u32,
    ext_width: u32,
    ext_height: u32,
    focal_px: f32,
    fov_x_deg: f32,
    coverage: f32,
    no_subject_detected: bool,
}

fn json_field_str<'a>(text: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    let start = text.find(&needle).expect("json key") + needle.len();
    let rest = text[start..].trim_start();
    let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
    rest[..end].trim()
}

fn parse_meta(path: &Path) -> FixtureMeta {
    let text = std::fs::read_to_string(path).expect("read example_splat_meta.json");
    FixtureMeta {
        width: json_field_str(&text, "width").parse().unwrap(),
        height: json_field_str(&text, "height").parse().unwrap(),
        pad: json_field_str(&text, "pad").parse().unwrap(),
        ext_width: json_field_str(&text, "ext_width").parse().unwrap(),
        ext_height: json_field_str(&text, "ext_height").parse().unwrap(),
        focal_px: json_field_str(&text, "focal_px").parse().unwrap(),
        fov_x_deg: json_field_str(&text, "fov_x_deg").parse().unwrap(),
        coverage: json_field_str(&text, "coverage").parse().unwrap(),
        no_subject_detected: json_field_str(&text, "no_subject_detected")
            .parse()
            .unwrap(),
    }
}

fn median(mut vals: Vec<f32>) -> f32 {
    assert!(!vals.is_empty());
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

#[test]
fn golden_task3_mask_and_pad_parity() {
    let dir = fixtures_dir();
    let meta_path = dir.join("example_splat_meta.json");
    let mask_path = dir.join("example_mask.bin");
    let hole_path = dir.join("example_hole_mask.bin");
    if !meta_path.is_file() || !mask_path.is_file() || !hole_path.is_file() {
        eprintln!("Skipping golden_task3_mask_and_pad_parity: .bin fixtures absent");
        return;
    }

    let meta = parse_meta(&meta_path);
    let n = (meta.width * meta.height) as usize;
    let mask = GrayImage {
        width: meta.width,
        height: meta.height,
        data: read_u8_bin(&mask_path, n),
    };
    let expected_hole = read_u8_bin(&hole_path, n);

    assert!((compute_coverage(&mask) - meta.coverage).abs() < 1e-6);
    assert_eq!(is_no_subject(&mask), meta.no_subject_detected);
    assert_eq!(
        compute_tilt_border_pad(meta.width, meta.height, meta.focal_px),
        meta.pad
    );

    let alpha = postprocess_mask(&mask, &MaskSettings::default());
    let hole = dilate_inpaint_mask(&alpha);
    let inter = hole
        .data
        .iter()
        .zip(expected_hole.iter())
        .filter(|(&a, &b)| a > 0 && b > 0)
        .count();
    let union = hole
        .data
        .iter()
        .zip(expected_hole.iter())
        .filter(|(&a, &b)| a > 0 || b > 0)
        .count();
    let iou = inter as f64 / union.max(1) as f64;
    eprintln!(
        "golden_task3_mask_and_pad_parity: hole_iou={iou:.6} pad={}",
        meta.pad
    );
    assert!(iou >= 0.99, "hole_mask IoU={iou} < 0.99");
}

#[test]
fn golden_bg_align_parity() {
    let dir = fixtures_dir();
    let required = [
        "example_splat_meta.json",
        "example_bg_pts.bin",
        "example_fg_pts.bin",
        "example_fg_nrm.bin",
        "example_hole_mask.bin",
        "example_aligned_pts.bin",
        "example_aligned_nrm.bin",
    ];
    if required.iter().any(|name| !dir.join(name).is_file()) {
        eprintln!("Skipping golden_bg_align_parity: .bin fixtures absent");
        return;
    }

    let meta = parse_meta(&dir.join("example_splat_meta.json"));
    let n = (meta.width * meta.height) as usize;
    let ext_n = (meta.ext_width * meta.ext_height) as usize;

    let bg_pts = PointMap {
        width: meta.width,
        height: meta.height,
        xyz: read_f32_vec3_bin(&dir.join("example_bg_pts.bin"), n),
    };
    let bg_nrm = NormalMap {
        width: meta.width,
        height: meta.height,
        nrm: vec![[0.0, 0.0, -1.0]; n],
    };
    let fg_pts = PointMap {
        width: meta.width,
        height: meta.height,
        xyz: read_f32_vec3_bin(&dir.join("example_fg_pts.bin"), n),
    };
    let fg_nrm = NormalMap {
        width: meta.width,
        height: meta.height,
        nrm: read_f32_vec3_bin(&dir.join("example_fg_nrm.bin"), n),
    };
    let hole_mask = GrayImage {
        width: meta.width,
        height: meta.height,
        data: read_u8_bin(&dir.join("example_hole_mask.bin"), n),
    };
    let ref_pts = read_f32_vec3_bin(&dir.join("example_aligned_pts.bin"), ext_n);
    let ref_nrm = read_f32_vec3_bin(&dir.join("example_aligned_nrm.bin"), ext_n);

    let (out_pts, out_nrm) =
        align_moge_background(&bg_pts, &bg_nrm, &fg_pts, &fg_nrm, &hole_mask, meta.pad);
    assert_eq!(
        (out_pts.width, out_pts.height),
        (meta.ext_width, meta.ext_height)
    );
    assert_eq!(
        (out_nrm.width, out_nrm.height),
        (meta.ext_width, meta.ext_height)
    );

    let mut all_rel_errs = Vec::with_capacity(ext_n);
    let mut hole_rel_errs = Vec::new();
    let mut border_rel_errs = Vec::new();
    let mut cos_sum = 0.0f64;

    let pad = meta.pad as usize;
    let w = meta.width as usize;
    let h = meta.height as usize;
    let ext_w = meta.ext_width as usize;

    for ey in 0..meta.ext_height as usize {
        for ex in 0..ext_w {
            let eidx = ey * ext_w + ex;
            let dz = (out_pts.xyz[eidx][2] - ref_pts[eidx][2]).abs();
            let rel = dz / ref_pts[eidx][2].abs().max(1e-4);
            all_rel_errs.push(rel);

            let dot = f64::from(out_nrm.nrm[eidx][0]) * f64::from(ref_nrm[eidx][0])
                + f64::from(out_nrm.nrm[eidx][1]) * f64::from(ref_nrm[eidx][1])
                + f64::from(out_nrm.nrm[eidx][2]) * f64::from(ref_nrm[eidx][2]);
            cos_sum += dot;

            if ey >= pad && ey < pad + h && ex >= pad && ex < pad + w {
                let iy = ey - pad;
                let ix = ex - pad;
                if hole_mask.data[iy * w + ix] > 0 {
                    hole_rel_errs.push(rel);
                }
            } else {
                border_rel_errs.push(rel);
            }
        }
    }

    let overall_med = median(all_rel_errs);
    let hole_med = median(hole_rel_errs);
    let border_med = median(border_rel_errs);
    let mean_cos = cos_sum / ext_n as f64;
    eprintln!(
        "golden_bg_align_parity: overall_med_rel_err={overall_med:.8} hole_med_rel_err={hole_med:.8} border_med_rel_err={border_med:.8} mean_normal_cos={mean_cos:.8}"
    );

    assert!(overall_med <= 0.02, "overall_med={overall_med}");
    assert!(hole_med <= 0.02, "hole_med={hole_med}");
    assert!(border_med <= 0.02, "border_med={border_med}");
    assert!(mean_cos >= 0.98, "mean_cos={mean_cos}");
}

#[test]
fn golden_moge_postprocess_reprojection_parity() {
    let dir = fixtures_dir();
    let meta_path = dir.join("example_splat_meta.json");
    let fg_pts_path = dir.join("example_fg_pts.bin");
    let fg_nrm_path = dir.join("example_fg_nrm.bin");
    if !meta_path.is_file() || !fg_pts_path.is_file() || !fg_nrm_path.is_file() {
        eprintln!("Skipping golden_moge_postprocess_reprojection_parity: .bin fixtures absent");
        return;
    }

    let meta = parse_meta(&meta_path);
    let n = (meta.width * meta.height) as usize;
    let ref_pts = read_f32_vec3_bin(&fg_pts_path, n);
    let ref_nrm = read_f32_vec3_bin(&fg_nrm_path, n);

    let metric_scale = 1.35f32;
    let shift = 0.2f32;
    let mut raw_pts = Vec::with_capacity(n * 3);
    let mut raw_nrm = Vec::with_capacity(n * 3);
    for i in 0..n {
        raw_pts.push(ref_pts[i][0] / metric_scale);
        raw_pts.push(ref_pts[i][1] / metric_scale);
        raw_pts.push(ref_pts[i][2] / metric_scale - shift);
        raw_nrm.extend_from_slice(&ref_nrm[i]);
    }
    let raw_mask = vec![1.0f32; n];

    let (out_pts, out_nrm) = moge_postprocess(
        &raw_pts,
        &raw_nrm,
        &raw_mask,
        (meta.height, meta.width),
        metric_scale,
        (meta.height, meta.width),
        meta.fov_x_deg,
    );

    let rel_errs: Vec<f32> = out_pts
        .xyz
        .iter()
        .zip(ref_pts.iter())
        .map(|(a, b)| (a[2] - b[2]).abs() / b[2].abs().max(1e-4))
        .collect();
    let med_err = median(rel_errs);
    let mean_cos = out_nrm
        .nrm
        .iter()
        .zip(ref_nrm.iter())
        .map(|(a, b)| {
            f64::from(a[0]) * f64::from(b[0])
                + f64::from(a[1]) * f64::from(b[1])
                + f64::from(a[2]) * f64::from(b[2])
        })
        .sum::<f64>()
        / n as f64;
    eprintln!(
        "golden_moge_postprocess_reprojection_parity: med_rel_err={med_err:.8} mean_normal_cos={mean_cos:.8}"
    );

    assert!(med_err <= 0.02, "moge_postprocess med_err={med_err}");
    assert!(mean_cos >= 0.99, "moge_postprocess mean_cos={mean_cos}");
}
