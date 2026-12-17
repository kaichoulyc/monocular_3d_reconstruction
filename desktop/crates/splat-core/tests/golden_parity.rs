use std::path::{Path, PathBuf};

use splat_core::{
    align_moge_background, center_depth, clean_foreground_edge_depth, compute_coverage,
    compute_tilt_border_pad, decontaminate_edge_colors, dilate_inpaint_mask, export_metric_ply,
    is_no_subject, lift_gaussians, merge_gaussians, moge_postprocess, pack_budgeted_scene,
    postprocess_mask, push_in_hole_bg_behind_fg, read_image, Gaussians3D, GrayImage, LiftConfig,
    MaskF32, MaskSettings, NormalMap, PointMap, RgbImage,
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
    splats: usize,
    fg_splats: usize,
    bg_splats: usize,
    depth: f32,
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
        splats: json_field_str(&text, "splats").parse().unwrap(),
        fg_splats: json_field_str(&text, "fg_splats").parse().unwrap(),
        bg_splats: json_field_str(&text, "bg_splats").parse().unwrap(),
        depth: json_field_str(&text, "depth").parse().unwrap(),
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

fn assert_splat_bytes_finite(bytes: &[u8], expected_count: usize) {
    assert_eq!(bytes.len(), expected_count * 32);
    for rec in bytes.as_chunks::<32>().0 {
        for slot in 0..6 {
            let off = slot * 4;
            let val = f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]);
            assert!(val.is_finite(), "non-finite f32 in splat record: {val}");
        }
    }
}

fn assert_ply_valid_and_finite(path: &Path, expected_vertices: usize) {
    let raw = std::fs::read(path).expect("read exported ply");
    let end_marker = b"end_header\n";
    let header_end = raw
        .windows(end_marker.len())
        .position(|w| w == end_marker)
        .expect("end_header in ply")
        + end_marker.len();
    let header = std::str::from_utf8(&raw[..header_end]).expect("ascii ply header");
    assert!(header.starts_with("ply\nformat binary_little_endian 1.0\n"));
    assert!(header.contains(&format!("element vertex {expected_vertices}\n")));

    let body = &raw[header_end..];
    let vertex_bytes = expected_vertices * 14 * 4;
    // 16*f32 extrinsic + 9*f32 intrinsic + 2*u32 image_size + 2*i32 frame + 2*f32 disparity + 1*u8 color_space + 3*u8 version
    let tail_bytes = (16 + 9 + 2 + 2 + 2) * 4 + 1 + 3;
    assert_eq!(body.len(), vertex_bytes + tail_bytes);

    for f_bytes in body[..vertex_bytes].as_chunks::<4>().0 {
        let val = f32::from_le_bytes([f_bytes[0], f_bytes[1], f_bytes[2], f_bytes[3]]);
        assert!(val.is_finite(), "non-finite vertex float in ply: {val}");
    }
    let disp_off = vertex_bytes + (16 + 9 + 2 + 2) * 4;
    for d_idx in 0..2 {
        let off = disp_off + d_idx * 4;
        let d = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
        assert!(d.is_finite(), "non-finite disparity float in ply: {d}");
    }
}

fn make_pinhole_point_map(w: u32, h: u32, focal: f32, z_fn: impl Fn(u32, u32) -> f32) -> PointMap {
    let mut xyz = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let vy = (y as f32 + 0.5 - h as f32 * 0.5) / focal;
        for x in 0..w {
            let ux = (x as f32 + 0.5 - w as f32 * 0.5) / focal;
            let z = z_fn(x, y);
            xyz.push([ux * z, vy * z, z]);
        }
    }
    PointMap {
        width: w,
        height: h,
        xyz,
    }
}

#[test]
fn test_empty_foreground_no_subject_does_not_panic_or_emit_nan() {
    let (w, h) = (32u32, 32u32);
    let focal = 32.0f32;
    let n = (w * h) as usize;
    let rgb = RgbImage {
        width: w,
        height: h,
        data: vec![120; n * 3],
    };
    let zero_alpha = MaskF32 {
        width: w,
        height: h,
        data: vec![0.0; n],
    };
    let ones_alpha = MaskF32 {
        width: w,
        height: h,
        data: vec![1.0; n],
    };
    let pts = make_pinhole_point_map(w, h, focal, |_, _| 3.0);
    let nrm = NormalMap {
        width: w,
        height: h,
        nrm: vec![[0.0, 0.0, -1.0]; n],
    };
    let hole = GrayImage {
        width: w,
        height: h,
        data: vec![0; n],
    };

    let (clean_pts, clean_nrm) = clean_foreground_edge_depth(&pts, &nrm, &zero_alpha);
    let fg_rgb = decontaminate_edge_colors(&rgb, &zero_alpha);
    let fg = lift_gaussians(
        &fg_rgb,
        &zero_alpha,
        &clean_pts,
        &clean_nrm,
        focal,
        None,
        &LiftConfig::default_fg(),
    );
    assert!(fg.means.is_empty());

    let mut bg = lift_gaussians(
        &rgb,
        &ones_alpha,
        &pts,
        &nrm,
        focal,
        None,
        &LiftConfig::default_bg(330_000, (h, w)),
    );
    let cam_xy = (w as f32 / (2.0 * focal), h as f32 / (2.0 * focal));
    push_in_hole_bg_behind_fg(&mut bg, &fg, &hole, cam_xy);
    let merged = merge_gaussians(&fg, &bg);
    assert_eq!(merged.means.len(), n);

    let packed = pack_budgeted_scene(&fg, &bg, 1_000_000, cam_xy, (w, h, focal));
    assert_eq!(packed.splat_count, n);
    assert_splat_bytes_finite(&packed.splat_bytes, packed.splat_count);
    assert!(packed.center_depth.is_finite() && packed.center_depth > 0.0);

    let ply_path = std::env::temp_dir().join("splat_core_empty_fg_test.ply");
    export_metric_ply(&merged, focal, w, h, &ply_path).expect("export_metric_ply");
    assert_ply_valid_and_finite(&ply_path, n);
    let _ = std::fs::remove_file(&ply_path);

    // Also ensure completely empty FG + empty BG does not panic or emit NaN.
    let empty_g = Gaussians3D::default();
    let empty_packed = pack_budgeted_scene(&empty_g, &empty_g, 1000, cam_xy, (w, h, focal));
    assert_eq!(empty_packed.splat_count, 0);
    assert!(empty_packed.splat_bytes.is_empty());
    assert!(empty_packed.center_depth.is_finite());

    let empty_ply_path = std::env::temp_dir().join("splat_core_all_empty_test.ply");
    export_metric_ply(&empty_g, focal, w, h, &empty_ply_path).expect("export empty ply");
    assert_ply_valid_and_finite(&empty_ply_path, 0);
    let _ = std::fs::remove_file(&empty_ply_path);
}

#[test]
fn test_pack_budgeted_scene_ties_draw_bg_before_fg_and_push_in_hole_bg() {
    let fg = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.02, 0.02, 0.005]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[1.0, 0.0, 0.0]],
        opacities: vec![0.9],
    };
    let mut bg = Gaussians3D {
        means: vec![[0.0, 0.0, 2.0]],
        scales: vec![[0.02, 0.02, 0.005]],
        quats: vec![[1.0, 0.0, 0.0, 0.0]],
        colors_lin: vec![[0.0, 0.0, 1.0]],
        opacities: vec![0.9],
    };

    // On equal-distance tie, BG record precedes FG record in packed .splat bytes.
    let tied = pack_budgeted_scene(&fg, &bg, 10, (1.0, 1.0), (32, 32, 32.0));
    assert_eq!(tied.splat_count, 2);
    let r0 = &tied.splat_bytes[0..32];
    let r1 = &tied.splat_bytes[32..64];
    assert!(r0[26] > 200 && r0[24] < 50, "record 0 must be blue BG");
    assert!(r1[24] > 200 && r1[26] < 50, "record 1 must be red FG");

    // In-hole BG at Z=2.0 is pushed behind FG (far_z = 2.0 * 1.05 = 2.1),
    // while outside-frame BG stays at Z=2.0.
    bg.means.push([-3.6, -3.6, 2.0]);
    bg.scales.push([0.02, 0.02, 0.005]);
    bg.quats.push([1.0, 0.0, 0.0, 0.0]);
    bg.colors_lin.push([0.0, 1.0, 0.0]);
    bg.opacities.push(0.9);

    let mut hole_mask = GrayImage {
        width: 32,
        height: 32,
        data: vec![0; 32 * 32],
    };
    for y in 10..22 {
        for x in 10..22 {
            hole_mask.data[y * 32 + x] = 255;
        }
    }

    push_in_hole_bg_behind_fg(&mut bg, &fg, &hole_mask, (1.0, 1.0));
    assert!(
        bg.means[0][2] >= 2.1 - 1e-4,
        "in-hole BG z={}",
        bg.means[0][2]
    );
    assert!(
        (bg.means[1][2] - 2.0).abs() < 1e-6,
        "outside BG moved unexpectedly"
    );
}

#[test]
fn test_lifting_and_export_metric_ply_roundtrip_parity() {
    // Verify clean_foreground_edge_depth, grazing stretch, opacity overlap, and PLY metric export.
    let (w, h) = (32u32, 32u32);
    let focal = 40.0f32;
    let n = (w * h) as usize;
    let mut rgb = RgbImage {
        width: w,
        height: h,
        data: vec![0; n * 3],
    };
    let mut alpha = MaskF32 {
        width: w,
        height: h,
        data: vec![0.0; n],
    };
    let mut pts = PointMap {
        width: w,
        height: h,
        xyz: vec![[0.2, -0.1, 10.0]; n],
    };
    let mut nrm = NormalMap {
        width: w,
        height: h,
        nrm: vec![[0.0, 0.0, -1.0]; n],
    };
    for y in 8..24 {
        for x in 8..24 {
            let idx = (y * w + x) as usize;
            alpha.data[idx] = 1.0;
            rgb.data[idx * 3] = 200;
            rgb.data[idx * 3 + 1] = 100;
            rgb.data[idx * 3 + 2] = 50;
        }
    }
    // Flying rim at y=7, x=8..24 with Z=25.0 and soft alpha=0.25.
    for x in 8..24 {
        let idx = (7 * w + x) as usize;
        alpha.data[idx] = 0.25;
        pts.xyz[idx] = [0.5, -0.25, 25.0];
        nrm.nrm[idx] = [1.0, 0.0, 0.0];
    }

    let (clean_pts, clean_nrm) = clean_foreground_edge_depth(&pts, &nrm, &alpha);
    let rim_idx = (7 * w + 12) as usize;
    assert!((clean_pts.xyz[rim_idx][2] - 10.0).abs() < 1e-4);
    assert!((clean_pts.xyz[rim_idx][0] / clean_pts.xyz[rim_idx][2] - 0.5 / 25.0).abs() < 1e-5);
    assert!((clean_nrm.nrm[rim_idx][2] + 1.0).abs() < 1e-5);

    let decontam = decontaminate_edge_colors(&rgb, &alpha);
    let solid_idx = (16 * w + 16) as usize;
    assert_eq!(
        &decontam.data[solid_idx * 3..solid_idx * 3 + 3],
        &rgb.data[solid_idx * 3..solid_idx * 3 + 3]
    );

    let cfg = LiftConfig::default_fg();
    let lifted = lift_gaussians(&decontam, &alpha, &clean_pts, &clean_nrm, focal, None, &cfg);
    assert!(!lifted.means.is_empty());
    // Soft rim pixel at y=7, x=8 is the first valid pixel in row-major order.
    let expected_soft = 1.0 - (1.0_f32 - 0.25).powf(1.0 / cfg.opacity_overlap);
    assert!((lifted.opacities[0] - expected_soft).abs() < 1e-5);

    let ply_path = std::env::temp_dir().join("splat_core_roundtrip_test.ply");
    export_metric_ply(&lifted, focal, w, h, &ply_path).expect("export roundtrip ply");
    assert_ply_valid_and_finite(&ply_path, lifted.means.len());
    let _ = std::fs::remove_file(&ply_path);

    // Non-square grazing stretch + metric PLY unprojection parity (floor vs wall).
    let (gw, gh) = (24u32, 12u32);
    let gn = (gw * gh) as usize;
    let g_rgb = RgbImage {
        width: gw,
        height: gh,
        data: vec![200; gn * 3],
    };
    let mut g_alpha = MaskF32 {
        width: gw,
        height: gh,
        data: vec![0.0; gn],
    };
    let mut g_pts = PointMap {
        width: gw,
        height: gh,
        xyz: vec![[0.0, 0.0, 0.0]; gn],
    };
    let mut g_nrm = NormalMap {
        width: gw,
        height: gh,
        nrm: vec![[0.0, 0.0, -1.0]; gn],
    };
    let floor_i = (2 * gw + 2) as usize;
    g_alpha.data[floor_i] = 1.0;
    g_pts.xyz[floor_i] = [0.0, 0.5, 2.0];
    g_nrm.nrm[floor_i] = [0.0, -1.0, 0.0];
    let wall_i = (5 * gw + 5) as usize;
    g_alpha.data[wall_i] = 1.0;
    g_pts.xyz[wall_i] = [0.0, 0.0, 2.0];
    g_nrm.nrm[wall_i] = [0.0, 0.0, -1.0];

    let g_cfg = LiftConfig {
        max_long_edge: 4096,
        alpha_threshold: 0.02,
        radius_factor: 1.3,
        normal_thickness: 0.15,
        max_grazing_stretch: 4.0,
        opacity_overlap: 1.0,
    };
    let g_lifted = lift_gaussians(&g_rgb, &g_alpha, &g_pts, &g_nrm, focal, None, &g_cfg);
    assert_eq!(g_lifted.means.len(), 2);

    let g_ply = std::env::temp_dir().join("splat_core_grazing_ply_test.ply");
    export_metric_ply(&g_lifted, focal, gw, gh, &g_ply).expect("export grazing ply");
    let raw = std::fs::read(&g_ply).expect("read grazing ply");
    let _ = std::fs::remove_file(&g_ply);
    let end = b"end_header\n";
    let hdr_end = raw.windows(end.len()).position(|w| w == end).unwrap() + end.len();
    let r_xy = (2.0_f32 / (2.0 * focal)) * g_cfg.radius_factor;
    let r_z = r_xy * g_cfg.normal_thickness;

    let read_scales = |v_idx: usize| -> [f32; 3] {
        let base = hdr_end + v_idx * 14 * 4;
        let mut s = [0, 1, 2].map(|k| {
            let off = base + (7 + k) * 4;
            f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()).exp()
        });
        s.sort_by(|a, b| b.total_cmp(a));
        s
    };
    let floor_s = read_scales(0);
    let wall_s = read_scales(1);
    assert!(
        (floor_s[0] - 4.0 * r_xy).abs() < 1e-4,
        "floor_s={floor_s:?}"
    );
    assert!((floor_s[1] - r_xy).abs() < 1e-4, "floor_s={floor_s:?}");
    assert!((floor_s[2] - r_z).abs() < 1e-4, "floor_s={floor_s:?}");
    assert!((wall_s[0] - r_xy).abs() < 1e-4, "wall_s={wall_s:?}");
    assert!((wall_s[1] - r_xy).abs() < 1e-4, "wall_s={wall_s:?}");
    assert!((wall_s[2] - r_z).abs() < 1e-4, "wall_s={wall_s:?}");
}

#[test]
fn golden_task5_example_lifting_pack_and_ply_parity() {
    let dir = fixtures_dir();
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..");
    let webp_path = repo_root.join("web").join("assets").join("example.webp");
    let required = [
        "example_splat_meta.json",
        "example_mask.bin",
        "example_inpainted_rgb.bin",
        "example_fg_pts.bin",
        "example_fg_nrm.bin",
        "example_aligned_pts.bin",
        "example_aligned_nrm.bin",
    ];
    if !webp_path.is_file() || required.iter().any(|name| !dir.join(name).is_file()) {
        eprintln!("Skipping golden_task5_example_lifting_pack_and_ply_parity: fixtures absent");
        return;
    }

    let meta = parse_meta(&dir.join("example_splat_meta.json"));
    let (src_rgb, focal) = read_image(&webp_path).expect("read example.webp");
    assert_eq!((src_rgb.width, src_rgb.height), (meta.width, meta.height));
    assert!((focal - meta.focal_px).abs() < 1e-3);

    let n = (meta.width * meta.height) as usize;
    let ext_n = (meta.ext_width * meta.ext_height) as usize;
    let mask = GrayImage {
        width: meta.width,
        height: meta.height,
        data: read_u8_bin(&dir.join("example_mask.bin"), n),
    };
    let alpha = postprocess_mask(&mask, &MaskSettings::default());
    let hole_mask = dilate_inpaint_mask(&alpha);

    let bg_rgb = RgbImage {
        width: meta.ext_width,
        height: meta.ext_height,
        data: read_u8_bin(&dir.join("example_inpainted_rgb.bin"), ext_n * 3),
    };
    let bg_alpha = MaskF32 {
        width: meta.ext_width,
        height: meta.ext_height,
        data: vec![1.0; ext_n],
    };
    let bg_pts = PointMap {
        width: meta.ext_width,
        height: meta.ext_height,
        xyz: read_f32_vec3_bin(&dir.join("example_aligned_pts.bin"), ext_n),
    };
    let bg_nrm = NormalMap {
        width: meta.ext_width,
        height: meta.ext_height,
        nrm: read_f32_vec3_bin(&dir.join("example_aligned_nrm.bin"), ext_n),
    };

    let limit = 1_000_000usize;
    let bg_budget = limit - ((limit as f64) * 0.67).round_ties_even() as usize;
    let bg_cfg = LiftConfig::default_bg(bg_budget, (meta.ext_height, meta.ext_width));
    let mut bg_g = lift_gaussians(
        &bg_rgb,
        &bg_alpha,
        &bg_pts,
        &bg_nrm,
        focal,
        Some((meta.width as f32, meta.height as f32)),
        &bg_cfg,
    );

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
    let (clean_pts, clean_nrm) = clean_foreground_edge_depth(&fg_pts, &fg_nrm, &alpha);
    let fg_rgb = decontaminate_edge_colors(&src_rgb, &alpha);
    let fg_budget = limit.min(
        (((limit as f64) * 0.67).round_ties_even() as usize)
            .max(limit.saturating_sub(bg_g.means.len())),
    );
    let fg_cfg = LiftConfig::default_fg().budget_fg(&alpha, fg_budget.max(1));
    let fg_g = lift_gaussians(
        &fg_rgb, &alpha, &clean_pts, &clean_nrm, focal, None, &fg_cfg,
    );

    let cam_xy = (
        meta.width as f32 / (2.0 * focal),
        meta.height as f32 / (2.0 * focal),
    );
    push_in_hole_bg_behind_fg(&mut bg_g, &fg_g, &hole_mask, cam_xy);
    let merged = merge_gaussians(&fg_g, &bg_g);
    let packed = pack_budgeted_scene(
        &fg_g,
        &bg_g,
        limit,
        cam_xy,
        (meta.width, meta.height, focal),
    );

    let zs: Vec<f32> = packed
        .splat_bytes
        .as_chunks::<32>()
        .0
        .iter()
        .map(|rec| f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]))
        .collect();
    let med_z = median(zs);
    let c_depth = center_depth(&packed.splat_bytes, med_z);
    eprintln!(
        "golden_task5_example_lifting_pack_and_ply_parity: fg={} (ref={}) bg={} (ref={}) total={} (ref={}) med_z={med_z:.6} (ref={:.6}) center_depth={c_depth:.6}",
        fg_g.means.len(),
        meta.fg_splats,
        bg_g.means.len(),
        meta.bg_splats,
        packed.splat_count,
        meta.splats,
        meta.depth
    );

    assert_eq!(bg_g.means.len(), meta.bg_splats);
    assert_eq!(fg_g.means.len(), meta.fg_splats);
    assert_eq!(packed.splat_count, meta.splats);
    assert_splat_bytes_finite(&packed.splat_bytes, packed.splat_count);
    assert!(
        (med_z - meta.depth).abs() <= 1e-3,
        "med_z={med_z} vs {}",
        meta.depth
    );
    assert!((packed.center_depth - c_depth).abs() <= 1e-6);
    assert!(packed.center_depth.is_finite() && packed.center_depth > 0.0);

    let ply_path = std::env::temp_dir().join("splat_core_golden_example.ply");
    export_metric_ply(&merged, focal, meta.width, meta.height, &ply_path)
        .expect("export golden ply");
    assert_ply_valid_and_finite(&ply_path, merged.means.len());
    let _ = std::fs::remove_file(&ply_path);
}
