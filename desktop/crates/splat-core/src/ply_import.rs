//! Binary little-endian and ASCII 3DGS `.ply` importer (SH0–SH3) and unified scene file loader.

use std::fs;
use std::path::Path;

use crate::bg_align::percentile_f64;
use crate::image_io::CoreError;
use crate::spv1::{
    convert_splat_bytes_to_spv1, pack_raw_to_spv1, parse_spv1_bytes, sh0_to_srgb, RawSpv1Input,
    Spv1Scene, DEFAULT_SPV1_LIMIT,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    BinaryLe,
    Ascii,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyType {
    Float,
    Double,
    Int,
    Uint,
    Short,
    Ushort,
    Char,
    Uchar,
}

impl PlyType {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "float" | "float32" => Some(Self::Float),
            "double" | "float64" => Some(Self::Double),
            "int" | "int32" => Some(Self::Int),
            "uint" | "uint32" => Some(Self::Uint),
            "short" | "int16" => Some(Self::Short),
            "ushort" | "uint16" => Some(Self::Ushort),
            "char" | "int8" => Some(Self::Char),
            "uchar" | "uint8" => Some(Self::Uchar),
            _ => None,
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Float | Self::Int | Self::Uint => 4,
            Self::Double => 8,
            Self::Short | Self::Ushort => 2,
            Self::Char | Self::Uchar => 1,
        }
    }

    fn read_le_f32(self, slice: &[u8]) -> f32 {
        match self {
            Self::Float => f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
            Self::Double => f64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]) as f32,
            Self::Int => i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f32,
            Self::Uint => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f32,
            Self::Short => i16::from_le_bytes([slice[0], slice[1]]) as f32,
            Self::Ushort => u16::from_le_bytes([slice[0], slice[1]]) as f32,
            Self::Char => slice[0] as i8 as f32,
            Self::Uchar => f32::from(slice[0]),
        }
    }
}

#[derive(Debug, Clone)]
struct PlyProperty {
    name: String,
    ty: PlyType,
    offset: usize,
}

#[derive(Debug, Clone)]
struct PlyElement {
    name: String,
    count: usize,
    stride: usize,
    props: Vec<PlyProperty>,
}

impl PlyElement {
    fn find_prop(&self, name: &str) -> Option<&PlyProperty> {
        self.props.iter().find(|p| p.name == name)
    }
}

fn parse_ply_header(data: &[u8]) -> Result<(PlyFormat, Vec<PlyElement>, usize), CoreError> {
    let marker = b"end_header";
    let search_len = data.len().min(65536);
    let header_slice = &data[..search_len];
    let pos = header_slice
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or_else(|| CoreError::InvalidInput("PLY header missing end_header".into()))?;
    let mut body_offset = pos + marker.len();
    if data.get(body_offset) == Some(&b'\r') {
        body_offset += 1;
    }
    if data.get(body_offset) == Some(&b'\n') {
        body_offset += 1;
    }
    let header_text = std::str::from_utf8(&data[..pos])
        .map_err(|e| CoreError::InvalidInput(format!("PLY header is not UTF-8: {e}")))?;

    let mut format = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    for line in header_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "ply" || trimmed.starts_with("comment ") {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        match parts.next() {
            Some("format") => match parts.next() {
                Some("binary_little_endian") => format = Some(PlyFormat::BinaryLe),
                Some("ascii") => format = Some(PlyFormat::Ascii),
                Some(other) => {
                    return Err(CoreError::InvalidInput(format!(
                        "unsupported PLY format: {other}"
                    )));
                }
                None => return Err(CoreError::InvalidInput("malformed PLY format line".into())),
            },
            Some("element") => {
                let name = parts
                    .next()
                    .ok_or_else(|| CoreError::InvalidInput("PLY element missing name".into()))?
                    .to_string();
                let count = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| CoreError::InvalidInput("PLY element missing count".into()))?;
                elements.push(PlyElement {
                    name,
                    count,
                    stride: 0,
                    props: Vec::new(),
                });
            }
            Some("property") => {
                let Some(el) = elements.last_mut() else {
                    continue;
                };
                let ty_str = parts
                    .next()
                    .ok_or_else(|| CoreError::InvalidInput("PLY property missing type".into()))?;
                if ty_str == "list" {
                    return Err(CoreError::InvalidInput(
                        "PLY list properties are not supported for 3DGS import".into(),
                    ));
                }
                let ty = PlyType::from_name(ty_str).ok_or_else(|| {
                    CoreError::InvalidInput(format!("unsupported PLY property type: {ty_str}"))
                })?;
                let name = parts
                    .next()
                    .ok_or_else(|| CoreError::InvalidInput("PLY property missing name".into()))?
                    .to_string();
                let offset = el.stride;
                el.stride += ty.byte_size();
                el.props.push(PlyProperty { name, ty, offset });
            }
            _ => {}
        }
    }

    let fmt =
        format.ok_or_else(|| CoreError::InvalidInput("PLY header missing format line".into()))?;
    Ok((fmt, elements, body_offset))
}

fn sigmoid(x: f32) -> f32 {
    let c = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

fn rest_count_for_degree(degree: u8) -> usize {
    match degree {
        1 => 3,
        2 => 8,
        3 => 15,
        _ => 0,
    }
}

pub(crate) fn infer_camera_framing(
    xyz: &[[f32; 3]],
    meta_cam: Option<(u32, u32, f32)>,
) -> (u32, u32, f32, bool) {
    if let Some((w, h, f)) = meta_cam {
        if w > 0 && h > 0 && f.is_finite() && f > 0.0 {
            return (w, h, f, false);
        }
    }
    if xyz.is_empty() {
        return (1280, 720, 1280.0, false);
    }
    let pos_z = xyz
        .iter()
        .filter(|p| p[2].is_finite() && p[2] > 0.0)
        .count();
    let default_free = pos_z * 20 < xyz.len() * 19; // >5% behind camera => world-space
    if default_free {
        return (1280, 720, 1000.0, true);
    }

    let stride = (xyz.len() / 100_000).max(1);
    let mut tan_x = Vec::new();
    let mut tan_y = Vec::new();
    for p in xyz.iter().step_by(stride) {
        if p[2].is_finite() && p[2] > 1e-3 && p[0].is_finite() && p[1].is_finite() {
            tan_x.push((p[0].abs() / p[2]).min(4.0));
            tan_y.push((p[1].abs() / p[2]).min(4.0));
        }
    }
    if tan_x.is_empty() {
        return (1280, 720, 1280.0, false);
    }
    let half_tx = percentile_f64(&tan_x, 98.0).clamp(0.05, 2.5);
    let half_ty = percentile_f64(&tan_y, 98.0).clamp(0.05, 2.5);
    let aspect = (half_tx / half_ty).clamp(0.5, 2.0);
    let long_edge = 1280.0_f64;
    let (w, h) = if aspect >= 1.0 {
        (
            long_edge.round() as u32,
            (long_edge / aspect).round() as u32,
        )
    } else {
        (
            (long_edge * aspect).round() as u32,
            long_edge.round() as u32,
        )
    };
    let focal = (0.5 * f64::from(w) / half_tx).clamp(150.0, 20_000.0) as f32;
    (w.max(16), h.max(16), focal, false)
}

/// Import a binary little-endian or ASCII 3DGS `.ply` buffer into an [`Spv1Scene`].
pub fn import_ply_bytes_to_spv1(data: &[u8], limit: usize) -> Result<Spv1Scene, CoreError> {
    let (fmt, elements, body_offset) = parse_ply_header(data)?;
    let vertex = elements
        .iter()
        .find(|e| e.name == "vertex")
        .ok_or_else(|| CoreError::InvalidInput("PLY missing vertex element".into()))?;
    let count = vertex.count;
    if count == 0 {
        return Err(CoreError::InvalidInput("PLY contains zero vertices".into()));
    }

    let req = |name: &str| -> Result<&PlyProperty, CoreError> {
        vertex
            .find_prop(name)
            .ok_or_else(|| CoreError::InvalidInput(format!("PLY missing property '{name}'")))
    };
    let px_p = req("x")?;
    let py_p = req("y")?;
    let pz_p = req("z")?;
    let dc0_p = req("f_dc_0")?;
    let dc1_p = req("f_dc_1")?;
    let dc2_p = req("f_dc_2")?;
    let op_p = req("opacity")?;
    let s0_p = req("scale_0")?;
    let s1_p = req("scale_1")?;
    let s2_p = req("scale_2")?;
    let r0_p = req("rot_0")?;
    let r1_p = req("rot_1")?;
    let r2_p = req("rot_2")?;
    let r3_p = req("rot_3")?;

    let mut sh_degree: u8 = 0;
    for cand in [3u8, 2, 1] {
        let need = rest_count_for_degree(cand) * 3;
        if (0..need).all(|i| vertex.find_prop(&format!("f_rest_{i}")).is_some()) {
            sh_degree = cand;
            break;
        }
    }
    let k_rest = rest_count_for_degree(sh_degree);
    let mut rest_props: Vec<&PlyProperty> = Vec::with_capacity(k_rest * 3);
    for i in 0..(k_rest * 3) {
        if let Some(p) = vertex.find_prop(&format!("f_rest_{i}")) {
            rest_props.push(p);
        }
    }

    let mut xyz = Vec::with_capacity(count);
    let mut log_scales = Vec::with_capacity(count);
    let mut quats_wxyz = Vec::with_capacity(count);
    let mut dc_srgb = Vec::with_capacity(count);
    let mut opacities = Vec::with_capacity(count);
    let mut sh_rest = if sh_degree > 0 {
        Some(Vec::with_capacity(count))
    } else {
        None
    };

    let mut meta_cam: Option<(u32, u32, f32)> = None;

    match fmt {
        PlyFormat::BinaryLe => {
            let v_bytes = count
                .checked_mul(vertex.stride)
                .ok_or_else(|| CoreError::InvalidInput("PLY vertex buffer overflow".into()))?;
            let end = body_offset
                .checked_add(v_bytes)
                .ok_or_else(|| CoreError::InvalidInput("PLY body offset overflow".into()))?;
            if data.len() < end {
                return Err(CoreError::InvalidInput("PLY vertex data truncated".into()));
            }
            for i in 0..count {
                let row =
                    &data[body_offset + i * vertex.stride..body_offset + (i + 1) * vertex.stride];
                let rd = |p: &PlyProperty| p.ty.read_le_f32(&row[p.offset..]);
                xyz.push([rd(px_p), rd(py_p), rd(pz_p)]);
                dc_srgb.push(sh0_to_srgb([rd(dc0_p), rd(dc1_p), rd(dc2_p)]));
                opacities.push(sigmoid(rd(op_p)));
                log_scales.push([rd(s0_p), rd(s1_p), rd(s2_p)]);
                quats_wxyz.push([rd(r0_p), rd(r1_p), rd(r2_p), rd(r3_p)]);
                if let Some(ref mut rest_vec) = sh_rest {
                    let mut entry = [[0.0_f32; 3]; 15];
                    // Channel-major [R_0..R_{k-1}, G_0..G_{k-1}, B_0..B_{k-1}] -> basis-major.
                    for ch in 0..3 {
                        for k in 0..k_rest {
                            entry[k][ch] = rd(rest_props[ch * k_rest + k]);
                        }
                    }
                    rest_vec.push(entry);
                }
            }

            // Parse optional Splat Studio intrinsic/image_size supplemental elements.
            let mut cursor = end;
            let mut intrinsic_f = None;
            let mut img_wh = None;
            for el in &elements {
                if el.name == "vertex" {
                    continue;
                }
                let el_len = el.count.saturating_mul(el.stride);
                if data.len() < cursor + el_len {
                    break;
                }
                if el.name == "intrinsic" && el.count == 9 && el.props.len() == 1 {
                    let p = &el.props[0];
                    intrinsic_f = Some(p.ty.read_le_f32(&data[cursor..]));
                } else if el.name == "image_size" && el.count == 2 && el.props.len() == 1 {
                    let p = &el.props[0];
                    let w = p.ty.read_le_f32(&data[cursor..]) as u32;
                    let h = p.ty.read_le_f32(&data[cursor + el.stride..]) as u32;
                    img_wh = Some((w, h));
                }
                cursor += el_len;
            }
            if let (Some(f), Some((w, h))) = (intrinsic_f, img_wh) {
                meta_cam = Some((w, h, f));
            }
        }
        PlyFormat::Ascii => {
            let text = std::str::from_utf8(&data[body_offset..])
                .map_err(|e| CoreError::InvalidInput(format!("ASCII PLY is not UTF-8: {e}")))?;
            let idx_of = |name: &str| {
                vertex
                    .props
                    .iter()
                    .position(|p| p.name == name)
                    .unwrap_or(0)
            };
            let ix = idx_of("x");
            let iy = idx_of("y");
            let iz = idx_of("z");
            let idc = [idx_of("f_dc_0"), idx_of("f_dc_1"), idx_of("f_dc_2")];
            let iop = idx_of("opacity");
            let isc = [idx_of("scale_0"), idx_of("scale_1"), idx_of("scale_2")];
            let irq = [
                idx_of("rot_0"),
                idx_of("rot_1"),
                idx_of("rot_2"),
                idx_of("rot_3"),
            ];
            let rest_idxs: Vec<usize> = (0..(k_rest * 3))
                .map(|i| idx_of(&format!("f_rest_{i}")))
                .collect();

            for line in text.lines().take(count) {
                let vals: Vec<f32> = line
                    .split_whitespace()
                    .filter_map(|t| t.parse::<f32>().ok())
                    .collect();
                if vals.len() < vertex.props.len() {
                    return Err(CoreError::InvalidInput(
                        "ASCII PLY vertex row truncated".into(),
                    ));
                }
                xyz.push([vals[ix], vals[iy], vals[iz]]);
                dc_srgb.push(sh0_to_srgb([vals[idc[0]], vals[idc[1]], vals[idc[2]]]));
                opacities.push(sigmoid(vals[iop]));
                log_scales.push([vals[isc[0]], vals[isc[1]], vals[isc[2]]]);
                quats_wxyz.push([vals[irq[0]], vals[irq[1]], vals[irq[2]], vals[irq[3]]]);
                if let Some(ref mut rest_vec) = sh_rest {
                    let mut entry = [[0.0_f32; 3]; 15];
                    for ch in 0..3 {
                        for k in 0..k_rest {
                            entry[k][ch] = vals[rest_idxs[ch * k_rest + k]];
                        }
                    }
                    rest_vec.push(entry);
                }
            }
            if xyz.len() != count {
                return Err(CoreError::InvalidInput(
                    "ASCII PLY vertex count mismatch".into(),
                ));
            }
        }
    }

    let (width, height, focal, default_free_camera) = infer_camera_framing(&xyz, meta_cam);
    pack_raw_to_spv1(RawSpv1Input {
        xyz,
        log_scales,
        quats_wxyz,
        dc_srgb,
        opacities,
        sh_rest,
        sh_degree,
        ewa_filter: if sh_degree > 0 { 0.3 } else { 0.15 },
        antialiased: true,
        allow_negative_z: default_free_camera,
        width,
        height,
        focal,
        default_free_camera,
        limit: if limit == 0 {
            DEFAULT_SPV1_LIMIT
        } else {
            limit
        },
    })
}

/// Import a `.spv1`, `.ply`, or `.splat` file from disk into an [`Spv1Scene`].
pub fn import_scene_file(path: &Path, limit: usize) -> Result<Spv1Scene, CoreError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = fs::read(path)?;
    match ext.as_str() {
        "spv1" => parse_spv1_bytes(&bytes),
        "ply" => import_ply_bytes_to_spv1(&bytes, limit),
        "splat" => convert_splat_bytes_to_spv1(&bytes, 1280, 720, 1280.0),
        _ => Err(CoreError::InvalidInput(format!(
            "unsupported scene file extension '.{ext}' (expected .ply, .splat, or .spv1)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifting::Gaussians3D;
    use crate::ply::export_metric_ply;

    #[test]
    fn test_roundtrip_export_metric_ply_and_import() {
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 3.0], [0.4, -0.2, 5.0]],
            scales: vec![[0.05, 0.03, 0.01], [0.08, 0.04, 0.02]],
            quats: vec![[1.0, 0.0, 0.0, 0.0], [0.9239, 0.3827, 0.0, 0.0]],
            colors_lin: vec![[0.6, 0.4, 0.2], [0.1, 0.8, 0.5]],
            opacities: vec![0.9, 0.75],
        };
        let path = std::env::temp_dir().join("splat_core_ply_import_rt.ply");
        export_metric_ply(&g, 800.0, 640, 480, &path).unwrap();
        let spv = import_scene_file(&path, DEFAULT_SPV1_LIMIT).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(spv.count, 2);
        assert_eq!((spv.width, spv.height), (640, 480));
        assert!((spv.focal - 800.0).abs() < 1e-3);
        assert!(!spv.default_free_camera);
        assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
    }

    #[test]
    fn test_import_sh3_and_negative_z_ply() {
        let mut header = String::from(
            "ply\nformat binary_little_endian 1.0\nelement vertex 2\n\
             property float x\nproperty float y\nproperty float z\n\
             property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
        );
        for i in 0..45 {
            header.push_str(&format!("property float f_rest_{i}\n"));
        }
        header.push_str(
            "property float opacity\n\
             property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
             property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
             end_header\n",
        );
        let mut bytes = header.into_bytes();
        for z in [-2.0_f32, -4.0_f32] {
            let mut vals = vec![0.0_f32; 6 + 45 + 1 + 3 + 4];
            vals[2] = z;
            vals[6] = 0.25; // f_rest_0
            vals[51] = 2.0; // opacity logit
            vals[52] = -2.0;
            vals[53] = -2.0;
            vals[54] = -2.0;
            vals[55] = 1.0; // rot_0 = w
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let spv = import_ply_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert_eq!(spv.sh_degree, 3);
        assert_eq!(spv.sh_bands.len(), 3);
        assert!(spv.default_free_camera);
        assert!(spv.sh_scales[0] > 0.2);
    }
}
