//! Binary little-endian and ASCII 3DGS `.ply` importer (SH0–SH3) and unified scene file loader.

use std::fs;
use std::path::Path;

use crate::image_io::CoreError;
use crate::math::percentile_f64;
use crate::spv1::{
    import_splat_bytes_to_spv1, pack_raw_to_spv1, parse_spv1_bytes, sh0_to_srgb, RawSpv1Input,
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
    has_list: bool,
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
                    has_list: false,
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
                    if el.name == "vertex" {
                        return Err(CoreError::InvalidInput(
                            "PLY list properties are not supported on vertex element".into(),
                        ));
                    }
                    let _count_ty = parts.next();
                    let _item_ty = parts.next();
                    el.has_list = true;
                    continue;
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
    opacities: Option<&[f32]>,
    meta_cam: Option<(u32, u32, f32)>,
) -> (u32, u32, f32, bool) {
    if let Some((w, h, f)) = meta_cam {
        if w > 0 && h > 0 && f.is_finite() && f > 0.0 {
            return (w, h, f, false);
        }
    }
    let finite_count = xyz
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        .count();
    if finite_count == 0 {
        return (1280, 720, 1280.0, false);
    }
    let pos_z = xyz
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > 0.0)
        .count();
    let default_free = pos_z * 10 < finite_count * 9; // <90% in front of camera => world-space
    if default_free {
        return (1280, 960, 1000.0, true);
    }

    let stride = (xyz.len() / 100_000).max(1);
    let mut u_vals = Vec::new();
    let mut v_vals = Vec::new();
    let collect_uv = |filter_opacity: bool, u_out: &mut Vec<f32>, v_out: &mut Vec<f32>| {
        for (i, p) in xyz.iter().enumerate().step_by(stride) {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > 1e-3) {
                continue;
            }
            if filter_opacity {
                let opaque = opacities
                    .and_then(|o| o.get(i).copied())
                    .is_some_and(|o| o.is_finite() && o >= 0.1);
                if !opaque {
                    continue;
                }
            }
            u_out.push(p[0] / p[2]);
            v_out.push(p[1] / p[2]);
        }
    };

    if opacities.is_some() {
        collect_uv(true, &mut u_vals, &mut v_vals);
    }
    if u_vals.is_empty() {
        collect_uv(false, &mut u_vals, &mut v_vals);
    }
    if u_vals.is_empty() {
        return (1280, 720, 1280.0, false);
    }

    let tan_x = percentile_f64(&u_vals, 5.0)
        .abs()
        .max(percentile_f64(&u_vals, 95.0).abs())
        .clamp(0.05, 1.5);
    let tan_y = percentile_f64(&v_vals, 5.0)
        .abs()
        .max(percentile_f64(&v_vals, 95.0).abs())
        .clamp(0.05, 1.5);
    let aspect = (tan_x / tan_y).clamp(0.35, 3.0);
    let long_edge = 1280.0_f64;
    let (w, h) = if aspect >= 1.0 {
        (
            long_edge.round() as u32,
            (long_edge / aspect).round().max(64.0) as u32,
        )
    } else {
        (
            (long_edge * aspect).round().max(64.0) as u32,
            long_edge.round() as u32,
        )
    };
    let focal = (0.5 * f64::from(w) / tan_x).clamp(150.0, 20_000.0) as f32;
    (w.max(16), h.max(16), focal, false)
}

fn read_le_camera_meta_element(
    el: &PlyElement,
    slice: &[u8],
    intrinsic_f: &mut Option<f32>,
    img_wh: &mut Option<(u32, u32)>,
) {
    if el.name == "intrinsic" && el.count == 9 && el.props.len() == 1 {
        let p = &el.props[0];
        *intrinsic_f = Some(p.ty.read_le_f32(&slice[p.offset..]));
    } else if el.name == "image_size" && el.count == 2 && el.props.len() == 1 {
        let p = &el.props[0];
        let w = p.ty.read_le_f32(&slice[p.offset..]) as u32;
        let h = p.ty.read_le_f32(&slice[el.stride + p.offset..]) as u32;
        *img_wh = Some((w, h));
    }
}

/// Import a binary little-endian or ASCII 3DGS `.ply` buffer into an [`Spv1Scene`].
pub fn import_ply_bytes_to_spv1(data: &[u8], limit: usize) -> Result<Spv1Scene, CoreError> {
    let (fmt, elements, body_offset) = parse_ply_header(data)?;
    let vertex_idx = elements
        .iter()
        .position(|e| e.name == "vertex")
        .ok_or_else(|| CoreError::InvalidInput("PLY missing vertex element".into()))?;
    for el in &elements[..vertex_idx] {
        if el.has_list && el.count > 0 {
            return Err(CoreError::InvalidInput(format!(
                "PLY non-empty list element '{}' before vertex is not supported",
                el.name
            )));
        }
    }
    let vertex = &elements[vertex_idx];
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

    let mut intrinsic_f = None;
    let mut img_wh = None;

    match fmt {
        PlyFormat::BinaryLe => {
            let mut cursor = body_offset;
            for el in &elements[..vertex_idx] {
                let el_len = el.count.checked_mul(el.stride).ok_or_else(|| {
                    CoreError::InvalidInput("PLY preceding element size overflow".into())
                })?;
                let next = cursor.checked_add(el_len).ok_or_else(|| {
                    CoreError::InvalidInput("PLY preceding element offset overflow".into())
                })?;
                if data.len() < next {
                    return Err(CoreError::InvalidInput(
                        "PLY preceding element data truncated".into(),
                    ));
                }
                read_le_camera_meta_element(el, &data[cursor..next], &mut intrinsic_f, &mut img_wh);
                cursor = next;
            }

            let v_bytes = count
                .checked_mul(vertex.stride)
                .ok_or_else(|| CoreError::InvalidInput("PLY vertex buffer overflow".into()))?;
            let end = cursor
                .checked_add(v_bytes)
                .ok_or_else(|| CoreError::InvalidInput("PLY body offset overflow".into()))?;
            if data.len() < end {
                return Err(CoreError::InvalidInput("PLY vertex data truncated".into()));
            }
            for i in 0..count {
                let row = &data[cursor + i * vertex.stride..cursor + (i + 1) * vertex.stride];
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

            cursor = end;
            for el in &elements[vertex_idx + 1..] {
                if el.has_list {
                    if el.count > 0 {
                        break;
                    }
                    continue;
                }
                let Some(el_len) = el.count.checked_mul(el.stride) else {
                    break;
                };
                let Some(next) = cursor.checked_add(el_len) else {
                    break;
                };
                if data.len() < next {
                    break;
                }
                read_le_camera_meta_element(el, &data[cursor..next], &mut intrinsic_f, &mut img_wh);
                cursor = next;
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

            let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());

            let parse_ascii_meta = |el: &PlyElement,
                                    lines: &mut dyn Iterator<Item = &str>,
                                    intrinsic_f: &mut Option<f32>,
                                    img_wh: &mut Option<(u32, u32)>,
                                    required: bool|
             -> Result<(), CoreError> {
                if el.name == "intrinsic" && el.count == 9 && el.props.len() == 1 {
                    let mut first = None;
                    for row_i in 0..el.count {
                        let Some(line) = lines.next() else {
                            if required {
                                return Err(CoreError::InvalidInput(
                                    "ASCII PLY intrinsic element truncated".into(),
                                ));
                            }
                            return Ok(());
                        };
                        if row_i == 0 {
                            first = line
                                .split_whitespace()
                                .next()
                                .and_then(|t| t.parse::<f32>().ok());
                        }
                    }
                    if let Some(f) = first {
                        *intrinsic_f = Some(f);
                    }
                } else if el.name == "image_size" && el.count == 2 && el.props.len() == 1 {
                    let mut vals = [0_u32; 2];
                    let mut valid = true;
                    for slot in &mut vals {
                        let Some(line) = lines.next() else {
                            if required {
                                return Err(CoreError::InvalidInput(
                                    "ASCII PLY image_size element truncated".into(),
                                ));
                            }
                            return Ok(());
                        };
                        match line
                            .split_whitespace()
                            .next()
                            .and_then(|t| t.parse::<f64>().ok())
                            .filter(|v| v.is_finite())
                        {
                            Some(v) => *slot = v.max(0.0).round() as u32,
                            None => valid = false,
                        }
                    }
                    if valid {
                        *img_wh = Some((vals[0], vals[1]));
                    }
                } else {
                    for _ in 0..el.count {
                        if lines.next().is_none() {
                            if required {
                                return Err(CoreError::InvalidInput(
                                    "ASCII PLY preceding element truncated".into(),
                                ));
                            }
                            return Ok(());
                        }
                    }
                }
                Ok(())
            };

            for el in &elements[..vertex_idx] {
                parse_ascii_meta(el, &mut lines, &mut intrinsic_f, &mut img_wh, true)?;
            }

            for line in (&mut lines).take(count) {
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

            for el in &elements[vertex_idx + 1..] {
                parse_ascii_meta(el, &mut lines, &mut intrinsic_f, &mut img_wh, false)?;
            }
        }
    }

    let meta_cam = match (intrinsic_f, img_wh) {
        (Some(f), Some((w, h))) => Some((w, h, f)),
        _ => None,
    };
    let (width, height, focal, default_free_camera) =
        infer_camera_framing(&xyz, Some(&opacities), meta_cam);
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
        "splat" => import_splat_bytes_to_spv1(&bytes, limit),
        _ => Err(CoreError::InvalidInput(format!(
            "unsupported scene file extension '.{ext}' (expected .ply, .splat, or .spv1)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spv1::import_splat_bytes_to_spv1;

    fn make_raw_splat_records(positions: &[[f32; 3]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(positions.len() * 32);
        for p in positions {
            for v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for s in [0.05_f32, 0.05, 0.05] {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&[200u8, 120, 60, 230]);
            out.extend_from_slice(&[255u8, 128, 128, 128]);
        }
        out
    }

    fn make_ply_with_preceding_camera_and_empty_face_list() -> Vec<u8> {
        let header = "ply\n\
            format binary_little_endian 1.0\n\
            element camera 1\n\
            property float cam_id\n\
            element vertex 2\n\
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
            element face 0\n\
            property list uchar int vertex_indices\n\
            end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        bytes.extend_from_slice(&42.0_f32.to_le_bytes());
        for z in [3.0_f32, 5.0_f32] {
            let row = [
                0.0_f32, 0.0, z, 0.0, 0.0, 0.0, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0,
            ];
            for v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn test_import_metric_ply_with_camera_meta() {
        let header = "ply\n\
            format binary_little_endian 1.0\n\
            element vertex 2\n\
            property float x\nproperty float y\nproperty float z\n\
            property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
            property float opacity\n\
            property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
            property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
            element intrinsic 9\nproperty float intrinsic\n\
            element image_size 2\nproperty uint image_size\n\
            end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        let rows: [[f32; 14]; 2] = [
            [
                0.0, 0.0, 3.0, 0.6, 0.4, 0.2, 2.1972246, -2.9957323, -3.506_558, -4.6051702, 1.0,
                0.0, 0.0, 0.0,
            ],
            [
                0.4, -0.2, 5.0, 0.1, 0.8, 0.5, 1.0986123, -2.5257286, -3.218_876, -3.912023,
                0.9239, 0.3827, 0.0, 0.0,
            ],
        ];
        for row in rows {
            for v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let intrinsic = [800.0_f32, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0];
        for v in intrinsic {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&640_u32.to_le_bytes());
        bytes.extend_from_slice(&480_u32.to_le_bytes());

        let path = std::env::temp_dir().join("splat_core_ply_import_rt.ply");
        fs::write(&path, &bytes).unwrap();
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

    #[test]
    fn test_import_splat_keeps_negative_z_and_isotropic_scale() {
        let bytes = make_raw_splat_records(&[[-1.0, 0.5, -2.0], [1.0, -0.5, -4.0]]);
        let spv = import_splat_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert_eq!((spv.width, spv.height), (1024, 1024));
        assert!((spv.focal - 512.0).abs() < 1e-4);
        assert!(spv.default_free_camera);
        assert!(!spv.is_lifted);
        assert!((spv.pos_alpha[0][0] - (-1.0)).abs() < 1e-4);
        assert!((spv.pos_alpha[0][1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_import_scene_file_routes_splat_to_isotropic_importer() {
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let bytes = make_raw_splat_records(&[[-1.0, 0.5, -2.0], [1.0, -0.5, 3.0]]);
        let path = std::env::temp_dir().join(format!(
            "splat_core_import_route_{}_{}.splat",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        let _guard = RemoveOnDrop(path.clone());
        fs::write(&path, &bytes).unwrap();
        let spv = import_scene_file(&path, DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert_eq!((spv.width, spv.height), (1024, 1024));
        assert!((spv.focal - 512.0).abs() < 1e-4);
        assert!(spv.default_free_camera);
    }

    #[test]
    fn test_ply_with_trailing_face_list_and_preceding_element_imports() {
        let bytes = make_ply_with_preceding_camera_and_empty_face_list();
        let spv = import_ply_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
    }

    #[test]
    fn test_ply_rejects_non_empty_list_before_vertex() {
        let header = "ply\n\
            format binary_little_endian 1.0\n\
            element face 1\n\
            property list uchar int vertex_indices\n\
            element vertex 1\n\
            property float x\nproperty float y\nproperty float z\n\
            property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
            property float opacity\n\
            property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
            property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
            end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        bytes.extend_from_slice(&[3u8, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        bytes.extend_from_slice(&[0.0_f32; 14].map(f32::to_le_bytes).concat());
        let err = import_ply_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap_err();
        assert!(err.to_string().contains("list"), "unexpected error: {err}");
    }

    #[test]
    fn test_ply_framing_filters_low_opacity_and_uses_90pct_pos_z() {
        let mut xyz = vec![[0.1, 0.1, 2.0]; 9];
        xyz.push([0.1, 0.1, -1.0]); // 90% positive Z -> stays framed
        xyz.push([5.0, 5.0, 1.0]); // near-transparent outlier -> ignored
        let mut opac = vec![0.9; 10];
        opac.push(0.01);
        let (_w, _h, focal, free) = infer_camera_framing(&xyz, Some(&opac), None);
        assert!(!free);
        assert!(focal > 1500.0, "low-opacity outlier widened focal: {focal}");
    }

    #[test]
    fn test_ascii_ply_parses_intrinsic_image_size_and_preceding_element() {
        let ascii = "\
ply
format ascii 1.0
element meta 1
property int tag
element vertex 2
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
element intrinsic 9
property float intrinsic
element image_size 2
property int image_size
element face 0
property list uchar int vertex_indices
end_header
99
0.0 0.0 3.0 0.0 0.0 0.0 2.0 -2.0 -2.0 -2.0 1.0 0.0 0.0 0.0
0.2 -0.1 4.0 0.0 0.0 0.0 2.0 -2.0 -2.0 -2.0 1.0 0.0 0.0 0.0
1800.0
0.0
400.0
0.0
1800.0
300.0
0.0
0.0
1.0
800
600
";
        let spv = import_ply_bytes_to_spv1(ascii.as_bytes(), DEFAULT_SPV1_LIMIT).unwrap();
        assert_eq!(spv.count, 2);
        assert_eq!((spv.width, spv.height), (800, 600));
        assert!((spv.focal - 1800.0).abs() < 1e-3);
        assert!(!spv.default_free_camera);
        assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
    }

    #[test]
    fn test_ascii_ply_malformed_image_size_still_consumes_rows() {
        let ascii = "\
ply
format ascii 1.0
element image_size 2
property int image_size
element vertex 2
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
bad_width
600
0.0 0.0 3.0 0.0 0.0 0.0 2.0 -2.0 -2.0 -2.0 1.0 0.0 0.0 0.0
0.2 -0.1 4.0 0.0 0.0 0.0 2.0 -2.0 -2.0 -2.0 1.0 0.0 0.0 0.0
";
        let spv = import_ply_bytes_to_spv1(ascii.as_bytes(), DEFAULT_SPV1_LIMIT)
            .expect("malformed image_size row must still consume all rows");
        assert_eq!(spv.count, 2);
        assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
        assert!((spv.pos_alpha[1][2] - 4.0).abs() < 1e-4);
    }

    #[test]
    fn test_binary_ply_trailing_element_overflow_does_not_panic() {
        let header = "ply\n\
            format binary_little_endian 1.0\n\
            element vertex 1\n\
            property float x\nproperty float y\nproperty float z\n\
            property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
            property float opacity\n\
            property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
            property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
            element trailing_huge 18446744073709551615\n\
            property float pad\n\
            end_header\n";
        let mut bytes = header.as_bytes().to_vec();
        let row = [
            0.0_f32, 0.0, 3.0, 0.0, 0.0, 0.0, 2.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0,
        ];
        for v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let spv = import_ply_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT)
            .expect("huge trailing element must break safely without overflow");
        assert_eq!(spv.count, 1);
        assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
    }
}
