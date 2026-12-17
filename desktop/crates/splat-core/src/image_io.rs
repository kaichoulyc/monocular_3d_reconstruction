//! Image decoding, pixel limits, EXIF orientation transpose, and focal estimation.

use std::io::Cursor;
use std::path::Path;

use exif::{Exif, In, Tag, Value};
use image::{DynamicImage, ImageFormat, ImageReader};
use thiserror::Error;

/// Maximum supported image pixel count matching Python `splat_studio.model.MAX_PIXELS`.
pub const MAX_PIXELS: u64 = 32_000_000;

/// Errors produced by `splat-core` image and geometry operations.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("Unsupported image format. Choose a common image file (JPEG, PNG, WebP, HEIC, AVIF, TIFF, BMP, GIF, ICO, TGA, QOI, or PNM).")]
    UnsupportedFormat,
    #[error("Choose an image under 32 megapixels.")]
    TooManyPixels,
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Tightly packed row-major 8-bit RGB image (`[R, G, B, ...]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Tightly packed row-major 8-bit grayscale image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

fn is_supported_image_format(format: ImageFormat) -> bool {
    matches!(
        format,
        ImageFormat::Jpeg
            | ImageFormat::Png
            | ImageFormat::WebP
            | ImageFormat::Bmp
            | ImageFormat::Gif
            | ImageFormat::Tiff
            | ImageFormat::Ico
            | ImageFormat::Tga
            | ImageFormat::Qoi
            | ImageFormat::Pnm
    )
}

/// Fast header-only validation rejecting unsupported formats, zero dimensions, and >32 MP photos.
pub fn validate_image_header(path: &Path) -> Result<(u32, u32), CoreError> {
    let reader = ImageReader::open(path)?.with_guessed_format()?;
    if let Some(fmt) = reader.format() {
        if is_supported_image_format(fmt) {
            match reader.into_dimensions() {
                Ok((w, h)) => {
                    if w == 0 || h == 0 {
                        return Err(CoreError::InvalidInput("Image has zero dimensions.".into()));
                    }
                    if u64::from(w) * u64::from(h) > MAX_PIXELS {
                        return Err(CoreError::TooManyPixels);
                    }
                    return Ok((w, h));
                }
                Err(err) => {
                    #[cfg(target_os = "macos")]
                    {
                        let _ = err;
                        let bytes = std::fs::read(path)?;
                        return crate::macos_image::probe_image_header(&bytes);
                    }
                    #[cfg(not(target_os = "macos"))]
                    return Err(CoreError::InvalidInput(format!(
                        "Invalid image header: {err}"
                    )));
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let bytes = std::fs::read(path)?;
        crate::macos_image::probe_image_header(&bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(CoreError::UnsupportedFormat)
    }
}

/// Load a supported image from `path`, apply EXIF orientation, and estimate focal length in pixels.
pub fn read_image(path: &Path) -> Result<(RgbImage, f32), CoreError> {
    let bytes = std::fs::read(path)?;
    read_image_bytes_with_hint(&bytes, Some(path))
}

/// Decode a supported image from raw file bytes, apply EXIF orientation, and estimate focal length in pixels.
pub fn read_image_bytes(bytes: &[u8]) -> Result<(RgbImage, f32), CoreError> {
    read_image_bytes_with_hint(bytes, None)
}

fn read_image_bytes_with_hint(
    bytes: &[u8],
    path_hint: Option<&Path>,
) -> Result<(RgbImage, f32), CoreError> {
    let guessed = image::guess_format(bytes)
        .ok()
        .or_else(|| path_hint.and_then(|p| ImageFormat::from_path(p).ok()));

    if let Some(format) = guessed.filter(|&fmt| is_supported_image_format(fmt)) {
        match decode_with_image_crate(bytes, format) {
            Ok(res) => return Ok(res),
            Err(err @ (CoreError::TooManyPixels | CoreError::UnsupportedFormat)) => {
                return Err(err)
            }
            Err(err) => {
                #[cfg(target_os = "macos")]
                {
                    let _ = err;
                    return crate::macos_image::decode_image(bytes);
                }
                #[cfg(not(target_os = "macos"))]
                return Err(err);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        crate::macos_image::decode_image(bytes)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(CoreError::UnsupportedFormat)
    }
}

fn decode_with_image_crate(
    bytes: &[u8],
    format: ImageFormat,
) -> Result<(RgbImage, f32), CoreError> {
    let dim_reader = ImageReader::with_format(Cursor::new(bytes), format);
    let (raw_w, raw_h) = dim_reader
        .into_dimensions()
        .map_err(|err| CoreError::InvalidInput(err.to_string()))?;
    if raw_w == 0 || raw_h == 0 {
        return Err(CoreError::InvalidInput("Image has zero dimensions".into()));
    }
    if u64::from(raw_w) * u64::from(raw_h) > MAX_PIXELS {
        return Err(CoreError::TooManyPixels);
    }

    let exif = exif::Reader::new()
        .read_from_container(&mut Cursor::new(bytes))
        .ok();

    let focal_35 = extract_focal_35mm(exif.as_ref());
    let orientation = extract_orientation(exif.as_ref());

    let decoded = ImageReader::with_format(Cursor::new(bytes), format)
        .decode()
        .map_err(|err| CoreError::InvalidInput(err.to_string()))?;
    let oriented = apply_exif_orientation(decoded, orientation);
    let rgb = oriented.to_rgb8();
    let (width, height) = rgb.dimensions();

    let focal = focal_px_for_size(focal_35, width, height);
    Ok((
        RgbImage {
            width,
            height,
            data: rgb.into_raw(),
        },
        focal,
    ))
}

fn find_exif_field(exif: &Exif, tag: Tag) -> Option<&exif::Field> {
    exif.get_field(tag, In::PRIMARY).or_else(|| {
        exif.fields()
            .find(|f| f.tag == tag && f.ifd_num != In::THUMBNAIL)
    })
}

fn exif_field_as_f64(field: &exif::Field) -> Option<f64> {
    match &field.value {
        Value::Rational(vals) => vals
            .first()
            .and_then(|r| (r.denom != 0).then(|| f64::from(r.num) / f64::from(r.denom))),
        Value::SRational(vals) => vals
            .first()
            .and_then(|r| (r.denom != 0).then(|| f64::from(r.num) / f64::from(r.denom))),
        Value::Short(vals) => vals.first().map(|&v| f64::from(v)),
        Value::Long(vals) => vals.first().map(|&v| f64::from(v)),
        Value::SShort(vals) => vals.first().map(|&v| f64::from(v)),
        Value::SLong(vals) => vals.first().map(|&v| f64::from(v)),
        Value::Byte(vals) => vals.first().map(|&v| f64::from(v)),
        Value::SByte(vals) => vals.first().map(|&v| f64::from(v)),
        Value::Float(vals) => vals.first().map(|&v| f64::from(v)),
        Value::Double(vals) => vals.first().copied(),
        _ => None,
    }
}

pub(crate) fn focal_35mm_from_raw(focal_35: Option<f64>, focal_mm: Option<f64>) -> f64 {
    let f35 = focal_35.unwrap_or(0.0);
    if f35.is_finite() && f35 >= 1.0 {
        return f35;
    }
    let mut fmm = focal_mm.unwrap_or(30.0);
    if !fmm.is_finite() || fmm <= 0.0 {
        fmm = 30.0;
    }
    if fmm < 10.0 {
        fmm *= 8.4;
    }
    fmm
}

pub(crate) fn focal_px_for_size(focal_35: f64, width: u32, height: u32) -> f32 {
    (focal_35 * f64::from(width).hypot(f64::from(height)) / 36.0_f64.hypot(24.0)) as f32
}

fn extract_focal_35mm(exif: Option<&Exif>) -> f64 {
    let focal_35 = exif
        .and_then(|ex| find_exif_field(ex, Tag::FocalLengthIn35mmFilm))
        .and_then(exif_field_as_f64);
    let focal_mm = exif
        .and_then(|ex| find_exif_field(ex, Tag::FocalLength))
        .and_then(exif_field_as_f64);
    focal_35mm_from_raw(focal_35, focal_mm)
}

fn extract_orientation(exif: Option<&Exif>) -> u32 {
    exif.and_then(|ex| find_exif_field(ex, Tag::Orientation))
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(1)
}

pub(crate) fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.fliph().rotate270(),
        6 => img.rotate90(),
        7 => img.fliph().rotate90(),
        8 => img.rotate270(),
        _ => img,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn build_jpeg_with_exif(width: u32, height: u32, exif_app1_payload: &[u8]) -> Vec<u8> {
        let mut raw_img = image::RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = if x < width / 2 && y < height / 2 {
                    250
                } else {
                    20
                };
                let g = ((x * 15) % 255) as u8;
                let b = ((y * 15) % 255) as u8;
                raw_img.put_pixel(x, y, image::Rgb([r, g, b]));
            }
        }
        let mut jpeg = Vec::new();
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95);
        DynamicImage::ImageRgb8(raw_img)
            .write_with_encoder(encoder)
            .expect("encode jpeg");

        let seg_len = (exif_app1_payload.len() + 2) as u16;
        let mut out = Vec::with_capacity(jpeg.len() + exif_app1_payload.len() + 4);
        out.extend_from_slice(&jpeg[..2]);
        out.push(0xFF);
        out.push(0xE1);
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.extend_from_slice(exif_app1_payload);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn build_exif_payload(
        orientation: Option<u16>,
        focal_35mm: Option<u16>,
        focal_mm: Option<(u32, u32)>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"Exif\0\0");
        let tiff_start = buf.len();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let has_exif_ifd = focal_35mm.is_some() || focal_mm.is_some();
        let ifd0_count: u16 = u16::from(orientation.is_some()) + u16::from(has_exif_ifd);
        buf.extend_from_slice(&ifd0_count.to_le_bytes());

        if let Some(orient) = orientation {
            buf.extend_from_slice(&0x0112u16.to_le_bytes());
            buf.extend_from_slice(&3u16.to_le_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&orient.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
        }

        let exif_ifd_ptr_pos = if has_exif_ifd {
            buf.extend_from_slice(&0x8769u16.to_le_bytes());
            buf.extend_from_slice(&4u16.to_le_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            let pos = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes());
            Some(pos)
        } else {
            None
        };
        buf.extend_from_slice(&0u32.to_le_bytes());

        if let Some(ptr_pos) = exif_ifd_ptr_pos {
            let exif_ifd_offset = (buf.len() - tiff_start) as u32;
            buf[ptr_pos..ptr_pos + 4].copy_from_slice(&exif_ifd_offset.to_le_bytes());

            let exif_count: u16 = u16::from(focal_35mm.is_some()) + u16::from(focal_mm.is_some());
            buf.extend_from_slice(&exif_count.to_le_bytes());

            let mut rational_ptr_pos = None;
            if focal_mm.is_some() {
                buf.extend_from_slice(&0x920Au16.to_le_bytes());
                buf.extend_from_slice(&5u16.to_le_bytes());
                buf.extend_from_slice(&1u32.to_le_bytes());
                rational_ptr_pos = Some(buf.len());
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            if let Some(f35) = focal_35mm {
                buf.extend_from_slice(&0xA405u16.to_le_bytes());
                buf.extend_from_slice(&3u16.to_le_bytes());
                buf.extend_from_slice(&1u32.to_le_bytes());
                buf.extend_from_slice(&f35.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());

            if let (Some(rpos), Some((num, den))) = (rational_ptr_pos, focal_mm) {
                let val_offset = (buf.len() - tiff_start) as u32;
                buf[rpos..rpos + 4].copy_from_slice(&val_offset.to_le_bytes());
                buf.extend_from_slice(&num.to_le_bytes());
                buf.extend_from_slice(&den.to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn test_exif_orientation_6_and_sub_10mm_focal_length() {
        let exif = build_exif_payload(Some(6), None, Some((5, 1)));
        let jpeg = build_jpeg_with_exif(16, 12, &exif);

        let dir = std::env::temp_dir().join("splat_core_test_exif6");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("orient6.jpg");
        std::fs::write(&path, &jpeg).unwrap();

        let (img, focal) = read_image(&path).expect("read_image should succeed");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(img.width, 12);
        assert_eq!(img.height, 16);
        assert_eq!(img.data.len(), 12 * 16 * 3);
        let expected_focal = (42.0_f64 * 12.0_f64.hypot(16.0) / 36.0_f64.hypot(24.0)) as f32;
        assert!(
            (focal - expected_focal).abs() < 1e-3,
            "focal={focal} expected={expected_focal}"
        );
        let top_right_idx = 11 * 3;
        let bottom_left_idx = (15 * 12) * 3;
        assert!(
            img.data[top_right_idx] > 200,
            "top-right should be bright red"
        );
        assert!(img.data[bottom_left_idx] < 60, "bottom-left should be dark");
    }

    #[test]
    fn test_exif_orientation_8_and_35mm_tag() {
        let exif = build_exif_payload(Some(8), Some(50), Some((5, 1)));
        let jpeg = build_jpeg_with_exif(16, 12, &exif);
        let (img, focal) = read_image_bytes(&jpeg).expect("read_image_bytes");
        assert_eq!((img.width, img.height), (12, 16));
        let expected = (50.0_f64 * 12.0_f64.hypot(16.0) / 36.0_f64.hypot(24.0)) as f32;
        assert!((focal - expected).abs() < 1e-3);
        let bottom_left_idx = (15 * 12) * 3;
        assert!(img.data[bottom_left_idx] > 200);
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn test_rejects_over_32mp_and_unsupported_format() {
        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&8001u32.to_be_bytes());
        ihdr.extend_from_slice(&4000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
        // png decoder reads headers up to the first IDAT chunk before returning dimensions
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IDAT");
        png.extend_from_slice(&crc32_ieee(b"IDAT").to_be_bytes());

        let err_mp = read_image_bytes(&png).unwrap_err();
        assert!(matches!(err_mp, CoreError::TooManyPixels), "got {err_mp:?}");

        let bad_bin = b"\x00\x01\x02\x03NOT_AN_IMAGE_HEADER";
        let err_bin = read_image_bytes(bad_bin).unwrap_err();
        assert!(
            matches!(err_bin, CoreError::UnsupportedFormat),
            "got {err_bin:?}"
        );

        let text = b"plain text file without image headers";
        let err_text = read_image_bytes(text).unwrap_err();
        assert!(
            matches!(err_text, CoreError::UnsupportedFormat),
            "got {err_text:?}"
        );
    }

    #[test]
    fn test_decodes_common_formats_bmp_gif_tiff_tga_qoi_pnm() {
        let mut img = image::RgbaImage::new(10, 8);
        img.put_pixel(0, 0, image::Rgba([240, 30, 40, 255]));
        let dyn_img = DynamicImage::ImageRgba8(img);

        let dir =
            std::env::temp_dir().join(format!("splat_core_common_fmts_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (ext, fmt) in [
            ("bmp", ImageFormat::Bmp),
            ("gif", ImageFormat::Gif),
            ("tiff", ImageFormat::Tiff),
            ("ico", ImageFormat::Ico),
            ("tga", ImageFormat::Tga),
            ("qoi", ImageFormat::Qoi),
            ("ppm", ImageFormat::Pnm),
        ] {
            let mut bytes = Vec::new();
            dyn_img
                .write_to(&mut Cursor::new(&mut bytes), fmt)
                .unwrap_or_else(|e| panic!("encode {ext}: {e}"));

            let path = dir.join(format!("sample.{ext}"));
            std::fs::write(&path, &bytes).unwrap();

            assert_eq!(
                validate_image_header(&path).unwrap_or_else(|e| panic!("header {ext}: {e}")),
                (10, 8)
            );
            let (decoded, focal) =
                read_image(&path).unwrap_or_else(|e| panic!("read_image {ext}: {e}"));
            assert_eq!((decoded.width, decoded.height), (10, 8));
            assert!(focal > 0.0 && focal.is_finite());

            if fmt != ImageFormat::Tga {
                let (from_bytes, _) = read_image_bytes(&bytes)
                    .unwrap_or_else(|e| panic!("read_image_bytes {ext}: {e}"));
                assert_eq!((from_bytes.width, from_bytes.height), (10, 8));
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_macos_imageio_decodes_heic_and_jpeg_fallback() {
        let width = 16u32;
        let height = 12u32;
        let mut rgb = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                if x < width / 2 && y < height / 2 {
                    rgb[idx] = 240;
                    rgb[idx + 1] = 20;
                    rgb[idx + 2] = 20;
                } else {
                    rgb[idx] = 20;
                    rgb[idx + 1] = 60;
                    rgb[idx + 2] = 220;
                }
            }
        }

        // Direct macOS ImageIO JPEG decode roundtrip.
        let jpeg_bytes =
            crate::macos_image::encode_test_image_for_uti(&rgb, width, height, "public.jpeg")
                .expect("encode public.jpeg via ImageIO");
        assert_eq!(
            crate::macos_image::probe_image_header(&jpeg_bytes).unwrap(),
            (width, height)
        );
        let (decoded_jpeg, focal_jpeg) = crate::macos_image::decode_image(&jpeg_bytes).unwrap();
        assert_eq!((decoded_jpeg.width, decoded_jpeg.height), (width, height));
        assert!(focal_jpeg > 0.0 && focal_jpeg.is_finite());
        assert!(decoded_jpeg.data[0] > 180 && decoded_jpeg.data[2] < 80);

        // HEIC encode -> validate_image_header -> read_image (exercises ImageIO fallback path).
        if let Some(heic_bytes) =
            crate::macos_image::encode_test_image_for_uti(&rgb, width, height, "public.heic")
        {
            let dir =
                std::env::temp_dir().join(format!("splat_core_macos_heic_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let heic_path = dir.join("sample.heic");
            std::fs::write(&heic_path, &heic_bytes).unwrap();

            assert_eq!(validate_image_header(&heic_path).unwrap(), (width, height));
            let (decoded_heic, focal_heic) = read_image(&heic_path).unwrap();
            assert_eq!((decoded_heic.width, decoded_heic.height), (width, height));
            assert!(focal_heic > 0.0 && focal_heic.is_finite());
            assert!(decoded_heic.data[0] > 180 && decoded_heic.data[2] < 80);

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn test_png_and_webp_fallback_30mm() {
        let mut img = image::RgbaImage::new(10, 8);
        img.put_pixel(0, 0, image::Rgba([100, 150, 200, 255]));
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let (rgb_png, focal_png) = read_image_bytes(&png_bytes).unwrap();
        assert_eq!((rgb_png.width, rgb_png.height), (10, 8));
        let expected = (30.0_f64 * 10.0_f64.hypot(8.0) / 36.0_f64.hypot(24.0)) as f32;
        assert!((focal_png - expected).abs() < 1e-3);

        let mut webp_bytes = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut webp_bytes), ImageFormat::WebP)
            .unwrap();
        let (rgb_webp, focal_webp) = read_image_bytes(&webp_bytes).unwrap();
        assert_eq!((rgb_webp.width, rgb_webp.height), (10, 8));
        assert!((focal_webp - expected).abs() < 1e-3);
    }
}
