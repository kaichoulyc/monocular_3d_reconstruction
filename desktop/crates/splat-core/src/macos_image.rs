//! macOS `ImageIO` (`CGImageSource`) fallback decoder for HEIC, HEIF, AVIF, and non-standard JPEGs.

use std::ffi::CStr;
use std::os::raw::{c_char, c_double, c_int};

use image::DynamicImage;

use crate::image_io::{
    apply_exif_orientation, focal_35mm_from_raw, focal_px_for_size, CoreError, RgbImage, MAX_PIXELS,
};

extern "C" {
    fn splat_macos_probe_image(
        bytes: *const u8,
        len: usize,
        out_w: *mut u32,
        out_h: *mut u32,
        err_buf: *mut c_char,
        err_len: usize,
    ) -> c_int;

    fn splat_macos_decode_image(
        bytes: *const u8,
        len: usize,
        max_pixels: u64,
        out_rgb: *mut *mut u8,
        out_w: *mut u32,
        out_h: *mut u32,
        out_orientation: *mut u32,
        out_focal_35mm: *mut c_double,
        out_focal_mm: *mut c_double,
        err_buf: *mut c_char,
        err_len: usize,
    ) -> c_int;

    fn splat_macos_free_buffer(ptr: *mut u8);

    #[cfg(test)]
    fn splat_macos_encode_test_image(
        rgb: *const u8,
        w: u32,
        h: u32,
        uti_utf8: *const c_char,
        out_bytes: *mut *mut u8,
        out_len: *mut usize,
        err_buf: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

struct MallocBufferGuard(*mut u8);

impl Drop for MallocBufferGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { splat_macos_free_buffer(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

fn read_err_buf(err_buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(err_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn probe_image_header(bytes: &[u8]) -> Result<(u32, u32), CoreError> {
    if bytes.is_empty() {
        return Err(CoreError::UnsupportedFormat);
    }
    let mut w = 0u32;
    let mut h = 0u32;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        splat_macos_probe_image(
            bytes.as_ptr(),
            bytes.len(),
            &mut w,
            &mut h,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if rc != 0 {
        return Err(CoreError::UnsupportedFormat);
    }
    if w == 0 || h == 0 {
        return Err(CoreError::InvalidInput("Image has zero dimensions".into()));
    }
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(CoreError::TooManyPixels);
    }
    Ok((w, h))
}

pub(crate) fn decode_image(bytes: &[u8]) -> Result<(RgbImage, f32), CoreError> {
    if bytes.is_empty() {
        return Err(CoreError::UnsupportedFormat);
    }
    let mut rgb_ptr: *mut u8 = std::ptr::null_mut();
    let mut w = 0u32;
    let mut h = 0u32;
    let mut orientation = 1u32;
    let mut focal_35mm = 0.0_f64;
    let mut focal_mm = 0.0_f64;
    let mut err_buf = [0 as c_char; 512];

    let rc = unsafe {
        splat_macos_decode_image(
            bytes.as_ptr(),
            bytes.len(),
            MAX_PIXELS,
            &mut rgb_ptr,
            &mut w,
            &mut h,
            &mut orientation,
            &mut focal_35mm,
            &mut focal_mm,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let _guard = MallocBufferGuard(rgb_ptr);

    match rc {
        0 => {}
        -2 => return Err(CoreError::TooManyPixels),
        -3 => return Err(CoreError::InvalidInput(read_err_buf(&err_buf))),
        _ => return Err(CoreError::UnsupportedFormat),
    }

    let expected_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| CoreError::InvalidInput("Decoded image dimensions overflow".into()))?;
    if rgb_ptr.is_null() {
        return Err(CoreError::InvalidInput(
            "Null RGB buffer from ImageIO".into(),
        ));
    }
    let raw = unsafe { std::slice::from_raw_parts(rgb_ptr, expected_len) }.to_vec();

    let img_buf = image::RgbImage::from_raw(w, h, raw)
        .ok_or_else(|| CoreError::InvalidInput("Decoded RGB buffer size mismatch".into()))?;
    let oriented = apply_exif_orientation(DynamicImage::ImageRgb8(img_buf), orientation);
    let rgb = oriented.to_rgb8();
    let (final_w, final_h) = rgb.dimensions();

    let f35 = (focal_35mm.is_finite() && focal_35mm >= 1.0).then_some(focal_35mm);
    let fmm = (focal_mm.is_finite() && focal_mm > 0.0).then_some(focal_mm);
    let effective_35 = focal_35mm_from_raw(f35, fmm);
    let focal = focal_px_for_size(effective_35, final_w, final_h);

    Ok((
        RgbImage {
            width: final_w,
            height: final_h,
            data: rgb.into_raw(),
        },
        focal,
    ))
}

#[cfg(test)]
pub(crate) fn encode_test_image_for_uti(
    rgb: &[u8],
    width: u32,
    height: u32,
    uti: &str,
) -> Option<Vec<u8>> {
    let c_uti = std::ffi::CString::new(uti).ok()?;
    let mut out_ptr: *mut u8 = std::ptr::null_mut();
    let mut out_len = 0usize;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        splat_macos_encode_test_image(
            rgb.as_ptr(),
            width,
            height,
            c_uti.as_ptr(),
            &mut out_ptr,
            &mut out_len,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let _guard = MallocBufferGuard(out_ptr);
    if rc != 0 || out_ptr.is_null() || out_len == 0 {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec())
}
