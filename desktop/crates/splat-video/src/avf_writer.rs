//! macOS AVFoundation (`AVAssetWriter`) H.264 `.mp4` encoder.

use std::ffi::{c_char, c_int, CString};
use std::path::Path;

use crate::{validate_dimensions_and_config, VideoConfig, VideoError};

#[repr(C)]
struct SplatAvfWriter {
    _private: [u8; 0],
}

extern "C" {
    fn splat_avf_writer_create(
        path_utf8: *const c_char,
        width: u32,
        height: u32,
        fps: u32,
        bitrate: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut SplatAvfWriter;

    fn splat_avf_writer_write_rgba(
        writer: *mut SplatAvfWriter,
        rgba: *const u8,
        rgba_len: usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn splat_avf_writer_finish(
        writer: *mut SplatAvfWriter,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn splat_avf_writer_destroy(writer: *mut SplatAvfWriter);
}

#[cfg(test)]
extern "C" {
    fn splat_avf_decode_first_frame_rgba(
        path_utf8: *const c_char,
        out_rgba: *mut u8,
        out_rgba_len: usize,
        out_w: *mut u32,
        out_h: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;
}

fn path_to_cstring(path: &Path) -> Result<CString, VideoError> {
    let s = path
        .to_str()
        .ok_or_else(|| VideoError::Encode(format!("non-UTF-8 path: {}", path.display())))?;
    CString::new(s).map_err(|_| VideoError::Encode("path contains interior NUL byte".into()))
}

fn read_err_buf(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    if bytes.is_empty() {
        "unknown AVFoundation error".to_string()
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Streaming AVFoundation H.264 writer writing into a `.tmp.mp4` file.
pub(crate) struct AvfH264Writer {
    inner: *mut SplatAvfWriter,
    width: u32,
    height: u32,
}

// `SplatAvfWriter` is accessed strictly via `&mut self` / `self` from one thread at a time.
unsafe impl Send for AvfH264Writer {}

impl AvfH264Writer {
    pub(crate) fn new(
        tmp_path: &Path,
        width: u32,
        height: u32,
        cfg: &VideoConfig,
    ) -> Result<Self, VideoError> {
        validate_dimensions_and_config(width, height, cfg)?;
        let c_path = path_to_cstring(tmp_path)?;
        let mut err_buf = [0 as c_char; 512];
        let inner = unsafe {
            splat_avf_writer_create(
                c_path.as_ptr(),
                width,
                height,
                cfg.fps,
                cfg.bitrate,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if inner.is_null() {
            return Err(VideoError::Encode(read_err_buf(&err_buf)));
        }
        Ok(Self {
            inner,
            width,
            height,
        })
    }

    pub(crate) fn write_rgba_frame(&mut self, rgba: &[u8]) -> Result<(), VideoError> {
        if self.inner.is_null() {
            return Err(VideoError::Encode(
                "AVFoundation writer already finalized".into(),
            ));
        }

        let expected_len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| VideoError::Encode("frame byte size overflow".into()))?;
        if rgba.len() != expected_len {
            return Err(VideoError::Encode(format!(
                "expected {} RGBA bytes for {}x{}, got {}",
                expected_len,
                self.width,
                self.height,
                rgba.len()
            )));
        }

        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            splat_avf_writer_write_rgba(
                self.inner,
                rgba.as_ptr(),
                rgba.len(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(VideoError::Encode(read_err_buf(&err_buf)));
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), VideoError> {
        if self.inner.is_null() {
            return Err(VideoError::Encode(
                "AVFoundation writer already finalized".into(),
            ));
        }
        let mut err_buf = [0 as c_char; 512];
        let rc =
            unsafe { splat_avf_writer_finish(self.inner, err_buf.as_mut_ptr(), err_buf.len()) };
        unsafe {
            splat_avf_writer_destroy(self.inner);
        }
        self.inner = std::ptr::null_mut();
        if rc != 0 {
            return Err(VideoError::Encode(read_err_buf(&err_buf)));
        }
        Ok(())
    }
}

impl Drop for AvfH264Writer {
    fn drop(&mut self) {
        if !self.inner.is_null() {
            unsafe {
                splat_avf_writer_destroy(self.inner);
            }
            self.inner = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::{encode_rgba_frames_to_mp4, temp_mp4_path, TempFileGuard};

    fn unique_temp_mp4(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "splat_video_avf_unit_{name}_{}_{}.mp4",
            std::process::id(),
            id
        ))
    }

    fn make_quadrant_frame(width: u32, height: u32) -> Vec<u8> {
        let mut frame = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let (r, g, b) = if y < height / 2 && x < width / 2 {
                    (255, 0, 0)
                } else if y >= height / 2 && x >= width / 2 {
                    (0, 0, 255)
                } else {
                    (20, 20, 20)
                };
                frame[idx] = r;
                frame[idx + 1] = g;
                frame[idx + 2] = b;
                frame[idx + 3] = 255;
            }
        }
        frame
    }

    fn decode_first_frame_rgba(path: &Path, width: u32, height: u32) -> Vec<u8> {
        let c_path = path_to_cstring(path).expect("valid c path");
        let mut decoded = vec![0u8; (width * height * 4) as usize];
        let mut out_w = 0u32;
        let mut out_h = 0u32;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            splat_avf_decode_first_frame_rgba(
                c_path.as_ptr(),
                decoded.as_mut_ptr(),
                decoded.len(),
                &mut out_w,
                &mut out_h,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        assert_eq!(
            rc,
            0,
            "AVAssetReader decode failed: {}",
            read_err_buf(&err_buf)
        );
        assert_eq!((out_w, out_h), (width, height));
        decoded
    }

    fn assert_roundtrip_upright_and_rgb(width: u32, height: u32, tag: &str) {
        let out_path = unique_temp_mp4(tag);
        let _cleanup = TempFileGuard::new(out_path.clone());
        let frames = vec![make_quadrant_frame(width, height); 6];
        let cfg = VideoConfig {
            duration_ms: 200,
            fps: 30,
            max_edge: 1280,
            bitrate: 2_000_000,
            quality: crate::VideoQuality::High,
        };

        encode_rgba_frames_to_mp4(&frames, width, height, &out_path, &cfg)
            .expect("AVFoundation encode should succeed");

        let decoded = decode_first_frame_rgba(&out_path, width, height);
        let tl = ((8 * width + 8) * 4) as usize;
        assert!(
            decoded[tl] > 180 && decoded[tl + 2] < 60,
            "{width}x{height}: expected upright red at top-left (8,8), got RGBA {:?}",
            &decoded[tl..tl + 4]
        );

        let br_x = width - 8;
        let br_y = height - 8;
        let br = ((br_y * width + br_x) * 4) as usize;
        assert!(
            decoded[br + 2] > 180 && decoded[br] < 60,
            "{width}x{height}: expected upright blue at bottom-right ({br_x},{br_y}), got RGBA {:?}",
            &decoded[br..br + 4]
        );
    }

    #[test]
    fn test_avf_roundtrip_upright_and_rgb_not_swapped() {
        assert_roundtrip_upright_and_rgb(64, 64, "roundtrip_64x64");
        assert_roundtrip_upright_and_rgb(70, 54, "roundtrip_70x54");
    }

    #[test]
    fn test_avf_writer_drop_without_finish_cancels_cleanly() {
        let out_path = unique_temp_mp4("drop_cancel");
        let tmp_path = temp_mp4_path(&out_path);
        let _ = std::fs::remove_file(&tmp_path);

        {
            let _guard = TempFileGuard::new(tmp_path.clone());
            let cfg = VideoConfig {
                duration_ms: 200,
                fps: 30,
                max_edge: 1280,
                bitrate: 1_000_000,
                quality: crate::VideoQuality::High,
            };
            let mut writer =
                AvfH264Writer::new(&tmp_path, 64, 64, &cfg).expect("create AvfH264Writer");
            let frame = vec![128u8; 64 * 64 * 4];
            writer.write_rgba_frame(&frame).expect("write 1 frame");
            drop(writer);
        }

        assert!(
            !tmp_path.exists(),
            "expected .tmp.mp4 to be deleted cleanly on drop without finish: {}",
            tmp_path.display()
        );
        assert!(!out_path.exists());
    }
}
