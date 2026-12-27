//! Windows Media Foundation (`IMFSinkWriter`) H.264 `.mp4` encoder.

use std::ffi::OsStr;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use windows::core::{Error as WinError, HSTRING, PCWSTR};
use windows::Win32::Foundation::{E_FAIL, REGDB_E_CLASSNOTREG, RPC_E_CHANGED_MODE, S_FALSE, S_OK};
use windows::Win32::Media::MediaFoundation::{
    eAVEncH264VProfile_High, IMFAttributes, IMFMediaBuffer, IMFMediaType, IMFSample, IMFSinkWriter,
    MFCreateAttributes, MFCreateMediaType, MFCreateMemoryBuffer, MFCreateSample,
    MFCreateSinkWriterFromURL, MFMediaType_Video, MFNominalRange_16_235, MFShutdown, MFStartup,
    MFTranscodeContainerType_MPEG4, MFVideoFormat_H264, MFVideoFormat_RGB32,
    MFVideoInterlace_Progressive, MFVideoPrimaries_BT709, MFVideoTransFunc_709,
    MFVideoTransferMatrix_BT709, MFSTARTUP_NOSOCKET, MF_E_NO_MORE_TYPES, MF_E_TOPO_CODEC_NOT_FOUND,
    MF_MT_AVG_BITRATE, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_MPEG2_PROFILE, MF_MT_PIXEL_ASPECT_RATIO,
    MF_MT_SUBTYPE, MF_MT_TRANSFER_FUNCTION, MF_MT_VIDEO_NOMINAL_RANGE, MF_MT_VIDEO_PRIMARIES,
    MF_MT_YUV_MATRIX, MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, MF_TRANSCODE_CONTAINERTYPE,
    MF_VERSION,
};
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};

use crate::{validate_dimensions_and_config, VideoConfig, VideoError};

const HNS_PER_SECOND: i64 = 10_000_000;
const HRESULT_ERROR_MOD_NOT_FOUND: i32 = 0x8007_007E_u32 as i32;
const HRESULT_ERROR_DLL_NOT_FOUND: i32 = 0x8007_0485_u32 as i32;

/// Map a Windows Media Foundation HRESULT into [`VideoError`], distinguishing missing H.264 codec / Media Feature Pack errors.
pub fn map_mf_hresult(hr: i32, context: &str) -> VideoError {
    if hr == MF_E_TOPO_CODEC_NOT_FOUND.0
        || hr == REGDB_E_CLASSNOTREG.0
        || hr == MF_E_NO_MORE_TYPES.0
        || hr == HRESULT_ERROR_MOD_NOT_FOUND
        || hr == HRESULT_ERROR_DLL_NOT_FOUND
    {
        VideoError::MediaFeaturePackMissing(format!(
            "{context} failed (HRESULT 0x{hr:08X}); Windows Media Feature Pack / H.264 codec is unavailable"
        ))
    } else {
        VideoError::Encode(format!("{context} failed (HRESULT 0x{hr:08X})"))
    }
}

fn win_err(context: &str, err: WinError) -> VideoError {
    map_mf_hresult(err.code().0, context)
}

fn pack_u32_pair(high: u32, low: u32) -> u64 {
    (u64::from(high) << 32) | u64::from(low)
}

struct ComMfGuard {
    com_owned: bool,
    mf_started: bool,
}

impl ComMfGuard {
    fn init() -> Result<Self, VideoError> {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        let com_owned = if hr == S_OK || hr == S_FALSE {
            true
        } else if hr == RPC_E_CHANGED_MODE {
            false
        } else {
            return Err(map_mf_hresult(hr.0, "CoInitializeEx"));
        };

        if let Err(err) = unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) } {
            if com_owned {
                unsafe { CoUninitialize() };
            }
            return Err(win_err("MFStartup", err));
        }

        Ok(Self {
            com_owned,
            mf_started: true,
        })
    }
}

impl Drop for ComMfGuard {
    fn drop(&mut self) {
        if self.mf_started {
            unsafe {
                let _ = MFShutdown();
            }
            self.mf_started = false;
        }
        if self.com_owned {
            unsafe { CoUninitialize() };
            self.com_owned = false;
        }
    }
}

fn path_to_hstring(path: &Path) -> HSTRING {
    let wide: Vec<u16> = OsStr::new(path).encode_wide().chain(Some(0)).collect();
    HSTRING::from_wide(&wide[..wide.len() - 1])
}

fn create_sink_writer_attributes(enable_hw: bool) -> Result<IMFAttributes, VideoError> {
    let mut attrs: Option<IMFAttributes> = None;
    unsafe { MFCreateAttributes(&mut attrs, 3) }.map_err(|e| win_err("MFCreateAttributes", e))?;
    let attrs = attrs.ok_or_else(|| map_mf_hresult(E_FAIL.0, "MFCreateAttributes"))?;

    unsafe {
        attrs
            .SetGUID(&MF_TRANSCODE_CONTAINERTYPE, &MFTranscodeContainerType_MPEG4)
            .map_err(|e| win_err("SetGUID(MF_TRANSCODE_CONTAINERTYPE)", e))?;
        let _ = attrs.SetUINT32(
            &MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS,
            u32::from(enable_hw),
        );
    }
    Ok(attrs)
}

fn create_h264_output_type(
    width: u32,
    height: u32,
    fps: u32,
    bitrate: u32,
    high_profile: bool,
) -> Result<IMFMediaType, VideoError> {
    let media_type =
        unsafe { MFCreateMediaType() }.map_err(|e| win_err("MFCreateMediaType(out)", e))?;
    unsafe {
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
            .map_err(|e| win_err("out.SetGUID(MAJOR_TYPE)", e))?;
        media_type
            .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_H264)
            .map_err(|e| win_err("out.SetGUID(SUBTYPE)", e))?;
        media_type
            .SetUINT32(&MF_MT_AVG_BITRATE, bitrate)
            .map_err(|e| win_err("out.SetUINT32(AVG_BITRATE)", e))?;
        media_type
            .SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)
            .map_err(|e| win_err("out.SetUINT32(INTERLACE_MODE)", e))?;
        media_type
            .SetUINT64(&MF_MT_FRAME_SIZE, pack_u32_pair(width, height))
            .map_err(|e| win_err("out.SetUINT64(FRAME_SIZE)", e))?;
        media_type
            .SetUINT64(&MF_MT_FRAME_RATE, pack_u32_pair(fps, 1))
            .map_err(|e| win_err("out.SetUINT64(FRAME_RATE)", e))?;
        media_type
            .SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pack_u32_pair(1, 1))
            .map_err(|e| win_err("out.SetUINT64(PAR)", e))?;
        if high_profile {
            media_type
                .SetUINT32(&MF_MT_MPEG2_PROFILE, eAVEncH264VProfile_High.0 as u32)
                .map_err(|e| win_err("out.SetUINT32(MPEG2_PROFILE)", e))?;
        }
        media_type
            .SetUINT32(&MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709.0 as u32)
            .map_err(|e| win_err("out.SetUINT32(YUV_MATRIX)", e))?;
        media_type
            .SetUINT32(&MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709.0 as u32)
            .map_err(|e| win_err("out.SetUINT32(VIDEO_PRIMARIES)", e))?;
        media_type
            .SetUINT32(&MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709.0 as u32)
            .map_err(|e| win_err("out.SetUINT32(TRANSFER_FUNCTION)", e))?;
        media_type
            .SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235.0 as u32)
            .map_err(|e| win_err("out.SetUINT32(VIDEO_NOMINAL_RANGE)", e))?;
    }
    Ok(media_type)
}

fn create_rgb32_input_type(width: u32, height: u32, fps: u32) -> Result<IMFMediaType, VideoError> {
    let media_type =
        unsafe { MFCreateMediaType() }.map_err(|e| win_err("MFCreateMediaType(in)", e))?;
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| VideoError::Encode("frame width stride overflow".into()))?;
    unsafe {
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
            .map_err(|e| win_err("in.SetGUID(MAJOR_TYPE)", e))?;
        media_type
            .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)
            .map_err(|e| win_err("in.SetGUID(SUBTYPE)", e))?;
        media_type
            .SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)
            .map_err(|e| win_err("in.SetUINT32(INTERLACE_MODE)", e))?;
        media_type
            .SetUINT64(&MF_MT_FRAME_SIZE, pack_u32_pair(width, height))
            .map_err(|e| win_err("in.SetUINT64(FRAME_SIZE)", e))?;
        media_type
            .SetUINT64(&MF_MT_FRAME_RATE, pack_u32_pair(fps, 1))
            .map_err(|e| win_err("in.SetUINT64(FRAME_RATE)", e))?;
        media_type
            .SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pack_u32_pair(1, 1))
            .map_err(|e| win_err("in.SetUINT64(PAR)", e))?;
        media_type
            .SetUINT32(&MF_MT_DEFAULT_STRIDE, stride)
            .map_err(|e| win_err("in.SetUINT32(DEFAULT_STRIDE)", e))?;
    }
    Ok(media_type)
}

fn open_sink_writer_with_profile(
    tmp_path: &Path,
    width: u32,
    height: u32,
    cfg: &VideoConfig,
    enable_hw: bool,
    high_profile: bool,
) -> Result<(IMFSinkWriter, u32), VideoError> {
    let url = path_to_hstring(tmp_path);
    let attrs = create_sink_writer_attributes(enable_hw)?;
    let writer = unsafe { MFCreateSinkWriterFromURL(PCWSTR(url.as_ptr()), None, &attrs) }
        .map_err(|e| win_err("MFCreateSinkWriterFromURL", e))?;

    let out_type = create_h264_output_type(width, height, cfg.fps, cfg.bitrate, high_profile)?;
    let stream_index =
        unsafe { writer.AddStream(&out_type) }.map_err(|e| win_err("AddStream(H264)", e))?;

    let in_type = create_rgb32_input_type(width, height, cfg.fps)?;
    unsafe { writer.SetInputMediaType(stream_index, &in_type, None) }
        .map_err(|e| win_err("SetInputMediaType(RGB32)", e))?;

    unsafe { writer.BeginWriting() }.map_err(|e| win_err("BeginWriting", e))?;
    Ok((writer, stream_index))
}

fn open_sink_writer(
    tmp_path: &Path,
    width: u32,
    height: u32,
    cfg: &VideoConfig,
    enable_hw: bool,
) -> Result<(IMFSinkWriter, u32), VideoError> {
    match open_sink_writer_with_profile(tmp_path, width, height, cfg, enable_hw, true) {
        Ok(res) => Ok(res),
        Err(_) => {
            let _ = fs::remove_file(tmp_path);
            open_sink_writer_with_profile(tmp_path, width, height, cfg, enable_hw, false)
        }
    }
}

/// Streaming Media Foundation H.264 writer writing into a `.tmp.mp4` file.
pub(crate) struct MfH264Writer {
    width: u32,
    height: u32,
    fps: u32,
    frame_index: u64,
    stream_index: u32,
    hw_enabled: bool,
    tmp_path: PathBuf,
    cfg: VideoConfig,
    writer: Option<IMFSinkWriter>,
    // Drop guard AFTER COM writer so COM objects are released before MFShutdown / CoUninitialize.
    _mf_guard: ComMfGuard,
}

impl MfH264Writer {
    pub(crate) fn new(
        tmp_path: &Path,
        width: u32,
        height: u32,
        cfg: &VideoConfig,
    ) -> Result<Self, VideoError> {
        validate_dimensions_and_config(width, height, cfg)?;
        let mf_guard = ComMfGuard::init()?;

        let (writer, stream_index, hw_enabled) =
            match open_sink_writer(tmp_path, width, height, cfg, true) {
                Ok((writer, stream_index)) => (writer, stream_index, true),
                Err(_) => {
                    let _ = fs::remove_file(tmp_path);
                    let (writer, stream_index) =
                        open_sink_writer(tmp_path, width, height, cfg, false)?;
                    (writer, stream_index, false)
                }
            };

        Ok(Self {
            width,
            height,
            fps: cfg.fps,
            frame_index: 0,
            stream_index,
            hw_enabled,
            tmp_path: tmp_path.to_path_buf(),
            cfg: *cfg,
            writer: Some(writer),
            _mf_guard: mf_guard,
        })
    }

    pub(crate) fn write_rgba_frame(&mut self, rgba: &[u8]) -> Result<(), VideoError> {
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| VideoError::Encode("sink writer already finalized".into()))?;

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

        let byte_len = u32::try_from(expected_len)
            .map_err(|_| VideoError::Encode("frame size exceeds u32".into()))?;

        let buffer: IMFMediaBuffer = unsafe { MFCreateMemoryBuffer(byte_len) }
            .map_err(|e| win_err("MFCreateMemoryBuffer", e))?;

        let mut dst_ptr: *mut u8 = std::ptr::null_mut();
        unsafe { buffer.Lock(&mut dst_ptr, None, None) }
            .map_err(|e| win_err("IMFMediaBuffer::Lock", e))?;

        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_len) };
        for (src, dst) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_slice.as_chunks_mut::<4>().0.iter_mut())
        {
            // Top-down RGBA8 -> MFVideoFormat_RGB32 (little-endian BGRX).
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = 255;
        }

        let unlock_res = unsafe { buffer.Unlock() };
        if let Err(err) = unlock_res {
            return Err(win_err("IMFMediaBuffer::Unlock", err));
        }

        unsafe { buffer.SetCurrentLength(byte_len) }
            .map_err(|e| win_err("IMFMediaBuffer::SetCurrentLength", e))?;

        let sample: IMFSample =
            unsafe { MFCreateSample() }.map_err(|e| win_err("MFCreateSample", e))?;
        unsafe { sample.AddBuffer(&buffer) }.map_err(|e| win_err("IMFSample::AddBuffer", e))?;

        let fps_i64 = i64::from(self.fps);
        let idx = i64::try_from(self.frame_index)
            .map_err(|_| VideoError::Encode("frame index overflow".into()))?;
        let next_idx = idx + 1;
        let sample_time = (idx * HNS_PER_SECOND) / fps_i64;
        let next_time = (next_idx * HNS_PER_SECOND) / fps_i64;
        let sample_duration = (next_time - sample_time).max(1);

        let write_res = unsafe {
            sample
                .SetSampleTime(sample_time)
                .map_err(|e| win_err("IMFSample::SetSampleTime", e))?;
            sample
                .SetSampleDuration(sample_duration)
                .map_err(|e| win_err("IMFSample::SetSampleDuration", e))?;
            writer.WriteSample(self.stream_index, &sample)
        };
        if let Err(err) = write_res {
            if self.frame_index == 0 && self.hw_enabled {
                drop(sample);
                drop(buffer);
                drop(self.writer.take());
                let _ = fs::remove_file(&self.tmp_path);
                self.hw_enabled = false;
                let (sw_writer, sw_stream) =
                    open_sink_writer(&self.tmp_path, self.width, self.height, &self.cfg, false)?;
                self.stream_index = sw_stream;
                self.writer = Some(sw_writer);
                return self.write_rgba_frame(rgba);
            }
            return Err(win_err("IMFSinkWriter::WriteSample", err));
        }

        self.frame_index += 1;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), VideoError> {
        if let Some(writer) = self.writer.take() {
            unsafe { writer.Finalize() }.map_err(|e| win_err("IMFSinkWriter::Finalize", e))?;
            drop(writer);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::{TempFileGuard, VideoQuality};
    use windows::Win32::Media::MediaFoundation::{
        MFCreateSourceReaderFromURL, MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,
        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
    };

    fn unique_temp_mp4(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "splat_video_unit_{name}_{}_{}.mp4",
            std::process::id(),
            id
        ))
    }

    #[test]
    fn test_mf_roundtrip_upright_and_rgb_not_swapped() {
        let out_path = unique_temp_mp4("roundtrip");
        let _cleanup = TempFileGuard::new(out_path.clone());

        let width = 64u32;
        let height = 64u32;
        let mut frame = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let (r, g, b) = if y < height / 2 && x < width / 2 {
                    (255, 0, 0) // top-left = pure red
                } else if y >= height / 2 && x >= width / 2 {
                    (0, 0, 255) // bottom-right = pure blue
                } else {
                    (20, 20, 20)
                };
                frame[idx] = r;
                frame[idx + 1] = g;
                frame[idx + 2] = b;
                frame[idx + 3] = 255;
            }
        }
        let frames = vec![frame; 6];
        let cfg = VideoConfig {
            duration_ms: 200,
            fps: 30,
            max_edge: 1280,
            bitrate: 2_000_000,
            quality: VideoQuality::High,
        };

        let mut writer = match MfH264Writer::new(&out_path, width, height, &cfg) {
            Ok(w) => w,
            Err(VideoError::MediaFeaturePackMissing(_)) => return,
            Err(other) => panic!("MF writer init failed: {other}"),
        };
        for frame in &frames {
            writer.write_rgba_frame(frame).expect("MF write frame");
        }
        writer.finish().expect("MF finish");

        let _mf = ComMfGuard::init().expect("MF init for decode");
        let url = path_to_hstring(&out_path);
        let mut reader_attrs: Option<IMFAttributes> = None;
        unsafe { MFCreateAttributes(&mut reader_attrs, 1) }.expect("reader attrs");
        let reader_attrs = reader_attrs.expect("reader attrs");
        unsafe { reader_attrs.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1) }
            .expect("enable video processing");
        let reader = unsafe { MFCreateSourceReaderFromURL(PCWSTR(url.as_ptr()), &reader_attrs) }
            .expect("MFCreateSourceReaderFromURL");

        let out_rgb32 = unsafe { MFCreateMediaType() }.expect("media type");
        unsafe {
            out_rgb32
                .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                .unwrap();
            out_rgb32
                .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)
                .unwrap();
            reader
                .SetCurrentMediaType(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    None,
                    &out_rgb32,
                )
                .expect("SetCurrentMediaType RGB32");
        }
        let actual_type =
            unsafe { reader.GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32) }
                .expect("GetCurrentMediaType");
        let decoded_stride = unsafe { actual_type.GetUINT32(&MF_MT_DEFAULT_STRIDE) }
            .map(|v| v as i32)
            .unwrap_or((width * 4) as i32);

        let mut sample = None;
        for _ in 0..16 {
            let mut flags = 0u32;
            let mut next = None;
            unsafe {
                reader
                    .ReadSample(
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                        0,
                        None,
                        Some(&mut flags),
                        None,
                        Some(&mut next),
                    )
                    .expect("ReadSample");
            }
            if next.is_some() {
                sample = next;
                break;
            }
            if (flags & 0x0000_0002) != 0 {
                break;
            }
        }
        let sample = sample.expect("decoded video sample");
        let buffer = unsafe { sample.ConvertToContiguousBuffer() }.expect("contiguous buffer");
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len = 0u32;
        unsafe { buffer.Lock(&mut ptr, None, Some(&mut len)) }.expect("Lock");
        let decoded = unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec();
        unsafe { buffer.Unlock() }.expect("Unlock");

        assert_eq!(decoded.len(), (width * height * 4) as usize);

        // Normalize decoded rows to top-down in case IMFSourceReader outputs bottom-up RGB32.
        let row_bytes = (width * 4) as usize;
        let row_idx = |y: u32| -> usize {
            if decoded_stride < 0 {
                (height - 1 - y) as usize * row_bytes
            } else {
                y as usize * row_bytes
            }
        };

        // Top-left (8, 8) in RGB32 ([B, G, R, X]) must be red-dominant (upright + R/B intact).
        let tl = row_idx(8) + 8 * 4;
        assert!(
            decoded[tl + 2] > 180 && decoded[tl] < 60,
            "expected upright red at top-left (8,8), stride={decoded_stride}, got BGRA {:?}",
            &decoded[tl..tl + 4]
        );

        // Bottom-right (56, 56) in RGB32 ([B, G, R, X]) must be blue-dominant.
        let br = row_idx(56) + 56 * 4;
        assert!(
            decoded[br] > 180 && decoded[br + 2] < 60,
            "expected upright blue at bottom-right (56,56), stride={decoded_stride}, got BGRA {:?}",
            &decoded[br..br + 4]
        );
    }
}
