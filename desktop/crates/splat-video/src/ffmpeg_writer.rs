//! FFmpeg (`libx264`) H.264 `.mp4` writer for DaVinci-Resolve-ready exports.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::OnceLock;
use std::thread::{self, JoinHandle};

use crate::{validate_dimensions_and_config, VideoConfig, VideoError};

const MAX_STDERR_BYTES: usize = 64 * 1024;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static DEFAULT_FFMPEG_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

fn new_hidden_command(program: &Path) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn encoder_output_has_libx264(stdout: &str) -> bool {
    stdout
        .lines()
        .any(|line| line.split_whitespace().nth(1) == Some("libx264"))
}

/// Probe a specific `ffmpeg` executable path and confirm it advertises `libx264`.
pub(crate) fn probe_ffmpeg_path(candidate: &Path) -> Option<PathBuf> {
    let output = new_hidden_command(candidate)
        .args(["-hide_banner", "-encoders"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    encoder_output_has_libx264(&stdout).then(|| candidate.to_path_buf())
}

/// Probe `SPLAT_FFMPEG_PATH` first, then `ffmpeg` on `PATH`; cached for the process lifetime.
pub(crate) fn probe_default_ffmpeg() -> Option<PathBuf> {
    DEFAULT_FFMPEG_PROBE
        .get_or_init(|| {
            if let Some(env_path) = std::env::var_os("SPLAT_FFMPEG_PATH") {
                if !env_path.is_empty() {
                    if let Some(found) = probe_ffmpeg_path(Path::new(&env_path)) {
                        return Some(found);
                    }
                }
            }
            probe_ffmpeg_path(Path::new("ffmpeg"))
        })
        .clone()
}

fn spawn_stderr_reader(mut stderr: impl Read + Send + 'static) -> JoinHandle<String> {
    thread::Builder::new()
        .name("splat-ffmpeg-stderr".into())
        .spawn(move || {
            let mut captured = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if captured.len() < MAX_STDERR_BYTES {
                            let remaining = MAX_STDERR_BYTES - captured.len();
                            captured.extend_from_slice(&chunk[..n.min(remaining)]);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            String::from_utf8_lossy(&captured).trim().to_string()
        })
        .expect("spawn ffmpeg stderr reader thread")
}

/// Streaming FFmpeg `libx264` writer producing 8-bit `yuv420p` High Profile Rec.709 `+faststart` MP4s.
pub(crate) struct FfmpegH264Writer {
    width: u32,
    height: u32,
    expected_len: usize,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stderr_thread: Option<JoinHandle<String>>,
}

impl FfmpegH264Writer {
    pub(crate) fn new(
        ffmpeg_path: &Path,
        tmp_path: &Path,
        width: u32,
        height: u32,
        cfg: &VideoConfig,
    ) -> Result<Self, VideoError> {
        validate_dimensions_and_config(width, height, cfg)?;
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| VideoError::Encode("frame byte size overflow".into()))?;

        let size_arg = format!("{width}x{height}");
        let fps_arg = cfg.fps.to_string();
        let gop_arg = cfg.fps.saturating_mul(2).max(1).to_string();
        let crf_arg = cfg.quality.crf().to_string();

        let mut cmd = new_hidden_command(ffmpeg_path);
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "pipe:0",
            "-vf",
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-g",
            &gop_arg,
            "-crf",
            &crf_arg,
            "-preset",
            cfg.quality.x264_preset(),
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
        ])
        .arg(tmp_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| VideoError::Encode(format!("failed to spawn ffmpeg: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| VideoError::Encode("ffmpeg stdin pipe unavailable".into()))?;
        let stderr_thread = child.stderr.take().map(spawn_stderr_reader);

        Ok(Self {
            width,
            height,
            expected_len,
            child: Some(child),
            stdin: Some(stdin),
            stderr_thread,
        })
    }

    pub(crate) fn write_rgba_frame(&mut self, rgba: &[u8]) -> Result<(), VideoError> {
        if rgba.len() != self.expected_len {
            return Err(VideoError::Encode(format!(
                "expected {} RGBA bytes for {}x{}, got {}",
                self.expected_len,
                self.width,
                self.height,
                rgba.len()
            )));
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(VideoError::Encode("ffmpeg writer already finalized".into()));
        };
        if let Err(err) = stdin.write_all(rgba) {
            drop(self.stdin.take());
            let status_note = self
                .child
                .take()
                .and_then(|mut c| c.wait().ok())
                .map(|s| format!(" (exit {s})"))
                .unwrap_or_default();
            let stderr_note = self
                .stderr_thread
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            return Err(if stderr_note.is_empty() {
                VideoError::Encode(format!("ffmpeg pipe write failed{status_note}: {err}"))
            } else {
                VideoError::Encode(format!(
                    "ffmpeg pipe write failed{status_note}: {stderr_note}"
                ))
            });
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), VideoError> {
        drop(self.stdin.take());
        let Some(mut child) = self.child.take() else {
            return Err(VideoError::Encode("ffmpeg writer already finalized".into()));
        };
        let status = child
            .wait()
            .map_err(|e| VideoError::Encode(format!("failed waiting for ffmpeg: {e}")))?;
        let stderr = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(if stderr.is_empty() {
                VideoError::Encode(format!("ffmpeg exited with status {status}"))
            } else {
                VideoError::Encode(format!("ffmpeg exited with status {status}: {stderr}"))
            });
        }
        Ok(())
    }
}

impl Drop for FfmpegH264Writer {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(thread) = self.stderr_thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::{TempFileGuard, UnifiedVideoWriter, VideoConfig, VideoQuality};

    fn unique_temp_mp4(name: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "splat_video_ffmpeg_{name}_{}_{}.mp4",
            std::process::id(),
            id
        ))
    }

    fn quadrant_frame(width: u32, height: u32, frame_idx: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (width * height * 4) as usize];
        let shift = ((frame_idx * 4) % 16) as u8;
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                let (r, g, b) = if y < height / 2 && x < width / 2 {
                    (255 - shift, 0, 0)
                } else if y >= height / 2 && x >= width / 2 {
                    (0, 0, 255 - shift)
                } else {
                    (20, 24, 30)
                };
                buf[idx] = r;
                buf[idx + 1] = g;
                buf[idx + 2] = b;
                buf[idx + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn test_ffmpeg_roundtrip_davinci_h264_high_bt709() {
        let Some(ffmpeg_path) = probe_default_ffmpeg() else {
            return;
        };
        let out_path = unique_temp_mp4("davinci_bt709");
        let _cleanup = TempFileGuard::new(out_path.clone());

        let width = 64u32;
        let height = 64u32;
        let cfg = VideoConfig {
            duration_ms: 200,
            fps: 30,
            max_edge: 1280,
            bitrate: 35_000_000,
            quality: VideoQuality::High,
        };

        let mut writer = FfmpegH264Writer::new(&ffmpeg_path, &out_path, width, height, &cfg)
            .expect("create FfmpegH264Writer");
        for i in 0..6 {
            writer
                .write_rgba_frame(&quadrant_frame(width, height, i))
                .expect("write frame");
        }
        writer.finish().expect("finish ffmpeg encode");

        let meta = std::fs::metadata(&out_path).expect("output mp4 exists");
        assert!(
            meta.len() > 256,
            "expected non-empty mp4, got {}",
            meta.len()
        );

        if let Ok(output) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,profile,pix_fmt,color_space,color_range,color_primaries,color_transfer",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(&out_path)
            .output()
        {
            assert!(output.status.success(), "ffprobe failed");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("codec_name=h264"), "stdout:\n{stdout}");
            assert!(stdout.contains("profile=High"), "stdout:\n{stdout}");
            assert!(stdout.contains("pix_fmt=yuv420p"), "stdout:\n{stdout}");
            assert!(stdout.contains("color_space=bt709"), "stdout:\n{stdout}");
            assert!(stdout.contains("color_range=tv"), "stdout:\n{stdout}");
            assert!(
                stdout.contains("color_primaries=bt709"),
                "stdout:\n{stdout}"
            );
            assert!(stdout.contains("color_transfer=bt709"), "stdout:\n{stdout}");
        }
    }

    #[test]
    fn test_missing_ffmpeg_falls_back_to_native_writer() {
        let out_path = unique_temp_mp4("fallback_native");
        let tmp_path = crate::temp_mp4_path(&out_path);
        let _cleanup = TempFileGuard::new(out_path.clone());
        let _tmp_cleanup = TempFileGuard::new(tmp_path.clone());

        let width = 64u32;
        let height = 64u32;
        let cfg = VideoConfig {
            duration_ms: 200,
            fps: 30,
            max_edge: 1280,
            bitrate: 2_000_000,
            quality: VideoQuality::High,
        };

        let writer = UnifiedVideoWriter::new_with_ffmpeg_override(
            &tmp_path,
            width,
            height,
            &cfg,
            Some(Path::new("__nonexistent_ffmpeg__")),
        );
        let mut writer = match writer {
            Ok(w) => w,
            Err(crate::VideoError::MediaFeaturePackMissing(_)) => return,
            Err(other) => panic!("unexpected fallback error: {other}"),
        };
        assert!(
            matches!(writer, UnifiedVideoWriter::Native(_)),
            "expected fallback to Native writer when ffmpeg is missing"
        );
        for i in 0..6 {
            writer
                .write_rgba_frame(&quadrant_frame(width, height, i))
                .expect("native fallback write frame");
        }
        writer.finish().expect("native fallback finish");
        std::fs::rename(&tmp_path, &out_path).expect("rename tmp mp4");

        let bytes = std::fs::read(&out_path).expect("read fallback mp4");
        assert!(bytes.len() > 512);
        assert_eq!(&bytes[4..8], b"ftyp");
        assert!(!tmp_path.exists(), ".tmp.mp4 must not be left over");
    }

    #[test]
    fn test_ffmpeg_drop_without_finish_does_not_hang_or_leak_child() {
        let Some(ffmpeg_path) = probe_default_ffmpeg() else {
            return;
        };
        let out_path = unique_temp_mp4("drop_no_finish");
        let _cleanup = TempFileGuard::new(out_path.clone());
        let cfg = VideoConfig {
            duration_ms: 200,
            fps: 30,
            max_edge: 1280,
            bitrate: 2_000_000,
            quality: VideoQuality::Standard,
        };
        let mut writer = FfmpegH264Writer::new(&ffmpeg_path, &out_path, 64, 64, &cfg)
            .expect("create FfmpegH264Writer");
        writer
            .write_rgba_frame(&quadrant_frame(64, 64, 0))
            .expect("write 1 frame");
        drop(writer);
    }

    #[test]
    fn test_encoder_output_has_libx264_exact_token() {
        assert!(encoder_output_has_libx264(
            "Encoders:\n ------\n V....D libx264              libx264 H.264 / AVC\n"
        ));
        assert!(!encoder_output_has_libx264(
            " V....D libx264rgb           libx264 H.264 / AVC RGB\n"
        ));
        assert!(!encoder_output_has_libx264(
            " V....D h264_nvenc           NVIDIA NVENC (alternative to libx264)\n"
        ));
    }
}
