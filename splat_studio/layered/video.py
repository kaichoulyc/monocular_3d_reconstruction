"""Server-side WebM to H.264 MP4 transcoding fallback via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_VIDEO_BYTES = 64 * 1024 * 1024
_TRANSCODE_TIMEOUT_S = 60


class VideoTranscodeError(RuntimeError):
    """Raised when uploaded video bytes cannot be transcoded to MP4."""


class FfmpegUnavailableError(VideoTranscodeError):
    """Raised when the ffmpeg binary is not available on PATH."""


def _ffmpeg_command(ffmpeg_bin: str, src: Path, dst: Path) -> list[str]:
    """Build the H.264 MP4 ffmpeg transcode command."""
    return [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-movflags",
        "+faststart",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-an",
        str(dst),
    ]


def transcode_to_mp4(payload: bytes) -> bytes:
    """Transcode an uploaded video payload into an H.264 MP4 byte stream.

    Args:
        payload: Raw recorded video bytes (typically WebM).

    Returns:
        Encoded ``video/mp4`` byte payload with faststart moov atom.

    Raises:
        ValueError: If ``payload`` is empty or exceeds ``MAX_VIDEO_BYTES``.
        FfmpegUnavailableError: If ``ffmpeg`` is not installed on PATH.
        VideoTranscodeError: If ``ffmpeg`` fails to produce a non-empty MP4.
    """
    if not payload:
        raise ValueError("Video payload is empty.")
    if len(payload) > MAX_VIDEO_BYTES:
        raise ValueError("Video payload exceeds the 64 MB limit.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FfmpegUnavailableError(
            "ffmpeg is required to convert recorded video to MP4."
        )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        src = tmp_path / "input.webm"
        dst = tmp_path / "output.mp4"
        src.write_bytes(payload)
        try:
            result = subprocess.run(
                _ffmpeg_command(ffmpeg_bin, src, dst),
                capture_output=True,
                timeout=_TRANSCODE_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise VideoTranscodeError(f"MP4 conversion failed: {exc}") from exc
        if result.returncode != 0 or not dst.is_file():
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            detail = stderr.splitlines()[-1] if stderr else "ffmpeg failed"
            raise VideoTranscodeError(f"MP4 conversion failed: {detail}")
        mp4_bytes = dst.read_bytes()
    if not mp4_bytes:
        raise VideoTranscodeError("MP4 conversion produced an empty file.")
    return mp4_bytes
