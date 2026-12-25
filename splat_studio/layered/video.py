"""Server-side video transcoding and frame-sequence encoding via ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

MAX_VIDEO_BYTES = 256 * 1024 * 1024
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 3600
MAX_VIDEO_DIM = 4096
MAX_ACTIVE_SESSIONS = 6
_SESSION_TTL_S = 1800.0
_TRANSCODE_TIMEOUT_S = 90
_ENCODE_TIMEOUT_S = 300
_VALID_PRESETS = frozenset({"fast", "medium", "slow"})


class VideoTranscodeError(RuntimeError):
    """Raised when uploaded video bytes cannot be transcoded to MP4."""


class FfmpegUnavailableError(VideoTranscodeError):
    """Raised when the ffmpeg binary is not available on PATH."""


def is_ffmpeg_available() -> bool:
    """Return True when the ``ffmpeg`` executable is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FfmpegUnavailableError(
            "ffmpeg is required to encode video to MP4."
        )
    return ffmpeg_bin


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
        "medium",
        "-crf",
        "15",
        "-an",
        str(dst),
    ]


def _run_ffmpeg(cmd: list[str], timeout_s: int) -> None:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoTranscodeError(f"MP4 conversion failed: {exc}") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        detail = stderr.splitlines()[-1] if stderr else "ffmpeg failed"
        raise VideoTranscodeError(f"MP4 conversion failed: {detail}")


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
        raise ValueError("Video payload exceeds the 256 MB limit.")

    ffmpeg_bin = _require_ffmpeg()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        src = tmp_path / "input.webm"
        dst = tmp_path / "output.mp4"
        src.write_bytes(payload)
        _run_ffmpeg(_ffmpeg_command(ffmpeg_bin, src, dst), _TRANSCODE_TIMEOUT_S)
        if not dst.is_file():
            raise VideoTranscodeError("MP4 conversion produced no output file.")
        mp4_bytes = dst.read_bytes()
    if not mp4_bytes:
        raise VideoTranscodeError("MP4 conversion produced an empty file.")
    return mp4_bytes


@dataclass(frozen=True)
class VideoSessionConfig:
    """Validated encoding settings for a frame-sequence session."""

    width: int
    height: int
    fps: int
    crf: int = 14
    preset: str = "slow"


@dataclass
class _VideoSession:
    config: VideoSessionConfig
    directory: Path
    created_at: float = field(default_factory=time.monotonic)
    frames: set[int] = field(default_factory=set)


def _validate_session_config(config: VideoSessionConfig) -> None:
    if (
        config.width < 2
        or config.height < 2
        or config.width > MAX_VIDEO_DIM
        or config.height > MAX_VIDEO_DIM
    ):
        raise ValueError("Video dimensions must be between 2 and 4096 pixels.")
    if config.width % 2 != 0 or config.height % 2 != 0:
        raise ValueError("Video dimensions must be even.")
    if not (1 <= config.fps <= 120):
        raise ValueError("FPS must be between 1 and 120.")
    if not (0 <= config.crf <= 30):
        raise ValueError("CRF must be between 0 and 30.")
    if config.preset not in _VALID_PRESETS:
        raise ValueError("Preset must be fast, medium, or slow.")


def _frames_ffmpeg_command(
    ffmpeg_bin: str,
    config: VideoSessionConfig,
    src_pattern: Path,
    dst: Path,
) -> list[str]:
    return [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(config.fps),
        "-i",
        str(src_pattern),
        "-c:v",
        "libx264",
        "-crf",
        str(config.crf),
        "-preset",
        config.preset,
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-movflags",
        "+faststart",
        "-an",
        str(dst),
    ]


class VideoSessionManager:
    """Manages temporary PNG frame sequences encoded via ffmpeg."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _VideoSession] = {}

    def _purge_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if now - sess.created_at > _SESSION_TTL_S
        ]
        for sid in expired:
            sess = self._sessions.pop(sid)
            shutil.rmtree(sess.directory, ignore_errors=True)

    def create_session(
        self,
        width: int,
        height: int,
        fps: int,
        crf: int = 14,
        preset: str = "slow",
    ) -> str:
        """Create a new frame-sequence encoding session."""
        config = VideoSessionConfig(
            width=int(width),
            height=int(height),
            fps=int(fps),
            crf=int(crf),
            preset=preset,
        )
        _validate_session_config(config)
        _require_ffmpeg()

        with self._lock:
            self._purge_expired_locked()
            if len(self._sessions) >= MAX_ACTIVE_SESSIONS:
                raise VideoTranscodeError(
                    "Too many active video export sessions."
                )
            session_id = uuid.uuid4().hex
            directory = Path(tempfile.mkdtemp(prefix="splat_video_"))
            self._sessions[session_id] = _VideoSession(
                config=config,
                directory=directory,
            )
            return session_id

    def add_frame(self, session_id: str, index: int, png_bytes: bytes) -> None:
        """Store a single PNG frame for ``session_id``."""
        if not (0 <= index < MAX_FRAMES):
            raise ValueError(f"Frame index must be in [0, {MAX_FRAMES}).")
        if not png_bytes:
            raise ValueError("Frame payload is empty.")
        if len(png_bytes) > MAX_FRAME_BYTES:
            raise ValueError("Frame payload exceeds the 32 MB limit.")

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError("Video export session not found.")
            frame_path = session.directory / f"frame_{index:06d}.png"
            frame_path.write_bytes(png_bytes)
            session.frames.add(index)

    def finalize_session(self, session_id: str) -> bytes:
        """Encode stored PNG frames to H.264 MP4 and clean up session."""
        ffmpeg_bin = _require_ffmpeg()
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise KeyError("Video export session not found.")
        try:
            if len(session.frames) < 2:
                raise VideoTranscodeError(
                    "At least 2 frames are required to encode a video."
                )
            pattern = session.directory / "frame_%06d.png"
            dst = session.directory / "output.mp4"
            cmd = _frames_ffmpeg_command(
                ffmpeg_bin, session.config, pattern, dst
            )
            _run_ffmpeg(cmd, _ENCODE_TIMEOUT_S)
            if not dst.is_file():
                raise VideoTranscodeError(
                    "MP4 encoding produced no output file."
                )
            mp4_bytes = dst.read_bytes()
            if not mp4_bytes:
                raise VideoTranscodeError(
                    "MP4 encoding produced an empty file."
                )
            return mp4_bytes
        finally:
            shutil.rmtree(session.directory, ignore_errors=True)

    def cancel_session(self, session_id: str) -> None:
        """Abort and remove a session if it exists."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            shutil.rmtree(session.directory, ignore_errors=True)
