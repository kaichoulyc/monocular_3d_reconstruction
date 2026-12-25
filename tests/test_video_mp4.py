"""Tests for server-side WebM to H.264 MP4 transcoding fallback."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from splat_studio.layered.video import (
    MAX_VIDEO_BYTES,
    FfmpegUnavailableError,
    VideoSessionManager,
    transcode_to_mp4,
)
from splat_studio.server import app


def test_transcode_to_mp4_validates_payload_and_missing_ffmpeg() -> None:
    """Reject empty or oversized payloads and detect missing ffmpeg binary."""
    with pytest.raises(ValueError, match="empty"):
        transcode_to_mp4(b"")

    with pytest.raises(ValueError, match="256 MB"):
        transcode_to_mp4(b"x" * (MAX_VIDEO_BYTES + 1))

    with (
        patch("splat_studio.layered.video.shutil.which", return_value=None),
        pytest.raises(FfmpegUnavailableError, match="ffmpeg"),
    ):
        transcode_to_mp4(b"webm-stub")


def test_transcode_to_mp4_roundtrip_with_ffmpeg(tmp_path: Path) -> None:
    """Transcode a synthetic WebM clip to faststart H.264 MP4 when available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg binary not available on PATH")

    sample = tmp_path / "sample.webm"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:d=0.1:r=20",
            "-c:v",
            "libvpx",
            "-f",
            "webm",
            str(sample),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )

    mp4_bytes = transcode_to_mp4(sample.read_bytes())
    assert len(mp4_bytes) > 200
    assert b"ftyp" in mp4_bytes[:64]


def test_video_mp4_endpoint_handles_empty_missing_and_success() -> None:
    """Verify HTTP status codes and response media type for /api/video/mp4."""
    client = TestClient(app)

    empty = client.post("/api/video/mp4", content=b"")
    assert empty.status_code == 400

    with patch(
        "splat_studio.layered.video.transcode_to_mp4",
        side_effect=FfmpegUnavailableError("ffmpeg missing"),
    ):
        unavailable = client.post("/api/video/mp4", content=b"webm")
    assert unavailable.status_code == 503

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42"
    with patch(
        "splat_studio.layered.video.transcode_to_mp4",
        return_value=fake_mp4,
    ):
        ok = client.post("/api/video/mp4", content=b"webm")
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("video/mp4")
    assert ok.content == fake_mp4


def test_video_session_manager_validation_and_roundtrip() -> None:
    """Validate session config, frame uploads, cancel cleanup, and ffmpeg."""
    manager = VideoSessionManager()
    with pytest.raises(ValueError, match="even"):
        manager.create_session(width=63, height=64, fps=30)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg binary not available on PATH")

    sid = manager.create_session(
        width=64, height=64, fps=24, crf=14, preset="fast"
    )
    png_bytes = subprocess.run(
        [
            ffmpeg_bin,
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=0.05:r=20",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout
    manager.add_frame(sid, 0, png_bytes)
    manager.add_frame(sid, 1, png_bytes)
    manager.add_frame(sid, 2, png_bytes)
    mp4_bytes = manager.finalize_session(sid)
    assert len(mp4_bytes) > 200
    assert b"ftyp" in mp4_bytes[:64]

    sid_cancel = manager.create_session(width=64, height=64, fps=24)
    manager.cancel_session(sid_cancel)
    with pytest.raises(KeyError):
        manager.add_frame(sid_cancel, 0, png_bytes)


def test_video_sessions_endpoints() -> None:
    """Verify HTTP routes for creating, uploading, finalizing, and canceling."""
    client = TestClient(app)
    bad = client.post(
        "/api/video/sessions", json={"width": 63, "height": 64, "fps": 30}
    )
    assert bad.status_code == 400

    with patch(
        "splat_studio.layered.video.shutil.which", return_value="ffmpeg"
    ):
        created = client.post(
            "/api/video/sessions", json={"width": 64, "height": 64, "fps": 30}
        )
        assert created.status_code == 200
        sid = created.json()["session_id"]

        put_ok = client.put(
            f"/api/video/sessions/{sid}/frames/0", content=b"png-frame"
        )
        assert put_ok.status_code == 200

        deleted = client.delete(f"/api/video/sessions/{sid}")
        assert deleted.status_code == 200

        missing = client.post(f"/api/video/sessions/{sid}/finalize")
        assert missing.status_code == 404
