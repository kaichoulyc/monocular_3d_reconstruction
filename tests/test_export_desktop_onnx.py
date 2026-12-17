"""Unit tests for Phase 0 ONNX export, Hugging Face manifest, and parity gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.export_desktop_onnx import (
    ModelArtifact,
    ParityReport,
    assert_parity_thresholds,
    compute_sha256,
    write_manifest,
)


def test_write_manifest_uses_huggingface_urls(
    tmp_path: Path,
) -> None:
    """Verify manifest uses Hugging Face resolve URLs without Google Drive."""
    artifacts = [
        ModelArtifact(
            "birefnet", "birefnet.onnx", 1234, "a" * 64, ["input"], ["output"]
        ),
        ModelArtifact(
            "lama",
            "lama.onnx",
            5678,
            "b" * 64,
            ["image", "mask"],
            ["inpainted"],
        ),
        ModelArtifact(
            "moge2",
            "moge2.onnx",
            9012,
            "c" * 64,
            ["image", "num_tokens"],
            ["points", "normal", "mask", "metric_scale"],
        ),
    ]
    out = tmp_path / "manifest.json"
    write_manifest(artifacts, out, hf_repo="Kaichoulyc/splat-studio-onnx")
    raw = out.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["version"] == 1
    assert len(data["models"]) == 3
    for entry in data["models"]:
        expected_url = (
            "https://huggingface.co/Kaichoulyc/splat-studio-onnx/resolve/main/"
            f"{entry['filename']}?download=true"
        )
        assert entry["url"] == expected_url
        assert "gdrive_file_id" not in entry
        assert len(entry["sha256"]) == 64
        assert entry["mirror_urls"] == []
    assert "drive.google.com" not in raw


def test_parity_thresholds_reject_regression() -> None:
    """Verify parity thresholds accept valid reports and reject regressions."""
    ok = ParityReport(0.99, "CPU", 35.0, 0.01, 0.995)
    assert_parity_thresholds(ok)
    ok_dml = ParityReport(0.99, "DirectML", 42.0, 0.01, 0.995)
    assert_parity_thresholds(ok_dml)

    regressions = [
        ParityReport(0.95, "CPU", 35.0, 0.01, 0.995),
        ParityReport(0.99, "Vulkan", 35.0, 0.01, 0.995),
        ParityReport(0.99, "CPU", 35.0, 0.05, 0.995),
        ParityReport(0.99, "CPU", 35.0, -0.01, 0.995),
        ParityReport(0.99, "CPU", 35.0, 0.01, 0.90),
        ParityReport(0.99, "CPU", 10.0, 0.01, 0.995),
        ParityReport(float("nan"), "CPU", 35.0, 0.01, 0.995),
        ParityReport(0.99, "CPU", float("nan"), 0.01, 0.995),
        ParityReport(0.99, "CPU", 35.0, float("nan"), 0.995),
        ParityReport(0.99, "CPU", 35.0, 0.01, float("nan")),
        ParityReport(0.99, "CPU", float("inf"), 0.01, 0.995),
    ]
    for bad in regressions:
        with pytest.raises(ValueError):
            assert_parity_thresholds(bad)


def test_compute_sha256_matches_known_digest(tmp_path: Path) -> None:
    """Verify compute_sha256 returns exact lowercase hex SHA-256."""
    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"splat-studio")
    digest = compute_sha256(sample)
    assert len(digest) == 64
    assert digest == digest.lower()
    assert (
        digest
        == "9aab83611a94876b02a2b7f48a6d4413177e97748f72e608640f316c9109e8ec"
    )
