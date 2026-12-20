"""Shared pytest fixtures for Splat Studio test isolation."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_autosave_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redirect autosaves to a temporary directory during all tests."""
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(tmp_path / "autosave"))
