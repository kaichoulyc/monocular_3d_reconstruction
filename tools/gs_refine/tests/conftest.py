"""Pytest isolation guard so root Splat Studio runs skip tools/gs_refine."""

from __future__ import annotations

from pathlib import Path

import pytest

_SUBPROJECT_ROOT = Path(__file__).resolve().parents[1]


def pytest_ignore_collect(
    collection_path: Path, config: pytest.Config
) -> bool | None:
    """Ignore subproject tests when pytest runs from the parent Splat Studio."""
    del collection_path
    return config.rootpath.resolve() != _SUBPROJECT_ROOT.resolve()
