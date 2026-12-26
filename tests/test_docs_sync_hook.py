"""Unit tests for the .agents documentation-sync hook."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

HOOK_PATH = (
    Path(__file__).resolve().parents[1]
    / ".agents"
    / "scripts"
    / "check_docs_sync.py"
)


def _load_hook() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_docs_sync", HOOK_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_path_classification() -> None:
    """Verify code/doc path and git commit command matchers."""
    hook = _load_hook()
    assert hook.is_code_path("splat_studio/server.py")
    assert hook.is_code_path("tests/test_windows_compat.py")
    assert hook.is_code_path("desktop/crates/splat-app/src/ui.rs")
    assert hook.is_code_path("tools/gs_refine/train.py")
    assert hook.is_code_path("Makefile")
    assert hook.is_code_path("pyproject.toml")
    assert not hook.is_code_path("web/viewer.js")
    assert not hook.is_code_path("frontend/src/App.tsx")
    assert not hook.is_code_path("run.ps1")
    assert not hook.is_code_path("run.bat")
    assert not hook.is_code_path("docs/kb/tools.md")

    assert hook.is_doc_path("docs/kb/tools.md")
    assert hook.is_doc_path("docs/kb/features/subject-focus.md")
    assert hook.is_doc_path("README.md")
    assert hook.is_doc_path("THIRD_PARTY_NOTICES.md")
    assert not hook.is_doc_path("splat_studio/server.py")

    assert hook.is_git_commit_command("git commit -m 'feat: x'")
    assert not hook.is_git_commit_command("git status")
    assert not hook.is_git_commit_command("DOCS_SYNC_SKIP=1 git commit -m 'x'")


def test_pre_tool_use_denies_unsynced_commit() -> None:
    """Verify git commit is denied when code is staged without docs."""
    hook = _load_hook()
    payload: dict[str, object] = {
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "git commit -m 'feat: zoom'"},
        }
    }
    denied = hook.evaluate_pre_tool_use(payload, ["splat_studio/server.py"])
    assert denied.get("decision") == "deny"

    allowed = hook.evaluate_pre_tool_use(
        payload, ["splat_studio/server.py", "docs/kb/tools.md"]
    )
    assert allowed == {}

    allowed_feature = hook.evaluate_pre_tool_use(
        payload, ["splat_studio/server.py", "docs/kb/features/subject-focus.md"]
    )
    assert allowed_feature == {}

    allowed_notices = hook.evaluate_pre_tool_use(
        payload, ["splat_studio/server.py", "THIRD_PARTY_NOTICES.md"]
    )
    assert allowed_notices == {}


def test_pre_tool_use_allows_non_commit_and_skip() -> None:
    """Verify non-commit commands and DOCS_SYNC_SKIP=1 are allowed."""
    hook = _load_hook()
    status_payload: dict[str, object] = {
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "git status"},
        }
    }
    assert (
        hook.evaluate_pre_tool_use(status_payload, ["splat_studio/server.py"])
        == {}
    )

    skip_payload: dict[str, object] = {
        "toolCall": {
            "name": "run_command",
            "args": {
                "CommandLine": "DOCS_SYNC_SKIP=1 git commit -m 'refactor'"
            },
        }
    }
    assert (
        hook.evaluate_pre_tool_use(skip_payload, ["splat_studio/server.py"])
        == {}
    )


def test_stop_hook_guards_uncommitted_code_only() -> None:
    """Verify Stop hook prompts once when code is dirty without docs."""
    hook = _load_hook()
    dirty_payload: dict[str, object] = {
        "continuationActive": False,
        "terminationReason": "NO_TOOL_CALL",
    }
    res = hook.evaluate_stop(dirty_payload, ["splat_studio/server.py"])
    assert res.get("decision") == "continue"

    assert (
        hook.evaluate_stop(
            dirty_payload, ["splat_studio/server.py", "docs/kb/tools.md"]
        )
        == {}
    )
    assert (
        hook.evaluate_stop(
            dirty_payload,
            ["splat_studio/server.py", "docs/kb/features/subject-focus.md"],
        )
        == {}
    )
    assert (
        hook.evaluate_stop(
            dirty_payload, ["splat_studio/server.py", "THIRD_PARTY_NOTICES.md"]
        )
        == {}
    )
    assert hook.evaluate_stop(dirty_payload, []) == {}

    continued_payload: dict[str, object] = {
        "continuationActive": True,
        "terminationReason": "NO_TOOL_CALL",
    }
    assert (
        hook.evaluate_stop(continued_payload, ["splat_studio/server.py"]) == {}
    )
