"""Antigravity hook enforcing documentation updates alongside code changes."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CODE_PREFIXES = (
    "splat_studio/",
    "web/",
    "frontend/",
    "tests/",
    "desktop/",
    "tools/",
)
CODE_FILES = frozenset({"run.ps1", "run.bat", "pyproject.toml", "Makefile"})
DOC_PREFIXES = ("docs/kb/",)
DOC_FILES = frozenset({"README.md", "THIRD_PARTY_NOTICES.md"})
COMMIT_RE = re.compile(r"\bgit(?:\s+[^\n;|&]+)?\s+commit\b")
GIT_FALLBACK = Path(r"C:\Program Files\Git\cmd\git.exe")


def is_code_path(path: str) -> bool:
    """Return True if path is a code, UI, launcher, config, or test file."""
    norm = path.replace("\\", "/").strip()
    return norm in CODE_FILES or norm.startswith(CODE_PREFIXES)


def is_doc_path(path: str) -> bool:
    """Return True if path is a tracked knowledge-base or README doc."""
    norm = path.replace("\\", "/").strip()
    return norm in DOC_FILES or norm.startswith(DOC_PREFIXES)


def is_git_commit_command(command: str) -> bool:
    """Return True if command invokes git commit without DOCS_SYNC_SKIP=1."""
    if "DOCS_SYNC_SKIP=1" in command or os.environ.get("DOCS_SYNC_SKIP") == "1":
        return False
    return bool(COMMIT_RE.search(command))


def _has_unsynced_code(paths: list[str]) -> bool:
    has_code = any(is_code_path(path) for path in paths)
    has_doc = any(is_doc_path(path) for path in paths)
    return has_code and not has_doc


def evaluate_pre_tool_use(
    payload: dict[str, object], staged_files: list[str]
) -> dict[str, str]:
    """Block git commit when code files are staged without docs updates."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {}
    if tool_call.get("name") != "run_command":
        return {}
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}
    command = args.get("CommandLine")
    if not isinstance(command, str) or not is_git_commit_command(command):
        return {}
    if _has_unsynced_code(staged_files):
        return {
            "decision": "deny",
            "reason": (
                "Code/test files are staged without docs/kb/ (incl. "
                "docs/kb/features/), README.md (main features & model "
                "licenses), or THIRD_PARTY_NOTICES.md updates. Update "
                "documentation per AGENTS.md (or set DOCS_SYNC_SKIP=1 for "
                "purely internal refactors)."
            ),
        }
    return {}


def evaluate_stop(
    payload: dict[str, object], changed_files: list[str]
) -> dict[str, str]:
    """Prompt the agent to update docs if code changes are uncommitted."""
    if payload.get("continuationActive") is True:
        return {}
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {}
    if _has_unsynced_code(changed_files):
        return {
            "decision": "continue",
            "reason": (
                "You modified code/test files without updating docs/kb/ "
                "(incl. docs/kb/features/), README.md (main features & model "
                "licenses), or THIRD_PARTY_NOTICES.md. Update the "
                "documentation per AGENTS.md before finishing."
            ),
        }
    return {}


def _find_git() -> str | None:
    found = shutil.which("git")
    if found:
        return found
    if GIT_FALLBACK.is_file():
        return str(GIT_FALLBACK)
    return None


def _run_git(cwd: Path, args: list[str]) -> list[str]:
    git_bin = _find_git()
    if git_bin is None:
        return []
    try:
        proc = subprocess.run(
            [git_bin, *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _staged_files(cwd: Path) -> list[str]:
    return _run_git(cwd, ["diff", "--cached", "--name-only"])


def _changed_files(cwd: Path) -> list[str]:
    lines = _run_git(cwd, ["status", "--porcelain"])
    return [
        line[3:].split(" -> ")[-1].strip() for line in lines if len(line) > 3
    ]


def _resolve_cwd(payload: dict[str, object]) -> Path:
    raw = payload.get("cwd")
    if isinstance(raw, str) and Path(raw).is_dir():
        return Path(raw)
    return Path(__file__).resolve().parents[2]


def main() -> int:
    """Read hook payload from stdin, evaluate doc sync, and print JSON."""
    try:
        payload = json.load(sys.stdin)
    except (OSError, ValueError):
        print("{}")
        return 0
    if not isinstance(payload, dict):
        print("{}")
        return 0
    cwd = _resolve_cwd(payload)
    event = payload.get("hookEventName")
    if event == "PreToolUse":
        result = evaluate_pre_tool_use(payload, _staged_files(cwd))
    elif event == "Stop":
        result = evaluate_stop(payload, _changed_files(cwd))
    else:
        result = {}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
