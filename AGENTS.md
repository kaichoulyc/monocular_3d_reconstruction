# AGENTS.md

Start here: `docs/kb/README.md`, the system knowledge base (how every tool works,
run history, standing decisions). Check each file's "Verified against" commit
against HEAD before relying on it.

Every major change should be commited.

## Documentation Sync Policy

- Any commit that modifies code, UI, launchers, dependencies, or tests
  (`sharp_studio/`, `web/`, `frontend/`, `run.ps1`, `run.bat`, `run.sh`,
  `pyproject.toml`, `Makefile`, `tests/`) MUST update the relevant files in
  `docs/kb/` (`tools.md`, `decisions.md`, `run-history.md`, `README.md`) and
  `README.md` (when user-facing) in the same commit.
- Refresh the `Verified against: <commit>` line in updated `docs/kb/*.md`
  files.
- `.agents/hooks.json` enforces this automatically on `git commit` and before
  completing a turn with uncommitted code changes (for purely internal
  refactors with no doc impact, pass `DOCS_SYNC_SKIP=1`).

## Token-Saving Search Rules & Tool Constraints

- Use `glob` for file discovery, `grep` for lexical search, and `read` with
  explicit line ranges for relevant file content.
- Start with a narrow path or glob and a specific query; expand only when
  results show the scope is insufficient.
- Use `grep`'s `path` and `skip` selectors to scope and page results. Use
  `read`'s inline line-range selectors to inspect the smallest useful slice.
- Respect gitignore by default. Include ignored directories, lockfiles, or
  generated artifacts only when the task requires them.
- For syntax-aware matching, use the `ast_grep` tool if enabled; lexical
  `grep` and the rewriting `ast_edit` tool are not AST search.
- Do not use shell `rg`, `rg --files`, `sg`, or `| head` for work covered by
  the dedicated tools. Do not dump file contents through `bash`.
- If results are incomplete, refine the query or page them; do not treat
  truncated output as a complete search.
- Use shell commands for operations the dedicated tools cannot perform, with
  a scoped command and bounded, summarized output.

## Python Code Generation Rules

`uv` should be used for all python related tasks, use `uv` to run tasks and scripts.

You must adhere to the following strict guidelines for all Python code:
- Style and Formatting:
  - Follow PEP 8.
  - Max line length is 80 (formatter, linter, and editor must match).
  - Keep formatting deterministic with a single formatter in CI.

- Types:
  - Use complete type hints for all public interfaces and non-trivial internals.
  - Use modern Python 3.10+ type syntax (e.g., `str | None`).
  - Run mypy in strict mode on changed code.
  - Avoid `Any` unless explicitly justified with a short comment.

- Readability and Function Design:
  - Prefer small, single-purpose functions (target 10-25 lines; hard cap 40).
  - Keep function parameters to 5 or fewer; otherwise introduce a dataclass parameter object.
  - Avoid multi-level control flow; max nesting depth is 2.
  - Prefer guard clauses and early returns over deeply nested `if` statements.
  - Do not define functions inside functions, unless required by a framework/decorator pattern.

- Complexity Limits:
  - Max cyclomatic complexity per function: 8.
  - Max branches per function: 10.
  - Refactor complex boolean conditions into named helper variables or helper functions.

- Classes and Structure:
  - Classes are encouraged when they improve cohesion and domain modeling.
  - Keep classes focused on one responsibility.
  - Prefer `dataclasses` or `pydantic` models for structured data.

- Safety and Error Handling:
  - Never use bare exceptions.
  - Catch specific exception types only.
  - Always manage I/O with context managers (`with`).
  - Keep `try` blocks tight and explicit.

- Documentation:
  - Include Google-style docstrings for public interfaces.
  - Document invariants, side effects, and failure modes when non-obvious.

- Quality Gates:
  - CI must run formatter, lint, mypy, and tests.
  - Treat lint and type-check failures as blocking.

### Makefile Execution

Use the Makefile targets as the default execution path for Python quality gates:

- Local formatting fix pass:
  - `make fmt`
- Validation before commit/push:
  - `make quality`
- CI entrypoint:
  - `make ci`

Quality gate target mapping:

- Formatter check: `make fmt-check`
- Lint checks: `make lint`
- Type checks (strict): `make mypy` (alias: `make typecheck`)
- Test suite: `make test`

Execution policy for agents:

- Prefer `make quality` for a full pre-merge gate instead of running tools ad hoc.
- If a gate fails, fix issues and re-run the same target until it passes.
- Do not bypass lint or type-check failures.
