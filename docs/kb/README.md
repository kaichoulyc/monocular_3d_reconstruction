# System Knowledge Base

Verified against: `f6e5c91`

This knowledge base documents the architecture, tooling, standing decisions, and verified run history for **SHARP Studio** (Windows port of [`Hanzo-Huang/sharp-studio-rk3588`](https://github.com/Hanzo-Huang/sharp-studio-rk3588), tracked in [`kaichoulyc/monocular_gausian_splatting`](https://github.com/kaichoulyc/monocular_gausian_splatting)).

Check each file's **Verified against** commit against `HEAD` before relying on it.

## Index

| Document | Contents |
| --- | --- |
| [tools.md](tools.md) | Launchers, FastAPI server, inference/export pipeline, Web UI, and quality tools |
| [decisions.md](decisions.md) | Standing architectural, packaging, and Windows compatibility decisions |
| [run-history.md](run-history.md) | Chronological log of verified builds, tests, and GPU inference runs |

## Quick Commands (Windows)

```powershell
# Launch with automatic GPU (CUDA) detection, or CPU fallback
.\run.ps1

# Force CPU-only mode
.\run.ps1 -Cpu

# Download model and build UI without starting the server
.\run.ps1 -SetupOnly
```

## Quality Gates

```powershell
uv run --no-sync ruff format --check sharp_studio/layered tests
uv run --no-sync ruff check sharp_studio/layered tests
uv run --no-sync mypy sharp_studio/layered tests
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs
```

Where `make` is available, `make quality` runs all four gates in sequence.
