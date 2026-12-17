# System Knowledge Base

Verified against: `55a24db`

This knowledge base documents the architecture, tooling, standing decisions, and verified run history for **Splat Studio**, tracked in [`kaichoulyc/monocular_gausian_splatting`](https://github.com/kaichoulyc/monocular_gausian_splatting).

Check each file's **Verified against** commit against `HEAD` before relying on it.

## Index

| Document | Contents |
| --- | --- |
| [tools.md](tools.md) | Launchers, FastAPI server, reconstruction/export pipeline, Web UI, standalone `gs-refine` CLI, and quality tools |
| [decisions.md](decisions.md) | Standing architectural, packaging, and Windows compatibility decisions |
| [run-history.md](run-history.md) | Chronological log of verified builds, tests, and GPU inference runs |

## Quick Commands (Windows)

```powershell
# Launch with automatic GPU (CUDA) detection, or CPU fallback
.\run.ps1

# Force CPU-only mode
.\run.ps1 -Cpu

# Download weights and build UI without starting the server
.\run.ps1 -SetupOnly

# Sync and run standalone full-SH 3DGS refinement CLI (CUDA required; paths resolve from tools/gs_refine/)
uv --directory tools/gs_refine sync --python 3.10
uv --directory tools/gs_refine run --no-sync gs-refine ../../web/assets/example.webp -o ../../out_3dgs.ply
```

## Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs

# Standalone gs-refine CLI subproject gates
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v
```

Where `make` is available, `make quality` runs all four root Python gates in sequence.
