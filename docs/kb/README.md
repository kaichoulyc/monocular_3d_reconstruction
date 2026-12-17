# System Knowledge Base

Verified against: `18d37a8` (`main`) + `ba83235` (`standalone_rust_windows_app`)

This knowledge base documents the architecture, tooling, standing decisions, and verified run history for **Splat Studio**, tracked in [`kaichoulyc/monocular_gausian_splatting`](https://github.com/kaichoulyc/monocular_gausian_splatting).

Check each file's **Verified against** commit against `HEAD` before relying on it.

## Index

| Document | Contents |
| --- | --- |
| [tools.md](tools.md) | Launchers, FastAPI server, Python pipeline, native Rust desktop app, NSIS installer, standalone `gs-refine` CLI, and quality tools |
| [decisions.md](decisions.md) | Standing architectural, packaging, and Windows compatibility decisions |
| [run-history.md](run-history.md) | Chronological log of verified builds, tests, and GPU inference runs |
| [desktop-build-and-ship.md](../desktop-build-and-ship.md) | Windows desktop build, ONNX export, Google Drive hosting, and installer shipping guide |

## Quick Commands (Windows)

```powershell
# Launch Python + Web UI with automatic GPU (CUDA) detection, or CPU fallback
.\run.ps1

# Force CPU-only mode
.\run.ps1 -Cpu

# Download weights and build UI without starting the server
.\run.ps1 -SetupOnly

# Build the standalone Rust desktop installer (requires desktop/installer/manifest.local.json, or pass -UseExampleManifest for smoke builds)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1 -UseExampleManifest

# Sync and run standalone full-SH 3DGS refinement CLI (CUDA required; paths resolve from tools/gs_refine/)
uv --directory tools/gs_refine sync --python 3.10
uv --directory tools/gs_refine run --no-sync gs-refine ../../web/assets/example.webp -o ../../out_3dgs.ply
```

## Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs

cargo fmt --manifest-path desktop/Cargo.toml --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml

# Standalone gs-refine CLI subproject gates
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v
```

Where `make` is available, `make quality` runs the root Python `ruff`, `mypy`, and `pytest` gates across `tests`, `splat_studio`, and `tools/export_desktop_onnx.py`.
