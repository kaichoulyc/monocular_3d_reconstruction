# System Knowledge Base

Verified against: `5e02e51 (+ docs sync)`

This knowledge base documents the architecture, tooling, standing decisions, and verified run history for **Splat Studio**, tracked in [`kaichoulyc/monocular_gausian_splatting`](https://github.com/kaichoulyc/monocular_gausian_splatting).

Check each file's **Verified against** commit against `HEAD` before relying on it.

## Index

| Document | Contents |
| --- | --- |
| [tools.md](tools.md) | Launchers, FastAPI server, Python pipeline, native Rust desktop app, NSIS/`.dmg` packagers, standalone `gs-refine` CLI, and quality tools |
| [decisions.md](decisions.md) | Standing architectural, packaging, Windows, and macOS Apple Silicon compatibility decisions |
| [run-history.md](run-history.md) | Chronological log of verified builds, tests, and GPU/CoreML inference runs |
| [desktop-build-and-ship.md](../desktop-build-and-ship.md) | Windows & macOS desktop build, ONNX export, Hugging Face hosting, and installer shipping guide |

### Feature Guides (`docs/kb/features/`)

| Guide | How It Works |
| --- | --- |
| [features/subject-focus.md](features/subject-focus.md) | Subject Focus (`mode="layered"`): BiRefNet matting & fixed-subject edge rerun, Mask Editor (`0..30px` softness), SAM 3 point & concept/instance refinement, halo-free Background Defocus & Focus PNG export, LaMa inpainting/outpainting, MoGe-3, Poisson `1/Z` alignment, native pinhole FG lifting |
| [features/full-scene-and-gs-refine.md](features/full-scene-and-gs-refine.md) | Full Scene (`mode="full"`) & `tools/gs_refine/`: isolated CUDA subprocess bridge, full-frame MoGe-3, tiled Full-SH 3DGS, parallax-matched tiled Difix3D+, preview turntable |
| [features/multi-object-and-hybrid-meshes.md](features/multi-object-and-hybrid-meshes.md) | Multi-object extraction (`splat_studio/scene_objects/`), tiled Mask2Former, watertight FlexiCubes `.glb` meshes, `2048×2048` UV PNG baking, Spark + Three.js Hybrid 3D viewer, Blender export (`blender_export.py`) |
| [features/viewer-import-and-video.md](features/viewer-import-and-video.md) | SuperSplat-parity WebGL 2 viewer, `SPV1` binary format, off-thread depth sorting, `Framed \| Free 3D` navigation, `.ply`/`.splat`/`.spv1` import, H.264 looping MP4 export |
| [features/desktop-app.md](features/desktop-app.md) | Standalone native Rust Optical Darkroom desktop app (`desktop/`): SPV1/SH0–3, Free 3D, Defocus, BiRefNet refine, native `wgpu` Hybrid 3D viewer, Flow Brush, C2 camera-path MP4, Point Cloud Transitions (`ViewTab::PointCloud`), optional `splat-bridge` HTTP client, DirectML vs. Apple Silicon CPU policies, NSIS & `.dmg` packaging |
| [features/point-cloud-transitions.md](features/point-cloud-transitions.md) | MoGe-3 point-cloud presentation & transitions (`desktop/`, `splat_studio/`): `MGP1` codec, SHA-256 `m3`-first cache, warm MoGe-3 bridge & offline MoGe-2 ONNX fallback, `k = 3.0m / center_depth_m` normalization, pairing & `MorphTarget` hook, WBOIT `SoftSolid` / linear `AdditiveGlow`, 8-slot WGSL modifier stack, Path 1 Hybrid bookends & Path 2 `Point Cloud` tab, shared JSON presets |
| [features/scene-effects-and-animations.md](features/scene-effects-and-animations.md) | Real-time 3D light animations & editor, hero/instanced 3D lanterns (`lantern_assets.py`), GPU water animations + Flow Brush, and isolated `tools/water_flow` (LTX-Video + RAFT) |

## Quick Commands (Windows)

```powershell
# Launch Python + Web UI with automatic GPU (CUDA) detection, or CPU fallback
.\run.ps1

# Force CPU-only mode
.\run.ps1 -Cpu

# Download weights and build UI without starting the server
.\run.ps1 -SetupOnly

# Build the standalone Rust desktop installer (bundles tracked desktop/installer/manifest.json)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1

# Sync and run standalone full-SH 3DGS refinement CLI (CUDA required; paths resolve from tools/gs_refine/)
uv --directory tools/gs_refine sync --python 3.10
uv --directory tools/gs_refine run --no-sync gs-refine ../../web/assets/example.webp -o ../../out_3dgs.ply

# Extract multi-object vehicle SAM 3D bundle (or use --auto-objects inside gs-refine)
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects --masks-only
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --auto-objects --max-objects 8 -o ../../out_3dgs.ply

# Full-frame MoGe-3 depth + tiled high-res full-SH 3DGS + parallax-matched tiled Difix
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 4580 --tile-size 1280 --max-tilt 6.0 --views-per-round 8 --warm-steps 1200 --round-steps 1600 --init-splats 1200000 --max-splats 2000000 --preview-edge 1920 --preview-dir ../../preview_tiled -o ../../out_tiled.ply

# Tiled Mask2Former detection + SAM 3D object reconstruction
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects_tiled --tiled --max-edge 2560 --max-objects 12 --masks-only

# Decode FlexiCubes .glb meshes with 2048x2048 lossless UV-mapped PNG textures & view hybrid scene
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects_uv --tiled --max-edge 2560 --class-preset vehicles --max-objects 12 --export-meshes --mesh-tex-size 2048 --max-mesh-faces 50000
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 2560 --auto-objects --class-preset vehicles --max-objects 12 --mesh-tex-size 2048 --hybrid-dir ../../out_hybrid -o ../../out_fused.ply
uv run --no-sync python -m splat_studio.scene_objects.serve ../../out_hybrid --port 8769

# Export/open a hybrid scene in Blender (writes open_in_blender.py; optional --launch, --build-blend, --export-glb)
uv run --no-sync python -m splat_studio.scene_objects.blender_export ../../out_hybrid --export-glb
```

## Quick Commands (macOS Apple Silicon)

```bash
# Build arm64 release binary (macOS 13.0+) and package SplatStudio-<version>-arm64.dmg
./desktop/installer/build_dmg.sh

# Build arm64 release binary only
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml

# Run Rust workspace quality gates (--all is required for virtual workspace manifest desktop/Cargo.toml)
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml

# Run live macOS ONNX E2E & benchmark (reads models/onnx/*.onnx or ~/Library/Application Support/SplatStudio/models/*.onnx)
cargo test -p splat-infer --release --manifest-path desktop/Cargo.toml test_live_coreml_vs_cpu_benchmark -- --ignored --nocapture
```

## Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/viewer_fidelity.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs tests/hybrid_engine.test.mjs

cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml

# Standalone gs-refine CLI subproject gates
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v
```

Where `make` is available, `make quality` runs the root Python `ruff`, `mypy`, and `pytest` gates across `tests`, `splat_studio`, and `tools/export_desktop_onnx.py`.
