# System Knowledge Base

Verified against: `0909542` + two-beat unified hurricane spiral close (`point_cloud_globe_animation`)

This knowledge base documents the architecture, tooling, standing decisions, and verified run history for **Splat Studio**, tracked in [`kaichoulyc/monocular_gausian_splatting`](https://github.com/kaichoulyc/monocular_gausian_splatting).

Check each file's **Verified against** commit against `HEAD` before relying on it.

## Index

| Document | Contents |
| --- | --- |
| [tools.md](tools.md) | Headless FastAPI server, Python pipeline, native Rust desktop app (5 crates), standalone `gs-refine` CLI, Blender exporter, `tools/water_flow/`, and quality tools |
| [decisions.md](decisions.md) | Standing architectural, retirement, Windows, and macOS Apple Silicon compatibility decisions |
| [run-history.md](run-history.md) | Chronological log of verified builds, tests, smoke checks, and GPU inference runs |

### Feature Guides (`docs/kb/features/`)

| Guide | How It Works |
| --- | --- |
| [features/subject-focus.md](features/subject-focus.md) | Subject Focus (`mode="layered"`): BiRefNet matting & fixed-subject edge rerun, Mask Editor (`0..30px` softness), SAM 3 point & concept/instance refinement, halo-free Background Defocus & Focus PNG export, LaMa inpainting/outpainting, MoGe-3, Poisson `1/Z` alignment, native pinhole FG lifting |
| [features/full-scene-and-gs-refine.md](features/full-scene-and-gs-refine.md) | Full Scene (`mode="full"`) & `tools/gs_refine/`: isolated CUDA subprocess bridge, full-frame MoGe-3, tiled Full-SH 3DGS, parallax-matched tiled Difix3D+, preview turntable |
| [features/multi-object-and-hybrid-meshes.md](features/multi-object-and-hybrid-meshes.md) | Multi-object extraction (`splat_studio/scene_objects/`), tiled Mask2Former, watertight FlexiCubes `.glb` meshes, `2048×2048` UV PNG baking, native `wgpu` Hybrid 3D viewer, Blender export (`blender_export.py`) |
| [features/viewer-import-and-video.md](features/viewer-import-and-video.md) | Native Rust `wgpu` viewer (`splat-render`), `SPV1` binary format, async 65k-bucket log-depth sorting, `Framed \| Free 3D` navigation, `.ply`/`.splat`/`.spv1` import, DaVinci-ready H.264 MP4 export (`splat-video`: `ffmpeg` `libx264` CRF tiers + upgraded Media Foundation High Profile fallback up to `120 Mbps`) |
| [features/desktop-app.md](features/desktop-app.md) | Native Rust Optical Darkroom desktop app (`desktop/`, 5 crates): `bridge_launcher.rs` auto-start & Job Object cleanup, zero ONNX/`ModelSetup`, `SPV1`/SH0–3, Free 3D, Defocus, BiRefNet refine, native `wgpu` Hybrid 3D viewer, Flow Brush, C2 camera-path MP4, 3DGS Morph Transitions (`ViewTab::PointCloud`) |
| [features/point-cloud-transitions.md](features/point-cloud-transitions.md) | 3DGS-always morph transitions, Hybrid bookends & DaVinci-ready MP4 export (`desktop/`, `splat_studio/`): `SplatMorphRenderer` (`splat_morph.wgsl`), resting 3DGS parity, anisotropic-to-bokeh covariance morphing (`bokeh_blend`), `PreviewBudgetCap`, zero-opacity-doubling pairing, external world-space `+Z` framing, Path 1 Option 1 Sharp 3DGS + Living Edge Leak bookends (`"Heritage Leak"`, cutout-aware `resolve_bookend_spv1`, `has_active_mesh_or_fx()`), Path 2 `splat_cache` + strict `gs_refine_available` gate, and `ffmpeg_writer.rs` / Media Foundation High Profile MP4 export (Globe/`MGP1` pipeline untouched) |
| [features/scene-effects-and-animations.md](features/scene-effects-and-animations.md) | Real-time 3D light animations & editor, hero/instanced 3D lanterns (`lantern_assets.py`), non-destructive prop cutout/inpainting, GPU water animations + Flow Brush, and isolated `tools/water_flow` (LTX-Video + RAFT) |
| [features/point-cloud-globe.md](features/point-cloud-globe.md) | Standalone static 3D point-cloud globe (`globe/`) + `splat_studio.globe_export` CLI: `GLP1`/`MGP1`/`EDOT` binary codecs, Natural Earth 110m dots, screen-space clustering (`56px`), 3-level Globe ↔ Container ↔ Full Cloud orbital-merge shaders, and hidden `?director=1` WebCodecs MP4 export |

## Quick Commands (Windows)

```powershell
# Sync root Python environment (choose cu128 or cpu) and download big-lama.pt (or run `make setup`)
uv sync --python 3.12 --extra cu128

# Build and launch the native Rust desktop app (auto-starts the headless Python backend)
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
.\desktop\target\release\splat-studio.exe

# Sync and run standalone full-SH 3DGS refinement CLI (CUDA required; paths resolve from tools/gs_refine/)
uv --directory tools/gs_refine sync --python 3.10
uv --directory tools/gs_refine run --no-sync gs-refine ../../assets/example.webp -o ../../out_3dgs.ply

# Extract multi-object vehicle SAM 3D bundle (or use --auto-objects inside gs-refine)
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects --masks-only
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --auto-objects --max-objects 8 -o ../../out_3dgs.ply

# Full-frame MoGe-3 depth + tiled high-res full-SH 3DGS + parallax-matched tiled Difix
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 4580 --tile-size 1280 --max-tilt 6.0 --views-per-round 8 --warm-steps 1200 --round-steps 1600 --init-splats 1200000 --max-splats 2000000 --preview-edge 1920 --preview-dir ../../preview_tiled -o ../../out_tiled.ply

# Decode FlexiCubes .glb meshes with 2048x2048 lossless UV-mapped PNG textures
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects_uv --tiled --max-edge 2560 --class-preset vehicles --max-objects 12 --export-meshes --mesh-tex-size 2048 --max-mesh-faces 50000
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 2560 --auto-objects --class-preset vehicles --max-objects 12 --mesh-tex-size 2048 --hybrid-dir ../../out_hybrid -o ../../out_fused.ply

# Export/open a hybrid scene in Blender 3.6–5.3 (writes open_in_blender.py; optional --launch, --build-blend, --export-glb)
uv run --no-sync python -m splat_studio.scene_objects.blender_export ../../out_hybrid --export-glb

# Pack synthetic demo or real places.yaml point-cloud globe data into globe/public/data
uv run --no-sync python -m splat_studio.globe_export --demo -o globe/public/data
npm --prefix globe run dev
```

## Quick Commands (macOS Apple Silicon)

```bash
# Build arm64 release binary (macOS 13.0+)
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml

# Run Rust workspace quality gates (--all is required for virtual workspace manifest desktop/Cargo.toml)
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

## Quality Gates

```powershell
# Root Python backend
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v

# Standalone gs-refine CLI subproject
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v

# Native Rust desktop workspace
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
# Note: on Windows, parallel wgpu/DX12 runs in splat-render can occasionally hit a transient
# 0xc0000005 access violation; re-run with `-- --test-threads=1` if encountered.

# Standalone 3D point-cloud globe web app
npm --prefix globe run typecheck
npm --prefix globe run test
npm --prefix globe run build
```

Where `make` is available, `make quality` runs the root Python `ruff`, `mypy`, and `pytest` gates across `tests` and `splat_studio`.
