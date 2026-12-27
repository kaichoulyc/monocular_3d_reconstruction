# Splat Studio

Local monocular 3D Gaussian Splatting workbench combining a single native **Rust (`wgpu` + `egui`) desktop studio** with an auto-started headless **Python/CUDA `splat_studio` backend** (`http://127.0.0.1:8765`).

## Overview

Splat Studio turns single photographs (`JPEG`, `PNG`, `WebP`, camera MPO/MPF JPEGs, plus `BMP`, `GIF`, `TIFF`, `ICO`, `TGA`, `QOI`, `PNM`, and macOS `HEIC`/`HEIF`/`AVIF`/`JP2` in the desktop app) into interactive, explorable 3D Gaussian scenes across two workflows:

- **Subject Focus (`Focus`, Layered Mode):** Segments the foreground subject with **BiRefNet**, allows interactive mask refinement (`Overlay`/`Cutout`/`Defocus`, brush add/erase, edge grow/softness `0–30px`, **Refine Edges (BiRefNet)**, **SAM 3** point/concept refinement, **Background defocus** strength `0–100%` with full-resolution halo-free **Export Focus PNG**, and `Inpaint`/`No inpaint` background toggle), reconstructs unified metric geometry with **MoGe-3**, aligns inpainted holes and outpainted borders seamlessly via inverse-depth Poisson stitching, and lifts both layers into a merged 3D Gaussian scene.
- **Full Scene (`Full Scene`):** On CUDA (when `tools/gs_refine/.venv` is synced), delegates to the isolated **`gs-refine`** pipeline (full-frame **MoGe-3** geometry + tiled **Full-SH 3DGS** + parallax-matched tiled **Difix3D+**) with **Fast (`1024px`) | High (`2560px`) | Full Frame** quality presets, optional **Reconstruct objects (SAM 3D)** (tiled **Mask2Former** detection with `Vehicles | Street | All` scope + stage-batched **SAM 3D Objects**), optional **Export 3D meshes (UV PNG)** (watertight **FlexiCubes** `.glb` meshes with `2048×2048` lossless UV-mapped PNG textures + per-object fallback splats), and native `wgpu` **Hybrid 3D** review. On CPU-only machines (or `SPLAT_FULL_BACKEND=legacy`), falls back to single-pass **MoGe-3** depth and surface normal estimation with tilt-aware **LaMa** border outpainting.

The native Rust desktop app auto-starts the local Python backend on loopback (`127.0.0.1:8765`) when a `splat_studio` checkout and `.venv`/`uv` are present, runs **Optical Darkroom** (`eframe`/`egui` + `wgpu`) at full framerate, and cleanly terminates the spawned Python backend process tree on exit (Win32 Job Object `KILL_ON_JOB_CLOSE` on Windows; process-group `TERM`/`KILL` on Unix).

## Features

- **Native Rust Optical Darkroom Desktop Studio (`desktop/`):** 5-crate workspace (`splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`) with Dark/Light themes, 4 live accents (`Amber`, `Cyan`, `Mint`, `Vermilion`), multi-source dock, Local + Server Saved Scenes autosave browser (ISO-8601 timestamps and drag-and-drop folder loading), live elapsed stage telemetry, Zen mode (`Z`), keyboard shortcuts (`?`), and zero ONNX/ModelSetup screen.
- **Subject Mask Editor, SAM 3 & Background Defocus Export:** Brush refinement (`Add`/`Erase`, `Undo`/`Reset`), `Overlay`/`Cutout`/`Defocus` modes, `Edge grow` (`-10..+10px`), `Edge softness` (`0..30px`), **Refine Edges (BiRefNet)**, gated **SAM 3** (`facebook/sam3`) two-step **Select, then Act** workflow (multi-point **Pick**/**Trim** pins or text/concept instance chips → **Add to Subject** / **Remove from Subject** / **Replace Subject**), real-time halo-free **Background defocus** (`0–100%`), and full-resolution **Export Focus PNG** (`<name>-focus.png`).
- **High-Resolution Tiled Full-SH 3DGS & Multi-Object Reconstruction:** Isolated CUDA `gs-refine` pipeline (`Fast 1024px`, `High 2560px`, `Full Frame`) with full-frame **MoGe-3**, shifted-intrinsics tiled `gsplat` crop fitting, parallax-matched tiled **Difix3D+**, global + overlapping tiled **Mask2Former** detection (`Vehicles | Street | All`), and stage-batched **SAM 3D Objects**.
- **Watertight UV-Mapped FlexiCubes Meshes, Native `wgpu` Hybrid 3D & Blender Export:** Decodes watertight **FlexiCubes** `.glb` meshes with `xatlas` `2048×2048` lossless PNG textures (`KHR_materials_unlit`) and per-object fallback `_splat.ply` files. Explore natively in the `wgpu` **Hybrid 3D** tab (`Hybrid | Meshes Only | Street Splats | Fused Splats`, `Unlit Photo | Lit PBR`, wireframe `W`, brightness, raycast picking & hover wireframes, smooth fly-to `F`, 3D Axis Gizmo, **Photo Overlay** `0–100%` / `C`, **Scene Outliner**, per-object `Mesh | Splat | Off` toggles, front-anchored `Length` slider `0.5×–2.5×`). Export optionally to **Blender 3.6–5.3** via `splat_studio.scene_objects.blender_export` (`open_in_blender.py`, headless `.blend`, GUI launch, or combined `hybrid_meshes.glb`, with KIRI 3DGS auto-detection and zero-addon Geometry Nodes point-splat fallback).
- **Interactive 3D Point-Cloud Globe Showcase (`globe/`):** Standalone static Three.js + GLSL web app (built separately from `desktop/`) featuring a 35,000-dot Natural Earth 110m globe (`earth_dots.bin`), zoomable screen-space regional clustering (`56px`), a 3-level experience (**Globe ↔ Hybrid Glass Location Container with orbital swirl → pin collapse ↔ Full 3D Point Cloud** with LRU-3 caching), offline Python packer CLI (`python -m splat_studio.globe_export` supporting `places.yaml` with EXIF GPS/focal + `MoGe-3` or CPU `--demo`), and a hidden `?director=1` deterministic WebCodecs H.264 MP4 export (`VITE_ENABLE_DIRECTOR=false` removes Director code at build time).
- **Scene Effects, Multi-Item 3D Props, Cutout/Inpainting & Water Animations:** **3D Light-Source Animation** (SAM 3 + luminance peak detection, volumetric headlight ray cones + crossed axial blades, global/per-light **Ray Speed** `0.00×–4.00×` / `Paused`, lantern glow pulsing, click-to-place editing), **Multi-Item Prompt-to-3D Props** (`Unique 3D` or `Instanced Hero`, additive merging, **Wind Sway** with `Auto | All | None` target chips, non-destructive LaMa + MoGe-3 **Cut out & Inpaint** with **Restore Street** rollback), **GPU Water Animation & 2D Flow Brush** (`Calm Lake`, `Rippling River`, dual-phase `Waterfall Cascade`), and optional isolated **AI Water Flow (`tools/water_flow/`: `Lightricks/LTX-Video` + `torchvision` RAFT)**.
- **3DGS Morph Transitions & Hybrid Bookends (`Point Cloud` tab, `5`):** Single-scene and A → B 3DGS-to-3DGS morph transitions up to `2.5M` splats rendered natively in `wgpu` via `SplatMorphRenderer` (`splat_morph.wgsl`: pixel-exact resting `SplatRenderer` 3DGS parity, per-splat anisotropic-to-bokeh covariance morphing with `Bokeh Blend`, `Preview Quality` caps `500k | 1M | Full` with uncapped exports, 8-slot orderable WGSL modifier stack, and 4 built-in + custom shared JSON presets). Supports Saved Scenes, `.spv1`/`.ply`/`.splat`/Hybrid `scene.json` files (including external world-space scenes), and raw photos auto-reconstructed via CUDA `gs-refine` into `splat_cache/<hash16>_gsrefine_high.spv1`. **Hybrid 3D Option 1 bookends** (`Point Cloud` / `Photo → Cloud` intro & outro, defaulting to `"Heritage Leak"` + `Continuous Leak` with cutout-aware splat resolution and zero MoGe-3 dependency) cut seamlessly into Hybrid MP4 exports.
- **SuperSplat-Parity `wgpu` Viewer, Splat Import & DaVinci-Ready MP4 Export:**
  - Compact `SPV1` streaming format (`GET /api/jobs/{id}/viewer`, default `2,500,000` splat limit) preserving metric XYZ, smallest-3 quaternions, FP16 log-scales, SH degrees `0..3`, Mip-Splatting EWA anti-aliasing, async 65k-bucket log-depth sorting, and **`Framed` | `Free 3D`** navigation (`WASD`/`QE`).
  - Import already exported `.ply`, `.splat`, or `.spv1` files (up to `1.5 GB`) via **Import splat** or drag-and-drop (`POST /api/scenes/import`).
  - Legacy 32-byte `.splat` downloads and metric binary `.ply` exports.
  - DaVinci-Resolve-ready 8-bit `yuv420p` High Profile Rec.709 `+faststart` H.264 `.mp4` export (`splat-video`: `ffmpeg` `libx264` CRF `18`/`15`/`12` primary via `Standard | High | Master` tiers with `SPLAT_FFMPEG_PATH` override, plus upgraded Media Foundation High Profile up to `120 Mbps` / macOS AVFoundation fallback) at `1080p` / `1440p` / `4K`, `24` / `30` / `60 fps` from **Hybrid 3D**, **3D Splat**, or **Point Cloud** with smooth **C2 cubic B-spline** custom keyframe camera paths, additive **Start Hold / End Hold**, and **Photo → Scene Fade** overlay transitions.
  - Automatic post-generation autosave into `autosave/<image-name>-<short-uuid>/` (`SPLAT_AUTOSAVE` / `SPLAT_AUTOSAVE_DIR`) with unified Local + Server browsing in the desktop app.

## Quick Start

### Prerequisites

- **Windows 10/11 (x64)** or **macOS Apple Silicon (`arm64`, macOS 13.0+)**
- [`uv`](https://docs.astral.sh/uv/) (Python 3.12 management)
- **Rust** toolchain (`cargo`, `rustup`)
- **NVIDIA GPU** with CUDA support recommended (use `--extra cu128`; or `--extra cpu` for CPU-only PyTorch)
- Optional: sync `tools/gs_refine/` (`uv --directory tools/gs_refine sync --python 3.10`) to unlock CUDA `gs-refine` Full Scene reconstruction
- Optional: **Blender 3.6–5.3** for `splat_studio.scene_objects.blender_export`

### Fresh-Machine Setup & Build

```powershell
# 1. Sync root Python environment (choose mutually exclusive extra: cu128 or cpu)
uv sync --python 3.12 --extra cu128
# Or for CPU-only:
# uv sync --python 3.12 --extra cpu

# 2. Download LaMa inpainting weights (models/big-lama.pt, ~196 MB)
# Where `make` is available, steps 1 (cu128) + 2 are automated by: make setup
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL --retry 2 -o models/big-lama.pt https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt

# 3. Build the native Rust desktop studio
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml

# 4. Launch (auto-starts the headless Python backend at http://127.0.0.1:8765)
.\desktop\target\release\splat-studio.exe
```

On macOS Apple Silicon:

```bash
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml
./desktop/target/aarch64-apple-darwin/release/splat-studio
```

To run the headless Python backend manually (optional, e.g. on a remote host or for debugging):

```powershell
uv run --no-sync python -m uvicorn splat_studio.server:app --host 127.0.0.1 --port 8765
```

Pretrained weights downloaded on demand:

- **BiRefNet** (`ZhengPeng7/BiRefNet`), **MoGe-3** (`microsoft/moge-3-vitl`, or `microsoft/moge-2-vitl-normal` when `SPLAT_MOGE_VERSION=2`), **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`), and **Difix3D+** (`nvidia/difix_ref`) are cached automatically by Hugging Face.
- **SAM 3** (`facebook/sam3`) and **SAM 3D Objects** (`facebook/sam-3d-objects`) are gated on Hugging Face: accept the upstream SAM License terms and authenticate via `hf auth login`, `HF_TOKEN`, or local directories (`SPLAT_SAM3_DIR`, `SPLAT_SAM3D_DIR`). Missing credentials never affect backend startup, basic `Focus` brush editing/defocus, or basic `Full Scene`.

### Environment Variables

- `SPLAT_HOST` / `SPLAT_PORT` — backend bind address and port (default `127.0.0.1:8765`)
- `SPLAT_STUDIO_ROOT` — optional repo root override used by `splat-app` `bridge_launcher.rs` when auto-starting the Python backend
- `SPLAT_TORCH_DEVICE` — device override (`auto`, `cuda`, `mps`, `cpu`)
- `SPLAT_MOGE_VERSION` — geometry model version (`3` default, or `2` for MoGe-2 fallback)
- `SPLAT_MOGE_REFINE_STEPS` — MoGe-3 sparse 3D refinement iterations (`0`–`3`, default `3`)
- `SPLAT_SAM3_MODEL` / `SPLAT_SAM3_DIR` — SAM 3 Hugging Face repo override or local checkpoint directory
- `SPLAT_SAM3D_DIR` — local directory containing `facebook/sam-3d-objects` `pipeline.yaml` and checkpoints
- `SPLAT_BLENDER_BIN` / `BLENDER_PATH` — optional Blender 3.6–5.3 executable override for `blender_export.py`
- `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` — Hugging Face token for gated `sam3` / `sam-3d-objects`
- `SPLAT_FULL_BACKEND` — `auto` (default, isolated CUDA `gs-refine`) or `legacy` (single-pass MoGe-3)
- `SPLAT_VIEW_SPLATS` — maximum splats in viewer preview (default `2500000`)
- `SPLAT_JOB_TTL` — finished job sliding retention TTL in seconds (default `86400`)
- `SPLAT_AUTOSAVE` — set to `0`, `false`, `no`, or `off` to disable automatic post-generation asset saving (default enabled)
- `SPLAT_AUTOSAVE_DIR` — root directory for autosaved generation folders (default `<repo>/autosave`)
- `SPLAT_FFMPEG_PATH` — optional path to an `ffmpeg` binary (with `libx264`) preferred by `splat-video` for DaVinci-ready MP4 export before checking `PATH` and native Media Foundation / AVFoundation fallback
- `SPLAT_CPU_THREADS` — PyTorch CPU worker thread count

## Project Layout

| Path | Purpose |
| --- | --- |
| `splat_studio/server.py` | Headless FastAPI server (`GET /` health check, `/api/*` job queue, scene/hybrid/autosave streaming, splat import) |
| `splat_studio/autosave.py` | Post-generation asset autosaving to `autosave/<image-name>-<short-uuid>/` |
| `splat_studio/gaussians.py` | `Gaussians3D`, quaternion/covariance math, unprojection, binary `.ply` export |
| `splat_studio/viewer_pack.py` | Compact GPU-ready `SPV1` binary packer (metric XYZ, FP16 log-scales, smallest-3 quats, SH degrees `0..3`) and `.ply`/`.splat`/`.spv1` importer |
| `splat_studio/model.py` | EXIF-aware image loading (incl. camera MPO/MPF JPEGs), device selection, `.splat` packing, PLY export |
| `splat_studio/layered/` | BiRefNet matting, LaMa inpainting/outpainting, pure-PyTorch MoGe-3/MoGe-2 lifting, depth alignment, SAM 3, SAM 3D Objects & FlexiCubes mesh decoding, `gs-refine` bridge |
| `splat_studio/scene_objects/` | Global + tiled Mask2Former segmentation, stage-batched SAM 3D extraction, occlusion-aware alignment (`align.py`), Objects Bundle CLI, 20-view 3DGS renderer, `xatlas` UV PNG mesh baking, prop cutout/inpainting, Blender exporter (`blender_export.py`) |
| `splat_studio/scene_effects/` | Scene effects schema (`effects.json`), light detection, water segmentation/flow, AI water flow bridge, FastAPI `/api/scenes/{ref}/effects*` and `/props/*` routes |
| `splat_studio/globe_export/` | Offline packer CLI (`places.yaml` + `--demo`) writing `MGP1` cache clouds, quantized `GLP1` web binaries, and `manifest.json` |
| `globe/` | Standalone static Vite + TypeScript + Three.js 3D point-cloud globe showcase (`?director=1` video export) |
| `desktop/` | Native Rust **Optical Darkroom** workspace (5 crates: `splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`) |
| `tools/gs_refine/` | Standalone isolated Python 3.10 CLI (`gs-refine`) for full-SH 3DGS optimization |
| `tools/water_flow/` | Optional isolated Python 3.12 subproject (`LTX-Video` + `RAFT`) for AI water flow extraction |
| `assets/` | Shared sample assets (`assets/example.webp`) |
| `docs/kb/` | System knowledge base: architecture & tools (`tools.md`), standing decisions (`decisions.md`), verified runs (`run-history.md`), and per-feature guides (`docs/kb/features/`) |
| `tests/` | Python (`pytest`) verification suite |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `docs/licenses/` | Repository MIT license, third-party model licenses, dataset notices, and BibTeX citations |

## Standalone CLIs (`tools/gs_refine/`, `blender_export.py`, `globe_export`)

```powershell
# Sync isolated Python 3.10 CUDA environment for full-SH 3DGS refinement
uv --directory tools/gs_refine sync --python 3.10

# Full 5-stage pipeline (default MoGe-3 + LaMa borders + gsplat + Difix -> SH-3 .ply + turntable.mp4)
uv --directory tools/gs_refine run --no-sync gs-refine ../../assets/example.webp -o ../../out_3dgs.ply --preview-dir ../../preview

# Multi-object street recreation with UV-mapped FlexiCubes .glb meshes & Hybrid bundle
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 2560 --auto-objects --class-preset vehicles --max-objects 12 --mesh-tex-size 2048 --max-mesh-faces 50000 --hybrid-dir ../../out_hybrid -o ../../out_fused.ply

# Export/open a hybrid scene in Blender 3.6–5.3 (writes open_in_blender.py; optional --launch, --build-blend, --export-glb)
uv run --no-sync python -m splat_studio.scene_objects.blender_export ../../out_hybrid --export-glb

# Point-cloud globe: generate CPU demo bundle (or pass places.yaml) and run/build static web app
uv run --no-sync python -m splat_studio.globe_export --demo -o globe/public/data
npm --prefix globe run dev
npm --prefix globe run build
```

Note that `uv --directory tools/gs_refine` runs with `tools/gs_refine/` as its working directory, so relative paths like `../../assets/example.webp` resolve relative to `tools/gs_refine/` (or pass absolute paths). Requires a CUDA GPU and `models/big-lama.pt`.

## Development & Quality Gates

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
# Note: on Windows, parallel wgpu/DX12 tests in splat-render can occasionally hit a transient
# 0xc0000005 access violation; re-run with `-- --test-threads=1` if encountered.

# Standalone 3D point-cloud globe web app
npm --prefix globe run typecheck
npm --prefix globe run test
npm --prefix globe run build
```

Where `make` is installed, `make quality` runs root Python formatting, lint, strict type checks, and tests.

## Licenses & Model Attribution

Splat Studio's source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights downloaded at runtime and third-party libraries remain governed by their own upstream licenses, including **non-commercial**, **research-only**, and **gated-access** terms (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

| Model / Library | Used In | Upstream Source | License | Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** | `splat_studio/`, `tools/gs_refine/` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** | `splat_studio/`, `tools/gs_refine/` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-3** (+ `facebook/dinov2-large`) | `splat_studio/` (default), `tools/gs_refine/` (default) | [`microsoft/moge-3-vitl`](https://huggingface.co/microsoft/moge-3-vitl) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **MoGe-2** (+ `facebook/dinov2-large`) | `splat_studio/` (fallback), `tools/gs_refine/` (fallback) | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **SAM 3** | `splat_studio/layered/sam3_refine.py`, `splat_studio/scene_effects/` | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | **SAM License (gated on Hugging Face)** | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **SAM 3D Objects** | `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) | **SAM License (gated on Hugging Face)** | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **Mask2Former** | `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/mask2former-swin-large-coco-instance`](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | **CC BY-NC 4.0 (Model Zoo weights, non-commercial)**; MIT (code) | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **Difix3D+** | `tools/gs_refine/` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `tools/gs_refine/` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **LTX-Video** | `tools/water_flow/` (optional AI water flow) | [`Lightricks/LTX-Video`](https://huggingface.co/Lightricks/LTX-Video) | Apache-2.0 | — |
| **RAFT** (`torchvision`) | `tools/water_flow/` | [`pytorch/vision`](https://github.com/pytorch/vision) | BSD-3-Clause | — |
| **xatlas**, **fast-simplification**, **trimesh** | Mesh baking (`splat_studio/scene_objects/`) | [`jpcy/xatlas`](https://github.com/jpcy/xatlas), [`pyvista/fast-simplification`](https://github.com/pyvista/fast-simplification), [`mikedh/trimesh`](https://github.com/mikedh/trimesh) | MIT | — |
| **gltf** (Rust), **half** (Rust) | `desktop/` (`splat-render`, `splat-core`) | [`gltf-rs/gltf`](https://github.com/gltf-rs/gltf), [`VoidStarKat/half-rs`](https://github.com/VoidStarKat/half-rs) | MIT / Apache-2.0 | — |
| **Natural Earth 110m Land** (`earth_dots.bin`) | `globe/` | [`nvkelso/natural-earth-vector`](https://github.com/nvkelso/natural-earth-vector) | Public Domain | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **three**, **mp4-muxer** (JS) | `globe/` | [`mrdoob/three.js`](https://github.com/mrdoob/three.js), [`Vanilagy/mp4-muxer`](https://github.com/Vanilagy/mp4-muxer) | MIT (`mp4-muxer` deprecated upstream in favor of Mediabunny) | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **world-atlas**, **topojson-client** (JS, build-time) | `globe/scripts/generate-earth-dots.mjs` | [`topojson/world-atlas`](https://github.com/topojson/world-atlas), [`topojson/topojson-client`](https://github.com/topojson/topojson-client) | ISC (offline dot generation only) | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

**Waymo Open Dataset Attribution (MoGe-2 & MoGe-3):**

> This model was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at https://waymo.com/open/terms, and your access and use of such work are governed by the terms and conditions therein.

## Citations

If you use Splat Studio or the models and libraries it relies on, please cite the upstream works:

### BiRefNet

```bibtex
@article{zheng2024birefnet,
  title={Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and Gao, Dehong and Fan, Deng-Ping and Liu, Li and Laaksonen, Jorma and Ouyang, Wanli and Sebe, Nicu},
  journal={CAAI Artificial Intelligence Research},
  volume={3},
  pages={9150038},
  year={2024}
}
```

### LaMa

```bibtex
@article{suvorov2021resolution,
  title={Resolution-robust Large Mask Inpainting with Fourier Convolutions},
  author={Suvorov, Roman and Logacheva, Elizaveta and Mashikhin, Anton and Remizova, Anastasia and Ashukha, Arsenii and Silvestrov, Aleksei and Kong, Naejin and Goka, Harshith and Park, Kiwoong and Lempitsky, Victor},
  journal={arXiv preprint arXiv:2109.07161},
  year={2021}
}
```

### MoGe-2

```bibtex
@misc{wang2025moge2accuratemonoculargeometry,
  title={MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details},
  author={Ruicheng Wang and Sicheng Xu and Yue Dong and Yu Deng and Jianfeng Xiang and Zelong Lv and Guangzhong Sun and Xin Tong and Jiaolong Yang},
  year={2025},
  eprint={2507.02546},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2507.02546}
}
```

### MoGe-3

```bibtex
@misc{kong2026finedetailmonoculargeometryestimation,
  title={Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement},
  author={Lingyu Kong and Ruicheng Li and Ruicheng Wang and Sicheng Xu and Chengtang Yao and Jianfeng Xiang and Jiaolong Yang},
  year={2026},
  eprint={2607.17967},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2607.17967}
}
```

### SAM 3

```bibtex
@article{carion2025sam3,
  title={SAM 3: Segment Anything with Concepts},
  author={Carion, Nicolas and Gustafson, Laura and Hu, Yuan-Ting and Debnath, Shoubhik and Hu, Ronghang and Suris, Didac and Ryali, Chaitanya and Alwala, Kalyan Vasudev and Khedr, Haitham and Huang, Andrew and Lei, Jie and Ma, Tengyu and Guo, Baishan and Kalla, Arpit and Marks, Markus and Greer, Joseph and Wang, Meng and Sun, Peize and R{\"a}dle, Roman and Afouras, Triantafyllos and Mavroudi, Effrosyni and Xu, Katherine and Wu, Tsung-Han and Zhou, Yu and Momeni, Liliane and Hazra, Rishi and Ding, Shuangrui and Vaze, Sagar and Porcher, Francois and Li, Feng and Li, Siyuan and Kamath, Aishwarya and Cheng, Ho Kei and Doll{\'a}r, Piotr and Ravi, Nikhila and Saenko, Kate and Zhang, Pengchuan and Feiszli, Christoph},
  journal={arXiv preprint arXiv:2511.16719},
  year={2025}
}
```

### SAM 3D Objects

```bibtex
@article{sam3dteam2025sam3d3dfyimages,
  title={SAM 3D: 3Dfy Anything in Images},
  author={SAM 3D Team and Xingyu Chen and Fu-Jen Chu and Pierre Gleize and Kevin J Liang and Alexander Sax and Hao Tang and Weiyao Wang and Michelle Guo and Thibaut Hardin and Xiang Li and Aohan Lin and Jiawei Liu and Ziqi Ma and Anushka Sagar and Bowen Song and Xiaodong Wang and Jianing Yang and Bowen Zhang and Piotr Doll{\'a}r and Georgia Gkioxari and Matt Feiszli and Jitendra Malik},
  year={2025},
  eprint={2511.16624},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.16624}
}
```

### Mask2Former

```bibtex
@inproceedings{cheng2022masked,
  title={Masked-attention Mask Transformer for Universal Image Segmentation},
  author={Cheng, Bowen and Misra, Ishan and Schwing, Alexander G and Kirillov, Alexander and Girdhar, Rohit},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={1280--1289},
  year={2022}
}
```

### Difix3D+

```bibtex
@inproceedings{wu2025difix3d+,
  title={DIFIX3D+: Improving 3D Reconstructions with Single-Step Diffusion Models},
  author={Wu, Jay Zhangjie and Zhang, Yuxuan and Turki, Haithem and Ren, Xuanchi and Gao, Jun and Shou, Mike Zheng and Fidler, Sanja and Gojcic, Zan and Ling, Huan},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
  pages={26024--26035},
  year={2025}
}
```

### gsplat

```bibtex
@article{ye2025gsplat,
  title={gsplat: An open-source library for Gaussian splatting},
  author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Kanazawa, Angjoo},
  journal={Journal of Machine Learning Research},
  volume={26},
  number={34},
  pages={1--17},
  year={2025}
}
```
