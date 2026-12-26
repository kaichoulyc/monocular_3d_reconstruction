# Splat Studio

Local monocular 3D Gaussian Splatting workbench for turning single photos into interactive, explorable 3D scenes on Windows (x64, DirectML/CUDA/CPU) and macOS Apple Silicon (`arm64`, Apple Silicon CPU/Metal).

## Overview

Splat Studio provides two reconstruction workflows (**Focus** / Subject Focus and **Full Scene**) in both the Python Web UI and the standalone native Desktop app from a single photograph (JPEG, PNG, or WebP in the Python Web UI; the native Desktop app also supports BMP, GIF, TIFF, ICO, TGA, QOI, PNM, plus HEIC, HEIF, AVIF, and JP2 on macOS):

- **Subject Focus (`Focus`, Layered Mode):** Segments the foreground subject with **BiRefNet**, allows interactive mask refinement (`Overlay`/`Cutout`/`Defocus`, brush add/erase, edge grow/softness, **Background defocus** strength `0–100%` with full-resolution halo-free **Export Focus PNG**, and `Inpaint`/`No inpaint` background toggle), reconstructs unified metric geometry for foreground and background with **MoGe-3** in the Python Web UI (or **MoGe-2** ONNX in the Desktop app), aligns inpainted holes and outpainted borders seamlessly via inverse-depth Poisson stitching, and lifts both layers into a merged 3D Gaussian scene.
- **Full Scene (`Full Scene`):** In the Python Web UI on CUDA (when `tools/gs_refine/.venv` is synced), runs the isolated **`gs-refine`** pipeline (full-frame **MoGe-3** geometry + tiled **Full-SH 3DGS** + parallax-matched tiled **Difix3D+**) with **Fast (`1024px`) | High (`2560px`) | Full Frame** quality presets, optional **Reconstruct objects (SAM 3D)** (tiled **Mask2Former** detection with `Vehicles | Street | All` scope + stage-batched **SAM 3D Objects**), optional **Export 3D meshes (UV PNG)** (watertight **FlexiCubes** `.glb` meshes with `2048×2048` lossless UV-mapped PNG textures + per-object fallback splats), and an inline **Hybrid 3D** viewer tab (`Spark + Three.js`). On CPU-only machines (or `SPLAT_FULL_BACKEND=legacy`) and in the standalone Desktop app, runs single-pass **MoGe-3** (Web UI) / **MoGe-2** (Desktop ONNX) depth and surface normal estimation with tilt-aware **LaMa** border outpainting.

In both modes, the interactive **WebGL 2** preview lets you explore 3D parallax (`9°` tilt in tilt scenes, or `scene.max_tilt_deg` when provided), switch between **`Framed` | `Free 3D`** navigation, zoom (`0.5×`–`4.0×`) and pan (`Shift`+drag / right-drag), import already exported `.ply`/`.splat`/`.spv1` scenes, download compact `.splat` previews, export metric `.ply` point/Gaussian clouds, or export seamless looping **H.264 MP4** orbit videos.

## Features

- **Subject Mask Editor & Background Defocus Export:** Inspect and paint-refine the BiRefNet alpha mask (`Overlay`/`Cutout`/`Defocus`, `Add`/`Erase`, brush size, `Undo`/`Reset`), refine tricky regions interactively with gated **SAM 3** (`facebook/sam3`) using a two-step **Select, then Act** workflow (left-click **Pick** / right-click **Trim** pins or **Find by concept** text prompts with clickable per-instance chips rendered as a cyan selection highlight, followed by **Add to Subject** / **Remove from Subject** / **Replace Subject** buttons with live hover preview and single-step undo), adjust morphological `Edge grow` (`-10..+10px`) and Gaussian `Edge softness` (`0..30px`), rerun **BiRefNet** tightly on your fixed subject (**Refine Edges (BiRefNet)**) for crisp hair and boundary matting without losing interior solidity, tune **Background defocus** strength (`0–100%`) with real-time halo-free preview and **Export Focus PNG** (`<name>-focus.png`, full-resolution lossless PNG keeping only the subject in focus while the 3D scene stays sharp), and toggle background inpainting (`Inpaint` / `No inpaint`) before 3D lifting.
- **Inpainted Depth Alignment & Native-Resolution Foreground Lifting:** Inverse-depth Poisson solver matches inpainted regions and extrapolated borders smoothly to real background geometry while keeping reconstructed hole regions behind the subject. Foreground lifting dynamically sizes resolution to use up to the preview splat budget, uses uniform pinhole grid reconstruction with anisotropic grazing-angle tangent stretching, snaps flying silhouette rim pixels, and blends edges smoothly.
- **High-Resolution Tiled Full-SH 3DGS & Multi-Object Reconstruction:** Web UI **Full Scene** delegates to the isolated CUDA `gs-refine` pipeline (`Fast 1024px`, `High 2560px`, `Full Frame`) with full-frame MoGe-3 perspective geometry, shifted-intrinsics tiled `gsplat` crop optimization, and parallax-matched tiled `Difix3D+` novel-view refinement. Enabling **Reconstruct objects (SAM 3D)** runs global + overlapping tiled **Mask2Former** detection (`Vehicles | Street | All` scope, interior mask hole sealing, exterior `person` occluder pass, partial-sliver rejection) and stage-batched **SAM 3D Objects** reconstruction with protected back-side geometry gradients.
- **Watertight UV-Mapped FlexiCubes 3D Meshes, Native Hybrid 3D Review & Blender Export:** Optional **UV PNG Meshes** decodes watertight **FlexiCubes** `.glb` meshes from SAM 3D latents (narrow-band boundary clamping, hole filling, quadric decimation, Taubin smoothing, component-level exterior culling, front-anchored class aspect-ratio priors for buses/trucks/cars), unwraps with `xatlas` (`2048×2048`), bakes side/roof/back texels from 20 pure-PyTorch CUDA 3DGS orbit renders, projects front texels from the unscaled native full-resolution photo, embeds lossless PNG textures with `KHR_materials_unlit`, and exports per-object fallback `_splat.ply` files. Explore results natively inside the unified full-bleed **Optical Darkroom** studio under **Hybrid 3D** (no iframe, powered by **Spark + Three.js**) with `Hybrid | Meshes Only | Street Splats | Fused Splats` modes, `Unlit Photo | Lit PBR` shading, wireframe (`W`), brightness, 3D click-to-select & hover bounding-box highlights (synced to the live 4-swatch accent picker), smooth fly-to (`F`), interactive Axis Gizmo, **Original Photo Compare Overlay** (`0–100%`, `C`), **Scene Outliner** search/class filters/batch actions, per-object `Mesh | Splat | Off` lazy fallback toggles (`M`/`S`/`H`), a live front-anchored `Length` slider (`0.5×–2.5×`), and **Open in Blender** / **`.py Script`** / **`.blend`** / **`Meshes .glb`** export (`splat_studio.scene_objects.blender_export`, Blender `3.6–5.x` with matched camera/lights/instances, optional KIRI 3DGS auto-detection, and zero-addon Geometry Nodes point-splat fallback). Legacy `/hybrid.html?scene=...` redirects cleanly to `/?hybrid=...`.
- **Scene Effects, Multi-Item 3D Props, Cutout/Inpainting & Water Animations (`Hybrid 3D`):** Every Full Scene can open natively in **Hybrid 3D** with an **Effects & FX** panel featuring: **3D Light-Source Animation** (SAM 3 + luminance peak detection, SparkJS `dyno` splat emissive bounce on street/fused/water splats, procedural GLSL starburst/bloom billboards with camera-ward depth bias, animated dual-shell volumetric headlight ray cones + crossed axial ray blades with yaw/pitch aiming and global/per-light **Ray Speed** regulation `0.00×–4.00×` / `Paused`, synchronized lantern GLB glow pulsing, global visibility boost, and kind-aware click-to-place hand editing), **Multi-Item Prompt-to-3D Objects & Props** (queue a list of item prompts merged additively without overwriting cars or previous items, choose **Unique 3D** per item or **Instanced Hero** `1–3` shared GLBs per category, toggle items **by category** or **1-by-1** `Mesh | Splat | Off` alongside cars in the unified **Scene Outliner** with persisted visibility, regulate **Wind Sway** in place around local top/bottom pivots filtered by **Wind targets** object-type chips `Auto | All | None`, and optionally run non-destructive depth-gated **Cut out & Inpaint** via LaMa + MoGe-3 with **Restore Street** rollback), **GPU Water Animation & 2D Flow Brush** (`Calm Lake` + drifting mist, `Rippling River`, and *Make It Flow* dual-phase `Waterfall Cascade`), optional isolated **AI Water Flow (`tools/water_flow/`: `Lightricks/LTX-Video` + `torchvision` RAFT)**, and deterministic seamless-loop video export.
- **Interactive WebGL 2 Viewer, Splat Import & Exports:**
  - High-fidelity `SPV1` real-time viewer (`GET /api/jobs/{id}/viewer`, default `2,500,000` splat limit) preserving full metric precision, smallest-3 quaternions, FP16 log-scales, Spherical Harmonics degrees `0..3`, Mip-Splatting EWA anti-aliasing, dynamic off-thread depth sorting across all modes (`web/sort_worker.js`), and a **`Framed` | `Free 3D`** camera navigation toggle
  - Import already exported `.ply`, `.splat`, or `.spv1` files (up to `1.5 GB`) via **Import splat** or drag-and-drop (`POST /api/scenes/import`), converting `.ply` directly into `SPV1` with automatic embedded, monocular telephoto, or world-space `Free 3D` framing
  - Legacy `.splat` preview download (32 bytes per splat)
  - Binary `.ply` export unprojected to metric 3D coordinates (`ply_url`, and lossless SH-3 `.ply` in `gs-refine` Full Scene)
  - Unified high-quality H.264 `.mp4` export (`1080p` / `1440p` / `4K`, `24` / `30` / `60 fps`) defaulting to **Hybrid 3D** with deterministic offline SparkJS rendering, subtle cinematic presets (`Subtle Drift`, `Living Still`, `Slow Push-In`, `Gentle Arc`, `Ken Burns`), smooth **C2 cubic B-spline** custom keyframe camera paths (**Path Smoothness** `0–100%`, rotation- and FOV-aware constant-speed arc-length, persisted in `hybrid/effects.json`), configurable additive **Start Hold / End Hold** (`0.0–5.0s` each with live animated effects and smooth ease-in/out), smooth **Photo → Scene Fade** overlay transitions (configurable Intro + optional Outro fade back to the aligned source photo, live viewport preview, and one-click **Insert Home as #1**), and **High** (WebCodecs H.264 High Profile Levels 5.1/5.2 + `mp4-muxer`) or **Ultra** (server-side FFmpeg `libx264 -crf 14 -preset slow` frame sequence via `/api/video/sessions`) quality modes, plus `POST /api/video/mp4` fallback (`<= 256 MB`, `-crf 15`)
  - Automatic post-generation autosave into the gitignored `autosave/<image-name>-<short-uuid>/` directory (source image, mask if layered, `.splat`, `.spv1`, `.ply`, `hybrid/` bundle when present, and `metadata.json`; configurable via `SPLAT_AUTOSAVE_DIR` / `SPLAT_AUTOSAVE`), with full reload directly from the **Saved scenes** sidebar list, `/?autosave=<folder>` deep links, or external folder import via **Load autosave folder**
- **Standalone Native Desktop App (`desktop/`):** Zero-prerequisite pure-native Rust app with full Web parity in the full-bleed **Optical Darkroom** UI (`eframe`/`egui` + `wgpu`, Dark/Light themes, 4 live accents, multi-source dock, Local + Server Saved Scenes autosave browser with ISO-8601 timestamps and drag-and-drop folder loading, live elapsed stage telemetry, Zen mode `Z`, shortcuts `?`) for Windows x64 (ONNX Runtime **DirectML**, `wgpu` DX12/Vulkan/WARP, Media Foundation H.264) and macOS Apple Silicon `arm64` (ONNX Runtime **Apple Silicon CPU MLAS/NEON**, `wgpu` Metal, AVFoundation/VideoToolbox H.264). Includes standalone single-pass bilinear **Background Defocus** + Focus PNG export, `0..30px` edge softness, **Refine Edges (BiRefNet)**, SuperSplat-parity `SPV1` (SH0–3, `2.5M` splats, async log-depth sort, `Framed | Free 3D` navigation, `.ply`/`.splat`/`.spv1` import), a native `wgpu` **Hybrid 3D** viewer + **2D Flow Brush**, a **Point Cloud** transition studio (**tab `5`**, single-cloud & A → B morphs up to 1M bokeh points, WBOIT `Soft Solid` / linear `Additive Glow`, 8-slot WGSL modifier stack, shared presets, `MoGe-3 CUDA` via optional bridge or offline `MoGe-2 Local` ONNX fallback, and H.264 MP4 export), **Hybrid 3D point-cloud bookends** (`Point Cloud` / `Photo → Cloud` intro & outro with Home return legs and `Continuous Leak` option), and **C2 cubic B-spline** camera-path MP4 export (`1080p/1440p/4K`, `24/30/60 FPS`, additive holds, photo fade). An optional local Python/CUDA backend bridge (`splat-bridge`, `http://127.0.0.1:8765`, auto-started on app launch when a local `splat_studio` checkout and `.venv`/`uv` are present and `python_bridge_auto_start` is enabled) unlocks **bridge-first Focus mode**, **server autosaves** with remote cache sync, SAM 3 two-step refinement, Full Scene `gs-refine` (`Vehicles | Street | All` object presets), SAM 3D Objects, UV PNG meshes, Multi-Item 3D Props, Scene Effects, and AI Water Flow when a local server is running.

## Quick Start

### Option A: Standalone Native Desktop App (`desktop/`)

The native Rust desktop app runs **without** Python, Node.js, CUDA toolkit, Visual C++ Build Tools, Xcode Command Line Tools, or `ffmpeg`, downloading or importing the three ONNX weights (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`) on first launch (anonymously from [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx) or via local folder import) and providing a manual **Auto (GPU → CPU) / CPU Only** toggle persisted in `config.json`.

- **Windows x64 (`splat-studio.exe`):** Uses ONNX Runtime **DirectML** GPU acceleration (with automatic CPU fallback), `wgpu` (DX12 / Vulkan / WARP), and Windows **Media Foundation** H.264 encoding. The per-user NSIS installer (`SplatStudio-Setup-0.1.0-x64.exe`, ~19.2 MB) installs to `%LOCALAPPDATA%\Programs\SplatStudio\` without administrator privileges and stores models/config in `%LOCALAPPDATA%\SplatStudio\`.
- **macOS Apple Silicon (`Splat Studio.app`, `arm64`, macOS 13.0+):** Uses ONNX Runtime **Apple Silicon CPU (MLAS/NEON)** inference (fast & reliable across BiRefNet, LaMa, and MoGe-2 without CoreML dynamic-subgraph stalls), `wgpu` (**Metal**) 3D rendering, and native **AVFoundation / VideoToolbox** H.264 encoding. The drag-to-Applications disk image (`SplatStudio-0.1.0-arm64.dmg`, ~17.5 MB) packages `Splat Studio.app` and stores models/config in `~/Library/Application Support/SplatStudio/`.

**Windows build & installer (`PowerShell`, requires [NSIS](https://nsis.sourceforge.io/) `makensis.exe`):**

```powershell
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1
```

**macOS Apple Silicon build & `.dmg` (`zsh` / `bash`, requires Xcode Command Line Tools & `aarch64-apple-darwin` target):**

```bash
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml
./desktop/installer/build_dmg.sh
```

For build prerequisites, ONNX model export, Hugging Face hosting, Gatekeeper/SmartScreen first-launch instructions, versioning, and clean-profile checklists, see [the Desktop Build & Ship Guide](docs/desktop-build-and-ship.md).

### Option B: Python + Web UI (`run.bat` / `run.ps1`, Windows)

#### Prerequisites

- **Windows 10/11** (64-bit)
- [`uv`](https://docs.astral.sh/uv/)
- [Node.js 22 or newer](https://nodejs.org/) and `npm`
- **NVIDIA GPU** with CUDA support (detected automatically via `nvidia-smi` for PyTorch `cu128`; falls back to CPU PyTorch when unavailable)
- Optional: sync `tools/gs_refine/` (`uv --directory tools/gs_refine sync --python 3.10`) to unlock the CUDA `gs-refine` backend inside Web UI **Full Scene**
- Optional: `ffmpeg` on `PATH` for server-side MP4 fallback conversion in browsers without H.264 WebCodecs

#### Launch

```powershell
.\run.bat
```

Or invoke PowerShell directly:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

On first run, `run.ps1`:

1. Installs Python 3.12 dependencies into `.venv` via `uv`.
2. Downloads the LaMa TorchScript inpainting weights (`models/big-lama.pt`, ~196 MB).
3. Builds the React + Vite single-entry studio bundle (`web/index.html` and `web/ui/`).
4. Starts FastAPI + Uvicorn at `http://127.0.0.1:8765/`.

Pretrained weights downloaded on demand:

- **BiRefNet** (`ZhengPeng7/BiRefNet`), **MoGe-3** (`microsoft/moge-3-vitl`, pure-PyTorch CPU/CUDA sparse 3D refinement with zero `FlexGEMM`/`Triton` dependencies; or `microsoft/moge-2-vitl-normal` when `SPLAT_MOGE_VERSION=2`), **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`, for multi-object extraction), and **Difix3D+** (`nvidia/difix_ref`, for `gs-refine` Stage 4 novel-view refinement) are cached automatically by Hugging Face.
- **SAM 3** (`facebook/sam3`, used by interactive Mask Editor point & text/instance refinement) and **SAM 3D Objects** (`facebook/sam-3d-objects`, used by `--auto-objects` / multi-object Full Scene) are gated on Hugging Face: accept the upstream SAM License terms and authenticate via `hf auth login`, `HF_TOKEN`, or local directories (`SPLAT_SAM3_DIR`, `SPLAT_SAM3D_DIR`). Missing credentials never affect server startup, basic `Subject Focus` brush editing/defocus, or basic `Full Scene`.

##### Launcher Options & Environment Variables

- **CPU-only mode:** `.\run.bat -Cpu`
- **Setup only (sync Python + download LaMa + build UI):** `.\run.bat -SetupOnly`
- **Custom host / port:** `.\run.bat -BindHost 0.0.0.0 -Port 8765`
- **Environment variables:**
  - `SPLAT_HOST` — bind address (default `127.0.0.1`)
  - `SPLAT_PORT` — bind port (default `8765`)
  - `SPLAT_TORCH_DEVICE` — device override (`auto`, `cuda`, `mps`, `cpu`)
  - `SPLAT_MOGE_VERSION` — geometry model version in the Python Web UI (`3` default, or `2` for MoGe-2 fallback)
  - `SPLAT_MOGE_REFINE_STEPS` — MoGe-3 sparse 3D refinement iterations (`0`–`3`, default `3`)
  - `SPLAT_SAM3_MODEL` — optional Hugging Face repo ID override for interactive SAM 3 mask refinement (default `facebook/sam3`)
  - `SPLAT_SAM3_DIR` — optional local directory containing `facebook/sam3` weights and config
  - `SPLAT_SAM3D_DIR` — optional local directory containing `facebook/sam-3d-objects` `pipeline.yaml` and checkpoints (for Full Scene multi-object reconstruction)
  - `SPLAT_BLENDER_BIN` / `BLENDER_PATH` — optional path to a local Blender 3.6+ executable for **Open in Blender** and headless `.blend` export
  - `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` — Hugging Face token for gated `facebook/sam-3d-objects` downloads (alternative to `hf auth login` or `SPLAT_SAM3D_DIR`)
  - `SPLAT_FULL_BACKEND` — Web UI **Full Scene** backend (`auto` default uses isolated CUDA `gs-refine` with MoGe-3 + tiled Full-SH 3DGS + Difix + optional tiled SAM 3D objects; `legacy` forces quick single-pass MoGe-3)
  - `SPLAT_VIEW_SPLATS` — maximum splats in viewer preview (default `2500000`)
  - `SPLAT_JOB_TTL` — finished job sliding retention TTL in seconds (default `86400`, refreshed on scene/hybrid/PLY access)
  - `SPLAT_AUTOSAVE` — set to `0`, `false`, `no`, or `off` to disable automatic post-generation asset saving (default enabled)
  - `SPLAT_AUTOSAVE_DIR` — root directory for autosaved generation folders (default `<repo>/autosave`, empty string disables)
  - `SPLAT_CPU_THREADS` — PyTorch CPU worker thread count

## Project Layout

| Path | Purpose |
| --- | --- |
| `splat_studio/server.py` | FastAPI endpoints, job queue, scene/hybrid streaming, splat import, MP4 transcode route |
| `splat_studio/autosave.py` | Post-generation asset autosaving to `autosave/<image-name>-<short-uuid>/` |
| `splat_studio/gaussians.py` | `Gaussians3D`, quaternion/covariance math, unprojection, binary `.ply` export |
| `splat_studio/viewer_pack.py` | Compact GPU-ready `SPV1` binary packer (metric XYZ, FP16 log-scales, smallest-3 quats, SH degrees `0..3`) and `.ply`/`.splat`/`.spv1` importer |
| `splat_studio/model.py` | EXIF-aware image loading, device selection, `.splat` packing, PLY export |
| `splat_studio/layered/` | BiRefNet matting, LaMa inpainting/outpainting, pure-PyTorch MoGe-3/MoGe-2 lifting, depth alignment, SAM 3D Objects & FlexiCubes mesh decoding, `gs-refine` bridge, video transcode |
| `splat_studio/scene_objects/` | Global + tiled Mask2Former segmentation, stage-batched SAM 3D extraction, occlusion-aware alignment (`align.py`), versioned Objects Bundle CLI, 20-view 3DGS renderer, `xatlas` UV PNG mesh baking, Blender exporter (`blender_export.py`), Hybrid viewer static server |
| `frontend/` | React 19 + Tailwind CSS v4 + Radix UI + Vite 6 full-bleed **Optical Darkroom** studio (`src/App.jsx`, `src/components/studio/`, `src/state/useStudioStore.js`) and native **Hybrid 3D** engine (`src/engines/hybridEngine.js`, Spark + Three.js) |
| `web/` | Built frontend (`index.html`, `hybrid.html`, `ui/`), WebGL 2 viewer (`viewer.js`, `sort_worker.js`), mask editor, workflow timeline, MP4 exporter |
| `desktop/` | Standalone Rust desktop workspace (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`), Windows NSIS installer, and macOS `.dmg` packager (`desktop/installer/`) |
| `docs/kb/` | System knowledge base: architecture & tools (`tools.md`), standing decisions (`decisions.md`), verified runs (`run-history.md`), and per-feature "how it works" guides (`docs/kb/features/`) |
| `docs/desktop-build-and-ship.md` | Windows & macOS desktop build, ONNX export, Hugging Face hosting, and installer shipping guide |
| `tools/export_desktop_onnx.py` | Developer ONNX exporter and parity verifier for the standalone desktop app |
| `tools/gs_refine/` | Standalone isolated Python 3.10 CLI (`gs-refine`) for full-SH 3DGS optimization |
| `tests/` | Python (`pytest`) and JavaScript (`node --test`) verification suites |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `docs/licenses/` | Repository MIT license, third-party model licenses, dataset notices, and BibTeX citations |

## Standalone Full-SH 3DGS CLI (`tools/gs_refine/`)

For offline photorealistic, anti-aliased, degree-3 Spherical Harmonics `.ply` generation (`gs-refine`), an isolated `uv` subproject lives under `tools/gs_refine/` (Python 3.10 + PyTorch `2.4.1+cu124` + prebuilt `gsplat==1.5.3` + `nvidia/difix_ref`) without affecting the root Splat Studio environment:

```powershell
# Sync isolated Python 3.10 CUDA environment
uv --directory tools/gs_refine sync --python 3.10

# Full 5-stage pipeline (default MoGe-3 + LaMa borders + gsplat + Difix + hole seeding -> SH-3 .ply + 30fps 1280px turntable.mp4; pass --moge-version 2 for MoGe-2 fallback)
uv --directory tools/gs_refine run --no-sync gs-refine ../../web/assets/example.webp -o ../../out_3dgs.ply --preview-dir ../../preview

# Fast local mode without diffusion refinement (defaults to SH degree 0)
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --no-difix

# Multi-object street recreation (auto-runs splat_studio.scene_objects for vehicles + raises default --max-splats to 1000000)
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --auto-objects --max-objects 8 -o ../../out_3dgs.ply --preview-dir ../../preview

# Inspect/curate masks first, then reuse the bundle
uv run --no-sync python -m splat_studio.scene_objects ../../photo.jpg -o ../../out_objects --masks-only
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --objects-dir ../../out_objects -o ../../out_3dgs.ply

# High-resolution tiled full-SH 3DGS (default MoGe-3 depth + tiled gsplat crop fitting + parallax-matched tiled Difix; pass --moge-version 2 to fall back)
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 4580 --tile-size 1280 --max-tilt 6.0 --views-per-round 8 --warm-steps 1200 --round-steps 1600 --init-splats 1200000 --max-splats 2000000 --preview-edge 1920 --preview-dir ../../preview_tiled -o ../../out_tiled.ply

# Export UV-mapped lossless PNG FlexiCubes .glb meshes alongside Full-SH 3DGS (with per-object fallback _splat.ply) and view in the Hybrid Spark + Three.js viewer
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --tiled --max-edge 2560 --auto-objects --class-preset vehicles --max-objects 12 --mesh-tex-size 2048 --max-mesh-faces 50000 --hybrid-dir ../../out_hybrid -o ../../out_fused.ply
uv run --no-sync python -m splat_studio.scene_objects.serve ../../out_hybrid --port 8769
```

Note that `uv --directory tools/gs_refine` runs with `tools/gs_refine/` as the working directory, so relative paths like `../../web/assets/example.webp` resolve relative to `tools/gs_refine/` (or pass absolute paths). Preview flags default to `--preview-edge 1280 --turntable-frames 120 --turntable-fps 30`. Requires a CUDA GPU and `models/big-lama.pt` (downloaded by `.\run.bat -SetupOnly`, or passed via `--lama-checkpoint`; falls back to bounded-frustum mode if omitted). Also invokable via `uv --directory tools/gs_refine run --no-sync python -m gs_refine`.

## Development & Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/viewer_fidelity.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs

cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

To verify the standalone CLI package:

```powershell
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v
```

Where `make` is installed, `make quality` runs formatting, lint, strict type checks, and tests.

## Licenses & Model Attribution

Splat Studio's source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights downloaded at runtime and third-party libraries remain governed by their own upstream licenses, including **non-commercial**, **research-only**, and **gated-access** terms (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

| Model / Library | Used In | Upstream Source | License | Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** | Python Web UI, Desktop ONNX, `gs-refine` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** | Python Web UI, Desktop ONNX, `gs-refine` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-3** (+ `facebook/dinov2-large`) | Python Web UI (default), `gs-refine` (default) | [`microsoft/moge-3-vitl`](https://huggingface.co/microsoft/moge-3-vitl) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **MoGe-2** (+ `facebook/dinov2-large`) | Desktop ONNX, Python/`gs-refine` fallback | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **SAM 3** | Python Web UI Mask Editor (`splat_studio/layered/sam3_refine.py`) | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | **SAM License (gated on Hugging Face)** | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **SAM 3D Objects** | `splat_studio.scene_objects`, `gs-refine --auto-objects` (Full Scene) | [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) | **SAM License (gated on Hugging Face)** | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **Mask2Former** | `splat_studio.scene_objects` / `gs-refine --auto-objects` | [`facebook/mask2former-swin-large-coco-instance`](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | **CC BY-NC 4.0 (Model Zoo weights, non-commercial)**; MIT (code) | See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| **Difix3D+** | `gs-refine` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `gs-refine` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **LTX-Video** | `tools/water_flow/` (optional AI water flow) | [`Lightricks/LTX-Video`](https://huggingface.co/Lightricks/LTX-Video) | Apache-2.0 | — |
| **RAFT** (`torchvision`) | `tools/water_flow/` | [`pytorch/vision`](https://github.com/pytorch/vision) | BSD-3-Clause | — |
| **Spark** (`@sparkjsdev/spark`), **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**, **shadcn/ui** | Web frontend (`frontend/`), mesh baking (`splat_studio/scene_objects/`) | [`@sparkjsdev/spark`](https://github.com/sparkjsdev/spark), [`mrdoob/three.js`](https://github.com/mrdoob/three.js), [`jpcy/xatlas`](https://github.com/jpcy/xatlas), [`pyvista/fast-simplification`](https://github.com/pyvista/fast-simplification), [`mikedh/trimesh`](https://github.com/mikedh/trimesh), [`Vanilagy/mp4-muxer`](https://github.com/Vanilagy/mp4-muxer), [`shadcn/ui`](https://ui.shadcn.com/) | MIT | [`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md) |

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
