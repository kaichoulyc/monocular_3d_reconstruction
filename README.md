# Splat Studio

Local monocular 3D Gaussian Splatting workbench for turning single photos into interactive, tilt-explorable 3D scenes on Windows (CUDA GPU or CPU).

## Overview

Splat Studio provides two reconstruction workflows from a single JPEG, PNG, or WebP photograph:

- **Subject Focus (Layered Mode):** Segments the foreground subject with **BiRefNet**, allows interactive mask refinement (`Overlay`/`Cutout`, brush add/erase, edge grow/softness, optional LaMa background inpainting), reconstructs unified metric geometry for foreground and background with **MoGe-2**, aligns inpainted holes and outpainted borders seamlessly via inverse-depth Poisson stitching, and lifts both layers into a merged 3D Gaussian scene.
- **Full Scene:** Runs single-pass **MoGe-2** depth and surface normal estimation with tilt-aware **LaMa** border outpainting and packs a budget-sized 3D Gaussian scene.

In both modes, the interactive **WebGL 2** preview lets you explore parallax depth (up to `9°` tilt with pre-outpainted borders), zoom (`0.5×`–`4.0×`) and pan (`Shift`+drag / right-drag), download compact `.splat` previews, export metric `.ply` point/Gaussian clouds, or export seamless 4-second looping **H.264 MP4** orbit videos.

## Features

- **Subject Mask Editor:** Inspect and paint-refine the BiRefNet alpha mask, adjust morphological `Edge grow` and Gaussian `Edge softness`, and toggle background inpainting before 3D lifting.
- **Inpainted Depth Alignment:** Inverse-depth Poisson solver matches inpainted regions and extrapolated borders smoothly to real background geometry while keeping reconstructed hole regions behind the subject.
- **Native-Resolution Foreground Lifting:** Dynamically sizes foreground splat resolution to use up to the `1,000,000` preview splat budget, uses uniform pinhole grid reconstruction with anisotropic grazing-angle tangent stretching, and blends edges smoothly.
- **Interactive WebGL 2 Viewer & Exports:**
  - `.splat` real-time preview (32 bytes per splat, default `1,000,000` splat limit)
  - Binary `.ply` export unprojected to metric 3D coordinates (`ply_url`)
  - Looping 4-second H.264 `.mp4` orbit export via WebCodecs + `mp4-muxer`, native `MediaRecorder` MP4, or server-side `ffmpeg` fallback (`/api/video/mp4`)

## Quick Start (Windows)

### Option A: Standalone Native Windows Desktop App (`desktop/`)

The native Rust desktop app (`splat-studio.exe`) runs **without** Python, Node.js, CUDA toolkit, Visual C++ Build Tools, or `ffmpeg`, using ONNX Runtime (DirectML GPU with automatic CPU fallback and a manual **Auto (GPU → CPU) / CPU Only** toggle persisted in `%LOCALAPPDATA%\SplatStudio\config.json`), `wgpu` (DX12 / Vulkan / WARP), and Windows Media Foundation H.264 encoding.

- **Per-user NSIS Installer:** `SplatStudio-Setup-0.1.0-x64.exe` (~19 MB) installs to `%LOCALAPPDATA%\Programs\SplatStudio\` without administrator privileges and downloads (or imports locally) the three ONNX weights (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`) into `%LOCALAPPDATA%\SplatStudio\models\`.
- **Build from source:**

```powershell
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
```

- **Build the NSIS installer** (requires [NSIS](https://nsis.sourceforge.io/) `makensis.exe`):

```powershell
# Production installer (requires gitignored desktop/installer/manifest.local.json with Google Drive file IDs)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1

# Local smoke-test installer using placeholder manifest.example.json (use "Import local models folder" in app)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1 -UseExampleManifest
```

To export the ONNX models from PyTorch during development, or for the full Google Drive model hosting, versioning, and shipping checklist, see [the Windows Desktop Build & Ship Guide](docs/desktop-build-and-ship.md).

### Option B: Python + Web UI (`run.bat` / `run.ps1`)

#### Prerequisites

- **Windows 10/11** (64-bit)
- [`uv`](https://docs.astral.sh/uv/)
- [Node.js 22 or newer](https://nodejs.org/) and `npm`
- **NVIDIA GPU** with CUDA support (detected automatically via `nvidia-smi` for PyTorch `cu128`; falls back to CPU PyTorch when unavailable)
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
3. Builds the React + Vite frontend bundle (`web/index.html` and `web/ui/`).
4. Starts FastAPI + Uvicorn at `http://127.0.0.1:8765/`.

BiRefNet (`ZhengPeng7/BiRefNet`) and MoGe-2 (`microsoft/moge-2-vitl-normal`) weights are downloaded on demand and cached by Hugging Face.

##### Launcher Options & Environment Variables

- **CPU-only mode:** `.\run.bat -Cpu`
- **Setup only (sync Python + download LaMa + build UI):** `.\run.bat -SetupOnly`
- **Custom host / port:** `.\run.bat -BindHost 0.0.0.0 -Port 8765`
- **Environment variables:**
  - `SPLAT_HOST` — bind address (default `127.0.0.1`)
  - `SPLAT_PORT` — bind port (default `8765`)
  - `SPLAT_TORCH_DEVICE` — device override (`auto`, `cuda`, `mps`, `cpu`)
  - `SPLAT_VIEW_SPLATS` — maximum splats in `.splat` preview (default `1000000`)
  - `SPLAT_CPU_THREADS` — PyTorch CPU worker thread count

## Project Layout

| Path | Purpose |
| --- | --- |
| `splat_studio/server.py` | FastAPI endpoints, job queue, scene streaming, MP4 transcode route |
| `splat_studio/gaussians.py` | `Gaussians3D`, quaternion/covariance math, unprojection, binary `.ply` export |
| `splat_studio/model.py` | EXIF-aware image loading, device selection, `.splat` packing, PLY export |
| `splat_studio/layered/` | BiRefNet matting, LaMa inpainting/outpainting, MoGe-2 lifting, depth alignment, packing, video |
| `frontend/` | React 19 + Tailwind CSS v4 + Vite UI source |
| `web/` | WebGL 2 `.splat` viewer, mask editor, workflow timeline, MP4 exporter |
| `desktop/` | Standalone Rust desktop workspace (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`) and NSIS installer (`desktop/installer/`) |
| `docs/desktop-build-and-ship.md` | Windows desktop build, ONNX export, Google Drive hosting, and installer shipping guide |
| `tools/export_desktop_onnx.py` | Developer ONNX exporter and parity verifier for the standalone desktop app |
| `tools/gs_refine/` | Standalone isolated Python 3.10 CLI (`gs-refine`) for full-SH 3DGS optimization |
| `tests/` | Python (`pytest`) and JavaScript (`node --test`) verification suites |

## Standalone Full-SH 3DGS CLI (`tools/gs_refine/`)

For offline photorealistic, anti-aliased, degree-3 Spherical Harmonics `.ply` generation (`gs-refine`), an isolated `uv` subproject lives under `tools/gs_refine/` (Python 3.10 + PyTorch `2.4.1+cu124` + prebuilt `gsplat==1.5.3` + `nvidia/difix_ref`) without affecting the root Splat Studio environment:

```powershell
# Sync isolated Python 3.10 CUDA environment
uv --directory tools/gs_refine sync --python 3.10

# Full 5-stage pipeline (MoGe-2 + LaMa borders + gsplat + Difix + hole seeding -> SH-3 .ply + 30fps 1280px turntable.mp4)
uv --directory tools/gs_refine run --no-sync gs-refine ../../web/assets/example.webp -o ../../out_3dgs.ply --preview-dir ../../preview

# Fast local mode without diffusion refinement (defaults to SH degree 0)
uv --directory tools/gs_refine run --no-sync gs-refine ../../photo.jpg --no-difix
```

Note that `uv --directory tools/gs_refine` runs with `tools/gs_refine/` as the working directory, so relative paths like `../../web/assets/example.webp` resolve relative to `tools/gs_refine/` (or pass absolute paths). Preview flags default to `--preview-edge 1280 --turntable-frames 120 --turntable-fps 30`. Requires a CUDA GPU and `models/big-lama.pt` (downloaded by `.\run.bat -SetupOnly`, or passed via `--lama-checkpoint`; falls back to bounded-frustum mode if omitted). Also invokable via `uv --directory tools/gs_refine run --no-sync python -m gs_refine`.

## Development & Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs

cargo fmt --manifest-path desktop/Cargo.toml --check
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
