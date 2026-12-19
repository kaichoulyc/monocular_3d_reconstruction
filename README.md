# Splat Studio

Local monocular 3D Gaussian Splatting workbench for turning single photos into interactive, tilt-explorable 3D scenes on Windows (x64, DirectML/CUDA/CPU) and macOS Apple Silicon (`arm64`, Apple Silicon CPU/Metal).

## Overview

Splat Studio provides three reconstruction workflows in the Python Web UI (**Subject Focus**, **Subject 360°**, and **Full Scene**) and two workflows (**Subject Focus** and **Full Scene**) in the standalone native Desktop app from a single photograph (JPEG, PNG, or WebP in the Python Web UI; the native Desktop app also supports BMP, GIF, TIFF, ICO, TGA, QOI, PNM, plus HEIC, HEIF, AVIF, and JP2 on macOS):

- **Subject Focus (Layered Mode):** Segments the foreground subject with **BiRefNet**, allows interactive mask refinement (`Overlay`/`Cutout`, brush add/erase, edge grow/softness, optional LaMa background inpainting), reconstructs unified metric geometry for foreground and background with **MoGe-3** in the Python Web UI (or **MoGe-2** ONNX in the Desktop app), aligns inpainted holes and outpainted borders seamlessly via inverse-depth Poisson stitching, and lifts both layers into a merged 3D Gaussian scene.
- **Subject 360° (Python Web UI):** Segments the subject with **BiRefNet**, optionally inpaints only the occluded hole behind the subject with **LaMa** (skipping outer border outpainting), predicts metric geometry with **MoGe-3**, lets you pick **Hunyuan3D (Sculpted)** (default, pure-PyTorch `tencent/Hunyuan3D-2.1` Shape + `hunyuan3d-paint-v2-0` Multi-View RGB fused with crisp real-photo front anchoring for sculpted full-body and loose clothing depth), **LHM++ (Human)** (public `Damo_XR_Lab/LHMPP-700M-PixelShuffle` + `3DAIGC/LHMPP-Prior`), **Body (MHR)** (`facebook/sam-3d-body-dinov3`), or **General (Objects)** (`facebook/sam-3d-objects`) in the Mask Preview bar, and unlocks a full 360° orbit viewer with off-thread depth sorting, background auto-fade behind ~90°, `Scene` / `Subject only` layer toggling (and `.ply` export), and 6-second 360° turntable MP4 export.
- **Full Scene:** Runs single-pass **MoGe-3** (Python Web UI) / **MoGe-2** (Desktop ONNX) depth and surface normal estimation with tilt-aware **LaMa** border outpainting and packs a budget-sized 3D Gaussian scene.

In all modes, the interactive **WebGL 2** preview lets you explore 3D parallax (`9°` tilt in tilt scenes, or full 360° yaw / `±75°` pitch in `Subject 360°`), zoom (`0.5×`–`4.0×`) and pan (`Shift`+drag / right-drag), download compact `.splat` previews, export metric `.ply` point/Gaussian clouds (`layer=all` or `layer=subject` in `Subject 360°`), or export seamless looping **H.264 MP4** orbit videos.

## Features

- **Subject Mask Editor:** Inspect and paint-refine the BiRefNet alpha mask, adjust morphological `Edge grow` and Gaussian `Edge softness`, and toggle background inpainting before 3D lifting.
- **Inpainted Depth Alignment:** Inverse-depth Poisson solver matches inpainted regions and extrapolated borders smoothly to real background geometry while keeping reconstructed hole regions behind the subject.
- **Native-Resolution Foreground Lifting:** Dynamically sizes foreground splat resolution to use up to the `1,000,000` preview splat budget, uses uniform pinhole grid reconstruction with anisotropic grazing-angle tangent stretching, and blends edges smoothly.
- **Subject 360° Engines (Hunyuan3D, LHM++, SAM 3D Body & SAM 3D Objects):** Pure-PyTorch **Hunyuan3D (Sculpted)** (*Powered by Tencent Hunyuan*: `tencent/Hunyuan3D-2.1` Shape + `tencent/Hunyuan3D-2` `hunyuan3d-paint-v2-0` Multi-View RGB, automatic dual-pass high-res Head/Bust sculpting & seamless collar/shoulder grafting on standing photos, isotropic 7-DoF alignment, exact triangle front occlusion, dense dual-topology surface-tangent 3D Gaussians, and eroded-rim real-photo front anchoring; zero compiled CUDA/MSVC extensions) leads the 4-way selector alongside **LHM++ (Human)** (`aigc3d/LHM-plusplus`), **Body (MHR)** (`facebook/sam-3d-body-dinov3`), and **General (Objects)** (`facebook/sam-3d-objects`), enabling full 360° orbit inspection (`web/sort_worker.js` dynamic 16-bit counting sort, smooth background auto-fade across `75°..105°`, and `Scene` / `Subject only` layer toggle).
- **Interactive WebGL 2 Viewer & Exports:**
  - High-fidelity `SPV1` real-time viewer (`GET /api/jobs/{id}/viewer`, default `2,500,000` splat limit) preserving full metric precision, smallest-3 quaternions, FP16 log-scales, Spherical Harmonics degrees `0..3`, Mip-Splatting EWA anti-aliasing, dynamic off-thread depth sorting across all modes, and a **`Framed` | `Free 3D`** camera navigation toggle
  - Import already exported `.ply`, `.splat`, or `.spv1` files (up to `1.5 GB`) via **Import splat** or drag-and-drop (`POST /api/scenes/import`), converting `.ply` directly into `SPV1` with automatic embedded, monocular, or world-space `Free 3D` framing
  - Legacy `.splat` preview download (32 bytes per splat)
  - Binary `.ply` export unprojected to metric 3D coordinates (`ply_url`, supporting `?layer=subject` in `Subject 360°`)
  - Looping H.264 `.mp4` export (4-second parallax orbit for tilt scenes; 6-second 360° turntable for `Subject 360°`) via WebCodecs + `mp4-muxer`, native `MediaRecorder` MP4, or server-side `ffmpeg` fallback (`/api/video/mp4`)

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

BiRefNet (`ZhengPeng7/BiRefNet`) and MoGe-3 (`microsoft/moge-3-vitl`, with pure-PyTorch CPU/CUDA sparse 3D refinement and zero `FlexGEMM`/`Triton` dependencies; or `microsoft/moge-2-vitl-normal` when `SPLAT_MOGE_VERSION=2`) weights are downloaded on demand and cached by Hugging Face. For **Subject 360°**, **LHM++ (Human)** uses public, ungated weights (`Damo_XR_Lab/LHMPP-700M-PixelShuffle` on ModelScope + selective `3DAIGC/LHMPP-Prior` files on Hugging Face, cached under `%LOCALAPPDATA%\splat-studio\lhmpp\` or `SPLAT_LHMPP_DIR`). Optionally, accept the gated model terms on Hugging Face for [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) (**Body (MHR)**) and/or [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) (**General (Objects)**) and authenticate via `hf auth login`, `HF_TOKEN`, or local `SPLAT_SAM3D_BODY_DIR` / `SPLAT_SAM3D_DIR` directories (missing credentials never affect server startup, `Subject Focus`, or `Full Scene`).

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
  - `SPLAT_HUNYUAN3D_DIR` — optional local directory containing `hunyuan3d-dit-v2-1/` and `hunyuan3d-paint-v2-0/` checkpoints (defaults to `%LOCALAPPDATA%\splat-studio\hunyuan3d\`)
  - `SPLAT_LHMPP_DIR` — optional local directory containing LHM++ `config.json`, `model.safetensors`, and selective `prior/` assets (defaults to `%LOCALAPPDATA%\splat-studio\lhmpp\`)
  - `SPLAT_SAM3D_BODY_DIR` — optional local directory containing `facebook/sam-3d-body-dinov3` `model_config.yaml`, `model.ckpt`, and `assets/mhr_model.pt`
  - `SPLAT_SAM3D_DIR` — optional local directory containing `facebook/sam-3d-objects` `pipeline.yaml` and checkpoints
  - `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` — Hugging Face token for gated `facebook/sam-3d-body-dinov3` / `facebook/sam-3d-objects` downloads (alternative to `hf auth login` or local checkpoint directories)
  - `SPLAT_FULL_BACKEND` — Web UI **Full Scene** backend (`auto` default uses isolated CUDA `gs-refine` with MoGe-3 + tiled Full-SH 3DGS + Difix + optional tiled SAM 3D objects; `legacy` forces quick single-pass MoGe-3)
  - `SPLAT_VIEW_SPLATS` — maximum splats in viewer preview (default `2500000`)
  - `SPLAT_CPU_THREADS` — PyTorch CPU worker thread count

## Project Layout

| Path | Purpose |
| --- | --- |
| `splat_studio/server.py` | FastAPI endpoints, job queue, scene streaming, MP4 transcode route |
| `splat_studio/gaussians.py` | `Gaussians3D`, quaternion/covariance math, unprojection, binary `.ply` export |
| `splat_studio/viewer_pack.py` | Compact GPU-ready `SPV1` binary packer (metric XYZ, FP16 log-scales, smallest-3 quats, SH degrees `0..3`) |
| `splat_studio/model.py` | EXIF-aware image loading, device selection, `.splat` packing, PLY export |
| `splat_studio/layered/` | BiRefNet matting, LaMa inpainting/outpainting, pure-PyTorch MoGe-3/MoGe-2 lifting, depth alignment, packing, video |
| `splat_studio/scene_objects/` | Mask2Former vehicle segmentation, stage-batched SAM 3D extraction, occlusion-aware alignment, versioned Objects Bundle CLI |
| `frontend/` | React 19 + Tailwind CSS v4 + Vite UI source |
| `web/` | WebGL 2 `.splat` viewer, mask editor, workflow timeline, MP4 exporter |
| `desktop/` | Standalone Rust desktop workspace (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`), Windows NSIS installer, and macOS `.dmg` packager (`desktop/installer/`) |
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

# Full 5-stage pipeline (MoGe-2 + LaMa borders + gsplat + Difix + hole seeding -> SH-3 .ply + 30fps 1280px turntable.mp4)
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
```

Note that `uv --directory tools/gs_refine` runs with `tools/gs_refine/` as the working directory, so relative paths like `../../web/assets/example.webp` resolve relative to `tools/gs_refine/` (or pass absolute paths). Preview flags default to `--preview-edge 1280 --turntable-frames 120 --turntable-fps 30`. Requires a CUDA GPU and `models/big-lama.pt` (downloaded by `.\run.bat -SetupOnly`, or passed via `--lama-checkpoint`; falls back to bounded-frustum mode if omitted). Also invokable via `uv --directory tools/gs_refine run --no-sync python -m gs_refine`.

## Development & Quality Gates

```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs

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

Splat Studio's source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights downloaded at runtime and third-party libraries remain governed by their own upstream licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

| Model / Library | Used In | Upstream Source | License | Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** | Python Web UI, Desktop ONNX, `gs-refine` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** | Python Web UI, Desktop ONNX, `gs-refine` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-3** (+ `facebook/dinov2-large`) | Python Web UI (default) | [`microsoft/moge-3-vitl`](https://huggingface.co/microsoft/moge-3-vitl) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **MoGe-2** (+ `facebook/dinov2-large`) | Desktop ONNX, `gs-refine`, Python fallback | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (DINOv2) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **Mask2Former** | `splat_studio.scene_objects` / `gs-refine --auto-objects` | [`facebook/mask2former-swin-large-coco-instance`](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | Apache-2.0 | — |
| **Difix3D+** | `gs-refine` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `gs-refine` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **shadcn/ui** | Web frontend (`frontend/`) | [`shadcn/ui`](https://ui.shadcn.com/) | MIT | [`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md) |

**Waymo Open Dataset Attribution (MoGe-2):**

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

### Tencent Hunyuan3D

**Powered by Tencent Hunyuan** — Subject 360° sculpted geometry and multi-view RGB synthesis use [`tencent/Hunyuan3D-2.1`](https://huggingface.co/tencent/Hunyuan3D-2.1) (Shape) and [`tencent/Hunyuan3D-2`](https://huggingface.co/tencent/Hunyuan3D-2) (`hunyuan3d-paint-v2-0`) under the Tencent Hunyuan Community License Agreement.
