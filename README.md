# SHARP Studio (Windows & RK3588)

**[Apple ML-SHARP](https://github.com/apple-aiml-research/ml-sharp)** is a research model that reconstructs a 3D Gaussian scene from a single photo. It uses that scene to render nearby viewpoints. This repository provides an interactive local studio and browser preview for **Windows** (PyTorch with automatic NVIDIA CUDA 12.8 or CPU fallback via `uv`) and **Rockchip RK3588** (FP16 NPU encoders + CPU decoder).

## Horse scene demo

![Full SHARP Studio dashboard showing the horse scene, download controls, and processing timings](docs/horse-dashboard.jpg)

*SHARP Studio reconstructs this scene from a single photo. Dragging the view shifts the mountains relative to the horse.*

![Animated horse scene demonstrating the background shift in the 3D viewer](docs/horse-demo.gif)

## Quick start on Windows

Use Windows 10/11 with [`uv`](https://docs.astral.sh/uv/), [Node.js 22 or newer](https://nodejs.org/en/download), and Git. An NVIDIA GPU with CUDA support is detected automatically via `nvidia-smi` (installing PyTorch `cu128` wheels); otherwise the launcher falls back to CPU PyTorch. Review the [Apple research model terms](LICENSE_MODEL) before running, as the first launch downloads the Apple ML-SHARP checkpoint (`models/sharp_2572gikvuh.pt`, about **2.6 GB**).

```powershell
git clone https://github.com/kaichoulyc/monocular_gausian_splatting.git
cd monocular_gausian_splatting
.\run.bat
```

Or invoke PowerShell directly:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

On first run, the launcher installs Python 3.12 and dependencies into `.venv` via `uv`, downloads `models/sharp_2572gikvuh.pt`, builds the web UI (`web/index.html` and `web/ui/`), and starts the server. Subsequent runs reuse the cached environment and checkpoint, rebuilding the UI only when frontend sources change.

Open `http://127.0.0.1:8765/` in a WebGL 2 browser. Upload a JPEG, PNG, or WebP image, choose **Subject Focus** (layered foreground/background reconstruction with interactive Mask Preview editing) or **Full Scene**, click **Generate scene**, drag to explore depth, and use **Download preview (.splat)** or **Download PLY** to export.

On first layered run, `.\run.ps1` also downloads `models/big-lama.pt` (~196 MB) for background inpainting, while BiRefNet and MoGe-2 weights are cached by Hugging Face on demand.

### Windows launcher options

- Force CPU-only mode: `.\run.bat -Cpu`
- Prepare environment, checkpoint, and UI without starting the server: `.\run.bat -SetupOnly`
- Custom bind address and port: `.\run.bat -BindHost 0.0.0.0 -Port 8765`
- Supported environment variables: `SHARP_HOST`, `SHARP_PORT`, `SHARP_TORCH_DEVICE` (`auto`, `cuda`, `cpu`), and `SHARP_CHECKPOINT`.

## Quick start on RK3588

Use an ARM64 RK3588 board with a working RKNPU driver, Python 3.11 or 3.12 with venv support, and [Node.js 22 or newer](https://nodejs.org/en/download). The first run downloads about **1.47 GB** of model files from [Hugging Face](https://huggingface.co/HanzoHuang/sharp-studio-rk3588). Review the [Apple research model terms](LICENSE_MODEL) before running the script.

```bash
sudo apt update
sudo apt install -y ca-certificates curl git libgomp1 python3 python3-venv util-linux
```

```bash
git clone https://github.com/Hanzo-Huang/sharp-studio-rk3588.git
cd sharp-studio-rk3588
```

```bash
./run.sh
```

The script creates `.venv`, installs the Python dependencies, downloads any missing models, verifies the RKNN runtime from Rockchip, and builds the web UI before starting the server. Later runs reuse the downloaded files and rebuild the UI only when its sources change. If `python3` points to a different version, set `SHARP_PYTHON=python3.12` or `SHARP_PYTHON=python3.11` when launching.

Open `http://<board-ip>:8765/` in a WebGL 2 browser on the same trusted network. Upload a JPEG, PNG, or WebP, or select the built-in astronaut photo. Generate a scene, then drag to explore its depth. **Download preview (.splat)** saves the browser preview. **Download PLY** exports the full scene on demand.

## Build the models from source

Build on an **x86-64 Linux host** and copy the artifacts to the board, or build directly on an **ARM64 RK3588**. Both routes use the same Apple checkpoint and export commands.

### Export ONNX and pack the CPU weights

On the build machine, clone the repository and create a Python 3.11 or 3.12 environment for export.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
mkdir -p models
curl -fL --retry 2 -C - https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt -o models/sharp_2572gikvuh.pt.part
mv models/sharp_2572gikvuh.pt.part models/sharp_2572gikvuh.pt
```

```bash
python -m tools.export_onnx --resume
python -m tools.pack_runtime
```

### Option A · Compile on x86-64 Linux

Run the [RKNN compiler](#run-the-rknn-compiler) on the host. On the board, install the prerequisites and clone the repository from [Quick start](#quick-start-on-rk3588). Transfer the compiled models and CPU weights before running `./run.sh`. Replace `user@rk3588` with the board's SSH address and adjust the checkout path if needed.

```bash
board=user@rk3588
tar -cf - models/runtime.pt models/rknn |
  ssh "$board" 'tar -xf - -C ~/sharp-studio-rk3588'
```

On the board, run `./run.sh` from the checkout to use the transferred models.

### Option B · Compile directly on RK3588

Run the [RKNN compiler](#run-the-rknn-compiler) on the board. Then run `./run.sh` from the checkout to start the app with the models you built.

### Run the RKNN compiler

Build the compiler image on the machine where you will run it. The image installs and verifies the pinned Rockchip SDK for the host architecture and isolates its PyTorch version from the app. Compilation writes eight FP16 stages to `models/rknn/`.

```bash
docker build -t sharp-rknn-compiler - < Dockerfile.compiler
```

For x86-64 Linux, run as your user.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" sharp-rknn-compiler --resume
```

For RK3588, pass through the board's RKNPU device and use the container's default root user.

```bash
docker run --rm --device /dev/dri -v "$PWD:/work" sharp-rknn-compiler --resume
```

```bash
sudo chown -R "$(id -u):$(id -g)" models/rknn
```

## Project layout

| Directory | Contents |
| --- | --- |
| `sharp_studio/` | FastAPI server, SHARP inference, RKNN bindings, and scene export |
| `frontend/` | React dashboard source |
| `web/` | WebGL viewer, browser workflow, and sample photo |
| `tools/` | ONNX export, CPU weight packaging, and RKNN compilation |
| `third_party/ml-sharp/` | Pinned Apple ML-SHARP source and license notices |

## How it works

```mermaid
flowchart LR
    A[Photo upload] --> B[CPU: resize and tile]
    B --> C[NPU: patch and global image encoders]
    C --> D[CPU: depth fusion and Gaussian decoder]
    D --> E[Compact SPLAT preview]
    E --> F[WebGL 2 viewer]
    D --> G[Retained full Gaussian data]
    G -->|Download PLY| H[Metric conversion and SHARP PLY export]
```

SHARP uses a 1536 × 1536 model input. The RKNN port splits each 24-block transformer into four six-block stages. Three FP16 patch contexts share weights and process independent tiles in parallel, one per NPU core. The single global image uses all three cores. PyTorch on the CPU merges the features and decodes the Gaussians. The browser renders a budgeted preview of up to 1,000,000 splats (configurable via `SHARP_VIEW_SPLATS`). PLY export uses SHARP's upstream writer and retains the full predicted scene and camera metadata. The board only performs that export when requested, then reuses it for subsequent downloads while the job is retained.

## Performance and bottleneck

Measured on a Seeed reComputer RK3588 Dev Kit with a 1260 × 840 photo from the [SHARP gallery](https://apple-aiml-research.github.io/ml-sharp/). Prediction excludes initial model loading, preview packing, and download time.

| Configuration | Prediction |
| --- | ---: |
| Sequential FP16 encoder, original CPU layout | 153.2 s |
| Sequential FP16 encoder, channels-last CPU layout | 122.1 s |
| Parallel FP16 encoder, channels-last CPU layout | **102.8 s** |

The optimized run spent about **20 s on the NPU encoders** and **83 s on the CPU path**, with depth fusion (about 39 s) and Gaussian feature decoding (about 27 s) leading the CPU profile. Running the 35 patch tiles concurrently cut patch encoding from 37.8 to 18.9 s, with exactly matching feature tensors in that test. The faster CPU layout reduced CPU time from about 114 to 83 s.

A separate browser verification packed the 19.2 MB preview in **0.5 s** after inference. The first PLY click took **10.8 s**, including export and download of the 66.1 MB file containing 1,179,648 Gaussians. The preview was available before that click. An INT8 test on the first six-block stage reduced median latency from 305 ms to 221 ms, but held-out cosine similarity fell from 0.99988 to 0.47045. The supported configuration uses FP16.

## Credits and terms

This repository is forked from and adds Windows support to [Hanzo-Huang/sharp-studio-rk3588](https://github.com/Hanzo-Huang/sharp-studio-rk3588).

This independent research port uses Apple's [ML-SHARP](https://github.com/apple-aiml-research/ml-sharp) model. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. The RKNN artifacts you build are model derivatives for research use. Changes include partitioning the patch and image transformers and compiling their weights and operators to FP16 for RK3588. See [the model license](LICENSE_MODEL) for the terms.

The bundled ML-SHARP source is unchanged from [Apple’s pinned revision](https://github.com/apple-aiml-research/ml-sharp/tree/aed6527499ef91cba3b54c18d49a870f25947190). Its [software license](third_party/ml-sharp/LICENSE) and [third-party notices](third_party/ml-sharp/ACKNOWLEDGEMENTS) are included.

The dashboard uses [shadcn/ui](https://github.com/shadcn-ui/ui), whose [license notice](docs/LICENSE-shadcn.md) is included.
