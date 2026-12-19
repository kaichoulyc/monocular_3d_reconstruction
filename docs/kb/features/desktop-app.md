# Standalone Native Rust Desktop App (`desktop/`)

Verified against: `b06eb85`

## Purpose

The native Rust desktop app packages Splat Studio's **Subject Focus** and **Full Scene** workflows into a standalone binary with **zero end-user prerequisites** — no Python, Node.js, CUDA toolkit, Visual C++ Build Tools, Xcode Command Line Tools, or `ffmpeg`. On first launch, it downloads or imports three FP32 ONNX models (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`) and runs completely locally.

## Workspace Architecture (`desktop/Cargo.toml`)

| Crate | Responsibility |
| --- | --- |
| `splat-core` | Pure-Rust EXIF-aware image loader (`JPEG`, `PNG`, `WebP`, `BMP`, `GIF`, `TIFF`, `ICO`, `TGA`, `QOI`, `PNM` cross-platform + macOS `ImageIO`/`CoreGraphics` ARC bridge `macos_image.m` for `HEIC`, `HEIF`, `AVIF`, `JP2`, and CMYK/unusual `JPEG`), shared `validate_image_header`, mask post-processing, tilt padding, MoGe-2 pre/post-processing, damped Poisson `1/Z` alignment, SVD lifting, `.splat` budget packer, and binary metric `.ply` export. |
| `splat-models` | Loads/saves tracked `manifest.json` and user `config.json` (`ComputeDevice::Auto \| Cpu`), validates single-component filenames (blocking path traversal / drive-relative names), performs resumable HTTPS `.part` downloads (`Range` resume, `mirror_urls` fallback, HTML rejection, 30s per-operation socket timeout, SHA-256 verification), and supports local ONNX folder import. |
| `splat-infer` | Sequential `ort` (`2.0.0-rc.15`, static ORT + `directml` on Windows, `coreml` on macOS) execution loading and dropping one ONNX session per stage. Includes explicit `AutoDevicePolicy::PreferCPU`, per-model `ModelEpPolicy::{GpuWithCpuFallback, ForceCpu}`, raw float finiteness guards (`InferError::InvalidOutput`), automatic GPU→CPU fallback, and in-flight cancellation via `LoadCanceler::cancel()` + `RunOptions::terminate()`. |
| `splat-render` | `wgpu` 3D Gaussian splat renderer (`+0.1` EWA low-pass, `2.8σ` quads, premultiplied alpha, Metal/DX12/Vulkan/WARP), clamped tilt/zoom/pan camera math, and offscreen RGBA readback. |
| `splat-video` | Even `<= 1280px` sizing, `loop_orbit_angles`, atomic `<stem>.tmp.mp4` lifecycle (`TempFileGuard`), Windows **Media Foundation** (`IMFSinkWriter`) H.264 encoder, and macOS **AVFoundation / VideoToolbox** (`AVAssetWriter` + `AVAssetWriterInputPixelBufferAdaptor`, `kCVPixelFormatType_32BGRA` row-stride copy) Objective-C encoder. |
| `splat-app` | Native `eframe`/`egui` + `egui-wgpu` studio with background worker thread, bounded `WorkerHandle::shutdown_with_timeout(500ms)`, **Compute Device** toggle (`Auto (GPU → CPU)` / `CPU Only`), native 2D mask editor (`2048px` proxy + native-res mask export + 20-step `Ctrl/Cmd+Z` undo), 3D viewport, embedded `example.webp`, `rfd` photo picker, drag-and-drop, and atomic `.splat`/`.ply`/`.mp4` export. |

## ONNX Export & Hosting (`tools/export_desktop_onnx.py`)

- Exports single-file FP32 opset-17 artifacts hosted publicly at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx) (anonymous HTTPS `resolve/main/<file>?download=true` URLs in `desktop/installer/manifest.json`):
  - **`birefnet.onnx`** (`ZhengPeng7/BiRefNet`, `1024×1024`): 20 `DeformableConv2d` modules rewritten via `F.grid_sample` + `MatMul`.
  - **`lama.onnx`** (`models/big-lama.pt`, dynamic multiple-of-8 spatial dims): `FourierUnit` 2D `rfft2`/`irfft2` decomposed into dynamic 1D DFT/IDFT `MatMul` tables.
  - **`moge2.onnx`** (`microsoft/moge-2-vitl-normal`, `onnx_compatible_mode=True`).
- Verifies numerical parity against an explicitly pinned PyTorch oracle (`ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)`) and generates golden fixtures under `desktop/crates/splat-core/tests/fixtures/`.

## Platform Execution Policies

- **Windows x64 (`splat-studio.exe`):** Defaults to `DirectMl` (`GpuWithCpuFallback`) with `wgpu` DX12/Vulkan/WARP and Media Foundation H.264. Per-user NSIS installer (`desktop/installer/build_installer.ps1`, `RequestExecutionLevel user`, `< 35 MB`) installs to `%LOCALAPPDATA%\Programs\SplatStudio\`; models/config live in `%LOCALAPPDATA%\SplatStudio\`.
- **macOS Apple Silicon (`Splat Studio.app`, `arm64`, macOS 13.0+):** Empirically, CoreML stalled BiRefNet (`>60s`), ran LaMa `5.2–8.5×` slower than CPU, and hit a `SIGABRT` in `MPSGraphExecutable.mm` on MoGe-2. Therefore `default_platform_policies()` uses `ModelEpPolicy::ForceCpu` (**Apple Silicon CPU MLAS/NEON**) across all three models (`CpuDefault`, `"CPU (Apple Silicon)"` badge), while `wgpu` renders on **Metal** and H.264 encodes via **AVFoundation/VideoToolbox**. `desktop/installer/build_dmg.sh` builds `SplatStudio-<version>-arm64.dmg` (`UDZO`, ad-hoc signed, `< 50 MB`); models/config live in `~/Library/Application Support/SplatStudio/`.

## Key Invariants & Edge Cases

- `ort 2.0.0-rc.15` defaults `SessionBuilder` to `AutoDevicePolicy::MaxEfficiency`, which silently registers an unconfigured CoreML EP on macOS unless overridden with `AutoDevicePolicy::PreferCPU`.
- `SplatStudioApp::on_exit` invokes `worker.request_shutdown()`, and `WorkerHandle::drop` waits at most `500ms` before detaching so blocked native ORT calls never freeze app quit.
- `reqwest::blocking::ClientBuilder::timeout(30s)` bounds per-operation socket stalls without capping total multi-GB streaming downloads.
- `splat-app` uses `public.image` plus lowercase/uppercase extensions on macOS so uppercase `.JPG` and `.HEIC` files remain selectable in `rfd`.

## Controls & Packaging Commands

- **Windows installer:** `powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1`
- **macOS `.dmg`:** `./desktop/installer/build_dmg.sh`
- **Quality gates:** `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`.
- For full distribution, Gatekeeper/SmartScreen notes, and clean-profile checklists, see [docs/desktop-build-and-ship.md](../../desktop-build-and-ship.md).

## Fallbacks & Failure Modes

- Non-finite raw ONNX outputs or GPU EP errors automatically drop the GPU session and retry on CPU EP.
- On Windows N installations missing H.264 codecs, `splat-video` returns `VideoError::MediaFeaturePackMissing` without interrupting `.splat` / `.ply` export.
- Model download interruptions resume cleanly via `.part` HTTP `Range` requests, with local folder import as an offline alternative.
