# Standing Decisions

Verified against: `f842211` (`macos-apple-silicon-port`)

1. **Pure MoGe-2 + Self-Contained Gaussian Math (`Splat Studio`)**:
   - All Apple ML-SHARP checkpoints/sources (`third_party/ml-sharp/`), RK3588/RKNN NPU tooling (`tools/`, `rknn*.py`, `Dockerfile.compiler`, `run.sh`), and `push_bg_behind` ("move background to back") options were removed.
   - 3D Gaussian math (`Gaussians3D`, quaternion/covariance transforms, unprojection, binary `.ply` export) lives directly in `splat_studio/gaussians.py` under strict `mypy`.

2. **`uv` dependency management with mutually exclusive PyTorch extras**:
   - `pyproject.toml` defines `cu128` and `cpu` optional extras backed by explicit `pytorch-cu128` and `pytorch-cpu` indexes and marked conflicting under `[tool.uv]`.
   - `requires-python = ">=3.11,<3.13"` aligns with `torch==2.8.0` and `torchvision==0.23.0` wheel availability; `run.ps1` pins `--python 3.12`.

3. **Windows-specific runtime guards**:
   - `splat_studio/server.py` explicitly registers `.js`, `.mjs`, and `.css` MIME types so Windows registry defaults do not serve ES modules as `text/plain`.
   - `TemporaryDirectory` uses `ignore_cleanup_errors=True` to avoid Windows file-lock `PermissionError` on server shutdown and during temp video conversion cleanup.
   - `run.ps1` uses `$BindHost` instead of `$Host` to avoid colliding with PowerShell's read-only `$Host` automatic variable, and prefers `curl.exe` over `Invoke-WebRequest` for downloading `big-lama.pt`.

4. **Quality gate scoping**:
   - `ruff` (`line-length = 80`) and strict `mypy` are enforced across `splat_studio/`, `tests/`, and `tools/export_desktop_onnx.py` (with `tools/gs_refine` excluded from root checks and linted/tested in its own Python 3.10 subproject, and only `splat_studio.server` route wrappers ignored for untyped FastAPI handlers).

5. **3D viewer zoom, pan, and video export**:
   - Uses cursor-anchored lens zoom (`0.5x`–`4.0x`) + 2D screen-space pan (right-drag, middle-drag, `Shift`+left-drag, two-finger pinch/pan) alongside bounded `9°` tilt parallax backed by tilt-matched border outpainting.
   - Video export guarantees H.264 `.mp4` across browsers using WebCodecs + `mp4-muxer`, native `MediaRecorder` MP4, or server-side `ffmpeg` conversion (`/api/video/mp4`).

6. **Documentation sync enforcement**:
   - `AGENTS.md` requires updating `docs/kb/` (and `README.md` when user-facing) in the same commit as code/test changes, enforced automatically by `.agents/hooks.json` + `.agents/scripts/check_docs_sync.py` (covering `splat_studio/`, `web/`, `frontend/`, `tests/`, `desktop/`, and `tools/`, with `DOCS_SYNC_SKIP=1` for purely internal refactors).

7. **Layered & Full-Scene MoGe-2 Architecture**:
   - **Subject Focus** (`mode="layered"`) pauses at `awaiting_mask` after BiRefNet matting, then runs sequential LaMa inpainting/outpainting, two-pass MoGe-2 geometry + inverse-depth alignment (`bg_align.py`), in-hole occlusion protection (`push_in_hole_bg_behind_fg`), native-budget FG lifting, and `.splat` / `.pt` packing with explicit CUDA cache clears between stages.
   - **Full Scene** (`mode="full"`) runs single-pass MoGe-2 with optional tilt-aware LaMa border outpainting via `LayeredRunner.reconstruct_full`.

8. **Standalone Rust Windows Desktop Architecture (`desktop/`)**:
   - Native desktop app (`eframe`/`egui` + `wgpu` + `ort` + Windows Media Foundation) runs with zero end-user prerequisites (no Python, Node.js, CUDA toolkit, VC++ Build Tools, or `ffmpeg`) and keeps the Python `splat_studio/` implementation intact as the numerical/visual parity oracle.
   - **Static ORT + DirectML Staging**: `ort = 2.0.0-rc.15` statically links `onnxruntime.lib`, so release builds produce `splat-studio.exe` + `DirectML.dll` (without `onnxruntime.dll`). `build_installer.ps1` and `splat-studio.nsi` stage `splat-studio.exe`, `DirectML.dll`, `manifest.json`, and `onnxruntime.dll` only if present.
   - **Per-User NSIS Packaging**: `splat-studio.nsi` uses `RequestExecutionLevel user`, `SetCompressor /SOLID lzma`, installs to `$LOCALAPPDATA\Programs\SplatStudio`, and offers an opt-in uninstaller checkbox to delete `$LOCALAPPDATA\SplatStudio\models\`.
   - **Public Hugging Face Model Hosting**: ONNX weights (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`) are hosted in the public, ungated Hugging Face repository `Kaichoulyc/splat-studio-onnx` (repo card `CC-BY-NC-SA-4.0` preserving per-model MIT / Apache-2.0 / CC BY-NC-SA 4.0 licenses, BibTeX citations, and MoGe-2 dataset/Waymo notices). Tracked `desktop/installer/manifest.json` contains direct `resolve/main/<filename>?download=true` URLs (with `mirror_urls` fallback, `%LOCALAPPDATA%\SplatStudio\config.json` overrides, and local folder import); all Google Drive download/interstitial logic was removed.
   - **Sequential ONNX Execution & Fallbacks**: `splat-infer` loads and drops one ONNX session per stage, scopes `ort` execution providers by target OS (`DirectMl` on Windows, `CoreMl` on macOS with `ComputeUnits::All`, `ModelFormat::MLProgram`, and `<data_dir>/coreml-cache`, returning `InferError::Runtime` for wrong-OS GPU backends), validates raw BiRefNet, LaMa, and MoGe-2 float outputs for finiteness (`InferError::InvalidOutput`), supports manual **CPU Only** selection (`ComputeDevice::Cpu` -> `ExecutionDevice::CpuForced`, persisted in `config.json` while preserving per-model overrides) and per-model `ModelEpPolicy::{GpuWithCpuFallback, ForceCpu}` (`with_model_policy` / `LamaEpPolicy` alias) so individual models can stay on CPU without marking unrelated stages as fallback, transparently falls back to CPU EP when `Auto` GPU EP (`DirectMl` or `CoreMl`) fails or produces non-finite outputs (dropping any GPU session first), and supports full-resolution (`<= 1536px` multiple-of-8) LaMa CPU EP fallback without downscaling or tiling.
   - **Downloader Validation & Blocking Timeout**: `splat-models` rejects non-single-component filenames (including Windows drive-relative paths like `C:foo.onnx`) in `Manifest::validate()`, and configures `reqwest::blocking::ClientBuilder::timeout(Duration::from_secs(30))` (per-operation connect/send/chunk read timeout without capping total multi-GB streaming time, avoiding `reqwest::ClientBuilder::read_timeout` which panics outside a Tokio reactor during `blocking::Response::read`).
   - **Platform-Native H.264 MP4 (`splat-video`)**: `splat-video` clamps exported video dimensions to even pixels `<= 1280px`, writes via `<stem>.tmp.mp4` (`temp_mp4_path`, required by `AVAssetWriter` extension inference) under `TempFileGuard` before atomic rename, and selects the encoder by target OS: Windows Media Foundation (`IMFSinkWriter`, returning `VideoError::MediaFeaturePackMissing` on Windows N installations lacking H.264 codecs without interrupting `.splat`/`.ply` export) on Windows, and a native ARC Objective-C `AVAssetWriter` + `AVAssetWriterInputPixelBufferAdaptor` (`AVVideoCodecTypeH264` / VideoToolbox, row-by-row `CVPixelBufferGetBytesPerRow` BGRA copy, `[writer cancelWriting]` on unfinalized drop) compiled with `build.rs` (`CARGO_CFG_TARGET_OS == "macos"`) + `cc` on macOS.
   - **macOS `.app` & `.dmg` Packaging (`desktop/installer/build_dmg.sh`)**: Packages `Splat Studio.app` (`Contents/Info.plist` for `com.splatstudio.desktop` / `LSMinimumSystemVersion = 13.0`, `Contents/MacOS/splat-studio`, `Contents/Resources/manifest.json`, and optional `Contents/Frameworks/libonnxruntime*.dylib` only when ORT is not statically linked) with ad-hoc signing (`codesign --force --deep --sign -` + `--verify --deep --strict`, skippable via `--skip-sign`) and an `Applications -> /Applications` symlink inside a `UDZO`-compressed `SplatStudio-<version>-arm64.dmg` (gitignored), enforcing a strict `< 50 MB` (`52428800` bytes) size gate.

9. **Isolated Python 3.10 Subproject for `gs-refine` (`tools/gs_refine/`)**:
   - Kept 100% isolated from root `pyproject.toml` / `uv.lock` / `splat_studio/` so `gsplat==1.5.3` (`pt24cu124` prebuilt `cp310-win_amd64` wheel on PyTorch `2.4.1+cu124`), `diffusers==0.25.1` + `peft`, and `setuptools>=68` (imported by `gsplat.cuda._backend`) run on Windows with zero local CUDA/MSVC compilation.
   - Uses pure-PyTorch 11x11 Gaussian SSIM (`gs_refine/losses.py`) instead of native `fused-ssim`, and self-hosts `nvidia/difix_ref` (`gs_refine/difix.py`) directly from HF components (`AutoencoderKL` with sliced VAE skip acts + `UNet2DConditionModel`) since `pipeline_difix.py` is not shipped on Hugging Face.
   - Runs end-to-end in metric OpenCV camera space (`+X` right, `+Y` down, `+Z` forward), unloads heavy models with `gc.collect()` + `torch.cuda.empty_cache()` between stages to fit comfortably inside 16 GB VRAM, anchors the unperturbed source photo in RGB and metric depth, and auto-defaults `--sh-degree 0` when `--no-difix` is passed without an explicit `--sh-degree`.
