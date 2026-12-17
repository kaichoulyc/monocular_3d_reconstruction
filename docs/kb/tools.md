# Tools & Architecture

Verified against: `ca386d6` (`macos-apple-silicon-port`)

## Windows Launcher (`run.ps1`, `run.bat`)

- **Entrypoint**: `run.ps1` (PowerShell 5.1+ and 7+ compatible); `run.bat` delegates to `powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*`.
- **Prerequisites**: `uv`, `node` (>= 22), and `npm`.
- **Flags**:
  - `-Cpu`: Force CPU PyTorch (`cpu` extra) instead of CUDA.
  - `-SetupOnly`: Sync Python environment, download LaMa weights, and build frontend without starting `uvicorn`.
  - `-BindHost <addr>`: Override bind host (default `127.0.0.1`, or `SPLAT_HOST`).
  - `-Port <int>`: Override bind port (default `8765`, or `SPLAT_PORT`).
- **Device selection**: Selects `cu128` when `nvidia-smi` succeeds and `-Cpu` / `SPLAT_TORCH_DEVICE=cpu` are not set; otherwise selects `cpu`.
- **Environment sync**: Runs `uv sync --python 3.12 --extra <cu128|cpu>`.
- **Checkpoint download**: Downloads `https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt` to `models/big-lama.pt` via `curl.exe -fL --retry 2 -C -` (with `Invoke-WebRequest` fallback) if missing or empty. BiRefNet and MoGe-2 weights cache on demand via Hugging Face.
- **Frontend build cache**: Computes a SHA-256 digest over `frontend/package.json`, `frontend/package-lock.json`, `frontend/index.html`, `frontend/vite.config.js`, `frontend/src/**/*`, and `web/*.js`, stored in `.cache/splat-studio/frontend.sha256`. Rebuilds with `npm --prefix frontend ci --no-audit --no-fund` and `npm --prefix frontend run build`, copying `frontend/dist/ui/*` to `web/ui/` and `frontend/dist/index.html` to `web/index.html`.
- **Server launch**: Runs `uv run --no-sync python -m uvicorn splat_studio.server:app`.

## Backend Server (`splat_studio/server.py`)

- **Backend Server (`splat_studio/server.py`)**: FastAPI + Uvicorn with single-worker `ThreadPoolExecutor` (`max_workers=1`) and `tempfile.TemporaryDirectory(prefix="splat-studio-", ignore_cleanup_errors=True)`.
- **MIME registration**: Registers `.js` and `.mjs` as `application/javascript` and `.css` as `text/css` at import time to prevent Windows registry `text/plain` mismatches.
- **Endpoints**:
  - `GET /api/status`: Returns `ready`, `backend` (`"torch"`), `device` (`cuda` | `mps` | `cpu`), `detail`, `example`, and `max_bytes`.
  - `POST /api/jobs`: Accepts JPEG/PNG/WebP upload up to `MAX_UPLOAD` (20 MB) with optional `?mode=layered|full` and queues Phase 1 segmentation (`layered`) or `reconstruct_full` inference (`full`) (`202 Accepted`).
  - `GET /api/jobs/{identifier}`: Returns job `phase` (`queued`, `segmenting`, `awaiting_mask`, `preparing`, `inpainting`, `predicting`, `predicting_bg`, `predicting_fg`, `merging`, `packing`, `ready`, `error`), `progress`, `workflow` stage timings, `mask_url` / `mask_meta` when paused, and `scene` metadata when ready.
  - `GET /api/jobs/{identifier}/mask`: Streams the 8-bit grayscale subject mask PNG (`Cache-Control: private, no-store`).
  - `POST /api/jobs/{identifier}/reconstruct`: Resumes a paused `awaiting_mask` job into Phase 2 `layered` (accepting multipart edited `mask`, `edge_grow`, `edge_feather`, `inpaint_bg` or JSON) or switches to `full` mode (`202 Accepted`).
  - `DELETE /api/jobs/{identifier}`: Cancels or removes a paused (`awaiting_mask`) or finished (`ready`/`error`) job and deletes its temporary files.
  - `GET /api/jobs/{identifier}/scene`: Streams the 32-byte-per-splat `.splat` preview file.
  - `POST /api/jobs/{identifier}/scene.ply`: Generates the full metric `.ply` scene from retained `.pt` Gaussians on demand.
  - `GET /api/jobs/{identifier}/scene.ply`: Downloads the generated `.ply` file.
  - `POST /api/video/mp4`: Server-side `ffmpeg` fallback transcoding uploaded WebM recordings (`<= 64 MB`) into faststart H.264 `video/mp4` (`splat_studio/layered/video.py`).
- **Limits**: `MAX_UPLOAD = 20 * 1024 * 1024`, `MAX_ACTIVE = 3`, `MAX_PAUSED = 8`, `MAX_FINISHED = 8`, `TTL = 3600` seconds, `PAUSED_TTL = 1800` seconds.
- **Environment variables**: `SPLAT_TORCH_DEVICE` (`auto` | `cuda` | `cpu` | `mps`), `SPLAT_VIEW_SPLATS` (default `1000000`), `SPLAT_CPU_THREADS`, `SPLAT_HOST`, `SPLAT_PORT`.

## Core Gaussian Math & Scene Export (`splat_studio/gaussians.py`, `splat_studio/model.py`)

- `Gaussians3D`, `rotation_matrices_from_quaternions`, `quaternions_from_rotation_matrices`, `compose_covariance_matrices`, `decompose_covariance_matrices`, `apply_transform`, `get_unprojection_matrix`, `unproject_gaussians`, `linear_to_srgb`, `rgb_to_sh0`, and `save_ply` provide self-contained 3DGS transforms and finite-logit binary `.ply` export.
- `read_image(path)`: Validates JPEG/PNG/WebP under 32 MP, extracts EXIF focal length (tags `41989` / `37386`, fallback 30 mm), applies EXIF transpose, returns `(rgb_array, focal_px)`.
- `device_for()`: Respects `SPLAT_TORCH_DEVICE`; otherwise picks `cuda`, `mps`, or `cpu`.
- `pack_scene(...)`: Filters finite positive-depth/positive-scale splats with `opacity >= 1/255`, selects top `limit` by opacity, sorts back-to-front by squared distance, and writes 32 bytes per splat (`xyz` f32, `scales` f32, `rgba` u8, `quaternion` u8).
- `retain_gaussians(...)` / `export_retained_ply(...)`: Saves raw `Gaussians3D` tensors to `.pt` and unprojects to metric `.ply` via `splat_studio.gaussians.unproject_gaussians` and `save_ply` on demand.

## Layered & Full-Scene Pipeline (`splat_studio/layered/`)

- **Matting (`matting.py`)**: `SubjectMattingModel` runs BiRefNet (`ZhengPeng7/BiRefNet`, requiring `kornia`) on GPU/CPU to produce an 8-bit grayscale subject alpha mask (`compute_coverage`, `is_no_subject`), plus `MaskSettings` (`edge_grow`, `edge_feather`, `inpaint_bg`), `postprocess_mask`, and `dilate_inpaint_mask`.
- **Inpainting (`inpaint.py`)**: `BackgroundInpainter` runs LaMa TorchScript (`models/big-lama.pt`) to fill occluded subject holes and outpaint symmetric borders (`compute_tilt_border_pad`, `pad_for_outpaint`) matched to the viewer's maximum `9°` tilt angle.
- **Foreground & Lifting (`foreground.py`)**: `ForegroundGeometryModel` runs MoGe-2 (`microsoft/moge-2-vitl-normal`) for metric depth + surface normals, `clean_foreground_edge_depth` snaps flying silhouette rim pixels to reliable solid interior depth, `decontaminate_edge_colors` reduces edge bleed with alpha-weighted blending, and `lift_foreground_gaussians` creates pixel-aligned, SVD-oriented `Gaussians3D` in NDC space (supporting `ndc_size` for extended outpainted grids, `max_grazing_stretch` tangential stretching, `opacity_overlap` compensation, and uniform pinhole `_pinhole_points_from_depth` + `INTER_AREA` normal downsampling).
- **Alignment, Merge & Orchestration (`bg_align.py`, `merge.py`, `pipeline.py`)**: `LayeredRunner.reconstruct` runs BiRefNet/LaMa/two-pass MoGe-2 with `align_moge_background` (damped Poisson `1/Z` hole stitching + damped edge-slope border extrapolation + recomputed normals), `push_in_hole_bg_behind_fg` keeping reconstructed hole splats behind the subject while preserving real outside background depth, `_DEFAULT_FG_CONFIG` (`max_long_edge=4096`, `radius_factor=1.25`, `alpha_threshold=0.08`, `max_grazing_stretch=3.0`, `opacity_overlap=2.5`) + `_budget_fg_config` native-resolution scaling, `max_grazing_stretch=12.0` on MoGe-2 BG, `_resolve_fg_budget` reassigning unused BG splat slots to FG, and `pack_budgeted_scene` drawing BG before FG on distance ties. `LayeredRunner.reconstruct_full` runs single-pass MoGe-2 with tilt-aware LaMa border outpainting + alignment and packs to `limit`.

## Web UI (`frontend/`, `web/`)

- **Dashboard**: `frontend/src/main.jsx` (React 19 + Tailwind CSS v4 + shadcn/ui + Vite 6) with `Subject Focus` / `Full Scene` mode toggle, Mask Preview toolbar (`Inpaint` / `No inpaint`, `Overlay`/`Cutout`, `Add`/`Erase`, `Edge grow`, `Edge softness`, `Undo`, `Reset`), `.splat`/`.ply` downloads, and `Download loop video` export.
- **Controller**: `web/app.js` manages uploads, two-phase job polling (`awaiting_mask` pause/resume), per-photo paused mask state, `.splat`/`.ply`/MP4 export, hides `<img id="photo">` in 3D view, and displays `PyTorch (CUDA)` / `PyTorch (CPU)`.
- **Looping Video Export**: `web/video_export.js` (`recordLoopVideo`, `pickWebCodecsConfig`, `pickVideoMimeType`, `exportVideoSize`, `loopOrbitAngles`, `transcodeToMp4`) exports a seamless 4-second 3D elliptical orbit strictly as H.264 MP4 via WebCodecs + `mp4-muxer`, native `MediaRecorder` MP4, or `/api/video/mp4`.
- **Mask Editor**: `web/mask_editor.js` (`MaskEditor`) provides 2D canvas editing with live grow/feather preview and `exportMaskBlob()`.
- **Workflow**: `web/workflow.js` configures `layeredStages` and `fullStages` cleanly without NPU/RKNN steps.
- **Viewer**: `web/viewer.js` renders WebGL 2 `.splat` scenes with `+ 0.1` EWA filter, DPR cap `2`, `9°` max tilt (`MAX_TILT = Math.PI / 20`, `TILT_COVERAGE = 0.2`), zoom (`0.5x`–`4.0x`), pan, and video export hooks.

## Python Quality Tooling & Automation (`pyproject.toml`, `Makefile`, `tests/`, `.agents/`)

- **Package & environment**: `pyproject.toml` configures `splat-studio` with `uv` (`>=3.11,<3.13`), `cu128` and `cpu` extras, and `dev` group (`ruff`, `mypy`, `pytest`, `httpx`).
- **Quality gates**: `Makefile` defines `fmt`, `fmt-check`, `lint`, `mypy`, `typecheck`, `test`, `test-e2e`, `quality`, and `ci` targeting `tests`, `splat_studio`, and `tools/export_desktop_onnx.py` (`tools/gs_refine` is excluded from root checks and verified in its own subproject).
- **Tests**:
  - `tests/test_windows_compat.py`, `tests/test_layered_*.py`, `tests/test_video_mp4.py`, `tests/test_docs_sync_hook.py`, `tests/test_export_desktop_onnx.py` (`pytest -v`; `SPLAT_RUN_E2E=1` for `test_layered_e2e.py`).
  - `tests/viewer_zoom.test.mjs`, `tests/mask_editor.test.mjs`, `tests/video_export.test.mjs` (`node --test`).
- **Doc-sync hook**: `.agents/hooks.json` + `.agents/scripts/check_docs_sync.py` enforce `docs/kb/` or `README.md` updates alongside changes in `splat_studio/`, `web/`, `frontend/`, `tests/`, `desktop/`, `tools/`, or root launcher/config files.

## Standalone Rust Desktop App (`desktop/`, `tools/export_desktop_onnx.py`)

- **ONNX Exporter (`tools/export_desktop_onnx.py`)**: Developer-only script exporting `birefnet.onnx` (`ZhengPeng7/BiRefNet`), `lama.onnx` (`big-lama.pt` with DFT `MatMul` decomposition), and `moge2.onnx` (`microsoft/moge-2-vitl-normal`, `onnx_compatible_mode=True`) to `models/onnx/`, running DirectML/CPU parity verification against PyTorch, writing golden fixtures under `desktop/crates/splat-core/tests/fixtures/`, and generating `desktop/installer/manifest.json` pointing to `Kaichoulyc/splat-studio-onnx` (configurable via `--hf-repo`).
- **Workspace (`desktop/Cargo.toml`)**:
  - `splat-core`: Pure-Rust EXIF-aware image loading (`<10 mm` focal `8.4x` fallback), mask post-processing & tilt padding, MoGe-2 pre/post-processing, damped Poisson `1/Z` background depth alignment, SVD Gaussian lifting, `.splat` budget packer, and binary metric `.ply` writer.
  - `splat-models`: `manifest.json` + `%LOCALAPPDATA%\SplatStudio\config.json` (Windows) / `~/Library/Application Support/SplatStudio/config.json` (macOS) loader/saver (`ComputeDevice::Auto` / `ComputeDevice::Cpu`, single-component filename validation blocking drive-relative/path-traversal entries), resumable HTTPS `.part` downloader (`download.rs`) supporting HTTP `Range` resume and fallback `mirror_urls` with HTML response rejection, 30s per-operation socket timeout, SHA-256 verification, and local ONNX folder import.
  - `splat-infer`: Sequential `ort` (`2.0.0-rc.15`, target-scoped `ndarray` everywhere, `directml` on Windows, `coreml` on macOS) inference engine with `ExecutionDevice::{DirectMl, CoreMl, CpuForced, CpuFallback}`, `EpBackend::{DirectMl, CoreMl, Cpu}` (`platform_gpu()` / `is_gpu()` helpers), CoreML EP configuration (`ComputeUnits::All`, `ModelFormat::MLProgram`, and `OrtSessionRunner::with_coreml_cache_dir(<data_dir>/coreml-cache)` on macOS), per-model `ModelEpPolicy::{GpuWithCpuFallback, ForceCpu}` (`LamaEpPolicy` alias, `InferenceEngine::with_model_policy`), generalized GPU-to-CPU fallback (including non-finite raw tensor output guards across BiRefNet, LaMa, and MoGe-2), `LaMa` full-res EP routing, stage progress/timings (`prepare`, `predict`, `inpaint`, `pack` for full scene), and cancellation.
  - `splat-render`: `wgpu` 3D Gaussian splat renderer (`+0.1` EWA low-pass, 2.8σ quads, premultiplied alpha, Metal/DX12/Vulkan/WARP), clamped tilt/zoom/pan camera math, and offscreen RGBA readback.
  - `splat-video`: Elliptical orbit angle generator (`loop_orbit_angles`), even `<= 1280px` clamping (`export_video_size`), shared atomic `<stem>.tmp.mp4` temp-file lifecycle (`temp_mp4_path`, `TempFileGuard`, `encode_rgba_frames_to_mp4`, `export_loop_mp4`), and platform-split H.264 `.mp4` encoders: Windows Media Foundation (`IMFSinkWriter` in `mf_writer.rs`, `VideoError::MediaFeaturePackMissing` on codec absence, Windows-only `map_mf_hresult` export) and macOS AVFoundation/VideoToolbox (`AVAssetWriter` + `AVAssetWriterInputPixelBufferAdaptor` with `kCVPixelFormatType_32BGRA` row-stride copies in `avf_writer.m` / `avf_writer.rs`, compiled via `build.rs` + `cc` with `-fobjc-arc` when `CARGO_CFG_TARGET_OS == "macos"`).
  - `splat-app` (`splat-studio` / `splat-studio.exe`): Native `eframe`/`egui` + `egui-wgpu` desktop studio preferring `wgpu::Backend::Metal` / `Dx12` adapters, resolving `manifest.json` next to the executable or from macOS `.app` `Contents/Resources/manifest.json` (`resolve_manifest_dir_from_exe`), storing user data/models in `%LOCALAPPDATA%\SplatStudio\` (Windows) or `~/Library/Application Support/SplatStudio/` (macOS), and rendering platform-aware GPU/CPU badges (`device_badge_copy`: `GPU: CoreML` / `GPU: DirectML`, `CPU only (manual)`, and `CPU fallback — CoreML/DirectML unavailable`), alongside background worker thread (`PreviewFailed` isolated error banner, `Check / Retry Download` config reload, **Compute Device** `Auto (GPU → CPU)` / `CPU Only` toggle persisted to `config.json`), 2D Mask Editor (2048px proxy preview + native-res mask export, idle-guarded `Ctrl+Z` / `Cmd+Z` 20-step undo), 3D viewport, embedded `example.webp`, drag-and-drop, and atomic `.splat`/`.ply`/`.mp4` export.
- **NSIS Per-User Installer (`desktop/installer/splat-studio.nsi`, `desktop/installer/build_installer.ps1`)**:
  - `build_installer.ps1` builds `cargo build --release -p splat-app`, copies `splat-studio.exe`, `DirectML.dll` (and `onnxruntime.dll` if present), and tracked `desktop/installer/manifest.json` (or `-ManifestPath` override), compiles `SplatStudio-Setup-<version>-x64.exe` with `SetCompressor /SOLID lzma`, and enforces `< 35 MB`.
  - Installs per-user (`RequestExecutionLevel user`) to `%LOCALAPPDATA%\Programs\SplatStudio\`, adds Start Menu + Desktop shortcuts and HKCU uninstall keys, and provides an uninstaller checkbox to optionally remove `%LOCALAPPDATA%\SplatStudio\models\`.

## Standalone Full-SH 3DGS CLI (`tools/gs_refine/`)

- **Isolated Environment (`tools/gs_refine/pyproject.toml`, `tools/gs_refine/uv.lock`)**: Standalone `uv` subproject pinned to `requires-python = ">=3.10,<3.11"`, `torch==2.4.1` + `torchvision==0.19.1` (`pytorch-cu124`), `gsplat==1.5.3` (`https://docs.gsplat.studio/whl/pt24cu124` prebuilt `cp310-win_amd64` wheel), `diffusers==0.25.1` + `peft`, `moge` (`07444410f1e33f402353b99d6ccd26bd31e469e8`), `setuptools>=68`, `plyfile`, `opencv-python-headless`, `scipy`, `kornia`, `timm==1.0.20`, plus `ruff`, strict `mypy`, and `pytest`.
- **Entrypoints**: `gs-refine` (`tools/gs_refine/gs_refine/cli.py:main`) and `python -m gs_refine` (`tools/gs_refine/gs_refine/__main__.py`), requiring CUDA (`torch.cuda.is_available()`).
- **5-Stage Sequential Pipeline** (unloading heavy models + `gc.collect()` + `torch.cuda.empty_cache()` between stages, operating in metric OpenCV camera space):
  1. **Stage 1 (`image_io.py`, `geom.py`)**: EXIF-transposed RGB load, focal estimation / `--focal-mm` override, 8px-aligned resize to `--max-edge` (default `1024`), `MogeGeometryModel` (`microsoft/moge-2-vitl-normal`) metric 3D points & normals, default `LamaOutpainter` (`models/big-lama.pt`, fallback to bounded-frustum `pad=0` if missing) border outpainting + damped `1/Z` edge extrapolation, and optional `--layered` BiRefNet + Poisson `1/Z` hole stitching preserving occluded behind-subject geometry (`extra_points`, `extra_normals`, `extra_rgb`) and LaMa RGB on dilated halo pixels.
  2. **Stage 2 (`init.py`)**: Metric OpenCV Gaussian warm-start (`means`, `quats`, `log_scales`, `opacity_logits`, `sh0`, `shN`) lifting primary and `--layered` occluded background points capped at `--init-splats` (default `min(300_000, --max-splats)`, rejecting `--init-splats > --max-splats`).
  3. **Stage 3 (`optimize.py`, `losses.py`)**: `gsplat` Mip-Splatting anti-aliased (`rasterize_mode="antialiased"`, `render_mode="RGB+ED"`) degree-0 warm fit (`--warm-steps`, default `500`) with pure-PyTorch 11x11 Gaussian SSIM + L1 photometric loss, Huber metric depth anchor (`beta=0.05`), and scale/anisotropy regularization.
  4. **Stage 4 (`cameras.py`, `difix.py`, `seeding.py`, `optimize.py`)** *(skipped with `--no-difix`, which defaults `--sh-degree 0` unless explicitly set)*: Progressive orbit rounds (`--rounds 2`, `--views-per-round 12`, `--max-tilt 20.0`), self-contained `DifixRefiner` (`nvidia/difix_ref`, single-step `t=199`, `ref_image = source_rgb`), inter-round `seed_hole_gaussians` (`alpha < 0.5` hole detection + Huber inverse-depth alignment on `alpha >= 0.85` pixels within `--max-splats` `600_000`), and progressive full-SH distillation (`--round-steps 800`, `--sh-degree 3`) keeping the unperturbed source photo anchored.
  5. **Stage 5 (`export.py`, `optimize.py`)**: Corrupt/low-opacity splat filtering, atomic binary full-SH `.ply` export (`f_dc_0..2` + channel-major `f_rest_0..44`), and optional `--preview-dir` diagnostics: streams `iter_novel_renders` (`--turntable-frames 120`, `--turntable-fps 30`, `--preview-edge 1280`) directly over raw RGB24 stdin into `ffmpeg` (`libx264`, `-preset medium`, `-crf 16`, `-profile:v high`) for smooth `turntable.mp4`, while clearing stale PNGs and saving evenly spaced `novel_XXX.png` keyframes, `compare_XXX.png` strips, and `metrics.json`.
- **Subproject Tests**: Fast CPU unit tests in `tools/gs_refine/tests/test_*.py` plus opt-in live GPU E2E (`GS_REFINE_RUN_E2E=1 uv --directory tools/gs_refine run --no-sync pytest tests/test_e2e_gpu.py -v -s`).
