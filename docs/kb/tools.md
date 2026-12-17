# Tools & Architecture

Verified against: `b841f6d`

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
- **Quality gates**: `Makefile` defines `fmt`, `fmt-check`, `lint`, `mypy`, `typecheck`, `test`, `test-e2e`, `quality`, and `ci` targeting `tests`, `splat_studio`, and `tools`.
- **Tests**:
  - `tests/test_windows_compat.py`, `tests/test_layered_*.py`, `tests/test_video_mp4.py`, `tests/test_docs_sync_hook.py`, `tests/test_export_desktop_onnx.py` (`pytest -v`; `SPLAT_RUN_E2E=1` for `test_layered_e2e.py`).
  - `tests/viewer_zoom.test.mjs`, `tests/mask_editor.test.mjs`, `tests/video_export.test.mjs` (`node --test`).
- **Doc-sync hook**: `.agents/hooks.json` + `.agents/scripts/check_docs_sync.py` enforce `docs/kb/` or `README.md` updates alongside changes in `splat_studio/`, `web/`, `frontend/`, `tests/`, `desktop/`, `tools/`, or root launcher/config files.

## Standalone Rust Desktop App (`desktop/`, `tools/export_desktop_onnx.py`)

- **ONNX Exporter (`tools/export_desktop_onnx.py`)**: Developer-only script exporting `birefnet.onnx` (`ZhengPeng7/BiRefNet`), `lama.onnx` (`big-lama.pt` with DFT `MatMul` decomposition), and `moge2.onnx` (`microsoft/moge-2-vitl-normal`, `onnx_compatible_mode=True`) to `models/onnx/`, running DirectML/CPU parity verification against PyTorch, writing golden fixtures under `desktop/crates/splat-core/tests/fixtures/`, and generating `desktop/installer/manifest.example.json`.
- **Workspace (`desktop/Cargo.toml`)**:
  - `splat-core`: Pure-Rust EXIF-aware image loading (`<10 mm` focal `8.4x` fallback), mask post-processing & tilt padding, MoGe-2 pre/post-processing, damped Poisson `1/Z` background depth alignment, SVD Gaussian lifting, `.splat` budget packer, and binary metric `.ply` writer.
  - `splat-models`: `manifest.json` + `%LOCALAPPDATA%\SplatStudio\config.json` loader (single-component filename validation blocking drive-relative/path-traversal entries), Google Drive interstitial/resumable `.part` downloader with HTML rejection, 30s per-operation socket timeout, SHA-256 verification, and local ONNX folder import.
  - `splat-infer`: Sequential `ort` (`2.0.0-rc.15`, statically linked ONNX Runtime + `DirectML.dll`) inference engine with DirectML-to-CPU fallback (including non-finite raw tensor output guards across BiRefNet, LaMa, and MoGe-2), `LaMa` full-res EP routing, stage progress/timings (`prepare`, `predict`, `inpaint`, `pack` for full scene), and cancellation.
  - `splat-render`: `wgpu` 3D Gaussian splat renderer (`+0.1` EWA low-pass, 2.8σ quads, premultiplied alpha, DX12/Vulkan/WARP), clamped tilt/zoom/pan camera math, and offscreen RGBA readback.
  - `splat-video`: Elliptical orbit angle generator (`loop_orbit_angles`), even `<= 1280px` clamping (`export_video_size`), and Windows Media Foundation (`IMFSinkWriter`) H.264 `.mp4` encoder (`VideoError::MediaFeaturePackMissing` on codec absence).
  - `splat-app` (`splat-studio.exe`): Native `eframe`/`egui` + `egui-wgpu` desktop studio with background worker thread (`PreviewFailed` isolated error banner, `Check / Retry Download` config reload), 2D Mask Editor (2048px proxy preview + native-res mask export, idle-guarded `Ctrl+Z` 20-step undo), 3D viewport, embedded `example.webp`, drag-and-drop, and atomic `.splat`/`.ply`/`.mp4` export.
- **NSIS Per-User Installer (`desktop/installer/splat-studio.nsi`, `desktop/installer/build_installer.ps1`)**:
  - `build_installer.ps1` builds `cargo build --release -p splat-app`, copies `splat-studio.exe`, `DirectML.dll` (and `onnxruntime.dll` if present), and `manifest.example.json` (when `-UseExampleManifest` is passed, taking precedence over `manifest.local.json`) or `manifest.local.json` as `manifest.json`, compiles `SplatStudio-Setup-<version>-x64.exe` with `SetCompressor /SOLID lzma`, and enforces `< 35 MB`.
  - Installs per-user (`RequestExecutionLevel user`) to `%LOCALAPPDATA%\Programs\SplatStudio\`, adds Start Menu + Desktop shortcuts and HKCU uninstall keys, and provides an uninstaller checkbox to optionally remove `%LOCALAPPDATA%\SplatStudio\models\`.
