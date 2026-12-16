# Tools & Architecture

Verified against: `10d97b8`

## Windows Launcher (`run.ps1`, `run.bat`)

- **Entrypoint**: `run.ps1` (PowerShell 5.1+ and 7+ compatible); `run.bat` delegates to `powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*`.
- **Prerequisites**: `uv`, `node` (>= 22), and `npm`.
- **Flags**:
  - `-Cpu`: Force CPU PyTorch (`cpu` extra) instead of CUDA.
  - `-SetupOnly`: Sync Python environment, download checkpoint, and build frontend without starting `uvicorn`.
  - `-BindHost <addr>`: Override bind host (default `127.0.0.1`, or `SHARP_HOST`).
  - `-Port <int>`: Override bind port (default `8765`, or `SHARP_PORT`).
- **Device selection**: Selects `cu128` when `nvidia-smi` succeeds and `-Cpu` / `SHARP_TORCH_DEVICE=cpu` are not set; otherwise selects `cpu`.
- **Environment sync**: Runs `uv sync --python 3.12 --extra <cu128|cpu>`.
- **Checkpoint download**: Downloads `https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt` to `models/sharp_2572gikvuh.pt` and `https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt` to `models/big-lama.pt` (via `curl.exe -fL --retry 2 -C -` with `Invoke-WebRequest` fallback) if missing or empty.
- **Frontend build cache**: Computes a SHA-256 digest over `frontend/package.json`, `frontend/package-lock.json`, `frontend/index.html`, `frontend/vite.config.js`, `frontend/src/**/*`, and `web/*.js`, stored in `.cache/sharp-studio/frontend.sha256`. Rebuilds with `npm --prefix frontend ci --no-audit --no-fund` and `npm --prefix frontend run build`, copying `frontend/dist/ui/*` to `web/ui/` and `frontend/dist/index.html` to `web/index.html`.
- **Server launch**: Sets `SHARP_BACKEND=torch` and `SHARP_CHECKPOINT`, then runs `uv run --no-sync python -m uvicorn sharp_studio.server:app`.

## RK3588 Launcher (`run.sh`)

Preserved upstream Linux ARM64 launcher for Rockchip RK3588 boards (`SHARP_BACKEND=rknn`, `models/runtime.pt`, `models/rknn/*.rknn`, `vendor/librknnrt.so`).

## Backend Server (`sharp_studio/server.py`)

- **Backend Server (`sharp_studio/server.py`)**: FastAPI + Uvicorn with single-worker `ThreadPoolExecutor` (`max_workers=1`) and `tempfile.TemporaryDirectory`, pre-outpainting full-scene PyTorch inputs (`_outpaint_full_scene`) via LaMa when `big-lama.pt` is present and rescaling predictions back into original NDC space.
- **MIME registration**: Registers `.js` and `.mjs` as `application/javascript` and `.css` as `text/css` at import time to prevent Windows registry `text/plain` mismatches.
- **Endpoints**:
  - `GET /api/status`: Returns `ready`, `backend`, `device` (`"npu"` or `device_for(BACKEND).type`), `detail`, `npu_core`, `decoder_mode`, `example`, and `max_bytes`.
  - `POST /api/jobs`: Accepts JPEG/PNG/WebP upload up to `MAX_UPLOAD` (20 MB) with optional `?mode=layered|full` (RKNN forces `full`) and queues Phase 1 segmentation (`layered`) or full-scene inference (`full`) (`202 Accepted`).
  - `GET /api/jobs/{identifier}`: Returns job `phase` (`queued`, `segmenting`, `awaiting_mask`, `inpainting`, `predicting_bg`, `predicting_fg`, `merging`, `packing`, `ready`, `error`), `progress`, `workflow` stage timings, `mask_url` / `mask_meta` when paused, and `scene` metadata when ready.
  - `GET /api/jobs/{identifier}/mask`: Streams the 8-bit grayscale subject mask PNG (`Cache-Control: private, no-store`).
  - `POST /api/jobs/{identifier}/reconstruct`: Resumes a paused `awaiting_mask` job into Phase 2 `layered` (accepting multipart edited `mask`, `edge_grow`, `edge_feather`, `inpaint_bg`, `push_bg_behind`, `bg_model` or JSON) or switches to `full` mode (`202 Accepted`).
  - `POST /api/jobs/{identifier}/bg-depth`: Repacks a ready layered scene on CPU using retained `{id}.layers.pt` with updated `push_bg_behind` (`true` | `false`), returning updated `scene` metadata and cache-busted `.splat` URL.
  - `DELETE /api/jobs/{identifier}`: Cancels or removes a paused (`awaiting_mask`) or finished (`ready`/`error`) job and deletes its temporary files.
  - `GET /api/jobs/{identifier}/scene`: Streams the 32-byte-per-splat `.splat` preview file.
  - `POST /api/jobs/{identifier}/scene.ply`: Generates the full metric `.ply` scene from retained `.pt` Gaussians on demand.
  - `GET /api/jobs/{identifier}/scene.ply`: Downloads the generated `.ply` file.
  - `POST /api/video/mp4`: Server-side `ffmpeg` fallback transcoding uploaded WebM recordings (`<= 64 MB`) into faststart H.264 `video/mp4` (`sharp_studio/layered/video.py`).
- **Limits**: `MAX_UPLOAD = 20 * 1024 * 1024`, `MAX_ACTIVE = 3`, `MAX_PAUSED = 8`, `MAX_FINISHED = 8`, `TTL = 3600` seconds, `PAUSED_TTL = 1800` seconds.
- **Environment variables**: `SHARP_BACKEND` (`torch` | `rknn`), `SHARP_CHECKPOINT`, `SHARP_RKNN_BUNDLE`, `SHARP_TORCH_DEVICE` (`auto` | `cuda` | `cpu` | `mps`), `SHARP_NPU_CORE`, `SHARP_DECODER_MODE`, `SHARP_VIEW_SPLATS` (default `1000000`), `SHARP_CPU_THREADS`, `SHARP_HOST`, `SHARP_PORT`.

## Inference & Scene Export (`sharp_studio/model.py`)

- `read_image(path)`: Validates JPEG/PNG/WebP under 32 MP, extracts EXIF focal length (tags `41989` / `37386`, fallback 30 mm), applies EXIF transpose, returns `(rgb_array, focal_px)`.
- `input_tensor(image, device)`: Bilinearly resizes to `1536 x 1536` normalized to `[0, 1]`.
- `device_for(backend)`: Respects `SHARP_TORCH_DEVICE`; otherwise picks `cuda`, `mps`, or `cpu`.
- `_load_weights(checkpoint)` / `load_predictor(...)`: Constructs `PredictorParams` on `meta` device and loads weights with `mmap=True`, falling back to `mmap=False` on `(OSError, RuntimeError)`.
- `pack_scene(...)`: Filters finite positive-depth/positive-scale splats with `opacity >= 1/255`, selects top `limit` by opacity, sorts back-to-front by squared distance, and writes 32 bytes per splat (`xyz` f32, `scales` f32, `rgba` u8, `quaternion` u8).
- `retain_gaussians(...)` / `export_retained_ply(...)`: Saves raw `Gaussians3D` tensors to `.pt` and unprojects to metric `.ply` via `sharp.utils.gaussians.unproject_gaussians` and `save_ply` on demand.

## Layered Subject Reconstruction (`sharp_studio/layered/`)

- **Matting (`matting.py`)**: `SubjectMattingModel` runs BiRefNet (`ZhengPeng7/BiRefNet`, requiring `kornia`) on GPU/CPU to produce an 8-bit grayscale subject alpha mask (`compute_coverage`, `is_no_subject`), plus `postprocess_mask` (morphological grow/erode + Gaussian feather) and `dilate_inpaint_mask`.
- **Inpainting (`inpaint.py`)**: `BackgroundInpainter` runs LaMa TorchScript (`models/big-lama.pt`) to fill the occluded background hole and outpaint symmetric borders (`compute_tilt_border_pad`, `pad_for_outpaint`) matched to the viewer's maximum 9° tilt angle.
- **Foreground (`foreground.py`)**: `ForegroundGeometryModel` runs MoGe-2 (`microsoft/moge-2-vitl-normal`) for metric depth + surface normals, `clean_foreground_edge_depth` snaps flying silhouette rim pixels to the reliable solid interior depth, `align_foreground_depth` aligns foreground depth rigidly to background depth, `decontaminate_edge_colors` reduces edge bleed with alpha-weighted blending, and `lift_foreground_gaussians` creates pixel-aligned, SVD-oriented `Gaussians3D` in ML-SHARP NDC space (supporting optional `ndc_size` for extended outpainted grids, `max_grazing_stretch` anisotropic slope stretching for grazing-angle floors/walls, `opacity_overlap` compensation for soft silhouette rims, and uniform pinhole `_pinhole_points_from_depth` + `INTER_AREA` normal downsampling without waffle-grid stepping).
- **Merge & Pipeline (`merge.py`, `pipeline.py`, `bg_align.py`)**: Supports both `bg_model="moge"` (default, unified metric frame via MoGe-2: runs Pass 1 on the unpadded interior image at Pass 2 FOV, uses `align_moge_background` in `bg_align.py` for damped Poisson `1/Z` stitching inside `hole_mask`, damped `1/Z` edge-slope extrapolation on the 4 outer borders, recomputed surface normals in filled zones while keeping exact Pass 2 geometry/normals on unmasked real pixels, `max_grazing_stretch=12.0` on background disks, `_DEFAULT_FG_CONFIG` with `max_long_edge=4096` / `radius_factor=1.25` / `alpha_threshold=0.08` / `max_grazing_stretch=3.0` / `opacity_overlap=2.5`, and `_budget_fg_config` adapting FG resolution to fill the available splat budget up to native resolution) and `bg_model="sharp"` (ML-SHARP + `rescale_ndc_gaussians`), `push_in_hole_bg_behind_fg` ensures inpainted cut-out background splats never precede the foreground in Z or radial camera distance even when `BG original` (`push_bg_behind=False`) is active (ignoring outpainted `|NDC| > 1` border splats), `push_bg_behind_foreground` / `push_bg_behind_depth` pushes all close background splats behind `fg_far_bounds`, `retain_layered_state` / `repack_layered_scene` enables post-generation `BG behind | BG original` toggling without re-running GPU inference, `filter_bg_outside_mask` removes cutout-region splats when `inpaint_bg=False`, `merge_gaussians` concatenates background and foreground `Gaussians3D` in ML-SHARP NDC space, `pack_layered_scene` serializes `.splat` in strict background-then-foreground order (and `pack_budgeted_scene` orders BG before FG on equal-distance ties) within `SHARP_VIEW_SPLATS` via `_resolve_fg_budget` reassigning unused BG budget to FG, and `LayeredRunner` executes all stages sequentially with model offloading and `torch.cuda.empty_cache()` between stages to stay under 12 GB VRAM.

## Web UI (`frontend/`, `web/`)

- **Dashboard**: `frontend/src/main.jsx` (React 19 + Tailwind CSS v4 + shadcn/ui + Vite 6) with `Subject Focus` / `Full Scene` reconstruction mode toggle, interactive Mask Preview toolbar (`Inpaint` / `No inpaint`, `BG behind` / `BG original`, `BG: MoGe-2` / `BG: SHARP`), a live `BG behind` / `BG original` toggle in the 3D scene footer, and a `Download loop video` export button.
- **Controller**: `web/app.js` manages uploads, two-phase job polling (`awaiting_mask` pause/resume), per-photo paused mask state, `.splat` / `.ply` / looping video export, hides the 2D `<img id="photo">` backdrop whenever the 3D scene is active, and displays runtime status (`PyTorch (CUDA)` / `PyTorch (CPU)` / `RK3588 hybrid`).
- **Looping Video Export**: `web/video_export.js` (`recordLoopVideo`, `pickWebCodecsConfig`, `pickVideoMimeType`, `exportVideoSize`, `loopOrbitAngles`, `transcodeToMp4`) exports a seamless 4-second 3D elliptical orbit strictly as H.264 MP4 (`video/mp4`): using WebCodecs `VideoEncoder` + `mp4-muxer` first for frame-accurate H.264 encoding, falling back to `MediaRecorder` MP4, or auto-transcoding `MediaRecorder` WebM recordings via `POST /api/video/mp4` (`ffmpeg` `libx264` + `yuv420p` + `+faststart` in `sharp_studio/layered/video.py`). Uses solid dark background clear color and even encoder dimensions capped at `1280px`.
- **Mask Editor**: `web/mask_editor.js` (`MaskEditor`) provides a 2D canvas editor with `Overlay`/`Cutout` views, `Add`/`Erase` brush + size, `Undo` stack, `Reset`, live `Edge grow` (`[-10, 10]`) and `Edge softness` (`[0, 10]`) preview, and `exportMaskBlob()`.
- **Workflow**: `web/workflow.js` renders backend- and mode-appropriate pipeline stages (`upload`, `queue`, `load`, `segment`, `inpaint`, `predict_bg`, `predict_fg`, `merge`, `pack`, `preview` for layered; `load`, `prepare`, `predict`, `pack`, `preview` for full PyTorch).
- **Viewer**: `web/viewer.js` renders the `.splat` preview in WebGL 2 with no underlying 2D image backdrop, using a tight `+ 0.1` screen-space EWA low-pass filter and `devicePixelRatio` capped at `2`:
  - **Tilt / Rotation (`9°` max, `TILT_COVERAGE = 0.2`)**: `clampTilt` and `maxTiltAngle` share a radial angular budget across yaw and pitch, capped by `Math.min(MAX_TILT, atan(TILT_COVERAGE * min(w, h) / focal))`, plus `beginExport` / `setExportAngles` / `endExport` / `maxTiltForSize` hooks for deterministic video rendering.
  - **Zoom (`0.5x`–`4.0x`, default `1.0x`)**: Cursor-anchored mouse-wheel zoom (`zoomAroundPoint`), `+`/`-`/`=` keyboard shortcuts, two-finger pinch-to-zoom, and preview footer `-` / `100%` / `+` buttons (`frontend/src/main.jsx`, `web/app.js`).
  - **Pan**: Right-drag, middle-drag, `Shift`+left-drag, or two-finger touch drag, clamped proportionally to zoom (`clampPan`) while preserving left-drag 3D depth parallax.

## Upstream Model Tools (`tools/`, `third_party/ml-sharp/`)

- `tools/export_onnx.py`, `tools/pack_runtime.py`, `tools/compile_rknn.py`: Upstream RK3588 ONNX/RKNN build pipeline.
- `third_party/ml-sharp/`: Pinned Apple ML-SHARP source (`aed6527499ef91cba3b54c18d49a870f25947190`).

## Python Quality Tooling & Automation (`pyproject.toml`, `Makefile`, `tests/`, `.agents/`)

- **Package & environment**: `pyproject.toml` configures `uv` with Python `>=3.11,<3.13`, `cu128` and `cpu` extras, and `dev` group (`ruff`, `mypy`, `pytest`, `httpx`).
- **Quality gates**: `Makefile` defines `fmt`, `fmt-check`, `lint`, `mypy`, `typecheck`, `test`, `test-e2e`, `quality`, and `ci` targeting `sharp_studio/layered` and `tests`.
- **Tests**:
  - `tests/test_windows_compat.py` verifies `.js` MIME type, `SHARP_TORCH_DEVICE=cpu`, `/api/status` device reporting, `read_image` + `pack_scene`, and `export_retained_ply`.
  - `tests/test_layered_*.py` (`test_layered_matting.py`, `test_layered_inpaint.py`, `test_layered_foreground.py`, `test_layered_bg_align.py`, `test_layered_merge.py`, `test_layered_api.py`, and `SHARP_RUN_E2E=1` live GPU `test_layered_e2e.py`) and `tests/test_video_mp4.py` verify the layered reconstruction modules, server-side MP4 transcoding, and two-phase server endpoints.
  - `tests/viewer_zoom.test.mjs` (`node --test`) verifies `clampZoom`, `clampPan`, `zoomAroundPoint`, and `clampTilt`.
  - `tests/mask_editor.test.mjs` (`node --test`) verifies `clampEdgeParams`, `applyBrushStroke`, `MaskEditor` undo, and `reset()`.
  - `tests/video_export.test.mjs` (`node --test`) verifies `pickVideoMimeType`, `pickWebCodecsConfig`, `exportVideoSize`, `loopOrbitAngles`, WebCodecs MP4 encoding, and WebM-to-MP4 server fallback.
  - `tests/test_docs_sync_hook.py` verifies `.agents/scripts/check_docs_sync.py`.
- **Doc-sync hook**: `.agents/hooks.json` runs `.agents/scripts/check_docs_sync.py` on `PreToolUse` (`run_command`) and `Stop` to enforce updating `docs/kb/` or `README.md` alongside code/test changes per `AGENTS.md`.
