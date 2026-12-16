# Tools & Architecture

Verified against: `146902d`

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
- **Checkpoint download**: Downloads `https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt` to `models/sharp_2572gikvuh.pt` (via `curl.exe -fL --retry 2 -C -` with `Invoke-WebRequest` fallback) if missing or empty.
- **Frontend build cache**: Computes a SHA-256 digest over `frontend/package.json`, `frontend/package-lock.json`, `frontend/index.html`, `frontend/vite.config.js`, `frontend/src/**/*`, and `web/*.js`, stored in `.cache/sharp-studio/frontend.sha256`. Rebuilds with `npm --prefix frontend ci --no-audit --no-fund` and `npm --prefix frontend run build`, copying `frontend/dist/ui/*` to `web/ui/` and `frontend/dist/index.html` to `web/index.html`.
- **Server launch**: Sets `SHARP_BACKEND=torch` and `SHARP_CHECKPOINT`, then runs `uv run --no-sync python -m uvicorn sharp_studio.server:app`.

## RK3588 Launcher (`run.sh`)

Preserved upstream Linux ARM64 launcher for Rockchip RK3588 boards (`SHARP_BACKEND=rknn`, `models/runtime.pt`, `models/rknn/*.rknn`, `vendor/librknnrt.so`).

## Backend Server (`sharp_studio/server.py`)

- **Framework**: FastAPI + Uvicorn with single-worker `ThreadPoolExecutor` (`max_workers=1`) and `tempfile.TemporaryDirectory(prefix="sharp-studio-", ignore_cleanup_errors=True)`.
- **MIME registration**: Registers `.js` and `.mjs` as `application/javascript` and `.css` as `text/css` at import time to prevent Windows registry `text/plain` mismatches.
- **Endpoints**:
  - `GET /api/status`: Returns `ready`, `backend`, `device` (`"npu"` or `device_for(BACKEND).type`), `detail`, `npu_core`, `decoder_mode`, `example`, and `max_bytes`.
  - `POST /api/jobs`: Accepts JPEG/PNG/WebP upload up to `MAX_UPLOAD` (20 MB) and queues inference (`202 Accepted`).
  - `GET /api/jobs/{identifier}`: Returns job `phase`, `progress`, `workflow` stage timings, and `scene` metadata when ready.
  - `GET /api/jobs/{identifier}/scene`: Streams the 32-byte-per-splat `.splat` preview file.
  - `POST /api/jobs/{identifier}/scene.ply`: Generates the full metric `.ply` scene from retained `.pt` Gaussians on demand.
  - `GET /api/jobs/{identifier}/scene.ply`: Downloads the generated `.ply` file.
- **Limits**: `MAX_UPLOAD = 20 * 1024 * 1024`, `MAX_ACTIVE = 3`, `MAX_FINISHED = 8`, `TTL = 3600` seconds.
- **Environment variables**: `SHARP_BACKEND` (`torch` | `rknn`), `SHARP_CHECKPOINT`, `SHARP_RKNN_BUNDLE`, `SHARP_TORCH_DEVICE` (`auto` | `cuda` | `cpu` | `mps`), `SHARP_NPU_CORE`, `SHARP_DECODER_MODE`, `SHARP_VIEW_SPLATS` (default `600000`), `SHARP_CPU_THREADS`, `SHARP_HOST`, `SHARP_PORT`.

## Inference & Scene Export (`sharp_studio/model.py`)

- `read_image(path)`: Validates JPEG/PNG/WebP under 32 MP, extracts EXIF focal length (tags `41989` / `37386`, fallback 30 mm), applies EXIF transpose, returns `(rgb_array, focal_px)`.
- `input_tensor(image, device)`: Bilinearly resizes to `1536 x 1536` normalized to `[0, 1]`.
- `device_for(backend)`: Respects `SHARP_TORCH_DEVICE`; otherwise picks `cuda`, `mps`, or `cpu`.
- `_load_weights(checkpoint)` / `load_predictor(...)`: Constructs `PredictorParams` on `meta` device and loads weights with `mmap=True`, falling back to `mmap=False` on `(OSError, RuntimeError)`.
- `pack_scene(...)`: Filters finite positive-depth/positive-scale splats with `opacity >= 1/255`, selects top `limit` by opacity, sorts back-to-front by squared distance, and writes 32 bytes per splat (`xyz` f32, `scales` f32, `rgba` u8, `quaternion` u8).
- `retain_gaussians(...)` / `export_retained_ply(...)`: Saves raw `Gaussians3D` tensors to `.pt` and unprojects to metric `.ply` via `sharp.utils.gaussians.unproject_gaussians` and `save_ply` on demand.

## Web UI (`frontend/`, `web/`)

- **Dashboard**: `frontend/src/main.jsx` (React 19 + Tailwind CSS v4 + shadcn/ui + Vite 6).
- **Controller**: `web/app.js` manages uploads, job polling, PLY export, and runtime status display (`PyTorch (CUDA)` / `PyTorch (CPU)` / `RK3588 hybrid`).
- **Workflow**: `web/workflow.js` renders backend-appropriate pipeline stages (`upload`, `queue`, `load`, `prepare`, `predict`, `pack`, `preview` for PyTorch).
- **Viewer**: `web/viewer.js` renders the `.splat` preview in WebGL 2 with:
  - **Zoom (`0.5x`–`4.0x`, default `1.0x`)**: Cursor-anchored mouse-wheel zoom (`zoomAroundPoint`), `+`/`-`/`=` keyboard shortcuts, two-finger pinch-to-zoom, and preview footer `-` / `100%` / `+` buttons (`frontend/src/main.jsx`, `web/app.js`).
  - **Pan**: Right-drag, middle-drag, `Shift`+left-drag, or two-finger touch drag, clamped proportionally to zoom (`clampPan`) while preserving left-drag 3D depth parallax.

## Upstream Model Tools (`tools/`, `third_party/ml-sharp/`)

- `tools/export_onnx.py`, `tools/pack_runtime.py`, `tools/compile_rknn.py`: Upstream RK3588 ONNX/RKNN build pipeline.
- `third_party/ml-sharp/`: Pinned Apple ML-SHARP source (`aed6527499ef91cba3b54c18d49a870f25947190`).

## Python Quality Tooling & Automation (`pyproject.toml`, `Makefile`, `tests/`, `.agents/`)

- **Package & environment**: `pyproject.toml` configures `uv` with Python `>=3.11,<3.13`, `cu128` and `cpu` extras, and `dev` group (`ruff`, `mypy`, `pytest`, `httpx`).
- **Quality gates**: `Makefile` defines `fmt`, `fmt-check`, `lint`, `mypy`, `typecheck`, `test`, `quality`, and `ci` targeting `tests`.
- **Tests**:
  - `tests/test_windows_compat.py` verifies `.js` MIME type, `SHARP_TORCH_DEVICE=cpu`, `/api/status` device reporting, `read_image` + `pack_scene`, and `export_retained_ply`.
  - `tests/viewer_zoom.test.mjs` (`node --test`) verifies `clampZoom`, `clampPan`, and cursor-anchored `zoomAroundPoint`.
  - `tests/test_docs_sync_hook.py` verifies `.agents/scripts/check_docs_sync.py`.
- **Doc-sync hook**: `.agents/hooks.json` runs `.agents/scripts/check_docs_sync.py` on `PreToolUse` (`run_command`) and `Stop` to enforce updating `docs/kb/` or `README.md` alongside code/test changes per `AGENTS.md`.
