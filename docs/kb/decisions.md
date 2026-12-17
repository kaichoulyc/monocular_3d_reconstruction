# Standing Decisions

Verified against: `b841f6d`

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
   - `ruff` (`line-length = 80`) and strict `mypy` are enforced across `splat_studio/`, `tests/`, and `tools/` (with only `splat_studio.server` route wrappers ignored for untyped FastAPI handlers).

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
   - **Manifest Privacy**: Real Google Drive file IDs are never committed to GitHub or fetched from a public remote manifest. Only placeholder `desktop/installer/manifest.example.json` is tracked; `build_installer.ps1` requires gitignored `manifest.local.json` unless `-UseExampleManifest` is passed for local smoke testing, and runtime overrides use `%LOCALAPPDATA%\SplatStudio\config.json` or local folder import.
   - **Sequential ONNX Execution & Fallbacks**: `splat-infer` loads and drops one ONNX session per stage, validates raw BiRefNet, LaMa, and MoGe-2 float outputs for finiteness (`InferError::InvalidOutput`), transparently falls back to CPU EP when DirectML fails or produces non-finite outputs (dropping any DirectML session first), and supports full-resolution (`<= 1536px` multiple-of-8) LaMa CPU EP fallback without downscaling or tiling.
   - **Downloader Validation & Blocking Timeout**: `splat-models` rejects non-single-component filenames (including Windows drive-relative paths like `C:foo.onnx`) in `Manifest::validate()`, and configures `reqwest::blocking::ClientBuilder::timeout(Duration::from_secs(30))` (per-operation connect/send/chunk read timeout without capping total multi-GB streaming time, avoiding `reqwest::ClientBuilder::read_timeout` which panics outside a Tokio reactor during `blocking::Response::read`).
   - **Windows Media Foundation H.264 MP4**: `splat-video` clamps exported video dimensions to even pixels `<= 1280px` and returns `VideoError::MediaFeaturePackMissing` on Windows N installations lacking H.264 Media Foundation codecs without interrupting `.splat`/`.ply` export.
