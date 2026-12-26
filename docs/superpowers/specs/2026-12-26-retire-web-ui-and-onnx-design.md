# Design: Retire Web UI and Standalone ONNX Stack

- **Date:** 2026-12-26
- **Status:** Draft (pending user approval)
- **Target baseline commit:** `main` (`f47d2eb` — includes `fix_rust_windows_scene`, `bridge_launcher.rs` auto-start & Win32 Job Object process-tree shutdown, MPO/MPF JPEG camera support, and telemetry bar bounds fix)
- **Branch note:** Implementation begins by syncing/rebasing the working branch onto `main` (`f47d2eb`) before making any code edits.

## Intent & Why

Splat Studio is a personal R&D workbench for experimenting with single-photo 3D reconstruction and animating 3D scenes on local Windows/CUDA hardware.

Two forces drove this consolidation:

1. **Dual-studio maintenance drag:** Maintaining two complete 3D studios (React/Three.js/SparkJS Web UI + native Rust `wgpu`/`egui` desktop) plus standalone consumer ONNX exports and installers doubled the engineering cost of every new animation experiment without serving the solo R&D goal.
2. **Empirical host-tool evaluation:**
   - **Blender 5.3.1 spikes (`DSC_2525` & `DSC_2443`):** Native 3DGS import works, and Cycles OptiX ray-traces splat reflections, but rendering `DSC_2443-loop.mp4` (`420` frames @ `1024×1280`) took `517 s` raw (`1.23 s/frame`) / `695 s` OptiX-denoised (`1.65 s/frame`) — orders of magnitude slower than real-time splat rasterization — with denoiser softening and higher workflow friction. On `DSC_2525`, pure mirror rays reflected out-of-frame void instead of the photo's real overhead canopy reflections.
   - **WebGL 2 / browser limits:** Browser tab memory caps and lack of GPU compute shaders restrict future 3DGS animation experiments, whereas `wgpu` unlocks compute shaders, direct disk loading of large `.ply` / `hybrid/` bundles, and native hardware H.264 MP4 encoding.
   - **Auto-start already landed:** The user's latest commits on `main` (`b094fe4`, `27dc64c`) already launch `uvicorn splat_studio.server:app` automatically from `splat-app` (`bridge_launcher.rs`) and tear down the full Python process tree on exit.

Retiring the Web UI and standalone ONNX/installer stack leaves one lean, high-ceiling architecture:

- **Python / PyTorch (`splat_studio/` + `tools/`):** Strictly AI reconstruction, segmentation, inpainting, mesh baking, and scene-effects backend.
- **Rust (`desktop/`):** Single native `wgpu` + `egui` 3D viewer, mask/defocus editor, animation studio, and hardware H.264 MP4 exporter.
- **Clean local HTTP + disk boundary:** Preserving `splat-bridge` (`http://127.0.0.1:8765`) and the shared `autosave/` format keeps future single-package bundling (`splat-studio.exe` + embedded Python runtime) straightforward.

## Goals, Non-Goals, and Anti-Goals

### Goals

- **Remove the Web UI:** Delete `frontend/`, `web/`, `.mjs` JS tests, Node.js/Vite build tooling references, static file serving in `splat_studio/server.py`, and web-only `splat_studio/scene_objects/serve.py`.
- **Remove the standalone ONNX & consumer installer layer:** Delete `desktop/crates/splat-infer/`, `tools/export_desktop_onnx.py`, `tests/test_export_desktop_onnx.py`, `desktop/installer/`, `docs/desktop-build-and-ship.md`, the `ModelSetup` UI gate screen, the Hugging Face ONNX downloader, and unused local-ONNX reconstruction modules in `splat-core`.
- **Remove redundant shell launchers:** Delete `run.ps1` and `run.bat` since `splat-app` (`bridge_launcher.rs`) owns local backend lifecycle automatically.
- **Keep offline viewing/editing/exporting working:** When the Python backend is not running (or disabled), `splat-app` must still open directly into the studio to browse/load existing `autosave/` folders, import `.ply`/`.splat`/`.spv1` scenes, preview/export 3D and Hybrid scenes, and encode MP4 videos.
- **Keep docs & automation synchronized:** Update `Makefile`, `.agents/scripts/check_docs_sync.py`, `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/` in the same implementation commit series.

### Non-Goals

- Adding new 3D animation features (e.g., `DSC_2525` calm-pond ripple distortion + boat sway will be designed and built next on this cleaned foundation).
- Building a single-binary or bundled Python+Rust consumer installer now.
- Removing `tools/gs_refine/`, `tools/water_flow/`, or `splat_studio/scene_objects/blender_export.py`.

### Anti-Goals

- Losing any fixes from `main` (`f47d2eb`), especially `bridge_launcher.rs` Win32 Job Object process-tree cleanup, bridge-first Focus mode, SAM 3 parity, Hybrid/Video parity, telemetry bar bounds fix, and MPO/MPF JPEG support.
- Breaking existing user `config.json` files on disk (legacy fields such as `compute_device` or ONNX path overrides must be silently ignored during deserialization).
- Breaking any `/api/*` endpoint or JSON field consumed by `splat-bridge` (including `hybrid_scene_url`, autosave routes, SAM 3 routes, and effects/props routes).
- Breaking `make quality`, `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`, or docs-sync hooks.

## Constraints

- **Baseline sync:** Rebase or fast-forward the working branch onto `main` (`f47d2eb`) before editing any code.
- **Sample image relocation:** Move `web/assets/example.webp` → `assets/example.webp` and update `desktop/crates/splat-app/src/state.rs` (`EXAMPLE_WEBP_BYTES`) and `tools/gs_refine/tests/test_e2e_gpu.py`.
- **Auto-launcher sentinels:** Preserve `splat_studio/server.py`, `pyproject.toml`, and `.venv`/`uv` repo-root detection invariants expected by `desktop/crates/splat-app/src/bridge_launcher.rs`.
- **Keep active `splat-core` primitives:** Retain `autosave` (read/list/resolve helpers only; remove `autosave_scene` / `AutosaveWriteRequest`), `defocus`, `image_io`, `macos_image`, mask editing/feathering helpers used by `splat-app` (`mask.rs`), `ply_import`, and `spv1`. Strictly delete `bg_align.rs`, `lifting.rs`, `moge_post.rs`, `pack.rs`, `ply.rs`, `tests/golden_parity.rs`, and `tests/fixtures/`, extracting only the tiny shared math primitives (`percentile_f64`, `linear_to_srgb_f32`, `quat_from_rot_f64`, `rot_from_quat_f64`, `svd_3x3`) needed by `spv1.rs` and `ply_import.rs`.
- **No external runtime requirement for tests:** All unit/quality gates must stay runnable via `uv` and `cargo` without Node.js or `ort`/`DirectML`.
- **Python extras conflict:** `pyproject.toml` marks `cu128` and `cpu` as mutually exclusive extras, so `make setup` / README setup commands must pass `--extra cu128` (or `--extra cpu`) explicitly.

## Approaches Considered

### Approach A — Blender 5.3.1 as Primary Animation Studio *(Rejected)*

- Evaluated via two throwaway spikes on Blender 5.3.1 (`DSC_2525` pond + boat, `DSC_2443` 420-frame loop).
- Native 3DGS import works cleanly, and Cycles OptiX ray-traces splat reflections, but render speed (`1.23–1.65 s/frame`, `11.6 min` for `14 s` @ `1024×1280`), denoiser softness, missing out-of-frame pond reflections, and slower iteration friction made it inferior as the primary studio.

### Approach B — Python + Web UI Only, Retiring Rust *(Rejected)*

- React/Three.js/SparkJS allows fast prototyping with off-the-shelf web helpers.
- However, browser memory limits and WebGL 2 (no compute shaders, fixed SparkJS internals) constrain future 3DGS animation experiments, and the Rust desktop parity fixes + backend auto-start (`f47d2eb`) are already completed on `main`.

### Approach C — Native Rust (`wgpu` + `egui`) + Headless Python Backend, Retiring Web UI & Standalone ONNX *(Chosen)*

- Single UI/renderer stack with GPU compute shader headroom, direct disk I/O for large scenes, and native hardware H.264 MP4 encoding.
- Eliminates dual-frontend porting work, drops `ort`/DirectML/CoreML linking and NSIS/`.dmg` installer maintenance, builds directly on `f47d2eb`'s finished `bridge_launcher.rs`, and keeps the clean HTTP/disk boundary for optional future bundling.

## Detailed Component Changes

### User-Decided Changes

- Retire the entire Web UI (`frontend/`, `web/`, Node/Vite build, `.mjs` tests).
- Retire the standalone ONNX inference pipeline and consumer installer packaging (`splat-infer`, `tools/export_desktop_onnx.py`, `desktop/installer/`, `ModelSetup` gate, ONNX Hugging Face downloader).
- Remove redundant launchers (`run.ps1`, `run.bat`) since `splat-app` (`bridge_launcher.rs`) auto-starts and tears down the local Python/CUDA backend.
- **Remove `Download .splat` / `Download .ply` buttons from `splat-app`** (scenes already live on disk under `autosave/`): delete the buttons in `ui/left_dock.rs`, dead `ExportSplat` / `ExportPly` worker paths, `state.scene_result`, the ONNX-only `PREDICTED` KPI card (`ui/right_inspector.rs`), `splat-core/src/ply.rs`, and `autosave_scene` / `AutosaveWriteRequest`.
- **Strictly delete ONNX reconstruction modules in `splat-core` and refactor downstream crates onto `Spv1Scene`:** delete `bg_align.rs`, `lifting.rs`, `moge_post.rs`, `pack.rs`, `ply.rs`, `tests/golden_parity.rs`, and `tests/fixtures/`; extract only the tiny shared math helpers (`percentile_f64`, `linear_to_srgb_f32`, `quat_from_rot_f64`, `rot_from_quat_f64`, `svd_3x3`) needed by `spv1.rs` / `ply_import.rs` into a minimal `math.rs` (or inline); refactor `splat-render` (`camera.rs`, `renderer.rs`), `splat-video` (`lib.rs`, `orbit.rs`), `splat-app`, and their tests to operate purely on `Spv1Scene` (replacing `PackedScene` and `pack::center_depth` with `Spv1Scene` / `spv1::center_depth_metric`).
- **Keep the local HTTP (`splat-bridge`) + `autosave/` disk boundary intact** for potential future single-package bundling.

### Design Calls Made by Us *(Please Check During Review)*

1. **Relocate sample asset:** Move `web/assets/example.webp` → `assets/example.webp` rather than dropping the built-in sample photo. Update `tests/test_layered_e2e.py` to reference `assets/example.webp` instead of `server.WEB / "assets/example.webp"`.
2. **Shrink `splat-models` vs. deleting the crate:** Replace the ONNX manifest/downloader inside `splat-models` with a minimal config-only layer (either slimming `splat-models` or moving `UserConfig`, `ThemeMode`, `AccentPreset` into `splat-core`/`splat-app` and removing `reqwest`/SHA-256 downloader deps). Deserialize `config.json` with `#[serde(default)]` so existing legacy fields (`compute_device`, ONNX overrides) are ignored without error.
3. **Relocate UI-facing progress/result types & ungate startup:** Move `PipelineEvent`, `SceneResult` (only fields still needed without local ONNX), `SegmentResult`, and `StageTiming` out of deleted `splat-infer` into `splat-app` (or `splat-core`). Remove the `handle_check_or_download` `!all_ready` ONNX startup gate in `splat-app` so `bridge_launcher.rs` auto-starts unconditionally on launch when enabled. Update device telemetry in the UI to reflect the local Python/CUDA bridge status rather than DirectML/CoreML ONNX execution providers.
4. **Make `splat_studio/server.py` strictly headless:** Replace `StaticFiles` mounting at `/` with a lightweight JSON status response (and remove `splat_studio/scene_objects/serve.py` and its assertions in `tests/test_sam3d_mesh.py`). Clean up web-only `/api/status` fields (`is_ffmpeg_available()`, `WEB / "assets/example.json"` → check `assets/example.webp` or drop unused flag if unused by `splat-bridge`). Remove web-only video transcode endpoints/helpers (`/api/video/mp4`, `/api/video/sessions`, `splat_studio/layered/video.py`, and `tests/test_video_mp4.py`), because `splat-app` encodes MP4 natively via `splat-video` and `splat-bridge` makes zero `/api/video/*` calls.
5. **Keep Blender export as an optional escape hatch:** Leave `splat_studio/scene_objects/blender_export.py` (and its API/CLI routes) intact. Keep `hybrid_scene_url` intact; remove web-only `/?hybrid=` `hybrid_url` only if verified unused by `splat-bridge` and all retained tests.
6. **Fresh-machine Python setup:** Replace `run.ps1`'s model fetch step with a concise `make setup` target (or small Python setup snippet documented in `README.md`) running `uv sync --extra cu128` (or `--extra cpu`) and downloading `models/big-lama.pt`.
7. **Docs & hook cleanup:** Remove `web/`, `frontend/`, `run.ps1`, `run.bat`, and `tools/export_desktop_onnx.py` references from `Makefile`, `AGENTS.md`, `.agents/scripts/check_docs_sync.py`, and `tests/test_docs_sync_hook.py`. Delete `docs/desktop-build-and-ship.md`. Refresh `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/` (`README.md`, `tools.md`, `decisions.md`, `run-history.md`, `features/desktop-app.md`, `features/viewer-import-and-video.md` updated to describe the Rust `SPV1` + `splat-video` pipeline or consolidated into `desktop-app.md`).

### Component Map

| Area | Action |
| --- | --- |
| `frontend/`, `web/` | Delete (`web/assets/example.webp` → `assets/example.webp`) |
| `tests/*.mjs` | Delete (`camera_path`, `hybrid_engine`, `mask_editor`, `scene_effects`, `video_export`, `viewer_fidelity`, `viewer_zoom`, `workflow`) |
| `run.ps1`, `run.bat` | Delete |
| `tools/export_desktop_onnx.py`, `tests/test_export_desktop_onnx.py` | Delete |
| `desktop/installer/`, `docs/desktop-build-and-ship.md` | Delete |
| `desktop/crates/splat-infer/` | Delete; drop from `desktop/Cargo.toml` and `splat-app/Cargo.toml` (removes `ort` / DirectML / CoreML linkage) |
| `desktop/crates/splat-core/` | Delete `bg_align.rs`, `lifting.rs`, `moge_post.rs`, `pack.rs`, `ply.rs`, `tests/golden_parity.rs`, `tests/fixtures/`, and `autosave_scene`/`AutosaveWriteRequest`; extract shared math (`percentile_f64`, `linear_to_srgb_f32`, quat/SVD helpers) into minimal `math.rs` (or inline); keep `autosave` (read/list/resolve), `defocus`, `image_io`, `macos_image`, `mask` (editor helpers), `ply_import`, `spv1` |
| `desktop/crates/splat-render/`, `desktop/crates/splat-video/` | Refactor `camera.rs`, `renderer.rs`, `lib.rs`, `orbit.rs`, and tests to operate purely on `Spv1Scene` / `spv1::center_depth_metric` (dropping `PackedScene` and `pack::center_depth`) |
| `desktop/crates/splat-models/` | Shrink to `UserConfig` / theme / accent / bridge URL persistence (or absorb into `splat-core`/`splat-app`); remove manifest, downloader, `reqwest`, SHA-256 |
| `desktop/crates/splat-app/` | Remove `ModelSetup` UI gate, `handle_check_or_download` `!all_ready` startup block, `Download .splat`/`.ply` buttons, `ExportSplat`/`ExportPly` worker paths, `state.scene_result`, `PREDICTED` KPI card, and ONNX fallback branches; keep `bridge_launcher.rs`, `splat-bridge` workflows, offline autosave/import viewing, Hybrid 3D, Flow Brush, and `splat-video` export; update `EXAMPLE_WEBP_BYTES` path |
| `splat_studio/server.py`, `splat_studio/layered/video.py`, `splat_studio/scene_objects/serve.py` | Drop `StaticFiles` mount, delete `serve.py`, clean web-only `/api/status` fields (`is_ffmpeg_available`, `example.json`), drop `/api/video/*` + `video.py` + `tests/test_video_mp4.py`; keep all `/api/*` endpoints used by `splat-bridge` and `blender_export.py` |
| `pyproject.toml`, `Makefile`, `.agents/scripts/check_docs_sync.py`, `tests/test_docs_sync_hook.py` | Prune dead web/ONNX targets and unused ONNX-only deps (if any); keep `tools/gs_refine/` and `tools/water_flow/` isolated |
| `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `docs/kb/**` | Refresh architecture, setup commands, feature guides, and `Verified against:` commit |

## What's Left to the Builder

- Exact crate placement of `UserConfig`/`ThemeMode`/`AccentPreset` (slimmed `splat-models` crate vs. folding into `splat-core`/`splat-app`) and UI-facing types (`PipelineEvent`, `SceneResult`, `SegmentResult`, `StageTiming`).
- Exact function-level trimming in `desktop/crates/splat-core/src/mask.rs` and unused Cargo dependencies across `desktop/crates/*/Cargo.toml`.
- Exact refactoring inside `worker.rs`, `state.rs`, `ui/top_bar.rs`, `ui/right_inspector.rs`, and `ui/left_dock.rs` to eliminate `ModelSetup` and ONNX-only code paths cleanly while keeping offline scene viewing and `bridge_launcher.rs` intact.
- Verifying whether `hybrid_url` (distinct from `hybrid_scene_url`) is unused by `splat-bridge` before removing or keeping it.
- Pruning any strictly ONNX-export-only Python dependencies from `pyproject.toml` (only if unused elsewhere in `splat_studio/` and `tools/`).

## Verification Criteria

- **Python quality gates:**
  - `uv run --no-sync ruff format --check splat_studio tests`
  - `uv run --no-sync ruff check splat_studio tests`
  - `uv run --no-sync mypy splat_studio tests`
  - `uv run --no-sync pytest -v`
  - `uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests && ruff check && mypy && pytest -v`
- **Rust quality gates:**
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`
  - `cargo build --release -p splat-app --manifest-path desktop/Cargo.toml` succeeds with zero `ort` / `DirectML.dll` linkage or `ModelSetup` gate.
- **End-to-end smoke check:**
  - Launching `splat-studio.exe` opens directly into the Optical Darkroom studio (no ONNX setup screen).
  - `bridge_launcher.rs` automatically starts the headless Python backend at `http://127.0.0.1:8765`, top bar reports bridge connected, existing `autosave/` scenes load cleanly, and one Focus or Full Scene job succeeds end-to-end.
  - Closing the window terminates the Python backend process tree cleanly.
  - Launching with backend disabled / unavailable still lets the user open existing `autosave/` folders and import `.ply`/`.splat`/`.spv1` files.
