# Retire Web UI and Standalone ONNX Stack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate Splat Studio onto a single native Rust (`wgpu` + `egui`) desktop studio backed by the headless Python/CUDA `splat_studio` server, retiring the Web UI, shell launchers, standalone ONNX runtime/exporter, consumer installers, and dead local-ONNX reconstruction code.

**Architecture:** Rebase onto `main` (`f47d2eb`, which includes `bridge_launcher.rs` backend auto-start & Win32 Job Object shutdown), strip the Web UI and web-only FastAPI routes while preserving all `/api/*` endpoints used by `splat-bridge` and `blender_export.py`, shrink the Rust workspace from 7 crates to 5 (`splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`) operating purely on `Spv1Scene`, and update quality gates and documentation in lockstep.

**Tech Stack:** Python 3.12 (`uv`, FastAPI, PyTorch/CUDA, `ruff`, `mypy --strict`, `pytest`), Rust 2021 (`wgpu 30.0.2`, `eframe`/`egui 0.38.1`, `serde`, Windows Media Foundation / macOS AVFoundation), isolated `tools/gs_refine` (Python 3.10) and `tools/water_flow`.

**Spec:** `docs/superpowers/specs/2026-12-26-retire-web-ui-and-onnx-design.md`

## Global Constraints

- Baseline commit is `main` (`f47d2eb`); sync/rebase the working branch onto `f47d2eb` before any code edits, preserving `docs/superpowers/specs/2026-12-26-retire-web-ui-and-onnx-design.md` and this plan file.
- Preserve all `f47d2eb` fixes (`bridge_launcher.rs` auto-start + Win32 Job Object process-tree cleanup, bridge-first Focus mode, SAM 3 parity, Hybrid/Video parity, telemetry bounds fix, MPO/MPF JPEG loading).
- Keep `bridge_launcher.rs` repo-root sentinels (`splat_studio/server.py`, `pyproject.toml`, `.venv`/`uv`) intact.
- Keep `splat_studio/scene_objects/blender_export.py`, `tools/gs_refine/`, and `tools/water_flow/` intact.
- Keep `pyproject.toml` mutually exclusive extras (`cu128` vs `cpu`) explicit in setup commands (`uv sync --extra cu128` or `--extra cpu`).
- Python style/quality gates (`AGENTS.md`): PEP 8, max line length 80, strict `mypy`, `ruff format --check`, `ruff check`, `pytest -v`.
- Rust quality gates: `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`.
- Docs sync: update `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/**` (refreshing `Verified against:`) so `.agents/scripts/check_docs_sync.py` passes cleanly.

## Review Focus

1. **Legacy `config.json` containing removed ONNX fields (`compute_device`, `models`):** Must deserialize cleanly via `#[serde(default)]` without failing startup or resetting `theme`, `accent`, or `python_bridge_url` — pinned in Task 3 (`test_user_config_ignores_legacy_onnx_fields`).
2. **First launch with empty `data_dir` and Python backend offline/disabled:** `splat-app` must open straight into the studio (never blocking on a deleted `ModelSetup` gate) and allow loading local `autosave/` folders and importing `.ply`/`.splat`/`.spv1` files — pinned in Task 5 (`test_startup_opens_studio_without_model_setup_gate` and `test_offline_autosave_and_spv1_import_with_bridge_disabled`).
3. **Headless backend routes after removing `StaticFiles` and `/api/video/*`:** `GET /` must return JSON `200` (not `500` from missing `web/`), `/api/status` must parse cleanly in `splat-bridge`'s `BridgeStatus`, and `/api/video/mp4` must return `404` — pinned in Tasks 2 & 4 (`test_headless_root_and_removed_video_routes`, `test_parse_headless_bridge_status`).
4. **Relocated sample asset (`assets/example.webp`):** `splat-app`'s `EXAMPLE_WEBP_BYTES`, `tests/test_layered_e2e.py`, and `tools/gs_refine/tests/test_e2e_gpu.py` must resolve `assets/example.webp` after deleting `web/` — pinned in Task 1.
5. **Direct `Spv1Scene` rendering and video export without `PackedScene`:** `SplatRenderer` offscreen render, `center_depth_metric`, and `splat-video::export_loop_mp4` must produce valid output directly from `Spv1Scene` — pinned in Task 4.

## File Structure

| Area | Action |
| --- | --- |
| `assets/example.webp` | Move from `web/assets/example.webp` |
| `frontend/`, `web/`, `tests/*.test.mjs`, `run.ps1`, `run.bat` | Delete |
| `tools/export_desktop_onnx.py`, `tests/test_export_desktop_onnx.py` | Delete |
| `splat_studio/scene_objects/serve.py`, `splat_studio/layered/video.py`, `tests/test_video_mp4.py` | Delete |
| `splat_studio/server.py`, `tests/test_layered_api.py`, `tests/test_sam3d_mesh.py`, `tests/test_layered_e2e.py`, `tools/gs_refine/tests/test_e2e_gpu.py` | Modify for headless API & relocated sample |
| `Makefile`, `.agents/scripts/check_docs_sync.py`, `tests/test_docs_sync_hook.py` | Update targets and path prefixes |
| `desktop/crates/splat-core/src/{math,config}.rs` | Create (shared math primitives & config persistence) |
| `desktop/crates/splat-core/src/{bg_align,lifting,moge_post,pack,ply}.rs`, `tests/golden_parity.rs`, `tests/fixtures/` | Delete |
| `desktop/crates/splat-core/src/{autosave,spv1,mask,lib}.rs`, `Cargo.toml` | Trim to active primitives |
| `desktop/crates/splat-render/`, `desktop/crates/splat-video/`, `desktop/crates/splat-bridge/` | Refactor onto `Spv1Scene` & drop `ffmpeg_available` |
| `desktop/crates/splat-infer/`, `desktop/crates/splat-models/`, `desktop/installer/`, `docs/desktop-build-and-ship.md`, `desktop/crates/splat-app/src/ui/model_setup.rs` | Delete |
| `desktop/crates/splat-app/src/pipeline_types.rs` | Create (UI progress/result types) |
| `desktop/Cargo.toml`, `desktop/crates/splat-app/` | Shrink to 5 crates, remove `ModelSetup`/ONNX/`Download .splat`/`.ply` |
| `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `docs/kb/**` | Refresh docs & `Verified against:` commits |

---

### Task 1: Sync Branch onto `main` (`f47d2eb`) & Relocate `assets/example.webp`

**Files:**
- Move: `web/assets/example.webp` → `assets/example.webp`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `tests/test_layered_e2e.py`
- Modify: `tools/gs_refine/tests/test_e2e_gpu.py`

**Interfaces:**
- Produces: `assets/example.webp` at repo root; `EXAMPLE_WEBP_BYTES: &[u8]` in `splat_app::state` embedding `../../../../assets/example.webp`.

- [ ] **Step 1: Rebase working branch onto `main` (`f47d2eb`)**

Run:
```powershell
git rebase main
git log -n 5 --oneline
```
Expected: Both `docs/superpowers/specs/2026-12-26-retire-web-ui-and-onnx-design.md` and `docs/superpowers/plans/2026-12-26-retire-web-ui-and-onnx.md` sit cleanly on top of `f47d2eb`. (If any conflict occurs, stop and resolve carefully preserving all `f47d2eb` commits.)

- [ ] **Step 2: Move sample image and update all references**

Move `web/assets/example.webp` with `git mv`:
```powershell
New-Item -ItemType Directory -Force -Path assets | Out-Null
git mv web/assets/example.webp assets/example.webp
```
Update:
- `desktop/crates/splat-app/src/state.rs`: change `include_bytes!("../../../../web/assets/example.webp")` to `include_bytes!("../../../../assets/example.webp")` and update its doc comment.
- `tests/test_layered_e2e.py`: replace `server.WEB / "assets/example.webp"` with `Path(__file__).resolve().parents[1] / "assets" / "example.webp"`.
- `tools/gs_refine/tests/test_e2e_gpu.py`: replace `web/assets/example.webp` path references with `assets/example.webp`.

- [ ] **Step 3: Verify relocated sample asset resolves cleanly**

Run:
```powershell
cargo test -p splat-app --manifest-path desktop/Cargo.toml test_embedded_example_webp_and_header_validation
uv run --no-sync pytest tests/test_layered_e2e.py --collect-only
uv --directory tools/gs_refine run --no-sync pytest tests/test_e2e_gpu.py --collect-only
```
Expected: All three succeed (`test_embedded_example_webp_and_header_validation ... ok`; zero import/syntax errors).

- [ ] **Step 4: Commit**

```powershell
git add assets/example.webp web/assets/example.webp desktop/crates/splat-app/src/state.rs tests/test_layered_e2e.py tools/gs_refine/tests/test_e2e_gpu.py
DOCS_SYNC_SKIP=1 git commit -m "chore: rebase assets/example.webp outside web/"
```

---

### Task 2: Retire Web UI, Shell Launchers, ONNX Exporter, and Web-Only Server Routes

**Files:**
- Delete: `frontend/`, `web/`, `tests/*.test.mjs`, `run.ps1`, `run.bat`, `splat_studio/scene_objects/serve.py`, `splat_studio/layered/video.py`, `tests/test_video_mp4.py`, `tools/export_desktop_onnx.py`, `tests/test_export_desktop_onnx.py`
- Modify: `splat_studio/server.py`, `tests/test_layered_api.py`, `tests/test_sam3d_mesh.py`, `tests/test_autosave.py`, `tests/test_gs_refine_bridge.py`
- Modify: `Makefile`, `.agents/scripts/check_docs_sync.py`, `tests/test_docs_sync_hook.py`

**Interfaces:**
- Consumes: `assets/example.webp` (Task 1).
- Produces:
  - Headless `splat_studio.server:app`:
    - `GET /` → `200` JSON `{"service": "splat-studio", "status": "ok"}`
    - `GET /api/status` → keeps `ready`, `device`, `detail`, `max_bytes`, `max_import_bytes`, `gs_refine_available`, `gs_refine_detail`, `sam3d_available`, `sam3d_detail`, `sam3_available`, `sam3_detail`, `ai_water_flow_available`, `ai_water_flow_detail`, `blender_available`, `blender_path`, `blender_detail`; drops `ffmpeg_available` and `example`.
    - Keeps all `/api/jobs/*`, `/api/autosaves/*`, `/api/scenes/*`, `/api/scenes/{ref}/blender/*`, and `effects_router` endpoints intact; drops `/api/video/mp4` and `/api/video/sessions*`.
    - Drops `hybrid_url` from job/autosave `scene` dicts only after confirming via `git grep` that `splat-bridge` and `splat-app` do not read it (keeps `hybrid_scene_url`).
  - `Makefile`: `PY_TARGETS = tests splat_studio`, plus `setup` target running `uv sync --extra cu128` and fetching `models/big-lama.pt` if absent.
  - `.agents/scripts/check_docs_sync.py`: `CODE_PREFIXES = ("splat_studio/", "tests/", "desktop/", "tools/")`, `CODE_FILES = frozenset({"pyproject.toml", "Makefile"})`.

- [ ] **Step 1: Write failing tests for headless server routes and updated docs-sync hook**

In `tests/test_layered_api.py`, add `test_headless_root_and_removed_video_routes`:
```python
def test_headless_root_and_removed_video_routes(tmp_path: Path) -> None:
    client = TestClient(server.app)
    root = client.get("/")
    assert root.status_code == 200
    assert root.json() == {"service": "splat-studio", "status": "ok"}
    st = client.get("/api/status").json()
    assert "ffmpeg_available" not in st
    assert "example" not in st
    assert client.post("/api/video/mp4", content=b"webm").status_code == 404
    assert client.post("/api/video/sessions", json={}).status_code == 404
```
In `tests/test_docs_sync_hook.py`, update assertions to test `splat_studio/server.py` and `Makefile` (instead of removed `web/viewer.js`, `run.ps1`, `tools/export_desktop_onnx.py`) and assert `not hook.is_code_path("web/viewer.js")` and `not hook.is_code_path("run.ps1")`.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `uv run --no-sync pytest tests/test_layered_api.py::test_headless_root_and_removed_video_routes tests/test_docs_sync_hook.py -v`
Expected: FAIL (`GET /` returns HTML instead of JSON; `/api/status` still has `ffmpeg_available`/`example`; `is_code_path("web/viewer.js")` returns `True`).

- [ ] **Step 3: Delete retired web/launcher/ONNX-exporter files and update `server.py`, `Makefile`, hooks, and affected tests**

1. `git rm -r frontend web` and `git rm tests/*.test.mjs run.ps1 run.bat splat_studio/scene_objects/serve.py splat_studio/layered/video.py tests/test_video_mp4.py tools/export_desktop_onnx.py tests/test_export_desktop_onnx.py`.
2. In `splat_studio/server.py`:
   - Remove `StaticFiles` import, `WEB = ROOT / "web"`, `app.mount("/", StaticFiles(...))`, `is_ffmpeg_available`, `example`, `_get_video_sessions`, and all `/api/video/*` handlers.
   - Add `@app.get("/")` returning `{"service": "splat-studio", "status": "ok"}`.
   - Remove `scene["hybrid_url"]` assignments after confirming `git grep hybrid_url desktop/crates/` has zero runtime readers (keep `hybrid_scene_url`); update `tests/test_autosave.py` and `tests/test_gs_refine_bridge.py` accordingly. (Also remove `hybrid_url` in `splat_studio/autosave.py` if set there.)
   - Update `tests/test_sam3d_mesh.py` to remove `serve.py` / `web/hybrid.html` tests.
3. In `Makefile`: set `PY_TARGETS = tests splat_studio` and add `setup:` target running `uv sync --extra cu128` plus downloading `models/big-lama.pt` via Python `urllib.request` if missing.
4. In `.agents/scripts/check_docs_sync.py`: remove `"web/"`, `"frontend/"`, `"run.ps1"`, `"run.bat"`.
5. Check `pyproject.toml` and remove any dependency used exclusively by deleted `tools/export_desktop_onnx.py` (leave all shared ML/server deps untouched).

- [ ] **Step 4: Run full Python quality gates**

Run:
```powershell
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v
```
Expected: All 4 commands exit 0 with zero errors.

- [ ] **Step 5: Commit**

```powershell
git add -A frontend web tests run.ps1 run.bat splat_studio tools Makefile .agents pyproject.toml
DOCS_SYNC_SKIP=1 git commit -m "chore: retire web UI, shell launchers, ONNX exporter, and video transcode routes"
```

---

### Task 3: Clean Sweep `splat-core` (`math.rs`, `config.rs`, Delete ONNX Reconstruction Modules)

**Files:**
- Delete: `desktop/crates/splat-core/src/{bg_align,lifting,moge_post,pack,ply}.rs`, `desktop/crates/splat-core/tests/golden_parity.rs`, `desktop/crates/splat-core/tests/fixtures/`
- Create: `desktop/crates/splat-core/src/math.rs`
- Create: `desktop/crates/splat-core/src/config.rs`
- Modify: `desktop/crates/splat-core/src/{autosave,spv1,mask,ply_import,lib}.rs`, `desktop/crates/splat-core/Cargo.toml`

**Interfaces:**
- Produces from `splat-core`:
  - `math.rs` (`pub(crate)`): `percentile_f64(values: &mut [f64], q: f64) -> f64`, `linear_to_srgb_f32(v: f32) -> f32`, `quat_from_rot_f64(r: [[f64; 3]; 3]) -> [f64; 4]`, `rot_from_quat_f64(q: [f64; 4]) -> [[f64; 3]; 3]`, `svd_3x3(m: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3])` (moved verbatim from `bg_align.rs`, `pack.rs`, `lifting.rs` — only keep helpers actually referenced by `spv1.rs` and `ply_import.rs`).
  - `config.rs` (`pub`):
    - `DEFAULT_PYTHON_BRIDGE_URL: &str = "http://127.0.0.1:8765"`
    - `ThemeMode { Dark, Light }` (`#[derive(Default)]`, lowercase serde)
    - `AccentPreset { Amber, Cyan, Mint, Vermilion }` (`#[derive(Default)]`, lowercase serde)
    - `ConfigError` (`Io(std::io::Error)`, `InvalidConfig(String)`)
    - `UserConfig { theme: ThemeMode, accent: AccentPreset, left_dock_open: bool, right_inspector_open: bool, autosave_enabled: bool, python_bridge_enabled: bool, python_bridge_auto_start: bool, python_bridge_url: String, python_bridge_dir: Option<String> }` with `#[serde(default)]` (unknown legacy keys like `compute_device` and `models` are silently ignored).
    - `UserConfig::load(data_dir: &Path) -> Result<Self, ConfigError>`
    - `UserConfig::save(&self, data_dir: &Path) -> Result<(), ConfigError>`
  - `spv1.rs`: keeps `Spv1Scene`, `RawSpv1Input`, `pack_raw_to_spv1`, `convert_splat_bytes_to_spv1`, `import_splat_bytes_to_spv1`, `parse_spv1_bytes`, `serialize_spv1_bytes`, `write_spv1_atomic`, `center_depth_metric`, `decode_smallest_three_quat`, `encode_smallest_three_quat`, `sh0_to_srgb`, constants; drops `pack_gaussians_to_spv1` and `convert_packed_splat_to_spv1`.
  - `autosave.rs`: keeps read/list/resolve helpers (`list_autosaves`, `load_autosave_folder`, `resolve_autosave_dir`, `build_autosave_folder_name`, `format_unix_iso8601_utc`, `sanitize_filename_stem`, `saved_at_sort_key`, `validate_autosave_folder_name`, `AutosaveSummary`, `LoadedAutosave`); drops `autosave_scene` and `AutosaveWriteRequest`.
  - `mask.rs`: keeps `GrayImage`/`RgbImage` editing, feather/grow/softness, `MaskSettings`, `MAX_EDGE_FEATHER`, `is_no_subject`, and helpers used by `defocus.rs`; drops unused ONNX-only padding/outpaint helpers (`compute_tilt_border_pad`, `pad_for_outpaint`, `pad_to_multiple_8_*`, `unpad_*`, `dilate_inpaint_mask`, etc. after checking callers).

- [ ] **Step 1: Add failing legacy `config.json` compatibility test**

In `desktop/crates/splat-core/src/config.rs` (unit test module):
```rust
#[test]
fn test_user_config_ignores_legacy_onnx_fields() {
    let dir = std::env::temp_dir().join(format!("splat_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let legacy = r#"{
        "compute_device": "cpu",
        "theme": "light",
        "accent": "cyan",
        "python_bridge_url": "http://127.0.0.1:9000",
        "models": { "moge2": { "filename": "moge2.onnx" } }
    }"#;
    std::fs::write(dir.join("config.json"), legacy).unwrap();
    let cfg = UserConfig::load(&dir).unwrap();
    assert_eq!(cfg.theme, ThemeMode::Light);
    assert_eq!(cfg.accent, AccentPreset::Cyan);
    assert_eq!(cfg.python_bridge_url, "http://127.0.0.1:9000");
    assert!(cfg.python_bridge_auto_start);
    let _ = std::fs::remove_dir_all(&dir);
}
```

- [ ] **Step 2: Create `math.rs` and `config.rs`, delete ONNX modules/fixtures, trim `spv1.rs`, `autosave.rs`, `mask.rs`, `ply_import.rs`, `lib.rs`, `Cargo.toml`**

1. Extract only the needed math helpers into `desktop/crates/splat-core/src/math.rs` (check `spv1.rs` and `ply_import.rs` imports; drop unused ones).
2. Implement `desktop/crates/splat-core/src/config.rs` (atomic write via `.tmp` rename matching old `UserConfig::save`).
3. Add `serde` + `serde_json` to `desktop/crates/splat-core/Cargo.toml` if not already present, and remove any dependencies unused after deleting the ONNX modules.
4. Delete `bg_align.rs`, `lifting.rs`, `moge_post.rs`, `pack.rs`, `ply.rs`, `tests/golden_parity.rs`, and `tests/fixtures/`.
5. Trim `spv1.rs`, `autosave.rs` (rewrite its unit tests to write tiny raw `.spv1`/`.ply` test fixtures instead of calling `Gaussians3D`/`pack_scene`), `mask.rs`, `ply_import.rs`, and `lib.rs` exports.

- [ ] **Step 3: Verify `splat-core` tests & clippy pass**

Run:
```powershell
cargo test -p splat-core --manifest-path desktop/Cargo.toml
cargo clippy -p splat-core --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
```
Expected: Both pass with zero warnings and `test_user_config_ignores_legacy_onnx_fields ... ok`.

- [ ] **Step 4: Commit**

```powershell
git add -A desktop/crates/splat-core
DOCS_SYNC_SKIP=1 git commit -m "refactor(splat-core): remove ONNX reconstruction modules and add config/math"
```

---

### Task 4: Refactor `splat-render`, `splat-video`, and `splat-bridge` to `Spv1Scene`-Only

**Files:**
- Modify: `desktop/crates/splat-render/src/{camera,renderer,lib}.rs`, `desktop/crates/splat-render/tests/camera_and_offscreen.rs`
- Modify: `desktop/crates/splat-video/src/lib.rs`, `desktop/crates/splat-video/tests/orbit_and_encode.rs`
- Modify: `desktop/crates/splat-bridge/src/lib.rs`

**Interfaces:**
- Consumes: `splat_core::{center_depth_metric, pack_raw_to_spv1, RawSpv1Input, Spv1Scene}` (Task 3).
- Produces:
  - `splat-render`: removes `PackedScene` / `upload_scene` / `pack::center_depth`; `camera::center_depth` delegates to / re-exports `splat_core::center_depth_metric` (or removes duplicate if callers use `Spv1Scene`).
  - `splat-video`: `export_loop_mp4(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &SplatRenderer, scene: &Spv1Scene, out_path: &Path, cfg: &VideoConfig, on_frame: &(dyn Fn(u32, u32) + Sync), cancel: &AtomicBool) -> Result<(), VideoError>`.
  - `splat-bridge`: `BridgeStatus` removes `ffmpeg_available: bool`.

- [ ] **Step 1: Add/update failing tests**

- In `desktop/crates/splat-bridge/src/lib.rs`: add `test_parse_headless_bridge_status` parsing the exact headless `/api/status` JSON (no `ffmpeg_available` field) into `BridgeStatus`.
- In `desktop/crates/splat-render/tests/camera_and_offscreen.rs`: add small local test helpers `make_test_spv1(...) -> Spv1Scene` (via `pack_raw_to_spv1`) and `write_test_3dgs_ply(...)` (writing a minimal binary little-endian 3DGS PLY header + vertices) to replace `Gaussians3D`, `pack_scene`, and `export_metric_ply`.
- In `desktop/crates/splat-video/tests/orbit_and_encode.rs`: replace `Gaussians3D`/`pack_scene` with `make_test_spv1` calling `export_loop_mp4(..., &scene, ...)`.

- [ ] **Step 2: Update `splat-render`, `splat-video`, and `splat-bridge`**

1. In `splat-render/src/camera.rs` and `renderer.rs`: drop `splat_core::PackedScene` and `splat_core::center_depth`; use `Spv1Scene` and `splat_core::center_depth_metric`.
2. In `splat-video/src/lib.rs`: change `export_loop_mp4` parameter `scene: &PackedScene` → `scene: &Spv1Scene` and upload via `renderer.upload_spv1` (or existing `Spv1Scene` path).
3. In `splat-bridge/src/lib.rs`: remove `pub ffmpeg_available: bool` from `BridgeStatus` and update existing JSON test fixtures.

- [ ] **Step 3: Verify `splat-render`, `splat-video`, and `splat-bridge` tests & clippy**

Run:
```powershell
cargo test -p splat-render -p splat-video -p splat-bridge --manifest-path desktop/Cargo.toml
cargo clippy -p splat-core -p splat-render -p splat-video -p splat-bridge --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
```
Expected: All tests pass, zero warnings.

- [ ] **Step 4: Commit**

```powershell
git add -A desktop/crates/splat-render desktop/crates/splat-video desktop/crates/splat-bridge
DOCS_SYNC_SKIP=1 git commit -m "refactor(desktop): move splat-render and splat-video to Spv1Scene and trim BridgeStatus"
```

---

### Task 5: Retire `splat-infer`, `splat-models`, `desktop/installer/`, and Simplify `splat-app`

**Files:**
- Delete: `desktop/crates/splat-infer/`, `desktop/crates/splat-models/`, `desktop/installer/`, `docs/desktop-build-and-ship.md`, `desktop/crates/splat-app/src/ui/model_setup.rs`
- Create: `desktop/crates/splat-app/src/pipeline_types.rs`
- Modify: `desktop/Cargo.toml`, `desktop/Cargo.lock`, `desktop/crates/splat-app/Cargo.toml`
- Modify: `desktop/crates/splat-app/src/{lib,state,worker}.rs`, `desktop/crates/splat-app/src/ui/{mod,top_bar,left_dock,right_inspector,viewport_stage,telemetry_bar}.rs`, `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `splat_core::{AccentPreset, ThemeMode, UserConfig, DEFAULT_PYTHON_BRIDGE_URL, Spv1Scene}` (Task 3), updated `splat-render`/`splat-video`/`splat-bridge` (Task 4).
- Produces:
  - `desktop/Cargo.toml`: workspace members `splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app` (5 crates; zero `ort`/DirectML/CoreML/downloader dependencies).
  - `splat_app::pipeline_types`: `PipelineEvent`, `SegmentResult`, `StageTiming`, `BackendDevice` (`Cuda`, `Cpu`, `Offline` status label).
  - Direct studio startup (no `ModelSetup` screen, no `handle_check_or_download` `!all_ready` block).
  - `bridge_launcher.rs` auto-starts local Python/CUDA backend on launch when enabled and cleans up the Win32 Job Object process tree on shutdown.

- [ ] **Step 1: Delete retired crates, installers, and `model_setup.rs`; update workspace manifests**

1. `git rm -r desktop/crates/splat-infer desktop/crates/splat-models desktop/installer docs/desktop-build-and-ship.md` and `git rm desktop/crates/splat-app/src/ui/model_setup.rs`.
2. Update `desktop/Cargo.toml` to list only the 5 remaining crates.
3. Update `desktop/crates/splat-app/Cargo.toml` to remove `splat-infer` and `splat-models`.

- [ ] **Step 2: Add `pipeline_types.rs` and refactor `splat-app` (`state.rs`, `worker.rs`, `ui/*.rs`)**

1. Create `desktop/crates/splat-app/src/pipeline_types.rs` with `PipelineEvent`, `SegmentResult`, `StageTiming`, and `BackendDevice` (moved/simplified from deleted `splat-infer`).
2. Replace `splat_models::*` imports across `splat-app` with `splat_core::{AccentPreset, ConfigError, ThemeMode, UserConfig, DEFAULT_PYTHON_BRIDGE_URL}`.
3. In `state.rs` & `worker.rs`:
   - Remove `ModelSetup` screen state, `ModelsChecked` / download / local-ONNX-import commands & handlers, `ComputeDevice` toggle, ONNX local-inference fallback branches, `state.scene_result`, `ExportSplat`, and `ExportPly`.
   - Keep `bridge_launcher.rs` unconditional auto-start on startup when `python_bridge_enabled && python_bridge_auto_start`.
   - Keep offline `load_autosave_folder`, `import_scene_file`, `convert_splat_bytes_to_spv1`, `render_focus_png_bytes`, Hybrid 3D, Flow Brush, and `splat-video` MP4 export intact.
4. In `ui/`:
   - `mod.rs`: render the Optical Darkroom studio directly (drop `ModelSetup` branch).
   - `left_dock.rs`: remove `Download .splat` and `Download .ply` buttons; keep `Load autosave`, `Saved scenes`, `Import splat`, `Open photo`, mode/preset controls.
   - `right_inspector.rs`: remove the ONNX-only `PREDICTED` KPI card and `ComputeDevice` selector; show Python/CUDA bridge status and controls cleanly.
   - `top_bar.rs` & `telemetry_bar.rs`: reflect `BackendDevice` (bridge CUDA/CPU or Offline) instead of DirectML/CoreML ONNX EP badges; keep all `f47d2eb` Processing Stages bounds fixes intact.
   - `viewport_stage.rs`: drop any dead `scene_result` references (use `imported_spv1`).

- [ ] **Step 3: Update `desktop/crates/splat-app/tests/mask_canvas.rs` and pin startup & offline tests**

1. Update existing tests in `mask_canvas.rs` to use `pipeline_types` and `splat_core::{AccentPreset, ThemeMode, UserConfig}` and drop tests for removed `ModelSetup` / `ExportPly` / `ffmpeg_available`.
2. Add two targeted tests pinning Review Focus #2:
   - `test_startup_opens_studio_without_model_setup_gate`: constructs default app state with an empty temp `data_dir` and asserts the studio view is active immediately (never gated on missing ONNX files).
   - `test_offline_autosave_and_spv1_import_with_bridge_disabled`: verifies importing a minimal `.spv1` scene and listing/loading an `autosave/` folder succeeds with `python_bridge_enabled = false`.

- [ ] **Step 4: Run full Rust quality gates & release build check**

Run:
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
Get-ChildItem desktop/target/release -Filter "*DirectML*" -ErrorAction SilentlyContinue
Get-ChildItem desktop/target/release -Filter "*onnxruntime*" -ErrorAction SilentlyContinue
```
Expected: `fmt`, `clippy`, `test`, and `build --release` all pass with zero errors/warnings; zero `DirectML.dll` or `onnxruntime` files present.

- [ ] **Step 5: Commit**

```powershell
git add -A desktop docs/desktop-build-and-ship.md
DOCS_SYNC_SKIP=1 git commit -m "refactor(desktop): retire splat-infer, splat-models, installers, and ModelSetup"
```

---

### Task 6: Synchronize Documentation & End-to-End Smoke Verification

**Files:**
- Modify: `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`
- Modify: `docs/kb/README.md`, `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`
- Modify: `docs/kb/features/desktop-app.md`, `docs/kb/features/viewer-import-and-video.md`, `docs/kb/features/subject-focus.md`, `docs/kb/features/full-scene-and-gs-refine.md`, `docs/kb/features/multi-object-and-hybrid-meshes.md`, `docs/kb/features/scene-effects-and-animations.md`

**Interfaces:**
- Consumes: Final commit layout from Tasks 1–5.
- Produces: Accurate docs synchronized to HEAD (so `.agents/scripts/check_docs_sync.py` passes cleanly without `DOCS_SYNC_SKIP=1`).

- [ ] **Step 1: Update `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/**`**

- Update `AGENTS.md`: remove `web/`, `frontend/`, `run.ps1`, `run.bat` references from Documentation Sync Policy.
- Update `README.md`: document the unified **Rust (`desktop/`) + auto-started headless Python/CUDA backend** architecture, fresh-machine setup (`make setup` / `uv sync --extra cu128` + `models/big-lama.pt`, `cargo build --release -p splat-app`), optional Blender 5.3 export, and remove Web UI / ONNX / NSIS / `.dmg` sections.
- Update `THIRD_PARTY_NOTICES.md`: remove ONNX Runtime / DirectML / web-only npm packages (`@sparkjsdev/spark`, `three`, `mp4-muxer`, `shadcn/ui`) while keeping all retained Python/Rust model licenses & citations intact.
- Update `docs/kb/**`: record the retirement decision in `decisions.md`, update `tools.md` & `README.md`, update `features/desktop-app.md` (5-crate workspace, `bridge_launcher.rs` auto-start, zero ONNX/ModelSetup), update `features/viewer-import-and-video.md` to describe the native Rust `wgpu` `SPV1` + `splat-video` pipeline, append the verified run results in `run-history.md`, and refresh `Verified against: <commit>` on every updated KB file.

- [ ] **Step 2: Run full repository quality gates**

Run:
```powershell
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v
uv --directory tools/gs_refine run --no-sync ruff format --check gs_refine tests
uv --directory tools/gs_refine run --no-sync ruff check gs_refine tests
uv --directory tools/gs_refine run --no-sync mypy gs_refine tests
uv --directory tools/gs_refine run --no-sync pytest -v
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: Every command exits 0.

- [ ] **Step 3: End-to-end smoke check on `splat-studio.exe`**

Launch `desktop\target\release\splat-studio.exe` (with `SPLAT_STUDIO_ROOT=C:\Users\Ruste\projects\gausian_splatting` or from the worktree containing `models/big-lama.pt`):
1. Confirm the app opens directly into the Optical Darkroom studio (no ONNX setup screen).
2. Confirm `bridge_launcher.rs` auto-starts the headless Python backend at `http://127.0.0.1:8765` and the top bar reports bridge connected.
3. Confirm existing `autosave/` scenes load cleanly and closing the window terminates the Python backend process tree (verify no stray `uvicorn` process remains via `Get-Process` / port `8765` check).
4. Briefly confirm launching with backend disabled (`python_bridge_enabled: false`) still lets the user open an existing `autosave/` folder and import a `.ply`/`.spv1` file.

- [ ] **Step 4: Commit**

```powershell
git add AGENTS.md README.md THIRD_PARTY_NOTICES.md docs/kb
git commit -m "docs: update KB, README, and notices for unified Rust + Python stack"
```
Expected: Docs-sync hook passes cleanly without `DOCS_SYNC_SKIP=1`.
