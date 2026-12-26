# MoGe-3 Point-Cloud Presentation & Transitions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a native Rust Desktop (`desktop/`) + local Python/CUDA bridge (`splat_studio/`) MoGe-3 point-cloud presentation and A → B transition system with pixel-exact Path 1 (Hybrid 3D bookends) ↔ Path 2 (two-photo transition) seams and a 60 FPS stackable GPU modifier sandbox.

**Architecture:** Single-pass MoGe-3 runs in the optional Python/CUDA bridge (`POST /api/pointcloud/moge3`, warm-cached with 60s idle TTL and auto-unload before heavy jobs) and outputs a compact `MGP1` binary cloud cached on disk by SHA-256 content hash, with offline fallback to local ONNX MoGe-2 (`splat-infer`). `splat-core` normalizes depth around the OpenCV camera origin (`k = 3.0m / center_depth_m`) and pairs clouds via swappable strategies; `splat-render` renders up to 1M soft Gaussian/bokeh points at 60 FPS using Weighted Blended OIT (`SoftSolid`) or `AdditiveGlow` and an ordered 8-slot WGSL modifier stack; `splat-video` and `splat-app` expose both Path 1 (Hybrid 3D Intro/Outro bookends) and Path 2 (dedicated `Point Cloud` tab) with shared JSON presets.

**Tech Stack:** Rust (`wgpu 30`, `egui/eframe 0.38`, `glam`, `bytemuck`, `serde`, `sha2`), WGSL, Python 3.12 (`FastAPI`, `PyTorch`, `MoGe-3`), platform-native H.264 (`IMFSinkWriter` / `AVFoundation`).

**Spec:** `docs/superpowers/specs/2026-12-26-moge3-point-cloud-transitions-design.md`

## Global Constraints

- **Desktop App Only:** `frontend/` and `web/` must remain completely untouched.
- **Coordinate Space:** OpenCV camera space (`+X` right, `+Y` down, `+Z` forward) everywhere in `splat-core`, `splat-render`, and `MGP1`.
- **Zero-Prerequisite Standalone Guarantee:** Desktop app must remain functional without Python via local ONNX `moge2.onnx` fallback (`MoGe-3 CUDA` vs. `MoGe-2 Local` badge).
- **GPU Buffer Limits & sRGB Parity:** Per-point GPU storage buffers are split to ≤ 16 bytes/point (`<= 16 MB` at `1,000,000` points); shader honors `target_is_srgb` (`srgb_to_linear` on sRGB targets) and canonical `1080px` height-normalized `size_px`.
- **Code Style & Gates:** Python max line length 80, strict `mypy`, Google docstrings, `uv run --no-sync` (`ruff`, `mypy`, `pytest`); Rust `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`; Documentation Sync Policy (`docs/kb/`, `README.md`).

## Review Focus

- **Corrupt or truncated `.mgp1` cache file on disk:** `lookup_cached_mgp1` must reject invalid magic/version/length or non-finite coordinates cleanly instead of panicking or uploading NaNs, allowing transparent re-extraction. (Pinned in Task 3.)
- **Zero valid depth points or non-positive median depth (e.g. uniform black/sky image):** Both Python `extract_moge3_point_cloud` and Rust `normalize_point_cloud` must reject empty/non-positive depth clouds with a clean typed error instead of dividing by zero. (Pinned in Tasks 1 & 3.)
- **Non-returning Hybrid 3D camera path (`OneWay`, `KenBurns`, custom keyframes) with `PointCloud` bookends:** `CameraMotionSampler` must synthesize smooth ease-from/to-Home legs so the bookend frame always matches the Home point cloud without a camera jump. (Pinned in Task 7.)
- **Bridge `effects.json` rewrites (`auto_lights`, `auto_water`, `save_effects`) after Path 1 configuration:** Python's `splat_studio/scene_effects/schema.py` must parse and serialize all new `overlay_transition` fields losslessly so bridge calls never strip Desktop settings. (Pinned in Task 2.)
- **Offline `m3` cache precedence & missing `source_path` in imported Hybrid scenes:** Offline lookup must reuse an existing cached `m3` file before falling back to `m2`, and Path 1 export on a scene with `source_path == None` must check autosave `source.*` then fall back to `preview_photo` with a non-fatal warning. (Pinned in Tasks 3 & 8.)

---

## File Structure

| File | Responsibility |
| --- | --- |
| `splat_studio/point_cloud.py` *(create)* | Single-pass MoGe-3 extraction, EXIF `fov_x` conditioning, edge weight map, `MGP1` binary encoder, warm-model lifecycle (60s idle TTL + explicit unload). |
| `splat_studio/server.py` *(modify)* | Expose `POST /api/pointcloud/moge3` on `app.state.pool` and unload warm point-cloud MoGe-3 before heavy reconstruction jobs. |
| `splat_studio/scene_effects/schema.py` *(modify)* | Add `intro_mode`, `outro_mode`, `photo_to_cloud_s`, `point_cloud_preset`, `point_cloud_continuous_leak` to `OverlayTransition`. |
| `desktop/crates/splat-core/Cargo.toml` *(modify)* | Add workspace-locked `sha2 = "0.10"` and `hex = "0.4"`. |
| `desktop/crates/splat-core/src/point_cloud.rs` *(create)* & `lib.rs` *(modify)* | `MGP1` codec, SHA-256 disk cache (`m3`-first lookup), depth normalization (`k = 3.0m / center_depth_m`), count equalization, `PairingStrategy`, `MorphTarget`, edge-weight helper. |
| `desktop/crates/splat-bridge/src/lib.rs` *(modify)* | `BridgeClient::extract_moge3_point_cloud` HTTP client method. |
| `desktop/crates/splat-infer/src/pipeline.rs` *(modify)* | `InferenceEngine::extract_moge2_point_cloud` offline ONNX fallback. |
| `desktop/crates/splat-render/src/point_cloud_types.rs` *(create)* & `hybrid_types.rs` *(modify)* | `PointCloudPreset`, `PointCloudModifier` stack types, 4 starter presets, JSON preset store, and `OverlayTransitionData` extensions. |
| `desktop/crates/splat-render/src/point_cloud.rs` *(create)*, `point_cloud.wgsl` *(create)* & `lib.rs` *(modify)* | Dedicated `wgpu` `PointCloudRenderer` (split 16B storage buffers, WBOIT `SoftSolid` + `AdditiveGlow`, 8-slot ordered WGSL modifier evaluator, `1080px`-normalized sizing, `target_is_srgb`). |
| `desktop/crates/splat-video/src/camera_path.rs` *(modify)*, `point_cloud_video.rs` *(create)* & `lib.rs` *(modify)* | Guaranteed Home return legs, Path 1 `Photo`/`PointCloud`/`PhotoToPointCloud` compositing in `export_hybrid_mp4`, and Path 2 `export_point_cloud_mp4` with bell-curved `camera_arc_deg` & aspect modes. |
| `desktop/crates/splat-app/src/state.rs` *(modify)* & `worker.rs` *(modify)* | `ViewTab::PointCloud`, `PointCloudUiState`, extraction/cache/preset/export worker commands & events, automatic Path 1 cache-miss extraction. |
| `desktop/crates/splat-app/src/ui/point_cloud_panel.rs` *(create)* & `top_bar.rs`, `video_panel.rs`, `left_dock.rs`, `right_inspector.rs`, `viewport_stage.rs`, `shortcuts.rs`, `mod.rs` *(modify)* | Path 1 Intro/Outro bookend controls + live Hybrid preview; Path 2 5th tab (`5`), Slot A/B selection, 60 FPS zero-readback viewport, orderable modifier cards, preset manager, timeline & MP4 export bar. |
| `docs/kb/features/point-cloud-transitions.md` *(create)* & `docs/kb/*.md`, `README.md` *(modify)* | Architecture, `MGP1` format, WBOIT/modifier invariants, Path 1 ↔ Path 2 seam guarantees, and user-facing documentation. |

---

### Task 1: Python Single-Pass MoGe-3 Point-Cloud Extractor & `MGP1` Endpoint

**Files:**
- Create: `splat_studio/point_cloud.py`
- Modify: `splat_studio/server.py`
- Test: `tests/test_point_cloud.py`

**Interfaces:**
- Consumes: `splat_studio.model.read_image`, `splat_studio.layered.foreground.ForegroundGeometryModel`, `splat_studio.layered.moge3.MoGe3Model`
- Produces:
  - `MGP1_MAGIC = b"MGP1"`, `MGP1_VERSION = 1`, `MGP1_HEADER_BYTES = 64`, `MGP1_POINT_STRIDE = 20`
  - `pack_mgp1(points_xyz, colors_rgb, normals, edge_weight, image_hw, focal_px, center_depth_m, model_tag) -> bytes`
  - `compute_edge_weight(depth_map, rgb) -> np.ndarray` (float32 `[0, 1]`)
  - `PointCloudExtractor` (`extract(image_bytes, max_edge=1024, moge_version=3) -> bytes`, `unload() -> None`, `maybe_unload_idle(now) -> None`, `IDLE_TTL_SECONDS = 60.0`)
  - FastAPI endpoint `POST /api/pointcloud/moge3?max_edge=1024&moge_version=3` returning `application/octet-stream` (`MGP1` bytes)

- [ ] **Step 1: Write failing tests in `tests/test_point_cloud.py`**

```python
import struct
import numpy as np
import pytest
from fastapi.testclient import TestClient

from splat_studio.point_cloud import (
    MGP1_HEADER_BYTES,
    MGP1_MAGIC,
    MGP1_POINT_STRIDE,
    MGP1_VERSION,
    PointCloudExtractor,
    compute_edge_weight,
    pack_mgp1,
)


def test_pack_mgp1_header_and_stride():
    pts = np.array([[0.1, -0.2, 2.5], [0.5, 0.3, 4.0]], dtype=np.float32)
    rgb = np.array([[255, 128, 0], [10, 20, 30]], dtype=np.uint8)
    nrm = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    edge = np.array([0.0, 1.0], dtype=np.float32)
    blob = pack_mgp1(pts, rgb, nrm, edge, (480, 640), 520.0, 3.25, model_tag=3)
    assert len(blob) == MGP1_HEADER_BYTES + 2 * MGP1_POINT_STRIDE
    magic, ver, count, w, h, focal, center_z, tag, flags = struct.unpack_from(
        "<4sIIIIffII", blob, 0
    )
    assert (magic, ver, count, w, h, tag, flags) == (
        MGP1_MAGIC,
        MGP1_VERSION,
        2,
        640,
        480,
        3,
        0,
    )
    assert focal == pytest.approx(520.0)
    assert center_z == pytest.approx(3.25)


def test_pack_mgp1_rejects_empty_or_non_positive_depth():
    empty = np.zeros((0, 3), dtype=np.float32)
    empty_u8 = np.zeros((0, 3), dtype=np.uint8)
    empty_f = np.zeros((0,), dtype=np.float32)
    with pytest.raises(ValueError, match="no valid points"):
        pack_mgp1(empty, empty_u8, empty, empty_f, (64, 64), 100.0, 2.0, 3)
    pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="center_depth_m"):
        pack_mgp1(
            pts,
            np.zeros((1, 3), dtype=np.uint8),
            pts,
            np.zeros((1,), dtype=np.float32),
            (64, 64),
            100.0,
            0.0,
            3,
        )


def test_compute_edge_weight_highlights_depth_discontinuity():
    depth = np.full((16, 16), 2.0, dtype=np.float32)
    depth[:, 8:] = 10.0
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    w = compute_edge_weight(depth, rgb)
    assert w.shape == (16, 16)
    assert w.dtype == np.float32
    assert float(w[:, 7:9].max()) > 0.7
    assert float(w[:, 0:3].mean()) < 0.1


def test_pointcloud_endpoint_uses_exif_fov_and_unloads_idle(monkeypatch):
    # Monkeypatch PointCloudExtractor.extract to verify route contract,
    # max_edge clamping (256..1536), and octet-stream response.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync pytest tests/test_point_cloud.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'splat_studio.point_cloud'`

- [ ] **Step 3: Implement `splat_studio/point_cloud.py` and wire `POST /api/pointcloud/moge3` in `splat_studio/server.py`**

Implement in `splat_studio/point_cloud.py`:
- `compute_edge_weight(depth_map: NDArray[np.float32], rgb: NDArray[np.uint8]) -> NDArray[np.float32]` combining Sobel gradient on `log(max(depth, 1e-3))` and grayscale luminance, normalized to `[0, 1]`.
- `pack_mgp1(...) -> bytes` writing the 64-byte little-endian header (`<4sIIIIffII` + 28 zero bytes) and 20-byte point records (`<3f3BB3bB`: `x, y, z, r, g, b, edge_u8, nx_i8, ny_i8, nz_i8, 0`), validating `point_count > 0` and finite `center_depth_m > 0`.
- `PointCloudExtractor` holding an optional warm `ForegroundGeometryModel` + `last_used_monotonic`, passing EXIF-derived `fov_x` from `read_image` whenever available, resizing longest edge to `clamp(max_edge, 256, 1536)`, filtering non-finite/non-positive `z` points, calling `unload()` (with `gc.collect()` + `torch.cuda.empty_cache()`) on idle > `60.0s` or explicit call.
- Wire `app.state.point_cloud_extractor = PointCloudExtractor()` in `splat_studio/server.py` lifespan (calling `.unload()` on shutdown and before heavy reconstruction jobs in `_run_layered` / `_run_full` / `_run_gs_refine`) and register `POST /api/pointcloud/moge3` running on `app.state.pool`.

- [ ] **Step 4: Run tests and Python quality checks**

Run: `uv run --no-sync pytest tests/test_point_cloud.py -v; uv run --no-sync ruff check splat_studio/point_cloud.py splat_studio/server.py tests/test_point_cloud.py; uv run --no-sync mypy splat_studio/point_cloud.py splat_studio/server.py tests/test_point_cloud.py`
Expected: All PASS with zero errors.

- [ ] **Step 5: Commit**

```powershell
git add -- splat_studio/point_cloud.py splat_studio/server.py tests/test_point_cloud.py
git commit -m "feat(bridge): add single-pass MoGe-3 MGP1 point-cloud endpoint"
```

---

### Task 2: Python `effects.json` `OverlayTransition` Schema Parity

**Files:**
- Modify: `splat_studio/scene_effects/schema.py`
- Test: `tests/test_point_cloud_schema.py`

**Interfaces:**
- Consumes: `splat_studio.scene_effects.schema.OverlayTransition`, `scene_effects_from_dict`, `save_effects`, `load_effects`
- Produces:
  - `INTRO_MODES = ("none", "photo", "point_cloud", "photo_to_point_cloud")`
  - `OUTRO_MODES = ("none", "photo", "point_cloud")`
  - `OverlayTransition` fields: `enabled: bool = False`, `intro_s: float = 1.2`, `outro_enabled: bool = False`, `outro_s: float = 1.2`, `intro_mode: str = ""` (empty = derive from `enabled` for legacy files: `"photo"` if `enabled` else `"none"`), `outro_mode: str = ""` (empty = derive from `outro_enabled`), `photo_to_cloud_s: float = 1.0`, `point_cloud_preset: str = "Depth Desat Morph"`, `point_cloud_continuous_leak: bool = False`.

- [ ] **Step 1: Write failing round-trip & legacy-compat tests in `tests/test_point_cloud_schema.py`**

```python
from pathlib import Path
from splat_studio.scene_effects.schema import (
    load_effects,
    save_effects,
    scene_effects_from_dict,
)


def test_overlay_transition_round_trips_point_cloud_fields(tmp_path: Path):
    raw = {
        "camera_motion": {
            "overlay_transition": {
                "enabled": True,
                "intro_s": 1.5,
                "outro_enabled": True,
                "outro_s": 1.8,
                "intro_mode": "photo_to_point_cloud",
                "outro_mode": "point_cloud",
                "photo_to_cloud_s": 0.9,
                "point_cloud_preset": "Heritage Leak",
                "point_cloud_continuous_leak": True,
            }
        }
    }
    fx = scene_effects_from_dict(raw)
    save_effects(tmp_path, fx)
    loaded = load_effects(tmp_path)
    ov = loaded.camera_motion.overlay_transition
    assert ov.intro_mode == "photo_to_point_cloud"
    assert ov.outro_mode == "point_cloud"
    assert ov.photo_to_cloud_s == 0.9
    assert ov.point_cloud_preset == "Heritage Leak"
    assert ov.point_cloud_continuous_leak is True


def test_legacy_overlay_transition_defaults_without_new_keys():
    fx = scene_effects_from_dict(
        {"camera_motion": {"overlay_transition": {"enabled": True, "outro_enabled": True}}}
    )
    ov = fx.camera_motion.overlay_transition
    assert ov.intro_mode == "photo"
    assert ov.outro_mode == "photo"
    assert ov.photo_to_cloud_s == 1.0
    assert ov.point_cloud_preset == "Depth Desat Morph"
    assert ov.point_cloud_continuous_leak is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync pytest tests/test_point_cloud_schema.py -v`
Expected: FAIL (`AttributeError` for `intro_mode`)

- [ ] **Step 3: Update `OverlayTransition` and `_parse_overlay_transition` in `splat_studio/scene_effects/schema.py`**

Add the 5 fields with safe clamping (`photo_to_cloud_s` in `[0.2, 6.0]`), legacy derivation when `intro_mode`/`outro_mode` are absent or invalid, and preserve them in `SceneEffects.to_dict()`.

- [ ] **Step 4: Run tests and quality checks**

Run: `uv run --no-sync pytest tests/test_point_cloud_schema.py -v; uv run --no-sync ruff check splat_studio/scene_effects/schema.py tests/test_point_cloud_schema.py; uv run --no-sync mypy splat_studio/scene_effects/schema.py tests/test_point_cloud_schema.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- splat_studio/scene_effects/schema.py tests/test_point_cloud_schema.py
git commit -m "feat(schema): persist Path 1 point-cloud bookend fields in effects.json"
```

---

### Task 3: Rust `MGP1` Format, Disk Cache, Depth Normalization & Swappable Pairing (`splat-core`)

**Files:**
- Modify: `desktop/crates/splat-core/Cargo.toml`
- Create: `desktop/crates/splat-core/src/point_cloud.rs`
- Modify: `desktop/crates/splat-core/src/lib.rs`

**Interfaces:**
- Consumes: `splat_core::{CoreError, RgbImage}`
- Produces (re-exported from `splat_core`):
  - `MGP1_MAGIC: [u8; 4] = *b"MGP1"`, `MGP1_VERSION: u32 = 1`, `MGP1_HEADER_BYTES: usize = 64`, `MGP1_POINT_STRIDE: usize = 20`, `CANONICAL_STAGE_DEPTH_M: f32 = 3.0`
  - `PointCloudPoint { pos: [f32; 3], rgb: [u8; 3], edge_weight: u8, normal: [i8; 3] }`
  - `PointCloudData { width: u32, height: u32, focal_px: f32, center_depth_m: f32, model_tag: u32, flags: u32, points: Vec<PointCloudPoint> }`
  - `PairingStrategy { SpatialGrid, DepthSorted, LuminanceSorted, ColorCluster, Random }` (`Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default`)
  - `MorphTarget { Cloud(PointCloudData), SinglePoint { position_cv: [f32; 3], color_srgb: [f32; 3], spread: f32 } }`
  - `GpuPointVertex { pos_edge: [f32; 4], col_seed: [f32; 4] }` (split into `a_pos_edge: Vec<[f32; 4]>`, `a_col_seed: Vec<[f32; 4]>`, `b_pos_edge: Vec<[f32; 4]>`, `b_col_seed: Vec<[f32; 4]>`)
  - `PairedPointClouds { count: usize, width_a: u32, height_a: u32, focal_a: f32, width_b: u32, height_b: u32, focal_b: f32, a_pos_edge, a_col_seed, b_pos_edge, b_col_seed }`
  - `serialize_mgp1_bytes(&PointCloudData) -> Result<Vec<u8>, CoreError>`
  - `parse_mgp1_bytes(&[u8]) -> Result<PointCloudData, CoreError>`
  - `compute_edge_weight_from_depth_rgb(depth: &[f32], rgb: &RgbImage) -> Vec<u8>`
  - `point_cloud_cache_hash(image_bytes: &[u8]) -> String` (16 lowercase hex chars of SHA-256)
  - `lookup_cached_mgp1(cache_dir: &Path, hash16: &str, max_edge: u32) -> Option<PointCloudData>` (`m3` checked before `m2`; rejects corrupt/truncated files cleanly)
  - `write_mgp1_atomic(cache_dir: &Path, hash16: &str, max_edge: u32, cloud: &PointCloudData) -> Result<PathBuf, CoreError>`
  - `normalize_point_cloud(&PointCloudData) -> Result<PointCloudData, CoreError>` (uniform scale `k = CANONICAL_STAGE_DEPTH_M / center_depth_m` around `(0, 0, 0)`)
  - `pair_point_clouds(a: &PointCloudData, target: &MorphTarget, strategy: PairingStrategy, target_count: usize) -> Result<PairedPointClouds, CoreError>`

- [ ] **Step 1: Add `sha2 = "0.10"` and `hex = "0.4"` to `desktop/crates/splat-core/Cargo.toml` and write failing unit tests in `desktop/crates/splat-core/src/point_cloud.rs`**

Write tests covering:
- `test_mgp1_round_trip_exact_header_and_points`
- `test_mgp1_rejects_corrupt_truncated_or_nan_payload` *(Review Focus #1)*
- `test_normalize_rejects_empty_or_non_positive_center_depth` *(Review Focus #2)*
- `test_normalize_preserves_home_pinhole_projection_exact` (asserts `(x/z)*f` unchanged to `1e-5` after scaling `center_depth_m` from `25.0` → `3.0`)
- `test_cache_lookup_prefers_m3_over_m2_and_skips_corrupt_m3` *(Review Focus #5 & #1)*
- `test_pair_point_clouds_equalizes_counts_for_all_strategies_and_single_point_target`

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml point_cloud`
Expected: FAIL (unimplemented functions / compilation failure).

- [ ] **Step 3: Implement `desktop/crates/splat-core/src/point_cloud.rs` and export from `lib.rs`**

Implement deterministic hash `seed_01` per point index, 2D Morton interleaving for `SpatialGrid`, depth/luminance/hue-bucket sorting, stratified downsampling/duplication to `target_count.clamp(1, 1_000_000)`, atomic `.tmp` write, and strict finite checks in `parse_mgp1_bytes`.

- [ ] **Step 4: Run Rust tests & clippy for `splat-core`**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml; cargo clippy -p splat-core --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-core/Cargo.toml desktop/crates/splat-core/src/point_cloud.rs desktop/crates/splat-core/src/lib.rs
git commit -m "feat(splat-core): add MGP1 codec, SHA-256 cache, depth normalization, and pairing"
```

---

### Task 4: Bridge Client & Offline ONNX MoGe-2 Fallback Extraction (`splat-bridge`, `splat-infer`)

**Files:**
- Modify: `desktop/crates/splat-bridge/src/lib.rs`
- Modify: `desktop/crates/splat-infer/src/pipeline.rs`

**Interfaces:**
- Consumes: `splat_core::{PointCloudData, PointCloudPoint, compute_edge_weight_from_depth_rgb, moge_preprocess, moge_postprocess, parse_mgp1_bytes, RgbImage}`
- Produces:
  - `BridgeClient::extract_moge3_point_cloud(&self, image_bytes: Vec<u8>, filename: &str, max_edge: u32) -> Result<PointCloudData, BridgeError>` (POST `/api/pointcloud/moge3?max_edge={max_edge}&moge_version=3` with `LONG_TIMEOUT`, parses response via `parse_mgp1_bytes`)
  - `InferenceEngine::extract_moge2_point_cloud(&self, rgb: &RgbImage, focal_px: f32, max_edge: u32, cancel: &AtomicBool) -> Result<PointCloudData, InferError>` (resizes to `max_edge`, runs `moge2.onnx` conditioned on EXIF `focal_px`, computes `edge_weight` and median depth, returns `PointCloudData` with `model_tag = 2`)

- [ ] **Step 1: Write failing tests in `splat-bridge/src/lib.rs` and `splat-infer/src/pipeline.rs`**

- In `splat-bridge`: `test_pointcloud_moge3_url_clamps_max_edge` and mock/local-socket or response-parser test confirming `BridgeError::InvalidResponse` on truncated payload.
- In `splat-infer`: `test_build_moge2_point_cloud_filters_invalid_z_and_sets_model_tag_2` using synthetic `PointMap` + `NormalMap` + `RgbImage` via pure helper `build_point_cloud_from_moge_output(...)`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-bridge -p splat-infer --manifest-path desktop/Cargo.toml point_cloud`
Expected: FAIL.

- [ ] **Step 3: Implement `extract_moge3_point_cloud` in `splat-bridge` and `extract_moge2_point_cloud` in `splat-infer`**

Reuse existing `ModelSession` / `ModelEpPolicy` / GPU-to-CPU fallback inside `splat-infer/src/pipeline.rs` so macOS Apple Silicon CPU policy and Windows DirectML fallback apply automatically.

- [ ] **Step 4: Run tests & clippy**

Run: `cargo test -p splat-bridge -p splat-infer --manifest-path desktop/Cargo.toml; cargo clippy -p splat-bridge -p splat-infer --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-bridge/src/lib.rs desktop/crates/splat-infer/src/pipeline.rs
git commit -m "feat(desktop): wire MoGe-3 bridge extraction and offline MoGe-2 point-cloud fallback"
```

---

### Task 5: Point-Cloud Modifier Stack Types, Preset Store & `OverlayTransitionData` (`splat-render`)

**Files:**
- Create: `desktop/crates/splat-render/src/point_cloud_types.rs`
- Modify: `desktop/crates/splat-render/src/hybrid_types.rs`
- Modify: `desktop/crates/splat-render/src/lib.rs`

**Interfaces:**
- Consumes: `splat_core::PairingStrategy`
- Produces (re-exported from `splat_render`):
  - `PointCloudBlendMode { SoftSolid, AdditiveGlow }`
  - `StaggerMode { Uniform, DepthNearToFar, DepthFarToNear, RadialOut, Luminance, Noise }`
  - `MotionEnvelope { Always, MidTransitionBell }`
  - `DecimateParams`, `MorphParams`, `LeakParams`, `NoiseParams`, `WindParams`, `PointStyleConfig`
  - `PointCloudModifierKind { Decimate(DecimateParams), Morph(MorphParams), Leak(LeakParams), Noise(NoiseParams), Wind(WindParams) }`
  - `ModifierSlot { pub enabled: bool, pub kind: PointCloudModifierKind }`
  - `PointCloudPreset { pub name: String, pub pairing: PairingStrategy, pub point_budget: usize, pub camera_arc_deg: f32, pub style: PointStyleConfig, pub modifiers: Vec<ModifierSlot> }` (up to `MAX_MODIFIER_SLOTS = 8`)
  - `builtin_point_cloud_presets() -> Vec<PointCloudPreset>` (`"Depth Desat Morph"`, `"Heritage Leak"`, `"Curl Dissolve"`, `"Color Stream"`)
  - `PointCloudPresetStore` (`list_all(dir)`, `save_preset(dir, &preset)`, `delete_preset(dir, name)` with path-traversal-safe slug filenames)
  - `IntroTransitionMode { None, Photo, PointCloud, PhotoToPointCloud }`, `OutroTransitionMode { None, Photo, PointCloud }`
  - Extended `OverlayTransitionData` in `hybrid_types.rs` with backward-compatible `effective_intro_mode(&self)` / `effective_outro_mode(&self)` helpers matching Task 2's Python schema verbatim.

- [ ] **Step 1: Write failing tests in `point_cloud_types.rs` and `hybrid_types.rs`**

- `test_builtin_presets_include_depth_desat_morph_default_with_endpoint_lock`
- `test_preset_store_round_trip_and_rejects_path_traversal`
- `test_overlay_transition_data_legacy_json_compatibility_and_new_fields`

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml point_cloud_types`
Expected: FAIL.

- [ ] **Step 3: Implement `point_cloud_types.rs`, extend `OverlayTransitionData` in `hybrid_types.rs`, and export in `lib.rs`**

Ensure default `"Depth Desat Morph"` sets `mid_desaturation = 0.78`, `endpoint_lock = true`, `camera_arc_deg = 8.0`, `point_budget = 500_000`, `blend_mode = SoftSolid`, `bg_rgb = [0.0, 0.0, 0.0]`.

- [ ] **Step 4: Run tests & clippy**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml; cargo clippy -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-render/src/point_cloud_types.rs desktop/crates/splat-render/src/hybrid_types.rs desktop/crates/splat-render/src/lib.rs
git commit -m "feat(splat-render): add point-cloud modifier stack types, presets, and bookend schema"
```

---

### Task 6: Dedicated Native `wgpu` `PointCloudRenderer` & WGSL Modifier Pipeline (`splat-render`)

**Files:**
- Create: `desktop/crates/splat-render/src/point_cloud.rs`
- Create: `desktop/crates/splat-render/src/point_cloud.wgsl`
- Modify: `desktop/crates/splat-render/src/lib.rs`

**Interfaces:**
- Consumes: `splat_core::PairedPointClouds`, `splat_render::{CameraPose, PointCloudPreset, PointCloudBlendMode, RenderError, opencv_look_at_rot}`
- Produces (re-exported from `splat_render`):
  - `PointCloudFrameParams { pub progress: f32, pub time_s: f32, pub loop_duration_s: f32, pub endpoint_lock_override: Option<bool> }`
  - `PointCloudRenderer`:
    - `new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self`
    - `upload_pair(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pair: &PairedPointClouds)`
    - `clear(&mut self)`
    - `point_count(&self) -> u32`
    - `render_to_color_view(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target_view: &wgpu::TextureView, size: (u32, u32), pose: &CameraPose, preset: &PointCloudPreset, frame: &PointCloudFrameParams) -> Result<(), RenderError>`
    - `render_offscreen_rgba(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pose: &CameraPose, size: (u32, u32), preset: &PointCloudPreset, frame: &PointCloudFrameParams) -> Result<Vec<u8>, RenderError>`

- [ ] **Step 1: Write failing headless `wgpu` tests in `desktop/crates/splat-render/src/point_cloud.rs`**

- `test_pack_modifier_uniforms_preserves_user_slot_order` (verifies reordering `[Noise, Wind]` vs `[Wind, Noise]` changes uniform opcodes in order)
- `test_point_cloud_renderer_soft_solid_and_additive_offscreen_smoke` (uploads synthetic paired cloud via `create_headless_device`, renders `SoftSolid` WBOIT & `AdditiveGlow` at `t=0.0`, `t=0.5`, `t=1.0`, asserts non-black pixels, no NaNs, and exact determinism across two renders at `t=0.0`)
- `test_endpoint_lock_zeroes_displacement_at_boundaries` (asserts identical RGBA output at `t=0.0` with `Leak` + `Noise` enabled when `endpoint_lock = true` vs. disabled)

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml point_cloud::tests`
Expected: FAIL.

- [ ] **Step 3: Implement `point_cloud.wgsl` and `point_cloud.rs`**

Key WGSL & pipeline invariants:
- Split 16-byte storage buffers (`cloud_a_pos`, `cloud_a_col`, `cloud_b_pos`, `cloud_b_col`).
- Fixed 8-slot uniform modifier array (`op_code: u32`, `params_0..2: vec4<f32>`) evaluated in order in vertex shader: `Decimate`, `Morph` (stagger + Z-arc + swirl + two-stage desaturated luminous color curve returning to B's RGB after `color_return_start`), `Leak` (edge-biased directional curl-drift with `endpoint_lock` bell envelope), `Noise` (3D gradient/curl turbulence), `Wind`.
- Resolution-independent size: `px = style.size_px * (viewport_h / 1080.0)` with `bokeh_near_boost` and `motion_size_scale`.
- `SoftSolid` uses **Weighted Blended OIT**: pass 1 renders depth-weighted Gaussian discs into cached `accum: Rgba16Float` + `reveal: R8Unorm` (resized lazily when `(w, h)` changes); pass 2 runs a fullscreen resolve triangle compositing over `style.bg_rgb` (`#000000`) with `target_is_srgb` conversion.
- `AdditiveGlow` renders directly into target with `BlendFactor::One / One` additive blending over `style.bg_rgb`.

- [ ] **Step 4: Run tests & clippy**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml; cargo clippy -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-render/src/point_cloud.rs desktop/crates/splat-render/src/point_cloud.wgsl desktop/crates/splat-render/src/lib.rs
git commit -m "feat(splat-render): add dedicated WBOIT/additive PointCloudRenderer and WGSL modifier stack"
```

---

### Task 7: Path 1 Hybrid Bookend Compositing & Path 2 Transition MP4 Export (`splat-video`)

**Files:**
- Modify: `desktop/crates/splat-video/src/camera_path.rs`
- Create: `desktop/crates/splat-video/src/point_cloud_video.rs`
- Modify: `desktop/crates/splat-video/src/lib.rs`

**Interfaces:**
- Consumes: `splat_core::PairedPointClouds`, `splat_render::{CameraPose, HybridRenderer, OverlayTransitionData, PointCloudFrameParams, PointCloudPreset, PointCloudRenderer, IntroTransitionMode, OutroTransitionMode}`
- Produces (re-exported from `splat_video`):
  - `BookendWeights { pub photo_alpha: f32, pub point_cloud_alpha: f32 }`
  - `evaluate_bookend_weights(t_sec: f32, timeline: &MotionTimeline, motion: &CameraMotionData) -> BookendWeights` (handles `None`, `Photo`, `PointCloud`, `PhotoToPointCloud` intro + `None`, `Photo`, `PointCloud` outro)
  - `CameraMotionSampler::evaluate_at_time_with_home_return(&self, t_sec: f32) -> CameraPose` (smoothly eases from/to exact Home pose across intro/outro fade windows on non-returning paths like `OneWay`, `KenBurns`, and custom keyframes when `PointCloud` bookends are active)
  - `HybridPointCloudBookend<'a> { pub renderer: &'a mut PointCloudRenderer, pub preset: &'a PointCloudPreset, pub continuous_leak: bool }` (optional parameter on `export_hybrid_mp4_with_bookends`; existing `export_hybrid_mp4` delegates with `None` for full backward compatibility)
  - `PointCloudAspectMode { MatchA, MatchB, Ratio16x9, Ratio9x16, Ratio4x3, Ratio1x1 }`
  - `PointCloudExportOptions { pub duration_s: f32, pub start_hold_s: f32, pub end_hold_s: f32, pub fps: u32, pub max_edge: u32, pub aspect_mode: PointCloudAspectMode, pub preset: PointCloudPreset }`
  - `resolve_point_cloud_export_dims(dims_a: (u32, u32), dims_b: Option<(u32, u32)>, mode: PointCloudAspectMode, max_edge: u32) -> (u32, u32)`
  - `evaluate_transition_camera_pose(progress: f32, fov_a: f32, fov_b: f32, arc_deg: f32) -> CameraPose` (bell-curved arc: exact Home A at `progress == 0.0`, exact Home B at `progress == 1.0`)
  - `export_point_cloud_mp4(device, queue, renderer, dims_a, dims_b, fov_a, fov_b, out_path, opts, on_frame, cancel) -> Result<(), VideoError>`

- [ ] **Step 1: Write failing unit tests in `camera_path.rs` and `point_cloud_video.rs`**

- `test_bookend_weights_photo_to_point_cloud_intro_and_point_cloud_outro` (verifies `t=0` is 100% Photo, mid-intro peaks at PointCloud, motion body is 100% Hybrid, `t=total` is 100% PointCloud)
- `test_non_returning_one_way_and_ken_burns_ease_to_home_for_point_cloud_outro` *(Review Focus #3)*
- `test_transition_camera_pose_locks_exact_home_at_endpoints_and_arcs_at_midpoint`
- `test_resolve_point_cloud_export_dims_even_and_aspect_modes`

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml`
Expected: FAIL.

- [ ] **Step 3: Implement `camera_path.rs` extensions, `point_cloud_video.rs`, and wire `export_hybrid_mp4_with_bookends` in `lib.rs`**

Ensure Path 1 overrides the point-cloud camera FOV with `hybrid.fov_y_deg()` so projection matches `HybridRenderer` pixel-for-pixel, and `export_point_cloud_mp4` uses atomic `temp_mp4_path` + `TempFileGuard` + `PlatformH264Writer`.

- [ ] **Step 4: Run tests & clippy**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml; cargo clippy -p splat-video --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-video/src/camera_path.rs desktop/crates/splat-video/src/point_cloud_video.rs desktop/crates/splat-video/src/lib.rs
git commit -m "feat(splat-video): add Path 1 point-cloud bookends and Path 2 transition MP4 export"
```

---

### Task 8: Desktop App State & Worker Extraction, Caching, Presets, and Export Wiring (`splat-app`)

**Files:**
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/worker.rs`

**Interfaces:**
- Consumes: Tasks 3–7 public APIs (`splat_core::point_cloud`, `splat_bridge::BridgeClient::extract_moge3_point_cloud`, `splat_infer::InferenceEngine::extract_moge2_point_cloud`, `splat_render::point_cloud_types`, `splat_video::{export_hybrid_mp4_with_bookends, export_point_cloud_mp4}`)
- Produces:
  - `ViewTab::PointCloud` (5th tab, always switchable)
  - `PointCloudSlot { pub label: String, pub source_path: Option<PathBuf>, pub cloud: Option<Arc<PointCloudData>>, pub model_tag: Option<u32>, pub loading: bool, pub error: Option<String> }`
  - `PointCloudUiState` (slots `slot_a`, `slot_b`, `paired: Option<Arc<PairedPointClouds>>`, `pair_revision: u64`, `preset: PointCloudPreset`, `saved_presets: Vec<PointCloudPreset>`, `playing: bool`, `progress: f32`, `time_s: f32`, `duration_s: f32`, `start_hold_s: f32`, `end_hold_s: f32`, `fps: u32`, `max_edge: u32`, `aspect_mode: PointCloudAspectMode`, `camera: FreeCameraState`, `camera_override: bool`)
  - `WorkerCommand::{ExtractPointCloudSlot, LoadPointCloudPresets, SavePointCloudPreset, DeletePointCloudPreset, ExportPointCloudMp4}` + extended `ExportHybridMp4` carrying `point_cloud_preset: Option<PointCloudPreset>` and `source_photo_path: Option<PathBuf>`
  - `WorkerEvent::{PointCloudSlotReady, PointCloudSlotFailed, PointCloudPresetsLoaded}`
  - Helper `resolve_or_extract_point_cloud(...)`: checks `lookup_cached_mgp1` (`m3`-first even offline!), then tries `BridgeClient::extract_moge3_point_cloud` if bridge ready, else falls back to `InferenceEngine::extract_moge2_point_cloud`, caches atomically, and resolves missing `source_path` via autosave `source.*` → `preview_photo` with warning.

- [ ] **Step 1: Write failing state & worker tests in `state.rs` and `worker.rs`**

- `test_view_tab_point_cloud_switching_and_reset_preserves_presets`
- `test_recompute_paired_clouds_supports_single_cloud_and_ab_pair`
- `test_resolve_point_cloud_source_prefers_m3_cache_offline_and_falls_back_to_autosave_source` *(Review Focus #5)*
- `test_aspect_mismatch_warning_triggers_above_2_percent`

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml point_cloud`
Expected: FAIL.

- [ ] **Step 3: Implement `PointCloudUiState`, commands/events, and `resolve_or_extract_point_cloud` in `state.rs` & `worker.rs`**

Wire automatic cache-miss extraction inside `handle_export_hybrid_mp4` whenever `intro_mode` or `outro_mode` uses `PointCloud`, and trigger `LoadPointCloudPresets` on app startup alongside `CheckOrDownloadModels`.

- [ ] **Step 4: Run tests & clippy**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml; cargo clippy -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/worker.rs
git commit -m "feat(splat-app): wire PointCloudUiState, cached MoGe-3/MoGe-2 worker, and exports"
```

---

### Task 9: Desktop UI — Path 1 Bookend Controls & Path 2 `Point Cloud` Tab (`splat-app`)

**Files:**
- Create: `desktop/crates/splat-app/src/ui/point_cloud_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/top_bar.rs`
- Modify: `desktop/crates/splat-app/src/ui/video_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/left_dock.rs`
- Modify: `desktop/crates/splat-app/src/ui/right_inspector.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Modify: `desktop/crates/splat-app/src/ui/shortcuts.rs`
- Modify: `desktop/crates/splat-app/src/ui/mod.rs`

**Interfaces:**
- Consumes: `PointCloudUiState`, `PointCloudRenderer`, `PointCloudPreset`, `evaluate_bookend_weights`, `evaluate_transition_camera_pose`
- Produces:
  - Top bar 5th tab **`Point Cloud` (`5`)** in `top_bar.rs` + shortcut `5` in `ui/mod.rs` & `shortcuts.rs`.
  - Path 1 controls in `video_panel.rs`: **Intro Mode** (`None | Photo | Point Cloud | Photo → Point Cloud`), `Photo → Cloud (s)` slider when `PhotoToPointCloud`, **Outro Mode** (`None | Photo | Point Cloud`), **Point Cloud Preset** selector (shared with Path 2), **Continuous Leak** toggle, and live Hybrid viewport bookend overlay preview in `viewport_stage.rs`.
  - Path 2 workspace (`point_cloud_panel.rs` + `viewport_stage.rs` + `left_dock.rs` + `right_inspector.rs`):
    - Slot A & Slot B cards (file picker, drag-and-drop, and `A` / `B` quick-assign buttons on every source/saved scene in `left_dock.rs`; `Clear B` for Single Cloud Mode; `MoGe-3 CUDA` / `MoGe-2 Local` status pill; aspect mismatch >2% notice).
    - Zero-readback `egui-wgpu` `PointCloudGpuResource` in `viewport_stage.rs` with 60 FPS live playback (`Space`), Free 3D orbit/pan/zoom + `Reset to Home` (`R`), and bottom timeline scrubber + duration/holds/FPS/resolution/aspect/`Export Transition MP4` bar.
    - Right inspector stack in `point_cloud_panel.rs`: Preset bar (Save / Duplicate / Delete), Pairing Strategy & Point Budget (`100k..1.0M`) + `Camera Arc (0°..25°)`, Point Style card, and orderable (↑/↓) + toggleable modifier cards (`Morph`, `Leak`, `Noise`, `Wind`, `Decimate`).

- [ ] **Step 1: Write failing UI helper unit tests in `point_cloud_panel.rs` and `shortcuts.rs`**

- `test_reorder_modifier_slot_moves_up_and_down_safely`
- `test_point_cloud_tab_shortcut_5_and_space_playback_guards`
- `test_bookend_intro_outro_mode_syncs_legacy_enabled_flags`

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml point_cloud_panel`
Expected: FAIL.

- [ ] **Step 3: Implement `point_cloud_panel.rs` and wire all 7 UI modules cleanly**

Match Optical Darkroom `StudioPalette`, `card_frame`, `segmented_option`, `accent_button`, and zero-readback `register_native_texture` / `update_egui_texture_from_wgpu_texture` patterns used by `HybridRenderer` in `viewport_stage.rs`. Ensure drag-and-drop in `ViewTab::PointCloud` assigns Slot A (or Slot B if A is already filled) cleanly without affecting `ViewTab::Photo` drop behavior.

- [ ] **Step 4: Run full Rust workspace gates**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml`
Expected: PASS with zero warnings or failures.

- [ ] **Step 5: Commit**

```powershell
git add -- desktop/crates/splat-app/src/ui/
git commit -m "feat(desktop-ui): add Point Cloud transition studio tab and Hybrid bookend controls"
```

---

### Task 10: Documentation Sync & Full Verification Gate

**Files:**
- Create: `docs/kb/features/point-cloud-transitions.md`
- Modify: `docs/kb/README.md`
- Modify: `docs/kb/features/desktop-app.md`
- Modify: `docs/kb/tools.md`
- Modify: `docs/kb/decisions.md`
- Modify: `docs/kb/run-history.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: Final verified HEAD commit & test outputs from Tasks 1–9.
- Produces: Synchronized KB feature guide + `README.md` + refreshed `Verified against:` commits per `AGENTS.md`.

- [ ] **Step 1: Write `docs/kb/features/point-cloud-transitions.md` and update `docs/kb/*.md` and `README.md`**

Document:
- Purpose & two-path external-NLE workflow (Path 1 Hybrid bookends + Path 2 A → B transition clip).
- `MGP1` binary format, SHA-256 `m3`-first disk cache, EXIF `fov_x` conditioning, warm MoGe-3 lifecycle, and offline MoGe-2 ONNX fallback.
- Perspective-invariant depth normalization (`k = 3.0m / center_depth_m`), pairing strategies, `MorphTarget` hook for future Earth globe collapse, WBOIT `SoftSolid` vs. `AdditiveGlow`, 8-slot WGSL modifier stack, and `1080px`-normalized sizing.
- Path 1 ↔ Path 2 seam invariants (`endpoint_lock`, Home return legs, shared `PointCloudPreset` JSON store).
- Update `Verified against:` across all touched `docs/kb/**/*.md` files.

- [ ] **Step 2: Run full Python + Rust quality gates**

Run:
```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: All commands exit 0 with zero failures or warnings. Also verify `git diff --name-only origin/HEAD...HEAD` (or `git log --stat`) confirms zero changes in `frontend/` or `web/`.

- [ ] **Step 3: Commit documentation sync**

```powershell
git add -- docs/kb/ README.md
git commit -m "docs(kb): document MoGe-3 point-cloud transitions and desktop workflow"
```
