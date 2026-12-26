# MoGe-3 Point-Cloud Presentation & Transitions (`desktop/`, `splat_studio/`)

Verified against: `main` merge (`a1086db`) + unified `PointCloudExtractor` (`apply_mask=True`, EXIF auto-FOV)

## Purpose

The point-cloud presentation and transition system turns single photographs into depth-lifted, bokeh-softened particle clouds in the **standalone native Rust desktop app** (`desktop/`), leaving `frontend/` and `web/` completely untouched. It serves a **two-path external-NLE workflow** built around pixel-exact Home framing seams:

- **Path 1 — Hybrid 3D Bookends (`ViewTab::Hybrid`):** Opens and/or closes an exported Hybrid 3D MP4 (`export_hybrid_mp4`) with a live-rendered point cloud (`None`, `Photo`, `Point Cloud`, or `Photo → Cloud` intro; `None`, `Photo`, or `Point Cloud` outro) configured inside `effects.json` (`camera_motion.overlay_transition`).
- **Path 2 — Dedicated Transition Studio (`ViewTab::PointCloud`, shortcut `5`):** Interactive 60 FPS sandbox for single-cloud presentation or **A → B** photo-to-photo morph transitions with swappable pairing strategies, an ordered 8-slot WGSL modifier stack, shared presets, and direct H.264 MP4 export (`export_point_cloud_mp4`).

Both paths share the same `PointCloudPreset` JSON store, canonical OpenCV camera origin (`+X` right, `+Y` down, `+Z` forward), `1080px`-normalized sizing, and exact Home framing so clips exported from Path 1 and Path 2 cut together seamlessly in an external editor.

## End-to-End Architecture & Data Flow

```text
Photo A / B (or Hybrid source.*)
        │
        ├─ SHA-256 prefix (16 hex chars): <hash16>_m<tag>_e<max_edge>.mgp1
        │   Cache lookup precedence: m3 (MoGe-3) ──▶ m2 (MoGe-2)
        │   (corrupt/truncated/non-finite files rejected cleanly)
        │
        ├─ Cache miss + Python/CUDA bridge ready:
        │     POST /api/pointcloud/moge3?max_edge=256..1536&moge_version=3
        │     Warm PointCloudExtractor (60s idle TTL, unloaded before heavy jobs)
        │     ──▶ MGP1 binary payload (model_tag = 3)
        │
        └─ Offline / backend unavailable:
              Reuses cached MGP1 clouds (`m3` before legacy `m2`);
              on cache miss, fails with a message to start the Python backend
              (standalone ONNX MoGe-2 was retired with `splat-infer`)
        │
        ▼
splat_core::normalize_point_cloud   (k = 3.0m / center_depth_m about origin)
        │
        ▼
splat_core::pair_point_clouds       (MorphTarget::{Cloud, SinglePoint}, <= 1,000,000 pts)
        │
        ▼
splat_render::PointCloudRenderer    (split <= 16 MB storage buffers, 8-slot WGSL stack)
        ├─ SoftSolid:    Rgba16Float accum + R8Unorm reveal WBOIT resolve
        └─ AdditiveGlow: Rgba16Float linear HDR accumulation + shared resolve
        │
        ├─ Path 1: splat_video::export_hybrid_mp4        (Home return legs + bookend blend)
        └─ Path 2: splat_video::export_point_cloud_mp4   (exact Home endpoints + mid bell arc)
```

## `MGP1` Binary Format & SHA-256 `m3`-First Cache

Implemented identically in Python ([point_cloud.py](../../../splat_studio/point_cloud.py)) and Rust ([point_cloud.rs](../../../desktop/crates/splat-core/src/point_cloud.rs)):

- **Header (64 bytes, little-endian `<4sIIIIffII` + 28 zero bytes):**
  - `magic`: `b"MGP1"`
  - `version`: `1`
  - `count`: `u32` (must be `> 0`)
  - `width`, `height`: `u32` (must be `> 0`)
  - `focal_px`: `f32` (finite, `> 0`)
  - `center_depth_m`: `f32` (median scene depth, finite, `> 0`)
  - `model_tag`: `u32` (`3` = MoGe-3, `2` = MoGe-2)
  - `flags`: `u32` (reserved, `0`)
- **Per-point record (20 bytes, `<3f3BB3bB`):**
  - `x, y, z`: `f32` OpenCV camera-space coordinates (finite, `z > 0`)
  - `r, g, b`: `u8` sRGB color
  - `edge_weight`: `u8` silhouette/discontinuity weight (`0..=255`) combining log-depth gradients and luminance edges (`0.6` weight) so Leak and Decimate modifiers preserve object contours. Note: MoGe-3 Python ([point_cloud.py](../../../splat_studio/point_cloud.py)) computes `3×3` Sobel magnitude on log-depth and BT.709 luminance (`0.2126 R + 0.7152 G + 0.0722 B`) with `1 - exp(-mag * gain)`, whereas offline MoGe-2 Rust (`compute_edge_weight_from_depth_rgb` in [point_cloud.rs](../../../desktop/crates/splat-core/src/point_cloud.rs)) uses central differences on log-depth and BT.601 luminance (`0.299 R + 0.587 G + 0.114 B`) scaled by `DEPTH_EDGE_SCALE` / `LUMA_EDGE_SCALE`.
  - `nx, ny, nz`: `i8` symmetrically quantized unit surface normal (`[-127, 127]`); invalid, zero, or overflowing vectors fall back to camera-facing `[0, 0, -127]` (`-Z` in OpenCV space) in both Python and Rust.
  - `reserved`: `u8` (`0`)
- **Content-addressed disk cache (`<data_dir>/point_clouds/`):**
  - Keyed by the first 16 lowercase hex characters of `SHA-256(image_bytes)`: `<hash16>_m<model_tag>_e<max_edge>.mgp1`.
  - `lookup_cached_mgp1` strictly checks `CACHE_MODEL_PRECEDENCE = [3, 2]`, so an offline launch reuses a previously cached MoGe-3 (`m3`) cloud before falling back to MoGe-2 (`m2`).
  - `parse_mgp1_bytes` validates magic, version, non-zero dimensions, finite positive `focal_px`/`center_depth_m`, exact payload length, and finiteness of every `(x, y, z)` coordinate. Corrupt, truncated, or non-finite cache entries are skipped cleanly for transparent re-extraction.
  - `write_mgp1_atomic` writes to `<name>.<uuid>.mgp1.tmp`, calls `sync_all()`, and atomically renames.

## Warm MoGe-3 Bridge Lifecycle & Offline MoGe-2 Fallback

- **Bridge endpoint (`splat_studio/server.py`, `splat_studio/point_cloud.py`):**
  - `POST /api/pointcloud/moge3?max_edge=<256..1536>&moge_version=<2|3>&filename=<optional>` accepts either a raw image body or multipart `file` field up to `MAX_UPLOAD` (20 MB, rejecting oversized `Content-Length` headers and bodies with HTTP `413` and empty/invalid payloads with `400`).
  - Returns `application/octet-stream` `MGP1` bytes with `Cache-Control: private, no-store`.
  - Runs `ForegroundGeometryModel.predict_point_cloud` with `apply_mask=True` (filtering masked sky/invalid pixels before `compute_edge_weight` and packing). EXIF focal resolution checks tag `41989` → tag `37386` (`* 8.4` when `< 10 mm`) → `None` (no hardcoded `30mm` fallback), letting MoGe auto-recover intrinsics (`intrinsics[1, 1] * height`) when EXIF focal tags are absent. Existing `ForegroundGeometryModel.predict` remains unchanged for Subject Focus / Full Scene callers.
  - Shared directly by `splat_studio.globe_export` so desktop and globe caches produce byte-identical `.mgp1` entries.
  - `PointCloudExtractor` keeps a single warm `ForegroundGeometryModel` resident in memory across consecutive Slot A / Slot B / bookend requests, swaps cleanly if `moge_version` changes, and unloads after `IDLE_TTL_SECONDS = 60.0` via the background `_point_cloud_idle_loop` (15 s poll using a non-blocking lock acquire so the event loop never stalls behind an active `extract()`).
  - `_unload_point_cloud` releases the warm extractor before heavy GPU jobs (reconstruction, matting, SAM, or full-scene work) to prevent VRAM contention.
- **Rust bridge client (`desktop/crates/splat-bridge/src/lib.rs`):**
  - `BridgeClient::extract_moge3_point_cloud` clamps `max_edge` to `256..=1536`, URL-encodes optional `filename`, posts raw image bytes, and validates the response with `parse_mgp1_bytes` (rejecting truncated/corrupt responses as `BridgeError::InvalidResponse`).
- **Offline behavior (unified 5-crate architecture):**
  - Previously cached `.mgp1` clouds (`m3` preferred over legacy `m2`) load and render offline without the Python backend. On a cache miss while the backend is disabled/offline, extraction returns a clear actionable error prompting the user to start the local Python backend (local ONNX `splat-infer` was retired on `main`).
  - UI surfaces exact provenance per slot via `MoGe-3 CUDA` (`model_tag == 3`) vs. `MoGe-2 Cached` (`model_tag == 2`) badges.
  - **Path 1 source resolution (`resolve_point_cloud_source`):** checks explicit `source_photo_path` → autosave `source.*` (`source.jpg`, `source.jpeg`, `source.png`, `source.webp`, `source.img`) → `preview_photo` (with a non-fatal warning).

## Depth Normalization, Pairing & `MorphTarget` Hook

- **Perspective-invariant normalization (`normalize_point_cloud`):**
  - Uniformly scales every point about the OpenCV camera origin `(0, 0, 0)` by `k = CANONICAL_STAGE_DEPTH_M / center_depth_m` (`3.0 / center_depth_m`), keeping pinhole projections `(x / z) * f` invariant while placing every scene at a canonical `3.0 m` center depth.
  - Rejects empty clouds, non-finite/non-positive `center_depth_m`, and non-positive point depths with typed errors rather than dividing by zero.
- **Pairing strategies (`PairingStrategy`, `pair_point_clouds`):**
  - Equalizes source and target point counts up to `MAX_PAIRED_POINTS = 1_000_000` (default preset budget `500_000`, UI range `100k–1M`) with deterministic per-slot `seed_01` in `[0, 1)`.
  - Five strategies order each cloud before rank resampling:
    - `SpatialGrid` (default): 2D Morton-code order over normalized pinhole `(u, v)`.
    - `DepthSorted`: normalized depth `z / center_depth_m` with Morton tie-breaking.
    - `LuminanceSorted`: perceptual luma with Morton tie-breaking.
    - `ColorCluster`: achromatic/hue bucket + luma + Morton tie-breaking.
    - `Random`: deterministic hash permutation.
  - In **Single Cloud Mode** (Slot B empty), Slot A pairs against itself cleanly.
- **Future Earth-globe collapse hook (`MorphTarget`):**
  - `pair_point_clouds` accepts `MorphTarget::Cloud(PointCloudData)` for photo-to-photo transitions or `MorphTarget::SinglePoint { position_cv, color_srgb, spread }` (deterministic cube-root uniform ball scatter), allowing future globe-pin or Earth-collapse transitions without changing the renderer or shader contract.

## GPU Renderer, WBOIT Parity & 8-Slot Modifier Stack

Implemented in [point_cloud.rs](../../../desktop/crates/splat-render/src/point_cloud.rs), [point_cloud_types.rs](../../../desktop/crates/splat-render/src/point_cloud_types.rs), and [point_cloud.wgsl](../../../desktop/crates/splat-render/src/point_cloud.wgsl):

- **Split storage buffers (<= 16 MB each at 1M points):**
  - Cloud A and Cloud B upload across four `vec4<f32>` storage buffers (`cloud_a_pos`, `cloud_a_col`, `cloud_b_pos`, `cloud_b_col`: 16 bytes/point per buffer, `<= 16 MB` at `1,000,000` points), storing `xyz + edge_weight` and `rgb + seed_01`.
- **Canonical `1080px`-normalized sizing:**
  - `size_px` is a **dot radius (half-extent)** in pixels at the canonical `1080px` vertical reference height: `raw_r_px = size_px * (frame.y / 1080.0) * bokeh_mul * motion_mul`, clamped to `[0.75, 128.0]` with `aa_fade` attenuation for sub-pixel points so viewport previews and `1080p`/`1440p`/`4K` exports maintain matching dot density and softness.
- **Sort-free blending modes with linear HDR resolve parity:**
  - `SoftSolid` (**Weighted Blended OIT**): renders into `Rgba16Float` `accum` and `R8Unorm` `reveal` targets using depth weights scaled to `clamp(0.02 / (0.05 + z_norm^2.2), 0.001, 0.4)` (avoiding `f16` overflow on dense overlaps and underflow at far depths). `fs_resolve` clamps non-finite/overflowing channels safely at `65000.0`, computes `mix(bg_lin, avg_lin, coverage)`, and honors `target_is_srgb`.
  - `AdditiveGlow`: accumulates linear HDR premultiplied RGB (`srgb_to_linear_hdr(rgb) * alpha * boost`, capped at `16.0`) directly into the `Rgba16Float` buffer and resolves via `fs_resolve_additive` (`clamp(bg_lin + accum.rgb, 0.0, 1.0)`), ensuring identical brightness on sRGB swapchain previews and `Rgba8Unorm` MP4 exports.
- **Ordered 8-slot WGSL modifier stack (`MAX_MODIFIER_SLOTS = 8`):**
  - Evaluated strictly in slot order per vertex (`PointCloudUniforms` = 640 bytes, 8 × 64-byte `ModifierSlotUniform`):
    1. `Decimate`: drops points deterministically by `seed_01`, preserving silhouettes via `edge_preserve * edge`.
    2. `Morph`: quintic-eased A → B interpolation with `stagger_mode` (`Uniform`, `DepthNearToFar`, `DepthFarToNear`, `RadialOut`, `Luminance`, `Noise`), `z_arc`, `swirl_rad`, and mid-transition desaturation (`mid_desaturation`, `mid_tint_rgb`, `mid_brightness`, `color_return_start`).
    3. `Leak`: edge-biased looping ember particles flowing along `direction_cv` with 3D curl turbulence, `fade_out`, and `endpoint_lock` (default `true` so endpoints sit cleanly on the source photo/Hybrid cut frame).
    4. `Noise`: organic 3D trig-potential curl noise (`motion_envelope` defaults to `MidTransitionBell`, including partial JSON deserialization).
    5. `Wind`: directional gust + curl turbulence sweep (`motion_envelope` defaults to `MidTransitionBell`).
- **Four built-in presets (`builtin_point_cloud_presets`):**
  - `Depth Desat Morph` (default; `SpatialGrid`, `500k` points, `8°` arc, `SoftSolid`, `mid_desaturation = 0.78`, `endpoint_lock = true`, with the `Leak` slot shipping disabled via `enabled: false`), `Heritage Leak`, `Curl Dissolve`, and `Color Stream`.

## Path 1 ↔ Path 2 Seam Invariants & Shared Preset Store

- **`effects.json` lossless bookend schema:**
  - Both Python ([schema.py](../../../splat_studio/scene_effects/schema.py)) and Rust ([hybrid_types.rs](../../../desktop/crates/splat-render/src/hybrid_types.rs)) parse and serialize `intro_mode` (`none | photo | point_cloud | photo_to_point_cloud`), `outro_mode` (`none | photo | point_cloud`), `photo_to_cloud_s` (`0.2..6.0`, default `1.0`), `point_cloud_preset` (default `"Depth Desat Morph"`), and `point_cloud_continuous_leak` (`bool`, default `false`).
  - Legacy `enabled` / `outro_enabled` flags are preserved untouched during deserialization (not overwritten from `intro_mode` / `outro_mode` when parsing) and serve as fallback when `intro_mode` / `outro_mode` is unset, empty, or invalid; interactive UI mode changes in `video_panel.rs` keep them synchronized so bridge rewrites (`auto_lights`, `auto_water`, `save_effects`) never strip Desktop bookend configuration.
- **Exact `endpoint_lock` & continuous-leak override:**
  - When `point_cloud_continuous_leak` is `false` (default), Path 1 passes `endpoint_lock_override: Some(true)` so `Leak` embers vanish cleanly at the exact photo/Hybrid cut frame. Checking **Continuous Leak** overrides to `Some(false)` so embers keep drifting across the seam.
- **Home return legs (`CameraMotionSampler::evaluate_at_time_with_home_return`):**
  - Non-returning Hybrid 3D paths (`OneWay`, `KenBurns`, custom keyframe splines) smoothly blend toward `self.home` across `PointCloud` intro/outro fade windows via `home_return_weight`, guaranteeing zero camera jump at the bookend frame.
- **No Hybrid bleed during `Photo → Cloud`:**
  - `composite_bookend_layers_rgba` composes Photo and Point Cloud weights cleanly without leaking the underlying Hybrid frame when `photo_alpha + point_cloud_alpha == 1.0`.
- **Path 2 Home-locked transition camera (`evaluate_transition_camera_pose`):**
  - Always pins `[0, 0, 0]` looking at `[0, 0, 3.0]` with exact `fov_a` at `progress == 0.0` and exact `fov_b` at `progress == 1.0`, adding a smooth sine-bell yaw/pitch arc (`camera_arc_deg`, `0..25°`) peaking at `progress == 0.5`.
- **Shared JSON preset store (`PointCloudPresetStore`):**
  - Saves custom presets atomically under `<data_dir>/point_cloud_presets/<slug>.json` (blocking path traversal, colons, empty names, and Windows reserved device names; enforcing `<= 8` modifier slots). Built-ins cannot be deleted, and both Path 1's **PC Preset** picker and Path 2's **Preset** bar read the same merged list.

## UI, Controls & Shortcuts (`desktop/crates/splat-app/`)

- **Top bar & shortcuts:** Tab `Point Cloud` (shortcut `5`, blocked with modifiers). `Space` toggles playback in `ViewTab::PointCloud`; `R` resets camera to Home. Drag-and-drop populates Slot A if empty, otherwise Slot B. LeftDock source and Saved Scenes rows provide quick **A** / **B** assignment buttons.
- **Path 2 Right Inspector ([point_cloud_panel.rs](../../../desktop/crates/splat-app/src/ui/point_cloud_panel.rs)):**
  - **Point Cloud Inputs:** Slot A (required) and Slot B (optional — empty for **Single Cloud Mode**), per-slot model provenance badge (`MoGe-3 CUDA` / `MoGe-2 Local`), aspect-mismatch warning (`> 2%`), and clear Slot B button.
  - **Preset:** Dropdown merging built-in and custom presets, plus **Save Preset** / **Delete** (shared with Hybrid 3D bookends).
  - **Pairing & Camera:** Pairing strategy dropdown, point budget slider (`100k–1M`, `50k` step), and Camera Arc (`0–25°`).
  - **Point Style:** `Soft Solid | Additive Glow` toggle, Size (Radius) (`0.5–12.0 px` half-extent at 1080p reference height), Motion Size (`0.5–3.0×`), Softness (`0.0–1.0`), Bokeh Near (`0.0–2.0`), Glow Boost (`0.2–3.0`, shown in `Additive Glow`), and Background sRGB color picker.
  - **Modifiers (`N/8`):** `+ Add` (`Morph`, `Leak`, `Noise`, `Wind`, `Decimate`), per-slot enable toggle, reorder up/down, delete, `Endpoint Lock`, and `Always | Mid-Bell` envelope toggles.
- **Path 2 Timeline HUD ([viewport_stage.rs](../../../desktop/crates/splat-app/src/ui/viewport_stage.rs)):**
  - Wraps responsively inside narrow stage widths (`horizontal_wrapped`) with Play/Pause (`Space`), progress scrubber, timestamp readout, **Reset to Home** (`R`), `Dur` (`0.5–20.0 s`), `Hold A` / `Hold B` (`0.0–5.0 s`), FPS (`24 | 30 | 60`), Resolution (`1080p | 1440p | 4K`), Aspect (`Match A | Match B | 16:9 | 9:16 | 4:3 | 1:1`), and **Export Transition MP4**.
- **Path 1 Hybrid Bookend Controls ([video_panel.rs](../../../desktop/crates/splat-app/src/ui/video_panel.rs)):**
  - **Intro Mode** (`None | Photo | Point Cloud | Photo → Cloud`), **Photo → Cloud** dissolve duration, **Outro Mode** (`None | Photo | Point Cloud`), **PC Preset** selector (reads shared `PointCloudPresetStore`), and **Continuous Leak** checkbox (unchecked locks all modifiers on Path 1 cut frames via `endpoint_lock_override: Some(true)`; checked honors animated leak/noise at the cut). `Photo` and `Photo → Cloud` disable cleanly when no source photo is available. Live Hybrid preview reads the shared `<data_dir>/point_clouds/` cache (`point_cloud_cache_dir`), falls back to autosave `source.*` when `active_photo_path` is absent or non-image, re-probes non-`m3` caches when an export finishes or a new preview starts, skips point-cloud rendering when occluded by an opaque photo (`has_photo && photo_alpha >= 1.0 - 1e-4`), and applies `point_cloud_alpha` directly when `has_photo == false`.

## Failure & Fallback Modes

- **Python bridge offline or returns corrupt/truncated `MGP1`:** Desktop transparently falls back to local `moge2.onnx` (`MoGe-2 Local` badge) whenever local ONNX weights are available; if `m3` is already cached on disk, it is reused offline without hitting the network.
- **Corrupt `.mgp1` cache entry:** `lookup_cached_mgp1` skips invalid files cleanly so extraction recovers without panicking or uploading NaNs.
- **Empty or non-positive depth (e.g., uniform black/sky frame):** Both Python `PointCloudExtractor.extract` and Rust `normalize_point_cloud` reject invalid clouds with typed errors (`400` HTTP / `CoreError::InvalidInput`) instead of dividing by zero.
- **Missing `source_path` on imported Hybrid scenes:** Path 1 checks autosave `source.*` first, then falls back to `preview_photo` with a non-fatal warning, failing cleanly only when all three are absent.
- **Mismatched or missing custom preset name during Path 1 export:** `resolve_preset_by_name` falls back cleanly to `PointCloudPreset::default()` (`"Depth Desat Morph"`), and worker preset validation rejects mismatched supplied presets.
- **Frontend isolation:** Zero changes are made to `frontend/` or `web/`.
