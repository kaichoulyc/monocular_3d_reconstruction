# Native Rust `wgpu` Viewer (`SPV1`), Splat Import & MP4 Export

Verified against: `b558135`

## Purpose

The native Rust **`wgpu` viewer** (`desktop/crates/splat-render/`) delivers real-time SuperSplat-parity Gaussian Splatting playback across all reconstruction modes (`Focus`, `Full Scene`, and imported files), preserving full metric precision and Spherical Harmonics degrees `0..3`. It operates purely on the compact GPU-ready **`SPV1`** format (`splat_studio/viewer_pack.py` and `splat-core/src/spv1.rs`), pairs with direct `.ply`/`.splat`/`.spv1` scene import (`POST /api/scenes/import` or local `ply_import.rs`), and exports hardware-accelerated **H.264 MP4** videos via **`splat-video`** (Windows Media Foundation / macOS AVFoundation/VideoToolbox).

## End-to-End Architecture & Data Flow

### 1. `SPV1` Streaming Format (`splat_studio/viewer_pack.py`, `desktop/crates/splat-core/src/spv1.rs`)

- **Header:** 64-byte binary header encoding magic `SPV1`, version `1`, splat count, SH degree (`0..3`), `ewa_filter`, `tex_width=2048`, flags (`ANTIALIASED`, `METRIC`), and camera/framing metadata.
- **Texture Payload:**
  - `posTex` (`RGBA32F`): metric XYZ position and opacity.
  - `geomTex` (`RGBA32UI`): FP16 log-scales, unbounded DC color, and smallest-3 `uint32` quaternion encoding.
  - `shTex0..2` (optional, `uint8` quantized): per-band SH degrees `1..3` transposed from channel-major `.ply` (`f_rest_0..44`) to basis-major GPU order.
- **Budget:** Importance-weighted capping above `SPLAT_VIEW_SPLATS` (default `2,500,000`, `MAX_COMPOSED_SPLATS = 4,000,000` for Hybrid compositing).
- **Zero-copy sharing:** `splat-app` holds `Arc<Spv1Scene>` shared directly between `splat-render` and `splat-video`.

### 2. Unified `wgpu` Renderer & Async Sorter (`splat-render/src/{renderer,sort,camera,shader.wgsl}`)

- **Split Storage Buffers:** Splits `SPV1` buffers into chunks `<= 40 MB` each so large `2.5M`-splat scenes stay well under WebGPU/DX12/Metal storage binding limits.
- **EWA Anti-Aliasing & Rasterization:** Smallest-3 quaternion decoding, EWA Jacobian tangent clamping (`±1.3 * half_fov`), Mip-Splatting EWA opacity compensation (`sqrt(detOrig / detBlur)` with `ewa_filter=0.3` for `gs-refine` Full-SH scenes; automatically overridden via `effective_ewa_and_aa` for unoptimized MoGe-3 lifted Focus/fallback scenes so dense sub-pixel FG splats stay solid), tight `3.33σ` circular quads, SH degrees `0..3`, and sRGB-target awareness (`target_is_srgb` → `srgb_to_linear`).
- **Water Animation Integration:** Optional `layer_flags_buf` (`@group(0) @binding(7)`) and `flow_tex`/`flow_samp` (`@group(0) @binding(8..9)`) animate masked water splats (`calm_lake`, `rippling_river`, dual-phase `waterfall_cascade`) without perturbing static `layer_flag == 1u` object splats.
- **Async Counting Sort (`sort.rs`):** Background IEEE-754 float32 log-depth 65k-bucket counting sort with single-flight pose coalescing, generation counters (`clear_scene()` bumps generation and resets to an empty `Arc`), and a cached `egui::Context::request_repaint()` wake callback.
- **Navigation Modes (`camera.rs`):**
  - **`Framed`:** Bounded tilt (`9°` default, or `scene.max_tilt_deg`) with cursor-anchored lens zoom (`0.5×–4.0×`) and 2D pan.
  - **`Free 3D`:** Zero-jump transition preserving the active framed pose, unlocking unrestricted 360° / `±89°` orbit, true 3D dolly, 3D pan, `dt`-scaled `WASD`/`QE`, `AxisPreset` views, and smooth fly-to.

### 3. Splat Import (`POST /api/scenes/import`, `splat-core/src/ply_import.rs`)

- Imports `.ply`, `.splat`, or `.spv1` files (up to `1.5 GB` via backend, or directly offline in `splat-app` via `ply_import.rs` / `spv1.rs`).
- Converts `.ply` to `SPV1` preserving embedded Splat Studio `intrinsic`/`image_size` metadata when present, inferring monocular telephoto FOV framing for positive-Z camera-space clouds, or defaulting to world-space `Free 3D` orbit framing for negative-Z scenes.
- Disables the `Photo` tab when no source photograph exists (`is_supported_image_path` / `has_photo()`).

### 4. Native H.264 MP4 Export (`splat-video/src/{lib,camera_path,mf_writer,avf_writer}`)

- **Dual Source Support (`Export Source: Hybrid 3D | 3D Splat`):** Defaults to **Hybrid 3D** when a hybrid bundle exists; otherwise exports **3D Splat** directly from `Spv1Scene`.
- **Smooth C2 Custom Keyframe Path (`camera_path.rs`):**
  - Globally **C2-continuous uniform cubic B-spline** solved in `O(n)` via Thomas (natural open paths with reflected phantom endpoints) and Sherman-Morrison (periodic closed loops).
  - **Path Smoothness** (`0–100%`) blends control points while pinning Keyframe #1 and #N (including the closed-loop seam).
  - Combined **translation + viewing-angle + FOV arc-length parameterization** prevents rotation whips on pans/zooms.
  - **One-way** mode maps frames evenly across `[0, total_duration_s]` so the final frame hits `u == 1.0`.
- **Additive Holds & Photo Overlay Fade:**
  - **Start Hold** / **End Hold** extend duration additively (`Total = Start Hold + Motion + End Hold`) while lights, water, mist, and wind sway keep animating smoothly.
  - **Photo → Scene Fade** composites the bilinear cover-fit source photograph onto every frame with configurable Intro/Outro fades (`evaluate_overlay_opacity`, `fit_photo_overlay_rgba`).
- **Platform & FFmpeg Encoders (`1080p` / `1440p` / `4K`, `24` / `30` / `60 fps`, `VideoQuality::{Standard, High, Master}`):**
  - Proportional even-pixel dimension scaling (`resolve_export_dimensions`), atomic `<stem>.tmp.mp4` write-and-rename (`TempFileGuard`), and DaVinci-Resolve-safe 8-bit `yuv420p` High Profile Rec.709 output.
  - **Primary (`ffmpeg_writer.rs`):** Streams RGBA frames to `ffmpeg` (`SPLAT_FFMPEG_PATH` override or `PATH`, probing `libx264`) with `-profile:v high -pix_fmt yuv420p`, `scale` + `setparams` + `-x264-params` Rec.709 metadata, `-movflags +faststart`, and CRF `18` (`Standard`, `medium`) / `15` (`High`, `medium`) / `12` (`Master`, `slow`).
  - **Fallback (`mf_writer.rs` / `avf_writer.rs`):** When `ffmpeg` is unavailable or fails, falls back cleanly to Windows Media Foundation (`IMFSinkWriter` requesting `eAVEncH264VProfile_High`, BT.709 matrix/primaries/transfer, and `MFNominalRange_16_235`, with frame-0 software retry) or macOS `AVAssetWriter` + VideoToolbox, scaling bitrate by resolution, FPS, and `VideoQuality` up to `MAX_H264_BITRATE_BPS = 120_000_000` (`120 Mbps`).
  - **Path 1 & Path 2 3DGS Morph Integration:** `export_hybrid_mp4_with_bookends` and `export_point_cloud_mp4` drive `SplatMorphRenderer` (`splat_morph.wgsl`) for Option 1 Sharp 3DGS + Living Edge Leak bookends and Transition Studio MP4 exports.

## Key Invariants & Edge Cases

- `splat-render` and `splat-video` operate purely on `Spv1Scene` (the legacy raw `.splat` renderer/video path was retired in `92687a8`).
- `GET /api/jobs/{id}/viewer` streams `SPV1` directly with atomic temp-file writes; `DELETE /api/jobs/{id}` cleans up `.spv1`, `.splat`, `.pt`, `.ply`, and hybrid directories.
- `project_splat_path_overlay` uses column-major `Mat3::to_cols_array_2d()` OpenCV projection and splits polylines across culled (`z <= 0.05`) samples.
- `AppState::hybrid_render_snapshot` omits stale `item_overrides` while `needs_reload` is `true`, and `HybridRenderSnapshot::effects` is `Option<SceneEffects>` so cold exports preserve newly loaded `effects.json`.

## Controls, API & Environment Variables

- **UI (`splat-app`):** **`Photo | Mask | 3D Splat | Hybrid 3D`** tabs (`1–4`), **Photo** / **Splat** / **Folder** buttons, **Saved scenes** list, **Framed | Free 3D**, zoom controls, **Photo Overlay** (`0–100%`, `C`), **Reset** (`R`), **Zen mode** (`Z`), **Shortcuts** (`?`), **Appearance** accent/theme switcher, **Camera Motion & Video Export** panel (`video_panel.rs`).
- **API:** `GET /api/jobs/{id}/viewer`, `GET /api/jobs/{id}/scene`, `POST /api/scenes/import?filename=...`, `POST`/`GET /api/jobs/{id}/scene.ply`.
- **Env vars:** `SPLAT_VIEW_SPLATS` (default `2500000`).

## Fallbacks & Failure Modes

- On Windows N installations lacking Media Foundation H.264 codecs, `splat-video` returns `VideoError::MediaFeaturePackMissing` without interrupting viewing or `.ply`/`.splat` downloads.
- On Windows, parallel `wgpu`/DX12 runs of `splat-render/tests/camera_and_offscreen.rs` can occasionally hit a transient `0xc0000005` access violation; re-run with `-- --test-threads=1` if encountered.
