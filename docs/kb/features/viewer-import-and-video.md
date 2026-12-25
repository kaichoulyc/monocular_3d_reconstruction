# WebGL 2 Viewer (`SPV1`), Splat Import & Looping MP4 Export

Verified against: `bef5b08` (+ C2 custom path smoothing, additive holds & photo overlay transition)

## Purpose

The interactive **WebGL 2** viewer (`web/viewer.js`, `web/sort_worker.js`) delivers real-time SuperSplat-parity Gaussian Splatting playback across all reconstruction modes (`Focus`, `Full Scene`, and imported files), preserving full metric precision and Spherical Harmonics degrees `0..3`. It pairs with the compact GPU-ready **`SPV1`** streaming format (`splat_studio/viewer_pack.py`), direct `.ply`/`.splat`/`.spv1` scene import (`POST /api/scenes/import`), and guaranteed **H.264 MP4** looping orbit video export (`web/video_export.js`, `splat_studio/layered/video.py`).

## End-to-End Architecture & Data Flow

### 1. `SPV1` Streaming Format (`splat_studio/viewer_pack.py`)

- **Header:** 64-byte binary header encoding splat count, SH degree (`0..3`), `ewa_filter`, `tex_width=2048`, and camera/framing metadata.
- **Texture Payload:**
  - `posTex` (`RGBA32F`): metric XYZ position and opacity.
  - `geomTex` (`RGBA32UI`): FP16 log-scales, unbounded DC color, and smallest-3 `uint32` quaternion encoding.
  - `shTex0..2` (optional, `uint8` quantized): per-band SH degrees `1..3` transposed from channel-major `.ply` (`f_rest_0..44`) to basis-major GPU order.
- **Budget:** Importance-weighted capping above `SPLAT_VIEW_SPLATS` (default `2,500,000`).
- **Compatibility:** Legacy 32-byte `.splat` (`GET /api/jobs/{id}/scene`) remains available as a download and automatic viewer fallback when `SPV1` is unavailable.

### 2. Unified WebGL 2 Renderer & Off-Thread Sorter (`web/viewer.js`, `web/sort_worker.js`)

- **Lazy SH Shaders:** Compiles GLSL ES 3.00 shaders for the scene's actual SH degree `0..3` on demand. SH helper locals are scoped inside `{ ... }` with `sh*` prefixes to prevent collisions with `main()` covariance variables (`a0`, `d0`).
- **EWA Anti-Aliasing & Rasterization:** Smallest-3 quaternion decoding, EWA Jacobian tangent clamping (`±1.3 * halfFov`), Mip-Splatting EWA opacity compensation (`sqrt(detOrig / detBlur)` with `ewa_filter=0.3` for `gs-refine` Full-SH scenes; automatically disabled with `ewa_filter=0.1` for unoptimized MoGe-3 lifted `layered` and SH-0 `full` fallback scenes — including existing autosaves — so dense sub-pixel FG splats stay solid), tight per-splat `3.33σ` circular quads with `highp` fragment blending, screen-space frustum culling, and DPR cap `2`.
- **Off-Thread Counting Sort (`web/sort_worker.js`):**
  - Runs 16-bit counting sort in a Web Worker across **all modes** (`tilt` and `free`).
  - Switches to camera-relative IEEE-754 float32 log-depth sorting with behind-camera near-plane culling in `Free 3D` mode.
  - Guards stale worker replies with monotonic `sortEpoch` / `inFlightEpoch` + `pendingSort` coalescing, falls back permanently to synchronous `sortSync()` after `worker.onerror`, and sorts synchronously during MP4 export for deterministic frames.
- **Navigation Modes (`#camera-mode-toggle`):**
  - **`Framed`:** Bounded tilt (`9°` default, or `scene.max_tilt_deg`) with cursor-anchored lens zoom (`0.5×–4.0×`) and 2D pan (`Shift`+drag, right/middle-drag, pinch).
  - **`Free 3D`:** Zero-jump transition preserving the active framed pose, unlocking unrestricted 360° / `±89°` orbit, true 3D dolly, 3D pan, and `WASD`/arrow navigation.

### 3. Splat Import (`POST /api/scenes/import`)

- Streams uploaded `.ply`, `.splat`, or `.spv1` files up to `1.5 GB` (`?filename=...`) via the **Import splat** button or drag-and-drop.
- `.ply` files are converted to `SPV1` via `import_ply_to_spv1` (`allow_negative_z=True`, distance-safe importance capping):
  - Uses embedded Splat Studio `intrinsic` / `image_size` metadata when present.
  - Infers monocular telephoto FOV framing for positive-Z camera-space `.ply` files.
  - Initializes world-space `Free 3D` orbit framing for arbitrary negative-Z scenes.
- `.splat` and `.spv1` files are validated with `inspect_splat_file` / `inspect_spv1_file` and served directly without re-packing.
- Disables the `Photo` view toggle when no source photograph exists and shows a placeholder `.splat-thumb` icon in the source list.

### 4. Unified High-Quality H.264 MP4 Export (`hybridVideoExport.js`, `cameraPath.js`, `video_export.js`, `splat_studio/layered/video.py`)

- **Default Target = Hybrid 3D:** Clicking **Export Hybrid MP4** in the left dock or **Export MP4** in `Effects & FX` renders directly from `HybridEngine` (GLB meshes, instanced swaying props, animated lights/halos/cones, GPU water flow, and drifting mist) whenever a hybrid bundle is available. When both exist, users can toggle **Source: Hybrid 3D | 3D Splat**.
- **Deterministic Offline SparkJS Stepping:** Pauses live `requestAnimationFrame`, hides UI/debug overlays (`selectedHelper`, `hoverHelper`, `cameraPathGroup`, `lightFx.selectRing`), resizes the drawing buffer cleanly via `renderer.setSize(w, h, false)` at `pixelRatio = 1`, sets `spark.autoUpdate = false` with zero sort pauses, awaits `spark.update({ scene, camera })` for every exact frame pose/timestamp, and restores live state in `finally`.
- **Immersive Camera Motion (`frontend/src/engines/cameraPath.js`):**
  - **Auto Presets:** `Subtle Drift` (default), `Living Still`, `Slow Push-In`, `Gentle Arc`, and `Ken Burns`, scaled by **Motion Intensity** (`0–100%`, default `35%`) and **Motion** duration (`4s / 6s / 8s / 10s / 12s`, default `6s`).
  - **Smooth C2 Custom Keyframe Path:** Capture `{ position, target, fov }` keyframes from the 3D viewport, toggle **Ping-Pong | Closed Loop | One-Way** modes, tune **Path Smoothness** (`0–100%`, default `50%`), preview the 3D spline + markers in the viewport, jump/overwrite/reorder/delete keyframes, insert Home view as `#1` for photo alignment, and persist `camera_motion` in `hybrid/effects.json`. Uses a globally **C2-continuous uniform cubic B-spline** (Thomas natural / Sherman-Morrison periodic control-point solver blended smoothly from exact interpolation toward raw control points with endpoints strictly pinned across all smoothness levels, including the `Closed Loop` seam) and **combined translation + viewing-angle + FOV arc-length parameterization** so turns and pans glide smoothly without acceleration kicks or rotation whips.
  - **Configurable Additive Start & End Holds:** **Start Hold** (`0.0–5.0s`) and **End Hold** (`0.0–5.0s`) extend video length additively (`Total = Start Hold + Motion + End Hold`, shown live as a `Total Xs` badge). Scene effects (lights, water flow, mist, swaying props) continue animating seamlessly over `Total` duration while the camera rests, and hold entry/exit ease smoothly with zero velocity/acceleration (`smootherstep`).
  - **Smooth Photo Overlay-to-Scene Transition:** Toggle **Photo → Scene Fade** (requires source photo) with configurable **Intro Fade** (`0.2–4.0s`, default `1.2s`) and optional **Outro Fade to Photo** (`0.2–4.0s`, default `1.2s`). Holds the crisp aligned photo while `Start Hold > Intro Fade` (dissolving cleanly while stationary before camera motion begins) or fades immediately when `Start Hold <= Intro Fade`, with symmetric Outro timing. Composited via a reusable vertical-FOV-aligned 2D canvas across Hybrid 3D WebCodecs High, Hybrid 3D Server FFmpeg Ultra CRF 14, and 3D Splat exports, and previewed live in the viewport via direct DOM opacity updates (zero React re-render overhead).
- **Two Quality Tiers (`1080p` / `1440p` / `4K`, `24` / `30` / `60 fps`):**
  1. **High (WebCodecs H.264 High Profile + `mp4-muxer`):** Probes Levels `5.2 / 5.1 / 4.2 / 4.0` (`avc1.640034`..`avc1.42E01F`) with resolution- and FPS-scaled bitrates (`~24 Mbps` @ 1080p30, `~60 Mbps` @ 4K30).
  2. **Ultra (Server FFmpeg `libx264 -crf 14 -preset slow`):** Streams lossless PNG frames to `POST /api/video/sessions` -> `PUT .../frames/{index}` -> `POST .../finalize` (with cancelable `DELETE .../sessions/{id}`) for clean dark-scene gradients without hardware-encoder banding.
  3. **Fallback Transcode (`POST /api/video/mp4`):** Up to `256 MB` WebM -> `libx264 -crf 15 -preset medium -pix_fmt yuv420p -movflags +faststart`.
- Saves and restores active camera/zoom/export state around export so the interactive view is undisturbed.

## Key Invariants & Edge Cases

- `GET /api/jobs/{id}/viewer` streams `SPV1` directly with atomic temp-file writes; `DELETE /api/jobs/{id}` cleans up `.spv1`, `.splat`, `.pt`, `.ply`, and hybrid directories.
- `web/video_export.js` catches Firefox-style WebCodecs failures missing AVC `decoderConfig.description` and falls back transparently to `MediaRecorder` + `/api/video/mp4`.
- `max_import_bytes` (`1.5 GB`) is reported by `GET /api/status`.

## Controls, API & Environment Variables

- **UI:** Unified **`Photo | Mask | 3D Splat | Hybrid 3D`** mode bar, **Photo** / **Splat** / **Folder** (autosave) source buttons, **Saved scenes** list, **Framed | Free 3D**, zoom controls (`- / 100% / +`), **Photo Overlay** (`0–100%`, `C` toggles `50%`), **Phone motion**, **Reset** (`R`), **Zen mode** (`Z`), **Shortcuts** (`?`), **Appearance** accent/theme popover, **Download .splat**, **Download .ply**, **Export Hybrid MP4 / Export Loop MP4** (with cancelable progress), plus the **`Camera Motion` & `Video Export`** section inside `Effects & FX`.
- **API:** `GET /api/jobs/{id}/viewer`, `GET /api/jobs/{id}/scene`, `POST /api/scenes/import?filename=...`, `POST /api/video/mp4`, `POST /api/video/sessions`, `PUT /api/video/sessions/{id}/frames/{idx}`, `POST /api/video/sessions/{id}/finalize`, `DELETE /api/video/sessions/{id}`.
- **Env vars:** `SPLAT_VIEW_SPLATS` (default `2500000`).

## Fallbacks & Failure Modes

- Missing `SPV1` falls back automatically to the legacy 32-byte `.splat` renderer path.
- Worker errors trigger permanent synchronous `sortSync()` fallback without dropping the scene.
- Missing `ffmpeg` on `PATH` only affects Tier 3 video transcoding (browsers without WebCodecs H.264 or native MP4 `MediaRecorder`).
