# WebGL 2 Viewer (`SPV1`), Splat Import & Looping MP4 Export

Verified against: `b06eb85`

## Purpose

The interactive **WebGL 2** viewer (`web/viewer.js`, `web/sort_worker.js`) delivers real-time SuperSplat-parity Gaussian Splatting playback across all reconstruction modes (`Focus`, `360°`, `Full Scene`, and imported files), preserving full metric precision and Spherical Harmonics degrees `0..3`. It pairs with the compact GPU-ready **`SPV1`** streaming format (`splat_studio/viewer_pack.py`), direct `.ply`/`.splat`/`.spv1` scene import (`POST /api/scenes/import`), and guaranteed **H.264 MP4** looping orbit video export (`web/video_export.js`, `splat_studio/layered/video.py`).

## End-to-End Architecture & Data Flow

### 1. `SPV1` Streaming Format (`splat_studio/viewer_pack.py`)

- **Header:** 64-byte binary header encoding splat count, SH degree (`0..3`), `ewa_filter`, `tex_width=2048`, optional `subject_splats` prefix count, and camera/framing metadata.
- **Texture Payload:**
  - `posTex` (`RGBA32F`): metric XYZ position and opacity.
  - `geomTex` (`RGBA32UI`): FP16 log-scales, unbounded DC color, and smallest-3 `uint32` quaternion encoding.
  - `shTex0..2` (optional, `uint8` quantized): per-band SH degrees `1..3` transposed from channel-major `.ply` (`f_rest_0..44`) to basis-major GPU order.
- **Budget & Layer Preservation:** Importance-weighted capping above `SPLAT_VIEW_SPLATS` (default `2,500,000`) while keeping contiguous `[subject_slice, bg_slice]` prefixes intact for `Subject 360°`.
- **Compatibility:** Legacy 32-byte `.splat` (`GET /api/jobs/{id}/scene`) remains available as a download and automatic viewer fallback when `SPV1` is unavailable.

### 2. Unified WebGL 2 Renderer & Off-Thread Sorter (`web/viewer.js`, `web/sort_worker.js`)

- **Lazy SH Shaders:** Compiles GLSL ES 3.00 shaders for the scene's actual SH degree `0..3` on demand. SH helper locals are scoped inside `{ ... }` with `sh*` prefixes to prevent collisions with `main()` covariance variables (`a0`, `d0`).
- **EWA Anti-Aliasing & Rasterization:** Smallest-3 quaternion decoding, EWA Jacobian tangent clamping (`±1.3 * halfFov`), Mip-Splatting EWA opacity compensation (`sqrt(detOrig / detBlur)` with `ewa_filter=0.3` for `gs-refine` and `0.15` for MoGe-3 lifted scenes), tight per-splat `3.33σ` circular quads with `highp` fragment blending, screen-space frustum culling, and DPR cap `2`.
- **Off-Thread Counting Sort (`web/sort_worker.js`):**
  - Runs 16-bit counting sort in a Web Worker across **all modes** (`tilt`, `360`, `free`).
  - Switches to camera-relative IEEE-754 float32 log-depth sorting with behind-camera near-plane culling in `Free 3D` mode.
  - Guards stale worker replies with monotonic `sortEpoch` / `inFlightEpoch` + `pendingSort` coalescing, falls back permanently to synchronous `sortSync()` after `worker.onerror`, and sorts synchronously during MP4 export for deterministic frames.
- **Navigation Modes (`#camera-mode-toggle`):**
  - **`Framed`:** Bounded tilt (`9°` default, or `scene.max_tilt_deg`) with cursor-anchored lens zoom (`0.5×–4.0×`) and 2D pan (`Shift`+drag, right/middle-drag, pinch), or 360° turntable orbit (`±75°` pitch) with smooth background auto-fade across `|yaw| ∈ [75°, 105°]` and `Scene | Subject only` slicing.
  - **`Free 3D`:** Zero-jump transition preserving the active framed pose, unlocking unrestricted `360° / ±89°` orbit, true 3D dolly, 3D pan, and `WASD`/arrow navigation.

### 3. Splat Import (`POST /api/scenes/import`)

- Streams uploaded `.ply`, `.splat`, or `.spv1` files up to `1.5 GB` (`?filename=...`) via the **Import splat** button or drag-and-drop.
- `.ply` files are converted to `SPV1` via `import_ply_to_spv1` (`allow_negative_z=True`, distance-safe importance capping):
  - Uses embedded Splat Studio `intrinsic` / `image_size` metadata when present.
  - Infers monocular telephoto FOV framing for positive-Z camera-space `.ply` files.
  - Initializes world-space `Free 3D` orbit framing for arbitrary negative-Z scenes.
- `.splat` and `.spv1` files are validated with `inspect_splat_file` / `inspect_spv1_file` and served directly without re-packing.
- Disables the `Photo` view toggle when no source photograph exists and shows a placeholder `.splat-thumb` icon in the source list.

### 4. Guaranteed H.264 Looping MP4 Export (`web/video_export.js`, `splat_studio/layered/video.py`)

- Generates a seamless 4-second elliptical parallax orbit (`loopOrbitAngles`) for tilt scenes, or a 6-second 360° turntable (`turntableOrbitAngles`) when `orbit_mode === "360"`.
- Always targets H.264 `.mp4` through a 3-tier fallback chain:
  1. **WebCodecs `VideoEncoder` + `mp4-muxer`** (primary; validates `chunksReceived > 0` and non-empty `meta.decoderConfig.description` before finalizing).
  2. **Native `MediaRecorder` MP4** (where supported by the browser).
  3. **Server-side `ffmpeg` transcode** (`POST /api/video/mp4`, `<= 64 MB` WebM upload -> `libx264`, `yuv420p`, `+faststart`).
- Saves and restores active camera/zoom state around export so the interactive view is undisturbed.

## Key Invariants & Edge Cases

- `GET /api/jobs/{id}/viewer` streams `SPV1` directly with atomic temp-file writes; `DELETE /api/jobs/{id}` cleans up `.spv1`, `.splat`, `.pt`, `.ply`, and hybrid directories.
- `web/video_export.js` catches Firefox-style WebCodecs failures missing AVC `decoderConfig.description` and falls back transparently to `MediaRecorder` + `/api/video/mp4`.
- `max_import_bytes` (`1.5 GB`) is reported by `GET /api/status`.

## Controls, API & Environment Variables

- **UI:** **Import splat**, **Framed | Free 3D**, **Scene | Subject only**, zoom controls (`- / 100% / +`), **Phone motion**, **Reset view**, **Expand preview**, **Download preview (.splat)**, **Download PLY**, **Download loop video**.
- **API:** `GET /api/jobs/{id}/viewer`, `GET /api/jobs/{id}/scene`, `POST /api/scenes/import?filename=...`, `POST /api/video/mp4`.
- **Env vars:** `SPLAT_VIEW_SPLATS` (default `2500000`).

## Fallbacks & Failure Modes

- Missing `SPV1` falls back automatically to the legacy 32-byte `.splat` renderer path.
- Worker errors trigger permanent synchronous `sortSync()` fallback without dropping the scene.
- Missing `ffmpeg` on `PATH` only affects Tier 3 video transcoding (browsers without WebCodecs H.264 or native MP4 `MediaRecorder`).
