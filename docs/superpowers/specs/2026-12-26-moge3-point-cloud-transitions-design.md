# MoGe-3 Point-Cloud Presentation & Transitions (Desktop App Only)

Date: 2026-12-26
Status: Draft — Pending User Approval
Scope: Native Rust Desktop App (`desktop/`) + Local Python/CUDA Bridge (`splat_studio/`)
Out of Scope: Web UI (`frontend/`, `web/` — strictly untouched), 3D Earth Globe finale (separate follow-up project)

---

## 1. Intent & Why

The user produces multi-photo showcase videos assembled in an external video editor (NLE). Each photograph already has an animated **Hybrid 3D** scene (camera motion, lights, water flow, wind sway), and the user wants a distinctive, cinematic way to present and connect those photos using **MoGe-3 3D point clouds**:

1. **Path 1 — Per-Photo Scene Clip (Hybrid 3D + Point-Cloud Bookends):**
   `[Photo →] 3D Point Cloud → Animated Hybrid 3D Scene → Return to Base Pose → 3D Point Cloud`
   Each Hybrid 3D clip begins from the photo or its resting 3D point cloud, plays the animated 3D sequence, returns cleanly to the Home (base) camera pose, and transitions back into the photo's full 3D point cloud at the end.
2. **Path 2 — Two-Photo Transition Clip (A → B Point-Cloud Morph):**
   `Photo A (3D Point Cloud) → Animated 3D Point-Cloud Transition → Photo B (3D Point Cloud)`
   Takes two photos, extracts/reuses their MoGe-3 point clouds, animates the points moving in 3D space from Photo A's structure into Photo B's structure, and exports a standalone H.264 MP4 clip.

The user stitches `Clip A → Transition A→B → Clip B → Transition B→C → ...` in their external video editor.

### Visual Direction & Experimentation Goal

- **First-Iteration Transition Look:** As Photo A's points detach, they desaturate slightly into a luminous, readable cloud so the viewer can clearly watch them shift in 3D space—especially matching the `Z` depth of Photo B—before blooming into Photo B's true colors as they settle.
- **Inspirations:**
  - **KIRI Point Animate (Blender Geometry Nodes):** Modular, non-destructive, stackable modifiers (`Decimate`, `Morph`, `Leak`, `Noise`, `Wind`, `Point Style`) and stylized shading.
  - **TouchDesigner (`FJt2-SSMT0w`) & *Point cloud heritage* (`lxRQTze9rCA`):** Deep `#000000` backdrop, soft glowing circular Gaussian/bokeh dots (near points softly blooming), subtle upward ember-like **"leaking"** particles gently drifting off silhouettes/surfaces on a resting cloud, and progressive curl-noise dispersion.
- **Extensibility First:** Point-cloud motion and styling will be a major area of creative experimentation. The architecture must make adding new modifiers, pairing algorithms, presets, and future morph targets fast and isolated.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Desktop App Only:** All UI, live 60 FPS GPU rendering, and H.264 MP4 export live in `desktop/` (`splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`), backed by a lightweight single-pass MoGe-3 endpoint on the local Python/CUDA bridge (`splat_studio/`).
- **Invisible Edit Seams (Path 1 ↔ Path 2):** The final frame of Path 1 (and first frame when Intro = Point Cloud) and the start/end frames of Path 2 must match pixel-for-pixel in projection, framing, gamma, dot size, and color when using the same photo and `PointCloudPreset`.
- **60 FPS Live Experimentation:** Real-time viewport scrubbing, camera orbit, live modifier parameter tweaking, and saved JSON presets shared between Path 1 and Path 2.
- **Fast Cached MoGe-3 Extraction:** Single-pass MoGe-3 point clouds (seconds on CUDA, no 3DGS optimization) cached on disk by content hash so iterative experiments incur zero re-inference cost, with transparent offline fallback to local ONNX MoGe-2 (`splat-infer`).
- **Clean Future Hook:** Keep the morph target abstraction generic so a future "collapse cloud into a single glowing point" target plugs in cleanly for the separate 3D Earth globe project.

### Non-Goals
- **No Web UI work** (`frontend/` and `web/` must not be modified).
- **No multi-clip timeline / video editor inside Splat Studio** (clip assembly stays in the user's external video editor).
- **No 3D Earth sphere / GPS pin rendering** in this project.

### Anti-Goals
- Any visible jump in brightness, scale, FOV, dot sharpness, or aspect ratio at the cut between a Path 1 clip and a Path 2 clip.
- Cramming point-cloud morphing, curl-noise leaking, and bokeh glow into the existing SH-3/EWA `SplatRenderer` (`shader.wgsl`), making experimentation slow and fragile.
- Chaotic "TV static / confetti" point pairing where 3D depth structure becomes unreadable.

---

## 3. Constraints

- **Coordinate System:** OpenCV camera space (`+X` right, `+Y` down, `+Z` forward), matching `splat-core`, `SplatRenderer`, and `HybridRenderer`.
- **Standalone Zero-Prerequisite Guarantee:** Desktop app remains usable without Python; when `splat-bridge` is reachable, single-pass MoGe-3 (`microsoft/moge-3-vitl`) is used on CUDA, and when offline, `splat-infer` falls back cleanly to local `moge2.onnx` with a visible status badge (`MoGe-3 CUDA` vs `MoGe-2 Local`).
- **GPU Buffer Limits & sRGB Parity:** Respect `wgpu` buffer binding limits (`min(max_buffer_size, max_storage_buffer_binding_size)` — keeping each per-point storage buffer ≤ 16 bytes/point, i.e. ≤ 16 MB at 1M points), honor `target_is_srgb` linear/sRGB output parity, and keep Windows Media Foundation + macOS AVFoundation H.264 export working identically.
- **Quality & Documentation Gates:** Must pass `ruff`, `mypy`, `pytest`, `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and update `docs/kb/` and `README.md` per `AGENTS.md`.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
| --- | --- | --- | --- |
| **A. Dedicated Native `wgpu` Point-Cloud Engine Shared by Path 1 & Path 2** | Build a dedicated `PointCloudRenderer` + stackable WGSL modifier pipeline in `splat-render`, fed by cached single-pass MoGe-3 clouds from `splat-bridge` (MoGe-2 ONNX fallback). Shared identically by Path 1 bookends and Path 2 transitions. | **Pros:** True 60 FPS live scrubbing/tweaking at ~500k–1M points; guaranteed pixel-exact Path 1 ↔ Path 2 seam; clean, isolated sandbox for adding experimental modifiers and future targets. **Cons:** One new `wgpu` render pipeline to maintain alongside `SplatRenderer`. | **Selected** |
| **B. Extend Existing `SplatRenderer` (`shader.wgsl`)** | Pack MoGe-3 points as `SPV1` splats and add morph/leak math into the main 3DGS shader. | **Pros:** Less initial wgpu boilerplate. **Cons:** `shader.wgsl` already carries SH-3, EWA covariance, water advection, and dynamic lights; per-frame sorting on 1M+ moving particles is heavy and causes sort-popping; hostile to rapid VFX experimentation. | Rejected |
| **C. Python/CUDA Simulation & Frame Streaming** | Run pairing, simulation, and rendering in Python and stream frames/MP4s to Desktop UI. | **Pros:** Fast Python math prototyping. **Cons:** Loses 60 FPS interactive viewport scrubbing; risks projection/gamma/size mismatches against native `wgpu` Hybrid 3D bookends; hard-requires Python even for cached clouds. | Rejected |

*Hybrid refinement adopted within Approach A:* Keep heavy one-time extraction (MoGe-3) in the Python/CUDA bridge (cached on disk), and keep pairing/normalization in fast Rust `splat-core` while all real-time animation, stackable modifiers, and rendering run natively on the GPU in `splat-render`.

---

## 5. System Design

### 5.1 Single-Pass MoGe-3 Point Cloud Extraction & Binary Format (`MGP1`)

1. **Python Bridge Endpoint (`splat_studio/point_cloud.py`, exposed via `POST /api/pointcloud/moge3` in `splat_studio/server.py`):**
   - Accepts multipart/raw image bytes plus query parameters `max_edge` (default `1024`, clamped `256..1536`) and `moge_version` (default `3`, fallback `2`).
   - Loads EXIF-transposed RGB and EXIF-derived focal length (accepting camera MPO/MPF JPEGs via existing `read_image` helpers), resizes preserving aspect ratio to `max_edge`, and runs single-pass full-frame `MoGe3Model` (`microsoft/moge-3-vitl`, reusing `splat_studio/layered/moge3.py` and `foreground.py` without running BiRefNet, LaMa, or 3DGS).
   - **Intrinsics Parity:** Passes EXIF-derived `fov_x` into `MoGe3Model.infer` (and fallback MoGe-2) whenever available, matching `foreground.py`, `moge_post.rs`, and `hybrid/scene.json`'s `camera.fov_y_deg`. Self-recovers focal only when EXIF focal is absent.
   - **VRAM Lifecycle & Queueing:** Runs on `app.state.pool` (single-GPU serialization, avoiding VRAM races against `gs-refine`, `SAM 3`, and `SAM 3D`). Keeps the loaded `MoGe3Model` warm between consecutive point-cloud calls (e.g., Photo A then Photo B) and automatically unloads it before any heavy reconstruction/matting job starts or after an idle timeout (`60s`).
   - Filters invalid/non-finite mask pixels, computes pinhole OpenCV XYZ `(x, y, z)`, surface normals `(nx, ny, nz)`, median depth `center_depth_m`, and a per-pixel **`edge_weight` (`0..1`)** derived from log-depth discontinuity gradient + luminance edge magnitude (so the `Leak` modifier can naturally peel particles off building silhouettes, roof eaves, and crisp foreground edges).
   - Returns compact binary **`MGP1`** bytes (`application/octet-stream`).

2. **`MGP1` Binary Container & Rust Representation (`splat-core::point_cloud`):**
   - **64-byte little-endian header:**
     - `magic: [u8; 4]` = `b"MGP1"`
     - `version: u32` = `1`
     - `point_count: u32`
     - `image_width: u32`, `image_height: u32`
     - `focal_px: f32`, `center_depth_m: f32`
     - `model_tag: u32` (`3` = MoGe-3, `2` = MoGe-2)
     - `flags: u32` + reserved zero padding to 64 bytes.
   - **Per-point payload (compact on disk, expanded cleanly to split 16-byte GPU buffers on upload):**
     - Position XYZ (`[f32; 3]`), sRGB color (`[u8; 3]`), `edge_weight` (`u8`, `0..255` → `0.0..1.0`), quantized normal (`[i8; 3]`), `reserved` (`u8`) = **20 bytes/point on disk** (~12–16 MB for 600k–800k points).
     - Deterministic per-point `seed_01` (`f32`) derived from pixel/point index hash on load so disk size stays small and animations are 100% deterministic across live preview and offline MP4 export.

3. **Content-Hashed Local Disk Cache (`splat-core` / `splat-app`):**
   - Cache directory: `<app_data_dir>/point_clouds/` (`%LOCALAPPDATA%\SplatStudio\point_clouds\` on Windows, `~/Library/Application Support/SplatStudio/point_clouds/` on macOS).
   - Filename: `<sha256_prefix_16>_m<model_tag>_e<max_edge>.mgp1`, written atomically via `.tmp` + rename.
   - **Cache Lookup Precedence:** Always prefers an existing `m3` (MoGe-3) file for the same photo hash and `max_edge` even when offline, before checking `m2` or triggering new extraction.
   - Both Path 1 (using the Hybrid scene's source photo, or autosave `source.*` if present on disk; falling back with a warning to `preview_photo` only if no original exists) and Path 2 (using Image A / Image B) resolve through the exact same cache lookup—zero duplicate inference and guaranteed identical point clouds on both sides of an edit cut.
   - **Offline Fallback & Auto-Extraction:** When `splat-bridge` is offline or unavailable, `splat-infer` runs existing local `moge2.onnx` (passing EXIF `fov_x` when available) and packs the identical `MGP1` representation (`model_tag = 2`). On a cache miss during Path 1 export, `worker.rs` automatically triggers extraction (bridge MoGe-3 → local ONNX MoGe-2 fallback) with progress reporting before encoding frames.

---

### 5.2 Shared 3D Stage Normalization & Swappable Point Pairing (`splat-core::point_cloud`)

To transition cleanly between any two arbitrary photos (e.g., a close-up doorway and a distant temple):

1. **Perspective-Invariant Depth Normalization (Design Call):**
   - Scale each cloud uniformly around the OpenCV camera origin `(0, 0, 0)` by `k = CANONICAL_STAGE_DEPTH / center_depth_m` (where `CANONICAL_STAGE_DEPTH = 3.0` meters).
   - Because pinhole projection `u = (x / z) * f` is invariant to uniform scaling around `(0, 0, 0)`, **every point still projects to its exact original pixel at Home camera**, while both clouds now live in a harmonious ~`[1m..12m]` shared 3D volume so Z-depth shifts never overshoot or collapse wildly.
2. **Count Equalization:**
   - Given a working budget `target_count` (default `500_000`, configurable `100_000..1_000_000`), stratify/downsample clouds above `target_count` (preserving spatial uniformity) and deterministically duplicate stratified points (with distinct `seed_01`) for the smaller cloud so `len(A) == len(B) == N`.
3. **Swappable `PairingStrategy` (Extensible Trait / Enum):**
   - `SpatialGrid` *(default)*: orders both clouds by 2D normalized screen-space Morton / Z-order curve so corresponding regions travel coherently without chaotic cross-screen static.
   - `DepthSorted`: sorts both clouds by normalized depth (`z / center_depth`) with secondary screen Morton order, emphasizing dramatic foreground-to-foreground / background-to-background Z-layer reformation.
   - `LuminanceSorted`: matches shadows-to-shadows and highlights-to-highlights (strong synergy with the desaturated luminous transition look).
   - `ColorCluster`: buckets by coarse hue/luminance before spatial ordering so color groups stream together.
   - `Random`: deterministic hash permutation for full scatter/dissolve effects.
4. **Generic `MorphTarget` Abstraction (Future Earth-Globe Hook):**
   - `enum MorphTarget { Cloud(NormalizedPointCloud), SinglePoint { position_cv: [f32; 3], color_srgb: [f32; 3], spread: f32 } }`
   - UI exposes `Cloud B` in this iteration (and can optionally expose `Collapse to Point` or defer UI exposure to the Earth project), ensuring zero renderer refactor later.

---

### 5.3 Dedicated GPU Point-Cloud Renderer & Stackable Modifier Pipeline (`splat-render::point_cloud`)

1. **GPU Buffer Layout (Split 16-Byte Storage Buffers):**
   - `cloud_a_pos`: `array<vec4<f32>>` (`x, y, z, edge_weight`)
   - `cloud_a_col`: `array<vec4<f32>>` (`r, g, b, seed_01`)
   - `cloud_b_pos`: `array<vec4<f32>>` (`x, y, z, edge_weight`) *(paired 1-to-1 with A; aliases A in single-cloud mode)*
   - `cloud_b_col`: `array<vec4<f32>>` (`r, g, b, seed_01`)
   - At `1,000,000` points, each buffer is `16 MB` (well below `wgpu` storage limits).

2. **Rendering Model (`point_cloud.wgsl`):**
   - Instanced screen-aligned quads (`6` vertices × `N` instances), evaluated entirely on GPU in the vertex shader (or optional compute pre-pass if stateful particle trails are added in a future experiment).
   - **Soft Gaussian / Bokeh Fragment Shader:**
     - Evaluates radial Gaussian weight `w = exp(-r2 * sharpness)` with configurable `size_px`, `softness` (crisp pixel-tight dots → soft glowing bokeh circles), and `bokeh_near_boost` (closer points gently expand and soften like out-of-focus light, matching the heritage video).
     - **Resolution-Independent Sizing:** `size_px` is defined at a canonical `1080px` vertical reference height and scaled internally by `viewport_height / 1080.0`, guaranteeing identical dot thickness and bokeh look across live viewport resizing, `1080p`, `1440p`, and `4K` exports.
     - **Two Blend Modes (selectable per preset, both sort-free at 60 FPS):**
       - `SoftSolid` *(default for seamless Photo/Hybrid handoffs)*: **Weighted Blended OIT (WBOIT)** — renders soft Gaussian discs with depth-weighted accumulation into two lightweight offscreen targets (`accum: RGBA16F`, `reveal: R8`) followed by a fullscreen resolve pass over `#000000`. Eliminates dark halos/ringing, preserves silky-smooth bokeh edges, and avoids per-frame sorting on 1M+ moving particles.
       - `AdditiveGlow` *(stylized Heritage/TouchDesigner look)*: pure additive HDR-clamped luminous particles on `#000000` with zero depth-sort artifacts.
     - Automatically honors `target_is_srgb` (`srgb_to_linear` when rendering to an sRGB swapchain/texture, matching `SplatRenderer`).

3. **Composable, Extensible Modifier Stack (`PointCloudPreset` — JSON-serializable):**
   Each modifier is a clean, self-contained Rust config struct + WGSL evaluation step. Modifiers can be toggled on/off, reordered in the stack (up to a fixed GPU uniform stack capacity, e.g. 8 active modifier slots evaluated in user-specified order in WGSL so reordering truly changes the visual result!), and saved/loaded as named JSON presets in `<app_data_dir>/point_cloud_presets/`:

   | Modifier | Purpose | Key Controls |
   | --- | --- | --- |
   | **`Decimate`** | Grid/hash density reduction (KIRI-style dot matrix / starfield thinning) | `density` (`0.05..1.0`), `edge_preserve` (`0..1`) |
   | **`Morph`** *(Path 2 core)* | Drives A → B 3D/Z travel & first-iteration desaturated luminous color curve | `stagger_mode` (`Uniform` / `DepthNearToFar` / `DepthFarToNear` / `RadialOut` / `Luminance` / `Noise`), `stagger_amount` (`0..0.7`), `z_arc` (`-1..2` curved depth lift), `swirl_rad` (`-π..π`), `mid_desaturation` (`0..1`, default `0.75`), `mid_tint_rgb`, `mid_brightness` (`0.5..2.0`), `color_return_start` (`0.4..0.9`) |
   | **`Leak`** *(Heritage / TouchDesigner)* | Gently peels & drifts a subset of ember-like points off edges/surfaces | `fraction` (`0..1`), `edge_bias` (`0..1`), `direction_cv` (default `[0, -1, 0]` upward), `distance` (`0..3m`), `speed`, `curl_strength`, `fade_out`, `endpoint_lock` (ramping to 0 at `t=0` and `t=1` by default for clean NLE cuts!) |
   | **`Noise`** | Organic 3D Simplex/curl turbulence displacement | `amplitude`, `frequency`, `speed`, `motion_envelope` (`Always` / `MidTransitionBell`) |
   | **`Wind`** | Directional particle sweep / gust | `direction_cv`, `strength`, `turbulence`, `motion_envelope` (`Always` / `MidTransitionBell`) |
   | **`PointStyle`** | Global dot size, Gaussian softness, near-bokeh, glow, blend mode, background color | `size_px`, `motion_size_scale`, `softness`, `bokeh_near_boost`, `glow_boost`, `blend_mode`, `bg_rgb` (default `#000000`) |

   **Built-in Starter Presets:**
   1. **`Depth Desat Morph` *(default)*:** First-iteration transition look — `SpatialGrid` or `DepthSorted` pairing, `mid_desaturation = 0.78`, gentle Z-arc, subtle curl-noise mid-flight, `SoftSolid` at rest blooming into Image B's true colors on arrival, `endpoint_lock = true`.
   2. **`Heritage Leak`:** Pitch-black `#000000`, `AdditiveGlow`, warm luminous bokeh dots, upward edge-biased `Leak` embers drifting gently off silhouettes (great for static leaking clouds and Path 1 bookends).
   3. **`Curl Dissolve`:** Stronger 3D curl-noise swarm + upward drift mid-transition (`Point cloud heritage` `00:36–00:44` stele dissolve feel) re-coalescing into Image B.
   4. **`Color Stream`:** `LuminanceSorted` / `ColorCluster` pairing with low desaturation and directional `Wind` sweep.

---

### 5.4 Path 1 — Hybrid 3D Video Export Bookends (`splat-render`, `splat-video`, `splat-app`, `splat_studio`)

Extends existing `OverlayTransitionData` (`hybrid_types.rs`), Python's `OverlayTransition` (`splat_studio/scene_effects/schema.py`, keeping round-trip serialization intact during bridge edits like `auto_lights`/`auto_water`/`save_effects`), `video_panel.rs`, and `export_hybrid_mp4` (`splat-video/src/lib.rs`) without breaking existing `effects.json` files (new fields use `#[serde(default)]` in Rust and defaults in Python):

- **Intro Transition Modes (`intro_mode`):**
  - `None` (no intro transition)
  - `Photo` *(existing behavior: crisp photo → Hybrid 3D fade)*
  - `PointCloud` *(starts on the photo's cached MoGe-3 3D point cloud at Home pose → smoothly dissolves into Hybrid 3D)*
  - `PhotoToPointCloud` *(for opening clips: crisp source photo dissolves over `photo_to_cloud_s` [default `1.0s`] into the 3D point cloud, then dissolves over `intro_s` into Hybrid 3D)*
- **Outro Transition Modes (`outro_mode`):**
  - `None`
  - `Photo` *(existing behavior: Hybrid 3D → crisp photo fade)*
  - `PointCloud` *(as camera returns to Home pose at the end of motion, Hybrid 3D dissolves over `outro_s` into the photo's cached MoGe-3 3D point cloud; if `End Hold > outro_s`, holds the point cloud cleanly to the final frame)*
- **Guaranteed Home Return & Timeline Timing:**
  - When `intro_mode` or `outro_mode` uses `PointCloud`, `CameraMotionSampler` ensures non-returning camera paths (`OneWay`, `KenBurns`, or custom keyframe paths whose endpoints differ from Home) smoothly ease from/to Home across the fade window (or additive hold pre-/post-roll) so the camera is always aligned at Home on the cut frame.
  - Intro/outro timing follows the existing `evaluate_overlay_opacity` convention (`start_hold_s` / `end_hold_s` hold the bookend cleanly when longer than the fade duration); for `PhotoToPointCloud`, `photo_to_cloud_s` executes immediately before `intro_s` so the sequence flows `Photo → PointCloud → Hybrid 3D`.
- **Shared Style Sync:** Path 1 lets the user select any saved `PointCloudPreset` (from the exact same preset store used in Path 2) so bookend look, point size, softness, and background match Path 2 automatically.
- **Exact Seam Rendering:** Inside `export_hybrid_mp4`, whenever `intro_mode` or `outro_mode` uses `PointCloud`, the exporter loads/renders the scene photo's cached `MGP1` point cloud using the exact same `PointCloudRenderer`, `home_pose` (matching `hybrid/scene.json`'s `camera.fov_y_deg`), `PointCloudPreset`, and `(width, height)` dimensions, compositing cleanly with the Hybrid 3D frame via `smootherstep` crossfade (with `endpoint_lock` ensuring zero particle-phase jump on the cut frame unless the user explicitly enables continuous leak).
- **Live Preview:** In the Hybrid 3D viewport, timeline preview displays the Intro/Outro point-cloud blend live so the user can inspect the handoff before exporting.

---

### 5.5 Path 2 — Dedicated `Point Cloud` Workspace Tab (`splat-app`)

Adds a 5th unified mode tab in `top_bar.rs` (`ViewTab::PointCloud`, shortcut `5`):

- **Source Selection (Left Dock / Slot Panel):**
  - **Cloud A (Start)** and **Cloud B (Target)** slots, populated via file picker, drag-and-drop, or quick buttons on any existing Source / Saved Scene (`Use as A` / `Use as B`).
  - Leaving Cloud B empty runs **Single Cloud Mode** (for previewing and exporting a pure "leaking" 3D point cloud clip of a single photo).
  - Automatic background MoGe-3 extraction via `splat-bridge` (with progress indicator, disk cache reuse, and automatic MoGe-2 ONNX fallback if offline).
- **60 FPS Central Viewport (`viewport_stage.rs`):**
  - Zero-readback `egui-wgpu` native texture rendering `PointCloudRenderer`.
  - Free 3D orbit/pan/zoom for inspecting the 3D cloud from any angle, plus `Reset to Home` (`R`).
  - **Optional Transition Camera Arc (`camera_arc_deg`, default `8°`, range `0°..25°`):** Smoothly swings gently off-axis mid-transition (bell curve: `0°` at `t=0`, peak at `t=0.5`, exact `0°` Home at `t=1`) while smoothly interpolating FOV from `fov_A` to `fov_B`. Setting `camera_arc_deg = 0°` keeps the camera locked at Home. Both guarantee pixel-exact Home framing at `t=0` and `t=1`!
  - **Aspect Ratio Handling (Design Call):** Output dimensions default to `Match A` (with selector `Match A | Match B | 16:9 | 9:16 | 4:3 | 1:1`). Because clouds render via vertical-FOV pinhole projection onto `#000000`, two photos with slightly different aspect ratios never stretch—extra canvas space seamlessly blends into the black backdrop. If Photo A and Photo B aspect ratios differ by more than 2%, the UI shows a subtle note reminding the user to match the target clip's aspect ratio in their NLE/export settings.
- **Timeline & Export Bar:**
  - Play/Pause (`Space`), Scrub slider (`0.00..1.00`), Start/End Hold (`0.0..3.0s`), Transition Duration (`2.0..12.0s`, default `4.0s`), Resolution (`1080p / 1440p / 4K`), FPS (`24 / 30 / 60`), and **Export Transition MP4** (atomic `.tmp.mp4` write via `splat-video`, cancelable progress).
- **Right Inspector — Extensible Modifier Stack:**
  - Preset selector + Save / Duplicate / Delete JSON presets (shared with Path 1).
  - Pairing strategy selector + Point budget slider (`100k..1.0M`).
  - Orderable, toggleable modifier cards (`Morph`, `Leak`, `Noise`, `Wind`, `Decimate`, `Point Style`) with live 60 FPS sliders.

---

## 6. Design Calls Made (For User Review)

1. **Perspective-invariant depth normalization (`k = 3.0m / center_depth_m`):** Normalizes any two photos' depth ranges into a shared 3D stage without altering a single projected pixel at Home pose.
2. **Weighted Blended OIT (WBOIT) for `SoftSolid` blending:** Eliminates dark halos and sorting artifacts on overlapping soft Gaussian dots at 60 FPS with zero per-frame particle sorting.
3. **Resolution-independent dot sizing (`size_px` relative to `1080px` vertical reference):** Keeps dot thickness and bokeh glow visually identical across viewport resizing, `1080p`, `1440p`, and `4K` exports.
4. **EXIF `fov_x` conditioning & `m3`-first cache precedence:** Passes EXIF-derived `fov_x` into MoGe-3 (and fallback MoGe-2) so Path 1 bookends match `hybrid/scene.json`'s camera FOV; keeps `MoGe3Model` warm between consecutive calls (unloading automatically before heavy jobs or after 60s idle); prefers cached `m3` files even offline; auto-extracts on cache miss during Path 1 export.
5. **Guaranteed Home return & Python `effects.json` schema parity:** Synthesizes ease-from/to-Home legs on non-returning paths (`OneWay`, `KenBurns`, custom paths) when `PointCloud` bookends are active, and adds the new `overlay_transition` fields to Python's `splat_studio/scene_effects/schema.py` so bridge edits never strip them.
6. **Default `endpoint_lock = true` on `Leak` / `Noise` / `Wind` during transitions:** Guarantees zero particle-phase pop at the exact Path 1 ↔ Path 2 cut frame (toggleable off for stylized continuous-leak cuts).
7. **Optional subtle mid-transition camera arc (`default 8°`, `0°` to disable):** Makes the Z-depth transformation dramatically visible in 3D while still starting and landing pixel-locked on Home A and Home B.
8. **Output aspect ratio defaults to `Match A` with vertical-FOV pinhole fit on `#000000`:** Prevents distortion when Photo A and Photo B differ slightly in aspect ratio (with a subtle mismatch note above 2%).
9. **Working default budget `500,000` points (configurable up to `1,000,000`) & `1024px` MoGe-3 extraction long edge:** Balances crisp photo fidelity, ~1–2s CUDA MoGe-3 latency, small disk cache (~12 MB/photo), and smooth 60 FPS GPU preview.

---

## 7. What's Left to the Builder

- Exact WGSL 3D Simplex/curl-noise math and hash functions.
- Exact Morton/Z-order bit-interleaving and stratified resampling helper implementation in `splat-core`.
- Exact egui widget layout, icons, and tooltip styling matching the Optical Darkroom theme.
- Exact unit and integration test suites across Python (`pytest`) and Rust (`cargo test`).
