# 3DGS-Always Transitions, Seamless Hybrid Bookends, and DaVinci-Ready MP4 Export

**Date:** 2026-12-27
**Status:** Draft (pending user approval)
**Scope:** Desktop App only (`desktop/crates/splat-core`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`). Web UI is retired and out of scope.

---

## 1. Intent & Why

The user produces photo-driven 3D presentation videos in the Desktop App and stitches the exported clips together externally in **DaVinci Resolve (Windows)**:

- **Path 1 (Hybrid 3D Bookends):** `[Photo →] 3D Splat Cloud → Animated Hybrid 3D Scene → Return to Home → 3D Splat Cloud`.
- **Path 2 (Two-Scene Transition Studio, `ViewTab::PointCloud`):** Single-scene living 3D cloud or **A → B** 3D morph transition using the 8-slot stackable modifier pipeline (`Decimate`, `Morph`, `Leak`, `Noise`, `Wind`).

Two quality bottlenecks in v1 prevented production-grade clips:
1. **Low visual resolution in point-cloud mode:** v1 extracted MoGe-3 point clouds capped at `1024px` and `500k` points rendered as `4.4px+` isotropic discs with order-independent WBOIT averaging, making scenes look far softer than the app's 3D Gaussian Splat viewer.
2. **Low exported MP4 quality:** All video exports used bare Windows Media Foundation 1-pass H.264 defaults at `12–36 Mbps`, which turns high-entropy moving particles over `#000000` into blocky macroblocks and dark banding.

**User mandate:**
- **Quality over startup speed:** Always use full 3D Gaussian Splats (`3DGS`) for both Path 1 bookends and Path 2 transitions.
- **Living sharp cut frames (Option 1):** Path 1 `PointCloud` bookends stay razor-sharp 3DGS while glowing embers gently leak/drift off silhouette edges, cutting cleanly into Path 2 clips that start on that exact sharp 3DGS frame.
- **Reusable auto-3DGS:** Raw photos dropped into Transition Studio automatically run full 3DGS reconstruction and save into **Saved Scenes** (plus content-hashed caching) so they can also be opened in Hybrid 3D later.
- **Compact, DaVinci-ready MP4s:** Upgrade video encoding across **all** desktop exports (Full Scene, Hybrid 3D, and Transitions) to crisp, compact 8-bit H.264 High Profile MP4s guaranteed to decode cleanly in DaVinci Resolve (Free and Studio) on Windows.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **100% 3DGS-identical sharpness at rest:** At `t = 0`, `t = 1`, stationary splats during subtle `Leak`, and Path 1 cut frames, render exact oriented anisotropic 3D Gaussians with full SH0–SH3 view-dependent shading, EWA anti-aliasing, and back-to-front depth-sorted alpha compositing—visually identical to `SplatRenderer`.
- **Per-splat anisotropic-to-bokeh shape morphing:** As an individual splat moves (`Morph`, `Leak`, `Noise`, `Wind`), smoothly morph its 2D covariance from an oriented 3D Gaussian ellipse into a glowing isotropic bokeh/ember disc (driven by `size_px`, `softness`, `bokeh_near_boost`, `glow_boost`, `mid_desaturation`, and `bokeh_blend`), then restore Scene B's exact oriented 3D Gaussian on arrival.
- **Seamless Path 1 Hybrid 3D bookends (Sharp 3DGS + Living Edge Leak):** Drive Path 1 bookends directly from the Hybrid scene's own 3DGS splats in native Hybrid world coordinates and FOV, with glowing silhouette-biased edge leak ramping smoothly with the bookend window (`0 → 1` on outro, `1 → 0` on intro) while the solid scene remains 100% crisp 3DGS.
- **3DGS-always Path 2 Transition Studio inputs:** Load any Saved 3DGS/Hybrid scene (`.spv1`, `.ply`, `.splat`, or Hybrid `scene.json`) directly into Slot A or Slot B; when a raw photo is opened or dropped, check the local 3DGS cache and Saved Scenes first, and on miss automatically run full-scene `gs-refine` 3DGS reconstruction via the local Python/CUDA backend, saving it to **Saved Scenes** and the content-hashed cache.
- **DaVinci-Resolve-ready MP4 export across all desktop exports:** Primary `ffmpeg` (`libx264`, 8-bit `yuv420p`, High Profile, Rec.709 color signaling, 2-second GOP, `+faststart`, selectable `Standard`/`High`/`Master` CRF quality tiers) with an upgraded built-in Media Foundation / AVFoundation fallback when `ffmpeg` is unavailable.
- **Preserve Globe / `MGP1` pipeline untouched:** Retain `MGP1` codec, `PointCloudData`, and Python `PointCloudExtractor` so the separate `globe_export` / `GLP1` feature continues working with zero regression.

### Non-Goals
- Web UI changes (retired and forbidden).
- ProRes, DNxHR, 10-bit (`yuv420p10le`), or `yuv444p` codecs (user chose compact DaVinci-compatible MP4s; 10-bit/4:4:4 H.264 breaks DaVinci Resolve Free on Windows).
- Custom WGSL GPU radix sort (Approach C).
- 3D Earth Globe merging (`qA19uDtDnSk`) — handled separately.

### Anti-Goals
- Emitting 10-bit or 4:4:4 H.264 streams that appear "Media Offline" or black in DaVinci Resolve Free on Windows.
- Blurring stationary splats at `t = 0`, `t = 1`, or on non-leaking regions during Heritage Leak.
- Corrupting resting 3DGS opacity when pairing two scenes with unequal splat counts.
- Silently falling back to low-res MoGe-3 when full 3DGS reconstruction is unavailable or the Python backend is offline.
- Breaking deserialization of existing saved `PointCloudPreset` JSON files or `effects.json` camera motion metadata.

---

## 3. Constraints

- **Desktop App Only:** All product changes live in the 5-crate Rust workspace (`desktop/crates/*`). Python backend endpoints (`POST /api/jobs`, `POST /api/jobs/{id}/reconstruct`, `GET /api/status`) are reused as-is without breaking existing clients.
- **Windows DaVinci Resolve Compatibility:** Output MP4s MUST be 8-bit `yuv420p` H.264 High Profile, Rec.709 (`bt709`, limited `tv` range), progressive, even dimensions, `+faststart`.
- **Backward Compatibility:** Existing `PointCloudPreset` JSON files and `effects.json` files must deserialize cleanly via `#[serde(default)]`.
- **Code Quality & Documentation Sync (`AGENTS.md`):** Rust `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`; update `docs/kb/` and `README.md` with refreshed `Verified against:` commits when implementing.

---

## 4. Approaches Considered

- **Approach A (Selected): Unified Morphable 3DGS Renderer (`SplatMorphRenderer`) + CPU Counting Depth Sort + FFmpeg/Upgraded-MF MP4 Export.** Pairs Scene A and Scene B `Spv1Scene` Gaussians (up to 2.5M splats, full anisotropic scale/rotation/opacity/SH0–SH3), runs the 8-slot WGSL modifier stack, smoothly blends per-splat 2D covariance between oriented 3DGS and isotropic bokeh discs driven by per-splat `motion`, reuses `sort.rs::sort_splats_depth` on interpolated positions, and uses two-pass linear HDR composition for `AdditiveGlow` so stationary splats stay razor-sharp while detached embers glow.
- **Approach B (Rejected): Native `SplatRenderer` at Rest + Unsorted Particle Crossfade in Motion.** Faster preview FPS, but produces a visible whole-frame opacity crossfade seam whenever motion starts/stops and cannot keep 90% of a scene crisp while 10% of silhouette edges leak.
- **Approach C (Rejected): Full GPU Compute Modifier Evaluation + Custom WGSL GPU Radix Sort.** Identical final exported video frames to Approach A, with significantly higher implementation complexity and cross-driver DX12/Vulkan shader risk.

---

## 5. Component Architecture & Design Decisions

### 5.1 `splat-core`: `Spv1Scene` Normalization & Pairing (`splat_morph.rs`)
- **Camera-Space Perspective-Invariant Normalization (`normalize_spv1_for_morph`):**
  - For camera-space scenes (`!scene.default_free_camera`, splats in `+Z`): compute `s = CANONICAL_STAGE_DEPTH_M / median_depth` (`3.0 / median_depth`), multiply every splat's `xyz` by `s`, and shift all three `log_scale` values by `+ln(s)` (clamped to `[-15.0, 10.0]`). Projected ellipses from Home camera `[0, 0, 0]` remain pixel-identical.
  - *(Design call)* **External world-space scenes (`scene.default_free_camera == true`, e.g., external COLMAP/SuperSplat `.ply`/`.splat`):** recenter around `world_framing().0`, scale uniformly so the `2.2 * p90` radius fits a canonical stage depth of `CANONICAL_STAGE_DEPTH_M` (shifting `log_scale` by `+ln(s)`), translate to `[0.0, 0.0, CANONICAL_STAGE_DEPTH_M]` so all splats sit cleanly in `+Z` in front of the Home camera, and synthesize a default `45°` vertical FOV if focal metadata is absent.
  - **Per-splat `edge_weight` in `[0, 1]`:** Project splats onto a coarse `256×256` screen-space depth+luminance grid and score local depth discontinuities + luminance gradients (with safe fallback if degenerate) so silhouette-biased `Leak` and edge-preserving `Decimate` work cleanly on arbitrary 3DGS scenes.
- **Equalization & Pairing (`pair_spv1_scenes` → `PairedSplatScenes`):**
  - Budget range: `100_000..=2_500_000` (default `1_500_000`).
  - **Downsampling (`scene.count > budget`):** Importance-stratified selection prioritizing salient splats (opacity × projected screen footprint) with deterministic spatial stratification so silhouettes and interiors stay uniformly dense.
  - **Zero-opacity-doubling equalization (`count_a != count_b`):** Let `N = max(count_a, count_b).min(budget)`. For the smaller scene, extra paired slots clone spatially matched anchor positions/scales/rotations/colors from the smaller scene **with resting opacity `0.0`** (so they contribute zero alpha at that endpoint and smoothly fade in/out during `0 < t < 1` as they travel to/from the larger scene's splats). This guarantees **exact resting 3DGS parity** at both `t = 0` and `t = 1`.
  - Supports all 5 existing `PairingStrategy` variants (`SpatialGrid`, `DepthSorted`, `LuminanceSorted`, `ColorCluster`, `Random`) and `SplatMorphTarget::SinglePoint` (preserving the future globe handoff).
  - Preserves SH bands `0..=3` (zero-padded to `max(sh_deg_a, sh_deg_b)`), carrying `sh_scales_a/b`, `ewa_filter_a/b`, and `antialiased_a/b`.
  - Provides `PairedSplatScenes::from_native_single(&Spv1Scene, budget)` for Path 1 Hybrid bookends, skipping `3.0m` rescaling so world coordinates match `HybridRenderer` pixel-for-pixel.

### 5.2 `splat-render`: `SplatMorphRenderer` (`splat_morph.rs` + `splat_morph.wgsl`)
- **8-Slot Modifier Pipeline & Per-Splat Shape Morphing (`splat_morph.wgsl`):**
  - Evaluates the existing 8-slot `ModifierSlot` stack (`Decimate`, `Morph`, `Leak`, `Noise`, `Wind`) plus a uniform `bookend_intensity` scalar (`0.0..=1.0`, default `1.0` for Path 2) that scales Path 1 bookend modifier amplitude smoothly across the intro/outro ramp.
  - Interpolates base 3DGS attributes along `t_morph`: `log_scale = mix(ls_a, ls_b, t_morph)`, `quat = slerp_shortest(q_a, q_b, t_morph)`, `alpha = mix(a_a, a_b, t_morph) * alpha_mul`, `rgb = mix(dc_a + sh_a(dir), dc_b + sh_b(dir), t_morph)` (then blended with `mid_desaturation`/`mid_tint`/`mid_brightness`), `ewa = mix(ewa_a, ewa_b, t_morph)`.
  - Per-splat bokeh factor: `bokeh = clamp(motion * style.bokeh_blend, 0.0, 1.0)`.
    - When `bokeh == 0.0`: executes the **exact** 2D covariance projection, mip compensation, `max_sigma`, and Gaussian falloff `exp(-0.5 * r^2)` from `shader.wgsl`.
    - When `bokeh > 0.0`: smoothly blends the 2D covariance toward an isotropic bokeh circle of radius `size_px * (frame.y / 1080.0) * (1.0 + motion_size_scale * motion) * bokeh_near_scale`, blends fragment falloff toward `soft_disc_alpha(softness)`, and boosts brightness by `1.0 + glow_boost * bokeh`.
- **Depth Sorting:**
  - Reuses `sort.rs::sort_splats_depth` on CPU using deterministic per-splat `Morph`-interpolated positions (`mix(pos_a, pos_b, t_morph)` + `z_arc` + `swirl`; exact `pos_a` at `t = 0` and `pos_b` at `t = 1`).
  - **Offscreen export:** synchronous exact sort every frame.
  - **Live preview:** async background sorter thread coalescing rapid scrubs/camera drags, plus an optional non-destructive **Preview Quality** cap (`Fast 500k` / `Balanced 1M` / `Full`) that limits interactive draw count while MP4 export always renders the full preset budget.
- **Blend Modes (Zero-Seam Rest + Glowing Embers):**
  - `SoftSolid`: single-pass premultiplied back-to-front alpha compositing (`ONE, ONE_MINUS_SRC_ALPHA`), identical to `SplatRenderer` when `bokeh == 0`.
  - `AdditiveGlow`: two-pass linear HDR composition into `Rgba16Float` followed by a resolve pass:
    - Pass 1 (Solid/Resting core): draws each splat weighted by `(1.0 - bokeh)` with premultiplied alpha back-to-front (`100%` identical to `SplatRenderer` at `bokeh == 0`).
    - Pass 2 (Detached glowing embers): draws splats with `bokeh > 0.001` weighted by `bokeh` with linear additive blending `(ONE, ONE)`.
    - Resolve pass: composites over linear `bg_rgb`, applies soft shoulder roll-off **only above `1.0`** so resting LDR colors in `[0, 1]` are untouched, and converts linear→sRGB when `target_is_srgb == 0`.

### 5.3 Path 1 Hybrid 3D Bookends (`splat-render`, `splat-video`, `splat-app`)
- **No MoGe-3 extraction:** Path 1 preview and export never extract MoGe-3 point clouds.
- **Sharp 3DGS + Living Edge Leak (Option 1 — User Decided):**
  - Newly enabled Path 1 `PointCloud` bookends default to preset `"Heritage Leak"` and `point_cloud_continuous_leak = true`.
  - During the intro/outro bookend window, `SplatMorphRenderer` renders in native Hybrid world coordinates at `HybridRenderer`'s exact `CameraPose` and `default_fov_deg`, driving `bookend_intensity = weights.point_cloud_alpha` (`1 → 0` on intro, `0 → 1` on outro) when `continuous_leak` is enabled: the solid scene stays 100% crisp 3DGS throughout while glowing silhouette embers gently ramp out into the calm Hybrid scene (or ramp up to full living leak at the outro cut frame). Unchecking `Continuous Leak` yields a clean static sharp 3DGS hold (`bookend_intensity = 0`).
- *(Design call)* **Splat Source Priority (Handling Cutout `.glb` Meshes):**
  - If any visible `.glb` mesh has `cutout_applied == true` (meaning foreground objects were removed from `street.spv1`), prefer `fused.ply` → autosave `scene.spv1` / `scene.ply` → `street_spv1` merged with each visible item's `splat_ply` when available, so foreground hero objects do not leave holes on the bookend cut frame.
  - Otherwise, use `hybrid.composed_spv1()` (merged `street_spv1` + visible `ObjectDisplayMode::Splat` items, excluding phase-B water duplicates) → `fused.ply` → autosave `scene.spv1` / `scene.ply`.
- *(Design call)* **Direct vs. Smooth Crossfade Trigger (Meshes & Active Hybrid FX):**
  - When a Hybrid scene has **no** visible `.glb`-only meshes **and no** active Hybrid FX (`effects.lights` emitters/sun rays, `effects.water`, `effects.mist`), Path 1 bookends render directly through `SplatMorphRenderer` with zero crossfade seam.
  - When visible `.glb` meshes **or** active Hybrid FX are present, retain the smooth `weights.point_cloud_alpha` blend between `HybridRenderer` (carrying full FX/meshes) and `SplatMorphRenderer` so meshes and FX dissolve cleanly while the 3DGS background stays locked pixel-for-pixel, keeping `SplatMorphRenderer` decoupled from Hybrid's water/mist/ray shaders.

### 5.4 Path 2 Transition Studio UX & Auto-3DGS (`splat-app`)
- **Slot A / Slot B Input Modes:**
  - **Saved Scenes Picker:** Directly select any local Saved Scene (Full Scene or Hybrid 3D) to load its `.spv1`/`.ply` (or composed Hybrid splats) immediately.
  - **Direct 3DGS File Drop/Open:** Open or drop `.spv1`, `.ply`, or `.splat` directly into Slot A or B.
  - **Raw Photo Drop/Open (Auto-3DGS + Save to Saved Scenes — User Decided):**
    1. Hash image bytes (`sha256` first 16 hex chars).
    2. Check local content-hashed cache `data/splat_cache/<hash16>_gsrefine_high.spv1` first — instant load on hit.
    3. *(Design call)* On cache miss, probe `GET /api/status` and require both `ready == true` and `gs_refine_available == true`. If the backend is offline or `gs-refine` is unavailable, report a clear actionable error rather than silently caching a legacy MoGe-3 fallback.
    4. Run `create_job` + `reconstruct_job_full(quality="high", auto_objects=false, export_meshes=false)` (which also persists the scene into `autosave/` via the server's existing autosave hook), stream job progress into the slot badge, download `scene.spv1`, atomically cache it at `data/splat_cache/<hash16>_gsrefine_high.spv1`, refresh the app's **Saved Scenes** list so the new 3DGS scene is immediately reusable in Hybrid 3D, and load it into the slot.
- **Presets & Controls:**
  - `PointStyleConfig` adds `bokeh_blend: f32` (default `1.0`, `0.0..=1.0`, `#[serde(default = "default_one")]`).
  - Raise `MAX_POINT_BUDGET` to `2_500_000` and `DEFAULT_POINT_BUDGET` to `1_500_000`.
  - Add non-destructive `Preview Quality` (`Fast 500k` / `Balanced 1M` / `Full`) selector in Transition Studio; MP4 export always renders at the full preset budget.

### 5.5 DaVinci-Ready MP4 Export Pipeline (`splat-video` + `splat-app`)
- **Shared `VideoQuality` Tier (`Standard` | `High` [default] | `Master`):**
  - Added to `VideoConfig`, `ExportVideoOptions`, and `PointCloudExportOptions`, with a quality selector in both the main Video Export panel (Full Scene & Hybrid 3D) and the Transition Studio export bar.
- **Primary Encoder (`ffmpeg_writer.rs`):**
  - Auto-discover `ffmpeg` via `SPLAT_FFMPEG_PATH` env override then `PATH`, verifying `libx264` support once and caching availability.
  - Spawn `ffmpeg` hidden (`CREATE_NO_WINDOW` on Windows), piping top-down RGBA8 frames to `stdin`:
    - `-f rawvideo -pix_fmt rgba -s {w}x{h} -r {fps} -i pipe:0`
    - `-vf scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p`
    - `-c:v libx264 -profile:v high -pix_fmt yuv420p -g {fps * 2}`
    - `-crf {18 | 15 | 12}` and `-preset {medium | medium | slow}` for `Standard` / `High` / `Master`
    - `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart`
  - Drain stderr on a dedicated thread to prevent pipe deadlocks and surface clean `VideoError::Encode` messages; keep atomic `.tmp.mp4` → `fs::rename` and `TempFileGuard`.
- **Upgraded Built-In Fallback (`mf_writer.rs` / `avf_writer.rs`):**
  - Automatically used when `ffmpeg` / `libx264` is unavailable.
  - `mf_writer.rs`: configure H.264 High Profile (`eAVEncH264VProfile_High`, gracefully falling back if rejected by a hardware MFT), Rec.709 color attributes (`MF_MT_YUV_MATRIX`, `MF_MT_VIDEO_PRIMARIES`, `MF_MT_TRANSFER_FUNCTION`, `MF_MT_VIDEO_NOMINAL_RANGE`), and quality-scaled higher bitrates up to `120_000_000` bps (`Standard`: 20/32/55 Mbps, `High`: 35/55/85 Mbps, `Master`: 55/80/120 Mbps for 1080p/1440p/4K at 30 FPS, scaled with FPS).
- **UI Encoder Badge:** Show active encoder & tier (e.g., `H.264 · FFmpeg (High · CRF 15)` or `H.264 · Native (High)`) in export panels.

---

## 6. Left to the Builder

- Exact WGSL uniform/binding layout and quaternion SLERP helper math inside `splat_morph.wgsl`.
- Specific importance-sampling heuristic details and deterministic seed mixing inside `pair_spv1_scenes`.
- Internal thread/channel plumbing for async morph depth sorting in `SplatMorphRenderer`.
- Exact UI layout, icons, and spacing within the existing `StudioPalette` design system.
- Specific test fixtures and PSNR/pixel-tolerance thresholds verifying resting 3DGS parity and DaVinci MP4 metadata.

---

## 7. Verification Criteria

- Unit & headless GPU (`wgpu`) tests:
  - `normalize_spv1_for_morph` projective invariance on camera-space scenes + `+Z` framing on `default_free_camera` scenes.
  - `pair_spv1_scenes` unequal-count zero-opacity-doubling invariant at `t = 0` and `t = 1`.
  - `SplatMorphRenderer` rest-frame parity against `SplatRenderer` (PSNR / pixel-diff check), bokeh reshaping at `t = 0.5`, and `AdditiveGlow` resting LDR preservation.
  - `ffmpeg_writer` roundtrip & H.264 High Profile / `yuv420p` / `bt709` check (when `ffmpeg` is available) + Media Foundation fallback roundtrip.
  - Path 1 Hybrid 3DGS bookend export (Option 1 Living Edge Leak ramp, zero MoGe-3 invocation, cutout mesh fallback).
- Full workspace gates: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, plus synchronized `docs/kb/` and `README.md`.
