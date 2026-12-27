# 3DGS Morph Transitions, Hybrid Bookends & DaVinci-Ready MP4 Export (`desktop/`, `splat_studio/`)

Verified against: `430ed8b`

## Purpose

The desktop presentation and transition system turns reconstructed 3D Gaussian Splats (`SPV1`, `.ply`, `.splat`, Hybrid `scene.json`) and raw photographs (via CUDA `gs-refine`) into razor-sharp, bokeh-morphing 3DGS transitions in the **standalone native Rust desktop app** (`desktop/`). It serves a **two-path external-NLE workflow** built around pixel-exact Home framing seams and DaVinci-Resolve-compatible H.264 MP4 export:

- **Path 1 — Hybrid 3D Bookends (`ViewTab::Hybrid`):** Opens and/or closes an exported Hybrid 3D MP4 (`export_hybrid_mp4_with_bookends`) with **Option 1: Sharp 3DGS + Living Edge Leak** (`None`, `Photo`, `Point Cloud`, or `Photo → Cloud` intro; `None`, `Photo`, or `Point Cloud` outro) configured inside `effects.json` (`camera_motion.overlay_transition`), with **zero MoGe-3 dependency** for desktop bookend rendering.
- **Path 2 — Dedicated Transition Studio (`ViewTab::PointCloud`, shortcut `5`):** Interactive 60 FPS sandbox for Single Scene presentation or **A → B** 3DGS-to-3DGS morph transitions with swappable pairing strategies, an ordered 8-slot WGSL modifier stack, per-splat anisotropic-to-bokeh covariance morphing, shared presets, and DaVinci-ready MP4 export (`export_point_cloud_mp4`).

> [!NOTE]
> The **Point-Cloud Globe** showcase (`globe/` + `splat_studio/globe_export/`) and its `MGP1` / `GLP1` pipeline remain completely separate and untouched by the desktop 3DGS-always transition stack.

Both desktop paths share `PointCloudPreset` JSON persistence, `SplatMorphRenderer` (`splat_morph.wgsl`), canonical OpenCV camera coordinates (`+X` right, `+Y` down, `+Z` forward), and DaVinci-ready `ffmpeg` `libx264` + Media Foundation High Profile encoding.

## End-to-End Architecture & Data Flow

```text
Path 1 (Hybrid 3D Bookends)                 Path 2 (Transition Studio, Tab 5)
  HybridRenderer::resolve_bookend_spv1        Saved Scenes picker / .spv1 / .ply / .splat / scene.json
    ├─ cutout mesh active:                      └─ Raw Photo: <data_dir>/splat_cache/<hash16>_gsrefine_high.spv1
    │    fused.ply -> autosave -> visible             ├─ cache hit -> load SPV1 offline
    │    street + objects (never holed street)        └─ cache miss -> strict gs_refine_available gate
    └─ no cutout mesh:                                     (no MoGe-3 fallback) -> Bridge Full gs-refine
         street + Splat items -> fused -> autosave
        │                                             │
        ▼                                             ▼
PairedSplatScenes::from_native_single       splat_core::normalize_spv1_for_morph + pair_spv1_scenes
  (preserves exact Hybrid OpenCV poses)       (external world-space +Z framing, zero-alpha-doubling)
        │                                             │
        └──────────────────────┬──────────────────────┘
                               ▼
                 splat_render::SplatMorphRenderer (splat_morph.wgsl)
                   ├─ At rest (bokeh == 0): pixel-exact SplatRenderer 3DGS parity (EWA + SH0..3)
                   ├─ In motion (bokeh > 0): anisotropic 2D covariance -> glowing bokeh discs (`bokeh_blend`)
                   ├─ Packed SH vertex buffers (7 storage bindings <= WebGPU 8-buffer baseline)
                   └─ Async CPU sort (sort_splats_depth) + PreviewBudgetCap (exports uncapped)
                               │
                               ▼
                 splat_video::UnifiedVideoWriter (8-bit yuv420p High Profile Rec.709 +faststart)
                   ├─ Primary: FfmpegH264Writer (libx264 CRF 18/15/12, SPLAT_FFMPEG_PATH override)
                   └─ Fallback: Upgraded Media Foundation High Profile (up to 120 Mbps) / AVFoundation
```

## `Spv1Scene` Normalization & Zero-Opacity-Doubling Pairing (`splat_core::splat_morph`)

Implemented in [splat_morph.rs](../../../desktop/crates/splat-core/src/splat_morph.rs):

- **Budgets:** `MIN_SPLAT_MORPH_BUDGET = 100_000`, `DEFAULT_SPLAT_MORPH_BUDGET = 1_500_000`, `MAX_SPLAT_MORPH_BUDGET = 2_500_000`.
- **Stage Normalization & External World-Space `+Z` Framing (`normalize_spv1_for_morph`):**
  - Camera-space reconstructions (`default_free_camera == false`) scale uniformly about `(0, 0, 0)` by `k = CANONICAL_STAGE_DEPTH_M / center_depth_metric` (`3.0 / center_depth_m`), shifting FP16 log-scales by `ln(k)` so projected 3DGS widths stay invariant.
  - External world-space `.ply`/`.splat` imports (`default_free_camera == true`, e.g., COLMAP or SuperSplat scenes centered around `[0, 0, 0]`) recenter using `scene.world_framing()`, scale by `(CANONICAL_STAGE_DEPTH_M * 0.75) / orbit_dist.max(0.05)`, shift log-scales accordingly, and place every splat in front of the Home camera at `z >= WORLD_MIN_Z` (`0.25`) centered at `Z = 3.0 m` with synthetic FOV metadata (`45°` vertical) so half the scene is never culled behind `-Z`.
  - Computes per-splat screen-space `edge_weights` (`0.0..=1.0`) on a `256×256` depth/luma grid so `Leak` and `Decimate` modifiers emphasize silhouettes and high-contrast contours.
- **Zero-Opacity-Doubling Pairing (`pair_spv1_scenes`):**
  - Equalizes unequal splat counts (`count_a != count_b`) across 5 swappable `PairingStrategy` modes (`SpatialGrid`, `DepthSorted`, `LuminanceSorted`, `ColorCluster`, `Random`) plus `SplatMorphTarget::{Scene, SinglePoint}`.
  - When duplicating anchors to match the larger scene, cloned slots have their resting alpha zeroed (`pair_meta.w` bit flags `1.0` / `2.0` mark cloned A/B anchors) so resting scenes at `t = 0` and `t = 1` **never double opacity** or over-darken silhouettes, while mid-transition positions, scales, rotations, and colors interpolate cleanly.
  - `PairedSplatScenes::from_native_single` pairs a single scene against itself in **native world coordinates** (preserving exact `HybridRenderer` OpenCV poses for Path 1 bookends without `normalize_spv1_for_morph` rescaling).

## `SplatMorphRenderer` (`splat_render::splat_morph` & `splat_morph.wgsl`)

Implemented in [splat_morph.rs](../../../desktop/crates/splat-render/src/splat_morph.rs) and [splat_morph.wgsl](../../../desktop/crates/splat-render/src/splat_morph.wgsl):

- **Resting 3DGS Parity (`bokeh == 0`):**
  - Uses the exact same OpenCV projection, `1.3 * half_fov` EWA Jacobian clamping, Mip-Splatting opacity compensation (`sqrt(det_orig / det_blur)` gated per scene via `effective_ewa_and_aa`), `3.33σ` oriented Gaussian quads, SH degrees `0..3` (`eval_sh_rest_a` / `eval_sh_rest_b` with shortest-arc quaternion `slerp_shortest`), and `target_is_srgb` conversion as `SplatRenderer`.
  - In **both** `SoftSolid` (`fs_solid_direct`, premultiplied alpha over target) and `AdditiveGlow` (`fs_solid_pass` + `fs_additive_pass` into `Rgba16Float` resolved by `fs_resolve_hdr` without darkening LDR colors), resting frames at `t = 0` and `t = 1` match `SplatRenderer` pixel-for-pixel.
- **Packed SH Storage Buffers (WebGPU 8-Buffer Baseline Compliance):**
  - Packs SH bands `1..3` per scene into one storage buffer indexed by `band * sh_meta.y + idx` (`a_sh_packed_buf`, `b_sh_packed_buf`), keeping total vertex-stage storage buffers at **7** (`a_pos_alpha_buf`, `a_geom_buf`, `b_pos_alpha_buf`, `b_geom_buf`, `pair_meta_buf`, `a_sh_packed_buf`, `b_sh_packed_buf`), safely within the `<= 8` WebGPU/DX12 baseline limit.
- **Per-Splat Anisotropic-to-Bokeh Covariance Morphing & `bokeh_blend`:**
  - `PointStyleConfig::bokeh_blend` (`0.0..=1.0`, default `1.0`, backwards-compatible `#[serde(default)]` on legacy preset JSON) controls how strongly `motion` morphs each splat's anisotropic 2D Gaussian ellipse `(rx_gauss, ry_gauss)` into a `1080px`-normalized soft bokeh disc (`r_bokeh`), blending both geometry radii and fragment falloff (`eval_morph_alpha`: Gaussian `exp(-0.5 * r^2)` ↔ `soft_disc_alpha`) plus optional `AdditiveGlow` HDR bloom (`fs_additive_pass` scaled by `bokeh`).
- **Async CPU Depth Sorting & `PreviewBudgetCap`:**
  - `AsyncMorphSorter` evaluates morphed world positions on a background thread and reuses `splat_render::sort_splats_depth` (65k-bucket IEEE-754 log-depth counting sort) whenever camera pose, `progress`, active modifier slots, or preview cap change.
  - `PreviewBudgetCap` (`Fast500k` = `500,000`, `Balanced1M` = `1,000,000` default, `Full` = uncapped) truncates live viewport previews for 60 FPS interactivity while `render_offscreen_rgba` and MP4 exports **always** render 100% of `splat_count`.

## Path 1 — Seamless Hybrid 3D Bookends (Option 1: Sharp 3DGS + Living Edge Leak)

- **Zero MoGe-3 Dependency & Default Bookend Preset:**
  - Path 1 bookends render directly from Hybrid 3D's own 3DGS assets using `SplatMorphRenderer` (`PairedSplatScenes::from_native_single`) at the **exact active Hybrid OpenCV pose** (`render_hybrid_stage` passes `&pose` to `render_hybrid_bookend_overlay`; `export_hybrid_mp4_with_bookends` evaluates `CameraMotionSampler::evaluate_at_time_with_home_return`).
  - Newly enabling `PointCloud` or `PhotoToPointCloud` intro/outro bookends in `video_panel.rs` (`set_bookend_intro_mode` / `set_bookend_outro_mode`) automatically upgrades an untouched `"Depth Desat Morph"` preset to `DEFAULT_BOOKEND_PRESET_NAME` (`"Heritage Leak"`) and sets `point_cloud_continuous_leak = true` (while preserving any user-customized preset).
- **Cutout `.glb`-Aware Splat Resolver (`HybridRenderer::resolve_bookend_spv1`):**
  - When any visible item is a `Mesh` with `cutout_applied == true` (meaning `street.spv1` has holes cut out behind the mesh), `resolve_bookend_spv1` strictly prefers: `fused.ply` (`load_bookend_fused_spv1`) → `<autosave_dir>/scene.spv1` or `scene.ply` → merged `street + all visible objects` (`merge_bookend_layers`), eliminating cutout holes in bookends.
  - When no cutout mesh is active, it prefers `merge_bookend_layers` (`street + ObjectDisplayMode::Splat` items, explicitly excluding waterfall `phase_b_spv1` splats) → `fused.ply` → autosave `scene.spv1`/`scene.ply`.
  - Reloading `hybrid/scene.json` or changing `local_autosave_dir` / `point_budget` invalidates `ViewportResources::invalidate_hybrid_bookend_cache` (`HybridBookendPairKey`).
- **Direct vs. Crossfade Export (`HybridRenderer::has_active_mesh_or_fx`):**
  - `has_active_mesh_or_fx()` returns `true` when any visible `.glb` mesh or any light, water, or mist effect is enabled.
  - When `false`, `export_hybrid_mp4_with_bookends` renders the sharp 3DGS bookend **directly** through `SplatMorphRenderer` without a crossfade seam; when `true`, it crossfades cleanly via `composite_bookend_layers_rgba` (avoiding Hybrid bleed mid-`Photo → Cloud`) and seamlessly locks/releases Home return legs (`evaluate_at_time_with_home_return`).

## Path 2 — Transition Studio Auto-3DGS & `splat_cache`

- **Supported Inputs (`classify_transition_drop_path`):**
  - **Saved Scenes Picker:** Per-slot `Saved Scene…` dropdown and Left Dock `A`/`B` buttons load both local autosaves (`SavedSceneOrigin::Local(dir)` → `LoadTransitionSlotScene`) and server-saved autosaves (`SavedSceneOrigin::Server { folder }` → `LoadTransitionSlotServerScene`, downloading `viewer_url` / `url` / `hybrid_scene_url`, applying server metadata, normalizing via `normalize_spv1_for_morph`, and badging `"3DGS · Server"`).
  - **3DGS Files & Bundles:** `.spv1`, `.ply`, `.splat`, Hybrid `scene.json`, or autosave/hybrid folders (`LoadTransitionSlotScene`, preserving `scene.json` camera metadata and cutout/merged priority).
  - **Raw Photos (`ReconstructTransitionSlotPhoto`):**
    1. Computes `SHA-256` 16-hex prefix of image bytes and checks `<data_dir>/splat_cache/<hash16>_gsrefine_high.spv1`. On a valid, normalizable `SPV1` hit, loads immediately offline with badge `"3DGS · Cached"`.
    2. On a cache miss, requires the local Python/CUDA bridge (`python_bridge_enabled == true`, `status.ready == true`) and enforces **`validate_bridge_for_gs_refine` (`status.gs_refine_available == true`)** — **never** falling back to MoGe-3 and **never** writing un-normalizable/invalid `SPV1` data into `splat_cache/`.
    3. Submits `BridgeJobOptions { mode: "full", quality: "high", ... }`, streams progress (`TransitionSlotProgress`), validates and normalizes `SPV1`, writes `<hash16>_gsrefine_high.spv1` atomically via `write_spv1_atomic`, and calls `handle_refresh_autosaves` (`SavedScenesListed`) so the Saved Scenes dock refreshes automatically.

## DaVinci-Ready MP4 Export (`splat-video/src/ffmpeg_writer.rs` & `mf_writer.rs`)

- **Primary FFmpeg `libx264` Writer (`FfmpegH264Writer`):**
  - Discovers `SPLAT_FFMPEG_PATH` first, then `ffmpeg` on `PATH` (`probe_default_ffmpeg`, verifying `libx264` encoder support), spawning with `CREATE_NO_WINDOW` on Windows and draining `stderr` safely on a background thread.
  - Encodes strictly DaVinci-Resolve-Free-compatible H.264 MP4s: **8-bit `yuv420p`**, **`-profile:v high`**, progressive even dimensions, Rec.709 color tags (`scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv`, `-x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709`, `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv`), GOP `2 * fps`, and `-movflags +faststart`.
  - **`VideoQuality` Tiers:**
    - `Standard`: CRF `18`, preset `medium`
    - `High` (default): CRF `15`, preset `medium`
    - `Master`: CRF `12`, preset `slow`
- **Upgraded Native Fallback (`UnifiedVideoWriter`):**
  - When `ffmpeg` (`libx264`) is missing or fails to initialize, `UnifiedVideoWriter` falls back cleanly to the platform encoder without leaking `.tmp.mp4` (`TempFileGuard`):
  - **Windows (`mf_writer.rs`):** Requests `eAVEncH264VProfile_High` (`MF_MT_MPEG2_PROFILE`) with BT.709 matrix/primaries/transfer and `MFNominalRange_16_235` (falling back to default profile if a driver rejects explicit High Profile), with `compute_target_bitrate` scaled by resolution, FPS, and `VideoQuality` up to `MAX_H264_BITRATE_BPS = 120_000_000` (`120 Mbps`: e.g., at 30 FPS, 1080p `20/35/55 Mbps`, 1440p `32/55/85 Mbps`, 4K `50/85/120 Mbps`).
  - **macOS (`avf_writer.rs` / `avf_writer.m`):** `AVAssetWriter` + VideoToolbox H.264 using the same `compute_target_bitrate` tiers.

## Controls & UI (`desktop/crates/splat-app/src/ui/`)

- **Path 2 Inspector ([point_cloud_panel.rs](../../../desktop/crates/splat-app/src/ui/point_cloud_panel.rs)):**
  - **Scene Inputs (`Scene A`, optional `Scene B`):** `Saved Scene…` picker (local & server), `Pick A` / `Pick B` (`.spv1`/`.ply`/`.splat`/photos), `Clear B` for Single Scene Mode, provenance/cache badge (`3DGS · Cached`, `3DGS · gs-refine`, `3DGS · Saved Scene`, `3DGS · Server`, `3DGS · Hybrid`, `3DGS · Imported`), and live reconstruction progress text.
  - **Preset & Pairing (`100k–2.5M`, default `1.5M`):** `PairingStrategy` selector, `Splat Budget` slider (`100k–2.5M`, `50k` step), and `Camera Arc` (`0–25°`).
  - **Splat Style:** `Preview Quality` (`Fast (500k)` | `Balanced (1M)` | `Full`), `Soft Solid | Additive Glow`, `Size (Radius)`, `Motion Size`, `Softness`, **`Bokeh Blend` (`0.00–1.00`)**, `Bokeh Near`, `Glow Boost`, and background RGB picker.
  - **Modifiers (`N/8`) & Export Video:** 8-slot stack (`Morph`, `Leak`, `Noise`, `Wind`, `Decimate`) plus **Quality (`Standard | High | Master`)** and live `encoder_badge_label` (`H.264 · FFmpeg (High · CRF 15)` or `H.264 · Native (High)`).
- **Path 1 Bookends & Video Quality ([video_panel.rs](../../../desktop/crates/splat-app/src/ui/video_panel.rs)):**
  - **Intro / Outro Modes** (`None | Photo | Point Cloud | Photo → Cloud`), **PC Preset** (defaults to `"Heritage Leak"` + **Continuous Leak** checked on newly enabling a `PointCloud` bookend), and **Quality (`Standard | High | Master`)** with live encoder badge.

## Failure & Fallback Modes

- **Missing `gs-refine` on raw-photo Path 2 drop:** `validate_bridge_for_gs_refine` rejects `gs_refine_available == false` with a clear actionable error and leaves `splat_cache/` untouched (never falling back to MoGe-3).
- **Corrupt/un-normalizable `SPV1` from cache or bridge:** `normalize_spv1_for_morph` rejects non-finite/degenerate scenes before `write_spv1_atomic`, preventing cache poisoning.
- **Missing or failing `ffmpeg`:** `UnifiedVideoWriter::new` transparently falls back to Media Foundation High Profile (or AVFoundation on macOS) with zero orphaned `.tmp.mp4` files.
- **Cutout `.glb` holes in Hybrid bookends:** `resolve_bookend_spv1` routes around holed `street.spv1` via `fused.ply` / autosave `scene.spv1` / merged visible objects.
- **Frontend & Globe isolation:** Zero changes are made to retired `frontend/`/`web/` or the separate `globe/` / `MGP1` / `GLP1` pipeline.
