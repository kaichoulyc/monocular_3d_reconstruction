# 3DGS-Always Transitions, Seamless Hybrid Bookends, and DaVinci-Ready MP4 Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade Desktop App Path 1 Hybrid bookends and Path 2 Transition Studio to always render and morph full 3D Gaussian Splats (`SplatMorphRenderer`) with razor-sharp resting parity and per-splat bokeh breakup, while upgrading all desktop MP4 exports to DaVinci-Resolve-safe high-quality H.264 (`ffmpeg` CRF + upgraded native fallback).

**Architecture:** `splat-core` adds `Spv1Scene` stage normalization, screen-space edge weighting, and zero-opacity-doubling pairing (`PairedSplatScenes`). `splat-render` builds a unified `SplatMorphRenderer` (`splat_morph.wgsl`) that matches `SplatRenderer` pixel-for-pixel at rest (`bokeh == 0`), morphs per-splat 2D covariance into glowing bokeh/ember discs as `motion` rises, reuses `sort_splats_depth` on CPU, and integrates directly with `HybridRenderer`'s own splats for Option 1 Living Edge Leak bookends. `splat-video` introduces a unified `VideoQuality` tier and `FfmpegH264Writer` (8-bit `yuv420p` High Profile Rec.709 `+faststart`) with an upgraded Media Foundation fallback across every export path, and `splat-app` wires Saved Scene pickers, raw-photo auto-3DGS (`gs-refine` + Saved Scenes), preview caps, and quality selectors.

**Tech Stack:** Rust 2021 (`wgpu`, `glam`, `bytemuck`, `egui`, `windows` Media Foundation, `ffmpeg` subprocess CLI), WGSL shaders, existing Python/CUDA bridge (`POST /api/jobs`, `reconstruct_job_full`, `GET /api/status`).

**Spec:** `docs/superpowers/specs/2026-12-27-3dgs-morph-transitions-video-quality-design.md`

## Global Constraints

- **Desktop App only:** All changes stay within `desktop/crates/{splat-core,splat-render,splat-video,splat-bridge,splat-app}` and docs; Web UI is retired and forbidden.
- **DaVinci Resolve Free (Windows) MP4 compatibility:** All exported MP4s MUST be 8-bit `yuv420p` H.264 High Profile, Rec.709 (`bt709`, limited `tv` range), progressive, even dimensions, `+faststart` (never 10-bit or 4:4:4).
- **Zero regression on Globe / `MGP1`:** Do NOT delete or break `MGP1` codec, `PointCloudData`, `PointCloudRenderer` public compatibility if referenced, or Python `PointCloudExtractor`.
- **Backward-compatible JSON:** Existing saved `PointCloudPreset` JSON and `effects.json` files MUST deserialize cleanly via `#[serde(default)]`.
- **Quality gates (`AGENTS.md`):** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`; keep `docs/kb/` and `README.md` synced with refreshed `Verified against:` commits.
- **Windows DX12 test note:** If parallel `wgpu` tests hit a transient DX12 `0xc0000005`, re-run `splat-render` tests with `-- --test-threads=1` to confirm determinism.

## Review Focus

1. **Unequal-count pairing opacity doubling / NaN splats:** Pairing `count_a = 100` with `count_b = 500` (or scenes containing zero-alpha/degenerate splats) MUST NOT double opacity at `t = 0`/`t = 1` or emit NaN/Inf (`Task 1`: `test_pair_spv1_unequal_counts_zero_resting_alpha_doubling`).
2. **External world-space `.ply`/`.splat` (`default_free_camera == true`) negative-Z culling:** Dropping a COLMAP/SuperSplat scene centered at `[0, 0, 0]` MUST recenter and place all splats in `+Z` in front of the Home camera rather than culling half the scene (`Task 1`: `test_normalize_world_space_places_all_splats_in_front_of_home_camera`).
3. **Resting 3DGS parity & `AdditiveGlow` LDR preservation:** At `t = 0` (`bokeh == 0`), `SplatMorphRenderer` in BOTH `SoftSolid` and `AdditiveGlow` modes MUST match `SplatRenderer` pixels without blur, gamma shift, or tone-map darkening (`Task 2`: `test_splat_morph_rest_parity_matches_splat_renderer_in_both_blend_modes`).
4. **Missing/failing `ffmpeg` or non-DaVinci H.264 metadata:** `ffmpeg` exports MUST verify `h264`/`High`/`yuv420p`/`bt709`/`tv`; missing or failing `ffmpeg` MUST fall back cleanly to upgraded native Media Foundation without hanging or leaking `.tmp.mp4` (`Task 4`: `test_ffmpeg_roundtrip_davinci_h264_high_bt709`, `test_missing_ffmpeg_falls_back_to_native_writer`).
5. **Cutout `.glb` holes & silent MoGe-3 fallback on missing `gs-refine`:** Path 1 cutout meshes MUST resolve full splats (`fused.ply` / `scene.spv1` / merged object splats) instead of holed `street.spv1`, and Path 2 raw-photo auto-3DGS MUST error cleanly when `gs_refine_available == false` instead of poisoning `splat_cache/` (`Task 3`: `test_resolve_bookend_spv1_prefers_fused_when_cutout_mesh_active`; `Task 6`: `test_raw_photo_slot_rejects_missing_gs_refine_without_poisoning_cache`).

---

## File Structure Map

- `desktop/crates/splat-core/src/splat_morph.rs` *(create)* — `Spv1Scene` normalization (camera-space projective + world-space `+Z` framing), `256×256` edge weights, importance-stratified budget sampling, zero-opacity-doubling pairing, SH band padding, `from_native_single`.
- `desktop/crates/splat-core/src/lib.rs` *(modify)* — re-export `splat_morph` public types & functions.
- `desktop/crates/splat-render/src/point_cloud_types.rs` *(modify)* — add `bokeh_blend`, `PreviewBudgetCap`, raise `DEFAULT_POINT_BUDGET` (`1_500_000`) & `MAX_POINT_BUDGET` (`2_500_000`), add `DEFAULT_BOOKEND_PRESET_NAME`.
- `desktop/crates/splat-render/src/hybrid_types.rs` *(modify)* — update default Path 1 bookend helpers (`Heritage Leak`, `continuous_leak = true` on new selection while keeping serde backward-compatible).
- `desktop/crates/splat-render/src/splat_morph.wgsl` *(create)* — unified 3DGS + 8-slot modifier stack + per-splat covariance-to-bokeh morphing + SH0–SH3 + two-pass linear HDR `AdditiveGlow` resolve shader.
- `desktop/crates/splat-render/src/splat_morph.rs` *(create)* — `SplatMorphRenderer`, `SplatMorphFrameParams`, deterministic CPU `Morph` position evaluator + `sort_splats_depth` (sync export + async preview thread + `PreviewBudgetCap`).
- `desktop/crates/splat-render/src/hybrid.rs` *(modify)* — `has_active_mesh_or_fx()` and `resolve_bookend_spv1()` (cutout-aware, phase-B-excluded).
- `desktop/crates/splat-render/src/lib.rs` *(modify)* — re-export `SplatMorphRenderer`, `SplatMorphFrameParams`, `PreviewBudgetCap`, `DEFAULT_BOOKEND_PRESET_NAME`.
- `desktop/crates/splat-video/src/ffmpeg_writer.rs` *(create)* — cached `ffmpeg`/`libx264` probe + hidden `CREATE_NO_WINDOW` raw RGBA8 pipe writer with DaVinci-safe Rec.709 High Profile CRF flags and stderr drain thread.
- `desktop/crates/splat-video/src/mf_writer.rs` *(modify)* — H.264 High Profile (graceful fallback), Rec.709 attributes, `120 Mbps` cap.
- `desktop/crates/splat-video/src/lib.rs` *(modify)* — `VideoQuality`, `ActiveVideoEncoder`, `active_video_encoder()`, unified `VideoWriter` dispatch, `compute_target_bitrate(..., quality)`, Path 1 `HybridPointCloudBookend` switched to `SplatMorphRenderer` + Option 1 Living Edge Leak.
- `desktop/crates/splat-video/src/point_cloud_video.rs` *(modify)* — switch `export_point_cloud_mp4` to `SplatMorphRenderer` + `VideoQuality`.
- `desktop/crates/splat-app/src/state.rs` *(modify)* — 3DGS slot state (`Spv1Scene`, `PairedSplatScenes`, `PreviewBudgetCap`, `VideoQuality`, progress text), new `WorkerCommand`/`WorkerEvent` variants.
- `desktop/crates/splat-app/src/worker.rs` *(modify)* — `splat_cache/<hash16>_gsrefine_high.spv1`, Saved Scene / `.spv1`/`.ply`/`.splat` / Hybrid `scene.json` slot loader, raw-photo auto-3DGS (`gs_refine_available` gate + Saved Scenes refresh), Path 1 zero-MoGe-3 bookend export, Path 2 `SplatMorphRenderer` export.
- `desktop/crates/splat-app/src/ui/viewport_stage.rs` *(modify)* — live `SplatMorphRenderer` preview for Path 1 bookends (instant, zero cache warning) and Path 2 Transition Studio (with `PreviewBudgetCap`).
- `desktop/crates/splat-app/src/ui/point_cloud_panel.rs` *(modify)* — Saved Scenes picker, 3DGS file/photo drop, `Bokeh Blend`, `Splat Budget` up to `2.5M`, `Preview Quality`, `VideoQuality` + encoder badge.
- `desktop/crates/splat-app/src/ui/video_panel.rs` *(modify)* — `VideoQuality` selector + encoder badge on Full Scene & Hybrid 3D export; default `"Heritage Leak"` + `continuous_leak = true` when enabling Path 1 `PointCloud` bookends.
- `docs/kb/**` & `README.md` *(modify)* — synchronized documentation with refreshed `Verified against:` commit hashes.

---

### Task 1: `splat-core` — `Spv1Scene` Normalization, Edge Weighting, and Zero-Opacity-Doubling Pairing

**Files:**
- Create: `desktop/crates/splat-core/src/splat_morph.rs`
- Modify: `desktop/crates/splat-core/src/lib.rs`
- Test: inline `#[cfg(test)] mod tests` in `desktop/crates/splat-core/src/splat_morph.rs`

**Interfaces:**
- Consumes: `Spv1Scene`, `CANONICAL_STAGE_DEPTH_M`, `PairingStrategy`, `CoreError`, `decode_smallest_three_quat`, `encode_smallest_three_quat`, `spv1::center_depth_metric`.
- Produces (re-exported from `splat_core`):
  - `pub const DEFAULT_SPLAT_MORPH_BUDGET: usize = 1_500_000;`
  - `pub const MAX_SPLAT_MORPH_BUDGET: usize = 2_500_000;`
  - `pub const MIN_SPLAT_MORPH_BUDGET: usize = 100_000;`
  - `pub struct NormalizedSpv1 { pub scene: Spv1Scene, pub edge_weights: Vec<f32>, pub normalized_depth_m: f32 }`
  - `pub enum SplatMorphTarget { Scene(NormalizedSpv1), SinglePoint { position_cv: [f32; 3], color_srgb: [f32; 3], spread: f32 } }`
  - `pub struct PairedSplatScenes { pub count: usize, pub width_a: u32, pub height_a: u32, pub focal_a: f32, pub width_b: u32, pub height_b: u32, pub focal_b: f32, pub sh_degree: u8, pub sh_scales_a: [f32; 3], pub sh_scales_b: [f32; 3], pub ewa_filter_a: f32, pub ewa_filter_b: f32, pub antialiased_a: bool, pub antialiased_b: bool, pub a_pos_alpha: Vec<[f32; 4]>, pub a_geom: Vec<[u32; 4]>, pub b_pos_alpha: Vec<[f32; 4]>, pub b_geom: Vec<[u32; 4]>, pub pair_meta: Vec<[f32; 4]>, pub a_sh_bands: Vec<Vec<[u32; 4]>>, pub b_sh_bands: Vec<Vec<[u32; 4]>> }`
    *(Note: `pair_meta[i] = [edge_a, edge_b, seed_01, flags]`, where `seed_01` is deterministic in `[0, 1)`.)*
  - `pub fn normalize_spv1_for_morph(scene: &Spv1Scene) -> Result<NormalizedSpv1, CoreError>`
  - `pub fn pair_spv1_scenes(a: &NormalizedSpv1, target: &SplatMorphTarget, strategy: PairingStrategy, budget: usize) -> Result<PairedSplatScenes, CoreError>`
  - `impl PairedSplatScenes { pub fn from_native_single(scene: &Spv1Scene, budget: usize) -> Result<Self, CoreError> }`

- [ ] **Step 1: Write the failing unit tests in `desktop/crates/splat-core/src/splat_morph.rs`**

Write tests pinning:
- `test_normalize_camera_space_preserves_screen_projection_and_scale`: constructs a camera-space `Spv1Scene` (`default_free_camera = false`, median depth `6.0m`), calls `normalize_spv1_for_morph`, asserts median depth is `CANONICAL_STAGE_DEPTH_M` (`3.0 ± 1e-3`), every `(x/z, y/z)` is unchanged within `1e-5`, and `exp(log_scale_new) / z_new == exp(log_scale_old) / z_old` within `1e-3`.
- `test_normalize_world_space_places_all_splats_in_front_of_home_camera`: constructs a `default_free_camera = true` scene straddling `[-2..2]` on X/Y/Z, calls `normalize_spv1_for_morph`, asserts all normalized splats have `z > 0.1`, median `z` is near `CANONICAL_STAGE_DEPTH_M`, and `focal > 0.0` (45° synthetic FOV if missing).
- `test_pair_spv1_unequal_counts_zero_resting_alpha_doubling`: pairs `count_a = 100` (all `alpha = 0.8`) with `count_b = 500` (all `alpha = 0.7`, plus 2 zero-alpha splats) under all 5 `PairingStrategy` modes; asserts `paired.count == 500`, exactly `100` slots in `a_pos_alpha` have `alpha > 0.0` and the other `400` have `alpha == 0.0` (cloned spatial anchors, zero opacity doubling), and zero NaN/Inf in `a_pos_alpha`, `b_pos_alpha`, `pair_meta`.
- `test_pair_spv1_sh_degree_mismatch_zero_pads_higher_bands`: pairs `sh_degree = 3` scene with `sh_degree = 0` scene; asserts `paired.sh_degree == 3`, `a_sh_bands.len() == 3`, `b_sh_bands.len() == 3`, and neutral `128` (`0x80808080`) zero-delta snorm bytes in `b_sh_bands`.
- `test_pair_spv1_downsampling_respects_budget_and_native_single_preserves_world_coords`: verifies `count > budget` downsamples to `budget`, `SplatMorphTarget::SinglePoint` converges to target position, and `from_native_single` leaves world coordinates unscaled.

- [ ] **Step 2: Run tests to verify compilation/test failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-core splat_morph`
Expected: FAIL (module/functions not yet implemented).

- [ ] **Step 3: Implement `splat_morph.rs` and re-export in `splat-core/src/lib.rs`**

Implement:
- `normalize_spv1_for_morph`:
  - Validate `scene.count > 0`, finite positions, positive dims.
  - Camera-space (`!scene.default_free_camera`): `scale = CANONICAL_STAGE_DEPTH_M / median_z`, multiply `xyz` by `scale`, unpack half-float `log_scale[0..3]` from `geom[i]` (`.0` = `half2(ls0, ls1)`, `.1` = `half2(ls2, dc_r)`), add `scale.ln()` clamped to `[-15.0, 10.0]`, repack into `geom[i]`.
  - World-space (`scene.default_free_camera`): use `scene.world_framing()` `(center, orbit_dist)`; compute `scale = (CANONICAL_STAGE_DEPTH_M * 0.75) / orbit_dist.max(0.05)` so the entire cloud fits comfortably in `+Z` centered at `[0.0, 0.0, CANONICAL_STAGE_DEPTH_M]`, translate `(p - center) * scale + [0, 0, CANONICAL_STAGE_DEPTH_M]`, clamp min `z >= 0.25`, shift `log_scale` by `scale.ln()`, and synthesize `focal = 0.5 * height / (22.5_f32.to_radians()).tan()` if `!scene.focal.is_finite() || scene.focal <= 0.0`.
  - Compute `edge_weights`: project active splats to a `256×256` grid recording min/mean depth & luminance per occupied cell; score each splat by max depth jump (`|z - neighbor_z| / z`) + `0.6 * luma_grad` normalized to `[0, 1]` (safe fallback `0.5` if degenerate).
- `pair_spv1_scenes`:
  - Clamp `budget` to `1..=MAX_SPLAT_MORPH_BUDGET` (with UI defaulting to `DEFAULT_SPLAT_MORPH_BUDGET` and slider bounded `MIN_SPLAT_MORPH_BUDGET..=MAX_SPLAT_MORPH_BUDGET`).
  - Importance-stratified downsampling when `len > budget`: score each splat by `alpha * (exp(max_ls) / z.max(0.05))`, partition spatially or keep top-importance + deterministic stride so silhouettes stay dense.
  - Apply `PairingStrategy` ordering (`SpatialGrid`, `DepthSorted`, `LuminanceSorted`, `ColorCluster`, `Random` — reusing deterministic hashing patterns from `point_cloud.rs`).
  - Equalize unequal counts: `target_n = a_idx.len().max(b_idx.len()).min(budget)`. For the shorter side of length `m < target_n`, map the `m` real splats evenly across `0..target_n` (`slot = (i * target_n) / m`) and fill intervening slots by cloning the nearest mapped anchor's position/geom/SH with **`pos_alpha[3] = 0.0`**!
  - Pad SH bands: neutral zero-delta packed word is `0x8080_8080` (`[0x8080_8080; 4]`) because `shader.wgsl::unpack_snorm4x8u` maps `128 -> 0.0`!
- `PairedSplatScenes::from_native_single`: computes `edge_weights` on the unscaled `Spv1Scene` (no `3.0m` rescaling), downsamples if `scene.count > budget`, and sets A == B so `SplatMorphRenderer` renders in exact native Hybrid world coordinates.

- [ ] **Step 4: Run `splat-core` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-core; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-core --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 1**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-core/src/splat_morph.rs desktop/crates/splat-core/src/lib.rs
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(core): add Spv1Scene morph normalization and zero-alpha-doubling pairing"
```

---

### Task 2: `splat-render` — Preset Extensions & Unified `SplatMorphRenderer` (`splat_morph.rs` + `splat_morph.wgsl`)

**Files:**
- Modify: `desktop/crates/splat-render/src/point_cloud_types.rs`
- Modify: `desktop/crates/splat-render/src/hybrid_types.rs`
- Create: `desktop/crates/splat-render/src/splat_morph.wgsl`
- Create: `desktop/crates/splat-render/src/splat_morph.rs`
- Modify: `desktop/crates/splat-render/src/lib.rs`
- Test: inline `#[cfg(test)] mod tests` in `desktop/crates/splat-render/src/splat_morph.rs` and `point_cloud_types.rs`

**Interfaces:**
- Consumes: `PairedSplatScenes`, `Spv1Scene` (Task 1), `sort_splats_depth`, `SortScratch`, `CameraPose`, `PointCloudPreset`, `PointCloudBlendMode`, `ModifierSlot`, `RenderError`, `create_headless_device`, `opencv_look_at_rot`, `SplatRenderer` (for parity tests).
- Produces (re-exported from `splat_render`):
  - `PointStyleConfig::bokeh_blend: f32` (`#[serde(default = "default_one")]`)
  - `DEFAULT_POINT_BUDGET = 1_500_000`, `MAX_POINT_BUDGET = 2_500_000`
  - `pub const DEFAULT_BOOKEND_PRESET_NAME: &str = "Heritage Leak";`
  - `pub enum PreviewBudgetCap { Fast500k, #[default] Balanced1M, Full }` (with `pub fn max_splats(self) -> Option<usize>` and `pub fn label(self) -> &'static str`)
  - `pub struct SplatMorphFrameParams { pub progress: f32, pub time_s: f32, pub loop_duration_s: f32, pub endpoint_lock_override: Option<bool>, pub bookend_intensity: f32 }` (with `Default` setting `bookend_intensity: 1.0`)
  - `pub struct SplatMorphRenderer` with:
    - `pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self`
    - `pub fn set_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>)`
    - `pub fn upload_pair(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pair: &PairedSplatScenes)`
    - `pub fn clear(&mut self)`
    - `pub fn splat_count(&self) -> u32`
    - `pub fn set_preview_cap(&mut self, cap: PreviewBudgetCap)`
    - `pub fn poll_async_sort(&mut self, queue: &wgpu::Queue) -> bool`
    - `pub fn render_to_color_view(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target_view: &wgpu::TextureView, size: (u32, u32), pose: &CameraPose, preset: &PointCloudPreset, frame: &SplatMorphFrameParams) -> Result<(), RenderError>`
    - `pub fn render_offscreen_rgba(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pose: &CameraPose, size: (u32, u32), preset: &PointCloudPreset, frame: &SplatMorphFrameParams) -> Result<Vec<u8>, RenderError>`

- [ ] **Step 1: Write failing tests for preset backward compatibility and headless `SplatMorphRenderer` parity**

Add tests in `point_cloud_types.rs` and `splat_morph.rs`:
- `test_legacy_point_cloud_preset_json_defaults_bokeh_blend_to_one`: deserializes a v1 `PointCloudPreset` JSON lacking `bokeh_blend` and asserts `preset.style.bokeh_blend == 1.0`.
- `test_splat_morph_rest_parity_matches_splat_renderer_in_both_blend_modes`: builds a synthetic multi-splat anisotropic `Spv1Scene` (including SH1, rotated ellipses, overlapping depths), renders with `SplatRenderer::render_offscreen_pose_rgba`, and renders the same scene via `PairedSplatScenes::from_native_single` in `SplatMorphRenderer` at `progress = 0.0, bookend_intensity = 0.0` under BOTH `SoftSolid` and `AdditiveGlow`; asserts max per-channel pixel diff `<= 3` (and PSNR `> 45 dB`) against `SplatRenderer`.
- `test_splat_morph_bokeh_morphing_and_bokeh_blend_zero`: renders a paired A→B scene at `progress = 0.5` with `bokeh_blend = 1.0` vs `bokeh_blend = 0.0`, asserting both produce valid non-empty frames and visibly differ when an elongated ellipsoid morphs into a circular bokeh dot.
- `test_splat_morph_bookend_intensity_scales_leak_from_zero_to_full`: renders single scene with `Heritage Leak` at `bookend_intensity = 0.0` (must match resting `SplatRenderer`) vs `bookend_intensity = 1.0` (must show displaced glowing embers while stationary core pixels remain intact).

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render splat_morph -- --test-threads=1`
Expected: FAIL (module/types not implemented).

- [ ] **Step 3: Update `point_cloud_types.rs`, `hybrid_types.rs`, and implement `splat_morph.wgsl` + `splat_morph.rs`**

Key shader & renderer invariants:
- `splat_morph.wgsl`:
  - Reuse exact `decode_quat`, `unpack_snorm4x8u`, `eval_sh_rest` (for both A and B, blended by `t_morph`), EWA + mip compensation math from `shader.wgsl`, plus the 8-slot `ModifierSlot` loop (`OP_DECIMATE`, `OP_MORPH`, `OP_LEAK`, `OP_NOISE`, `OP_WIND`) from `point_cloud.wgsl`.
  - Scale `Leak`, `Noise`, `Wind` envelopes by `clamp(u.timing_extra.x, 0.0, 1.0)` (`bookend_intensity`).
  - Interpolate `log_scale`, `slerp_shortest(q_a, q_b, t_morph)` (flipping `q_b` if `dot(q_a, q_b) < 0.0`), `alpha = mix(a_a, a_b, t_morph) * alpha_mul`, `dc + sh`, and `ewa`.
  - Compute `bokeh = clamp(motion * u.style_0_extra.x, 0.0, 1.0)` (`bokeh_blend`).
  - At `bokeh == 0.0`: project exact 2D ellipse `(rx, ry, axis, max_sigma)` and fragment `exp(-0.5 * r2)` identically to `shader.wgsl`.
  - For `bokeh > 0.0`: blend `(rx, ry)` smoothly toward isotropic `r_bokeh = size_px * (frame.y / 1080.0) * (1.0 + motion_size_scale * motion) * bokeh_near_scale`, blend fragment alpha between Gaussian `exp(-0.5 * r2)` and `soft_disc_alpha(local / max_sigma, softness, eff_alpha)`, and boost color by `1.0 + glow_boost * bokeh`.
  - `SoftSolid` pipeline: single-pass premultiplied alpha (`ONE, ONE_MINUS_SRC_ALPHA`), `target_is_srgb` linear conversion identical to `shader.wgsl`.
  - `AdditiveGlow` pipeline: two-pass `Rgba16Float` linear target:
    - Pass 1 (`fs_solid_pass`): outputs `(rgb_lin * alpha_solid, alpha_solid)` where `alpha_solid = alpha * (1.0 - bokeh)` with premultiplied alpha blending (`ONE, ONE_MINUS_SRC_ALPHA`).
    - Pass 2 (`fs_additive_pass`): outputs `(rgb_lin_hdr * alpha_add, 0.0)` where `alpha_add = alpha * bokeh` with additive blending (`ONE, ONE`).
    - Resolve pass (`fs_resolve_hdr`): composites `accum.rgb + bg_lin * (1.0 - clamp(accum.a, 0.0, 1.0))`, applies smooth shoulder roll-off ONLY for components `> 1.0` (`select(c, 1.0 + (c - 1.0) / (1.0 + (c - 1.0)), c > 1.0)` so `[0, 1]` LDR pixels are **bit-for-bit untouched**!), then `linear_to_srgb` when `target_is_srgb == 0`.
- `splat_morph.rs`:
  - CPU deterministic `compute_morph_sort_positions(pair, preset, progress)` evaluating the active `Morph` slot (`stagger`, `z_arc`, `swirl`) so `sort_splats_depth` orders splats accurately at every `progress`.
  - Offscreen export (`render_offscreen_rgba`): synchronous `sort_splats_depth` on full `pair.count` every frame (zero stale sort, ignores `preview_cap`).
  - Live preview (`render_to_color_view`): spawns a dedicated background morph-sort thread (coalescing camera pose / progress / preset revisions), filters to `preview_cap.max_splats()` via deterministic stride when capped, and immediately uses an initial synchronous sort on first upload so the first frame is never blank.
- `hybrid_types.rs`:
  - Keep existing `OverlayTransitionData::default()` backward-compatible for deserialized files lacking `point_cloud_continuous_leak`, and export `DEFAULT_BOOKEND_PRESET_NAME = "Heritage Leak"` for newly enabled bookends in UI.

- [ ] **Step 4: Run `splat-render` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render -- --test-threads=1; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 2**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-render/src/point_cloud_types.rs desktop/crates/splat-render/src/hybrid_types.rs desktop/crates/splat-render/src/splat_morph.wgsl desktop/crates/splat-render/src/splat_morph.rs desktop/crates/splat-render/src/lib.rs
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(render): add unified SplatMorphRenderer with 3DGS rest parity and bokeh morphing"
```

---

### Task 3: `splat-render` — Hybrid 3D Bookend Splat Source Resolver & Active FX Detection

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Test: inline `#[cfg(test)] mod tests` in `desktop/crates/splat-render/src/hybrid.rs`

**Interfaces:**
- Consumes: `HybridRenderer` (`street_spv1`, `object_spv1_cache`, `fused_ply_rel`, `scene_dir`, `items`, `effects`, `merge_spv1_layers`, `import_scene_file`).
- Produces:
  - `impl HybridRenderer {`
    - `pub fn has_active_mesh_or_fx(&self) -> bool`
    - `pub fn resolve_bookend_spv1(&mut self, autosave_dir: Option<&Path>) -> Option<Arc<Spv1Scene>>`
  - `}`

- [ ] **Step 1: Write failing tests in `desktop/crates/splat-render/src/hybrid.rs`**

Write tests pinning:
- `test_has_active_mesh_or_fx_detects_meshes_lights_water_and_mist`: verifies returns `false` when no visible `Mesh` items and `lights` empty + `!water.enabled` + `!mist.enabled`; returns `true` for each of: visible `Mesh` item, enabled light emitter, `water.enabled = true`, `mist.enabled = true`.
- `test_resolve_bookend_spv1_prefers_fused_when_cutout_mesh_active`: creates a temp Hybrid dir with `street.spv1` (2 splats), `fused.ply` (5 splats), and a visible `Mesh` item with `cutout_applied = true`; asserts `resolve_bookend_spv1` returns the 5-splat `fused.ply` instead of the holed 2-splat `street.spv1`.
- `test_resolve_bookend_spv1_merges_street_and_splat_items_excluding_phase_b`: verifies normal (no cutout mesh) scene merges `street_spv1` + visible `ObjectDisplayMode::Splat` items without including `phase_b_spv1` water duplicates, and falls back to `autosave_dir/scene.spv1` when `street_spv1` and `fused_ply` are absent.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render test_resolve_bookend_spv1 -- --test-threads=1`
Expected: FAIL (methods not defined).

- [ ] **Step 3: Implement `has_active_mesh_or_fx` and `resolve_bookend_spv1` in `desktop/crates/splat-render/src/hybrid.rs`**

Implement:
- `has_active_mesh_or_fx`: returns `true` if any item has `display == ObjectDisplayMode::Mesh` (and is visible), OR `self.effects.lights.iter().any(|l| l.enabled && l.intensity > 0.0)`, OR `self.effects.water.enabled`, OR `self.effects.mist.enabled`.
- `resolve_bookend_spv1`:
  - Check `has_cutout_mesh`: any item with `display == ObjectDisplayMode::Mesh && cutout_applied`.
  - Helper to load `fused_ply_rel` (cached in a field `bookend_fused_spv1_cache: Option<Arc<Spv1Scene>>` cleared on `load_scene_json`) and helper to load `autosave_dir/{scene.spv1, scene.ply}`.
  - When `has_cutout_mesh`: try `fused.ply` → `autosave_dir` (`scene.spv1`/`scene.ply`) → merge `street_spv1` + every visible item's `splat_ply` (loading missing `splat_ply` lazily).
  - Otherwise: merge `street_spv1` + visible `ObjectDisplayMode::Splat` items (explicitly excluding `phase_b_spv1`) → `fused.ply` → `autosave_dir` (`scene.spv1`/`scene.ply`).

- [ ] **Step 4: Run `splat-render` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render -- --test-threads=1; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-render --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 3**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-render/src/hybrid.rs
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(render): add cutout-aware Hybrid bookend splat resolver and FX check"
```

---

### Task 4: `splat-video` — DaVinci-Ready `VideoQuality`, `ffmpeg_writer.rs`, and Upgraded Native Encoders

*(Independent of Tasks 1–3 — can execute in parallel with Task 1!)*

**Files:**
- Create: `desktop/crates/splat-video/src/ffmpeg_writer.rs`
- Modify: `desktop/crates/splat-video/src/mf_writer.rs`
- Modify: `desktop/crates/splat-video/src/lib.rs`
- Modify: `desktop/crates/splat-video/src/point_cloud_video.rs` (only add `pub quality: VideoQuality` field to `PointCloudExportOptions` in this task; renderer switch happens in Task 5)
- Test: inline `#[cfg(test)] mod tests` in `ffmpeg_writer.rs`, `mf_writer.rs`, and `lib.rs`

**Interfaces:**
- Consumes: `VideoConfig`, `VideoError`, `validate_dimensions_and_config`, `TempFileGuard`, `temp_mp4_path`.
- Produces (re-exported from `splat_video`):
  - `#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)] pub enum VideoQuality { Standard, #[default] High, Master }` (with `pub fn crf(self) -> u8` returning `18 / 15 / 12`, `pub fn x264_preset(self) -> &'static str` returning `"medium" / "medium" / "slow"`, `pub fn label(self) -> &'static str`)
  - `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum ActiveVideoEncoder { FfmpegLibx264, Native }`
  - `pub fn active_video_encoder() -> ActiveVideoEncoder`
  - `pub fn encoder_badge_label(quality: VideoQuality) -> String` (e.g., `"H.264 · FFmpeg (High · CRF 15)"` or `"H.264 · Native (High)"`)
  - `pub const MAX_H264_BITRATE_BPS: u32 = 120_000_000;`
  - `VideoConfig::quality: VideoQuality`, `ExportVideoOptions::quality: VideoQuality`, `PointCloudExportOptions::quality: VideoQuality`
  - `pub(crate) fn compute_target_bitrate(width: u32, height: u32, fps: u32, quality: VideoQuality) -> u32`
  - `pub(crate) enum UnifiedVideoWriter { Ffmpeg(FfmpegH264Writer), Native(PlatformH264Writer) }`

- [ ] **Step 1: Write failing tests in `ffmpeg_writer.rs`, `mf_writer.rs`, and `lib.rs`**

Write tests pinning:
- `test_compute_target_bitrate_scales_with_quality_and_resolution`: asserts 1080p30 gives `20_000_000` (`Standard`), `35_000_000` (`High`), `55_000_000` (`Master`), 4K30 `Master` caps at `120_000_000`.
- `test_ffmpeg_roundtrip_davinci_h264_high_bt709`: if `ffmpeg` is available on the host, encodes 6 solid/quadrant RGBA frames via `FfmpegH264Writer` at `VideoQuality::High` into a temp `.mp4`, verifies file exists & non-empty, and if `ffprobe` is available checks `codec_name=h264`, `profile=High`, `pix_fmt=yuv420p`, `color_space=bt709`, `color_range=tv`.
- `test_missing_ffmpeg_falls_back_to_native_writer`: constructs `UnifiedVideoWriter::new_with_ffmpeg_override(..., Some(Path::new("__nonexistent_ffmpeg__")))` and confirms clean fallback to `Native(PlatformH264Writer)` producing a valid upright MP4 with no `.tmp.mp4` leftover.
- `test_ffmpeg_drop_without_finish_does_not_hang_or_leak_child`: creates `FfmpegH264Writer`, writes 1 frame, drops it without calling `finish()`, verifies no hang/panic and child process terminates cleanly.

- [ ] **Step 2: Run `splat-video` tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video`
Expected: FAIL (`ffmpeg_writer` / `VideoQuality` not defined).

- [ ] **Step 3: Implement `ffmpeg_writer.rs`, upgrade `mf_writer.rs`, and wire `UnifiedVideoWriter` in `splat-video`**

Implementation details:
- `ffmpeg_writer.rs`:
  - Probe `SPLAT_FFMPEG_PATH` env var first, then `"ffmpeg"` on `PATH`: run `ffmpeg -hide_banner -encoders` (with `CREATE_NO_WINDOW = 0x0800_0000` via `std::os::windows::process::CommandExt::creation_flags` on Windows) and verify stdout contains `libx264`. Cache default probe result in `OnceLock<Option<PathBuf>>`.
  - Spawn `ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s {w}x{h} -r {fps} -i pipe:0 -vf scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p -c:v libx264 -profile:v high -pix_fmt yuv420p -g {fps*2} -crf {crf} -preset {preset} -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart {tmp_path}`.
  - Spawn a small thread reading `child.stderr` up to `64 KiB` so the pipe never blocks; on `finish()`, close `stdin`, `wait()` child, join stderr thread, and return `VideoError::Encode` with stderr snippet if exit code != 0. In `Drop`, drop `stdin` and kill/reap `child` if not finalized.
- `mf_writer.rs`:
  - In `create_h264_output_type`: set `MF_MT_MPEG2_PROFILE` = `eAVEncH264VProfile_High` (`100u32`), `MF_MT_YUV_MATRIX` = `MFVideoTransferMatrix_BT709`, `MF_MT_VIDEO_PRIMARIES` = `MFVideoPrimaries_BT709`, `MF_MT_TRANSFER_FUNCTION` = `MFVideoTransFunc_709`, `MF_MT_VIDEO_NOMINAL_RANGE` = `MFNominalRange_16_235`.
  - If `AddStream` / `SetInputMediaType` / `BeginWriting` fails with High Profile on a quirky hardware MFT, retry once without `MF_MT_MPEG2_PROFILE` before falling back to software MFT so encoding never regresses on older GPUs.
- `lib.rs`:
  - Update `VideoConfig`, `ExportVideoOptions`, `PointCloudExportOptions` with `quality: VideoQuality` (default `High`).
  - Route `encode_rgba_frames_to_mp4`, `export_loop_mp4`, `export_camera_path_mp4`, `export_hybrid_mp4_with_bookends`, and `export_point_cloud_mp4` through `UnifiedVideoWriter::new(...)`.

- [ ] **Step 4: Run `splat-video` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 4**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-video/
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(video): add DaVinci-ready FFmpeg libx264 writer, VideoQuality tiers, and MF High Profile fallback"
```

---

### Task 5: `splat-video` — Path 1 Hybrid 3DGS Bookends (Option 1) & Path 2 `SplatMorphRenderer` Export

**Files:**
- Modify: `desktop/crates/splat-video/src/lib.rs`
- Modify: `desktop/crates/splat-video/src/point_cloud_video.rs`
- Test: inline `#[cfg(test)] mod tests` in `lib.rs` and `point_cloud_video.rs`

**Interfaces:**
- Consumes: `SplatMorphRenderer`, `SplatMorphFrameParams` (Task 2), `HybridRenderer::has_active_mesh_or_fx` (Task 3), `VideoQuality`, `UnifiedVideoWriter` (Task 4).
- Produces:
  - `pub struct HybridPointCloudBookend<'a> { pub renderer: &'a mut SplatMorphRenderer, pub preset: &'a PointCloudPreset, pub continuous_leak: bool }`
  - `pub fn export_hybrid_mp4_with_bookends(..., bookend: Option<HybridPointCloudBookend<'_>>, ...)`
  - `pub fn export_point_cloud_mp4(..., renderer: &mut SplatMorphRenderer, ...)`
  - `pub fn compute_path1_bookend_frame_params(t_sec: f32, total_s: f32, pc_weight: f32, continuous_leak: bool) -> SplatMorphFrameParams`

- [ ] **Step 1: Write failing tests in `lib.rs` and `point_cloud_video.rs`**

Write tests pinning:
- `test_path1_bookend_frame_params_option1_living_leak_ramp`: verifies when `continuous_leak == true`, `bookend_intensity == pc_weight.clamp(0.0, 1.0)` and `endpoint_lock_override == Some(false)`; when `continuous_leak == false`, `bookend_intensity == 0.0` and `endpoint_lock_override == Some(true)`.
- `test_export_point_cloud_mp4_with_splat_morph_renderer_produces_valid_mp4`: builds a small `PairedSplatScenes`, uploads to headless `SplatMorphRenderer`, runs `export_point_cloud_mp4` for 4 frames, asserts MP4 exists and is non-empty.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video -- --test-threads=1`
Expected: FAIL (signatures still use `PointCloudRenderer`).

- [ ] **Step 3: Switch `HybridPointCloudBookend` and `export_point_cloud_mp4` to `SplatMorphRenderer`**

Key behavior in `export_hybrid_mp4_with_bookends`:
- Determine `needs_hybrid_crossfade = hybrid.has_active_mesh_or_fx()`.
- On each frame, compute `weights = evaluate_bookend_weights(t_sec, &sampler.timeline, &opts.camera_motion)` and `pose = gltf_to_cv_pose(sampler.evaluate_at_time_with_home_return(t_sec))` (with FOV = `hybrid_fov` matching `HybridRenderer`).
- If `use_bookends && !needs_hybrid_crossfade && weights.point_cloud_alpha > 1e-4 && weights.photo_alpha < 0.9999`:
  - Render directly via `bk.renderer.render_offscreen_rgba(device, queue, &pose, (width, height), bk.preset, &pc_frame)` (using `HybridRenderer`'s exact OpenCV `pose` and `hybrid_fov` — zero crossfade seam!), then composite `overlay_rgba` with `weights.photo_alpha` if `PhotoToPointCloud` is active.
- Else if `use_bookends && weights.point_cloud_alpha > 1e-4`:
  - Render both `HybridRenderer` and `bk.renderer` at the exact same `pose` and blend via `composite_bookend_layers_rgba` so `.glb` meshes and Hybrid FX dissolve smoothly while the 3DGS background stays locked pixel-for-pixel.
- In `export_point_cloud_mp4`: use `SplatMorphRenderer` with `SplatMorphFrameParams { progress, time_s: t_sec, loop_duration_s: total_s.max(0.5), endpoint_lock_override: None, bookend_intensity: 1.0 }`.

- [ ] **Step 4: Run `splat-video` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video -- --test-threads=1; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-video --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 5**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-video/src/lib.rs desktop/crates/splat-video/src/point_cloud_video.rs
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(video): wire SplatMorphRenderer into Path 1 living-leak bookends and Path 2 export"
```

---

### Task 6: `splat-app` — 3DGS-Always State, Content-Hashed `splat_cache/`, Auto-3DGS Worker & Saved Scenes Refresh

**Files:**
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/worker.rs`
- Test: inline `#[cfg(test)] mod tests` in `state.rs` and `worker.rs`

**Interfaces:**
- Consumes: `Spv1Scene`, `NormalizedSpv1`, `PairedSplatScenes`, `normalize_spv1_for_morph`, `pair_spv1_scenes`, `SplatMorphTarget` (Task 1); `SplatMorphRenderer`, `PreviewBudgetCap` (Task 2); `HybridRenderer::resolve_bookend_spv1` (Task 3); `VideoQuality`, `HybridPointCloudBookend`, `export_point_cloud_mp4` (Tasks 4–5); `BridgeClient` (`check_status`, `create_job`, `reconstruct_job_full`, `poll_job`, `download_bytes`), `import_scene_file`, `load_autosave_folder`, `write_spv1_atomic`.
- Produces:
  - `PointCloudSlot`: stores `scene: Option<Arc<NormalizedSpv1>>`, `source_kind_badge: Option<String>`, `progress_text: Option<String>`, `source_path: Option<PathBuf>`, `loading: bool`, `error: Option<String>`.
  - `PointCloudUiState`: stores `paired: Option<Arc<PairedSplatScenes>>`, `preview_cap: PreviewBudgetCap`, `video_quality: VideoQuality`, `recompute_paired_scenes(&mut self) -> Result<(), String>`.
  - `WorkerCommand::LoadTransitionSlotScene { slot_index: u8, path: PathBuf }` (handles autosave folder, `.spv1`/`.ply`/`.splat`, or `hybrid/scene.json`), `WorkerCommand::ReconstructTransitionSlotPhoto { slot_index: u8, path: PathBuf }` (raw photo auto-3DGS + cache + Saved Scenes refresh).
  - `WorkerEvent::TransitionSlotProgress { slot_index: u8, message: String }`, `WorkerEvent::TransitionSlotReady { slot_index: u8, source_path: PathBuf, label: String, scene: Arc<NormalizedSpv1>, badge: String }`, `WorkerEvent::TransitionSlotFailed { slot_index: u8, error: String }`.
  - `pub(crate) fn splat_cache_dir(data_dir: &Path) -> PathBuf` (`data_dir.join("splat_cache")`) and `pub(crate) fn splat_cache_path(cache_dir: &Path, hash16: &str) -> PathBuf` (`<hash16>_gsrefine_high.spv1`).

- [ ] **Step 1: Write failing tests in `state.rs` and `worker.rs`**

Write tests pinning:
- `test_splat_cache_hit_loads_without_bridge`: writes a synthetic `Spv1Scene` to `splat_cache/<hash16>_gsrefine_high.spv1`, runs the cache-first raw photo resolver with `bridge_url = None`, asserts it succeeds and returns normalized `Spv1Scene` without contacting a server.
- `test_raw_photo_slot_rejects_missing_gs_refine_without_poisoning_cache`: verifies the gate function `validate_bridge_for_gs_refine(&BridgeStatus { ready: true, gs_refine_available: false, .. })` returns an `Err` containing `"gs-refine"`, and verifies nothing is written to `splat_cache/`.
- `test_recompute_paired_scenes_single_and_ab_modes`: populates `slot_a.scene` (and then `slot_b.scene`) in `PointCloudUiState`, asserts `recompute_paired_scenes()` produces valid `PairedSplatScenes` and bumps `pair_revision`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app splat_cache -- --test-threads=1`
Expected: FAIL (new state/worker types not implemented).

- [ ] **Step 3: Implement 3DGS-always state & worker flows in `state.rs` and `worker.rs`**

Implementation details:
- Raw photo auto-3DGS flow (`handle_reconstruct_transition_slot_photo`):
  1. Read image bytes, compute `hash16 = point_cloud_cache_hash(&bytes)`.
  2. Check `splat_cache/<hash16>_gsrefine_high.spv1` first; if valid `Spv1Scene`, normalize and emit `TransitionSlotReady` (badge `"3DGS · Cached"`).
  3. On miss: require `bridge_url`, call `client.check_status()`, enforce `status.ready && status.gs_refine_available` (returning clear error otherwise — never falling back to MoGe-3).
  4. Call `client.create_job(bytes, &opts)` with `BridgeJobOptions { mode: "full".into(), quality: "high".into(), auto_objects: false, export_meshes: false, object_preset: "vehicles".into(), filename }` (matching `handle_bridge_reconstruct_full` in `worker.rs`), poll until `ready` emitting `TransitionSlotProgress`, download `scene.spv1` (via `job.spv1_url` / `job.splat_url`), parse `Spv1Scene`, write atomically to `splat_cache/<hash16>_gsrefine_high.spv1`, refresh **Saved Scenes** (`AutosavesListed`) so the newly saved 3DGS scene appears immediately, normalize via `normalize_spv1_for_morph`, and emit `TransitionSlotReady` (badge `"3DGS · gs-refine"`).
- Scene / Autosave loader (`handle_load_transition_slot_scene`):
  - If `path` is a directory (Saved Scene autosave folder): call `load_autosave_folder(&path)`; if it has `hybrid_scene_json`, load via `HybridRenderer::resolve_bookend_spv1` (or parse `fused.ply`/`scene.spv1`/`street.spv1`); else load `spv1_path`/`ply_path`/`splat_path` via `import_scene_file`.
  - If `path` is `scene.json`: load Hybrid scene splats cleanly.
  - If `path` is `.spv1`/`.ply`/`.splat`: call `import_scene_file(&path)`.
  - Normalize with `normalize_spv1_for_morph` and emit `TransitionSlotReady`.
- Path 1 Hybrid MP4 export (`handle_export_hybrid_mp4`):
  - Delete all MoGe-3 extraction calls from `handle_export_hybrid_mp4`.
  - Resolve `bookend_spv1 = hybrid.resolve_bookend_spv1(autosave_dir)` → `PairedSplatScenes::from_native_single(&spv, preset.point_budget)` → upload to `SplatMorphRenderer` → pass `Some(HybridPointCloudBookend { renderer: &mut morph_renderer, preset: &preset, continuous_leak })` to `export_hybrid_mp4_with_bookends`.
- Path 2 MP4 export (`handle_export_point_cloud_mp4`):
  - Upload `PairedSplatScenes` to `SplatMorphRenderer` (no `preview_cap` — full preset budget) and call `export_point_cloud_mp4` with `opts.quality`.
- Ensure `splat-app` compiles cleanly across `ui/` (`cargo check -p splat-app` green).

- [ ] **Step 4: Run `splat-app` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app -- --test-threads=1; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 6**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/worker.rs desktop/crates/splat-app/src/ui/
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(app): switch Transition Studio and Path 1 worker to 3DGS-always with splat_cache and Saved Scenes"
```

---

### Task 7: `splat-app` — Live `SplatMorphRenderer` Viewport, Transition Studio UI, and Video Quality Controls

**Files:**
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Modify: `desktop/crates/splat-app/src/ui/point_cloud_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/video_panel.rs`
- Test: inline `#[cfg(test)] mod tests` in `point_cloud_panel.rs`, `video_panel.rs`, `viewport_stage.rs`

**Interfaces:**
- Consumes: `SplatMorphRenderer`, `SplatMorphFrameParams`, `PreviewBudgetCap`, `DEFAULT_BOOKEND_PRESET_NAME` (Task 2); `HybridRenderer::has_active_mesh_or_fx`, `HybridRenderer::resolve_bookend_spv1` (Task 3); `VideoQuality`, `encoder_badge_label`, `compute_path1_bookend_frame_params` (Tasks 4–5); `PointCloudUiState`, `WorkerCommand::LoadTransitionSlotScene`, `WorkerCommand::ReconstructTransitionSlotPhoto` (Task 6).
- Produces: Complete desktop UI for 3DGS-always Path 1 & Path 2 live preview, Saved Scene / raw photo slot inputs, `Bokeh Blend`, `Preview Quality`, and `VideoQuality` + encoder badge across all export panels.

- [ ] **Step 1: Write failing UI helper tests in `video_panel.rs` and `point_cloud_panel.rs`**

Write tests pinning:
- `test_enabling_point_cloud_bookend_defaults_to_heritage_leak_and_continuous_leak`: verifies calling `set_bookend_intro_mode` / `set_bookend_outro_mode` from `None`/`Photo` to `PointCloud` or `PhotoToPointCloud` sets `point_cloud_continuous_leak = true` and (if preset was untouched default `"Depth Desat Morph"`) sets `point_cloud_preset = DEFAULT_BOOKEND_PRESET_NAME` (`"Heritage Leak"`).
- `test_classify_transition_drop_path_routes_scenes_vs_raw_photos`: verifies `.spv1`, `.ply`, `.splat`, `scene.json`, and autosave directories route to `LoadTransitionSlotScene`, while `.jpg`/`.png`/`.webp` route to `ReconstructTransitionSlotPhoto`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app test_enabling_point_cloud_bookend`
Expected: FAIL.

- [ ] **Step 3: Implement Viewport & UI updates**

Implementation details:
- `viewport_stage.rs`:
  - Replace `PointCloudGpuResource`'s inner `PointCloudRenderer` with `SplatMorphRenderer` (registering `ctx.request_repaint()` wake callback so async background depth sorts repaint immediately on completion).
  - In `render_hybrid_bookend_overlay`: resolve splats directly from `hybrid_gpu.renderer.resolve_bookend_spv1(autosave_dir)` (cached per hybrid scene revision — remove the old MoGe-3 `"Point cloud not cached yet"` notice completely), compute `pc_frame = compute_path1_bookend_frame_params(t, total_s, weights.point_cloud_alpha, ov.point_cloud_continuous_leak)`, render at `HybridRenderer`'s exact `pose` and `hyb_fov_deg`, and when `!hybrid_gpu.renderer.has_active_mesh_or_fx()` draw at full opacity (zero crossfade seam) instead of alpha-blending over `HybridRenderer`.
  - In `render_point_cloud_stage`: upload `pc.paired` (`PairedSplatScenes`) and apply `pc.preview_cap` to `gpu.renderer.set_preview_cap(pc.preview_cap)`; call `gpu.renderer.poll_async_sort(&rs.queue)` each frame; route dropped files (`.spv1`/`.ply`/`.splat`/images) cleanly via `classify_transition_drop_path`.
- `point_cloud_panel.rs`:
  - Slot A & Slot B cards:
    - Add **Saved Scene** ComboBox picker listing `state.autosaves` (clicking loads via `LoadTransitionSlotScene`).
    - Update Open File dialog filter to accept both 3DGS files (`spv1`, `ply`, `splat`) AND raw photos (`jpg`, `jpeg`, `png`, `webp`).
    - Show slot badge (`"3DGS · Cached"`, `"3DGS · gs-refine"`, `"Saved Scene"`) and live progress text during auto-3DGS reconstruction.
  - Style section: add `Bokeh Blend` slider (`0.0..=1.0`), raise `Splat Budget` slider to `100_000..=2_500_000` (step `50_000`), add `Preview Quality` segmented control (`Fast 500k` | `Balanced 1M` | `Full`).
  - Export section: add `Quality` segmented control (`Standard` | `High` | `Master`) + muted encoder badge from `splat_video::encoder_badge_label(pc.video_quality)`.
- `video_panel.rs`:
  - Add `Quality` segmented control (`Standard` | `High` | `Master`) bound to `state.video_options.quality` + encoder badge from `splat_video::encoder_badge_label(state.video_options.quality)` for Full Scene & Hybrid 3D MP4 exports.
  - Update `set_bookend_intro_mode` / `set_bookend_outro_mode` to default newly enabled `PointCloud` bookends to `Heritage Leak` + `point_cloud_continuous_leak = true`.

- [ ] **Step 4: Run `splat-app` tests and clippy**

Run: `cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app -- --test-threads=1; cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml -p splat-app --all-targets -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit Task 7**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add desktop/crates/splat-app/src/ui/
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "feat(ui): wire live SplatMorphRenderer, Saved Scene pickers, Bokeh Blend, and VideoQuality controls"
```

---

### Task 8: Documentation Sync (`docs/kb/`, `README.md`) & Full Workspace Verification Gate

**Files:**
- Modify: `docs/kb/features/point-cloud-transitions.md` (verify exact filename in `docs/kb/features/`)
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: All completed changes from Tasks 1–7.
- Produces: Synchronized KB docs & README with refreshed `Verified against: <commit>` lines and verified green Rust + Python test gates.

- [ ] **Step 1: Update `docs/kb/` and `README.md`**

Document:
- `SplatMorphRenderer` architecture (3DGS-always rest parity, per-splat anisotropic-to-bokeh covariance morphing, zero-opacity-doubling pairing, external world-space framing, `PreviewBudgetCap`).
- Path 1 Hybrid bookends (Option 1 Sharp 3DGS + Living Edge Leak, cutout `.glb` priority, active FX crossfade trigger, zero MoGe-3 dependency).
- Path 2 Transition Studio auto-3DGS (`gs_refine_available` gate, `splat_cache/<hash16>_gsrefine_high.spv1`, Saved Scenes persistence).
- DaVinci-ready MP4 export (`ffmpeg_writer.rs` 8-bit `yuv420p` High Profile Rec.709 CRF tiers, `SPLAT_FFMPEG_PATH` env var, upgraded Media Foundation High Profile fallback).
- Refresh `Verified against: <latest-code-commit>` across every updated `docs/kb/**/*.md` file.

- [ ] **Step 2: Run full workspace Rust & Python regression gates**

Run:
```powershell
cargo fmt --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml --all --check
cargo clippy --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path C:\Users\Ruste\projects\gausian_splatting\desktop\Cargo.toml --workspace -- --test-threads=1
uv --directory C:\Users\Ruste\projects\gausian_splatting run --no-sync pytest tests/test_point_cloud.py -q
```
Expected: ALL commands exit `0` with `0` warnings and `0` failures.

- [ ] **Step 3: Commit Task 8**

```bash
git -C C:\Users\Ruste\projects\gausian_splatting add docs/kb/ README.md
git -C C:\Users\Ruste\projects\gausian_splatting commit -m "docs(kb): sync 3DGS morph transitions and DaVinci-ready MP4 export guides"
```
