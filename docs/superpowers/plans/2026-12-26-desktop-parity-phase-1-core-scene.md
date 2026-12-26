# Windows Rust Desktop Full Parity — Phase 1 (Core 3D Splat Scene, Camera, Renderer & Import) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix core 3D splat rendering, async sort repainting, zero-copy scene sharing, lifted-scene AA/opacity, sRGB target handling, camera math/framing, `.splat`/`.ply` import parity, interactive 3D Axis Gizmo, and viewport HUD/telemetry in `desktop/` to match the Web studio reference.

**Architecture:** Unify camera framing (`focal = scene.focal * fit`, camera-relative pan, OpenCV pitch/yaw parity), attach a repaint wake-up callback and single-flight coalescing to `AsyncSplatSorter`, replace per-frame `Spv1Scene` deep clones with `Arc<Spv1Scene>`, enforce lifted-scene AA/EWA overrides and sRGB-target awareness in `SplatRenderer` / `shader.wgsl`, and align `.splat`/`.ply` import, Axis Gizmo, and HUD/telemetry with `web/viewer.js` and `ViewportStage.jsx`.

**Tech Stack:** Rust (`eframe`/`egui`, `egui-wgpu`, `wgpu`, `glam`, `half`), WGSL (`shader.wgsl`), Cargo workspace (`desktop/Cargo.toml`).

**Spec:** `docs/superpowers/specs/2026-12-26-desktop-rust-full-parity-design.md` (Phase 1; Phases 2–5 will each get a focused plan written against the landed interfaces of the prior phase).

## Global Constraints

- Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation/VideoToolbox) with zero end-user prerequisites.
- Internal coordinates (`splat-render`, `splat-core`) are **OpenCV** (`+X` right, `+Y` down, `+Z` forward); external boundaries (`scene.json`, `effects.json`, `camera_path.rs`) are **glTF Y-up** (`+X` right, `+Y` up, `+Z` toward viewer; `cv <-> gltf` negates `Y` and `Z`).
- Stay byte- and schema-compatible with `splat_studio` and `frontend/` for `SPV1`, `scene.json`, `effects.json`, `flow_map.png`, and autosave `metadata.json`.
- Preserve `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app`.
- Every phase commit must pass `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`, and `AGENTS.md` `docs/kb/` sync.

## Review Focus

1. **Single distant outlier floater in an imported `.ply` scene (`z = 10_000.0`):** `world_framing()` must ignore the outlier via median center + `2.2 * p90` distance so the home camera stays framed on the main cloud (pinned in Task 1).
2. **Third-party `.splat` with 100% `z <= 0` splats:** `import_splat_bytes_to_spv1` must keep every finite splat with isotropic proportions (`sx == sy == 1.0`, `1024×1024, focal = 512.0`) and set `default_free_camera = true` (pinned in Task 2).
3. **Idle `egui` UI on a newly uploaded world-space scene whose initial `[0, 0, 1]` sort has `0` visible splats:** `AsyncSplatSorter`'s wake callback must fire when the background sort completes so the viewport repaints without mouse input (pinned in Task 3).
4. **Steep downward pitch sweep (`0° → 74° → 88°`) in `opencv_look_at_rot`:** consecutive camera Right axes must remain continuous (`dot > 0.9`) with zero 180° roll flip past `73.7°` (pinned in Task 4).
5. **Narrow portrait viewport (`400×900`) switching `Framed ↔ Free 3D` at `zoom = 2.0`, and Hybrid/Free 3D Compare Overlay:** switching must avoid zoom jumps and preserve `zoom`, and `compare_overlay_rect` must stay height-matched (`rect.height() == viewport.height()`) instead of shrinking to contain-fit (pinned in Task 4).

## File Structure

- `desktop/crates/splat-core/src/spv1.rs`: `Spv1Scene` metadata hints (`is_lifted`, `focus_center`, `orbit_distance`, `max_tilt_deg`), `effective_ewa_and_aa`, `world_framing`, lifted packing defaults, `import_splat_bytes_to_spv1`.
- `desktop/crates/splat-core/src/ply_import.rs`: `import_scene_file` routing for `.splat`, `parse_ply_header` trailing `list` & element byte-offset handling, ASCII `intrinsic`/`image_size` parsing, `90%` positive-Z & `5th/95th` opacity-filtered framing inference.
- `desktop/crates/splat-core/src/autosave.rs`: persist/restore optional framing/AA metadata fields in autosave `metadata.json` (`#[serde(default)]`).
- `desktop/crates/splat-infer/src/pipeline.rs`: store `SceneResult.spv1` as `Arc<Spv1Scene>`.
- `desktop/crates/splat-render/src/sort.rs`: `AsyncSplatSorter` wake callback and `is_in_flight()` state.
- `desktop/crates/splat-render/src/renderer.rs`: `SplatRenderer` single-flight sort coalescing, wake callback forwarding, `effective_ewa_and_aa`, `focus_center`/`orbit_distance` metadata, `target_is_srgb` uniform bit, `opencv_look_at_rot` pole fix.
- `desktop/crates/splat-render/src/shader.wgsl`: `srgb_to_linear` output conversion when `u.depth_proj.w > 0.5`.
- `desktop/crates/splat-render/src/hybrid.rs`: forward `set_sort_wake_callback` to `street_splats`, `fused_splats`, and `object_splats`.
- `desktop/crates/splat-render/src/camera.rs`: `AxisPreset::Top/Left/Right`, `compute_fly_to_pose` fallback, `wrap_angle_delta`, `pan_free_camera`, `clamp_scene_tilt`, `framed_to_free`/`free_to_framed` focal/zoom parity, `dt`-scaled `fly_move_free_camera`.
- `desktop/crates/splat-app/src/theme.rs`: `StudioPalette::wgpu_clear_color(&self, target_is_srgb: bool)`.
- `desktop/crates/splat-app/src/state.rs`: zero-copy `AppState::active_spv1()`, `home_free_camera()` using `world_framing()`, `hybrid_ui.fps` EMA.
- `desktop/crates/splat-app/src/worker.rs`: wrap `spv1` in `Arc::new(...)` when constructing `SceneResult` / applying loaded autosave framing metadata.
- `desktop/crates/splat-app/src/ui/viewport_stage.rs`: wire sort wake callbacks, `PanFree`, `-dy` pitch drag, focal-scaled Framed tilt, Hybrid `WASD`/`QE` & middle-drag pan, Splat `ArrowKeys`/`+`/`-`/`Home`/double-click fly-to, `framed_photo_rect`, `compare_overlay_rect`, interactive 3D Axis Gizmo, true-centered bottom HUD parity.
- `desktop/crates/splat-app/src/ui/telemetry_bar.rs`: Hybrid telemetry pill (`f≈XXmm`, splat count, object count, live FPS).
- `desktop/crates/splat-app/tests/mask_canvas.rs`, `desktop/crates/splat-render/tests/camera_and_offscreen.rs`: unit and headless `wgpu` tests.
- `docs/kb/features/desktop-app.md`, `docs/kb/run-history.md`: Phase 1 documentation sync.

---

### Task 1: Zero-Copy `Arc<Spv1Scene>`, `is_lifted` AA Override & Outlier-Resistant World Framing

**Files:**
- Modify: `desktop/crates/splat-core/src/spv1.rs`
- Modify: `desktop/crates/splat-core/src/autosave.rs`
- Modify: `desktop/crates/splat-infer/src/pipeline.rs`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/worker.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: existing `Spv1Scene`, `LoadedAutosave`, `SceneResult`, `AppState::home_free_camera`
- Produces:
  - `Spv1Scene` fields: `pub is_lifted: bool`, `pub focus_center: Option<[f32; 3]>`, `pub orbit_distance: Option<f32>`, `pub max_tilt_deg: Option<f32>`
  - `Spv1Scene::effective_ewa_and_aa(&self, mode_hint: Option<&str>) -> (f32, bool)`
  - `Spv1Scene::world_framing(&self) -> ([f32; 3], f32)`
  - `SceneResult.spv1: Arc<Spv1Scene>`
  - `AppState::active_spv1(&self) -> Option<Arc<Spv1Scene>>` (O(1) `Arc::clone`)

- [ ] **Step 1: Write failing tests for `effective_ewa_and_aa`, `world_framing` outlier resistance, and zero-copy `active_spv1`**

In `desktop/crates/splat-core/src/spv1.rs` (`#[cfg(test)] mod tests`):
```rust
#[test]
fn test_effective_ewa_and_aa_matches_web_lifted_rule() {
    let mut spv = make_test_spv1(4, 0, true, 0.15);
    spv.is_lifted = false;
    assert_eq!(spv.effective_ewa_and_aa(Some("layered")), (0.1, false));
    assert_eq!(spv.effective_ewa_and_aa(Some("full")), (0.1, false));
    let mut sh3 = make_test_spv1(4, 3, true, 0.3);
    sh3.is_lifted = false;
    assert_eq!(sh3.effective_ewa_and_aa(None), (0.3, true));
    let mut lifted = make_test_spv1(4, 0, true, 0.25);
    lifted.is_lifted = true;
    assert_eq!(lifted.effective_ewa_and_aa(None), (0.1, false));
}

#[test]
fn test_world_framing_ignores_distant_floater_outlier() {
    let mut pos = vec![[0.0, 0.0, 0.0]; 99];
    for (i, p) in pos.iter_mut().enumerate() {
        p[0] = ((i % 10) as f32 - 4.5) * 0.2;
        p[1] = ((i / 10) as f32 - 4.5) * 0.2;
    }
    pos.push([0.0, 0.0, 10_000.0]);
    let spv = make_spv1_from_positions(&pos);
    let (center, dist) = spv.world_framing();
    assert!(center[2].abs() < 0.5, "center z blown out: {}", center[2]);
    assert!(dist > 0.5 && dist < 10.0, "dist blown out: {dist}");
}
```
In `desktop/crates/splat-app/tests/mask_canvas.rs`:
```rust
#[test]
fn test_active_spv1_returns_same_arc_without_cloning() {
    let mut state = AppState::default();
    state.scene_result = Some(make_dummy_scene_result());
    let a = state.active_spv1().expect("spv1 present");
    let b = state.active_spv1().expect("spv1 present");
    assert!(std::sync::Arc::ptr_eq(&a, &b));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml test_effective_ewa_and_aa_matches_web_lifted_rule test_world_framing_ignores_distant_floater_outlier; cargo test -p splat-app --manifest-path desktop/Cargo.toml test_active_spv1_returns_same_arc_without_cloning`
Expected: FAIL (missing fields/methods and `SceneResult.spv1` is not `Arc<Spv1Scene>`).

- [ ] **Step 3: Implement Task 1 changes**

- `spv1.rs`:
  - Add `pub is_lifted: bool`, `pub focus_center: Option<[f32; 3]>`, `pub orbit_distance: Option<f32>`, `pub max_tilt_deg: Option<f32>` to `Spv1Scene` (default `false` / `None` in `parse_spv1_bytes` and `pack_raw_to_spv1`).
  - Implement `effective_ewa_and_aa(&self, mode_hint: Option<&str>) -> (f32, bool)`:
    `is_lifted = self.is_lifted || mode_hint == Some("layered") || (mode_hint == Some("full") && self.sh_degree == 0 && self.ewa_filter <= 0.2)`; return `(self.ewa_filter.min(0.1), false)` if lifted, else `(self.ewa_filter, self.antialiased)`.
  - Implement `world_framing(&self) -> ([f32; 3], f32)` using per-axis `percentile_f64(..., 50.0)` for `center` and `(2.2 * percentile_f64(&dists, 90.0)).max(0.5)` for `orbit_distance`.
  - In `pack_gaussians_to_spv1`: set `ewa_filter: 0.1, antialiased: false, is_lifted: true`.
- `autosave.rs`: add `#[serde(default)]` optional `focus_center`, `orbit_distance`, `max_tilt_deg`, `ewa_filter`, `antialiased`, `is_lifted` to the serialized metadata struct and surface them on `LoadedAutosave`.
- `pipeline.rs`: change `SceneResult.spv1` to `Arc<Spv1Scene>` and wrap construction sites in `Arc::new(...)`.
- `state.rs`: return `self.scene_result.as_ref().map(|r| Arc::clone(&r.spv1))` in `active_spv1()`; in `home_free_camera()`, use `spv.world_framing()` when `spv.default_free_camera` is true and honor `spv.focus_center` / `spv.orbit_distance` when present.
- `worker.rs`: update any `SceneResult.spv1` access sites and apply the new optional `LoadedAutosave` metadata fields to the loaded `Spv1Scene`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml test_effective_ewa_and_aa_matches_web_lifted_rule test_world_framing_ignores_distant_floater_outlier; cargo test -p splat-app --manifest-path desktop/Cargo.toml test_active_spv1_returns_same_arc_without_cloning`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-core/src/spv1.rs desktop/crates/splat-core/src/autosave.rs desktop/crates/splat-infer/src/pipeline.rs desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/worker.rs desktop/crates/splat-app/tests/mask_canvas.rs
git commit -m "perf(desktop): share Spv1Scene via Arc, add lifted AA rule and median world framing"
```

---

### Task 2: `.splat` & `.ply` Import Parity

**Files:**
- Modify: `desktop/crates/splat-core/src/spv1.rs`
- Modify: `desktop/crates/splat-core/src/ply_import.rs`

**Interfaces:**
- Consumes: `Spv1Scene` fields from Task 1
- Produces:
  - `pub fn import_splat_bytes_to_spv1(bytes: &[u8], limit: usize) -> Result<Spv1Scene, CoreError>`
  - `pub(crate) fn infer_camera_framing(xyz: &[[f32; 3]], opacities: Option<&[f32]>, meta_cam: Option<(u32, u32, f32)>) -> (u32, u32, f32, bool)`

- [ ] **Step 1: Write failing tests for all-negative-Z `.splat`, trailing PLY `list` element, preceding metadata element, and opacity-filtered framing**

Add to `desktop/crates/splat-core/src/ply_import.rs` (`#[cfg(test)] mod tests`):
```rust
#[test]
fn test_import_splat_keeps_negative_z_and_isotropic_scale() {
    // Two 32-byte .splat records at z = -2.0 and z = -4.0.
    let bytes = make_raw_splat_records(&[[-1.0, 0.5, -2.0], [1.0, -0.5, -4.0]]);
    let spv = import_splat_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap();
    assert_eq!(spv.count, 2);
    assert_eq!((spv.width, spv.height), (1024, 1024));
    assert!((spv.focal - 512.0).abs() < 1e-4);
    assert!(spv.default_free_camera);
    assert!(!spv.is_lifted);
    assert!((spv.pos_alpha[0][0] - (-1.0)).abs() < 1e-4);
    assert!((spv.pos_alpha[0][1] - 0.5).abs() < 1e-4);
}

#[test]
fn test_ply_with_trailing_face_list_and_preceding_element_imports() {
    let bytes = make_ply_with_preceding_camera_and_empty_face_list();
    let spv = import_ply_bytes_to_spv1(&bytes, DEFAULT_SPV1_LIMIT).unwrap();
    assert_eq!(spv.count, 2);
    assert!((spv.pos_alpha[0][2] - 3.0).abs() < 1e-4);
}

#[test]
fn test_ply_framing_filters_low_opacity_and_uses_90pct_pos_z() {
    let mut xyz = vec![[0.1, 0.1, 2.0]; 9];
    xyz.push([0.1, 0.1, -1.0]); // 90% positive Z -> stays framed
    xyz.push([5.0, 5.0, 1.0]);  // near-transparent outlier -> ignored
    let mut opac = vec![0.9; 10];
    opac.push(0.01);
    let (_w, _h, focal, free) = infer_camera_framing(&xyz, Some(&opac), None);
    assert!(!free);
    assert!(focal > 1500.0, "low-opacity outlier widened focal: {focal}");
}
```
Also add an ASCII PLY test verifying `intrinsic` / `image_size` parsing overrides fallback framing.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml test_import_splat_keeps_negative_z_and_isotropic_scale test_ply_with_trailing_face_list_and_preceding_element_imports test_ply_framing_filters_low_opacity_and_uses_90pct_pos_z`
Expected: FAIL

- [ ] **Step 3: Implement `.splat` and `.ply` import parity**

- `spv1.rs`: add `import_splat_bytes_to_spv1(bytes: &[u8], limit: usize) -> Result<Spv1Scene, CoreError>` using `width = 1024, height = 1024, focal = 512.0` (`sx = sy = 1.0`), preserving finite `z <= 0` splats, setting `default_free_camera = pos_z * 10 < valid_count * 9`, `is_lifted = false`, and retaining `ewa_filter = 0.1, antialiased = false, is_lifted = true` inside `convert_packed_splat_to_spv1`.
- `ply_import.rs`:
  - Route `.splat` files in `import_scene_file` to `import_splat_bytes_to_spv1`.
  - Allow `property list` in `parse_ply_header` on non-`vertex` elements (`has_list: bool`); reject only `list` on `vertex` or non-empty `list` element preceding `vertex`.
  - Compute exact `vertex_offset` by summing `el.count * el.stride` for elements preceding `vertex` (for binary LE) and skip preceding lines (for ASCII).
  - Parse ASCII `intrinsic` / `image_size` elements into `meta_cam`.
  - Update `infer_camera_framing` to accept `opacities: Option<&[f32]>`, use `pos_z * 10 < len * 9` (`90%` threshold), and compute `5th`/`95th` percentiles over splats with `opac >= 0.1` (falling back to all splats if none qualify).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml ply_import`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-core/src/spv1.rs desktop/crates/splat-core/src/ply_import.rs
git commit -m "fix(core): align .splat and .ply import with web framing and negative-Z parity"
```

---

### Task 3: Async Sort Repaint Wake-up, Single-Flight Coalescing & sRGB Target Parity

**Files:**
- Modify: `desktop/crates/splat-render/src/sort.rs`
- Modify: `desktop/crates/splat-render/src/renderer.rs`
- Modify: `desktop/crates/splat-render/src/shader.wgsl`
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-app/src/theme.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `Spv1Scene::effective_ewa_and_aa` (Task 1)
- Produces:
  - `AsyncSplatSorter::set_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>)`
  - `AsyncSplatSorter::is_in_flight(&self) -> bool`
  - `SplatRenderer::set_sort_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>)`
  - `SplatRenderer::upload_spv1_with_mode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Spv1Scene, mode_hint: Option<&str>)`
  - `HybridRenderer::set_sort_wake_callback(&mut self, cb: Option<Arc<dyn Fn() + Send + Sync>>)`
  - `StudioPalette::wgpu_clear_color(&self, target_is_srgb: bool) -> wgpu::Color`

- [ ] **Step 1: Write failing tests for async sort wake callback and sRGB target linear/sRGB parity**

Add to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
```rust
#[test]
fn test_async_sorter_fires_wake_callback_on_completion() {
    use std::sync::{Arc, Condvar, Mutex};
    let sorter = splat_render::sort::AsyncSplatSorter::spawn();
    let fired = Arc::new((Mutex::new(false), Condvar::new()));
    let f2 = Arc::clone(&fired);
    sorter.set_wake_callback(Some(Arc::new(move || {
        let (lock, cvar) = &*f2;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    })));
    sorter.set_positions(1, Arc::new(vec![[0.0, 0.0, -3.0]]));
    sorter.request_sort(1, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]);
    let (lock, cvar) = &*fired;
    let guard = lock.lock().unwrap();
    let (done, _) = cvar.wait_timeout_while(guard, std::time::Duration::from_secs(2), |d| !*d).unwrap();
    assert!(*done, "wake callback never fired after async sort completed");
    let res = sorter.try_take_result(1).expect("sorted result ready");
    assert_eq!(res.visible_count, 1);
}

#[test]
fn test_splat_renderer_srgb_and_unorm_targets_match_brightness() {
    // Render one bright grey splat onto Bgra8Unorm vs Bgra8UnormSrgb and verify
    // decoded sRGB byte values match within tolerance (no double gamma washout).
    let (device, queue) = create_headless_device().unwrap();
    let spv = make_centered_grey_spv1();
    let px_unorm = render_single_splat_center_pixel(&device, &queue, &spv, wgpu::TextureFormat::Bgra8Unorm);
    let px_srgb = render_single_splat_center_pixel(&device, &queue, &spv, wgpu::TextureFormat::Bgra8UnormSrgb);
    let diff = (px_unorm[0] as i32 - px_srgb[0] as i32).abs();
    assert!(diff <= 6, "double-gamma mismatch: unorm={px_unorm:?} srgb={px_srgb:?}");
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_async_sorter_fires_wake_callback_on_completion test_splat_renderer_srgb_and_unorm_targets_match_brightness`
Expected: FAIL

- [ ] **Step 3: Implement wake callback, single-flight coalescing, lifted AA wiring, and sRGB conversion**

- `sort.rs`: add `wake_callback: Option<Arc<dyn Fn() + Send + Sync>>` and `in_flight: bool` to `SharedSortState`; expose `set_wake_callback` and `is_in_flight`; invoke `cb()` *after* releasing the mutex when storing a result matching `guard.generation`.
- `renderer.rs`:
  - Expose `set_sort_wake_callback` delegating to `self.sorter`.
  - Track `pending_sort: Option<([f32; 3], [f32; 3])>` so `update_sort_async` only submits when `!self.sorter.is_in_flight()` (otherwise overwrites `pending_sort` and dispatches on the next poll after `try_take_result`).
  - Add `upload_spv1_with_mode` calling `scene.effective_ewa_and_aa(mode_hint)` (with `upload_spv1` delegating with `None`); store `focus_center` and `orbit_distance` on `SceneMeta` and use them in `prepare_uniforms`.
  - Write `target_is_srgb` (`1.0` if `self.target_format.is_srgb()` else `0.0`) into `u.depth_proj.w`.
- `shader.wgsl`: add `fn srgb_to_linear(c: vec3<f32>) -> vec3<f32>` (exact IEC 61966-2-1 piecewise curve) and apply it in `fs_main` when `u.depth_proj.w > 0.5` *before* premultiplying by `alpha`. Also propagate `target_is_srgb` via `flat` fragment input (or a uniform read in `fs_main`, since `u` is already bound in vertex/fragment if visibility permits — add `ShaderStages::FRAGMENT` if needed).
- `hybrid.rs`: store `sort_wake_cb: Option<Arc<dyn Fn() + Send + Sync>>`, expose `set_sort_wake_callback`, and propagate it to `street_splats`, `fused_splats`, and each `object_splats` entry.
- `theme.rs`: update `StudioPalette::wgpu_clear_color(&self, target_is_srgb: bool) -> wgpu::Color` to linearize RGB when `target_is_srgb`.
- `viewport_stage.rs`: in `ViewportResources`, store `egui_ctx: Option<egui::Context>` (populated from `cc.egui_ctx` / `ctx`) and attach `Arc::new(move || ctx.request_repaint())` to both `SplatRenderer` and `HybridRenderer`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/sort.rs desktop/crates/splat-render/src/renderer.rs desktop/crates/splat-render/src/shader.wgsl desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-app/src/theme.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "fix(render): wake egui after async depth sort, coalesce poses, and handle sRGB targets"
```

---

### Task 4: Camera Math, Axis Presets, Framed↔Free Parity, Controls & Overlay Alignment

**Files:**
- Modify: `desktop/crates/splat-render/src/camera.rs`
- Modify: `desktop/crates/splat-render/src/renderer.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `CameraState`, `FreeCameraState`, `AxisPreset`, `SceneMeta` (Task 3)
- Produces:
  - `AxisPreset` (add `Bottom` variant alongside `Top`, `Left`, `Right`, `Front`, `Back`, `Home`)
  - `pub fn wrap_angle_delta(from: f32, to: f32) -> f32`
  - `pub fn pan_free_camera(free: &mut FreeCameraState, dx_px: f32, dy_px: f32, focal_px: f32)`
  - `pub fn clamp_scene_tilt(yaw: f32, pitch: f32, width: u32, height: u32, focal: f32, max_tilt_deg: Option<f32>) -> (f32, f32)`
  - `pub fn fly_move_free_camera(free: &mut FreeCameraState, forward: f32, right: f32, up: f32, dt_s: f32)`
  - `pub fn framed_photo_rect(viewport: egui::Rect, scene_w: u32, scene_h: u32) -> egui::Rect`
  - `pub fn compare_overlay_rect(viewport: egui::Rect, photo_w: u32, photo_h: u32, mode: CameraMode, cam: &CameraState, is_hybrid: bool) -> egui::Rect`

- [ ] **Step 1: Write failing tests covering axis presets, steep-pitch look-at continuity, camera-relative pan, yaw wrap, Framed↔Free zoom preservation, and overlay rects**

Add to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
```rust
#[test]
fn test_axis_preset_top_looks_down_and_left_right_match_web() {
    let top = apply_axis_preset(AxisPreset::Top, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_top, dir_top) = free_orbit_camera_pose(&top);
    assert!(pos_top[1] < 0.0 && dir_top[1] > 0.9, "Top should be above (-Y) looking down (+Y): pos={pos_top:?} dir={dir_top:?}");
    let right = apply_axis_preset(AxisPreset::Right, [0.0, 0.0, 5.0], 4.0);
    let (_, pos_right, _) = free_orbit_camera_pose(&right);
    assert!(pos_right[0] > 0.0, "Right preset should place camera at +X: {pos_right:?}");
}

#[test]
fn test_opencv_look_at_rot_no_roll_flip_through_steep_downward_pitch() {
    let mut prev_right = None;
    for deg in (0..=88).step_by(2) {
        let r = (deg as f32).to_radians();
        let target = [0.0, r.sin(), r.cos()];
        let rot = opencv_look_at_rot([0.0, 0.0, 0.0], target);
        let right = rot.row(0);
        if let Some(pr) = prev_right {
            assert!(right.dot(pr) > 0.9, "roll flip at {deg} deg");
        }
        prev_right = Some(right);
    }
}

#[test]
fn test_pan_free_camera_moves_along_camera_right_when_orbited_90() {
    let mut free = FreeCameraState { target: [0.0, 0.0, 5.0], distance: 5.0, yaw: std::f32::consts::FRAC_PI_2, pitch: 0.0, fov_deg: 45.0 };
    pan_free_camera(&mut free, 100.0, 0.0, 500.0);
    assert!(free.target[0].abs() < 1e-3, "should not pan world X when yaw=90: {:?}", free.target);
    assert!(free.target[2].abs() > 0.5, "should pan along Z when yaw=90: {:?}", free.target);
}

#[test]
fn test_framed_free_roundtrip_preserves_zoom_and_fov() {
    let cam = CameraState { yaw: 0.05, pitch: -0.02, zoom: 2.0, pan: [0.0, 0.0] };
    let free = framed_to_free(&cam, [0.0, 0.0, 4.0], 720, 720.0);
    assert!((free.distance - 2.0).abs() < 1e-3, "zoom should scale distance, not FOV: {free:?}");
    let back = free_to_framed(&free, [0.0, 0.0, 4.0], 1280, 720, 720.0);
    assert!((back.zoom - 2.0).abs() < 1e-3, "roundtrip lost zoom: {back:?}");
}

#[test]
fn test_wrap_angle_delta_takes_shortest_arc() {
    let d = wrap_angle_delta(3.0, -3.0);
    assert!(d > 0.0 && d < 0.5, "expected short positive wrap, got {d}");
}
```
Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
```rust
#[test]
fn test_compare_overlay_rect_height_fits_hybrid_on_portrait_viewport() {
    let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(400.0, 900.0));
    let rect = compare_overlay_rect(vp, 1600, 900, CameraMode::Free3D, &CameraState::default(), true);
    assert!((rect.height() - 900.0).abs() < 0.5, "expected height-fit 900px, got {}", rect.height());
    assert!((rect.width() - 1600.0).abs() < 0.5, "expected aspect-preserved 1600px, got {}", rect.width());
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_axis_preset_top_looks_down test_opencv_look_at_rot_no_roll_flip test_pan_free_camera test_framed_free_roundtrip test_wrap_angle_delta; cargo test -p splat-app --manifest-path desktop/Cargo.toml test_compare_overlay_rect`
Expected: FAIL

- [ ] **Step 3: Implement camera math fixes, unified Framed↔Free focal/zoom, controls, and overlay rects**

- `camera.rs`:
  - `apply_axis_preset`: add `AxisPreset::Bottom => (0.0, -MAX_FREE_PITCH * 0.92)`; set `AxisPreset::Top => (0.0, MAX_FREE_PITCH * 0.92)`, `AxisPreset::Left => (PI * 0.5, 0.0)`, `AxisPreset::Right => (-PI * 0.5, 0.0)`.
  - `compute_fly_to_pose`: fallback direction `[0.34, -0.32, -0.884]`.
  - Add `wrap_angle_delta(from: f32, to: f32) -> f32` returning `(to - from + PI).rem_euclid(2.0 * PI) - PI`.
  - Add `pan_free_camera`: `rot = world_to_camera_matrix(free.yaw, free.pitch)`, scale `free.distance / focal_px.max(1.0)`, subtract `(dx_px * scale) * rot.row(0) + (dy_px * scale) * rot.row(1)` from `free.target`.
  - Add `clamp_scene_tilt(..., max_tilt_deg: Option<f32>)` clamping max angle to `max_tilt_deg.map_or(MAX_TILT, |d| d.clamp(1.0, 30.0).to_radians())`.
  - Update `framed_to_free` to divide `base_dist` by `cam.zoom` (keeping `fov_deg` derived from `scene_height` and unzoomed `focal`); update `free_to_framed` to accept `focus_center` and recover `zoom = clamp_zoom(base_dist / free.distance)` (updating existing callers in `viewport_stage.rs`).
  - Update `fly_move_free_camera` to take `dt_s: f32` scaled by `dt_s.clamp(0.0, 0.1) * 2.0` (updating existing callers in `viewport_stage.rs`).
- `renderer.rs`: fix `opencv_look_at_rot` pole branch to `if forward.y > 0.0 { -Vec3::Z } else { Vec3::Z }`; unify `prepare_free_uniforms` to use `focal = scene.focal * fit` when matching `CameraMode::Framed` viewport framing.
- `viewport_stage.rs`:
  - Add `framed_photo_rect` and `compare_overlay_rect`.
  - Use `wrap_angle_delta` in `fly_anim`.
  - Use `pan_free_camera` in both `render_splat_stage` and `render_hybrid_stage`.
  - Unify pitch drag sign to `-dy` across Framed, Free 3D, and Hybrid; scale Framed drag by `atan2(delta_px, focal)`.
  - Clip/letterbox `render_splat_stage` to `framed_photo_rect` when `state.camera_mode == CameraMode::Framed`.
  - Add `WASD`/`QE` (`dt`-scaled) + middle-drag pan in `render_hybrid_stage`.
  - Add `ArrowKeys` look, `+/-` zoom, `Home` reset, and double-click fly-to/recenter in `render_splat_stage`.
  - Replace inline overlay rect math with `compare_overlay_rect` (clipped to viewport).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml; cargo test -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/camera.rs desktop/crates/splat-render/src/renderer.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs desktop/crates/splat-app/tests/mask_canvas.rs
git commit -m "fix(camera): align OpenCV axis presets, camera-relative pan, Framed/Free zoom and overlays"
```

---

### Task 5: Interactive 3D Axis Gizmo, Bottom HUD Parity, Hybrid Telemetry & Phase 1 Docs Sync

**Files:**
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Modify: `desktop/crates/splat-app/src/ui/telemetry_bar.rs`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `docs/kb/features/desktop-app.md`
- Modify: `docs/kb/run-history.md`

**Interfaces:**
- Consumes: `apply_axis_preset`, `world_to_camera_matrix`, `wrap_angle_delta`, `fly_anim` (Task 4)
- Produces:
  - `pub fn project_axis_gizmo_axes(yaw: f32, pitch: f32) -> [(AxisPreset, [f32; 3]); 6]`
  - `HybridUiState::fps: f32` updated every rendered Hybrid frame via EMA (`0.85 * old + 0.15 * inst_fps`).

- [ ] **Step 1: Write failing unit test for `project_axis_gizmo_axes` depth ordering & orientation**

Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
```rust
#[test]
fn test_project_axis_gizmo_axes_sorts_back_to_front() {
    let axes = project_axis_gizmo_axes(0.3, -0.2);
    assert_eq!(axes.len(), 6);
    for w in axes.windows(2) {
        assert!(w[0].1[2] <= w[1].1[2] + 1e-6, "axes not sorted back-to-front: {axes:?}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml test_project_axis_gizmo_axes_sorts_back_to_front`
Expected: FAIL

- [ ] **Step 3: Implement 3D Axis Gizmo, centered HUD parity, Hybrid telemetry, and Phase 1 docs sync**

- `viewport_stage.rs`:
  - Implement `project_axis_gizmo_axes(yaw, pitch)` multiplying the 6 unit cardinal directions (`Right`, `Left`, `Bottom` `+Y`, `Top` `-Y`, `Front` `-Z`, `Back` `+Z`) by `world_to_camera_matrix(yaw, pitch)` and sorting by depth `z`.
  - Render `render_axis_gizmo_3d` (projected X/Y/Z lines + clickable circular axis caps); clicking any cap sets `fly_anim` to `apply_axis_preset(preset, ...)` preserving current `fov_deg`.
  - Center the bottom HUD bar via `egui::Area::new(...).anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -14.0))` (removing the hardcoded `-165.0` offset).
  - Splat bottom HUD controls: `Framed | Free 3D` toggle, `- / 100% / +` zoom buttons, `Overlay %` toggle/slider, `Fullscreen` toggle.
  - Hybrid bottom HUD controls: `Compare Overlay` toggle/slider, `Wire`, `Focus`, `Fullscreen` toggle.
  - Update `state.hybrid_ui.fps` with EMA over `ctx.input(|i| i.predicted_dt)`.
- `telemetry_bar.rs` / `viewport_stage.rs`: render Hybrid telemetry pill showing `f≈XXmm` (35mm-equiv from `fov_y_deg`), street/active splat count, object count, and live FPS.
- `docs/kb/features/desktop-app.md` & `docs/kb/run-history.md`: document Phase 1 changes and refresh `Verified against:` commit header.

- [ ] **Step 4: Run full Phase 1 workspace quality gates**

Run:
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: All three exit 0 with zero warnings and all tests passing.

- [ ] **Step 5: Commit Phase 1 Task 5**

```bash
git add desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-app/src/ui/telemetry_bar.rs desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/tests/mask_canvas.rs docs/kb/features/desktop-app.md docs/kb/run-history.md
git commit -m "feat(desktop): add 3D axis gizmo, centered HUD controls, Hybrid telemetry and Phase 1 docs"
```
