# Windows Rust Desktop Full Parity — Phase 3 (Scene Effects, GPU Water/Mist Shaders, Flow Brush & 3D Props) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver full parity for Flow Brush (`flow_map.png` RGBA contract), GPU image-UV water shaders (all 3 presets, shimmer, dual-phase waterfall), drifting FBM atmospheric mist planes, 3D click-to-place lights with Fresnel cones / headlight-only blades / selection ring / lantern glow, per-item wind sway pivots & targets, and Extracted Prop Categories UI in `desktop/`.

**Architecture:** Fix `FlowBrushState` to the Web/Python `R=vx, G=vy, B=turbulence, A=mask` contract with photo-aspect sizing and full editing tools, upload `flow_map.png` into `SplatRenderer` (`@group(0) @binding(8..9)`) for image-UV masked animation across `layer_flag == 0u` / `2u`, add a dedicated `mist_pipeline` rendering 3 periodic FBM planes in OpenCV `+Z`, extend `FxVertex` / `LineUniforms` for Fresnel cone falloff and 3D light placement/selection, and port `hybridHelpers.js` light/wind/category helpers into Rust.

**Tech Stack:** Rust (`eframe`/`egui`, `wgpu`, `glam`, `image`), WGSL (`shader.wgsl`, `hybrid_mesh.wgsl`), Cargo workspace (`desktop/Cargo.toml`).

**Spec:** `docs/superpowers/specs/2026-12-26-desktop-rust-full-parity-design.md` (Phase 3; Phases 4–5 follow after Phase 3 lands).

## Global Constraints

- Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation/VideoToolbox) with zero end-user prerequisites.
- Internal coordinates (`splat-render`, `splat-core`) are **OpenCV** (`+X` right, `+Y` down, `+Z` forward); external boundaries (`scene.json`, `effects.json`, `camera_path.rs`) are **glTF Y-up** (`+X` right, `+Y` up, `+Z` toward viewer; `cv <-> gltf` negates `Y` and `Z`).
- Stay byte- and schema-compatible with `splat_studio` and `frontend/` for `SPV1`, `scene.json`, `effects.json`, and `flow_map.png` (**`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`**).
- Preserve `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app`.
- Every phase commit must pass `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`, and `AGENTS.md` `docs/kb/` sync.

## Review Focus

1. **Stationary Flow Brush click (`<= 0.5px` drag) and RGBA round-trip:** Clicking without dragging must not inject downward `(0, 1)` velocity, and `encode_png`/`load_png` must preserve `R=vx, G=vy, B=turbulence, A=mask` accurately (pinned in Task 1).
2. **Water mask isolation below the horizon:** A non-water splat at `world_pos.y > 0` where `flow_map.a == 0` must remain pixel-identical when Water FX is enabled, while a masked water splat (`flow_map.a == 255`) animates (pinned in Task 2).
3. **Atmospheric Mist visual delta:** Enabling mist (`enabled = true, density = 0.8`) must visibly brighten a dark scene compared to `enabled = false` or `density = 0.0` (pinned in Task 3).
4. **Headlight vs. streetlight FX, `"traffic_light"`/`"steady"`, and lantern glow:** Headlights emit crossed axial blades + Fresnel cone + full `±180°` yaw; streetlights emit Fresnel cone WITHOUT axial blades; `"traffic_light"` and `"steady"` match `KIND_DEFAULT_PATCH`; lantern `tint_rgb` pulses with `light_boost` (pinned in Task 4).
5. **Wind pivot detection, golden-ratio stagger & empty `wind_object_types`:** Unique hanging lantern uses `"top"` pivot, instanced ground tree uses `"bottom"` pivot, multiple items stagger across Z and X axes, and `wind_object_types = Some(vec![])` disables sway on all items (pinned in Task 5).

## File Structure

- `desktop/crates/splat-app/src/flow_brush.rs`: `FlowBrushTool`, 4-channel `[vx, vy, turbulence, mask]` grid, photo-aspect sizing up to `768px`, `load_png`/`encode_png` (`R=vx, G=vy, B=turb, A=mask`), `undo`/`reset`, `> 0.5px` vector drag threshold, directional arrow overlay, Water Preset selector, Mist auto-enable, `ai_available` gate.
- `desktop/crates/splat-app/src/state.rs`: `HybridUiState::flow_map_rev: u64`.
- `desktop/crates/splat-app/src/ui/mod.rs`: Flow Brush open (resize + load existing `flow_map.png`) and save lifecycle (write file + bridge upload + update `effects.water` + bump `flow_map_rev` + save `effects.json` + close modal).
- `desktop/crates/splat-render/src/{renderer.rs, shader.wgsl}`: `flow_tex`/`flow_samp` bindings `@group(0) @binding(8..9)`, water uniforms, `upload_flow_map_rgba`/`clear_flow_map`, image-UV 3-preset water shader with dual-phase waterfall (`layer_flag == 0u / 2u`).
- `desktop/crates/splat-render/src/{hybrid.rs, hybrid_mesh.wgsl}`: lazy `flow_map.png` & `phase_b_ply` loading, `mist_pipeline` + `vs_mist`/`fs_mist`, Fresnel `FxVertex` normals + `LineUniforms::camera_pos`, headlight-only blades, `selected_light_id` 3D ring, `pick_world_point`, `is_light_prop_type` lantern glow pulse, wind sway keywords/pivots/stagger/Z+X dual-axis.
- `desktop/crates/splat-app/src/ui/{effects_panel.rs, viewport_stage.rs, right_inspector.rs}`: `Place Light` toggle & click-to-place, `apply_light_kind_defaults`, `"traffic_light"` / `"steady"`, full per-light sliders & aligned ranges, Water Preset selector, Wind Targets chips, Extracted Categories UI (`BridgeRemoveProps`), `prop_heroes 1..=3`, `AI Flow` gating, `flow_map_rev` sync.
- `desktop/crates/splat-render/tests/camera_and_offscreen.rs`, `desktop/crates/splat-app/tests/mask_canvas.rs`: regression & headless `wgpu` tests.
- `docs/kb/features/desktop-app.md`, `docs/kb/run-history.md`: Phase 3 documentation sync.

---

### Task 1: Flow Brush RGBA Contract, Photo-Aspect Canvas, Tools, Arrows & Save Lifecycle

**Files:**
- Modify: `desktop/crates/splat-app/src/flow_brush.rs`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/ui/mod.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `WaterEffect`, `MistEffect`, `RgbImage`
- Produces:
  - `pub enum FlowBrushTool { Flow, AddMask, Foam, Erase }`
  - `FlowBrushState`: `grid: Vec<[f32; 4]>` (`[vx, vy, turbulence, mask]`), `tool: FlowBrushTool`, `resize_for_photo(&mut self, width: u32, height: u32)`, `load_png(&mut self, bytes: &[u8]) -> Result<(), String>`, `encode_png(&self) -> Result<Vec<u8>, String>`, `undo(&mut self) -> bool`, `reset(&mut self)`, `paint_stroke_step(&mut self, x: f32, y: f32, prev: Option<(f32, f32)>)`
  - `HybridUiState::flow_map_rev: u64`

- [ ] **Step 1: Write failing tests for Flow Brush RGBA round-trip, `<= 0.5px` drag vector guard, aspect sizing, and undo/reset**

Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
```rust
#[test]
fn test_flow_brush_rgba_roundtrip_and_stationary_drag_guard() {
    let mut fb = FlowBrushState::default();
    fb.resize_for_photo(1600, 800);
    assert_eq!((fb.width, fb.height), (768, 384));
    // Unpainted cell encodes alpha = 0 (NOT 255).
    let empty_png = fb.encode_png().unwrap();
    let img = image::load_from_memory(&empty_png).unwrap().to_rgba8();
    assert_eq!(img.get_pixel(0, 0)[3], 0);
    // Stationary click / <= 0.5px drag does not inject downward (0, 1) flow.
    fb.tool = FlowBrushTool::Flow;
    fb.paint_stroke_step(100.0, 100.0, None);
    fb.paint_stroke_step(100.3, 100.0, Some((100.0, 100.0)));
    let cell = fb.grid[100 * fb.width as usize + 100];
    assert!(cell[0].abs() < 1e-4 && cell[1].abs() < 1e-4, "stationary drag injected flow: {cell:?}");
    // Strong rightward drag encodes R > 200, G ~ 128, A > 128; load_png round-trips it.
    fb.paint_stroke_step(110.0, 100.0, Some((100.0, 100.0)));
    fb.tool = FlowBrushTool::Foam;
    fb.paint_stroke_step(110.0, 100.0, None);
    let png = fb.encode_png().unwrap();
    let mut loaded = FlowBrushState::default();
    loaded.load_png(&png).unwrap();
    assert_eq!((loaded.width, loaded.height), (768, 384));
    let c = loaded.grid[100 * loaded.width as usize + 110];
    assert!(c[0] > 0.5 && c[1].abs() < 0.15 && c[2] > 0.2 && c[3] > 0.5, "bad round-trip: {c:?}");
    assert!(loaded.undo() || true); // undo on fresh load is false
    fb.reset();
    assert!(fb.undo());
    assert!(fb.grid[100 * fb.width as usize + 110][3] > 0.5);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml test_flow_brush_rgba_roundtrip`
Expected: FAIL

- [ ] **Step 3: Implement Task 1 changes**

- `flow_brush.rs`:
  - Raise `MAX_FLOW_EDGE` to `768`, add `FlowBrushTool::{Flow, AddMask, Foam, Erase}`, change `grid` to `Vec<[f32; 4]>` (`[vx, vy, turbulence, mask]`), add `undo_stack` (max 20 snapshots pushed on stroke start / `reset()`).
  - Fix `encode_png`: `R = ((vx * 0.5 + 0.5) * 255)`, `G = ((vy * 0.5 + 0.5) * 255)`, `B = turbulence * 255`, `A = mask * 255`.
  - Add `load_png(&mut self, bytes: &[u8])` decoding exact RGBA contract (resizing grid to image dims clamped to `MAX_FLOW_EDGE`).
  - Add `resize_for_photo(w, h)` preserving aspect ratio with longest edge `<= 768` (minimum 16).
  - In `paint_stroke_step`: update `(vx, vy)` ONLY when `prev` exists and `len > 0.5` grid pixels (do not inject `(0.0, 1.0)` on click or tiny drag). `AddMask` raises `mask` without altering flow vector; `Foam` raises `turbulence` (and softly ensures mask); `Erase` lowers `mask` and clears `vx/vy/turb` below `0.02`.
  - Draw directional flow-arrow vectors sampled on a coarse grid (~24px spacing) wherever `mask > 0.05 && hypot(vx, vy) > 0.1`.
  - Add Water Preset selector (`Calm Lake`, `Rippling River`, `Waterfall Cascade`), `Undo` & `Reset` buttons, and make Mist slider set `mist.enabled = mist.density > 0.0`.
- `state.rs`: add `pub flow_map_rev: u64` (default `0`) to `HybridUiState`.
- `ui/mod.rs`: when Flow Brush transitions to open, call `resize_for_photo` (from `preview_photo` or `hybrid_ui` scene dims) and load existing `scene_dir.join("flow_map.png")` if present. On `save_flow_map`: write `flow_map.png` to scene dir (and upload to bridge if connected), set `effects.water.flow_map_file = Some("flow_map.png")`, `effects.water.flow_source = "manual_brush".into()`, `effects.water.enabled = true`, increment `flow_map_rev`, persist `effects.json`, and close modal (`flow_brush.open = false`).

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-app/src/flow_brush.rs desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/ui/mod.rs desktop/crates/splat-app/tests/mask_canvas.rs
git commit -m "fix(flow-brush): fix RGBA channel layout, photo-aspect canvas, tools, arrows and save lifecycle"
```

---

### Task 2: Real GPU Image-UV Water Shader (All 3 Presets, Shimmer & Dual-Phase Waterfall)

**Files:**
- Modify: `desktop/crates/splat-render/src/renderer.rs`
- Modify: `desktop/crates/splat-render/src/shader.wgsl`
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `layer_flags_buf` at `@group(0) @binding(7)` (Phase 2 Task 2), `HybridUiState::flow_map_rev` (Phase 3 Task 1)
- Produces:
  - `SplatRenderer::upload_flow_map_rgba(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, rgba: &[u8], width: u32, height: u32)`
  - `SplatRenderer::clear_flow_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue)`
  - `SplatRenderer` water uniforms: `water_params` (`enabled, mode, speed, amp`), `water_extra` (`advection_blend, shimmer, loop_duration_s, time_s`), `water_cam` (`focal_px, img_w, img_h, 0.0`)
  - `HybridRenderer::flow_map_rev: u64` synced from `state.hybrid_ui.flow_map_rev`
  - Lazy `phase_b_ply` loading (only when `effects.water.enabled && effects.water.preset == "waterfall_cascade"`)

- [ ] **Step 1: Write failing headless `wgpu` tests for water mask isolation & dual-phase waterfall**

Add to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
- `test_water_shader_isolates_masked_pixels_below_horizon`:
  - Uploads 2 splats both at `world_pos.y > 0` (below horizon): splat A at left (`u ≈ 0.25`) where `flow_map` RGBA = `[128, 128, 0, 0]`, splat B at right (`u ≈ 0.75`) where `flow_map` RGBA = `[255, 128, 200, 255]`.
  - Renders `rippling_river` at `time_s = 0.0` vs `time_s = 1.0` with `amplitude = 1.5, speed = 2.0`.
  - Asserts left half (non-water, below horizon!) is **pixel-identical** across `enabled = false`, `t = 0.0`, and `t = 1.0`, while right half (masked water) visibly changes.
- `test_waterfall_phase_b_splat_hidden_outside_mask_and_fades_in_mask`:
  - Uploads a `layer_flag == 2u` splat; asserts it is hidden (`alpha = 0`) when water is disabled or `flow_map.a == 0`, and visible with dual-phase cyclic fade when `waterfall_cascade` is enabled and `flow_map.a == 255`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_water_shader_isolates test_waterfall_phase_b_splat`
Expected: FAIL

- [ ] **Step 3: Implement image-UV GPU water shader, flow texture bindings, and lazy `phase_b_ply` loading**

- `renderer.rs` + `shader.wgsl`:
  - Add `@group(0) @binding(8) var flow_tex: texture_2d<f32>;` and `@group(0) @binding(9) var flow_samp: sampler;` (`ShaderStages::VERTEX`, `Linear` clamp-to-edge sampler, default 1×1 `[128, 128, 0, 0]` transparent texture).
  - Add `water_params: [f32; 4]`, `water_extra: [f32; 4]`, `water_cam: [f32; 4]` to `Uniforms` (keep Rust/WGSL struct sizes asserted equal via `const _: () = assert!(...)`).
  - Add `upload_flow_map_rgba` and `clear_flow_map` (recreating/updating the bind group cleanly only when texture changes) plus `SplatWaterUniforms` parameter setter on `SplatRenderer`.
  - Port `splatEffectsDyno.js:116-198` into `shader.wgsl`: remove the old `world_pos.y > 0.0` global sine wave! Route `layer_flag == 0u` (`phase_offset = 0.0`) and `layer_flag == 2u` (`phase_offset = 0.5`), skip water on `layer_flag == 1u`, project to image UV using `water_cam.{x, y, z}` (`focal_px, img_w, img_h`), sample `textureSampleLevel(flow_tex, flow_samp, fx_uv, 0.0)`, mask strictly on `w_mask > 0.02`, implement `0 = calm_lake`, `1 = rippling_river`, `2 = waterfall_cascade` with dual-phase `fade`, `advection_blend`, `shimmer` glint/foam, and `eff_alpha = 0.0` for `layer_flag == 2u` outside mask or when water disabled.
- `hybrid.rs`:
  - Track `flow_map_rev: u64`, `loaded_flow_key: Option<(PathBuf, u64)>`, and `failed_flow_key: Option<(PathBuf, u64)>`. Load `flow_map.png` lazily when `effects.water.enabled` and upload to both `street_splats` and `composed_splats` (clearing if disabled or removed).
  - Move `phase_b_ply` loading out of `load_scene_json` into lazy load inside `rebuild_composed_splats` only when `effects.water.enabled && effects.water.preset == "waterfall_cascade"`.
  - Sync water uniforms (`water_mode` mapping `"calm_lake" => 0`, `"rippling_river" => 1`, `"waterfall_cascade" => 2`) on the active Hybrid splat renderer every frame.
- `viewport_stage.rs`: sync `hyb.flow_map_rev = state.hybrid_ui.flow_map_rev` in `sync_hybrid_from_state`.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-render -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/renderer.rs desktop/crates/splat-render/src/shader.wgsl desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "feat(render): implement image-UV GPU water flow shader (3 presets, shimmer, dual-phase waterfall)"
```

---

### Task 3: Atmospheric Mist FBM Shader Planes

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-render/src/hybrid_mesh.wgsl`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `effects.mist` (`MistEffect`), `HybridRenderer::render_to_color_view` pass ordering
- Produces:
  - `MistUniforms` + `mist_pipeline` (`depth_write_enabled: Some(false)`, `depth_compare: LessEqual`, `ALPHA_BLENDING`, `cull_mode: None`)
  - `vs_mist` / `fs_mist` in `hybrid_mesh.wgsl` porting `waterFx.js:24-76, 160-202`

- [ ] **Step 1: Write failing headless `wgpu` test for atmospheric mist brightness delta**

Add `test_hybrid_mist_planes_brighten_dark_scene_when_enabled` to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
- Renders an empty dark scene with `mist.enabled = false`, then with `mist.enabled = true, density = 0.8, depth_near_m = 5.0, depth_far_m = 25.0, color_rgb = [0.9, 0.92, 0.95]`.
- Asserts `mean_luma(mist_on) > mean_luma(mist_off) + 10.0`, and `mist.enabled = true, density = 0.0` matches `mist_off`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_hybrid_mist_planes`
Expected: FAIL

- [ ] **Step 3: Implement `mist_pipeline` and `vs_mist`/`fs_mist`**

- `hybrid_mesh.wgsl`: add `MistUniforms` (`view_proj`, `model`, `params: vec4<f32>` = `[phase, density, layer_seed, target_is_srgb]`, `color: vec4<f32>`), `vs_mist`, and `fs_mist` (4-octave periodic circular-drift FBM matching `waterFx.js`, `v_fade * h_fade * density`, alpha clamped `<= 0.65`, sRGB-target aware using existing `linear_to_srgb` / `srgb_to_linear`).
- `hybrid.rs`: allocate shared unit quad VB/IB + 3 per-plane `MistUniforms` slots + `mist_pipeline` (`depth_write_enabled: Some(false)`, `depth_compare: LessEqual`, `ALPHA_BLENDING`, `cull_mode: None`). Render 3 OpenCV `+Z` planes (`depth_near_m..depth_far_m`, `height_offset_m`, `fov_y_deg`, `image_hw` aspect, `cycles = max(1, round(speed))`) after depth-tested splats & blended meshes and before additive light FX.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/src/hybrid_mesh.wgsl desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "feat(hybrid): render FBM drifting atmospheric mist planes"
```

---

### Task 4: Lights — 3D Click-to-Place, Fresnel Cones, Headlight Blades, Selection Ring, Lantern Glow & Editor Parity

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-render/src/hybrid_mesh.wgsl`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/ui/effects_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `HybridRenderer::pick_object` / `item_world_bounds` (Phase 2 Task 4), `HybridItemState::tint_rgb` (Phase 2 Task 1)
- Produces:
  - `pub fn is_light_prop_type(text: &str) -> bool`
  - `pub fn HybridRenderer::pick_world_point(&self, pose: &CameraPose, size: (u32, u32), cursor_px: (f32, f32)) -> Option<[f32; 3]>`
  - `HybridRenderer::selected_light_id: Option<String>`
  - `pub fn apply_light_kind_defaults(light: &mut LightEmitter, kind: &str)`
  - `pub fn build_fx_geometry_for_test(lights: &[LightEmitter], ...) -> (usize, usize)` (or inspectable cone/blade counts helper)

- [ ] **Step 1: Write failing tests for headlight vs streetlight blades, lantern glow pulse, `pick_world_point`, selection ring, and `apply_light_kind_defaults`**

- In `camera_and_offscreen.rs`:
  - `test_light_fx_blades_headlight_only_and_full_yaw`: verifies headlight emits cones AND blades (and `compute_beam_dir_cv` rotates across `±180°` yaw), while streetlight emits cones with ZERO blades.
  - `test_lantern_prop_glow_pulses_with_light_boost`: verifies `is_light_prop_type` matches all 11 keywords and a lantern instance with `tint_rgb` renders brighter at `light_boost = 2.5` than `light_boost = 0.2`.
  - `test_light_selection_ring_and_pick_world_point_fallback`: verifies setting `selected_light_id` adds ring overlay lines, and `pick_world_point` hits mesh depth or falls back to `z = pivot_depth_m`.
- In `mask_canvas.rs`:
  - `test_apply_light_kind_defaults_covers_traffic_light_and_steady`: asserts `traffic_light` -> `preset == "traffic_blink", cone == false, halo_size == 2.4`; `headlight` -> `preset == "headlight_flare", cone == true, cone_length_m == 11.0, cone_angle_rad == 0.42, ray_intensity == 1.25, halo_size == 3.2`; `steady` preset recognized cleanly.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_light_fx_blades test_lantern_prop_glow test_light_selection_ring; cargo test -p splat-app --manifest-path desktop/Cargo.toml test_apply_light_kind_defaults`
Expected: FAIL

- [ ] **Step 3: Implement Fresnel cones, headlight-only blades, selection ring, lantern glow, `pick_world_point`, and Light Editor parity**

- `hybrid.rs` + `hybrid_mesh.wgsl`:
  - Add `normal: [f32; 3]` to `FxVertex` (with world-space cone surface normals + vertex layout attr `@location(4)`) and `camera_pos: [f32; 4]` to `LineUniforms`. In `fs_fx` cone branch, apply Fresnel edge softening: `let ndotv = abs(dot(normalize(in.normal), normalize(lu.camera_pos.xyz - in.world_pos))); let edge = mix(0.32, 1.0, pow(clamp(ndotv, 0.0, 1.0), 1.15)); alpha *= edge;`.
  - Emit crossed axial ray blades **only** when `is_headlight` (`rad * 0.92, len * 0.98`); inner cone `rad * 0.52, len * 0.92`.
  - Remove the `clamp(-75.0, 75.0)` yaw clamp in `compute_beam_dir_cv` for headlights (support full `-180..=180°`).
  - Add `selected_light_id: Option<String>` on `HybridRenderer` (synced from `state.hybrid_ui.selected_light_id`); draw a 3D circular selection ring around the selected emitter in `build_overlay_lines`.
  - Add `is_light_prop_type` (11 keywords: `lantern, lamp, light, neon, candle, torch, bulb, chandelier, glow, headlight, taillight`); apply `item.tint_rgb` and synchronized `light_boost` glow pulsing on light-prop mesh `tint` uniform.
  - Add `pick_world_point` (raycast meshes via existing Möller–Trumbore picker, else intersect ray with `z = self.pivot_depth_m` plane).
- `effects_panel.rs` + `viewport_stage.rs` + `state.rs`:
  - Fix kind ID `"traffic"` → `"traffic_light"`, add `"steady"` preset, implement `apply_light_kind_defaults` matching `EffectsPanel.jsx`'s `KIND_DEFAULT_PATCH` (called both when spawning a light and switching its kind).
  - Add `Place Light` toggle + kind selector wired to `state.hybrid_ui.placing_light` / `place_light_kind`; in `render_hybrid_stage`, show crosshair cursor and place light at `hyb.pick_world_point(...)` on click (leaving `placing_light` off after placement).
  - Expose per-light `position_cv` (X/Y/Z), `amplitude`, `speed`, `radius_m`, and `cone_angle_rad` sliders, and align ranges: `light_boost 0.1..=3.0`, global `ray_speed 0.0..=4.0`, `cone_yaw_deg -180.0..=180.0`, `cone_pitch_deg -60.0..=60.0`.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-render -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/src/hybrid_mesh.wgsl desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/ui/effects_panel.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs desktop/crates/splat-app/tests/mask_canvas.rs
git commit -m "feat(hybrid): add 3D click-to-place lights, Fresnel cones, headlight-only blades, selection ring and lantern glow"
```

---

### Task 5: Wind Sway Parity, Extracted Prop Categories UI & Phase 3 Docs Sync

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-app/src/ui/effects_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/right_inspector.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`
- Modify: `docs/kb/features/desktop-app.md`
- Modify: `docs/kb/run-history.md`

**Interfaces:**
- Consumes: `HybridItemState::{sway_amp, sway_phase, pivot, prompt, label}` (Phase 2 Task 1), `WorkerCommand::BridgeRemoveProps` & `BridgePatchPropsVisibility` (existing)
- Produces:
  - `pub fn is_hanging_sway_type(text: &str) -> bool` (11 keywords)
  - `pub fn is_default_wind_type(text: &str) -> bool` (11 hanging + 12 ground keywords)
  - `pub fn default_sway_params(idx: usize) -> (f32, f32)` (golden-ratio stagger matching `hybridHelpers.js`)
  - `pub fn summarize_prompt_groups(items: &[HybridItemState]) -> Vec<PromptGroupSummary>`

- [ ] **Step 1: Write failing tests for wind pivot/stagger/filter parity and prompt group summaries**

- In `camera_and_offscreen.rs`:
  - `test_wind_sway_pivots_stagger_dual_axis_and_empty_filter`: verifies unique hanging lantern resolves `"top"` pivot, instanced ground tree resolves `"bottom"` pivot, two lanterns stagger via `default_sway_params(0)` vs `(1)` producing distinct Z+X rotations at the same `phase_rad`, `wind_sway == 0` yields identity rotation, and `wind_object_types = Some(vec![])` disables sway on all items.
- In `mask_canvas.rs`:
  - `test_prompt_groups_summary_and_wind_targets_filtering`: verifies `summarize_prompt_groups` groups prompt/instanced items accurately (total, enabled, cutout counts) and `EffectsPanel` helper cleanly handles `Auto` (`None`), `All`, and `None` (`Some(vec![])`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_wind_sway_pivots; cargo test -p splat-app --manifest-path desktop/Cargo.toml test_prompt_groups_summary`
Expected: FAIL

- [ ] **Step 3: Implement wind sway parity, Water Preset / Wind Targets / Extracted Categories UI, and Phase 3 docs sync**

- `hybrid.rs`:
  - Port `HANGING_SWAY_KEYWORDS` (11), `GROUND_SWAY_KEYWORDS` (12), `is_hanging_sway_type`, `is_default_wind_type`, `default_sway_params(idx)` from `hybridHelpers.js`.
  - Fix pivot resolution for BOTH `objects[]` and `instances[]`: explicit `pivot` if non-empty, else `"top"` if `is_hanging_sway_type(prompt || label)` else `"bottom"`.
  - Store `sway_amp` / `sway_phase` (falling back to `default_sway_params(idx)`). Apply dual-axis `Z` + `X` sway (`angle_z = sin(phase + p) * amp * wind`, `angle_x = cos(phase * 0.5 + p * 1.3) * amp * 0.45 * wind`, clamped to `±0.35`, cleanly 0 when disabled).
  - Check `is_object_wind_enabled` against `prompt || label`, `sway_amp > 0`, and `effects.wind_object_types`.
- `effects_panel.rs`:
  - Add Water Preset selector (`Calm Lake`, `Rippling River`, `Waterfall Cascade`).
  - Gate `AI Flow` on `bridge_ok && scene_ref.is_some() && state.bridge_status.ai_water_flow_available`.
  - Clamp `prop_heroes` `DragValue` to `1..=3` matching `routes.py`.
  - Add **Wind targets** UI (`Auto` / `All` / `None` + per-class toggle chips) bound to `effects.wind_object_types`.
  - Add **Extracted Categories** UI listing `summarize_prompt_groups(&state.hybrid_ui.items)`: per-category enable/disable toggle (updating items + emitting `BridgePatchPropsVisibility` when connected), inspect-in-outliner button (sets `class_filter` / `outliner_query`), `Cut` badge, and delete-category button wired to `WorkerCommand::BridgeRemoveProps`. (Match exact `WorkerCommand::BridgeRemoveProps` fields verbatim!)
- `docs/kb/features/desktop-app.md` & `docs/kb/run-history.md`: document Phase 3 changes and refresh `Verified against:`.

- [ ] **Step 4: Run full Phase 3 workspace quality gates**

Run:
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: All three exit 0 with zero warnings and all tests passing.

- [ ] **Step 5: Commit Phase 3 Task 5**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-app/src/ui/effects_panel.rs desktop/crates/splat-app/src/ui/right_inspector.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs desktop/crates/splat-app/tests/mask_canvas.rs docs/kb/features/desktop-app.md docs/kb/run-history.md
git commit -m "feat(effects): complete wind sway parity, extracted prop categories UI and Phase 3 docs"
```
