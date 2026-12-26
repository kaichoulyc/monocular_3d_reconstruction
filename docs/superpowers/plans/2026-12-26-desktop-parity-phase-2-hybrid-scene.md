# Windows Rust Desktop Full Parity — Phase 2 (Hybrid 3D Scene, GLB Meshes, Unified Splat Compositing & Outliner) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring Hybrid 3D scene loading, `scene.json` schema parity, unified depth-sorted splat compositing, full GLTF node/material PBR & wireframe rendering, front-anchored length stretch, live triangle ray picking, and Scene Outliner / shortcut parity in `desktop/` up to the Web studio reference.

**Architecture:** Merge active Hybrid splat layers (`street` + visible `Splat`-mode objects + optional `phase_b_ply`) into a single combined `SplatRenderer` buffer tagged with `layer_flags` (one global 65k-bucket async depth sort) with negative caching for missing files. Traverse full GLTF node hierarchies into per-primitive GPU draws with inverse-transpose normals, linear-space Lit PBR + up to 4 dynamic `effects.lights` point lights, separate alpha-blended depth pass, and per-item transformed wireframes. Anchor length stretch at real mesh `bounds_min[2]`, run live Möller–Trumbore triangle ray picking across transformed primitives, and align the Outliner UI and guarded `M`/`S`/`H` shortcuts with `RightInspector.jsx`.

**Tech Stack:** Rust (`eframe`/`egui`, `egui-wgpu`, `wgpu`, `glam`, `gltf`, `serde`), WGSL (`shader.wgsl`, `hybrid_mesh.wgsl`), Cargo workspace (`desktop/Cargo.toml`).

**Spec:** `docs/superpowers/specs/2026-12-26-desktop-rust-full-parity-design.md` (Phase 2; Phases 3–5 follow after Phase 2 lands).

## Global Constraints

- Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation/VideoToolbox) with zero end-user prerequisites.
- Internal coordinates (`splat-render`, `splat-core`) are **OpenCV** (`+X` right, `+Y` down, `+Z` forward); external boundaries (`scene.json`, `effects.json`, `camera_path.rs`) are **glTF Y-up** (`+X` right, `+Y` up, `+Z` toward viewer; `cv <-> gltf` negates `Y` and `Z`).
- Stay byte- and schema-compatible with `splat_studio` and `frontend/` for `SPV1`, `scene.json`, `effects.json`, `flow_map.png`, and autosave `metadata.json`.
- Preserve `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app`.
- Every phase commit must pass `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`, and `AGENTS.md` `docs/kb/` sync.

## Review Focus

1. **Closer street splat occluding farther `Splat`-mode object splat:** Inside `HybridRenderer`'s unified splat compositor, depth ordering across `street` + `Splat`-mode objects must be global (closer street splat hides farther object splat rather than object drawing blindly on top) (pinned in Task 2).
2. **Missing/corrupt `splat_ply` or `fused_ply`:** Negative load cache must prevent repeated synchronous disk I/O across frames until `load_scene_json` reloads or `street_rev` bumps (pinned in Task 2).
3. **Multi-node, multi-material, non-indexed GLB & transformed wireframe:** Node TRS transforms and per-primitive `baseColorFactor`/texture/vertex colors must survive loading, and instanced wireframes must render at the item's transformed pose with zero selection/lights (pinned in Task 3).
4. **L-shaped/rotated mesh with anisotropic scale & length stretch, and view-mode gating:** Ray picking must hit the triangle, return `None` in the empty AABB corner, and return `None` (along with hidden selection boxes/tags) in `Street`/`Fused` modes and for `Splat`/`Off` items (pinned in Task 4).
5. **Guarded `M`/`S`/`H` shortcuts on mesh-only objects & bridge sync:** Pressing `S` on an item with `has_splat == false` must leave `display` unchanged; valid `M`/`S`/`H` changes on bridge-backed scenes must return `WorkerCommand::BridgePatchPropsVisibility` (pinned in Task 5).

## File Structure

- `desktop/crates/splat-render/src/hybrid_types.rs`: `street_rev`, `visible`, optional `display`, anisotropic `scale: [f32; 3]`, `tint_rgb`, `sway_amp`, `sway_phase`, `cutout` alias, `resolve_initial_display`.
- `desktop/crates/splat-core/src/autosave.rs`: standalone `hybrid/scene.json` root opening and hybrid-only folder discovery.
- `desktop/crates/splat-core/src/spv1.rs`: `layer_flags: Vec<u32>`, `MAX_COMPOSED_SPLATS`, `merge_spv1_layers`.
- `desktop/crates/splat-render/src/{renderer.rs, shader.wgsl}`: optional `layer_flags_buf` at `@group(0) @binding(7)`.
- `desktop/crates/splat-render/src/{hybrid.rs, hybrid_mesh.wgsl}`: unified splat compositor, negative load cache, full GLTF node/material/alpha/wireframe pipelines, linear Lit PBR + 4 dynamic point lights, front-anchored stretch, live world bounds, Möller–Trumbore triangle picking, gated overlays/tags.
- `desktop/crates/splat-app/src/{state.rs, ui/{viewport_stage.rs, right_inspector.rs, mod.rs}}`: hover-leave clear, `class_filter` chips, `Inst`/`Cut` badges, `item.id` subtitle, `Reset len`/`1×`, aligned slider ranges, `Fused` availability gating, Objects tab cutout/restore actions, guarded `M`/`S`/`H` shortcut helper with bridge sync.
- `desktop/crates/splat-render/tests/camera_and_offscreen.rs`, `desktop/crates/splat-app/tests/mask_canvas.rs`: regression & headless `wgpu` tests.
- `docs/kb/features/desktop-app.md`, `docs/kb/run-history.md`: Phase 2 documentation sync.

---

### Task 1: `scene.json` Schema Parity & Standalone `hybrid/` Folder Support

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid_types.rs`
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-core/src/autosave.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: existing `HybridSceneManifest`, `HybridObjectMeta`, `HybridInstanceMeta`, `HybridItemState`, `load_autosave_folder`, `summarize_dir`
- Produces:
  - `HybridSceneManifest::street_rev: Option<u64>`
  - `HybridObjectMeta`: `visible: Option<bool>`, `display: Option<String>`, `sway_amp: Option<f32>`, `sway_phase: Option<f32>`, `pivot: Option<String>`, `tint_rgb: Option<[f32; 3]>`, `#[serde(default, alias = "cutout")] cutout_applied: bool`
  - `HybridInstanceMeta`: `visible: Option<bool>`, `display: Option<String>`, `scale: [f32; 3]` (scalar `f32` → `[s, s, s]` OR `[f32; 3]`, no averaging), `tint_rgb: Option<[f32; 3]>`, `sway_amp: Option<f32>`, `sway_phase: Option<f32>`, `#[serde(default, alias = "cutout")] cutout_applied: bool`
  - `pub fn resolve_initial_display(display: Option<&str>, visible: Option<bool>) -> ObjectDisplayMode`
  - `HybridItemState`: `base_scale: [f32; 3]`, `tint_rgb: Option<[f32; 3]>`, `sway_amp: Option<f32>`, `sway_phase: Option<f32>`

- [ ] **Step 1: Write failing tests for schema parity and standalone `hybrid/` folder loading**

In `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
```rust
#[test]
fn test_hybrid_manifest_preserves_anisotropic_scale_visible_tint_and_sway() {
    let json = r#"{
        "street_rev": 3,
        "objects": [{ "id": "obj_0", "label": "car", "visible": false, "cutout": true, "pivot": "top", "sway_amp": 0.12, "sway_phase": 1.5, "tint_rgb": [1.0, 0.8, 0.6] }],
        "instances": [
            { "id": "inst_0", "label": "lantern", "scale": [1.2, 2.4, 0.8], "visible": true, "tint_rgb": [1.0, 0.6, 0.2], "sway_amp": 0.2, "sway_phase": 0.7 },
            { "id": "inst_1", "label": "pole", "scale": 1.5, "display": "splat" }
        ]
    }"#;
    let m: HybridSceneManifest = serde_json::from_str(json).unwrap();
    assert_eq!(m.street_rev, Some(3));
    assert_eq!(resolve_initial_display(m.objects[0].display.as_deref(), m.objects[0].visible), ObjectDisplayMode::Off);
    assert!(m.objects[0].cutout_applied);
    assert_eq!(m.objects[0].pivot.as_deref(), Some("top"));
    assert_eq!(m.objects[0].sway_amp, Some(0.12));
    assert_eq!(m.instances[0].scale, [1.2, 2.4, 0.8]);
    assert_eq!(m.instances[1].scale, [1.5, 1.5, 1.5]);
    assert_eq!(resolve_initial_display(m.instances[1].display.as_deref(), m.instances[1].visible), ObjectDisplayMode::Splat);
}
```
In `desktop/crates/splat-core/src/autosave.rs` (`#[cfg(test)] mod tests`):
- Add `test_standalone_hybrid_dir_discovered_and_loaded`: creates a temp directory with `scene.json` at root (no `scene.spv1`/`.splat`/`.ply`), verifies `list_autosaves` finds it via `summarize_dir` and `load_autosave_folder` returns `hybrid_scene_json == Some(dir.join("scene.json"))`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_hybrid_manifest_preserves_anisotropic_scale; cargo test -p splat-core --manifest-path desktop/Cargo.toml test_standalone_hybrid_dir_discovered_and_loaded`
Expected: FAIL

- [ ] **Step 3: Implement schema fields, anisotropic scale, `resolve_initial_display`, and standalone `hybrid/` loading**

- `hybrid_types.rs`: add fields & `deserialize_scale_vec3` (accepting scalar `f32` as `[s, s, s]` or `[f32; 3]`, guarding non-finite values to `1.0`), and `resolve_initial_display`. Re-export `resolve_initial_display` from `splat-render/src/lib.rs` if needed by tests.
- `hybrid.rs`: update `HybridItemState` (`base_scale: [f32; 3]`, `tint_rgb`, `sway_amp`, `sway_phase`), `item_from_object` / `item_from_instance` (using `resolve_initial_display`, copying `pivot`/`tint_rgb`/`sway_amp`/`sway_phase`), `load_scene_json` instance bounds scaling (per-axis `s[0..3]`), and `item_model_matrix` (`Vec3::new(s[0].max(0.01), s[1].max(0.01), s[2].max(0.01))`). Update any callers in `desktop/crates/` referencing `base_scale` as `f32`.
- `autosave.rs`: in `load_autosave_folder` accept `dir.join("hybrid").join("scene.json")` OR root `dir.join("scene.json")`; in `summarize_dir` include folders containing either `hybrid/scene.json` or root `scene.json` even when `scene.{spv1,splat,ply}` are absent.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-core -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-core -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid_types.rs desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/src/lib.rs desktop/crates/splat-core/src/autosave.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "fix(hybrid): align scene.json schema (anisotropic scale, visible, tint/sway) and standalone hybrid folders"
```

---

### Task 2: Unified Splat Compositor & Negative Load Cache

**Files:**
- Modify: `desktop/crates/splat-core/src/spv1.rs`
- Modify: `desktop/crates/splat-render/src/renderer.rs`
- Modify: `desktop/crates/splat-render/src/shader.wgsl`
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `Spv1Scene` (Phase 1 Task 1), `HybridItemState` (Phase 2 Task 1)
- Produces:
  - `Spv1Scene::layer_flags: Vec<u32>` (default empty; `0` = street/phase-A, `1` = object splat, `2` = waterfall `phase_b_ply`)
  - `pub const MAX_COMPOSED_SPLATS: usize = 4_000_000;`
  - `pub fn merge_spv1_layers(layers: &[(&Spv1Scene, u32)], max_splats: usize) -> Spv1Scene`
  - `SplatRenderer` `@group(0) @binding(7) var<storage, read> layer_flags_buf: array<u32>`
  - `HybridRenderer::failed_splat_load_count(&self) -> usize` (or `is_splat_path_failed(&self, rel: &str) -> bool`) for negative-cache testing

- [ ] **Step 1: Write failing tests for `merge_spv1_layers`, negative load cache, and global depth occlusion**

- In `spv1.rs`: `test_merge_spv1_layers_harmonizes_sh_sets_flags_and_subsamples_street`:
  - Merges SH0 street (10 splats, flag `0`), SH3 object (4 splats, flag `1`), SH0 phase-B (3 splats, flag `2`) with `max_splats = 12`.
  - Asserts `merged.count == 12`, all 4 object splats (`flag == 1`) and all 3 phase-B splats (`flag == 2`) are preserved intact, street (`flag == 0`) is uniformly stride-subsampled to 5 splats, and `merged.sh_degree == 3` with `merged.sh_bands.len() == 3` padded with neutral bytes (`128u8` packed in `u32`, i.e., `0x80808080`) for SH0 splats.
- In `camera_and_offscreen.rs`:
  - `test_hybrid_negative_cache_skips_missing_splat_retries_until_reload`: loads scene with missing `splat_ply` and `fused_ply`, calls `ensure_object_splat_loaded` and `ensure_fused_loaded` twice, asserts both paths are cached as failed (no retry), and `load_scene_json` clears the failed cache.
  - `test_hybrid_unified_compositor_closer_street_occludes_farther_object`: creates opaque red street splat at `z = 2.0` and opaque green object splat (`display = Splat`) at `z = 5.0` aligned on center pixel; renders Hybrid view offscreen and asserts center pixel is red-dominant (street occludes object — previously object drew blindly on top!).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml test_merge_spv1_layers; cargo test -p splat-render --manifest-path desktop/Cargo.toml test_hybrid_negative_cache test_hybrid_unified_compositor_closer_street_occludes`
Expected: FAIL

- [ ] **Step 3: Implement `merge_spv1_layers`, `layer_flags_buf`, unified compositor, and negative load cache**

- `spv1.rs`: add `pub layer_flags: Vec<u32>` (`Vec::new()` default in parse/pack), `pub const MAX_COMPOSED_SPLATS: usize = 4_000_000;`, and `pub fn merge_spv1_layers(layers: &[(&Spv1Scene, u32)], max_splats: usize) -> Spv1Scene`. Keep `SPV1` binary format untouched. For SH harmonization, take max `sh_degree` and per-band max `sh_scales[b]` (rescaling existing quantized signed-norm bytes `(byte - 128) * (old_scale / new_scale)` or filling neutral `0x80808080` when a layer lacks band `b`).
- `renderer.rs` + `shader.wgsl`: add `@group(0) @binding(7) var<storage, read> layer_flags_buf: array<u32>;` (visibility `VERTEX`), uploading `scene.layer_flags` (or 1-element `[0u]` fallback when empty/shorter than `count`). Note: bind-group layout stays well within `wgpu` limits (8 bindings total).
- `hybrid.rs`:
  - Store `street_spv1: Option<Arc<Spv1Scene>>`, `object_spv1_cache: HashMap<String, Arc<Spv1Scene>>`, `phase_b_spv1: Option<Arc<Spv1Scene>>`, `failed_splat_paths: HashSet<String>` (cleared on `load_scene_json`), `composed_splats: SplatRenderer`, `composed_signature: Vec<String>`, and `street_splat_count_cached: u32`.
  - Add `rebuild_composed_splats(&mut self, device, queue)` comparing current active signature (`street_rev` + sorted visible `display == Splat` object IDs with loaded `spv1` + `phase_b` flag) and rebuilding via `merge_spv1_layers(..., MAX_COMPOSED_SPLATS)` only when changed.
  - In `ensure_object_splat_loaded` and `ensure_fused_loaded`, skip immediately if path is in `failed_splat_paths`; insert into `failed_splat_paths` if file is missing or `import_scene_file` fails.
  - Propagate `sort_wake_cb` to `composed_splats`, `street_splats`, and `fused_splats`.
  - In `render_to_color_view`: `Hybrid` mode renders `composed_splats`; `Street` mode renders `street_splats`; `Fused` mode renders `fused_splats`; `Meshes` mode skips splats. Keep `street_splat_count()` and `loaded_object_splat_count()` returning accurate counts.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-core -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-core -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-core/src/spv1.rs desktop/crates/splat-render/src/renderer.rs desktop/crates/splat-render/src/shader.wgsl desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "feat(hybrid): unify Hybrid splat compositor for global depth sorting and add negative load cache"
```

---

### Task 3: Full GLB Scene Graph, Multi-Primitive PBR Lit Shading & Per-Item Wireframes

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-render/src/hybrid_mesh.wgsl`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `HybridRenderer` (`hybrid.rs`), `effects.lights` (`SceneEffects`), `target_format.is_srgb()`
- Produces:
  - Full scene-graph `LoadedGlbAsset` containing `primitives: Vec<LoadedGlbPrimitive>` (each with vertices incl. `color: [f32; 4]`, indices, `wire_indices` untruncated, per-primitive albedo texture + sampler wrap mode + `base_color_factor`, `alpha_mode`, and CPU triangles for Task 4 picking)
  - `mesh_blend_pipeline` (`depth_write_enabled: false`, alpha blending, drawn after opaque/masked meshes)
  - `wire_mesh_pipeline` (`vs_wire_mesh` multiplying `m.view_proj * m.model`, drawn *instead of* solid fill when `self.wireframe == true`)
  - Updated `MeshUniforms` with inverse-transpose `normal_mat_c0/c1/c2`, `base_color_factor`, `shading_flags`, and up to 4 dynamic `effects.lights` point lights

- [ ] **Step 1: Write failing tests for multi-node/multi-material/non-indexed GLB, transformed wireframe, dynamic Lit point lights, and alpha-blended depth**

Add to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
- `test_glb_loader_preserves_node_trs_multi_primitive_materials_and_non_indexed`: construct minimal in-memory `.glb` bytes with a translated parent node + 2 primitives (one textured/indexed with `base_color_factor`, one non-indexed with `COLOR_0` vertex colors); assert transformed OpenCV bounds, 2 distinct primitives, non-empty vertex/index/wire counts, and correct OpenCV upward default normal `[0.0, -1.0, 0.0]`.
- `test_hybrid_wireframe_renders_at_transformed_instance_pose_without_selection`: render an instanced mesh translated off-origin (`base_pos = [3.0, 0.0, 8.0]`) with `wireframe = true`, `selected_id = None`, no lights; assert wireframe pixels appear at the translated screen region and NOT at world origin.
- `test_hybrid_lit_mode_responds_to_dynamic_point_light`: render a grey mesh in `HybridShading::Lit` with no lights vs. a bright warm point light in `effects.lights` nearby; assert the lit frame is strictly brighter on the red channel.
- `test_hybrid_blended_mesh_does_not_occlude_opaque_mesh_behind`: render a semi-transparent (`alphaMode: BLEND, alpha = 0.2`) mesh in front of an opaque green mesh; assert green shines through behind the blended mesh.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_glb_loader_preserves_node_trs test_hybrid_wireframe_renders_at_transformed test_hybrid_lit_mode_responds_to_dynamic test_hybrid_blended_mesh_does_not_occlude`
Expected: FAIL

- [ ] **Step 3: Implement full GLTF node graph, multi-primitive PBR shader, blend pass, and transformed wireframes**

- `hybrid.rs`:
  - Traverse `doc.scenes()` recursively with `walk_node(node, parent_gltf_mat, ...)`; convert world matrix to OpenCV via `C * M_gltf * C` (`C = diag(1, -1, -1, 1)`). If `doc.scenes()` is empty, fall back to `doc.meshes()`.
  - Keep per-primitive `LoadedGlbPrimitive` (never collapse all primitives to `images.first()`): resolve `prim.material().pbr_metallic_roughness().base_color_texture()` (and sampler wrap U/V + mipmaps/anisotropy where supported), `base_color_factor()`, `COLOR_0` (`[1,1,1,1]` default), `alpha_mode()` (`Opaque`, `Mask(cutoff)`, `Blend`). Support non-indexed primitives (sequential `0..len` indices). Remove the `60_000` cap on `wire_indices`. Store default missing normals as glTF `[0, 1, 0]` so `C` maps to OpenCV upward `[0, -1, 0]` (or directly `[0, -1, 0]` in OpenCV).
  - Precompute CPU triangles `Vec<[[f32; 3]; 3]>` per primitive (for Task 4 live ray picking).
  - Note on `wgpu` limits: `MeshUniforms` with 4 inline `point_lights_pos` + 4 `point_lights_col` is `2 * 64 + 3 * 16 + 3 * 16 + 8 * 16 = 352` bytes (well under 16 KB uniform limit).
  - Compute inverse-transpose `normal_mat = Mat3::from_mat4(model).inverse().transpose()` (falling back to identity on singular matrices).
  - Upload `target_is_srgb` (`1.0` if `target_format.is_srgb()` else `0.0`).
  - Add `mesh_blend_pipeline` (`depth_write_enabled: false`, alpha blending) rendered after all opaque/masked primitives, and `wire_mesh_pipeline` (`PrimitiveTopology::LineList`, `vs_wire_mesh` using `m.view_proj * m.model`) rendered **instead of** solid fill when `self.wireframe == true` (always writing per-item `MeshUniforms` even with no selection/lights).
  - Remove the old origin-locked `mesh.wire_buf` draw through `line_pipeline`.
- `hybrid_mesh.wgsl`:
  - Add `@location(3) color: vec4<f32>` to `MeshInput`, inverse-transpose `normal_mat_c0/c1/c2`, `base_color_factor`, `shading_flags`, `point_lights_pos[4]`, `point_lights_col[4]` to `MeshUniforms`.
  - In `fs_mesh`: `@builtin(front_facing) is_front: bool` flips `n` for backfaces; alpha-cutout `discard` when `alpha < shading_flags.x`; convert sRGB albedo sample to linear, apply `base_color_factor * in.color * m.tint`, in Lit mode add hemisphere ambient + 2 directional lights + up to 4 dynamic point lights (smooth inverse-square falloff) in linear space, encode back to sRGB when `shading_flags.y < 0.5`.
  - Add `vs_wire_mesh` / `fs_wire_mesh` multiplying `m.view_proj * m.model * vec4(in.pos, 1.0)`.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/src/hybrid_mesh.wgsl desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "feat(hybrid): support full GLB node graph, multi-primitive PBR lighting and transformed wireframes"
```

---

### Task 4: Front-Anchored Length Stretch, Live Triangle Ray Picking & Viewport Gating

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `LoadedGlbPrimitive` CPU triangles (Task 3), `HybridItemState::base_scale: [f32; 3]` (Task 1)
- Produces:
  - `pub fn HybridRenderer::item_world_bounds(&self, item: &HybridItemState) -> ([f32; 3], [f32; 3])`
  - `pick_object` gated on `Hybrid | Meshes` & `display == Mesh` using live `item_world_bounds` broad-phase + Möller–Trumbore local-space triangle hit test across all primitives
  - `build_overlay_lines` & `project_active_tag` gated on `Hybrid | Meshes` & `display == Mesh` using `item_world_bounds`

- [ ] **Step 1: Write failing tests for front-anchored stretch, triangle picking, and mode/visibility gating**

Add to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
- `test_front_anchored_length_stretch_pins_bounds_min_z`: loads a box mesh spanning `z in [4.0, 6.0]` with `obj.z_front = None` and `depth_m = 5.0`; sets `length_factor = 1.5`; asserts `item_world_bounds` keeps `min[2] ≈ 4.0` (front face pinned, NOT median `5.0`) and extends `max[2] ≈ 7.0`.
- `test_pick_object_triangle_precision_and_mode_gating`: loads an L-shaped GLB mesh rotated `35°` with anisotropic scale; verifies:
  1. Ray aimed at the solid arm hits `Some(id)`
  2. Ray aimed at the empty concave AABB corner returns `None`
  3. Switching `view_mode` to `Street` or `Fused`, or `item.display` to `Splat` or `Off`, returns `None` and yields `project_active_tag(...) == None` and zero object AABB lines in `build_overlay_lines()`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_front_anchored_length_stretch test_pick_object_triangle_precision`
Expected: FAIL

- [ ] **Step 3: Implement front-anchored stretch, `item_world_bounds`, live Möller–Trumbore picking, gating, and hover-leave clear**

- `hybrid.rs`:
  - When `obj.z_front` is `None` in `load_scene_json`, set `item.z_front = mesh.bounds_min[2]` (front face in OpenCV) rather than median `depth_m`.
  - Implement `item_world_bounds(&self, item)` transforming all 8 corners of the local mesh AABB (`mesh.bounds_min..bounds_max` if loaded, else `item.bounds_min..bounds_max`) through `item_model_matrix(item, phase_rad)`.
  - Implement pure `ray_triangle_moller_trumbore(orig, dir, tri) -> Option<f32>`.
  - Update `pick_object` to return `None` unless `matches!(self.view_mode, HybridViewMode::Hybrid | HybridViewMode::Meshes)`; skip items where `item.display != ObjectDisplayMode::Mesh`; broad-phase against `item_world_bounds(item)`; transform ray by `item_model_matrix.inverse()` and test all triangles across all primitives in `mesh_cache`.
  - Gate `build_overlay_lines` object AABBs and `project_active_tag` on `matches!(self.view_mode, HybridViewMode::Hybrid | HybridViewMode::Meshes)` and `item.display == ObjectDisplayMode::Mesh`, using `item_world_bounds(item)`.
- `viewport_stage.rs`:
  - Clear `state.hybrid_ui.hovered_id = None` when `!resp.hovered()` (pointer leaves viewport).
  - Use `hyb.item_world_bounds(item)` when computing `focus_item` fly-to pose.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-render -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "fix(hybrid): anchor length stretch at front face, add live triangle picking and gate overlays"
```

---

### Task 5: Outliner Parity, Guarded `M`/`S`/`H` Shortcuts & Phase 2 Docs Sync

**Files:**
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/ui/right_inspector.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Modify: `desktop/crates/splat-app/src/ui/mod.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`
- Modify: `docs/kb/features/desktop-app.md`
- Modify: `docs/kb/run-history.md`

**Interfaces:**
- Consumes: `HybridRenderer::item_world_bounds` (Task 4), `HybridUiState::class_filter` (existing)
- Produces:
  - `HybridUiState::has_fused_ply: bool` (synced from `hyb.fused_ply_rel.is_some()`)
  - `pub fn apply_hybrid_display_shortcut(state: &mut AppState, mode: ObjectDisplayMode) -> Option<WorkerCommand>` (enforces `item.has_mesh` / `item.has_splat`, returns `Some(WorkerCommand::BridgePatchPropsVisibility { ... })` when `bridge_scene_ref.is_some()`)

- [ ] **Step 1: Write failing tests for guarded `M`/`S`/`H` shortcuts and `class_filter` matching**

Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
```rust
#[test]
fn test_hybrid_display_shortcut_guards_capability_and_emits_bridge_patch() {
    let mut state = make_state_with_hybrid_item("car_0", /*has_mesh*/ true, /*has_splat*/ false, Some("job_1"));
    state.hybrid_ui.selected_id = Some("car_0".into());
    // Mesh-only item ignores Splat shortcut.
    assert!(apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Splat).is_none());
    assert_eq!(state.hybrid_ui.items[0].display, ObjectDisplayMode::Mesh);
    // Hide succeeds and emits BridgePatchPropsVisibility for bridge-backed scene.
    let cmd = apply_hybrid_display_shortcut(&mut state, ObjectDisplayMode::Off);
    assert_eq!(state.hybrid_ui.items[0].display, ObjectDisplayMode::Off);
    assert!(matches!(cmd, Some(WorkerCommand::BridgePatchPropsVisibility { .. })));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml test_hybrid_display_shortcut`
Expected: FAIL

- [ ] **Step 3: Implement Outliner parity, guarded shortcuts, and Phase 2 docs sync**

- `state.rs`: add `pub has_fused_ply: bool` (default `false`) to `HybridUiState`; implement `apply_hybrid_display_shortcut` (check `item.has_mesh` for `Mesh`, `item.has_splat` for `Splat`, always allow `Off`; emit `WorkerCommand::BridgePatchPropsVisibility` with `{ scene_ref, updates: vec![(id, mode.as_str().to_string())] }` when `bridge_scene_ref` is `Some` — match existing `WorkerCommand::BridgePatchPropsVisibility` variant fields verbatim!).
- `viewport_stage.rs`: sync `state.hybrid_ui.has_fused_ply = hyb.fused_ply_rel.is_some()` in `sync_hybrid_from_state`.
- `right_inspector.rs`:
  - Disable `Fused` view-mode button when `!state.hybrid_ui.has_fused_ply`.
  - Align `Brightness` slider to `0.2..=2.5` and `Len` slider to `0.5..=2.5`.
  - Render `class_filter` chips (`All`, plus per-label counts) filtering visible outliner cards.
  - Show `item.id` subtitle and `Inst` / `Cut` badges on cards.
  - Single-click selects without flying; double-click or a dedicated `Focus` button sets `actions.fly_to_item`.
  - Add batch `Reset len` button (skipping `is_instance`) and per-item `1×` length reset button; hide `Len` slider when `item.is_instance`.
  - Add `Cut out & Inpaint Active` and `Restore Street` buttons in the Objects tab (reusing the same `WorkerCommand`s as `effects_panel.rs`).
- `ui/mod.rs`: route `Key::M`/`Key::S`/`Key::H` in Hybrid mode through `apply_hybrid_display_shortcut` and send any returned command to the worker.
- `docs/kb/features/desktop-app.md` & `docs/kb/run-history.md`: document Phase 2 changes and refresh `Verified against:`.

- [ ] **Step 4: Run full Phase 2 workspace quality gates**

Run:
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: All three exit 0 with zero warnings and all tests passing.

- [ ] **Step 5: Commit Phase 2 Task 5**

```bash
git add desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/ui/right_inspector.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-app/src/ui/mod.rs desktop/crates/splat-app/tests/mask_canvas.rs docs/kb/features/desktop-app.md docs/kb/run-history.md
git commit -m "feat(desktop): bring Hybrid Scene Outliner and M/S/H shortcuts to web parity (Phase 2)"
```
