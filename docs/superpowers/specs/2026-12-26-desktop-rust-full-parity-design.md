# Windows Rust Desktop Full Parity & Scene Architecture Overhaul

- **Date:** 2026-12-26
- **Status:** Ready for user approval (builder check resolved)
- **Scope:** 5-phase project across `desktop/` (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-bridge`, `splat-app`)

## Intent & Why

Commit `1a8733b` ported Splat Studio's Optical Darkroom UI, 3D Splat viewer, Hybrid 3D viewer, Scene Effects, Flow Brush, Camera Path MP4 export, Mask/Defocus/SAM 3, Autosaves, and optional Python/CUDA bridge (`splat-bridge`) into the native Rust desktop app (`desktop/`). Follow-up targeted fixes (`24e00ee`, `318e8c5`, `2af446f`) surfaced deeper systemic mismatches across ~60 confirmed bugs and ~20 unwired or stubbed controls compared to the Web/Python reference (`web/`, `frontend/`, `splat_studio/`).

Rather than patching symptoms one at a time, this project fixes the underlying scene architecture and delivers full functional and visual parity in 5 dependency-ordered milestones, while preserving standalone offline ONNX operation and macOS Apple Silicon compatibility.

## Goals, Non-Goals & Anti-Goals

### Goals
- Full visual and behavioral parity with the Web/Python studio across all 5 subsystems:
  1. Core 3D Splat Scene, Camera, Renderer & Import
  2. Hybrid 3D Scene, GLB Meshes, Compositing & Outliner
  3. Scene Effects, GPU Water/Mist Shaders, Flow Brush & 3D Props
  4. Video Export & Camera Path
  5. Mask Editor, Bridge-First Focus/SAM 3, Autosave, Python Bridge & UI State
- Bridge-first Focus mode whenever the optional local Python/CUDA bridge is enabled and reachable (automatic seamless fallback to local ONNX when off or unreachable).
- Single source of truth across live viewport rendering, wireframes, ray picking, and offline MP4 export.
- Clean, independently verifiable milestone commits per phase passing Rust quality gates and `docs/kb/` sync.

### Non-Goals
- Interactive 3D translate/rotate/scale gizmos, multi-item group transforms, prop duplication, or hybrid transform undo (none of these exist in the Web reference).
- Mask canvas zoom, pan, or invert-mask controls (absent in the Web reference).
- Server-side FFmpeg Ultra CRF 14 video export mode (desktop exports native H.264 MP4).
- Deleting saved scenes from disk (absent in the Web reference).
- Embedding WebView, Python, or Node.js inside the standalone desktop installer.

### Anti-Goals
- Leaving unwired, silent, or no-op UI controls exposed to the user.
- Per-frame synchronous disk I/O (e.g., retrying missing `.ply` files at 60 FPS) or multi-megabyte scene clones on the UI thread.
- Breaking `#[cfg(target_os = "macos")]` Apple Silicon code paths or pushing the Windows per-user NSIS installer above its `< 35 MB` target.

## Constraints

- **Stack:** Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation/VideoToolbox) with zero end-user prerequisites.
- **Coordinate spaces:**
  - Internal (`splat-render`, `splat-core`): **OpenCV** (`+X` right, `+Y` down, `+Z` forward).
  - External boundaries (`scene.json`, `effects.json`, `camera_path.rs`): **glTF Y-up** (`+X` right, `+Y` up, `+Z` toward viewer). Converting `cv <-> gltf` negates `Y` and `Z`.
- **Format & schema parity:** Must stay byte- and schema-compatible with `splat_studio` and `frontend/` for `SPV1`, `scene.json`, `effects.json`, `flow_map.png` (`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`), and autosave `metadata.json`.
- **Quality gates (every phase commit):**
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`
  - `AGENTS.md` Documentation Sync Policy (`docs/kb/` updates + refreshed `Verified against:` lines; `README.md` / `THIRD_PARTY_NOTICES.md` when user-facing behavior or libraries change).
- **Platform safety:** Preserve `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app`.

## Approaches Considered & Chosen

### Approach 1 — Unified Scene Core & Phased Full Parity (Chosen)
Fix the underlying scene architecture in the Rust renderer and app state so every viewport, picker, and exporter shares one source of truth, delivered across 5 clean milestones:
- **Unified Splat Compositor (Hybrid 3D):** Merge active splat layers (`street` + visible `display == Splat` objects + optional `phase_b_ply` waterfall splats) into one combined `SplatRenderer` buffer whenever visibility or street cutout changes, tagged per splat for layer/effect routing. All splats sort globally back-to-front in a single async pass (matching the Web Spark renderer), wake the UI to repaint on completion, and share scene data via `Arc<Spv1Scene>`.
- **Full GLB Scene Graph + Triangle Ray Picking:** Traverse full GLTF node hierarchies and retain per-primitive materials, textures, base color factors, and vertex colors; pass per-item model and normal matrices to both solid and wireframe shaders; drive up to 4 dynamic `effects.lights` point lights on Lit meshes; anchor vehicle length stretch to real mesh front bounds; raycast live transformed triangles (AABB broad-phase → exact triangle hit).
- **Real GPU Water Flow-Map & Atmospheric Mist:** Fix `flow_map.png` RGBA layout, upload and sample it via image-UV projection in the splat shader so ripples/advection/shimmer affect only masked water pixels across all 3 presets, and add drifting FBM mist planes.
- **Shared Render Snapshot for Viewport & MP4 Export:** Feed the exact same `HybridRenderSnapshot` (view mode, shading, wireframe, brightness, per-item visibility & length, effects, home camera) to both live rendering and offline MP4 export.
- **Clean Bridge-First Sync Layer:** Fix `autosave:<folder>` validation, per-endpoint timeouts for long GPU RPCs, `remove_props` payload, `"error"` polling, full cache re-download after remote mutations (including water/mask sidecars), and bridge-first Focus jobs.
- **Trade-off:** Larger upfront refactor in `splat-render` (re-merging splat layers takes ~10–30 ms only when toggling visibility/cutout), but delivers genuine visual parity with the Web studio and eliminates drift between live view, picking, wireframes, and video export.

### Approach 2 — Minimal-Refactor Incremental Patching (Rejected)
Keep separate per-object splat renderers sorted by coarse centroid, flatten GLB node transforms into a single-texture mesh, upgrade picking only to oriented bounding boxes (OBBs), and ad-hoc copy UI flags into the Hybrid MP4 exporter.
- **Why rejected:** Leaves overlapping splat occlusion (vehicles vs. street curbs, dual-phase waterfall splats), multi-material GLBs, curved-mesh picking, and live-vs-export drift structurally broken.

## Decisions vs. Designer Calls

### User Decisions
- **Scope & ordering:** Full parity across all 5 phases in order (1 → 2 → 3 → 4 → 5).
- **Architecture:** Approach 1 (Unified Scene Core & Phased Full Parity).
- **Focus mode + SAM 3 with bridge connected:** **Bridge-first** — whenever the optional Python/CUDA bridge is enabled and reachable, Focus mode runs directly through the bridge (`POST /api/jobs?mode=layered` → `awaiting_mask` → SAM 3 / BiRefNet rerun / Focus PNG / CUDA reconstruct on one server job, matching Web 1:1), falling back automatically to local ONNX when the bridge is off or unreachable.

### Our Calls (Please Confirm During Review)
1. **Autosave location, ownership & discovery:** Keep desktop local autosaves in `%LOCALAPPDATA%\SplatStudio\autosaves` (honoring `SPLAT_AUTOSAVE_DIR` when set and respecting `autosave_enabled`), writing ISO-8601 UTC `saved_at`, full source photo, and full framing/render metadata. When the bridge is connected, also list and open server autosaves via `GET /api/autosaves` (using `autosave:<folder>`), showing both local and server entries with a `Local` / `Server` source badge. Bridge-generated jobs stay on the server (avoiding duplicating multi-hundred-MB PLY/GLB bundles on disk). When a user opens a *local* autosave or standalone `hybrid/` folder while the bridge is connected and triggers a bridge-only RPC (`extract_props`, `auto_water`, `ai_water_flow`, `cutout_inpaint`, `auto_lights`), automatically import it into a live bridge job via `POST /api/autosaves/import` first.
2. **Hybrid splat compositing & cap:** Merge active layers (`street` + visible `display == Splat` objects + optional `phase_b_ply`) into a single combined `SplatRenderer` buffer whenever visibility or street cutout changes, tagging each splat with `layer_flags` so water/light effects route cleanly while sharing one global 65k-bucket async depth sort. Enforce a combined soft cap of `4_000_000` splats (bounded by adapter `max_buffer_size` with `<= 40 MB` split buffers), preserving `phase_b_ply` and visible `Splat` objects and uniformly stride-subsampling `street` only if exceeded (with a logged warning).
3. **Mesh Lit PBR lighting:** Convert sRGB albedo textures to linear space, compute hemisphere + 2 directional + up to 4 dynamic `effects.lights` point lights in linear space, and encode back to sRGB only when `!target_format.is_srgb()` (matching `shader.wgsl` sRGB-target awareness).
4. **Windows Media Foundation H.264 bitrate & fallback:** Cap target bitrate at **50 Mbps** (staying within inbox Windows H.264 Level 5.1/5.2 MFT limits at 4K 60 fps) and automatically fall back from hardware MFT to software MFT if the first `WriteSample` fails.
5. **Mid-session bridge failure in Focus mode:** If the bridge disconnects *after* `POST /api/jobs?mode=layered` enters `awaiting_mask`, surface an error banner and stay on the Mask Editor with the user's edited mask intact, offering Retry (or local ONNX reconstruct if `models_ready`) rather than silently discarding edits or re-running local BiRefNet.

---

## Detailed Design by Phase

### Phase 1 — Core 3D Splat Scene, Camera, Renderer & Import

1. **Async Sort Repaint & Coalescing (`splat-render/src/{sort.rs, renderer.rs, hybrid.rs}`, `splat-app/src/ui/viewport_stage.rs`)**
   - Attach a repaint wake-up callback (`egui::Context::request_repaint()`) to `AsyncSplatSorter` so completed background sorts immediately schedule a frame in both `SplatRenderer` and `HybridRenderer`. This fixes blank world-space scenes on frame 1 and permanently stale sort orders after dragging stops, pressing `R`, or clicking an axis preset.
   - Track single-flight `sort_in_flight` + `pending_pose` (matching `web/viewer.js`) instead of re-submitting identical camera poses every frame while a sort is running.

2. **Lifted-Scene Opacity & Mip-Splatting AA (`splat-core/src/spv1.rs`, `splat-render/src/renderer.rs`, `splat-core/src/autosave.rs`)**
   - Default `pack_gaussians_to_spv1` to `ewa_filter = 0.1, antialiased = false` for lifted scenes (matching `splat_studio/viewer_pack.py` and `layered/pipeline.py`). Leave third-party `.ply` / `.splat` imports preserving their source/header values (with `convert_splat_bytes_to_spv1` only setting lifted defaults when explicitly requested).
   - Match `web/viewer.js` render-time detection: add an optional `is_lifted` hint (derived from autosave/scene `mode == "layered" || (mode == "full" && sh_degree == 0 && ewa_filter <= 0.2)` when not explicitly set) so existing saved lifted scenes also disable `use_mip_comp` and cap `ewa_filter <= 0.1` without stripping mip-splatting AA from imported `SH >= 1` scenes.

3. **Zero-Copy Scene Sharing (`splat-infer`, `splat-app/src/state.rs`)**
   - Store `SceneResult.spv1` as `Arc<Spv1Scene>` and have `AppState::active_spv1()` return `Option<Arc<Spv1Scene>>` without cloning the buffer (~96 MB/frame saved on 1M-splat scenes).

4. **sRGB Render-Target Awareness (`splat-render/src/shader.wgsl`, `splat-render/src/renderer.rs`, `splat-app/src/theme.rs`)**
   - Pass a target-is-sRGB flag (or handle format conversion consistently) so `shader.wgsl` and `StudioPalette::wgpu_clear_color` avoid double-gamma washout when a `wgpu` surface selects an `*Srgb` format.

5. **Camera Math, Framing & Navigation (`splat-render/src/{camera.rs, renderer.rs}`, `splat-app/src/ui/viewport_stage.rs`)**
   - Fix `AxisPreset::Top` pitch sign to `+MAX_FREE_PITCH * 0.92` (OpenCV `+Y` down) and swap `AxisPreset::Left` / `AxisPreset::Right` to match Web `setCameraPreset`.
   - Fix `opencv_look_at_rot` roll flip above `~73.7°` (`forward.y.abs() > 0.96`) by selecting `-Vec3::Z` when `forward.y > 0.0` (and `+Vec3::Z` otherwise), avoiding the 180° inversion when looking steeply down.
   - Make `PanFree` camera-relative in both Splat and Hybrid viewports: project pointer `(dxPx, dyPx)` onto view-matrix Right and Down vectors scaled by `distance / focal`.
   - Standardize pitch drag sign to `-dy` across Framed, Free 3D, and Hybrid; scale Framed tilt sensitivity by `atan2(dx, focal)` / `atan2(dy, focal)` so telephoto scenes don't spin wildly.
   - Fix `compute_fly_to_pose` OpenCV fallback direction to `[0.34, -0.32, -0.884]` (elevated 3/4 front angle matching Web). Wrap `fly_anim` yaw delta to the shortest arc `[-PI, PI]`.
   - Unify `focal = scene.focal * fit` across Framed and Free 3D modes: `framed_to_free` converts `zoom` into `orbit_distance = dist / zoom` instead of baking zoom into `fov_deg`; `free_to_framed` preserves `zoom` instead of resetting to `1.0`.
   - Clip/letterbox the Framed 3D Splat canvas to the photo aspect ratio so outpainted tilt borders stay hidden at rest and pan/zoom anchors align to the photo frame.
   - Scale `WASD`/`QE` movement by frame `dt` (clamped sensibly) and add `WASD`/`QE` + middle-mouse pan in Hybrid mode. Add `ArrowKeys` look, `+/-` zoom, `Home` reset, and double-click fly-to/recenter in Splat mode.
   - Honor per-scene `max_tilt_deg` (up to `30°`), `focus_center`, and `orbit_distance` from scene metadata.
   - Fix Photo Compare Overlay alignment: height-fit (`h = 100%`, matching vertical FOV) in Hybrid and Free 3D; zoomed/panned photo-frame rect in Framed mode.

6. **`.splat` & `.ply` Import Parity (`splat-core/src/{spv1.rs, ply_import.rs}`, `splat-app/src/state.rs`)**
   - `.splat` import: use `1024×1024, focal = 512.0` (`sx = sy = 1.0`), preserve `z <= 0` splats, and auto-select Free 3D when `< 90%` of splats have `z > 0`.
   - `.ply` import: allow trailing `property list` elements (e.g., `element face 0`), compute vertex byte offset when elements precede `vertex`, parse ASCII `intrinsic`/`image_size`, and align framing inference to `90%` positive-Z and `5th/95th` percentile of `opacity >= 0.1` splats.
   - World-space home framing (`default_free_camera`): compute `center = median(xyz)` and `orbit_distance = max(0.5, 2.2 * percentile(dists, 90))` instead of raw min/max AABB.

7. **Interactive 3D Axis Gizmo, HUD & Telemetry (`splat-app/src/ui/{viewport_stage.rs, telemetry_bar.rs}`)**
   - Replace the flat `[F][R][T][B][L]` strip with a quaternion-rotated 3D XYZ axis triad that triggers smooth animated camera tweens on click.
   - Splat bottom HUD: add `Framed | Free 3D` toggle, `- / 100% / +` zoom controls, `Overlay %` toggle, and `Fullscreen` toggle.
   - Hybrid bottom HUD: add `Compare Overlay` slider/toggle, `Wire`, `Focus`, and `Fullscreen` toggles. True-center the HUD bar instead of using a hardcoded `-165.0` offset.
   - Hybrid telemetry readout: show focal length (`f≈XXmm`), street/active splat count, object count, and live FPS (`hybrid_ui.fps`).

---

### Phase 2 — Hybrid 3D Scene, GLB Meshes, Compositing & Outliner

1. **`scene.json` Schema & Folder Loading (`splat-render/src/hybrid_types.rs`, `splat-core/src/autosave.rs`)**
   - Parse `visible: Option<bool>` (resolving `display ?? (visible == false ? "off" : "mesh")`), anisotropic `scale: [f32; 3]` (no scalar averaging), `tint_rgb`, `sway_amp`, `sway_phase`, `pivot`, `prompt`, `cutout`, and `street_rev`.
   - Support opening a standalone `hybrid/` directory containing `scene.json` at its root directly, and include hybrid-only folders in Saved Scenes listings.

2. **Unified Splat Compositor & Negative Load Cache (`splat-render/src/hybrid.rs`)**
   - Replace per-object independent splat draw calls with a single merged `SplatRenderer` cloud composed from active layers (`street` + visible `display == Splat` objects + optional `phase_b_ply` waterfall splats). Re-merge only when layer visibility, `street_rev`, or loaded splat assets change, tagging each splat with `layer_flags` (e.g., street / object / waterfall phase B).
   - Layer FX routing (matching `hybridEngine.js`): `effects.lights` glow applies to `street`, `fused`, visible `display == Splat` objects, and `phase_b_ply`; `water` flow animation applies to `street` (phase `0.0`) and `phase_b_ply` (phase `0.5`), masked strictly by `flow_map.png` alpha (`wMask > 0.02`). Standalone `ViewTab::Scene` stays effects-free.
   - Combined splat cap: enforce a soft limit of `4_000_000` splats (bounded by adapter `max_buffer_size` via `<= 40 MB` split buffers), keeping `phase_b_ply` and active `Splat` objects intact and uniformly stride-subsampling `street` only if exceeded (with a logged warning).
   - Negative-cache failed/missing object-splat and fused-PLY loads (cleared on scene reload or `street_rev` bump) so missing files never trigger synchronous 60 FPS disk-reload stalls.

3. **Full GLB Scene Graph, PBR Lit Shading & Wireframes (`splat-render/src/{hybrid.rs, hybrid_mesh.wgsl}`)**
   - Traverse `doc.scenes()` / `node.transform().matrix()` recursively, baking world TRS transforms and supporting multi-node mesh reuse.
   - Keep per-primitive geometry and materials (no merging into a single texture): `base_color_texture`, `base_color_factor`, `COLOR_0` vertex colors, sampler wrap modes, mipmaps/anisotropy, non-indexed primitives, and proper OpenCV default normals when normals are absent.
   - Pass inverse-transpose `normal_matrix` for accurate lighting under non-uniform `length_factor` / instance scale.
   - Flip fragment normals via `@builtin(front_facing)` for double-sided (`cull_mode: None`) meshes.
   - Upgrade Lit mode to linear-space shading: hemisphere ambient + 2 directional lights + up to 4 dynamic `effects.lights` point lights, converting back to sRGB only on non-sRGB render targets.
   - Fix alpha-blended mesh depth behavior: opaque/masked primitives write depth (`discard` below alpha cutoff); blended transparent primitives draw after opaque meshes with `depth_write_enabled: false`.
   - Wireframe rendering: always upload `line_uniform_buf` whenever `wireframe == true`; draw wireframes with per-item `model` matrix (so instanced, stretched, and swaying objects align exactly); render wireframe *instead of* solid fill when wireframe mode is active (matching Web `mat.wireframe = true`); remove the `60_000` vertex truncation cap.

4. **Front-Anchored Stretch, Live Triangle Ray Picking & Gating (`splat-render/src/hybrid.rs`, `splat-app/src/ui/viewport_stage.rs`)**
   - Anchor `length_factor` stretch at the mesh's real front face (`bounds_min.z` in OpenCV) rather than median `depth_m` when `z_front` is omitted in `scene.json`, and refresh live world AABBs whenever `length_factor`, scale, or wind sway updates.
   - Upgrade `pick_object` from static AABB-only to live AABB broad-phase followed by exact Möller–Trumbore ray-triangle intersection in local space across all primitives of each visible mesh (handling instance rotation, anisotropic scale, length stretch, and wind sway).
   - Gate picking, selection/hover AABBs, and projected tags on `view_mode` (`Hybrid` or `Meshes` only) and `display == Mesh`. Clear `hovered_id` when the cursor leaves the viewport.

5. **Outliner & Keyboard Shortcut Parity (`splat-app/src/ui/{right_inspector.rs, mod.rs}`)**
   - Single-click selects an item without moving the camera; double-click or a dedicated Focus button flies to it.
   - Wire `HybridUiState::class_filter` chips (`All`, per-class counts), show `item.id` subtitle and `Inst` / `Cut` badges, add batch `Reset len` and per-item `1×` buttons, hide `Len` slider on instanced items, align slider ranges (`Len: 0.5..=2.5`, `Brightness: 0.2..=2.5`), disable `Fused` mode button when `manifest.fused_ply` is absent, and expose `Cut out & Inpaint Active` + `Restore Street` in the Objects tab.
   - Guard `M` / `S` / `H` shortcuts by `item.has_mesh` / `item.has_splat` and dispatch `WorkerCommand::BridgePatchPropsVisibility` when connected to a bridge scene.

---

### Phase 3 — Scene Effects, Water/Mist Shaders, Flow Brush & 3D Props

1. **Flow Brush Fixes & Parity (`splat-app/src/flow_brush.rs`, `splat-app/src/ui/mod.rs`)**
   - Fix `encode_png` RGBA channel packing to match the Web/Python contract: `R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`.
   - Size the canvas to the photo's aspect ratio (longest edge up to `768px`) instead of hardcoded `128×96`; load any existing `flow_map.png` on open.
   - Only update flow vector `(vx, vy)` when pointer drag delta exceeds `0.5px` (never defaulting slow drags/clicks to downward `[0, 1]`).
   - Add `Add Mask` tool, `Foam/Turbulence` tool, `Undo` / `Reset` buttons, and directional flow-arrow vector preview overlay.
   - On `Save flow_map.png`: set `effects.water.flow_map_file = Some("flow_map.png")` and `flow_source = "manual_brush"`, persist `effects.json` (and upload to bridge if connected), and close the modal.
   - Make the Flow Brush Mist slider set `mist.enabled = mist.density > 0.0`.
   - Gate the `AI Flow` button on `ai_water_flow_available` (fetched from `GET /api/scenes/{ref}/effects`).

2. **Real GPU Water Flow-Map Shader (`splat-render/src/{hybrid.rs, shader.wgsl}`)**
   - Upload `flow_map.png` as a GPU texture (1×1 transparent fallback when absent).
   - Remove the unmasked `world_pos.y > 0.0` sine wave that currently wobbles roads/cars/sidewalks.
   - Project each splat to image UV using scene `focal_px` and `image_hw`, sample `flow_map` RGBA, and restrict displacement/shimmer strictly to `wMask > 0.02`.
   - Implement all 3 water presets (`calm_lake`, `rippling_river`, `waterfall_cascade`), including dual-phase `advection_blend` using tagged `phase_b_ply` splats and `effects.water.shimmer` specular glints.
   - Add Water Preset selector UI to both `effects_panel.rs` and `flow_brush.rs`.

3. **Atmospheric Mist Shader (`splat-render/src/{hybrid.rs, hybrid_mesh.wgsl}`)**
   - Render depth-aware FBM-drifting mist planes driven by `effects.mist` (`enabled`, `density`, color/height parameters matching `waterFx.js`), properly composited over splats and meshes.

4. **Lights, Volumetric Cones, Selection Ring & Lantern Glow (`splat-render/src/{hybrid.rs, hybrid_mesh.wgsl}`, `splat-app/src/ui/{effects_panel.rs, viewport_stage.rs}`)**
   - Wire `HybridUiState::placing_light` and `place_light_kind` into a `Place Light` toggle + kind selector in `effects_panel.rs` and click-to-place handling in `render_hybrid_stage` (raycast mesh hit or `pivot_depth_m` fallback), applying `KIND_DEFAULT_PATCH`.
   - Fix kind ID `"traffic"` → `"traffic_light"`, add `"steady"` preset, and apply `KIND_DEFAULT_PATCH` when switching an emitter's kind.
   - Expose per-light `position_cv` (X/Y/Z), `amplitude` (Flicker/Pulse), `speed`, `radius_m`, and `cone_angle_rad` sliders, and align ranges: `light_boost` `0.1..=3.0`, global `ray_speed` `0.0..=4.0`, `cone_yaw_deg` `-180.0..=180.0`, `cone_pitch_deg` `-60.0..=60.0`.
   - Add normal/view-position to `FxVertex` so `fs_fx` applies Fresnel cone edge softening (`mix(0.32, 1.0, pow(ndotv, 1.15))`). Restrict crossed axial blades to headlights (`rad * 0.92, len * 0.98`) and match inner cone scale (`rad * 0.52, len * 0.92`).
   - Draw a 3D selection ring around the active light emitter in `hybrid.rs`.
   - Read `tint_rgb` on light-prop meshes (`is_light_prop_type`) and pulse unlit color / lit emissive glow synchronized with `light_boost`.

5. **Wind Sway & Extracted Prop Categories (`splat-render/src/hybrid.rs`, `splat-app/src/ui/effects_panel.rs`)**
   - Use per-item `sway_amp` / `sway_phase` (with golden-ratio staggered defaults when omitted), full 23-keyword hanging vs. grounded pivot detection checked against `prompt || label`, and dual-axis `Z` + `X` sway (resetting cleanly to `0` when wind is disabled).
   - Add **Wind targets** UI (`Auto / All / None` + per-class chips) bound to `effects.wind_object_types`.
   - Add **Extracted Categories** UI in `effects_panel.rs` with per-category enable/disable toggle, inspect-in-outliner filter jump, `Cut` badge, and category removal wired to `WorkerCommand::BridgeRemoveProps`.
   - Clamp `prop_heroes` UI to `1..=3` to match `routes.py`.

---

### Phase 4 — Video Export & Camera Path

1. **Keyframe Capture, Jump & Home Pose (`splat-app/src/ui/video_panel.rs`, `splat-app/src/worker.rs`)**
   - Make `current_camera_pose` read `framed_to_free(&state.camera, ...)` when in `CameraMode::Framed` so `+ Add View` / `Set` capture the actual tilted/zoomed/panned view instead of stale `free_camera`.
   - Switch `CameraMode::Framed -> Free3D` when clicking `Go` on a keyframe.
   - Derive `home_pose` from `AppState::home_free_camera()` across preview, `Insert Home as #1`, and `handle_export_camera_path_mp4` (fixing world-space imported `.ply`/`.splat` scenes stuck at `[0, 0, 0]`).

2. **One-Way Timing, Resolution Upscaling & Shared Render Snapshot (`splat-video/src/{camera_path.rs, orbit.rs, lib.rs}`, `splat-app/src/worker.rs`)**
   - Track `is_one_way` on `CameraMotionSampler` and sample `t = (i / (total_frames - 1)) * total_duration_s` for one-way paths so the final frame reaches `u = 1.0` and full outro fade.
   - Update `export_video_size` so selecting `1080p` / `1440p` / `4K` scales the longest edge to target (including upscaling smaller scenes, matching aspect ratio).
   - Pass a `HybridRenderSnapshot` (built from live `hybrid_ui`: `view_mode`, `shading`, `wireframe`, `brightness`, per-item `display` & `length_factor`, `effects`, flow map & mist) into `export_hybrid_mp4` so exported MP4s match the viewport exactly.

3. **Photo Crossfade, Preview Sync & Media Foundation Hardening (`splat-video/src/{lib.rs, mf_writer.rs}`, `splat-app/src/ui/{video_panel.rs, viewport_stage.rs}`)**
   - Load full-resolution source photo for `Photo → Scene Fade` (instead of `<=1400px` `preview_photo`) and use bilinear filtering in `fit_photo_overlay_rgba`. Disable the Photo Fade toggle when no photo is loaded.
   - Sync `hyb.anim_time_s` and `hybrid_ui.playing` with camera preview playback; stop preview immediately when the user drags the viewport or switches view tabs (resetting `compare_opacity`).
   - Cap `ExportVideoOptions::target_bitrate` at `50_000_000` bps (50 Mbps) and add software-MFT retry if hardware `IMFSinkWriter::WriteSample` fails on the first frame.

4. **Path Overlay, Export Source Switcher & Persistence (`splat-app/src/ui/{viewport_stage.rs, left_dock.rs, video_panel.rs}`)**
   - Render the 3D camera path spline overlay in `render_splat_stage` (matching Hybrid mode) when `Show path overlay` is enabled.
   - Expose the `Export Source` (`Hybrid 3D | 3D Splat`) switcher bound to `state.video_source_hybrid` and remove dead `ExportMp4` fallback paths.
   - Mark `fx_dirty = true` on all `camera_motion` edits (including duration slider) and persist `camera_motion` into `effects.json` (and bridge when connected).

---

### Phase 5 — Mask Editor, Bridge-First Focus/SAM 3, Autosave, Python Bridge & UI State

1. **Python Bridge Protocol & Missing Endpoints (`splat-bridge/src/lib.rs`, `splat-app/src/worker.rs`)**
   - Allow `autosave:` prefix inside `validate_segment` (still rejecting traversal, slashes, null bytes, and arbitrary colons outside the leading `autosave:` prefix) and emit `autosave:<folder>` in `AutosaveLoaded`.
   - Fix `remove_props()` JSON key from `"prompt_slug"` to `"prompt"` (and support `"ids"`).
   - Split HTTP timeouts into **quick (`30s`)** for probes/metadata and **long GPU (`600s`)** for `extract_props`, `cutout_inpaint_props`, `auto_lights`, `auto_water`, `ai_water_flow`, `predict_sam_points`, `predict_sam_text`, and large `.ply` downloads.
   - Add missing endpoints matching `splat_studio/server.py` and `routes.py`:
     - `POST /api/jobs/{id}/reconstruct` (JSON & multipart)
     - `DELETE /api/jobs/{id}`
     - `GET /api/jobs/{id}/mask`
     - `POST /api/jobs/{id}/refine-birefnet` & `POST /api/jobs/{id}/focus-image` (returning raw `image/png` bytes, fixing `post_mask_multipart`)
     - `GET /api/autosaves/{folder}`, `POST /api/autosaves/import`, `POST /api/scenes/import`
   - Parse `ai_water_flow_available` from `GET /api/scenes/{ref}/effects` (wrapping `EffectsEnvelope { effects, ai_water_flow_available }`).
   - Add `mask_url`, `mask_meta`, and `detail` to `BridgeJob`.
   - Fix Full Scene job polling to terminate on `phase == "error" || phase == "failed"`, call `DELETE /api/jobs/{id}` on cancel, propagate download errors instead of `.ok()` swallowing, call `apply_camera_metadata` on downloaded `.spv1`, and update `state.sources`, `stage_timings`, and autosaves on finish.
   - Upgrade `download_hybrid_bundle()` to also fetch `effects.water.{flow_map_file, mask_file, phase_b_ply}` and `prop_masks/*.png`. After `BridgeExtractProps`, `BridgeRemoveProps`, `BridgeCutoutInpaint`, `BridgeRestoreStreet`, `BridgeAutoWater`, or `BridgeAiWaterFlow`, re-download mutated remote files (and apply returned `"effects"` JSON from `extract_props`) **before** emitting `BridgeHybridReloadNeeded`. Set `state.busy_task` during bridge effects/prop RPCs so duplicate requests are blocked with clear progress feedback.

2. **Bridge-First Focus Mode & SAM 3 Parity (`splat-app/src/{state.rs, worker.rs, mask_canvas.rs, ui/{left_dock.rs, right_inspector.rs, viewport_stage.rs}}`)**
   - When the bridge is enabled and reachable (`bridge_ready`), Focus and Full Scene bypass the local `models_ready` / `StageView::ModelSetup` gate so bridge-only users never have to download local ONNX models. Focus mode creates a `POST /api/jobs?mode=layered` job, polls until `awaiting_mask`, fetches the initial mask, and binds `bridge_job_id` strictly to that active photo session (routing SAM 3, BiRefNet rerun, Focus PNG, and CUDA reconstruct through the same job). When bridge is off or unreachable, fall back automatically to local ONNX (`SegmentPhoto` / `ReconstructLayered`, gated on `models_ready`).
   - If the bridge fails mid-session after `awaiting_mask`, display an error banner and stay on the Mask Editor with the edited mask preserved, offering Retry (or local ONNX reconstruct if `models_ready`).
   - Always clear `bridge_job_id` when opening/switching photos so SAM 3 never targets a stale prior job.
   - Brush single-click dab: handle `clicked_by(PointerButton::Primary)` in addition to drag events in `render_mask_stage`.
   - Defocus live preview: perform a single normalized background blur pass at preview resolution, bilinearly upsample the blurred background, and composite **once** behind full-res foreground (fixing double-composite halos and stair-stepping).
   - SAM 3 refinement parity:
     - Right-click adds Trim pin (`label = 0`), left-click on existing pin removes it, render `+` / `−` pin glyphs.
     - `Undo Pin` re-queries `BridgeSamPoints` with remaining pins.
     - Wire `selected_instance_ids` for multi-instance unioning, auto-preview on text search, `#1`-based labels, and `All` / `None` toggle chips.
     - Combine `working_alpha` + `sam_preview_alpha` **before** running `apply_edge_preview`.
     - Clear SAM pins, preview, and instances cleanly (and reset `edge_grow = 0, edge_feather = 1, defocus_strength = 0.5` + call `update_no_subject_from_editor()`) on `reset()`, `apply_sam_preview()`, and `BiRefNetRefineFinished`.

3. **Autosaves & Saved Scenes (`splat-core/src/autosave.rs`, `splat-app/src/{worker.rs, state.rs, ui/left_dock.rs}`)**
   - Respect `state.autosave_enabled` before saving; honor `SPLAT_AUTOSAVE_DIR` env override over `%LOCALAPPDATA%\SplatStudio\autosaves`.
   - Save real `source_filename` and `source_path` in Focus (layered) autosaves instead of hardcoded `"focus_scene"` / `None`.
   - Write ISO-8601 UTC `saved_at` timestamps so Python and Rust autosaves sort chronologically together.
   - Persist `focus_center`, `orbit_distance`, `default_camera_mode`, `max_tilt_deg`, `ewa_filter`, and `antialiased` in `AutosaveSceneMeta`, and clear `default_free_camera` inside `apply_camera_metadata` when explicit camera intrinsics are supplied.
   - Discover hybrid-only local folders and (when bridge is connected) merge/open server autosaves via `list_server_autosaves()` / `GET /api/autosaves/{folder}`, displaying a `Local` / `Server` source badge on each entry. Bridge-generated jobs remain server-owned (no automatic duplicate multi-hundred-MB local copy). Triggering a bridge-only RPC on a *local* autosave or standalone `hybrid/` folder while connected automatically imports it via `POST /api/autosaves/import` first.

4. **UI State Hygiene, Shortcuts & Controls (`splat-app/src/{state.rs, ui/{mod.rs, left_dock.rs, telemetry_bar.rs}}`)**
   - Centralize `AppState::reset_scene_state()` and invoke it consistently across `select_photo`, `SceneFinished`, `SceneImported`, `AutosaveLoaded`, `BridgeJobFinished`, and `remove_source` (selecting next source or clearing viewport when active source is removed). Always update `self.camera_mode` to match the loaded scene.
   - Fix `has_photo` / `ViewTab::Photo` so imported `.ply`/`.splat` scenes disable the `Photo` tab.
   - Expose Full Scene `Object Preset` (`Vehicles | Street | All`) bound to `state.full_object_preset` in `left_dock.rs`. Make `Switch to Full Scene` from Mask Editor respect the connected Python bridge.
   - Guard single-key shortcuts (`1–4`, `[`, `]`, `R`, `C`, `W`, `F`, `M`, `S`, `H`) against `ctrl || command || alt`; scope `Ctrl+Z` to `ViewTab::Mask`; make `Escape` clear active SAM preview.
   - Guard drag-and-drop against `busy_task.is_some()` and detect dropped autosave/`hybrid/` directories.
   - Include active running stage elapsed time in `TelemetryBar` total, and add Python Bridge Full Scene stage definitions (`objects`, `geometry`, `warm_fit`, `refine`, `preview`) to `AppState::stage_definitions`.

---

## What's Left to the Builder

- Exact internal Rust struct/module decomposition (e.g., splitting helpers inside `hybrid.rs` or `worker.rs` to stay clean and readable).
- WGSL helper factoring for water advection, shimmer, mist FBM, and linear-space PBR + dynamic point lights.
- Exact test fixture construction and mock HTTP server setup for `splat-bridge` and headless `wgpu` pixel verification.
- Step-by-step commit breakdown within each phase (one phase = one or more small passing commits).

## Verification Criteria

- **Workspace gates (every phase):**
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`
  - Docs sync updated in `docs/kb/` (`run-history.md`, `features/desktop-app.md`, `decisions.md`, `tools.md` as applicable).
- **Targeted automated tests per phase:**
  - *Phase 1:* Unit tests for `AxisPreset::Top/Left/Right`, `opencv_look_at_rot` steep pitch, camera-relative `PanFree`, `framed_to_free` / `free_to_framed` zoom preservation, shortest-arc yaw wrap, `.splat`/`.ply` import (negative Z, trailing `list`, framing percentiles), median/90th-percentile world framing, lifted `antialiased == false`, zero-copy `Arc<Spv1Scene>`, and async-sort repaint callback firing.
  - *Phase 2:* Tests for `scene.json` `visible`/`scale: [f32; 3]`/`tint_rgb`/`sway_*`, standalone `hybrid/` folder open, multi-node/multi-primitive GLB loading, negative load cache (no repeated I/O on missing file), front-anchored length stretch + bounds refresh, live transformed triangle ray picking, wireframe model matrix alignment (headless `wgpu` pixel check), and unified splat compositor depth ordering (headless `wgpu` pixel check).
  - *Phase 3:* `flow_map.png` RGBA channel round-trip test, `> 0.5px` drag vector test, headless `wgpu` water mask isolation test (non-water pixels unchanged when water active), mist render delta test, Fresnel cone & headlight-only blade test, `traffic_light`/`steady`/`KIND_DEFAULT_PATCH` tests, and per-item wind pivot/stagger/target filtering tests.
  - *Phase 4:* Framed-mode keyframe capture/jump tests, `is_one_way` final timestamp `t == total_duration_s` test, resolution upscaling test, `HybridRenderSnapshot` MP4 parity test, bilinear full-res photo overlay test, and 50 Mbps bitrate cap test.
  - *Phase 5:* Mock-HTTP `splat-bridge` tests covering `autosave:<folder>` validation, `remove_props` payload, `"error"` polling exit, long-timeout routing, raw-PNG `refine-birefnet`/`focus-image`, `ai_water_flow_available` envelope parsing, bundle sidecar download, bridge-first Focus flow + offline fallback; Mask Editor tests for single-click dab, single-pass Defocus preview, SAM 3 `Undo Pin`, multi-instance union, and clean reset; ISO-8601 autosave sorting + `reset_scene_state` leak checks.
- **Final packaging check:** Windows release build and NSIS installer (`desktop/installer/build_installer.ps1`) stays `< 35 MB` with zero regressions.
