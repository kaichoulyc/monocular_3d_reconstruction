# Windows Rust Desktop Full Parity — Phase 4 (Video Export & Camera Path) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix one-way path final timestamps, target resolution upscaling, bilinear full-res photo crossfades, 50 Mbps Media Foundation H.264 bitrate cap + software fallback, live-vs-export `HybridRenderSnapshot` parity, Framed-mode keyframe capture/jump, world-space home pose, preview sync/cancel, 3D Splat path spline overlay, and the `Export Source` switcher in `desktop/`.

**Architecture:** Feed a single `HybridRenderSnapshot` from live `AppState`/`HybridUiState` into offline `export_hybrid_mp4` so exported MP4s match the screen exactly, compute camera-path frame timestamps evenly across `[0, total_duration_s]` for one-way paths, load full-resolution source photos with bilinear filtering for `Photo → Scene Fade`, harden Windows Media Foundation with a 50 Mbps cap and frame-0 software retry, unify Framed/Free 3D keyframe capture/jump/home-pose helpers, and render the C2 path spline overlay in Splat mode too.

**Tech Stack:** Rust (`eframe`/`egui`, `wgpu`, `splat-video`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation), Cargo workspace (`desktop/Cargo.toml`).

**Spec:** `docs/superpowers/specs/2026-12-26-desktop-rust-full-parity-design.md` (Phase 4; Phase 5 follows after Phase 4 lands).

## Global Constraints

- Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation `IMFSinkWriter`, macOS AVFoundation/VideoToolbox) with zero end-user prerequisites.
- Internal coordinates (`splat-render`, `splat-core`) are **OpenCV** (`+X` right, `+Y` down, `+Z` forward); external boundaries (`scene.json`, `effects.json`, `camera_path.rs`) are **glTF Y-up** (`+X` right, `+Y` up, `+Z` toward viewer; `cv <-> gltf` negates `Y` and `Z`).
- Stay byte- and schema-compatible with `splat_studio` and `frontend/` for `SPV1`, `scene.json`, and `effects.json` (`camera_motion`).
- Preserve `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app`.
- Every phase commit must pass `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`, and `AGENTS.md` `docs/kb/` sync.

## Review Focus

1. **One-Way path with `end_hold_s = 0` & Outro fade enabled:** Final frame timestamp must hit `total_duration_s` (`u == 1.0`, outro opacity `== 1.0`) rather than stopping at `(N-1)/fps` (pinned in Task 1).
2. **Upscaling `1280×720` to `4K` at `60 FPS`:** `resolve_export_dimensions(1280, 720, 3840)` returns `(3840, 2160)` and `target_bitrate(3840, 2160)` caps at `50_000_000` bps (pinned in Task 1).
3. **Hybrid MP4 export with live viewer overrides:** `HybridRenderSnapshot` transfers `view_mode`, `shading`, `wireframe`, `brightness`, per-item `display`/`length_factor`, and `effects` cleanly onto the export `HybridRenderer` (pinned in Task 2).
4. **Keyframe capture/jump in Framed mode & imported world-space `.ply` home pose:** Capture reads `framed_to_free` pose, `Go` switches `Framed -> Free3D`, and `home_camera_pose_cv` uses `free_orbit_camera_pose(&home_free_camera())` (pinned in Task 3).
5. **Dragging the viewport or switching tabs during active `Preview Motion` with Photo Fade:** Stops preview immediately and resets `compare_opacity` (pinned in Task 3).

## File Structure

- `desktop/crates/splat-video/src/{camera_path.rs, orbit.rs, lib.rs, mf_writer.rs}`: `is_one_way`, `sample_frame_time_sec`, `resolve_export_dimensions`, 50 Mbps bitrate cap, bilinear `fit_photo_overlay_rgba`, Windows MF frame-0 software fallback.
- `desktop/crates/splat-render/src/{hybrid.rs, lib.rs}`: `HybridRenderSnapshot` & `HybridRenderer::apply_render_snapshot`.
- `desktop/crates/splat-app/src/{state.rs, worker.rs}`: `AppState::camera_preview_time_s`, `stop_camera_preview`, `effects_dirty`, updated `ExportHybridMp4`/`ExportCameraPathMp4` payloads with `snapshot`, `home_pose`, `photo_path` (full-res loader in `worker.rs`).
- `desktop/crates/splat-app/src/ui/{video_panel.rs, viewport_stage.rs, left_dock.rs}`: `current_camera_pose_for_view`, `home_camera_pose_cv`, `Go` switching `Framed -> Free3D`, Photo Fade disabled when no photo, preview sync/cancel, `project_splat_path_overlay` in Splat view, `Export Source` (`Hybrid 3D | 3D Splat`) switcher, dead `ExportMp4` removal, `camera_motion` `fx_dirty` persistence.
- `desktop/crates/splat-video/tests/orbit_and_encode.rs`, `desktop/crates/splat-render/tests/camera_and_offscreen.rs`, `desktop/crates/splat-app/tests/mask_canvas.rs`: regression & unit tests.
- `docs/kb/features/desktop-app.md`, `docs/kb/run-history.md`: Phase 4 documentation sync.

---

### Task 1: One-Way Final Timestamp, Resolution Upscaling, Bilinear Photo Crossfade & 50 Mbps MF H.264 Hardening

**Files:**
- Modify: `desktop/crates/splat-video/src/camera_path.rs`
- Modify: `desktop/crates/splat-video/src/orbit.rs`
- Modify: `desktop/crates/splat-video/src/lib.rs`
- Modify: `desktop/crates/splat-video/src/mf_writer.rs`
- Test: `desktop/crates/splat-video/tests/orbit_and_encode.rs`

**Interfaces:**
- Consumes: `CameraMotionSampler`, `ExportVideoOptions`, `PlatformH264Writer`, `fit_photo_overlay_rgba`
- Produces:
  - `CameraMotionSampler::is_one_way(&self) -> bool`
  - `CameraMotionSampler::sample_frame_time_sec(&self, frame_idx: u32, total_frames: u32, fps: u32) -> f32`
  - `pub fn resolve_export_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32)` (re-exported in `splat-video/src/lib.rs`)
  - `pub const MAX_H264_BITRATE_BPS: u32 = 50_000_000;`

- [ ] **Step 1: Write failing tests for one-way timestamp, resolution upscaling, bilinear photo resize, and 50 Mbps bitrate cap**

Add to `desktop/crates/splat-video/tests/orbit_and_encode.rs`:
- `test_one_way_sampler_reaches_exact_end_and_outro_opacity`: builds a `one_way` `CameraMotionSampler` with `end_hold_s = 0.0`, `overlay_transition = { enabled: true, outro_enabled: true, outro_s: 1.0 }`; asserts `is_one_way() == true`, `sample_frame_time_sec(total_frames - 1, total_frames, 30) == total_duration_s`, and `overlay_opacity_at_time(t_last) > 0.999`.
- `test_resolve_export_dimensions_upscales_and_downscales_even`: asserts `(1280, 720, 3840) -> (3840, 2160)`, `(1280, 720, 2560) -> (2560, 1440)`, `(4000, 3000, 1920) -> (1920, 1440)`, and both outputs even `>= 2`.
- `test_fit_photo_overlay_bilinear_interpolates_smoothly`: builds a 2×2 black/white step photo and resizes to 4×4; asserts interior sample pixels take smooth intermediate values (strictly between `0` and `255`), not binary `0`/`255` nearest-neighbor blocks.
- `test_target_bitrate_capped_at_50_mbps_at_4k_60fps`: asserts `ExportVideoOptions { fps: 60, ..Default::default() }.target_bitrate(3840, 2160) == 50_000_000`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml test_one_way_sampler test_resolve_export_dimensions test_fit_photo_overlay_bilinear test_target_bitrate_capped`
Expected: FAIL

- [ ] **Step 3: Implement Task 1 changes**

- `camera_path.rs`: add `pub fn is_one_way(&self) -> bool` (`self.effective_mode == PathLoopMode::OneWay`) and `pub fn sample_frame_time_sec(&self, frame_idx: u32, total_frames: u32, fps: u32) -> f32` (returns `(frame_idx as f32 / (total_frames.saturating_sub(1).max(1)) as f32) * self.timeline.total_duration_s` when `is_one_way()`, else `frame_idx as f32 / fps.max(1) as f32`).
- `orbit.rs`: add `pub fn resolve_export_dimensions(width: u32, height: u32, max_edge: u32) -> (u32, u32)` scaling `safe_max / longest` unconditionally (upscaling smaller scenes, downscaling larger scenes, even dimensions `>= 2`). Keep `export_video_size` intact for `export_loop_mp4`.
- `lib.rs`: re-export `resolve_export_dimensions` and `MAX_H264_BITRATE_BPS = 50_000_000`; cap `ExportVideoOptions::target_bitrate` via `.min(MAX_H264_BITRATE_BPS)`; switch `export_camera_path_mp4` and `export_hybrid_mp4` to `resolve_export_dimensions` and `sampler.sample_frame_time_sec(...)`; upgrade `fit_photo_overlay_rgba` to bilinear interpolation over `photo.data` (using `x = (dx + 0.5) / scale - 0.5`, clamping to `[0, sw-1]`/`[0, sh-1]` for in-bounds pixels and transparent `a = 0` outside horizontal cover-fit bounds).
- `mf_writer.rs` (`#[cfg(target_os = "windows")]`): store `hw_enabled: bool`, `tmp_path: PathBuf`, `cfg: VideoConfig`; on `self.frame_index == 0 && self.hw_enabled`, if `writer.WriteSample(...)` fails, drop `self.writer`, remove partial `tmp_path`, reopen with `enable_hw = false` (software MFT), set `self.hw_enabled = false`, and retry writing frame 0 once. Preserve macOS AVFoundation guards cleanly.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-video --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-video --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-video/src/camera_path.rs desktop/crates/splat-video/src/orbit.rs desktop/crates/splat-video/src/lib.rs desktop/crates/splat-video/src/mf_writer.rs desktop/crates/splat-video/tests/orbit_and_encode.rs
git commit -m "fix(video): hit one-way final timestamp, upscale target resolutions, bilinear photo fade and 50Mbps MF fallback"
```

---

### Task 2: Shared `HybridRenderSnapshot` for Live-vs-Export Parity & Full-Res Photo Loading

**Files:**
- Modify: `desktop/crates/splat-render/src/hybrid.rs`
- Modify: `desktop/crates/splat-render/src/lib.rs`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/worker.rs`
- Modify: `desktop/crates/splat-app/src/ui/video_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/left_dock.rs`
- Test: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `HybridRenderer`, `HybridViewMode`, `HybridShading`, `ObjectDisplayMode`, `SceneEffects`, `CameraPose`
- Produces:
  - `pub struct HybridRenderSnapshot` (re-exported from `splat-render`)
  - `pub fn HybridRenderer::apply_render_snapshot(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, snapshot: &HybridRenderSnapshot)`
  - Updated `WorkerCommand::ExportHybridMp4` & `WorkerCommand::ExportCameraPathMp4` payloads carrying `home_pose: CameraPose`, `photo_path: Option<PathBuf>`, and (for Hybrid) `snapshot: HybridRenderSnapshot`

- [ ] **Step 1: Write failing test for `HybridRenderSnapshot` fidelity**

Add `test_hybrid_apply_render_snapshot_preserves_display_mode_shading_wireframe_and_length` to `desktop/crates/splat-render/tests/camera_and_offscreen.rs`:
- Loads a Hybrid scene, builds a `HybridRenderSnapshot` setting `view_mode = HybridViewMode::Meshes`, `shading = HybridShading::Lit`, `wireframe = true`, `brightness = 1.6`, `accent_rgb = [0.2, 0.8, 0.9]`, and `item_overrides` toggling an object to `ObjectDisplayMode::Off` and `length_factor = 1.8`.
- Calls `apply_render_snapshot(device, queue, &snapshot)` and asserts all fields and item overrides match exactly (and `render_offscreen_rgba` matches a renderer configured directly with those flags).

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml test_hybrid_apply_render_snapshot`
Expected: FAIL

- [ ] **Step 3: Implement `HybridRenderSnapshot`, wire export commands, and load full-res photo in `worker.rs`**

- `hybrid.rs` + `lib.rs`: define `#[derive(Debug, Clone)] pub struct HybridRenderSnapshot` (`view_mode`, `shading`, `wireframe`, `brightness`, `accent_rgb`, `clear_color`, `effects: SceneEffects`, `item_overrides: HashMap<String, (ObjectDisplayMode, f32)>`). Implement `apply_render_snapshot`: set all renderer flags, apply `item_overrides`, preload `Splat`-mode object splats, preload `fused_splats` if `view_mode == Fused`, and clear `loaded_flow_key`/`failed_flow_key` so flow map reloads cleanly on export. Re-export `HybridRenderSnapshot` from `splat-render/src/lib.rs`.
- `state.rs`: add helper `pub fn hybrid_render_snapshot(&self) -> HybridRenderSnapshot` built from `self.hybrid_ui` + theme clear color. Update `WorkerCommand::ExportHybridMp4` to take `snapshot: HybridRenderSnapshot, home_pose: CameraPose, photo_path: Option<PathBuf>, out_path: PathBuf, opts: ExportVideoOptions` and `WorkerCommand::ExportCameraPathMp4` to take `spv1: Arc<Spv1Scene>, home_pose: CameraPose, photo_path: Option<PathBuf>, out_path: PathBuf, opts: ExportVideoOptions`.
- `worker.rs`: inspect `splat_core::load_image` (or exact image loader function in `splat-core/src/image_io.rs`) and write a small helper `load_full_res_overlay_photo(photo_path: Option<&Path>, fallback: Option<RgbImage>, enabled: bool) -> Option<RgbImage>`. In `handle_export_hybrid_mp4`, call `hybrid.apply_render_snapshot(device, queue, &snapshot)` (passing `home_pose` to `export_hybrid_mp4`); in `handle_export_camera_path_mp4`, pass `home_pose` to `export_camera_path_mp4`.
- `video_panel.rs` + `left_dock.rs`: pass `snapshot`, `home_pose`, and `photo_path` (avoiding eager cloning of `preview_photo` when full-res `photo_path` exists; keep fallback when `active_photo_path` is None).

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-render -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-render/src/hybrid.rs desktop/crates/splat-render/src/lib.rs desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/worker.rs desktop/crates/splat-app/src/ui/video_panel.rs desktop/crates/splat-app/src/ui/left_dock.rs desktop/crates/splat-render/tests/camera_and_offscreen.rs
git commit -m "feat(video): apply live HybridRenderSnapshot and full-res photo overlay in MP4 export"
```

---

### Task 3: Framed-Mode Keyframe Capture/Jump, World-Space Home Pose, Preview Sync & Stop-on-Drag/Tab-Switch

**Files:**
- Modify: `desktop/crates/splat-app/src/state.rs`
- Modify: `desktop/crates/splat-app/src/ui/video_panel.rs`
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `framed_to_free`, `free_orbit_camera_pose`, `AppState::home_free_camera`
- Produces:
  - `AppState::camera_preview_time_s: Option<f32>`
  - `AppState::stop_camera_preview(&mut self, restore_home: bool)`
  - `pub fn current_camera_pose_for_view(state: &AppState, is_hybrid: bool) -> CameraPose`
  - `pub fn home_camera_pose_cv(state: &AppState) -> CameraPose`

- [ ] **Step 1: Write failing tests for Framed keyframe capture/jump, world-space home pose, and preview cancel on tab switch**

Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
- `test_video_keyframe_capture_and_jump_in_framed_and_world_space_modes`:
  - Sets `camera_mode = CameraMode::Framed`, tilts `state.camera.yaw = 0.1`, zooms `2.0`, leaving `state.free_camera` untouched; asserts `current_camera_pose_for_view(&state, false)` reflects the tilted/zoomed pose (NOT stale `free_camera`).
  - Loads a world-space `default_free_camera = true` scene centered at `[10.0, 2.0, -5.0]`; asserts `home_camera_pose_cv(&state)` has `position != [0.0, 0.0, 0.0]` and `target` near `[10.0, 2.0, -5.0]`.
- `test_stop_camera_preview_on_tab_switch_resets_compare_opacity`:
  - Starts preview (`camera_preview_active = true`, `camera_preview_time_s = Some(1.5)`, `compare_opacity = 0.8` with `overlay_transition.enabled = true`), switches `ViewTab::Hybrid -> ViewTab::Scene`; asserts `!camera_preview_active`, `camera_preview_time_s.is_none()`, and `compare_opacity == 0.0`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml test_video_keyframe_capture test_stop_camera_preview`
Expected: FAIL

- [ ] **Step 3: Implement Task 3 changes**

- `state.rs`:
  - Add `pub camera_preview_time_s: Option<f32>` (default `None`) and `pub effects_dirty: bool` (default `false`) on `AppState` / `HybridUiState`.
  - Add `pub fn stop_camera_preview(&mut self, restore_home: bool)` clearing `camera_preview_active`, `camera_preview_started_at`, `camera_preview_time_s`, optionally restoring `free_camera = self.home_free_camera()`, and clearing `compare_opacity = 0.0` when `overlay_transition.enabled`.
  - Call `self.stop_camera_preview(true)` inside `switch_view_tab` when changing tabs.
- `video_panel.rs`:
  - Implement `pub fn current_camera_pose_for_view(state, is_hybrid)` (converting `state.camera` via `framed_to_free` when `!is_hybrid && state.camera_mode == CameraMode::Framed`).
  - Implement `pub fn home_camera_pose_cv(state)` via `free_orbit_camera_pose(&state.home_free_camera())` (used for preview, `Insert Home as #1`, and MP4 exports!).
  - On `Go` click: when `!is_hybrid`, switch `state.camera_mode = CameraMode::Free3D`.
  - Disable `Photo → Scene Fade` checkbox when `state.preview_photo.is_none() && state.active_photo_path.is_none()` (with tooltip `"Load a source photo to enable fade"`).
  - On preview start: if `is_hybrid`, set `state.hybrid_ui.playing = true`; update `state.camera_preview_time_s = Some(t)` every preview frame.
  - Mark `fx_dirty = true` when the `Motion` duration slider changes, set `state.hybrid_ui.effects_dirty = true` whenever `fx_dirty`, and persist `effects.json` locally on discrete camera-motion mutations (`+ Add View`, `Set`, delete, swap, `Clear`, `Insert Home as #1`, mode/preset/loop/toggle changes) when `local_scene_dir` exists.
- `viewport_stage.rs`:
  - Sync `hyb.anim_time_s = t` when `state.camera_preview_active` and `let Some(t) = state.camera_preview_time_s`.
  - Call `state.stop_camera_preview(false)` on pointer drag start, scroll zoom, arrow/zoom keys, or `WASD`/`QE` input in Splat and Hybrid stages.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test -p splat-app --manifest-path desktop/Cargo.toml`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/ui/video_panel.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-app/tests/mask_canvas.rs
git commit -m "fix(video): fix Framed keyframe capture/jump, world-space home pose and preview sync/cancel"
```

---

### Task 4: 3D Splat Path Overlay, Export Source Switcher & Phase 4 Docs Sync

**Files:**
- Modify: `desktop/crates/splat-app/src/ui/viewport_stage.rs`
- Modify: `desktop/crates/splat-app/src/ui/left_dock.rs`
- Modify: `desktop/crates/splat-app/src/ui/video_panel.rs`
- Modify: `desktop/crates/splat-app/src/state.rs`
- Test: `desktop/crates/splat-app/tests/mask_canvas.rs`
- Modify: `docs/kb/features/desktop-app.md`
- Modify: `docs/kb/run-history.md`

**Interfaces:**
- Consumes: `sample_camera_path_points` (`splat-video`), `current_camera_pose_for_view` & `home_camera_pose_cv` (Task 3), `HybridRenderSnapshot` (Task 2)
- Produces:
  - `pub fn project_splat_path_overlay(points_cv: &[[f32; 3]], cam_rot: [[f32; 3]; 3], cam_pos: [f32; 3], focal_px: f32, draw_rect: egui::Rect) -> Vec<egui::Pos2>`
  - `pub fn resolve_export_uses_hybrid(state: &AppState) -> bool`

- [ ] **Step 1: Write failing tests for `project_splat_path_overlay` and `resolve_export_uses_hybrid`**

Add to `desktop/crates/splat-app/tests/mask_canvas.rs`:
- `test_project_splat_path_overlay_projects_in_front_and_culls_behind`: projects a front point `[0, 0, 5]` to `draw_rect.center()`, a right point `[2, 0, 5]` to `x > center.x`, and skips behind-camera `[0, 0, -1]`.
- `test_resolve_export_uses_hybrid_respects_switcher_when_both_available`: verifies toggling `video_source_hybrid` switches between Hybrid and Splat when both exist, and safely falls back when only one exists.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml test_project_splat_path_overlay test_resolve_export_uses_hybrid`
Expected: FAIL

- [ ] **Step 3: Implement Splat path overlay, Export Source switcher, dead `ExportMp4` cleanup, and Phase 4 docs sync**

- `viewport_stage.rs`: implement `project_splat_path_overlay` and render the C2 path polyline + numbered keyframe dots inside `render_splat_stage` (clipped to `draw_rect`) when `state.show_path_overlay && state.hybrid_ui.effects.camera_motion.mode == "custom_path" && state.hybrid_ui.effects.camera_motion.keyframes.len() >= 2`.
- `state.rs` + `left_dock.rs` + `video_panel.rs`:
  - Add `pub fn resolve_export_uses_hybrid(state: &AppState) -> bool`.
  - Render an `Export Source` (`Hybrid 3D | 3D Splat`) segmented toggle bound to `state.video_source_hybrid` whenever both `state.has_hybrid()` and `state.active_spv1().is_some()`.
  - Remove the dead `WorkerCommand::ExportMp4` fallback branch from `left_dock.rs`; route `Export MP4` cleanly through `ExportHybridMp4` (with `snapshot`, `home_camera_pose_cv`, `photo_path`) or `ExportCameraPathMp4` (with `spv1`, `home_camera_pose_cv`, `photo_path`).
- `docs/kb/features/desktop-app.md` & `docs/kb/run-history.md`: document Phase 4 changes and refresh `Verified against:`.

- [ ] **Step 4: Run full Phase 4 workspace quality gates**

Run:
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --all --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: All three exit 0 with zero warnings and all tests passing.

- [ ] **Step 5: Commit Phase 4 Task 4**

```bash
git add desktop/crates/splat-app/src/state.rs desktop/crates/splat-app/src/ui/viewport_stage.rs desktop/crates/splat-app/src/ui/left_dock.rs desktop/crates/splat-app/src/ui/video_panel.rs desktop/crates/splat-app/tests/mask_canvas.rs docs/kb/features/desktop-app.md docs/kb/run-history.md
git commit -m "feat(video): add 3D Splat path overlay, Export Source switcher and Phase 4 docs"
```
