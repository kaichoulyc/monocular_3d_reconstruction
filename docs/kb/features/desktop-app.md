# Native Rust Desktop App (`desktop/`)

Verified against: `54443f8`

## Purpose

The native Rust desktop app is Splat Studio's **single unified UI**, providing the full **Optical Darkroom** studio (`eframe`/`egui` + `wgpu`) backed by the auto-started headless **Python/CUDA `splat_studio` server** (`http://127.0.0.1:8765`). Standalone ONNX inference (`splat-infer`), model downloading (`splat-models`, `ModelSetup`), and NSIS/`.dmg` consumer installers have been retired so all reconstruction runs through the single Python/CUDA pipeline while rendering, sorting, Hybrid 3D review, Flow Brush editing, and H.264 MP4 encoding run natively in Rust.

## Workspace Architecture (`desktop/Cargo.toml`, 5 Crates)

| Crate | Responsibility |
| --- | --- |
| `splat-core` | Pure-Rust EXIF-aware image loader (`JPEG`, `PNG`, `WebP`, `BMP`, `GIF`, `TIFF`, `ICO`, `TGA`, `QOI`, `PNM` cross-platform + macOS `ImageIO`/`CoreGraphics` ARC bridge `macos_image.m` for `HEIC`, `HEIF`, `AVIF`, `JP2`, and CMYK/unusual `JPEG`), shared `validate_image_header`, `config.rs` (`UserConfig` without ONNX fields: `theme`, `accent`, `left_dock_open`, `right_inspector_open`, `autosave_enabled`, `python_bridge_enabled`, `python_bridge_auto_start`, `python_bridge_url`, `python_bridge_dir`), `math.rs` (`percentile_f64`, `quat_from_rot_f64`, `rot_from_quat_f64`, `svd_3x3`), mask post-processing (`mask.rs`, `MAX_EDGE_FEATHER = 30`), halo-free Background Defocus (`defocus.rs`, single-pass normalized convolution with bilinear upsampled preview + Focus PNG export), `SPV1` binary format (`spv1.rs`, up to `2.5M` splats, smallest-3 quats, FP16 log-scales, SH0–3, lifted-scene AA override rule, outlier-resistant `world_framing`, optional `focus_center`/`orbit_distance`/`max_tilt_deg` metadata, `MAX_COMPOSED_SPLATS`, `merge_spv1_layers`), `.ply`/`.splat`/`.spv1` importer (`ply_import.rs`), and disk-compatible autosave browser (`autosave.rs`, ISO-8601 timestamps, `saved_at_sort_key`, `SPLAT_AUTOSAVE_DIR` support, Focus metadata persistence, standalone `hybrid/scene.json` discovery). |
| `splat-render` | SuperSplat-parity `wgpu 30.0.2` renderer (`shader.wgsl`, `renderer.rs`, operating directly on `Spv1Scene`): split `SPV1` storage buffers (`<= 40 MB` each), optional `layer_flags_buf` at `@group(0) @binding(7)`, `flow_tex`/`flow_samp` at `@group(0) @binding(8..9)` (`upload_flow_map_rgba`/`clear_flow_map`, `SplatWaterUniforms`) driving image-UV masked water animation (`calm_lake`, `rippling_river`, dual-phase `waterfall_cascade`), `clear_scene()` generation bump + empty sorter reset, EWA Jacobian tangent clamping, lifted-scene `effective_ewa_and_aa` overrides, Mip-Splatting opacity comp, `3.33σ` circular quads, SH0–3, sRGB-target awareness (`target_is_srgb`), steep-pitch-safe `opencv_look_at_rot`, OpenCV `Framed \| Free 3D` cameras with `AxisPreset`, camera-relative pan, `Framed↔Free` focal/zoom parity, `dt`-scaled `WASD`/`QE`, and fly-to (`camera.rs`), IEEE-754 log-depth 65k-bucket async counting sort with single-flight pose coalescing & repaint wake-up callback (`sort.rs`), and native `wgpu` **Hybrid 3D** viewer (`hybrid.rs`, `hybrid_mesh.wgsl`, `hybrid_types.rs`): `scene.json` schema parity, `HybridRenderSnapshot` (`effects: Option<SceneEffects>`), unified `composed_splats` compositor, lazy `phase_b_ply` and `flow_map_rev`-keyed `flow_map.png` sync, full GLTF node-graph traversal with deduplicated shared albedo uploads, linear-space Lit PBR with DXC `pow(max(l, 1e-7), ...)` NaN guard + up to 4 dynamic point lights, alpha-blended mesh pass after depth-tested splats, 3 periodic FBM mist planes, per-item transformed `LineList` wireframes, front-anchored `z_front` length stretch, Möller–Trumbore ray picking + clamped `pick_world_point` fallback, zero-readback `render_to_color_view`, volumetric cones / headlight crossed axial blades / `±180°` yaw, lantern glow pulse, and `TAU`-periodic dual-axis wind sway. |
| `splat-video` | Direct port of C2 camera-path smoothing (`camera_path.rs`): natural/periodic cubic B-spline (Thomas & Sherman-Morrison), pinned seam, joint translation/angle/FOV arc-length spline, additive Start/End holds, `CameraMotionSampler::{is_one_way, sample_frame_time_sec}`, `evaluate_overlay_opacity` crossfade, bilinear cover-fit `fit_photo_overlay_rgba`, `resolve_export_dimensions`, `ExportVideoOptions` (`1080p`/`1440p`/`4K`, `24`/`30`/`60 FPS`, capped at `MAX_H264_BITRATE_BPS = 50_000_000`), `export_camera_path_mp4` (on `Spv1Scene`), `export_hybrid_mp4`, atomic `<stem>.tmp.mp4` lifecycle (`TempFileGuard`), Windows **Media Foundation** (`IMFSinkWriter`) H.264 encoder with frame-0 software retry, and macOS **AVFoundation / VideoToolbox** encoder. |
| `splat-bridge` | Pure-Rust blocking HTTP client (`reqwest`) with 3-tier probe (`1.5s`) / op (`30s`) / long GPU (`600s`) timeouts to the local Python/CUDA `splat_studio` server. Trimmed `BridgeStatus` holds `ready`, `device`, `gs_refine_available`, `sam3d_available`, `sam3_available`, `sam3_detail`, and `ai_water_flow_available`. Covers `/api/status`, `/api/jobs` (Focus layered & Full Scene creation, mask/reconstruct, switch-to-full, BiRefNet refine, focus PNG, cancellation, polling), `/sam-points`, `/sam-text`, `/sam-instances/{i}`, autosave-ref normalization & URL-encoded `hybrid_scene_json_url_for_ref`, `/api/autosaves` listing/download (with `.bin` allowed), traversal-safe `download_hybrid_bundle`, and `/api/scenes/{ref}/effects/*` + `/props/*` RPCs. |
| `splat-app` | Modular pure-native `eframe`/`egui 0.38.1` + `egui-wgpu` **Optical Darkroom** studio (`lib.rs`, `pipeline_types.rs`, `theme.rs`, `flow_brush.rs`, `mask_canvas.rs`, `bridge_launcher.rs`, `state.rs`, `worker.rs`, `ui/{mod,top_bar,left_dock,right_inspector,viewport_stage,telemetry_bar,shortcuts,video_panel,effects_panel}.rs`): Dark/Light themes, 4 live accents, sRGB-aware `StudioPalette::wgpu_clear_color`, startup `UserConfig` load + loopback Python/CUDA backend auto-start (`bridge_launcher.rs`), zero ONNX/`ModelSetup` UI, device badge reset to `Offline` when bridge is disabled, zero-copy `AppState::active_spv1()` with cached `world_framing()`, centralized `AppState::reset_scene_state()`, `is_supported_image_path` / `has_photo()` / `switch_view_tab` guards, unified Local + Server Saved Scenes autosave browser, Zen mode (`Z`), modifier-guarded shortcuts (`?`, `1–4` view tabs, `ViewTab::Mask`-scoped `Ctrl+Z`/`Cmd+Z`, `Escape`), drag-and-drop for images, `.ply`/`.splat`/`.spv1`, and autosave/`hybrid/` directories, live elapsed telemetry bar (`compute_live_total_seconds`, `stage_definitions_for_run`, responsive bounded `stage_card_grid_layout`), Mask Editor single-click dab + single-pass bilinear `Defocus` preview + `0..30px` softness + two-step SAM 3 UI, zero-readback Hybrid 3D viewport registered via `egui_wgpu::Renderer::register_native_texture`, **Scene Effects & Props panel** (`effects_panel.rs`), **Camera Motion & Video Export** (`video_panel.rs`), **Scene Outliner**, RGBA **2D Flow Brush** modal (`flow_brush.rs`), and bounded `500ms` worker shutdown. |

## Backend Auto-Start & Process-Tree Shutdown (`bridge_launcher.rs`)

- **Loopback-only guard:** `parse_local_bridge_target` only auto-launches `http://` loopback URLs (`127.0.0.1`, `localhost`, `::1`); remote URLs are never spawned locally.
- **Root discovery (`resolve_python_backend_root`):** Checks `python_bridge_dir` (`config.json`) → `SPLAT_STUDIO_ROOT` env var → executable/cwd ancestors → compile-time repo root, verifying `splat_studio/server.py` and `pyproject.toml`.
- **Launch spec (`resolve_backend_launch_spec`):** Prefers `.venv\Scripts\python.exe` / `.venv/bin/python`, falling back to `uv run --no-sync python`, spawning `uvicorn splat_studio.server:app` with `CREATE_NO_WINDOW` on Windows and output redirected to `python_bridge.log` (`read_log_tail` surfaces errors in UI).
- **Clean shutdown:** `ManagedBridgeProcess::shutdown()` latches `closed = true` under the mutex before termination so racing startup threads cannot respawn a backend during app exit. On Windows, a Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, with hidden `taskkill /PID <pid> /T /F` fallback) kills the entire child tree including `uv`'s trampoline stub; on Unix, `process_group(0)` + `-pgid` `TERM`/`KILL` cleans up the group.
- **Bridge disabled state:** Turning off `python_bridge_enabled` resets the top-bar device badge cleanly to `Offline` (commit `54443f8`).

## Key Invariants & Edge Cases

- Internal coordinates in `splat-core` and `splat-render` are OpenCV (`+X` right, `+Y` down, `+Z` forward): `project_axis_gizmo_axes` sorts ascending by camera-space `z` (`-Z` faces viewer), so `render_axis_gizmo_3d` draws `.rev()` for painter's order and hit-tests front-to-back.
- `AsyncSplatSorter` invokes the cached `egui::Context::request_repaint()` wake callback on completion, coalesces in-flight poses, and clears `pending_sort` when idle.
- `opencv_look_at_rot` uses a `0.9999` pole guard threshold (`> sin(89°) = 0.99985`).
- In Hybrid 3D, plain-key shortcuts (`W`/`S`/`M`/`H`/`F`) fire only when `!shift && !secondary_down && !ctrl && !command && !alt`, while camera flight requires `Shift` or `RMB` + `WASD`/`QE`.
- `SplatRenderer` applies `srgb_to_linear` in `shader.wgsl` when `target_is_srgb`, and `StudioPalette::wgpu_clear_color(target_is_srgb)` matches the swapchain surface format.
- `HybridRenderer` merges `street` + visible `Splat`-mode objects + optional `phase_b_ply` into `composed_splats` only when at least one extra layer is active; otherwise it routes directly to `street_splats`.
- `flow_map.png` RGBA contract: `R = vx` (`[-1, 1]`), `G = vy` (`[-1, 1]`), `B = turbulence/foam` (`[0, 1]`), `A = water_mask` (`[0, 1]`).
- `telemetry_bar.rs` lays out stage cards in explicit responsive rows computed by `stage_card_grid_layout(avail_width, stage_count)` so all expanded cards stay inside panel bounds.
- On Windows, `cargo test --workspace` can occasionally hit a transient `wgpu`/DX12 `0xc0000005` (`STATUS_ACCESS_VIOLATION`) in parallel `splat-render/tests/camera_and_offscreen.rs`; re-run with `-- --test-threads=1` if encountered.

## Build & Quality Commands

```powershell
# Release build
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml

# Launch against a checkout (auto-starts backend)
$env:SPLAT_STUDIO_ROOT = "<path-to-repo>"
.\desktop\target\release\splat-studio.exe

# Quality gates
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

## Fallbacks & Failure Modes

- If the Python backend cannot be reached or is disabled, local `.ply`/`.splat`/`.spv1` import, existing local autosaves, Hybrid 3D viewing, Flow Brush editing, and native H.264 MP4 export continue to work offline.
- On Windows N installations missing H.264 codecs, `splat-video` returns `VideoError::MediaFeaturePackMissing` without interrupting scene viewing or file operations.
- If `python_bridge.log` reports missing dependencies or gated HF tokens, run `uv sync --python 3.12 --extra cu128` (or `--extra cpu`) and authenticate via `hf auth login` / `HF_TOKEN`.
