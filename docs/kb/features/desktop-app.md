# Native Rust Desktop App (`desktop/`)

Verified against: `ebc9bcd (+ moge3_photo_point_cloud merge)`

## Purpose

The native Rust desktop app is Splat Studio's **single unified UI**, providing the full **Optical Darkroom** studio (`eframe`/`egui` + `wgpu`) backed by the auto-started headless **Python/CUDA `splat_studio` server** (`http://127.0.0.1:8765`). Standalone ONNX inference (`splat-infer`), model downloading (`splat-models`, `ModelSetup`), and NSIS/`.dmg` consumer installers have been retired so all reconstruction runs through the single Python/CUDA pipeline while rendering, sorting, Hybrid 3D review, Flow Brush editing, and H.264 MP4 encoding run natively in Rust.

## Workspace Architecture (`desktop/Cargo.toml`, 5 Crates)

| Crate | Responsibility |
| --- | --- |
| `splat-core` | Pure-Rust EXIF-aware image loader (`JPEG`, `PNG`, `WebP`, `BMP`, `GIF`, `TIFF`, `ICO`, `TGA`, `QOI`, `PNM` cross-platform + macOS `ImageIO`/`CoreGraphics` ARC bridge `macos_image.m` for `HEIC`, `HEIF`, `AVIF`, `JP2`, and CMYK/unusual `JPEG`), shared `validate_image_header`, `config.rs` (`UserConfig` without ONNX fields), `math.rs` (`percentile_f64`, `quat_from_rot_f64`, `rot_from_quat_f64`, `svd_3x3`), mask post-processing (`mask.rs`, `MAX_EDGE_FEATHER = 30`), halo-free Background Defocus (`defocus.rs`), `point_cloud.rs` (`MGP1` codec, SHA-256 `m3`-first cache, `k = 3.0m / center_depth_m` normalization, 5 pairing strategies, `MorphTarget::{Cloud, SinglePoint}` hook, split 16-byte GPU buffers up to `1,000,000` points), `SPV1` binary format (`spv1.rs`, up to `2.5M` splats, SH0–3, `MAX_COMPOSED_SPLATS`, `merge_spv1_layers`), `.ply`/`.splat`/`.spv1` importer (`ply_import.rs`), and disk-compatible autosave browser (`autosave.rs`). |
| `splat-render` | SuperSplat-parity `wgpu 30.0.2` renderer (`shader.wgsl`, `renderer.rs`, operating directly on `Spv1Scene`), `camera.rs` (`Framed \| Free 3D`, `AxisPreset`, `WASD`/`QE`, fly-to), `sort.rs` (async 65k-bucket log-depth counting sort), dedicated `PointCloudRenderer` (`point_cloud.rs`, `point_cloud.wgsl`, `point_cloud_types.rs`: split `<= 16 MB` storage buffers, WBOIT `SoftSolid` + linear HDR `AdditiveGlow` resolve, 8-slot WGSL modifier stack, `1080px`-normalized radius, 4 built-in presets, `PointCloudPresetStore`), and native `wgpu` **Hybrid 3D** viewer (`hybrid.rs`, `hybrid_mesh.wgsl`, `hybrid_types.rs`, including `IntroTransitionMode`/`OutroTransitionMode` bookend schema). |
| `splat-video` | Direct port of C2 camera-path smoothing (`camera_path.rs`, including `evaluate_bookend_weights` & Home return legs), `point_cloud_video.rs` (`PointCloudAspectMode`, `PointCloudExportOptions`, `evaluate_transition_camera_pose`, `export_point_cloud_mp4`), `composite_bookend_layers_rgba`, `ExportVideoOptions` (`1080p`/`1440p`/`4K`, `24`/`30`/`60 FPS`, capped at `MAX_H264_BITRATE_BPS = 50_000_000`), `export_camera_path_mp4` (on `Spv1Scene`), `export_hybrid_mp4` / `export_hybrid_mp4_with_bookends`, atomic `<stem>.tmp.mp4` lifecycle (`TempFileGuard`), Windows **Media Foundation** (`IMFSinkWriter`), and macOS **AVFoundation / VideoToolbox**. |
| `splat-bridge` | Pure-Rust blocking HTTP client (`reqwest`) with 3-tier probe (`1.5s`) / op (`30s`) / long GPU (`600s`) timeouts to the local Python/CUDA `splat_studio` server. Trimmed `BridgeStatus` holds `ready`, `device`, `gs_refine_available`, `sam3d_available`, `sam3_available`, `sam3_detail`, and `ai_water_flow_available`. Covers `/api/status`, `POST /api/pointcloud/moge3` (`extract_moge3_point_cloud`, `256..=1536` clamp + `MGP1` validation), `/api/jobs`, `/sam-points`, `/sam-text`, `/sam-instances/{i}`, `/api/autosaves`, traversal-safe `download_hybrid_bundle`, and `/api/scenes/{ref}/effects/*` + `/props/*` RPCs. |
| `splat-app` | Modular pure-native `eframe`/`egui 0.38.1` + `egui-wgpu` **Optical Darkroom** studio (`lib.rs`, `pipeline_types.rs`, `theme.rs`, `flow_brush.rs`, `mask_canvas.rs`, `bridge_launcher.rs`, `state.rs`, `worker.rs`, `ui/{mod,top_bar,left_dock,right_inspector,viewport_stage,telemetry_bar,shortcuts,video_panel,effects_panel,point_cloud_panel}.rs`): zero ONNX/`ModelSetup` UI, loopback backend auto-start, device badge reset to `Offline` when disabled, `1–5` view tabs including **Point Cloud** (`5`), **Hybrid 3D point-cloud bookends** + live overlay preview, shared presets, Mask Editor/Defocus/SAM 3, zero-readback Hybrid 3D viewport, RGBA **2D Flow Brush**, unified Local + Server Saved Scenes browser, and bounded `500ms` worker shutdown. |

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
- **MoGe-3 Point-Cloud Presentation & Transitions (`ViewTab::PointCloud`):** See [features/point-cloud-transitions.md](point-cloud-transitions.md) for the `MGP1` codec, SHA-256 `m3`-first cache (`point_clouds/`), warm MoGe-3 bridge extraction, `k = 3.0m / center_depth_m` normalization, pairing strategies, `MorphTarget` hook, WBOIT `SoftSolid` / linear `AdditiveGlow` parity, 8-slot WGSL modifier stack, shared JSON preset store, Path 1 Hybrid 3D bookends, and Path 2 transition MP4 export.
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
