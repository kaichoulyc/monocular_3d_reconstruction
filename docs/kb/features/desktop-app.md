# Standalone Native Rust Desktop App (`desktop/`)

Verified against: `1fb4e15` (+ Phase 1 Task 5: 3D Axis Gizmo, centered HUD, Hybrid telemetry)

## Purpose

The native Rust desktop app packages Splat Studio's **Optical Darkroom** studio UI and **Focus** / **Full Scene** workflows into a standalone binary with **zero end-user prerequisites** — no Python, Node.js, CUDA toolkit, Visual C++ Build Tools, Xcode Command Line Tools, or `ffmpeg`. On first launch, it downloads or imports three FP32 ONNX models (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`) and runs completely locally. An optional **local Python/CUDA backend bridge** (`splat-bridge`, defaulting to `http://127.0.0.1:8765`) unlocks SAM 3, Full Scene `gs-refine`, SAM 3D Objects, UV PNG meshes, Multi-Item 3D Props, Scene Effects, and AI Water Flow whenever a local `splat_studio` server is running.

## Workspace Architecture (`desktop/Cargo.toml`)

| Crate | Responsibility |
| --- | --- |
| `splat-core` | Pure-Rust EXIF-aware image loader (`JPEG`, `PNG`, `WebP`, `BMP`, `GIF`, `TIFF`, `ICO`, `TGA`, `QOI`, `PNM` cross-platform + macOS `ImageIO`/`CoreGraphics` ARC bridge `macos_image.m` for `HEIC`, `HEIF`, `AVIF`, `JP2`, and CMYK/unusual `JPEG`), shared `validate_image_header`, mask post-processing (`edge_feather` up to `30px`), halo-free Background Defocus (`defocus.rs`, normalized convolution + Focus PNG export), `SPV1` binary format (`spv1.rs`, up to `2.5M` splats, smallest-3 quats, FP16 log-scales, SH0–3, lifted-scene AA override rule, median/p90 outlier-resistant `world_framing`, optional `focus_center`/`orbit_distance`/`max_tilt_deg` metadata, and `.splat` import preserving negative-Z splats), `.ply`/`.splat`/`.spv1` importer (`ply_import.rs`, ASCII `intrinsic`/`image_size` parsing, trailing `list` handling, 90% positive-Z & 5th/95th opacity-filtered framing), disk-compatible autosave browser (`autosave.rs`, persisting optional framing/AA metadata), MoGe-2 pre/post-processing, damped Poisson `1/Z` alignment, SVD lifting, `.splat` budget packer, and binary metric `.ply` export. |
| `splat-models` | Loads/saves tracked `manifest.json` and user `config.json` (`ComputeDevice::Auto \| Cpu`, `ThemeMode::Dark \| Light`, `AccentPreset::{Amber, Cyan, Mint, Vermilion}`, dock open flags, `autosave_enabled`, `python_bridge_enabled`, `python_bridge_url`), validates single-component filenames, performs resumable HTTPS `.part` downloads (`Range` resume, `mirror_urls` fallback, HTML rejection, 30s per-operation socket timeout, SHA-256 verification), and supports local ONNX folder import. |
| `splat-infer` | Sequential `ort` (`2.0.0-rc.15`, static ORT + `directml` on Windows, `coreml` on macOS) execution loading and dropping one ONNX session per stage. Stores `SceneResult.spv1` as `Arc<Spv1Scene>` for zero-copy sharing alongside legacy `.splat`, implements `refine_mask_with_birefnet` (tight core-gated edge refinement), explicit `AutoDevicePolicy::PreferCPU`, per-model `ModelEpPolicy::{GpuWithCpuFallback, ForceCpu}`, raw float finiteness guards (`InferError::InvalidOutput`), automatic GPU→CPU fallback, and in-flight cancellation via `LoadCanceler::cancel()` + `RunOptions::terminate()`. |
| `splat-render` | SuperSplat-parity `wgpu` renderer (`shader.wgsl`, `renderer.rs`): split `SPV1` storage buffers (`<= 40 MB` each), EWA Jacobian tangent clamping (`1.3 * half_fov`), lifted-scene `effective_ewa_and_aa` overrides, Mip-Splatting opacity comp, `3.33σ` circular quads, SH0–3, sRGB-target awareness (`target_is_srgb` -> `srgb_to_linear`), steep-pitch-safe `opencv_look_at_rot`, OpenCV `Framed \| Free 3D` cameras with `AxisPreset::{Home, Front, Back, Left, Right, Top, Bottom}`, camera-relative pan, `Framed↔Free` focal/zoom parity, `dt`-scaled `WASD`/`QE`, `wrap_angle_delta`, and fly-to (`camera.rs`), IEEE-754 log-depth 65k-bucket async counting sort with single-flight pose coalescing & repaint wake-up callback (`sort.rs`), and native `wgpu` **Hybrid 3D** viewer (`hybrid.rs`, `hybrid_mesh.wgsl`, `hybrid_types.rs`) loading `.glb` via `gltf`, `LineList` wireframes, per-item uniform buffers for instanced `.glb`s, zero-readback `render_to_color_view`, depth-tested splats with wake callback forwarding, dynamic light rays/halos, wind sway, and CPU ray-AABB picking. |
| `splat-video` | Direct port of `cameraPath.js` (`camera_path.rs`): C2 natural/periodic cubic B-spline (Thomas & Sherman-Morrison), pinned seam, joint translation/angle/FOV arc-length spline, additive Start/End holds, `evaluate_overlay_opacity` crossfade, `ExportVideoOptions` (`1080p`/`1440p`/`4K`, `24`/`30`/`60 FPS`, auto-scaled bitrate), `export_camera_path_mp4`, `export_hybrid_mp4`, atomic `<stem>.tmp.mp4` lifecycle (`TempFileGuard`), Windows **Media Foundation** (`IMFSinkWriter`) H.264 encoder, and macOS **AVFoundation / VideoToolbox** encoder. |
| `splat-bridge` | Pure-Rust blocking HTTP client (`reqwest`, `1.5s` probe / `30s` op timeout) to an optional local Python/CUDA `splat_studio` server (`/api/status`, `/api/jobs`, `/sam-points`, `/sam-text`, `/sam-instances/{i}`, traversal-safe `download_hybrid_bundle`, `/api/autosaves`, and `/api/scenes/{ref}/effects/*` + `/props/*` RPCs). |
| `splat-app` | Modular pure-native `eframe`/`egui` + `egui-wgpu` **Optical Darkroom** studio (`theme.rs`, `flow_brush.rs`, `mask_canvas.rs`, `state.rs`, `worker.rs`, `ui/{mod,top_bar,left_dock,right_inspector,viewport_stage,model_setup,telemetry_bar,shortcuts,video_panel,effects_panel}.rs`): Dark/Light themes, 4 live accents, sRGB-aware `StudioPalette::wgpu_clear_color`, zero-copy `AppState::active_spv1()` with cached `world_framing()`, multi-source dock, Saved Scenes autosave browser, Zen mode (`Z`), shortcuts (`?`), `1–4` view tabs, two-step SAM 3 UI + `Defocus` preview + `0..30px` softness, zero-readback Hybrid 3D viewport registered via `egui_wgpu::Renderer::register_native_texture`, interactive 3D Axis Gizmo (`project_axis_gizmo_axes` + smooth `fly_anim` snap preserving FOV), true-centered bottom HUD (`Framed\|Free 3D`, `- / 100% / +`, `Overlay %`, `Wire`, `Focus`, `Reset`, `Fullscreen`), Hybrid telemetry pill (`f≈XXmm`, splat count, object count, EMA `fps`), 2D Flow Brush modal, drag-and-drop (images + `.ply`/`.splat`/`.spv1`), and bounded `500ms` worker shutdown. |

## ONNX Export & Hosting (`tools/export_desktop_onnx.py`)

- Exports single-file FP32 opset-17 artifacts hosted publicly at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx) (anonymous HTTPS `resolve/main/<file>?download=true` URLs in `desktop/installer/manifest.json`):
  - **`birefnet.onnx`** (`ZhengPeng7/BiRefNet`, `1024×1024`): 20 `DeformableConv2d` modules rewritten via `F.grid_sample` + `MatMul`.
  - **`lama.onnx`** (`models/big-lama.pt`, dynamic multiple-of-8 spatial dims): `FourierUnit` 2D `rfft2`/`irfft2` decomposed into dynamic 1D DFT/IDFT `MatMul` tables.
  - **`moge2.onnx`** (`microsoft/moge-2-vitl-normal`, `onnx_compatible_mode=True`).
- Verifies numerical parity against an explicitly pinned PyTorch oracle (`ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)`) and generates golden fixtures under `desktop/crates/splat-core/tests/fixtures/`.

## Platform Execution Policies

- **Windows x64 (`splat-studio.exe`):** Defaults to `DirectMl` (`GpuWithCpuFallback`) with `wgpu` DX12/Vulkan/WARP and Media Foundation H.264. Per-user NSIS installer (`desktop/installer/build_installer.ps1`, `RequestExecutionLevel user`, `< 35 MB`) installs to `%LOCALAPPDATA%\Programs\SplatStudio\`; models/config live in `%LOCALAPPDATA%\SplatStudio\`.
- **macOS Apple Silicon (`Splat Studio.app`, `arm64`, macOS 13.0+):** Empirically, CoreML stalled BiRefNet (`>60s`), ran LaMa `5.2–8.5×` slower than CPU, and hit a `SIGABRT` in `MPSGraphExecutable.mm` on MoGe-2. Therefore `default_platform_policies()` uses `ModelEpPolicy::ForceCpu` (**Apple Silicon CPU MLAS/NEON**) across all three models (`CpuDefault`, `"CPU (Apple Silicon)"` badge), while `wgpu` renders on **Metal** and H.264 encodes via **AVFoundation/VideoToolbox**. `desktop/installer/build_dmg.sh` builds `SplatStudio-<version>-arm64.dmg` (`UDZO`, ad-hoc signed, `< 50 MB`); models/config live in `~/Library/Application Support/SplatStudio/`.

## Key Invariants & Edge Cases

- `ort 2.0.0-rc.15` defaults `SessionBuilder` to `AutoDevicePolicy::MaxEfficiency`, which silently registers an unconfigured CoreML EP on macOS unless overridden with `AutoDevicePolicy::PreferCPU`.
- `SplatStudioApp::on_exit` invokes `worker.request_shutdown()`, and `WorkerHandle::drop` waits at most `500ms` before detaching so blocked native ORT calls never freeze app quit.
- `reqwest::blocking::ClientBuilder::timeout(30s)` bounds per-operation socket stalls without capping total multi-GB streaming downloads.
- `splat-app` uses `public.image` plus lowercase/uppercase extensions on macOS so uppercase `.JPG` and `.HEIC` files remain selectable in `rfd`.
- Internal coordinates in `splat-core` and `splat-render` are OpenCV (`+X` right, `+Y` down, `+Z` forward): `project_axis_gizmo_axes` sorts ascending by camera-space `z` (`-Z` faces viewer), so `render_axis_gizmo_3d` draws `.rev()` for painter's order and hit-tests front-to-back.
- `AsyncSplatSorter` invokes the `egui::Context::request_repaint()` wake callback on background sort completion and coalesces in-flight poses so idle world-space scenes always repaint without mouse input.
- `SplatRenderer` applies `srgb_to_linear` in `shader.wgsl` when `target_is_srgb` (`u.depth_proj.w > 0.5`), and `StudioPalette::wgpu_clear_color(target_is_srgb)` matches the swapchain surface format.
- `compare_overlay_rect` height-fits Hybrid 3D overlays (matching `h-full w-auto`), contain-fits Splat Free 3D, and applies `zoom`/`pan` relative to `framed_photo_rect` in Framed mode.

## Controls & Packaging Commands

- **Windows installer:** `powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1`
- **macOS `.dmg`:** `./desktop/installer/build_dmg.sh`
- **Quality gates:** `cargo fmt --manifest-path desktop/Cargo.toml --all --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`.
- For full distribution, Gatekeeper/SmartScreen notes, and clean-profile checklists, see [docs/desktop-build-and-ship.md](../../desktop-build-and-ship.md).

## Fallbacks & Failure Modes

- Non-finite raw ONNX outputs or GPU EP errors automatically drop the GPU session and retry on CPU EP.
- On Windows N installations missing H.264 codecs, `splat-video` returns `VideoError::MediaFeaturePackMissing` without interrupting `.splat` / `.ply` export.
- Model download interruptions resume cleanly via `.part` HTTP `Range` requests, with local folder import as an offline alternative.
