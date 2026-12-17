# Splat Studio Desktop (macOS Apple Silicon Port) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port Splat Studio Desktop (`desktop/`) to Apple Silicon Macs (`aarch64-apple-darwin`, macOS 13.0+) with full native parity—ONNX Runtime CoreML acceleration with CPU fallback, native AVFoundation/VideoToolbox H.264 `.mp4` export, Metal 3D rendering, `.app` bundle manifest resolution, and self-contained `.dmg` packaging—without regressing Windows x64 builds.

**Architecture:** Keep the single 6-crate Rust workspace (`desktop/`) cross-platform with narrow `#[cfg(target_os = ...)]` boundaries in `splat-infer` (DirectML on Windows, CoreML on macOS), `splat-video` (Windows Media Foundation vs. a thin ARC Objective-C `AVAssetWriter` bridge compiled via `cc`), and `splat-app` (Metal adapter ranking, `.app` `Contents/Resources/manifest.json` lookup, platform device badges). Package `Splat Studio.app` into `desktop/installer/SplatStudio-<version>-arm64.dmg` using built-in `codesign` and `hdiutil`.

**Tech Stack:** Rust (`aarch64-apple-darwin`, `x86_64-pc-windows-msvc`), `ort = "2.0.0-rc.15"` (`coreml` / `directml` / `ndarray`), `wgpu = "30.0.2"` (Metal / DX12 / Vulkan), `eframe`/`egui = "0.38.1"`, `rfd = "0.18"`, `cc = "1"`, Apple system frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`), `codesign`, `hdiutil`.

**Spec:** [2026-12-17-macos-apple-silicon-port-design.md](../specs/2026-12-17-macos-apple-silicon-port-design.md)

## Global Constraints

- Target platform: `aarch64-apple-darwin` (Apple Silicon M1–M4), minimum macOS **13.0 (Ventura)** (`MACOSX_DEPLOYMENT_TARGET=13.0`, `LSMinimumSystemVersion = 13.0`). No Intel (`x86_64-apple-darwin`) or Universal2 binaries.
- Zero end-user prerequisites on macOS (no Homebrew, `ffmpeg`, Python, Rosetta 2, or Xcode Command Line Tools).
- Reuse existing FP32 opset-17 ONNX weights (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`, ~2.30 GiB total, identical SHA-256 digests) stored in `~/Library/Application Support/SplatStudio/models/` alongside `config.json` (`ComputeDevice::Auto` / `ComputeDevice::Cpu` unchanged).
- **Post-spec manifest reconciliation (`c670e3f`):** Commit `c670e3f` replaced Google Drive hosting (`manifest.local.json` / `manifest.example.json` / `--use-example-manifest`) with public Hugging Face hosting in tracked `desktop/installer/manifest.json` (`Kaichoulyc/splat-studio-onnx`) and updated `build_installer.ps1` to take `-ManifestPath <path>` (defaulting to `desktop/installer/manifest.json`). Accordingly, `build_dmg.sh` mirrors `build_installer.ps1` with `--manifest-path <path>` (default `desktop/installer/manifest.json`) instead of `--use-example-manifest`.
- Packaging: `desktop/installer/SplatStudio-<version>-arm64.dmg` must stay strictly under **50 MB** (`52,428,800` bytes), ad-hoc signed (`codesign --force --deep --sign -`), unsigned/unnotarized for v1 with Gatekeeper first-run documentation.
- Windows non-regression: never break `x86_64-pc-windows-msvc` compilation, DirectML EP, Media Foundation `IMFSinkWriter`, `map_mf_hresult`, or `build_installer.ps1`.
- Documentation sync (`AGENTS.md` + `.agents/hooks.json`): every commit modifying `desktop/` must also update the relevant `docs/kb/` file(s) (and `README.md` when user-facing) in the same commit.
- Quality gates: `cargo fmt --manifest-path desktop/Cargo.toml --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`, plus `cargo check --workspace --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml`.

## Review Focus

1. **CoreVideo padded row stride (`CVPixelBufferGetBytesPerRow > width * 4`) on non-64-aligned even video widths (e.g., `70×54`):** copying packed rows without stride offsets diagonally skews the video; `avf_writer.m` must copy row-by-row using `CVPixelBufferGetBytesPerRow` and round-trip decode must verify upright red/blue quadrants at both `64×64` and `70×54`. *(Pinned in Task 2)*
2. **Cancellation or drop of `AvfH264Writer` before `finish()`:** skipping `[assetWriter cancelWriting]` can leak handles or leave partial `.tmp.mp4` files; dropping an unfinished writer must cancel cleanly and `TempFileGuard` must delete `<stem>.tmp.mp4` without creating the destination `.mp4`. *(Pinned in Task 2)*
3. **CoreML session/execution failure, non-finite (`NaN`/`Inf`) tensors, or per-model CPU policy override:** `splat-infer` must drop any failed GPU session before opening CPU EP (`peak_sessions == 1`), reject non-finite raw outputs before `splat-core`, emit `DeviceChanged(CpuFallback(_))`, and honor per-model `ModelEpPolicy::ForceCpu` without marking unrelated stages as fallback. *(Pinned in Task 1)*
4. **Launching packaged `Splat Studio.app` where `manifest.json` is in `Contents/Resources/` rather than next to `Contents/MacOS/splat-studio`:** `resolve_storage_paths()` must check `<exe_dir>/manifest.json` first (Windows/standalone) and then `<exe_dir>/../Resources/manifest.json` (macOS `.app` bundle) before falling back to dev directories. *(Pinned in Task 3)*
5. **Cross-platform Windows regression or oversized `.dmg` bundling `.onnx` weights:** `cargo check --workspace --target x86_64-pc-windows-msvc` must pass cleanly, and `build_dmg.sh` must lint `Info.plist` (`plutil -lint`), verify ad-hoc signature (`codesign --verify --deep --strict`), and fail if the `.dmg` is `>= 50 MB`. *(Pinned in Task 4 & Task 5)*

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `desktop/crates/splat-infer/Cargo.toml` | Target-scoped `ort` features (`directml` on Windows, `coreml` on macOS, `ndarray` everywhere) |
| `desktop/crates/splat-infer/src/{lib,session,pipeline}.rs` | `ExecutionDevice::CoreMl`, `EpBackend::CoreMl`, `platform_gpu()` / `is_gpu()`, `ModelEpPolicy` (with `LamaEpPolicy` alias), CoreML EP registration (`ComputeUnits::All`, `ModelFormat::MLProgram`, optional cache dir), generalized GPU→CPU fallback & per-model EP routing |
| `desktop/crates/splat-infer/tests/fallback_and_cancel.rs` | Cross-platform mock runner tests (`platform_gpu()`), per-model `ForceCpu` tests, wrong-OS EP error test, and platform-aware ignored live ONNX parity + CoreML vs. CPU timing test |
| `desktop/crates/splat-video/Cargo.toml` | Target-scoped `windows` dependency (Windows only) + `cc = "1"` build-dependency (macOS only) |
| `desktop/crates/splat-video/build.rs` | Compiles `src/avf_writer.m` (`-fobjc-arc`) and links `AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation` when `CARGO_CFG_TARGET_OS == "macos"` |
| `desktop/crates/splat-video/src/{lib,mf_writer,avf_writer}.rs` & `src/avf_writer.m` | Shared `temp_mp4_path` (`<stem>.tmp.mp4`), `TempFileGuard`, `validate_dimensions_and_config`, `encode_rgba_frames_to_mp4`, Windows `mf_writer` untouched in behavior, macOS ARC Objective-C `AVAssetWriter` + `AVAssetWriterInputPixelBufferAdaptor` H.264 writer and `AVAssetReader` round-trip test |
| `desktop/crates/splat-video/tests/orbit_and_encode.rs` | Cross-platform orbit/encode/cancel tests (`.tmp.mp4` assertions) with `map_mf_hresult` gated to `#[cfg(target_os = "windows")]` |
| `desktop/crates/splat-models/src/{manifest,store}.rs` | Cross-platform doc comments mentioning both `%LOCALAPPDATA%\SplatStudio` and `~/Library/Application Support/SplatStudio` |
| `desktop/crates/splat-app/src/{lib,state,worker,ui}.rs` | `ExecutionDevice::platform_gpu()` initialization, `.app` bundle `Contents/Resources/manifest.json` lookup (`resolve_manifest_dir_from_exe`), `device_badge_copy` for CoreML/DirectML/CPU, `select_preferred_adapter` Metal rank 0, `Cmd+Z` comment |
| `desktop/crates/splat-app/tests/mask_canvas.rs` | Cross-platform `platform_gpu()` state assertions and `device_badge_copy` unit tests |
| `.gitignore` | Ignore `desktop/installer/*.dmg` and `desktop/installer/*.app/` |
| `desktop/installer/build_dmg.sh` | Non-interactive Apple Silicon `.app` + `.dmg` build, ad-hoc `codesign`, `hdiutil UDZO`, and `< 50 MB` gate |
| `docs/desktop-build-and-ship.md`, `docs/kb/{README,tools,decisions,run-history}.md`, `README.md` | Windows + macOS Apple Silicon build/shipping/Gatekeeper docs and verified run history |

---

### Task 1: Cross-Platform Accelerator & CoreML EP in `splat-infer`

**Files:**
- Modify: `desktop/crates/splat-infer/Cargo.toml:7-13`
- Modify: `desktop/crates/splat-infer/src/lib.rs:1-11`
- Modify: `desktop/crates/splat-infer/src/session.rs:18-42,66-72,220-302`
- Modify: `desktop/crates/splat-infer/src/pipeline.rs:68-110,153-169,281-290,562-571,622-828`
- Modify: `desktop/crates/splat-infer/tests/fallback_and_cancel.rs`
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`

**Interfaces:**
- Consumes: `splat_models::{ComputeDevice, ModelId, ModelStore}` (unchanged)
- Produces:
  - `ExecutionDevice::{DirectMl, CoreMl, CpuForced, CpuFallback(String)}` with `ExecutionDevice::platform_gpu() -> ExecutionDevice` and `ExecutionDevice::is_gpu(&self) -> bool`
  - `EpBackend::{DirectMl, CoreMl, Cpu}` with `EpBackend::platform_gpu() -> EpBackend` and `EpBackend::is_gpu(self) -> bool`
  - `ModelEpPolicy::{GpuWithCpuFallback, ForceCpu}` (`#[default]` on `GpuWithCpuFallback`) and `pub type LamaEpPolicy = ModelEpPolicy;`
  - `OrtSessionRunner::with_coreml_cache_dir(cache_dir: PathBuf) -> Self`
  - `InferenceEngine::with_model_policy(self, model: ModelId, policy: ModelEpPolicy) -> Self` (and `with_lama_policy(self, policy: LamaEpPolicy) -> Self`)

- [ ] **Step 1: Scope `ort` features by target OS in `desktop/crates/splat-infer/Cargo.toml`**

Change `[dependencies]` to keep `ort = { version = "2.0.0-rc.15", features = ["ndarray"] }`, and add:
- `[target.'cfg(target_os = "windows")'.dependencies]`: `ort = { version = "2.0.0-rc.15", features = ["directml"] }`
- `[target.'cfg(target_os = "macos")'.dependencies]`: `ort = { version = "2.0.0-rc.15", features = ["coreml"] }`

- [ ] **Step 2: Write failing tests in `desktop/crates/splat-infer/tests/fallback_and_cancel.rs`**

Update `FakeRunner`/`FakeSession` to trigger GPU failure/NaN hooks whenever `backend.is_gpu()` (instead of `backend == EpBackend::DirectMl`) and update existing assertions to compare against `EpBackend::platform_gpu()` and `ExecutionDevice::platform_gpu()`. Add three new tests:

```rust
#[test]
fn test_platform_gpu_helpers_match_target_os() {
    #[cfg(target_os = "macos")]
    {
        assert_eq!(ExecutionDevice::platform_gpu(), ExecutionDevice::CoreMl);
        assert_eq!(EpBackend::platform_gpu(), EpBackend::CoreMl);
    }
    #[cfg(target_os = "windows")]
    {
        assert_eq!(ExecutionDevice::platform_gpu(), ExecutionDevice::DirectMl);
        assert_eq!(EpBackend::platform_gpu(), EpBackend::DirectMl);
    }
    assert!(ExecutionDevice::DirectMl.is_gpu());
    assert!(ExecutionDevice::CoreMl.is_gpu());
    assert!(!ExecutionDevice::CpuForced.is_gpu());
    assert!(!ExecutionDevice::CpuFallback("err".into()).is_gpu());
    assert!(EpBackend::DirectMl.is_gpu());
    assert!(EpBackend::CoreMl.is_gpu());
    assert!(!EpBackend::Cpu.is_gpu());
}

#[test]
fn test_per_model_force_cpu_policy_isolates_single_model() {
    // Configure ModelEpPolicy::ForceCpu on ModelId::BiRefNet only; fail_all_dml = false.
    // Assert segment() invokes BiRefNet only on EpBackend::Cpu without emitting DeviceChanged,
    // while reconstruct_full() invokes MoGe2 on EpBackend::platform_gpu() and reports ExecutionDevice::platform_gpu().
}

#[test]
fn test_unsupported_os_gpu_backend_returns_runtime_error() {
    // Using OrtSessionRunner::default() with an existing temp dummy file:
    // On macOS, request EpBackend::DirectMl -> expect Err(InferError::Runtime(_)).
    // On Windows, request EpBackend::CoreMl -> expect Err(InferError::Runtime(_)).
}
```

- [ ] **Step 3: Run tests to verify compilation fails before implementation**

Run: `cargo test -p splat-infer --manifest-path desktop/Cargo.toml`
Expected: FAIL (missing `CoreMl`, `platform_gpu`, `is_gpu`, `ModelEpPolicy`, `with_model_policy`).

- [ ] **Step 4: Implement CoreML EP and cross-platform enums in `desktop/crates/splat-infer/src/session.rs` and `lib.rs`**

1. Add `ExecutionDevice::CoreMl` and implement:
   - `pub fn platform_gpu() -> Self` (`DirectMl` on Windows, `CoreMl` on macOS, `CpuForced` elsewhere).
   - `pub fn is_gpu(&self) -> bool` (`matches!(self, Self::DirectMl | Self::CoreMl)`).
2. Add `EpBackend::CoreMl` and implement:
   - `pub fn platform_gpu() -> Self` (`DirectMl` on Windows, `CoreMl` on macOS, `Cpu` elsewhere).
   - `pub fn is_gpu(self) -> bool` (`matches!(self, Self::DirectMl | Self::CoreMl)`).
3. Define `pub enum ModelEpPolicy { #[default] GpuWithCpuFallback, ForceCpu }` and `pub type LamaEpPolicy = ModelEpPolicy;` and re-export `ModelEpPolicy` in `lib.rs`.
4. Add optional `coreml_cache_dir: Option<PathBuf>` field to `OrtSessionRunner` with `pub fn with_coreml_cache_dir(cache_dir: PathBuf) -> Self` (keeping `Default`).
5. In `OrtSessionRunner::open_session`:
   - `EpBackend::DirectMl`: under `#[cfg(target_os = "windows")]`, keep existing `ep::DirectML` builder + `.with_memory_pattern(false)`. Under `#[cfg(not(target_os = "windows"))]`, return `Err(InferError::Runtime("DirectML EP is only supported on Windows".to_string()))`.
   - `EpBackend::CoreMl`: under `#[cfg(target_os = "macos")]`, inspect the exact `ort 2.0.0-rc.15` `ep::CoreML` builder API (in `~/.cargo/registry/src/index.crates.io-*/ort-2.0.0-rc.15/src/ep/coreml.rs` once fetched), configure `ComputeUnits::All`, `ModelFormat::MLProgram`, and (if supported by `rc.15` and `coreml_cache_dir` is set) `.with_model_cache_dir(...)` after `fs::create_dir_all`, then `.build().error_on_failure()` and register via `.with_execution_providers([coreml])`. Under `#[cfg(not(target_os = "macos"))]`, return `Err(InferError::Runtime("CoreML EP is only supported on macOS".to_string()))`.
   - `EpBackend::Cpu`: unchanged.

- [ ] **Step 5: Generalize `InferenceEngine` in `desktop/crates/splat-infer/src/pipeline.rs`**

1. Store per-model policies on `InferenceEngine` (`birefnet_policy`, `lama_policy`, `moge2_policy`, initialized from `default_platform_policies()`, initially all `ModelEpPolicy::GpuWithCpuFallback`).
2. Add `pub fn with_model_policy(mut self, model: ModelId, policy: ModelEpPolicy) -> Self` and keep `pub fn with_lama_policy(self, policy: LamaEpPolicy) -> Self` delegating to it.
3. In `InferenceEngine::new(store)`: pass `OrtSessionRunner::with_coreml_cache_dir(store.data_dir().join("coreml-cache"))` on macOS (or pass `OrtSessionRunner::default()` on non-macOS).
4. Update `initial_device(&self)` to return `ExecutionDevice::platform_gpu()` for `ComputeDevice::Auto`, and update `backend_for(device)` to map `CoreMl => EpBackend::CoreMl`.
5. Generalize all fallback guards (`run_stage_with_fallback`, `open_moge_session`, `predict_moge_with_sess`, `run_lama_inpaint`) from `== EpBackend::DirectMl` / `matches!(device, DirectMl)` to `.is_gpu()`.
6. Respect `self.policy_for(model)`: when `ModelEpPolicy::ForceCpu` is set for `BiRefNet`, `LaMa`, or `MoGe2`, open that stage directly on `EpBackend::Cpu` without changing `device` to `CpuFallback`.
7. Update `test_live_onnx_pipeline_on_example_webp` in `tests/fallback_and_cancel.rs` to use `EpBackend::platform_gpu()` and `ExecutionDevice::platform_gpu()`, and add a second `#[ignore]` test `test_live_coreml_vs_cpu_benchmark` (gated `#[cfg(target_os = "macos")]`) that times `segment`, `reconstruct_layered`, and `reconstruct_full` under `ComputeDevice::Auto` (CoreML) and `ComputeDevice::Cpu` and prints a side-by-side timing table.

- [ ] **Step 6: Run `splat-infer` tests and clippy**

Run: `cargo test -p splat-infer --manifest-path desktop/Cargo.toml && cargo clippy -p splat-infer --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS (all unit/integration tests green, 0 warnings).

- [ ] **Step 7: Sync `docs/kb/` and commit**

Update the `splat-infer` bullet in `docs/kb/tools.md` and `docs/kb/decisions.md` to record CoreML EP + per-model `ModelEpPolicy`, then commit:
```bash
git add desktop/crates/splat-infer/ desktop/Cargo.lock docs/kb/tools.md docs/kb/decisions.md
git commit -m "feat(desktop): add CoreML EP and cross-platform accelerator abstraction in splat-infer"
```

---

### Task 2: Platform-Split `splat-video` with Native macOS AVFoundation H.264 `.mp4` Writer

**Files:**
- Modify: `desktop/crates/splat-video/Cargo.toml:7-16`
- Create: `desktop/crates/splat-video/build.rs`
- Create: `desktop/crates/splat-video/src/avf_writer.m`
- Create: `desktop/crates/splat-video/src/avf_writer.rs`
- Modify: `desktop/crates/splat-video/src/lib.rs:1-136`
- Modify: `desktop/crates/splat-video/src/mf_writer.rs:51-77,366-417`
- Modify: `desktop/crates/splat-video/tests/orbit_and_encode.rs:8-11,96-245`
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`

**Interfaces:**
- Consumes: `splat_core::PackedScene`, `splat_render::{CameraState, SplatRenderer, fit_scale, max_tilt_angle}`
- Produces:
  - Unchanged public API on all platforms: `VideoConfig`, `VideoError` (retaining `MediaFeaturePackMissing(String)`), `export_loop_mp4`, `encode_rgba_frames_to_mp4`, `export_video_size`, `loop_orbit_angles`
  - Windows-only public export: `#[cfg(target_os = "windows")] pub use mf_writer::map_mf_hresult;`
  - Shared temp path convention: `temp_mp4_path(out_path)` -> `<parent>/<stem>.tmp.mp4` (same directory, `.mp4` suffix required by `AVAssetWriter`)
  - macOS internal C ABI (`avf_writer.m` <-> `avf_writer.rs`):
    - `splat_avf_writer_create(path_utf8, width, height, fps, bitrate, err_buf, err_buf_len) -> *mut SplatAvfWriter`
    - `splat_avf_writer_write_rgba(writer, rgba, rgba_len, err_buf, err_buf_len) -> c_int`
    - `splat_avf_writer_finish(writer, err_buf, err_buf_len) -> c_int`
    - `splat_avf_writer_destroy(writer)`
    - `splat_avf_decode_first_frame_rgba(path_utf8, out_rgba, out_rgba_len, out_w, out_h, err_buf, err_buf_len) -> c_int` (used by unit test)

- [ ] **Step 1: Update `desktop/crates/splat-video/Cargo.toml` and create `build.rs`**

In `Cargo.toml`:
- Move `windows = { version = "0.62", ... }` under `[target.'cfg(target_os = "windows")'.dependencies]`.
- Add `[target.'cfg(target_os = "macos")'.build-dependencies]` with `cc = "1"`.

In `build.rs`:
- Check `std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")` (never `#[cfg(target_os = "macos")]`, so Windows cross-checks don't invoke `cc`).
- Emit `cargo:rerun-if-changed=src/avf_writer.m`.
- Compile `src/avf_writer.m` with `cc::Build::new().file("src/avf_writer.m").flag("-fobjc-arc").warnings(true).compile("splat_avf_writer")`.
- Emit `cargo:rustc-link-lib=framework=AVFoundation`, `CoreMedia`, `CoreVideo`, and `Foundation`.

- [ ] **Step 2: Write failing macOS round-trip, stride, and cancel-drop tests**

1. In `desktop/crates/splat-video/tests/orbit_and_encode.rs`:
   - Gate `map_mf_hresult` import and `test_mf_missing_codec_maps_to_media_feature_pack_error` with `#[cfg(target_os = "windows")]`.
   - Update temp-file path assertions from `orbit.mp4.tmp`, `cancelled.mp4.tmp`, `loop.mp4.tmp` to `orbit.tmp.mp4`, `cancelled.tmp.mp4`, `loop.tmp.mp4`.
2. Plan unit tests inside `desktop/crates/splat-video/src/avf_writer.rs` (`#[cfg(test)]`):
   - `test_avf_roundtrip_upright_and_rgb_not_swapped`: encode 6 frames at `64×64` AND 6 frames at non-64-aligned even `70×54` (top-left quadrant `(255, 0, 0)`, bottom-right quadrant `(0, 0, 255)`, elsewhere `(20, 20, 20)`), decode frame 0 via `splat_avf_decode_first_frame_rgba`, assert top-left `(8, 8)` has `R > 180 && B < 60` and bottom-right `(w - 8, h - 8)` has `B > 180 && R < 60`.
   - `test_avf_writer_drop_without_finish_cancels_cleanly`: open `AvfH264Writer` under `TempFileGuard`, write 1 frame, drop without calling `finish()`, and assert the `.tmp.mp4` file is deleted cleanly with no panic or leaked handle.

- [ ] **Step 3: Refactor shared writer lifecycle into `desktop/crates/splat-video/src/lib.rs` and slim `mf_writer.rs`**

1. Move `temp_mp4_path`, `TempFileGuard`, `validate_dimensions_and_config`, and `encode_rgba_frames_to_mp4` into `lib.rs` (changing `temp_mp4_path` to produce `<parent>/<stem>.tmp.mp4`, e.g., `orbit.mp4` -> `orbit.tmp.mp4`).
2. Gate `#[cfg(target_os = "windows")] pub mod mf_writer;`, `#[cfg(target_os = "windows")] pub use mf_writer::map_mf_hresult;`, and `#[cfg(target_os = "macos")] mod avf_writer;`.
3. Select `PlatformH264Writer` by `#[cfg(target_os = ...)]` (`MfH264Writer` on Windows, `AvfH264Writer` on macOS, clear `VideoError::Encode` stub on other targets) and use it in both `export_loop_mp4` and `encode_rgba_frames_to_mp4`.
4. Update `mf_writer.rs` to import `validate_dimensions_and_config` (and `TempFileGuard` in tests) from `crate`, keeping all COM/MF encoding logic identical.

- [ ] **Step 4: Implement `desktop/crates/splat-video/src/avf_writer.m` and `desktop/crates/splat-video/src/avf_writer.rs`**

In `avf_writer.m` (Objective-C with ARC):
- Wrap every C-ABI entry point in `@autoreleasepool { @try { ... } @catch (NSException *ex) { copy_err(...); return ...; } }` so Objective-C exceptions never unwind into Rust.
- `splat_avf_writer_create`:
  - Remove pre-existing file at `outputURL` if present; construct `AVAssetWriter` with `AVFileTypeMPEG4`.
  - Configure `AVAssetWriterInput` (`AVMediaTypeVideo`) with `AVVideoCodecKey: AVVideoCodecTypeH264`, `AVVideoWidthKey`, `AVVideoHeightKey`, `AVVideoCompressionPropertiesKey: @{ AVVideoAverageBitRateKey: @(bitrate), AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel, AVVideoMaxKeyFrameIntervalKey: @(fps) }`, and `expectsMediaDataInRealTime = NO`.
  - Attach `AVAssetWriterInputPixelBufferAdaptor` with `kCVPixelFormatType_32BGRA`, width, height.
  - Call `[writer startWriting]` and `[writer startSessionAtSourceTime:kCMTimeZero]`.
- `splat_avf_writer_write_rgba`:
  - Validate `rgba_len == (size_t)width * (size_t)height * 4`.
  - Poll `videoInput.isReadyForMoreMediaData` in 1 ms sleeps while `writer.status == AVAssetWriterStatusWriting` (bounded timeout, e.g., 10 s) before failing with `writer.error`.
  - Obtain `CVPixelBufferRef` from `adaptor.pixelBufferPool` (fallback `CVPixelBufferCreate` if pool is `NULL`), lock base address, convert top-down `RGBA8 -> BGRA8` (`dst[0]=src[2], dst[1]=src[1], dst[2]=src[0], dst[3]=255`) **row-by-row using `CVPixelBufferGetBytesPerRow(pb)`**, unlock, append at `CMTimeMake(frame_index, (int32_t)fps)`, release pixel buffer, increment `frame_index`.
- `splat_avf_writer_finish`:
  - Mark `finished = true`, `[videoInput markAsFinished]`, await `[writer finishWritingWithCompletionHandler:...]` on a `dispatch_semaphore_t`, return error if `writer.status != AVAssetWriterStatusCompleted`.
- `splat_avf_writer_destroy`:
  - If `!finished && writer.status == AVAssetWriterStatusWriting`, call `[writer cancelWriting]`. Release bridged objects and free struct.
- `splat_avf_decode_first_frame_rgba`:
  - Open `AVURLAsset` + `AVAssetReader` + `AVAssetReaderTrackOutput` requesting `kCVPixelFormatType_32BGRA`, read first video `CMSampleBufferRef`, lock its `CVImageBufferRef`, copy `BGRA8 -> RGBA8` row-by-row respecting `CVPixelBufferGetBytesPerRow`, and return width/height.

In `avf_writer.rs`:
- Wrap `*mut SplatAvfWriter` in `pub(crate) struct AvfH264Writer`, `unsafe impl Send for AvfH264Writer {}`, implement `new`, `write_rgba_frame`, `finish`, and `Drop` (calling `splat_avf_writer_destroy`).
- Include the `test_avf_roundtrip_upright_and_rgb_not_swapped` (`64×64` + `70×54`) and `test_avf_writer_drop_without_finish_cancels_cleanly` tests.

- [ ] **Step 5: Run `splat-video` tests and clippy on macOS**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml -- --nocapture && cargo clippy -p splat-video --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS — `test_avf_roundtrip_upright_and_rgb_not_swapped` (both `64×64` and `70×54`), `test_avf_writer_drop_without_finish_cancels_cleanly`, `test_mf_encodes_valid_ftyp_mp4_from_synthetic_frames`, and `test_export_loop_mp4_with_renderer_and_cancel_cleanup` (headless Metal + AVFoundation) all pass with 0 warnings.

- [ ] **Step 6: Sync `docs/kb/` and commit**

Update the `splat-video` bullets in `docs/kb/tools.md` and `docs/kb/decisions.md` to document the platform-split AVFoundation/VideoToolbox H.264 writer and `<stem>.tmp.mp4` temp-file convention, then commit:
```bash
git add desktop/crates/splat-video/ desktop/Cargo.lock docs/kb/tools.md docs/kb/decisions.md
git commit -m "feat(desktop): add native macOS AVFoundation H.264 MP4 writer in splat-video"
```

---

### Task 3: Metal Adapter Preference, `.app` Bundle Manifest Resolution & macOS UI Polish (`splat-models`, `splat-app`)

**Files:**
- Modify: `desktop/crates/splat-models/src/manifest.rs:80-97`
- Modify: `desktop/crates/splat-models/src/store.rs:50-56`
- Modify: `desktop/crates/splat-app/src/lib.rs:1-15`
- Modify: `desktop/crates/splat-app/src/state.rs:235-245,550-565,895-905`
- Modify: `desktop/crates/splat-app/src/worker.rs:54-97,190-200,763-779`
- Modify: `desktop/crates/splat-app/src/ui.rs:308-343,1065-1075,1748-1775`
- Modify: `desktop/crates/splat-app/tests/mask_canvas.rs:687-782`
- Modify: `docs/kb/tools.md`

**Interfaces:**
- Consumes: `splat_infer::ExecutionDevice::{DirectMl, CoreMl, CpuForced, CpuFallback, platform_gpu}` (from Task 1)
- Produces:
  - `splat_app::worker::resolve_manifest_dir_from_exe(exe_dir: &Path) -> Option<PathBuf>`
  - `splat_app::ui::device_badge_copy(device: &ExecutionDevice) -> (egui::Color32, String, String)`
  - Metal-first `select_preferred_adapter` (`Metal | Dx12 => 0`, `Vulkan => 1`, `_ => 2`)

- [ ] **Step 1: Write failing tests for bundle manifest lookup and macOS device badges**

1. In `desktop/crates/splat-app/src/worker.rs` (`#[cfg(test)]`):
   - `resolve_manifest_dir_prefers_sibling_then_macos_bundle_resources`: create temp trees mimicking (a) Windows/standalone `bin/manifest.json`, (b) macOS `Splat Studio.app/Contents/MacOS/` + `Contents/Resources/manifest.json`, and (c) empty dir; assert exact resolved paths and `None`.
2. In `desktop/crates/splat-app/tests/mask_canvas.rs`:
   - Update `test_manual_compute_device_selection_propagates_to_commands_and_config_events` to assert `ExecutionDevice::platform_gpu()` instead of hardcoded `ExecutionDevice::DirectMl`.
   - Add `test_device_badge_copy_covers_coreml_directml_and_fallbacks`: assert `device_badge_copy(&ExecutionDevice::CoreMl)` returns emerald + `"GPU: CoreML"` + tooltip mentioning CoreML; `DirectMl` returns `"GPU: DirectML"`; `CpuForced` returns `"CPU only (manual)"`; `CpuFallback("reason")` returns platform-appropriate fallback label and includes `"reason"` in tooltip.

- [ ] **Step 2: Run `splat-app` tests to verify failure before implementation**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml`
Expected: FAIL (missing `resolve_manifest_dir_from_exe`, `device_badge_copy`, and `AppState::new().device` mismatch on macOS).

- [ ] **Step 3: Implement bundle resolution, Metal adapter ranking, and platform device copy**

1. `desktop/crates/splat-models/src/{manifest.rs,store.rs}` and `splat-app/src/{lib.rs,worker.rs}`: update doc comments to list both `%LOCALAPPDATA%\SplatStudio` (Windows) and `~/Library/Application Support/SplatStudio` (macOS), and GPU acceleration (DirectML / CoreML).
2. `desktop/crates/splat-app/src/state.rs`: replace hardcoded `ExecutionDevice::DirectMl` in `AppState::new()`, `ModelsChecked` handler, and `initial_execution_device()` with `ExecutionDevice::platform_gpu()`.
3. `desktop/crates/splat-app/src/worker.rs`:
   - Add `pub fn resolve_manifest_dir_from_exe(exe_dir: &Path) -> Option<PathBuf>`:
     1. Check `exe_dir.join("manifest.json").is_file()` -> `Some(exe_dir.to_path_buf())`.
     2. Check `exe_dir.parent().map(|p| p.join("Resources"))` for `manifest.json` -> `Some(resources_dir)`.
     3. Return `None`.
   - Call `resolve_manifest_dir_from_exe` in `resolve_storage_paths()`, and update the missing-manifest error string to `"Could not locate manifest.json next to executable, in app bundle Resources/, or in desktop/installer/."`.
4. `desktop/crates/splat-app/src/ui.rs`:
   - Add `pub fn device_badge_copy(device: &ExecutionDevice) -> (Color32, String, String)` handling `DirectMl`, `CoreMl`, `CpuForced`, and `CpuFallback(reason)` (with `"CPU fallback — CoreML unavailable"` on `#[cfg(target_os = "macos")]`, `"CPU fallback — DirectML unavailable"` on `#[cfg(target_os = "windows")]`, `"CPU fallback — GPU unavailable"` elsewhere), and call it from `render_device_badge`.
   - Update `select_preferred_adapter`: rank `wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0`, `wgpu::Backend::Vulkan => 1`, `_ => 2`, and update error message to `"No compatible Metal, DX12, Vulkan, or fallback wgpu adapter found"`.
   - Update line 1068 comment to `// Ctrl+Z (Windows) / Cmd+Z (macOS) undo shortcut while mask editor is active and idle`.
   - Confirm `rfd = { version = "0.18", default-features = false }` compiles cleanly on macOS with no extra features.

- [ ] **Step 4: Run `splat-app` and `splat-models` tests and clippy**

Run: `cargo test -p splat-models -p splat-app --manifest-path desktop/Cargo.toml && cargo clippy -p splat-models -p splat-app --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS (all tests green, 0 warnings).

- [ ] **Step 5: Sync `docs/kb/` and commit**

Update `splat-app` / `splat-render` / `splat-models` bullets in `docs/kb/tools.md` to document Metal preference, macOS `.app` `Contents/Resources/manifest.json` lookup, `~/Library/Application Support/SplatStudio/`, and CoreML UI badge, then commit:
```bash
git add desktop/crates/splat-models/ desktop/crates/splat-app/ docs/kb/tools.md
git commit -m "feat(desktop): add Metal adapter preference, macOS .app manifest lookup, and CoreML UI badge"
```

---

### Task 4: macOS `.app` Bundle & `.dmg` Packaging (`desktop/installer/build_dmg.sh` + `.gitignore`)

**Files:**
- Modify: `.gitignore:24-27`
- Create: `desktop/installer/build_dmg.sh`
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`

**Interfaces:**
- Consumes: `desktop/Cargo.toml` (`[workspace.package] version`), `desktop/installer/manifest.json`, release binary `desktop/target/aarch64-apple-darwin/release/splat-studio`
- Produces:
  - Executable script `desktop/installer/build_dmg.sh` supporting `--skip-build`, `--version <semver>`, `--manifest-path <path>`, `--skip-sign`, `-h/--help`
  - Packaged artifact `desktop/installer/SplatStudio-<version>-arm64.dmg` (`< 50 MB`, gitignored) containing `Splat Studio.app` (with `Contents/Info.plist`, `Contents/MacOS/splat-studio`, `Contents/Resources/manifest.json`, optional `Contents/Frameworks/libonnxruntime*.dylib`) + `Applications -> /Applications` symlink

- [ ] **Step 1: Update `.gitignore`**

Append under `desktop/installer/*.exe`:
```gitignore
desktop/installer/*.dmg
desktop/installer/*.app/
```

- [ ] **Step 2: Create `desktop/installer/build_dmg.sh` (`chmod +x`)**

Implement `#!/usr/bin/env bash` (`set -euo pipefail`) with:
1. CLI parsing: `--skip-build`, `--version <semver>`, `--manifest-path <path>` (default `$INSTALLER_DIR/manifest.json`), `--skip-sign`, `-h|--help`.
2. Platform/tool checks: require `uname -s == Darwin`, `hdiutil`, `plutil`, `codesign` (unless `--skip-sign`), `cargo` (unless `--skip-build`).
3. Version parsing from `[workspace.package]` in `desktop/Cargo.toml` when `--version` is empty.
4. Build step (unless `--skip-build`):
   `MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path "$DESKTOP_DIR/Cargo.toml"`
5. Verify release binary exists and is `arm64` (`lipo -archs "$BIN_PATH"` contains `arm64`).
6. Create temp staging dir with `mktemp -d` and `trap 'rm -rf "$STAGE_ROOT"' EXIT`.
7. Assemble `Splat Studio.app`:
   - `Contents/Info.plist` with `CFBundleName = "Splat Studio"`, `CFBundleDisplayName = "Splat Studio"`, `CFBundleIdentifier = "com.splatstudio.desktop"`, `CFBundleExecutable = "splat-studio"`, `CFBundleShortVersionString = "$VERSION"`, `CFBundleVersion = "$VERSION"`, `CFBundlePackageType = "APPL"`, `LSMinimumSystemVersion = "13.0"`, `NSHighResolutionCapable = true`; verify via `plutil -lint`.
   - `Contents/MacOS/splat-studio` (`chmod +x`).
   - `Contents/Resources/manifest.json` copied from `$MANIFEST_PATH`.
   - If any `libonnxruntime*.dylib` exists in `desktop/target/aarch64-apple-darwin/release/`, copy into `Contents/Frameworks/` and fix rpath via `install_name_tool -add_rpath "@executable_path/../Frameworks"` (and `-id "@rpath/<name>"`); otherwise log that ORT is statically linked and omit `Frameworks/`.
8. Unless `--skip-sign`, run `codesign --force --deep --sign - "$APP_DIR"` and `codesign --verify --deep --strict "$APP_DIR"`.
9. Stage `Splat Studio.app` + `ln -s /Applications "$DMG_STAGE/Applications"`.
10. Build `desktop/installer/SplatStudio-$VERSION-arm64.dmg` via `hdiutil create -volname "Splat Studio" -srcfolder "$DMG_STAGE" -ov -format UDZO "$OUT_DMG"`.
11. Assert `.dmg` size `< 52428800` bytes (50 MB) and print human-readable MB + exact byte count.

- [ ] **Step 3: Validate `build_dmg.sh` syntax and end-to-end packaging on Apple Silicon**

Run:
```bash
bash -n desktop/installer/build_dmg.sh
./desktop/installer/build_dmg.sh --help
./desktop/installer/build_dmg.sh
```
Expected: `build_dmg.sh` exits 0, produces `desktop/installer/SplatStudio-0.1.0-arm64.dmg` strictly under 50 MB, passes `plutil -lint` and `codesign --verify --deep --strict`.

Verify DMG mount contents (attach read-only, check `Splat Studio.app/Contents/Resources/manifest.json` and `Applications` symlink, detach):
```bash
MOUNT_DIR="$(mktemp -d)"
hdiutil attach desktop/installer/SplatStudio-0.1.0-arm64.dmg -nobrowse -readonly -mountpoint "$MOUNT_DIR"
test -x "$MOUNT_DIR/Splat Studio.app/Contents/MacOS/splat-studio"
test -f "$MOUNT_DIR/Splat Studio.app/Contents/Resources/manifest.json"
test -L "$MOUNT_DIR/Applications"
codesign --verify --deep --strict "$MOUNT_DIR/Splat Studio.app"
hdiutil detach "$MOUNT_DIR"
rmdir "$MOUNT_DIR"
```
Expected: all assertions pass cleanly.

- [ ] **Step 4: Sync `docs/kb/` and commit**

Document `build_dmg.sh`, `.app` bundle layout, ad-hoc signing, and the `< 50 MB` `.dmg` size gate in `docs/kb/tools.md` and `docs/kb/decisions.md`, then commit:
```bash
git add .gitignore desktop/installer/build_dmg.sh docs/kb/tools.md docs/kb/decisions.md
git commit -m "feat(desktop): add macOS Apple Silicon .app and .dmg packaging script"
```

---

### Task 5: Full Cross-Platform Quality Gates, Live CoreML Benchmark & Policy Verification

**Files:**
- Potentially modify (only if live benchmark reveals a CoreML regression on a specific model): `desktop/crates/splat-infer/src/pipeline.rs` (`default_platform_policies()`)
- Modify: `docs/kb/decisions.md` (if per-model policy tuned), `docs/kb/run-history.md`

**Interfaces:**
- Consumes: Tasks 1–4 deliverables
- Produces: Verified macOS quality gates, verified Windows cross-check, recorded CoreML vs. CPU timings & parity metrics (when local ONNX models are available)

- [ ] **Step 1: Run full workspace Rust quality gates on Apple Silicon**

Run:
```bash
cargo fmt --manifest-path desktop/Cargo.toml --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```
Expected: PASS across all 6 crates (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`).

- [ ] **Step 2: Run Windows cross-compilation check (`x86_64-pc-windows-msvc`)**

Run:
```bash
cargo check --workspace --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml
```
Expected: PASS with 0 errors (verifies Windows-gated `DirectML`, `mf_writer`, `map_mf_hresult`, and `ui.rs` compile cleanly; if `ort-sys` / native C++ build script blocks cross-check on macOS, record the exact blocker and run `cargo check -p splat-core -p splat-models -p splat-render -p splat-video --target x86_64-pc-windows-msvc` for the crates that cross-check cleanly).

- [ ] **Step 3: Run live ONNX CoreML parity & benchmark (if models are present locally)**

Check for `models/onnx/{birefnet,lama,moge2}.onnx` (or `~/Library/Application Support/SplatStudio/models/`) and golden fixtures in `desktop/crates/splat-core/tests/fixtures/`. If present, run:
```bash
cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture
```
Expected:
- BiRefNet IoU `>= 0.98`, MoGe-2 `med_rel_err <= 0.02`, `mean_normal_cos >= 0.98`, all outputs finite.
- Record CoreML vs. forced CPU timings for BiRefNet, LaMa, and MoGe-2.
- If any individual model is materially slower or unstable on CoreML compared to CPU EP, update `default_platform_policies()` in `desktop/crates/splat-infer/src/pipeline.rs` for `#[cfg(target_os = "macos")]`, re-run Step 1 + Step 3, and rebuild the `.dmg` with `./desktop/installer/build_dmg.sh`.
- If `models/onnx/` is absent locally (gitignored), explicitly report that live CoreML parity/benchmark was skipped pending model download and provide the exact command to run once downloaded.

- [ ] **Step 4: Commit any policy tuning (if changed)**

If `pipeline.rs` was tuned based on live benchmarks, update `docs/kb/decisions.md` with the observed timings/rationale and commit before proceeding to Task 6.

---

### Task 6: Shipping Documentation, Knowledge Base Sync & Run History

**Files:**
- Modify: `docs/desktop-build-and-ship.md`
- Modify: `README.md`
- Modify: `docs/kb/README.md`
- Modify: `docs/kb/tools.md`
- Modify: `docs/kb/decisions.md`
- Modify: `docs/kb/run-history.md`

**Interfaces:**
- Consumes: Exact observed `.dmg` size, toolchain commands, and test/benchmark results from Tasks 1–5
- Produces: Fully synced user, shipping, and KB docs verified against `HEAD`

- [ ] **Step 1: Update `docs/desktop-build-and-ship.md`**

Expand from Windows-only to Windows x64 + macOS Apple Silicon (`arm64`):
- Add Apple Silicon macOS build prerequisites (`aarch64-apple-darwin` Rust toolchain, Xcode Command Line Tools, macOS 13.0+ deployment target).
- Document `desktop/installer/build_dmg.sh` flags (`--skip-build`, `--version`, `--manifest-path`, `--skip-sign`), `.app` bundle layout (`Contents/Resources/manifest.json`), `~/Library/Application Support/SplatStudio/{models,config.json}`, and `< 50 MB` `.dmg` size ceiling.
- Document CoreML behavior, automatic CPU fallback, manual **CPU Only** toggle, and unsigned macOS Gatekeeper first-launch instructions (`Right-click → Open`, `System Settings → Privacy & Security → Open Anyway`, and `xattr -dr com.apple.quarantine "/Applications/Splat Studio.app"`).
- Add the Apple Silicon clean-profile pre-ship verification checklist (matching spec §6 step 3).

- [ ] **Step 2: Update `README.md`**

Update top-level description and Option A ("Standalone Native Desktop App (`desktop/`)") to cover both Windows x64 (`SplatStudio-Setup-<version>-x64.exe`, DirectML, Media Foundation) and macOS Apple Silicon (`SplatStudio-<version>-arm64.dmg`, CoreML, Metal, AVFoundation/VideoToolbox) with build commands for both.

- [ ] **Step 3: Refresh `docs/kb/{README,tools,decisions,run-history}.md`**

- Append a dated verification entry to `docs/kb/run-history.md` with exact commands run, test counts, `.dmg` size, and any live CoreML benchmark numbers.
- Ensure `docs/kb/README.md` quick commands include macOS `.dmg` build and Rust quality gates.
- Refresh `Verified against: <commit>` across updated `docs/kb/*.md` files.

- [ ] **Step 4: Run final verification & commit**

Run:
```bash
git status --short
cargo fmt --manifest-path desktop/Cargo.toml --check
```
Then commit:
```bash
git add docs/desktop-build-and-ship.md docs/kb/ README.md
git commit -m "docs: document macOS Apple Silicon desktop port, build_dmg.sh, and verification history"
```
