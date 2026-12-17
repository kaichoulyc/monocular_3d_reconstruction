# Splat Studio Desktop — macOS Apple Silicon Port Design

Date: 2026-12-17  
Status: Draft (awaiting user approval)  
Target: Apple Silicon Macs (`aarch64-apple-darwin`, M1–M4, macOS 13.0+)  
Distribution: Self-contained `.dmg` (`SplatStudio-<version>-arm64.dmg`)

---

## 1. Intent & Why

Splat Studio already ships a standalone native Rust desktop application (`desktop/`) for Windows x64 with zero end-user prerequisites (no Python, Node.js, CUDA toolkit, or `ffmpeg`). Most of the workspace (`splat-core`, `splat-models`, `splat-render`, and the `eframe`/`egui` UI) is already cross-platform, including native Apple Metal rendering via `wgpu`.

This project adapts `desktop/` to run natively on **Apple Silicon Macs (M1, M2, M3, M4)** with **Full Native Mac Parity** alongside the existing Windows x64 build, packaged as a standard drag-to-Applications **`.dmg`**. One `aarch64-apple-darwin` build covers the entire M-series lineup because M1–M4 share the same ARM64 architecture, Metal graphics stack, CoreML runtime, and VideoToolbox H.264 hardware encoder.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Single cross-platform Rust workspace (`desktop/`):** Compile, lint, and test cleanly on both `x86_64-pc-windows-msvc` and `aarch64-apple-darwin` without regressing Windows functionality, tests, or NSIS packaging.
- **Native Apple Silicon AI inference (`splat-infer`):** Enable ONNX Runtime's **CoreML** execution provider (`ort` `coreml` feature) on macOS with the same automatic per-stage CPU EP fallback, raw tensor finiteness validation, sequential single-session memory discipline, and manual **CPU Only** toggle already implemented for DirectML on Windows.
- **Native macOS H.264 `.mp4` loop video export (`splat-video`):** Implement a native macOS **AVFoundation / VideoToolbox** H.264 `.mp4` writer (`AVAssetWriter` + `AVAssetWriterInputPixelBufferAdaptor`) matching Windows Media Foundation behavior: upright top-down orientation, intact RGB channel order, even dimensions `<= 1280px`, atomic temp-file write + rename, progress callbacks, and cooperative cancellation.
- **Native Metal 3D viewport & macOS app UX (`splat-render`, `splat-app`):** Prefer the `wgpu::Backend::Metal` adapter on macOS, resolve `manifest.json` from a standard macOS `.app` bundle (`Contents/Resources/manifest.json`), store user models and `config.json` in `~/Library/Application Support/SplatStudio/`, and show accurate platform device badges/tooltips.
- **Reuse existing ONNX models:** Use the exact same three FP32 opset-17 ONNX files (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`, ~2.30 GiB total, same SHA-256 checksums, same Google Drive / mirror manifest and offline folder import).
- **Self-contained `.dmg` packaging (`desktop/installer/build_dmg.sh`):** Build `Splat Studio.app` inside `desktop/installer/SplatStudio-<version>-arm64.dmg` using built-in macOS tools (`hdiutil`, `codesign`), keeping the same manifest privacy workflow (`manifest.local.json` gitignored, `--use-example-manifest` for smoke builds).

### Non-Goals
- Intel Mac (`x86_64-apple-darwin`) or Universal2 fat binaries.
- Apple Developer ID code signing, hardened runtime notarization, or Mac App Store sandboxing (unsigned / ad-hoc signed `.app` + `.dmg` for now, with Gatekeeper first-run instructions mirroring the Windows SmartScreen docs; Developer ID signing can be layered onto `build_dmg.sh` later without code changes).
- Linux desktop packaging or Linux video encoding (clean `#[cfg(target_os = ...)]` boundaries keep future Linux support straightforward, but Linux is out of scope).
- Re-exporting ONNX weights or modifying `splat-core` numerical parity with Python `splat_studio/`.
- Automated GitHub Actions macOS CI workflows (local build script on the user's Apple Silicon Mac is the primary build path; the script will be non-interactive so it remains CI-ready if added later).

### Anti-Goals
- Breaking or degrading Windows builds, DirectML acceleration, Media Foundation MP4 encoding, or `build_installer.ps1`.
- Requiring end users to install Homebrew, `ffmpeg`, Python, Rosetta 2, or Xcode Command Line Tools.
- Producing corrupted/NaN 3D splats or hanging silently if CoreML fails on dynamic shapes or unsupported ops in BiRefNet, LaMa, or MoGe-2 (must validate finiteness and fall back cleanly to CPU EP).
- Exporting vertically flipped or R/B-swapped `.mp4` videos on macOS.

---

## 3. Constraints

- **Target platform (Our call):** `aarch64-apple-darwin`, minimum **macOS 13.0 (Ventura)** (`MACOSX_DEPLOYMENT_TARGET=13.0` / `LSMinimumSystemVersion = 13.0`), where CoreML `MLProgram`, modern Metal, and `AVAssetWriter` H.264 hardware encoding are universally supported across M1–M4 Macs.
- **Two-machine development/verification split:**
  - The current workspace machine is Windows x64. Cross-platform crate refactoring and Windows quality gates (`cargo fmt`, `cargo clippy`, `cargo test`, `build_installer.ps1`) can be developed and verified on Windows.
  - macOS compilation, linking against Apple system frameworks (`CoreML`, `AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`), CoreML parity/speed testing against the three `.onnx` models, AVFoundation round-trip video tests, Retina HiDPI UI verification, and `.dmg` creation **must** run on an Apple Silicon Mac (with Rust `aarch64-apple-darwin` toolchain and Xcode Command Line Tools installed).
- **Manifest privacy:** Real Google Drive file IDs remain strictly out of Git. Only `desktop/installer/manifest.example.json` is tracked; `desktop/installer/manifest.local.json` is gitignored and required by `build_dmg.sh` unless `--use-example-manifest` is passed.
- **DMG size budget (Our call):** Assert `SplatStudio-<version>-arm64.dmg` stays under **50 MB** (ensures `.onnx` weights are never accidentally bundled; slightly above Windows' 35 MB NSIS LZMA ceiling because macOS `.dmg` `UDZO` uses zlib rather than solid LZMA and statically links macOS ORT + CoreML EP).
- **Documentation sync policy:** Per `AGENTS.md`, any commit modifying `desktop/` must update `docs/kb/` (`tools.md`, `decisions.md`, `run-history.md`, `README.md`), `docs/desktop-build-and-ship.md`, and `README.md` in the same commit.

---

## 4. Approaches Considered

1. **Option 1 — Full Native Mac Parity (Selected):**  
   `ort` CoreML EP with automatic per-stage CPU fallback + native macOS AVFoundation/VideoToolbox H.264 `.mp4` writer + `.app` bundle inside a `.dmg`.  
   *Trade-offs:* Best runtime performance, smallest self-contained `.dmg`, zero third-party codec dependencies, and 100% feature parity with Windows. Requires writing a small Mac-only AVFoundation writer and verifying all three ONNX models under CoreML on Apple Silicon hardware.

2. **Option 2 — CoreML + Cross-Platform Software H.264 (OpenH264 + MP4 muxer):**  
   Same CoreML inference and `.dmg` packaging, but encodes MP4 video in software via a bundled C/C++ H.264 encoder crate instead of AVFoundation.  
   *Trade-offs:* Avoids macOS Objective-C FFI and would transfer to Linux later, but skips Apple Silicon's dedicated hardware video encoder, slows down MP4 export, and adds third-party C/C++ codec build/size/licensing overhead. Rejected.

3. **Option 3 — Phased MVP (CPU-Only ONNX + Defer MP4 Export):**  
   Compile a CPU-only `.dmg` first and disable MP4 export on macOS until a second pass.  
   *Trade-offs:* Fastest path to first boot on macOS, but delivers slower reconstruction and missing MP4 export in the first release when full native parity fits cleanly into the existing crate architecture. Rejected.

---

## 5. Architecture & Component Design

### 5.1 `splat-infer` — Cross-Platform Accelerator (`DirectML` on Windows, `CoreML` on macOS)

- **Target-scoped `ort` features (`desktop/crates/splat-infer/Cargo.toml`):**
  - Keep `ort = { version = "2.0.0-rc.15", features = ["ndarray"] }` in `[dependencies]`.
  - Move DirectML to `[target.'cfg(target_os = "windows")'.dependencies]`: `ort = { version = "2.0.0-rc.15", features = ["directml"] }`.
  - Add `[target.'cfg(target_os = "macos")'.dependencies]`: `ort = { version = "2.0.0-rc.15", features = ["coreml"] }`.
- **Accelerator enums (`session.rs`, `pipeline.rs`):**
  - Add `ExecutionDevice::CoreMl` alongside `ExecutionDevice::DirectMl`, `CpuForced`, and `CpuFallback(String)`.
  - Add `EpBackend::CoreMl` alongside `EpBackend::DirectMl` and `EpBackend::Cpu`.
  - Add platform helpers:
    - `ExecutionDevice::platform_gpu() -> ExecutionDevice` (`DirectMl` on Windows, `CoreMl` on macOS, `CpuForced` elsewhere).
    - `EpBackend::platform_gpu() -> EpBackend` (`DirectMl` on Windows, `CoreMl` on macOS, `Cpu` elsewhere).
    - `ExecutionDevice::is_gpu(&self) -> bool` and `EpBackend::is_gpu(&self) -> bool`.
  - Rename `LamaEpPolicy::DirectMlWithCpuFallback` to `LamaEpPolicy::GpuWithCpuFallback` (keeping `ForceCpu`), and generalize fallback checks in `pipeline.rs` from `backend == EpBackend::DirectMl` to `backend.is_gpu()`.
  - Keep `ComputeDevice` (`Auto` / `Cpu`) in `splat-models/src/manifest.rs` unchanged so `config.json` is 100% compatible across platforms.
- **CoreML EP configuration & dynamic-shape safety (`session.rs`):**
  - On `target_os = "macos"`, `EpBackend::CoreMl` registers `ort::ep::CoreML` targeting `ComputeUnits::All` (CPU + GPU + Neural Engine) and `MLProgram` model format (builder verifies exact `ort 2.0.0-rc.15` builder methods and optional model cache directory support under `data_dir/coreml-cache/`).
  - Preserve sequential one-model-at-a-time loading and immediate session drop before CPU fallback.
  - Preserve strict output finiteness validation (`validate_birefnet_output`, `validate_lama_output`, `validate_moge_slices`) so any CoreML runtime error or NaN/Inf output triggers clean `CpuFallback(reason)` without crashing or corrupting scenes.
  - **Per-model CoreML policy hook (Our call):** Because CoreML subgraph partitioning can behave differently across dynamic-shape models (`birefnet.onnx` 1024×1024 static vs. `lama.onnx` variable multiple-of-8 up to 1536px vs. `moge2.onnx` variable aspect + scalar `num_tokens`), allow per-model default EP selection (extending the `LamaEpPolicy` pattern) so that if live Apple Silicon benchmarks show any individual model is slower or unstable on CoreML than CPU EP, that model can default to CPU on macOS while keeping CoreML enabled for models that accelerate cleanly.
- **Tests (`splat-infer/tests/fallback_and_cancel.rs`):**
  - Update mock `FakeRunner` tests to exercise `EpBackend::platform_gpu()` / `ExecutionDevice::platform_gpu()` so the full fallback, NaN-rejection, single-session concurrency, and cancellation test suite runs identically on both Windows and macOS.

### 5.2 `splat-video` — Platform-Split Native H.264 `.mp4` Writer

- **Dependencies (`desktop/crates/splat-video/Cargo.toml`):**
  - Move `windows = { version = "0.62", ... }` under `[target.'cfg(target_os = "windows")'.dependencies]`.
  - Add `[target.'cfg(target_os = "macos")'.build-dependencies]`: `cc = "1"`.
- **Module layout (`desktop/crates/splat-video/src/`):**
  - Keep platform-agnostic orchestration (`VideoConfig`, `VideoError`, `export_loop_mp4`, `encode_rgba_frames_to_mp4`, `orbit.rs`, dimension/config validation, temp file guard) in `lib.rs` / shared helpers.
  - `#[cfg(target_os = "windows")] pub mod mf_writer;` — existing Windows Media Foundation (`IMFSinkWriter`) implementation untouched; `pub use mf_writer::map_mf_hresult;` gated to `#[cfg(target_os = "windows")]`.
  - `#[cfg(target_os = "macos")] mod avf_writer;` — new safe Rust wrapper around a thin Objective-C bridge (`src/avf_writer.m`) compiled via `build.rs` using `cc` (`-fobjc-arc`) and linking Apple system frameworks (`AVFoundation`, `CoreMedia`, `CoreVideo`, `Foundation`).
  - Keep `VideoError::MediaFeaturePackMissing(String)` on all targets (so `splat-app`'s `WorkerEvent` contract stays identical across platforms without `#[cfg]` sprawl); on macOS, `avf_writer` emits `VideoError::Encode(...)` / `VideoError::Io(...)`.
- **Temp filename convention (Our call):**
  - Change `temp_mp4_path(out_path)` to produce a `.mp4`-suffixed temp filename (e.g., `<stem>.tmp.mp4` in the same directory) — or `.tmp.mp4` on macOS — because `AVAssetWriter` expects a `.mp4` path extension alongside `AVFileTypeMPEG4`. Using `<parent>/<stem>.tmp.mp4` works cleanly on both Windows Media Foundation and macOS AVFoundation and preserves atomic same-directory `fs::rename`.
- **macOS `AVAssetWriter` implementation contract (`avf_writer.m` + `avf_writer.rs`):**
  - Wrap all Objective-C entry points (`create`, `write_rgba_frame`, `finish`, `destroy`) in `@autoreleasepool` and `@try { ... } @catch (NSException *ex) { ... }` so Objective-C exceptions never unwind across Rust FFI and always surface as readable `VideoError::Encode` strings.
  - Configure `AVAssetWriter` with `AVFileTypeMPEG4` and `AVAssetWriterInput` (`AVMediaTypeVideo`):
    - Codec: `AVVideoCodecTypeH264`
    - Dimensions: `width` × `height` (even, `<= 1280`)
    - Compression properties: `AVVideoAverageBitRateKey = cfg.bitrate`, `AVVideoProfileLevelKey = AVVideoProfileLevelH264HighAutoLevel`, `AVVideoMaxKeyFrameIntervalKey = cfg.fps`
    - `expectsMediaDataInRealTime = NO`
  - Feed frames via `AVAssetWriterInputPixelBufferAdaptor` using `kCVPixelFormatType_32BGRA`:
    - Acquire pixel buffer from adaptor's `CVPixelBufferPool` (or create one if pool is unavailable), lock base address, convert top-down `RGBA8` -> `BGRA8` row-by-row using `CVPixelBufferGetBytesPerRow(pb)` (respecting CoreVideo's padded row stride), and unlock.
    - Respect `videoInput.isReadyForMoreMediaData` backpressure before appending.
    - Stamp each frame with exact rational `CMTimeMake(frame_index, cfg.fps)`.
  - Finalize with `[videoInput markAsFinished]` and `[assetWriter finishWritingWithCompletionHandler:...]` awaited on a `dispatch_semaphore_t` (safe because `splat-app` always runs video export on the background `splat-worker` thread).
  - If dropped without `finish()` (e.g., on cancellation), call `[assetWriter cancelWriting]` before releasing resources so `TempFileGuard` cleanly deletes the partial file.
- **Verification tests (`splat-video`):**
  - Gate `map_mf_hresult`-specific assertions in `tests/orbit_and_encode.rs` to `#[cfg(target_os = "windows")]`.
  - Keep `test_odd_and_oversized_dimensions_round_to_even_max_1280`, `test_loop_orbit_angles_parity`, synthetic MP4 `ftyp` header test, cancellation test, and headless `wgpu` offscreen orbit encode test running on **both** Windows and macOS.
  - Add a macOS unit test in `avf_writer.rs` mirroring `test_mf_roundtrip_upright_and_rgb_not_swapped`: encode 64×64 red-top-left / blue-bottom-right RGBA frames to `.mp4`, decode frame 0 via `AVAssetReader` (or `AVAssetImageGenerator`), and assert upright orientation and unswapped R/B channels.

### 5.3 `splat-render` & `splat-app` — Metal, App Bundle Paths & UI Polish

- **GPU adapter selection (`desktop/crates/splat-app/src/ui.rs`):**
  - Update `select_preferred_adapter` to rank `wgpu::Backend::Metal => 0` alongside `wgpu::Backend::Dx12 => 0`, `wgpu::Backend::Vulkan => 1`, `_ => 2`.
  - Update the error message to `"No compatible Metal, DX12, Vulkan, or fallback wgpu adapter found"`.
  - Retina HiDPI (`pixels_per_point = 2.0`): `SplatViewportCallback` already converts viewport coordinates via `info.viewport_in_pixels()` and `clamp_dpr(...)`; verify on a Retina MacBook screen during testing.
- **Bundle-aware manifest resolution (`desktop/crates/splat-app/src/worker.rs`):**
  - Data directory continues using `directories::BaseDirs::new().data_local_dir().join("SplatStudio")`, which resolves to `~/Library/Application Support/SplatStudio` on macOS and `%LOCALAPPDATA%\SplatStudio` on Windows.
  - Update `resolve_storage_paths()` lookup order:
    1. `<exe_dir>/manifest.json` (Windows installed layout or standalone binary).
    2. `<exe_dir>/../Resources/manifest.json` (macOS `.app` bundle layout: `Splat Studio.app/Contents/MacOS/splat-studio` → `Contents/Resources/manifest.json`).
    3. Existing dev candidate directories (`desktop/installer/manifest.local.json`, `manifest.json`, `manifest.example.json`) staged to `data_dir/dev-manifest/manifest.json`.
  - Update missing-manifest error message to mention app bundle `Resources/` as well.
- **UI device badge & copy (`desktop/crates/splat-app/src/ui.rs`, `state.rs`):**
  - Handle `ExecutionDevice::CoreMl`: emerald dot, `"GPU: CoreML"`, tooltip explaining ONNX Runtime CoreML acceleration with automatic CPU fallback.
  - Update `ExecutionDevice::CpuFallback(reason)` badge label to `"CPU fallback — CoreML unavailable"` on macOS and `"CPU fallback — DirectML unavailable"` on Windows (or `"CPU fallback — GPU unavailable"` with the full error reason in the tooltip).
  - Keep `Cmd+Z` undo working via `egui`'s existing `i.modifiers.command && i.key_pressed(Key::Z)` (no change needed in shortcut logic; update comment).
  - Update `%LOCALAPPDATA%\SplatStudio` doc comments across `splat-models` and `splat-app` to mention macOS's `~/Library/Application Support/SplatStudio`.

### 5.4 macOS `.app` Bundle & `.dmg` Packaging (`desktop/installer/build_dmg.sh`)

- **Script interface (mirroring `build_installer.ps1`):**
  - Path: `desktop/installer/build_dmg.sh` (`chmod +x`, `#!/usr/bin/env bash`, `set -euo pipefail`).
  - Flags:
    - `--use-example-manifest`: stage `manifest.example.json` instead of requiring `manifest.local.json`.
    - `--skip-build`: reuse existing `desktop/target/aarch64-apple-darwin/release/splat-studio` binary.
    - `--version <semver>`: override workspace version parsed from `desktop/Cargo.toml`.
    - `--skip-sign`: skip ad-hoc `codesign` (default: run `codesign --force --deep --sign -` on `Splat Studio.app`, which is required on Apple Silicon macOS for clean binary execution).
- **Build & Bundle steps:**
  1. Set `MACOSX_DEPLOYMENT_TARGET=13.0` and build `cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml` (unless `--skip-build`).
  2. Assemble `Splat Studio.app`:
     - `Contents/Info.plist`: `CFBundleName = "Splat Studio"`, `CFBundleDisplayName = "Splat Studio"`, `CFBundleIdentifier = "com.splatstudio.desktop"`, `CFBundleExecutable = "splat-studio"`, `CFBundleShortVersionString = <version>`, `CFBundleVersion = <version>`, `CFBundlePackageType = "APPL"`, `LSMinimumSystemVersion = "13.0"`, `NSHighResolutionCapable = true`.
     - `Contents/MacOS/splat-studio`: release `aarch64-apple-darwin` binary (`chmod +x`).
     - `Contents/Resources/manifest.json`: staged from `manifest.local.json` (or `manifest.example.json` with `--use-example-manifest`).
     - `Contents/Frameworks/`: if `libonnxruntime*.dylib` is present in the release output directory, copy it into `Contents/Frameworks/` and fix rpath via `install_name_tool`; if statically linked (expected default), log a note and omit `Frameworks/`.
  3. Ad-hoc sign `Splat Studio.app` (`codesign --force --deep --sign -`) unless `--skip-sign`.
  4. Stage `Splat Studio.app` alongside an `/Applications` symlink (`ln -s /Applications "$DMG_STAGE/Applications"`).
  5. Create `desktop/installer/SplatStudio-<version>-arm64.dmg` using built-in `hdiutil create -volname "Splat Studio" -srcfolder "$DMG_STAGE" -ov -format UDZO "$OUT_DMG"`.
  6. Clean up temporary staging directories via `trap`, print final `.dmg` size, and fail if size >= 50 MB.
- **Gitignore updates (`.gitignore`):**
  - Add `desktop/installer/*.dmg` and `desktop/installer/*.app/`.
- **Documentation (`docs/desktop-build-and-ship.md`, `docs/kb/*`, `README.md`):**
  - Document Apple Silicon build prerequisites (Rust `aarch64-apple-darwin`, Xcode Command Line Tools), local `.dmg` build steps, CoreML behavior & CPU toggle, and unsigned macOS Gatekeeper first-launch instructions (`Right-click → Open` / `System Settings → Privacy & Security → Open Anyway` / `xattr -dr com.apple.quarantine "/Applications/Splat Studio.app"`).

---

## 6. Verification Strategy

### Windows Verification (after cross-platform refactoring)
```powershell
cargo fmt --manifest-path desktop/Cargo.toml --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1 -UseExampleManifest
```

### Apple Silicon Mac Verification (on user's M-series Mac)
1. **Unit & integration gates:**
   ```bash
   cargo fmt --manifest-path desktop/Cargo.toml --check
   cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
   cargo test --workspace --manifest-path desktop/Cargo.toml
   ```
   Confirm `splat-video`'s macOS AVFoundation round-trip test passes (upright orientation + red/blue channels intact) and headless Metal rendering works.
2. **Live ONNX + CoreML E2E verification & benchmark:**
   ```bash
   cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture
   ```
   Compare CoreML vs. forced CPU timings and output parity for BiRefNet, LaMa, and MoGe-2. If any individual model is slower or unstable on CoreML, record and apply the per-model macOS EP policy decision before cutting the release `.dmg`.
3. **Packaged `.dmg` clean-profile smoke test:**
   - Run `./desktop/installer/build_dmg.sh` (with `manifest.local.json`, or `--use-example-manifest` for offline test).
   - Mount `desktop/installer/SplatStudio-<version>-arm64.dmg`, drag `Splat Studio.app` to `/Applications`, launch it.
   - Verify first-run model download / local folder import into `~/Library/Application Support/SplatStudio/models/`.
   - Verify **Subject Focus** (mask painting + Retina cursor accuracy + `Cmd+Z` undo + `Reconstruct 3D`) and **Full Scene** modes.
   - Verify smooth Metal 3D viewport interaction (tilt, cursor zoom, pan).
   - Export `.splat`, `.ply`, and looping `.mp4`; verify `.mp4` plays cleanly in QuickTime Player and VLC with correct colors and upright framing.

---

## 7. What's Left to the Builder

- Exact `ort = "2.0.0-rc.15"` `ep::CoreML` method/enum signatures (including whether `with_model_cache_dir` is available in `rc.15` and whether CoreML model cache should live under `data_dir/coreml-cache/`).
- Exact C-ABI handle/function signatures between `avf_writer.m` and `avf_writer.rs`, and `build.rs` framework link flags.
- Verifying whether `rfd = { version = "0.18", default-features = false }` compiles and opens native macOS file/folder pickers without extra Cargo features on macOS.
- Optional `.icns` app icon generation (can be omitted cleanly in v1 or generated via `iconutil` if a source icon asset is added).
- Final per-model macOS CoreML vs. CPU default policy tuning based on live timings observed on the user's Apple Silicon Mac during Step 2 of Mac verification.
