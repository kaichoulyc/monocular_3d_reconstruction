# Splat Studio Desktop — Standalone Native Rust Windows App Design

- **Date:** 2026-12-17
- **Status:** Ready for user approval (builder check completed)
- **Reference Baseline:** `main` commit `649cc57` (refactored **Splat Studio**, `splat_studio/`)
- **Worktree Precondition:** Branch `standalone_rust_windows_app` is currently at `d92c767` (7 commits behind `main` `649cc57`) and must be synced/rebased onto `main` at the start of implementation so `splat_studio/` matches the refactored numerical and functional oracle.

---

## 1. Intent & Why

Non-technical Windows users should be able to install **Splat Studio** from a single small `.exe` installer—with zero Python, Node.js, Git, CUDA toolkit, `ffmpeg`, or terminal steps—and immediately turn photos into interactive 3D Gaussian splat scenes and looping H.264 `.mp4` videos.

Moving from the local Python/FastAPI + React/WebGL stack to a **100% native Rust desktop application** eliminates interpreter and browser-engine overhead, delivers instant startup, low idle memory (~30–60 MB RAM), responsive 60+ FPS UI and 3D rendering, and hardware GPU acceleration across **NVIDIA, AMD, and Intel** Windows GPUs via DirectML.

This design preserves full reconstruction quality and feature parity with the refactored Splat Studio on `main` (`649cc57`), which already removed Apple ML-SHARP, RKNN NPU support, and the `BG behind` / `BG original` toggle.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Single Small Windows Installer:** Package as a per-user NSIS `.exe` installer (`SplatStudio-Setup-<version>-x64.exe`, target ~15–25 MB) installing to `%LOCALAPPDATA%\Programs\SplatStudio\` without requiring UAC administrator elevation.
- **First-Run Model Delivery (Google Drive):** Automatically download the 3 ONNX AI models (BiRefNet, LaMa, MoGe-2; ~1.5–2 GB total) from Google Drive on first launch, with a progress UI, `.part` resumable downloads, SHA-256 verification, static bundled `manifest.json` (plus optional local `%LOCALAPPDATA%\SplatStudio\config.json` override), and an **"Import local models folder"** + manual browser download fallback.
- **Universal Windows GPU Acceleration + CPU Fallback:** Run ONNX Runtime (`ort`) with **DirectML** across NVIDIA, AMD, and Intel GPUs with zero CUDA toolkit installation, falling back gracefully and automatically to CPU execution if DirectML is unavailable or fails on an op/model.
- **Low Memory Footprint:** Keep idle memory around ~30–60 MB RAM (pure native Rust, no Chromium/WebView2 or Python runtime) and execute pipeline stages sequentially—loading one ONNX session per stage and dropping it before loading the next—so peak GPU VRAM stays ≤12 GB and CPU RAM stays bounded.
- **Full Feature & Quality Parity with `main` (`649cc57`):**
  - **Image Input:** JPEG, PNG, and WebP up to 32 MP; EXIF orientation transpose; EXIF focal length extraction (tags `41989` and `37386`, fallback 30 mm 35mm-equivalent); file picker, drag-and-drop photo loading, and an embedded built-in sample photo (`web/assets/example.webp`).
  - **Subject Focus Mode (Two-Phase Layered Pipeline):**
    1. Phase 1: BiRefNet subject matting (`1024×1024`, coverage & no-subject check) → pause in interactive **2D Mask Editor**.
    2. Phase 2: Optional LaMa hole inpainting + tilt-aware symmetric border outpainting → two-pass MoGe-2 depth/normal estimation → hybrid damped Poisson `1/Z` hole stitching, damped edge-slope border extrapolation, and recomputed normals (`bg_align`) → `push_in_hole_bg_behind_fg` → native-resolution foreground lifting (`max_long_edge=4096`, `radius_factor=1.25`, `alpha_threshold=0.08`, `max_grazing_stretch=3.0`, `opacity_overlap=2.5`, edge depth cleaning & color decontamination) + background lifting (`max_grazing_stretch=12.0`, unused BG slot reassignment to FG) → budgeted `.splat` packing up to 1,000,000 splats (drawing BG before FG on equal-distance ties).
  - **Full Scene Mode:** Tilt-aware LaMa border outpainting + single-pass MoGe-2 + alignment + budgeted packing up to 1,000,000 splats.
  - **Interactive 2D Mask Editor:** `Overlay` and `Cutout` preview views, `Add` and `Erase` circular brush + brush size slider + hover cursor ring, 20-step `Undo` + `Reset`, live `Edge grow` `[-10, 10]` and `Edge softness` `[0, 10]` preview, `Inpaint` / `No inpaint` toggle, `Switch to Full Scene`, and `Reconstruct 3D`.
  - **Pipeline Progress & Control:** Per-stage status indicators and elapsed timings (`segment`, `inpaint`, `predict_bg`, `predict_fg`, `merge`, `pack` for Subject Focus; `prepare`/`inpaint`, `predict`, `pack` for Full Scene) plus job cancellation.
  - **Native `wgpu` 3D Gaussian Splat Viewer:** Renders up to 1,000,000 splats matching `web/viewer.js` (`+0.1` EWA screen-space filter, 2.8σ quad bounds, DPR cap 2, premultiplied alpha blending, no 2D photo backdrop behind the 3D scene), `9°` max radial tilt (`MAX_TILT = π/20`, `TILT_COVERAGE = 0.2`), cursor-anchored zoom (`0.5x–4.0x`, mouse wheel, `+`/`-`/`=` keys, footer `-` / `100%` / `+` buttons), and clamped 2D pan (right-drag, middle-drag, `Shift`+left-drag).
  - **Exports:**
    - `.splat` preview (32 bytes/splat: `xyz` `f32×3`, `scales` `f32×3`, `rgba` `u8×4`, `quaternion` `wxyz` `u8×4`, sorted back-to-front).
    - Full metric binary `.ply` (self-contained unprojection & finite-logit opacity/scale conversion matching `splat_studio/gaussians.py`).
    - Guaranteed H.264 `.mp4` looping 3D orbit video (4 seconds at 30 fps = 120 frames, seamless elliptical `loopOrbitAngles`, even dimensions capped at `1280px`, solid dark clear color, ~8 Mbps) encoded natively via Windows Media Foundation (`IMFSinkWriter`).
- **Preserve Reference Oracle:** Keep the existing Python `splat_studio/` intact in the repository as the numerical and visual reference oracle, while building the standalone Rust app under `desktop/`.

### Non-Goals
- Apple ML-SHARP model, RK3588/RKNN NPU backend, and the removed `BG behind` / `BG original` toggle.
- macOS or Linux builds/installers in v1 (Windows 10 1903+ / Windows 11 x86-64 only).
- Web server, remote API, or multi-user network access.
- Full 6-DOF free-flight camera dolly (keeps clamped tilt + lens zoom + pan so single-photo occlusion holes stay hidden).
- Telemetry, cloud inference, or silent background auto-updater in v1.

### Anti-Goals
- Requiring end users to install Python, CUDA, Visual C++ Build Tools, `ffmpeg`, or run terminal commands.
- Blocking or freezing the UI thread during model downloads, ONNX inference, Poisson alignment, splat sorting, or MP4 encoding.
- Silently degrading reconstruction quality vs. Python Splat Studio (e.g., capping LaMa to 512px if it smears high-res holes/borders, omitting MoGe-2 focal/shift post-processing, or dropping grazing-angle stretch / edge depth cleanup).
- Failing cryptically on Google Drive virus-scan confirmation pages, quota limits, or unsupported DirectML ops.

---

## 3. Constraints & Technical Risks

### OS, Hardware & Build Environment
- **Target OS:** Windows 10 (version 1903+) / Windows 11 x86-64.
- **GPU & Graphics:** DirectX 12 / DirectML GPU acceleration (NVIDIA, AMD, Intel) with CPU inference fallback; `wgpu` DX12 backend with Vulkan / WARP software fallback.
- **Developer Prerequisites (Phase 0 Setup):** `rustup` (`x86_64-pc-windows-msvc`), Visual Studio C++ Build Tools + Windows SDK, and NSIS (`makensis`) are not currently installed on the development machine and must be provisioned in Phase 0.
- **Model Licenses:** BiRefNet (MIT), LaMa (Apache-2.0), MoGe-2 (MIT)—all permissive without the restrictive Apple research license.

### Mandatory Phase 0 Spike (ONNX Export & DirectML Verification Gate)
Before building UI or packaging, all three models must be exported to ONNX and verified on ONNX Runtime DirectML + CPU against Python `splat_studio` on `web/assets/example.webp`:
1. **MoGe-2 (`microsoft/moge-2-vitl-normal`):** Export raw `forward()` with `model.onnx_compatible_mode = True` (opset 14+/17). Verify the Rust implementation of `.infer()` post-processing (aspect/token sizing, known-`fov_x` depth shift & focal recovery, normal normalization) achieves ≤2% median relative depth error and high normal cosine similarity vs. PyTorch.
2. **BiRefNet (`ZhengPeng7/BiRefNet`):** Export/validate a DirectML-compatible ONNX graph at `1024×1024` (avoiding or rewriting any `DeformConv` op if DirectML rejects it). Verify mask IoU ≥ 0.98 vs. PyTorch.
3. **LaMa (`big-lama.pt`):** Verify high-resolution ONNX export (dynamic `H×W` multiple-of-8 up to `1536px` using ONNX-exportable Fourier convolutions) and test DirectML compatibility. **(User decision)** If DirectML rejects LaMa's 2D Fourier (`rfft2`/`irfft2`) ops, `splat-infer` MUST route full-resolution (up to `1536px` multiple-of-8) `big-lama` to ONNX Runtime's **CPU EP** rather than shrinking resolution, tiling, or swapping models—preserving exact quality parity with Python `splat_studio` while keeping the UI responsive with stage progress/timing feedback.

### Google Drive Hosting Constraint
Google Drive serves an HTML virus-scan confirmation page (`drive.usercontent.google.com` with `confirm` / `uuid` parameters) for files >100 MB and enforces per-file download quotas.
- **Upload ownership & handoff (User decision):** The maintainer (user) owns the Google Drive account and will upload the Phase 0 exported ONNX files to supply the real shareable Drive file IDs. This marks an explicit external handoff gate before running the Drive-download end-to-end installer test; the **"Import local models folder"** flow unblocks all earlier development and testing.
- **Manifest privacy — no public GitHub URLs (User decision):** To preserve Google Drive download quotas and reachout, real Google Drive file IDs/URLs MUST NOT be committed to GitHub and the app MUST NOT fetch a public remote manifest from GitHub. The repository tracks only a placeholder template (`desktop/installer/manifest.example.json` with filenames, sizes, and SHA-256 hashes), while a gitignored `desktop/installer/manifest.local.json` containing real Drive IDs is bundled statically into the NSIS installer as `manifest.json` at build time (still overridable locally via `%LOCALAPPDATA%\SplatStudio\config.json`).
- **Downloader requirements:** `splat-models` MUST:
  1. Parse and follow Google Drive's confirmation form/redirect automatically.
  2. Validate HTTP `Content-Type` (reject `text/html` payloads immediately) and verify exact SHA-256 checksums before committing a `.onnx` file.
  3. Support resumable `.part` downloads driven by the bundled `manifest.json` (or local `config.json` override).
  4. Provide a clear UI fallback on quota/network errors with clickable browser download links and an **"Import local models folder"** button.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Tauri v2 (WebView2) + Rust Pipeline & ONNX** | Small NSIS `.exe` wrapping the existing React/WebGL 2/WebCodecs UI in WebView2, with Rust `ort` backend. | Fast UI reuse, but keeps ~100–150 MB WebView2 idle RAM and Chromium child process overhead. | Not chosen |
| **B. 100% Native Rust (`egui`/`eframe` + `wgpu`) + ONNX** | Pure native Rust desktop UI, custom `wgpu` Gaussian splat viewer, Rust `ort` (DirectML/CPU), Windows Media Foundation MP4, NSIS `.exe`. | Smallest installer (~15–25 MB), lowest idle RAM (~30–60 MB), instant startup, 60+ FPS native responsiveness; requires rebuilding UI, mask editor, viewer, and MP4 encoder in Rust + ONNX verification. | **Selected** |
| **C. Tauri v2 + Portable PyTorch Engine** | Small installer downloading a self-contained Python + CUDA PyTorch runtime on first launch. | Exact PyTorch parity, but 5–6 GB first-run download, NVIDIA-only GPU support, and high Python RAM/startup cost. | Rejected |

---

## 5. System Architecture & Decisions

Decisions below distinguish **(User decision)** from **(Agent call)**.

### 5.1 Workspace & Crate Layout *(Agent call)*
Keep Python `splat_studio/` intact as the reference oracle and add a Cargo workspace under `desktop/`, plus a developer-only ONNX export/parity script in `tools/`:

- **`desktop/crates/splat-core`** *(pure Rust, headless, zero UI/GPU runtime deps)*:
  - Image decoding (JPEG/PNG/WebP, 32 MP limit) + EXIF orientation transpose + focal length extraction (`41989`/`37386`, 30 mm fallback).
  - Mask utilities: `MaskSettings` (`edge_grow ∈ [-10, 10]`, `edge_feather ∈ [0, 10]`, `inpaint_bg`), morphological ellipse grow/erode, Gaussian feather, `dilate_inpaint_mask`, `compute_coverage`, `is_no_subject`.
  - Tilt-aware border padding (`compute_tilt_border_pad`, `pad_for_outpaint`).
  - MoGe-2 `.infer()` post-processing (token sizing, known-`fov_x` shift/focal alignment, point/normal map reconstruction).
  - Hybrid background alignment (`bg_align`): damped Poisson `1/Z` hole stitching, damped edge-slope border extrapolation, normal recomputation.
  - Foreground depth cleaning (`clean_foreground_edge_depth`), color decontamination (`decontaminate_edge_colors`), pinhole SVD Gaussian lifting (`max_grazing_stretch=3.0` FG / `12.0` BG, `opacity_overlap=2.5`), `push_in_hole_bg_behind_fg`, unused BG budget reassignment to FG, and budgeted `.splat` serialization (up to 1,000,000 splats, back-to-front sort, BG before FG on equal-distance ties).
  - Metric unprojection & binary `.ply` exporter (`splat_studio/gaussians.py` parity, finite logit clamping).
- **`desktop/crates/splat-infer`**:
  - `ort` (ONNX Runtime) wrapper using DirectML Execution Provider with automatic CPU EP fallback (and explicit CPU EP routing for full-resolution up to `1536px` `big-lama` if DirectML rejects its FFT ops).
  - Sequential stage execution: loads one model session at a time (`BiRefNet` → drop → `LaMa` → drop → `MoGe-2` → drop) to bound peak RAM/VRAM.
  - Structured progress/stage-timing callbacks and cooperative cancellation token checked between stages.
- **`desktop/crates/splat-models`**:
  - Manages model cache in `%LOCALAPPDATA%\SplatStudio\models\` and optional user override config in `%LOCALAPPDATA%\SplatStudio\config.json`.
  - Reads the installer-bundled static `manifest.json` (built from gitignored `desktop/installer/manifest.local.json`; never fetched from a public GitHub URL) containing model filenames, expected byte sizes, SHA-256 checksums, and Google Drive file IDs/URLs (plus local `config.json` override support).
  - Resumable downloader handling Google Drive confirmation interstitials, rejecting HTML error pages, verifying SHA-256, and supporting **"Import local models folder"** (validating & copying user-supplied `.onnx` files).
- **`desktop/crates/splat-render`**:
  - `wgpu` Gaussian splat renderer implementing the `web/viewer.js` projection math in WGSL (`+0.1` EWA filter, 2.8σ quad bounds, premultiplied alpha, quaternion decoding `wxyz`, back-to-front index/vertex buffer).
  - Camera controller matching `viewer.js` (`MAX_TILT = π/20`, `TILT_COVERAGE = 0.2`, radial tilt clamping, cursor-anchored zoom `0.5x–4.0x`, zoom-proportional pan clamping).
  - Offscreen `Rgba8Unorm` render target path for deterministic frame-by-frame video export.
- **`desktop/crates/splat-video`**:
  - Native Windows Media Foundation (`IMFSinkWriter`) H.264 `.mp4` encoder (`BGRA` → `NV12`/H.264, `loopOrbitAngles` over 120 frames at 30 fps = 4 s, even width/height capped at `1280px`, solid dark clear color, ~8 Mbps).
- **`desktop/crates/splat-app`**:
  - `eframe` (`egui` + `wgpu`) desktop GUI on the main thread; all downloads, ONNX inference, Poisson alignment, packing, `.ply` export, and MP4 encoding run on a dedicated background worker thread communicating over bounded channels so the UI stays responsive at 60+ FPS.
  - Native file open/save dialogs (`rfd`), drag-and-drop photo opening, and embedded `example.webp` sample asset.
- **`tools/export_desktop_onnx.py`** *(developer-only, runs in existing `uv` Python env)*:
  - Exports BiRefNet, LaMa, and MoGe-2 to ONNX, writes SHA-256 checksums into `manifest.json`, and executes automated numerical parity tests against PyTorch `splat_studio`.

### 5.2 User Interface Layout & Flow *(Agent call)*
Two-pane native studio layout mirroring Splat Studio's current dashboard:

```text
+------------------------------------------------------------------+
| Splat Studio                                    [GPU: DirectML]  |
+----------------------+-------------------------------------------+
| [Open Photo] [Sample]|                                           |
|                      |                Main Stage                 |
| Mode:                |  - First run: Model download & verify     |
| (•) Subject Focus    |  - Phase 1 ready: 2D Mask Editor          |
| ( ) Full Scene       |    (Overlay/Cutout, Add/Erase, Brush px,  |
|                      |     Undo/Reset, Grow, Softness, Inpaint)  |
| [ Generate Scene ]   |  - Ready: wgpu 3D Splat Viewport          |
|                      |    (left-drag tilt, wheel zoom, pan)      |
| Pipeline Progress    +-------------------------------------------+
| ✓ Segment   1.2s     | Footer / Export Bar:                      |
| ✓ Inpaint   0.9s     | [- 100% +] [.splat] [.ply] [Loop MP4]     |
| ● Depth BG  ...      |                                           |
+----------------------+-------------------------------------------+
```

- **First Run:** If any required ONNX model is missing or fails SHA-256 verification, the Main Stage opens a clean Model Setup view showing each model's size, download progress bar, speed/ETA, **Retry**, **Open Drive Link in Browser**, and **Import Local Folder**.
- **Phase 1 → Mask Editor:** Selecting a photo in `Subject Focus` runs BiRefNet matting and displays the interactive 2D Mask Editor. Users can paint `Add`/`Erase`, toggle `Overlay`/`Cutout`, adjust `Brush size`, `Edge grow` (`-10..10`), `Edge softness` (`0..10`), `Inpaint` / `No inpaint`, `Undo` (up to 20 strokes), `Reset`, `Switch to Full Scene`, or click `Reconstruct 3D`.
- **3D Scene & Export:** Once ready, the `wgpu` viewport renders the splats directly (no 2D backdrop) with zoom controls (`-`, `100%`, `+`), `.splat` save dialog, `.ply` export with progress, and `Download loop video` (`.mp4` save dialog + progress).

### 5.3 Packaging & Installation *(User decision + Agent call)*
- **Small single-`.exe` installer (User decision):** NSIS script (`desktop/installer/splat-studio.nsi`) builds `SplatStudio-Setup-<version>-x64.exe` (~15–25 MB).
- **Per-user install layout (Agent call):** Bundles `splat-studio.exe`, `onnxruntime.dll`, `DirectML.dll`, and the static `manifest.json` (sourced from gitignored `desktop/installer/manifest.local.json`, with `desktop/installer/manifest.example.json` committed as the template) into `%LOCALAPPDATA%\Programs\SplatStudio\`, creates Start Menu & Desktop shortcuts, and registers an uninstaller in Windows Apps & Features (with an optional checkbox on uninstall to remove `%LOCALAPPDATA%\SplatStudio\models\`).

### 5.4 Error Handling & Resilience *(Agent call)*
- **DirectML fallback:** If DirectML session creation or first inference fails, automatically retry on CPU EP and display a persistent non-blocking status badge (`CPU fallback — DirectML unavailable`) with details on hover.
- **Invalid/oversized inputs:** Reject corrupt files or images >32 MP with a clear inline error banner before queuing inference.
- **Cancellation:** Cancelling mid-pipeline halts cleanly at the next stage boundary, frees loaded ONNX sessions, cleans temporary buffers, and returns to the Mask Editor or ready-to-generate state.
- **Windows N / Media Foundation edge case:** If H.264 Media Foundation initialization fails (e.g., Windows N editions lacking the Media Feature Pack), surface a clear message explaining how to install Windows Media Feature Pack while keeping `.splat` and `.ply` exports fully functional.

### 5.5 Verification & Quality Gates *(Agent call)*
- **Phase 0 Parity Gate:** Quantitative comparison of ONNX (DirectML & CPU) vs. PyTorch `splat_studio` on `web/assets/example.webp` (BiRefNet mask IoU, LaMa visual/PSNR, MoGe-2 depth rel-error & normal cosine similarity).
- **Core Unit & Golden Parity Tests:** `splat-core` unit tests plus golden fixture comparisons generated by Python `splat_studio` (`bg_align`, `lift_foreground_gaussians`, `pack_budgeted_scene`, `.ply` binary header/records).
- **Rust CI Gates:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
- **Clean Windows End-to-End Test:** Install `SplatStudio-Setup-<version>-x64.exe` on a clean Windows user profile → first-run Google Drive download + local import fallback check → Subject Focus (brush edit + reconstruct) → Full Scene → verify `.splat`, `.ply`, and playable H.264 `.mp4` → record idle RAM & peak VRAM → clean uninstall.

---

## 6. What's Left to the Builder

- Exact Rust crate versions and feature flags (`eframe`/`egui`, `wgpu`, `ort`, `windows`, `reqwest`, `rfd`, `image`, `kamadak-exif`, sparse/dense linear algebra crates).
- Sparse Poisson solver algorithm in `splat-core` (e.g., sparse CG/Cholesky or Gauss-Seidel/multigrid) so long as it meets golden numerical parity tolerances against `splat_studio/layered/bg_align.py`.
- Exact `wgpu` buffer packing, instanced splat quad draw pipeline, and GPU/CPU depth sorting implementation for smooth interactive frame rates at 1M splats.
- Visual dark-studio theme styling in `egui`, application `.ico` artwork, and NSIS installer wizard graphics.
- Exact ONNX export precision (FP16 vs. FP32 per model) determined empirically during the Phase 0 parity spike.
