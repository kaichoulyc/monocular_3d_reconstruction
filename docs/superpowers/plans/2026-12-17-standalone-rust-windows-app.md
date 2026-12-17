# Splat Studio Desktop (Standalone Native Rust Windows App) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Splat Studio Desktop—a 100% native Rust (`eframe`/`egui` + `wgpu`) Windows desktop application powered by ONNX Runtime (`ort` DirectML/CPU) and Windows Media Foundation H.264 encoding, packaged into a single per-user NSIS `.exe` installer (~15–25 MB) with first-run Google Drive model download and full parity with `main` (`649cc57`) `splat_studio`.

**Architecture:** Keep Python `splat_studio/` intact as the numerical/visual oracle and add a 6-crate Cargo workspace under `desktop/` (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`) plus a developer-only `tools/export_desktop_onnx.py` exporter/verifier and NSIS installer under `desktop/installer/`. Phase 0 exports and validates all 3 ONNX models (BiRefNet, LaMa, MoGe-2) against PyTorch before UI/installer packaging.

**Tech Stack:** Rust (`x86_64-pc-windows-msvc`), `eframe`/`egui`, `wgpu` (DX12 + Vulkan/WARP fallback), `ort` (ONNX Runtime + DirectML EP + CPU EP), `windows` (Media Foundation `IMFSinkWriter`), `reqwest` + `sha2`, `image` + `kamadak-exif`, `rfd`, NSIS (`makensis`), Python `uv` (Phase 0 ONNX export & parity oracle).

**Spec:** [2026-12-17-standalone-rust-windows-app-design.md](../specs/2026-12-17-standalone-rust-windows-app-design.md)

## Global Constraints

- Target OS: Windows 10 (1903+) / Windows 11 x86-64; per-user NSIS installer (`SplatStudio-Setup-<version>-x64.exe`, target ~15–25 MB) installing to `%LOCALAPPDATA%\Programs\SplatStudio\` without UAC admin elevation.
- Worktree precondition: Branch `standalone_rust_windows_app` (currently `d92c767`) must be synced/rebased onto `main` (`649cc57`) before code changes so `splat_studio/` matches the refactored oracle.
- Zero end-user prerequisites: no Python, Node.js, CUDA toolkit, Visual C++ Build Tools, `ffmpeg`, or terminal steps.
- Idle RAM target ~30–60 MB; sequential stage execution (load one ONNX session per stage, drop before loading next) keeping peak GPU VRAM ≤12 GB.
- Models: BiRefNet (`ZhengPeng7/BiRefNet`, MIT, `1024×1024`), LaMa (`big-lama.pt`, Apache-2.0, up to `1536px` multiple-of-8), MoGe-2 (`microsoft/moge-2-vitl-normal`, MIT). No ML-SHARP, no RKNN, no `BG behind` toggle.
- LaMa DirectML fallback policy (User decision): if DirectML rejects LaMa's 2D Fourier (`rfft2`/`irfft2`) ops, route full-resolution (up to `1536px` multiple-of-8) `big-lama` to ONNX Runtime CPU EP—never shrink resolution, tile, or swap models.
- Manifest privacy (User decision): never commit real Google Drive file IDs/URLs to GitHub and never fetch a public remote manifest from GitHub; commit only placeholder `desktop/installer/manifest.example.json`, bundle gitignored `desktop/installer/manifest.local.json` into the installer as `manifest.json` (overridable locally via `%LOCALAPPDATA%\SplatStudio\config.json`).
- Quality gates: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`; Python tools follow `AGENTS.md` (PEP 8, 80-char lines, strict mypy, `make quality`); update `docs/kb/` and `README.md` alongside code commits per `AGENTS.md`.

## Review Focus

1. **Google Drive HTML interstitial / quota-exceeded error instead of `.onnx` bytes:** downloader follows valid confirmation tokens, rejects `text/html` without corrupting `.part`/cached files, verifies SHA-256, and surfaces retry + browser link + local folder import. *(Pinned in Task 6)*
2. **Portrait JPEG with EXIF Orientation=6/8 and physical `<10 mm` focal length:** loader applies EXIF transpose before computing dimensions/focal length and multiplies `<10 mm` focal by `8.4`, never emitting rotated/squashed 3D geometry. *(Pinned in Task 3)*
3. **Photo with no distinct subject (`coverage < 0.01` or `> 0.95`):** Subject Focus flags `no_subject_detected = true`, avoids divide-by-zero / empty-FG crashes, and allows one-click "Switch to Full Scene". *(Pinned in Task 5 & Task 10)*
4. **DirectML rejection of LaMa FFT ops or DirectML unavailable on target PC:** `splat-infer` routes full-res `1536px` LaMa to CPU EP and transparently falls back the whole pipeline to CPU EP on DirectML init failure with a non-blocking status badge. *(Pinned in Task 7)*
5. **Odd-dimension or >1280px photo MP4 export, or Windows N missing Media Feature Pack:** `splat-video` clamps longest edge `<= 1280px` and rounds both dimensions to even `>= 2` pixels, producing a valid H.264 MP4 on standard Windows and returning a clear `VideoError::MediaFeaturePackMissing` without affecting `.splat`/`.ply`. *(Pinned in Task 9)*

## File Structure Map

| File / Directory | Responsibility |
| :--- | :--- |
| `.gitignore` | Ignore `desktop/target/`, `desktop/installer/manifest.local.json`, `desktop/installer/*.exe`, `models/onnx/` |
| `tools/export_desktop_onnx.py` | Developer-only ONNX export (BiRefNet, LaMa, MoGe-2), placeholder `manifest.example.json` writer, DirectML/CPU parity verification, golden fixture emitter |
| `tests/test_export_desktop_onnx.py` | Unit tests for `export_desktop_onnx.py` manifest template and parity gate logic |
| `desktop/Cargo.toml` | Cargo workspace manifest for the 6 desktop crates |
| `desktop/crates/splat-core/src/{lib,image_io,mask,moge_post,bg_align,lifting,pack,ply}.rs` | Headless pure-Rust image/EXIF loader, mask ops, tilt padding, MoGe-2 `.infer()`, Poisson `1/Z` stitching, SVD lifting, `.splat` packer, metric `.ply` writer |
| `desktop/crates/splat-core/tests/golden_parity.rs` | Golden numerical parity tests comparing `splat-core` outputs against Python fixtures |
| `desktop/crates/splat-models/src/{lib,manifest,gdrive,store}.rs` | Static `manifest.json` + local `config.json` override, Google Drive confirmation/resumable downloader, SHA-256 verification, local folder import |
| `desktop/crates/splat-models/tests/downloader.rs` | Mock HTTP server tests for Google Drive interstitials, HTML quota rejection, `.part` resume, SHA-256, and local import |
| `desktop/crates/splat-infer/src/{lib,session,pipeline}.rs` | Sequential `ort` ONNX Runtime runner (DirectML EP + CPU fallback + CPU routing for full-res LaMa), progress/timing events, cancellation |
| `desktop/crates/splat-infer/tests/fallback_and_cancel.rs` | Mock runner tests for DirectML fallback, LaMa CPU EP routing, mid-pipeline cancellation, plus ignored live ONNX E2E test |
| `desktop/crates/splat-render/src/{lib,camera,shader.wgsl,renderer}.rs` | `wgpu` 3D Gaussian splat renderer (`+0.1` EWA filter, 2.8σ quads, premultiplied alpha), clamped tilt/zoom/pan camera math, offscreen RGBA readback |
| `desktop/crates/splat-render/tests/camera_and_offscreen.rs` | Camera parity tests (`viewer_zoom.test.mjs`) and headless `wgpu` offscreen render tests |
| `desktop/crates/splat-video/src/{lib,orbit,mf_writer}.rs` | Elliptical orbit sampling (`loopOrbitAngles`) and Windows Media Foundation (`IMFSinkWriter`) H.264 `.mp4` encoder |
| `desktop/crates/splat-video/tests/orbit_and_encode.rs` | Dimension clamping, orbit parity, Media Foundation H.264 `.mp4` encoding, and missing-codec error mapping tests |
| `desktop/crates/splat-app/src/{main,state,worker,mask_canvas,ui}.rs` | `eframe` native GUI, background worker channels, 2D Mask Editor, `egui_wgpu` 3D viewport, file pickers, drag-and-drop, embedded `example.webp` |
| `desktop/crates/splat-app/tests/mask_canvas.rs` | Mask brush/undo/reset/edge-clamp tests (`mask_editor.test.mjs` parity) and no-subject UI flow test |
| `desktop/installer/{manifest.example.json,splat-studio.nsi,build_installer.ps1}` | Committed manifest template, NSIS per-user `.exe` installer script, and release staging script |
| `docs/kb/{README,tools,decisions,run-history}.md` & `README.md` | Documentation sync per `AGENTS.md` |

---

### Task 1: Sync Branch onto `main` (`649cc57`), Provision Dev Toolchain & Scaffold Cargo Workspace

**Files:**
- Modify: `.gitignore`
- Create: `desktop/Cargo.toml`
- Create: `desktop/crates/splat-core/{Cargo.toml,src/lib.rs}`
- Create: `desktop/crates/splat-models/{Cargo.toml,src/lib.rs}`
- Create: `desktop/crates/splat-infer/{Cargo.toml,src/lib.rs}`
- Create: `desktop/crates/splat-render/{Cargo.toml,src/lib.rs}`
- Create: `desktop/crates/splat-video/{Cargo.toml,src/lib.rs}`
- Create: `desktop/crates/splat-app/{Cargo.toml,src/main.rs}`

**Interfaces:**
- Produces: Compilable Cargo workspace at `desktop/` with crate names `splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`, aligned on `main` (`649cc57`) `splat_studio/`.

- [ ] **Step 1: Sync worktree branch onto `main` (`649cc57`) and verify `splat_studio/` exists**

Run: `git rebase main; git rev-parse --short HEAD; Test-Path splat_studio/server.py`
Expected: `HEAD` includes `649cc57` (or clean fast-forward/rebase) and `Test-Path splat_studio/server.py` prints `True`.

- [ ] **Step 2: Provision missing Rust & Windows installer dev tools**

Install `rustup` (`x86_64-pc-windows-msvc` stable), verify Visual Studio C++ Build Tools + Windows SDK (`link.exe`), and install NSIS (`makensis`) if not already present.
Run: `rustc --version; cargo --version; makensis /VERSION`
Expected: `rustc` (`1.8x+`), `cargo`, and `makensis` all print versions with exit code `0`.

- [ ] **Step 3: Add `.gitignore` rules for Rust artifacts and private Google Drive manifest**

Append `desktop/target/`, `desktop/installer/manifest.local.json`, `desktop/installer/*.exe`, and `models/onnx/` to `.gitignore`.

- [ ] **Step 4: Create `desktop/Cargo.toml` and minimal stub crates**

Create `desktop/Cargo.toml` (`resolver = "2"`, listing all 6 member crates and shared `[workspace.package]` metadata: `edition = "2021"`, `license = "MIT"`), stub `src/lib.rs` (plus one `workspace_smoke` `#[test]` in `splat-core`) and `splat-app/src/main.rs` (`fn main() {}`).

- [ ] **Step 5: Verify workspace compiles, passes lint, and formats cleanly**

Run: `cargo test --workspace --manifest-path desktop/Cargo.toml; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo fmt --manifest-path desktop/Cargo.toml --check`
Expected: `test workspace_smoke ... ok`, 0 clippy warnings, exit code `0`.

- [ ] **Step 6: Commit**

```powershell
git add .gitignore desktop/Cargo.toml desktop/crates
git commit -m "chore(desktop): scaffold 6-crate Rust workspace on main baseline"
```

---

### Task 2: Phase 0 ONNX Export, Golden Fixtures & DirectML Parity Gate (`tools/export_desktop_onnx.py`)

**Files:**
- Create: `tools/export_desktop_onnx.py`
- Create: `desktop/installer/manifest.example.json`
- Test: `tests/test_export_desktop_onnx.py`
- Modify: `docs/kb/run-history.md` (record Phase 0 empirical findings)

**Interfaces:**
- Consumes: `splat_studio.layered.{matting,inpaint,foreground,bg_align,pipeline}` and `web/assets/example.webp`.
- Produces:
  - `ModelArtifact(id: str, filename: str, bytes: int, sha256: str, inputs: list[str], outputs: list[str])`
  - `ParityReport(birefnet_iou: float, lama_fullres_ep: str, lama_psnr: float, moge_depth_rel_err: float, moge_normal_cos: float)`
  - `export_birefnet(out_path: Path) -> ModelArtifact`
  - `export_lama(out_path: Path) -> ModelArtifact`
  - `export_moge2(out_path: Path) -> ModelArtifact`
  - `write_manifest_template(artifacts: list[ModelArtifact], dest: Path) -> None`
  - `verify_onnx_parity(models_dir: Path, sample_path: Path, fixtures_dir: Path | None = None) -> ParityReport`
  - Thresholds enforced: `birefnet_iou >= 0.98`, `moge_depth_rel_err <= 0.02`, `moge_normal_cos >= 0.98`, `lama_fullres_ep in {"DirectML", "CPU"}`.

- [ ] **Step 1: Write failing unit tests for manifest template & parity thresholds**

```python
# tests/test_export_desktop_onnx.py
import json
from pathlib import Path
from tools.export_desktop_onnx import (
    ModelArtifact,
    ParityReport,
    assert_parity_thresholds,
    write_manifest_template,
)


def test_write_manifest_template_uses_placeholders_only(tmp_path: Path) -> None:
    artifacts = [
        ModelArtifact("birefnet", "birefnet.onnx", 1234, "a" * 64, ["input"], ["output"]),
        ModelArtifact("lama", "lama.onnx", 5678, "b" * 64, ["image", "mask"], ["inpainted"]),
        ModelArtifact("moge2", "moge2.onnx", 9012, "c" * 64, ["image", "num_tokens"], ["points", "normal", "mask", "metric_scale"]),
    ]
    out = tmp_path / "manifest.example.json"
    write_manifest_template(artifacts, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["models"]) == 3
    for entry in data["models"]:
        assert entry["gdrive_file_id"].startswith("REPLACE_WITH_")
        assert len(entry["sha256"]) == 64
        assert "drive.google.com" not in json.dumps(data)


def test_parity_thresholds_reject_regression() -> None:
    ok = ParityReport(0.99, "CPU", 35.0, 0.01, 0.995)
    assert_parity_thresholds(ok)
    bad = ParityReport(0.95, "CPU", 35.0, 0.01, 0.995)
    try:
        assert_parity_thresholds(bad)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --no-sync pytest tests/test_export_desktop_onnx.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.export_desktop_onnx'`.

- [ ] **Step 3: Implement `tools/export_desktop_onnx.py` following `AGENTS.md` (<=80 chars, strict mypy)**

Implement:
- `export_birefnet`: loads `ZhengPeng7/BiRefNet`, traces `1×3×1024×1024` input to ONNX opset 17 (rewriting/avoiding any DirectML-incompatible `DeformConv` if needed).
- `export_lama`: converts `models/big-lama.pt` (using ONNX-compatible `rfft2`/`irfft2` decomposition if supported by opset 17+ or `onnxruntime`) with dynamic `(H, W)` multiple-of-8 up to `1536px`.
- `export_moge2`: loads `microsoft/moge-2-vitl-normal`, sets `model.onnx_compatible_mode = True`, exports `forward(image, num_tokens)` -> `(points, normal, mask, metric_scale)` with dynamic `H, W`.
- `verify_onnx_parity`: runs DirectML EP first (and per User decision, routes full-res `1536px` LaMa to CPU EP if DirectML rejects its FFT ops) using `onnxruntime-directml` in a temporary probe/dev check, compares against PyTorch `splat_studio` on `sample_path`, optionally saves `.npy`/`.bin` golden fixtures (`example_mask.bin`, `example_bg_pts.bin`, `example_fg_pts.bin`, `example_aligned_pts.bin`, `example_splat_meta.json`), and asserts `assert_parity_thresholds`.
- `write_manifest_template`: writes `desktop/installer/manifest.example.json` with `REPLACE_WITH_GDRIVE_FILE_ID_<MODEL>` placeholders and real SHA-256 + byte counts.

- [ ] **Step 4: Run unit tests and Python quality gates**

Run: `uv run --no-sync pytest tests/test_export_desktop_onnx.py -v; uv run --no-sync ruff check tools/export_desktop_onnx.py tests/test_export_desktop_onnx.py; uv run --no-sync mypy tools/export_desktop_onnx.py tests/test_export_desktop_onnx.py`
Expected: PASS (0 mypy/ruff issues).

- [ ] **Step 5: Run live Phase 0 ONNX export + DirectML parity gate on `web/assets/example.webp`**

Run: `uv run --no-sync python -m tools.export_desktop_onnx --out models/onnx --verify --emit-fixtures desktop/crates/splat-core/tests/fixtures --manifest desktop/installer/manifest.example.json`
Expected: All 3 `.onnx` files exported, `birefnet_iou >= 0.98`, `moge_depth_rel_err <= 0.02`, `moge_normal_cos >= 0.98`, `lama_fullres_ep` empirically determined (`DirectML` or `CPU`), and `desktop/installer/manifest.example.json` + golden fixtures written.

- [ ] **Step 6: Record Phase 0 empirical findings in `docs/kb/run-history.md` and commit**

Append exact Phase 0 metrics (model sizes, precision, tensor names, LaMa EP routing, parity numbers) to `docs/kb/run-history.md`. (Commit `desktop/crates/splat-core/tests/fixtures` only if tiny `<2 MB` downsampled fixtures, or keep gitignored and regenerate via script; keep `manifest.example.json` committed.)
```powershell
git add tools/export_desktop_onnx.py tests/test_export_desktop_onnx.py desktop/installer/manifest.example.json docs/kb/run-history.md
git commit -m "feat(desktop): add Phase 0 ONNX export and DirectML parity gate"
```

---

### Task 3: `splat-core` — Image/EXIF Loader, Mask Processing & Tilt Border Padding

**Files:**
- Modify: `desktop/crates/splat-core/Cargo.toml` (`image`, `kamadak-exif`, `thiserror`)
- Modify: `desktop/crates/splat-core/src/lib.rs`
- Create: `desktop/crates/splat-core/src/image_io.rs`
- Create: `desktop/crates/splat-core/src/mask.rs`

**Interfaces:**
- Produces:
  - `CoreError` (`UnsupportedFormat`, `TooManyPixels`, `InvalidInput`, `Io`)
  - `RgbImage { pub width: u32, pub height: u32, pub data: Vec<u8> }`
  - `GrayImage { pub width: u32, pub height: u32, pub data: Vec<u8> }`
  - `MaskF32 { pub width: u32, pub height: u32, pub data: Vec<f32> }`
  - `read_image(path: &Path) -> Result<(RgbImage, f32), CoreError>` (JPEG/PNG/WebP `<= 32_000_000` px; EXIF orientation transpose; tags `41989`/`37386`, `<10.0` × `8.4`, fallback `30.0`, `focal = focal_35 * hypot(w, h) / hypot(36, 24)`)
  - `MaskSettings { pub edge_grow: i32, pub edge_feather: i32, pub inpaint_bg: bool }` (`MaskSettings::new` clamps `edge_grow` to `[-10, 10]` and `edge_feather` to `[0, 10]`)
  - `postprocess_mask(mask: &GrayImage, settings: &MaskSettings) -> MaskF32`
  - `dilate_inpaint_mask(alpha: &MaskF32) -> GrayImage` (`alpha > 0.05`, elliptical radius `clamp(round(max(h, w) * 0.01), 8, 32)`)
  - `compute_coverage(mask: &GrayImage) -> f32` and `is_no_subject(mask: &GrayImage) -> bool` (`< 0.01 || > 0.95`)
  - `compute_tilt_border_pad(width: u32, height: u32, focal_px: f32) -> u32`
  - `pad_for_outpaint(rgb: &RgbImage, hole_mask: &GrayImage, pad: u32) -> (RgbImage, GrayImage)`
  - `pad_to_multiple_8_rgb(img: &RgbImage) -> (RgbImage, (u32, u32))`, `pad_to_multiple_8_gray(...)`, `unpad_rgb(...)`

- [ ] **Step 1: Write failing tests in `image_io.rs` and `mask.rs` (including Review Focus #2)**

```rust
// In image_io.rs #[cfg(test)]
#[test]
fn test_exif_orientation_6_and_sub_10mm_focal_length() {
    // Build minimal JPEG in memory with 16x12 pixel dimensions, EXIF Orientation=6 (90° CW),
    // and FocalLength=5mm (no FocalLengthIn35mmFilm).
    // Assert read_image returns (width=12, height=16) and focal == 42.0 * hypot(12, 16) / hypot(36.0, 24.0) within 1e-3.
}

#[test]
fn test_rejects_over_32mp_and_unsupported_format() {
    // Assert dimensions > 32_000_000 return Err(CoreError::TooManyPixels) and BMP/GIF returns Err(CoreError::UnsupportedFormat).
}

// In mask.rs #[cfg(test)]
#[test]
fn test_mask_settings_clamps_and_tilt_pad_matches_python() {
    let s = MaskSettings::new(-99, 99, false);
    assert_eq!((s.edge_grow, s.edge_feather, s.inpaint_bg), (-10, 10, false));
    assert_eq!(compute_tilt_border_pad(1200, 800, 1000.0), 183);
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml`
Expected: FAIL with unresolved symbols.

- [ ] **Step 3: Implement `image_io.rs` and `mask.rs`**

Match `splat_studio/model.py::read_image`, `splat_studio/layered/matting.py`, and `splat_studio/layered/inpaint.py` constants (`MAX_PIXELS = 32_000_000`, `VIEWER_MAX_TILT_RAD = PI / 20.0`, `VIEWER_TILT_COVERAGE = 0.2`, `_BORDER_PAD_SAFETY = 1.15`, `_MAX_PAD_RATIO = 0.28`).

- [ ] **Step 4: Run tests and clippy to verify pass**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml; cargo clippy -p splat-core --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-core
git commit -m "feat(splat-core): add EXIF image loader, mask ops, and tilt border padding"
```

---

### Task 4: `splat-core` — MoGe-2 `.infer()` Post-Processing & Hybrid `bg_align` Poisson Stitching

**Files:**
- Modify: `desktop/crates/splat-core/src/lib.rs`
- Create: `desktop/crates/splat-core/src/moge_post.rs`
- Create: `desktop/crates/splat-core/src/bg_align.rs`

**Interfaces:**
- Consumes: `RgbImage`, `GrayImage`, `MaskF32` (Task 3).
- Produces:
  - `PointMap { pub width: u32, pub height: u32, pub xyz: Vec<[f32; 3]> }`
  - `NormalMap { pub width: u32, pub height: u32, pub nrm: Vec<[f32; 3]> }`
  - `MogeInput { pub tensor_chw: Vec<f32>, pub width: u32, pub height: u32, pub num_tokens: u32 }`
  - `moge_preprocess(rgb: &RgbImage, num_tokens: u32) -> MogeInput`
  - `moge_postprocess(raw_points: &[f32], raw_normals: &[f32], raw_mask: &[f32], raw_hw: (u32, u32), metric_scale: f32, target_hw: (u32, u32), fov_x_deg: f32) -> (PointMap, NormalMap)`
  - `align_moge_background(bg_pts: &PointMap, bg_nrm: &NormalMap, fg_pts: &PointMap, fg_nrm: &NormalMap, hole_mask: &GrayImage, pad: u32) -> (PointMap, NormalMap)`

- [ ] **Step 1: Write failing tests for `moge_post` and `bg_align` continuity**

```rust
// In bg_align.rs #[cfg(test)]
#[test]
fn test_align_moge_background_stitches_hole_seam_and_extrapolates_border() {
    // Construct synthetic 64x64 fg_pts (known smooth depth) and 80x80 (pad=8) bg_pts scaled by 1.8x with +0.4 offset.
    // Assert:
    // 1. Outside hole (pad..pad+64), output xyz matches fg_pts within 1e-5.
    // 2. Maximum |1/Z_out - 1/Z_fg| jump across the 1-pixel hole boundary is < 1e-2.
    // 3. All border pad pixels are finite, positive Z > 1e-4, and all normals have length ~1.0.
}

#[test]
fn test_moge_postprocess_applies_known_fov_x_and_normalizes_normals() {
    // Verify point X/Z ratios at image edges match tan(fov_x_deg / 2) within 1e-3 and normals are unit length.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `moge_post.rs` and `bg_align.rs`**

Port Microsoft MoGe-2's `.infer()` known-`fov_x` focal/shift recovery and `splat_studio/layered/bg_align.py` (damped Poisson `1/Z` hole stitching via sparse CG/Gauss-Seidel on the downsampled working grid, damped edge-slope border extrapolation, and local finite-difference normal recomputation).

- [ ] **Step 4: Run tests and golden fixture parity assertion (`<= 2%` median relative depth error vs Task 2 fixtures if present)**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-core
git commit -m "feat(splat-core): implement MoGe-2 post-processing and hybrid Poisson bg_align"
```

---

### Task 5: `splat-core` — Foreground Lifting, Budgeted `.splat` Packing & Metric `.ply` Export

**Files:**
- Modify: `desktop/crates/splat-core/src/lib.rs`
- Create: `desktop/crates/splat-core/src/lifting.rs`
- Create: `desktop/crates/splat-core/src/pack.rs`
- Create: `desktop/crates/splat-core/src/ply.rs`
- Create: `desktop/crates/splat-core/tests/golden_parity.rs`

**Interfaces:**
- Consumes: `RgbImage`, `GrayImage`, `MaskF32`, `PointMap`, `NormalMap` (Tasks 3–4).
- Produces:
  - `Gaussians3D { pub means: Vec<[f32; 3]>, pub scales: Vec<[f32; 3]>, pub quats: Vec<[f32; 4]>, pub colors_lin: Vec<[f32; 3]>, pub opacities: Vec<f32> }`
  - `LiftConfig { pub max_long_edge: u32, pub alpha_threshold: f32, pub radius_factor: f32, pub normal_thickness: f32, pub max_grazing_stretch: f32, pub opacity_overlap: f32 }` with `LiftConfig::default_fg()` (`4096, 0.08, 1.25, 0.15, 3.0, 2.5`) and `LiftConfig::default_bg(budget: usize, orig_hw: (u32, u32))` (`max_grazing_stretch = 12.0`, `alpha_threshold = 0.5`, `radius_factor = 1.3`, `opacity_overlap = 1.0`)
  - `clean_foreground_edge_depth(pts: &PointMap, nrm: &NormalMap, alpha: &MaskF32) -> (PointMap, NormalMap)`
  - `decontaminate_edge_colors(rgb: &RgbImage, alpha: &MaskF32) -> RgbImage`
  - `lift_gaussians(rgb: &RgbImage, alpha: &MaskF32, pts: &PointMap, nrm: &NormalMap, focal_px: f32, ndc_size: Option<(f32, f32)>, cfg: &LiftConfig) -> Gaussians3D`
  - `push_in_hole_bg_behind_fg(bg: &mut Gaussians3D, fg: &Gaussians3D, hole_mask: &GrayImage, camera_xy: (f32, f32))`
  - `merge_gaussians(fg: &Gaussians3D, bg: &Gaussians3D) -> Gaussians3D`
  - `PackedScene { pub splat_bytes: Vec<u8>, pub splat_count: usize, pub width: u32, pub height: u32, pub focal: f32, pub center_depth: f32 }`
  - `pack_budgeted_scene(fg: &Gaussians3D, bg: &Gaussians3D, limit: usize, camera_xy: (f32, f32), dims: (u32, u32, f32)) -> PackedScene` (`limit` default `1_000_000`, 32 bytes/splat: `xyz` f32×3, `scales` f32×3, `rgba` u8×4, `quat` wxyz u8×4; back-to-front sort; BG before FG on equal-distance ties; unused BG slots reassigned to FG)
  - `export_metric_ply(merged: &Gaussians3D, focal: f32, width: u32, height: u32, out_path: &Path) -> Result<(), CoreError>`

- [ ] **Step 1: Write failing tests in `golden_parity.rs` (including Review Focus #3)**

```rust
// desktop/crates/splat-core/tests/golden_parity.rs
#[test]
fn test_empty_foreground_no_subject_does_not_panic_or_emit_nan() {
    // 32x32 zero-alpha foreground + valid background -> pack_budgeted_scene & export_metric_ply
    // Assert packed.splat_count > 0, packed.splat_bytes.len() == packed.splat_count * 32,
    // and export_metric_ply succeeds with finite f32 bytes.
}

#[test]
fn test_pack_budgeted_scene_ties_draw_bg_before_fg_and_push_in_hole_bg() {
    // Place 1 FG splat and 1 in-hole BG splat at identical Z=2.0 -> push_in_hole_bg_behind_fg moves BG behind FG,
    // and on equal-distance tie in pack_budgeted_scene BG byte record precedes FG byte record.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `lifting.rs`, `pack.rs`, and `ply.rs`**

Match `splat_studio/layered/foreground.py`, `splat_studio/layered/merge.py`, `splat_studio/model.py::pack_scene`, and `splat_studio/gaussians.py` (including `1536×1536` intrinsics unprojection and finite-logit clamping `[1e-5, 1.0 - 1e-4]`).

- [ ] **Step 4: Run tests and clippy**

Run: `cargo test -p splat-core --manifest-path desktop/Cargo.toml; cargo clippy -p splat-core --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-core
git commit -m "feat(splat-core): add Gaussian lifting, budgeted .splat packer, and metric .ply export"
```

---

### Task 6: `splat-models` — Static Manifest, Google Drive Downloader & Local Folder Import

**Files:**
- Modify: `desktop/crates/splat-models/Cargo.toml` (`reqwest` blocking/rustls, `serde`, `serde_json`, `sha2`, `hex`, `thiserror`)
- Modify: `desktop/crates/splat-models/src/lib.rs`
- Create: `desktop/crates/splat-models/src/manifest.rs`
- Create: `desktop/crates/splat-models/src/gdrive.rs`
- Create: `desktop/crates/splat-models/src/store.rs`
- Create: `desktop/crates/splat-models/tests/downloader.rs`

**Interfaces:**
- Produces:
  - `ModelId { BiRefNet, LaMa, MoGe2 }`
  - `ModelEntry { pub id: ModelId, pub filename: String, pub bytes: u64, pub sha256: String, pub gdrive_file_id: String, pub mirror_urls: Vec<String> }`
  - `Manifest { pub version: u32, pub models: Vec<ModelEntry> }`
  - `ModelState { Ready, Missing, Corrupted(String) }`
  - `DownloadProgress { pub model: ModelId, pub downloaded_bytes: u64, pub total_bytes: u64 }`
  - `ModelError` (`ManifestMissing`, `DriveQuotaOrHtml`, `ChecksumMismatch`, `Cancelled`, `Http`, `Io`)
  - `ModelStore::new(install_dir: PathBuf, data_dir: PathBuf) -> Result<Self, ModelError>` (reads `install_dir/manifest.json` with optional `data_dir/config.json` override; never fetches from GitHub)
  - `ModelStore::status(&self) -> Vec<(ModelEntry, ModelState)>`
  - `ModelStore::model_path(&self, id: ModelId) -> PathBuf`
  - `ModelStore::download_missing(&self, progress: impl Fn(DownloadProgress), cancel: &AtomicBool) -> Result<(), ModelError>`
  - `ModelStore::import_local_folder(&self, folder: &Path) -> Result<Vec<ModelId>, ModelError>`

- [ ] **Step 1: Write failing tests in `downloader.rs` (including Review Focus #1)**

```rust
// desktop/crates/splat-models/tests/downloader.rs
#[test]
fn test_gdrive_confirmation_redirect_succeeds_and_verifies_sha256() {
    // Start local TcpListener mock HTTP server:
    // 1st GET -> 200 text/html Google Drive confirmation form with confirm=t&uuid=123 pointing to /download
    // 2nd GET /download -> 200 application/octet-stream with payload bytes matching manifest sha256.
    // Assert download_missing succeeds and ModelState::Ready for all models.
}

#[test]
fn test_gdrive_html_quota_page_rejected_without_corrupting_part() {
    // Mock server returns 200 text/html "Download quota exceeded" (no confirm form).
    // Pre-populate .part with valid partial bytes.
    // Assert download_missing returns Err(ModelError::DriveQuotaOrHtml), .part was NOT overwritten with HTML,
    // and final .onnx file was NOT created.
}

#[test]
fn test_import_local_folder_validates_sha256_and_copies_ready() {
    // Copy valid + invalid sha256 files into temp import dir -> assert valid models become ModelState::Ready
    // and corrupted file returns Err(ModelError::ChecksumMismatch).
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-models --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `manifest.rs`, `gdrive.rs`, and `store.rs`**

Implement:
- `manifest.rs`: deserializes `manifest.json` (`install_dir`) and optional `%LOCALAPPDATA%\SplatStudio\config.json` per-model URL/ID overrides; rejects any placeholder `REPLACE_WITH_` ID at download time with a clear message guiding to local import.
- `gdrive.rs`: handles `Range: bytes=<offset>-` `.part` resume, parses Google Drive's `<form id="download-form" action="...">` hidden inputs (`id`, `export`, `confirm`, `uuid`), rejects `text/html` final responses (`DriveQuotaOrHtml`), streams to `.part` while hashing SHA-256, atomically renames to `<filename>` only on exact hash match.
- `store.rs`: checks file presence + byte length + SHA-256, implements `import_local_folder`.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo test -p splat-models --manifest-path desktop/Cargo.toml; cargo clippy -p splat-models --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-models
git commit -m "feat(splat-models): add static manifest, Google Drive downloader, and local import"
```

---

### Task 7: `splat-infer` — Sequential ONNX Runtime Pipeline with DirectML & CPU Fallback

**Files:**
- Modify: `desktop/crates/splat-infer/Cargo.toml` (`ort` with `directml`, `ndarray`, `thiserror`)
- Modify: `desktop/crates/splat-infer/src/lib.rs`
- Create: `desktop/crates/splat-infer/src/session.rs`
- Create: `desktop/crates/splat-infer/src/pipeline.rs`
- Create: `desktop/crates/splat-infer/tests/fallback_and_cancel.rs`

**Interfaces:**
- Consumes: `splat-core` (Tasks 3–5), `ModelStore`, `ModelId` (Task 6).
- Produces:
  - `ExecutionDevice { DirectMl, CpuFallback(String) }`
  - `StageTiming { pub stage: String, pub seconds: f32 }`
  - `PipelineEvent { StageStarted(String), Progress(u8), DeviceChanged(ExecutionDevice), Completed, Cancelled, Error(String) }`
  - `SegmentResult { pub source_rgb: RgbImage, pub focal: f32, pub mask: GrayImage, pub coverage: f32, pub no_subject_detected: bool, pub elapsed_s: f32 }`
  - `SceneResult { pub packed: PackedScene, pub merged: Gaussians3D, pub timings: Vec<StageTiming>, pub device: ExecutionDevice }`
  - `InferenceEngine::new(store: ModelStore) -> Self`
  - `InferenceEngine::segment(&self, image_path: &Path, on_event: &(dyn Fn(PipelineEvent) + Sync), cancel: &AtomicBool) -> Result<SegmentResult, InferError>`
  - `InferenceEngine::reconstruct_layered(&self, seg: &SegmentResult, edited_mask: &GrayImage, settings: &MaskSettings, splat_limit: usize, on_event: &(dyn Fn(PipelineEvent) + Sync), cancel: &AtomicBool) -> Result<SceneResult, InferError>`
  - `InferenceEngine::reconstruct_full(&self, image_path: &Path, splat_limit: usize, on_event: &(dyn Fn(PipelineEvent) + Sync), cancel: &AtomicBool) -> Result<SceneResult, InferError>`

- [ ] **Step 1: Write failing tests in `fallback_and_cancel.rs` (including Review Focus #4)**

```rust
// desktop/crates/splat-infer/tests/fallback_and_cancel.rs
#[test]
fn test_directml_failure_falls_back_to_cpu_ep_and_reports_event() {
    // Fake SessionFactory fails on DirectML session creation, succeeds on CpuFallback.
    // Assert pipeline completes and emits PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_)).
}

#[test]
fn test_lama_routes_to_cpu_ep_at_full_resolution() {
    // Configure LaMa DirectML capability to reject FFT op (or Task 2 CPU-route flag).
    // Assert LaMa receives full multiple-of-8 padded resolution (up to 1536px, NOT 512px) on CPU EP.
}

#[test]
fn test_cancellation_stops_between_stages() {
    // Set cancel AtomicBool true inside StageStarted("inpaint") callback.
    // Assert reconstruct_layered returns Err(InferError::Cancelled) without invoking MoGe-2.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-infer --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `session.rs` and `pipeline.rs`**

Implement:
- `session.rs`: `ort::Session` builder attaching `DirectMLExecutionProvider` with `disable_metacommands(false)` and automatic single-retry onto CPU EP; encodes Task 2's empirical LaMa EP policy (full-resolution `<=1536px` multiple-of-8 on CPU EP if DirectML rejects FFT ops). Drop each `Session` immediately at the end of its stage scope.
- `pipeline.rs`: orchestrates `segment` (BiRefNet `1024×1024`), `reconstruct_layered` (`postprocess_mask` → optional LaMa outpaint+inpaint → MoGe-2 BG pass → MoGe-2 FG pass → `align_moge_background` → `clean_foreground_edge_depth` + `decontaminate_edge_colors` + FG/BG `lift_gaussians` → `push_in_hole_bg_behind_fg` → `merge_gaussians` → `pack_budgeted_scene`), and `reconstruct_full` (LaMa border outpaint → single-pass MoGe-2 → lift → pack). Check `cancel.load(Ordering::Relaxed)` before/after every ONNX stage.
- Add `#[ignore]` live integration test `test_live_onnx_pipeline_on_example_webp` loading `models/onnx` + `web/assets/example.webp`.

- [ ] **Step 4: Run unit tests, live `--ignored` ONNX test, and clippy**

Run: `cargo test -p splat-infer --manifest-path desktop/Cargo.toml; cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored; cargo clippy -p splat-infer --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-infer
git commit -m "feat(splat-infer): add sequential ORT DirectML/CPU inference pipeline"
```

---

### Task 8: `splat-render` — `wgpu` 3D Gaussian Splat Renderer & Camera Controller

**Files:**
- Modify: `desktop/crates/splat-render/Cargo.toml` (`wgpu`, `bytemuck`, `glam`, `pollster`, `thiserror`)
- Modify: `desktop/crates/splat-render/src/lib.rs`
- Create: `desktop/crates/splat-render/src/camera.rs`
- Create: `desktop/crates/splat-render/src/shader.wgsl`
- Create: `desktop/crates/splat-render/src/renderer.rs`
- Create: `desktop/crates/splat-render/tests/camera_and_offscreen.rs`

**Interfaces:**
- Consumes: `PackedScene` (Task 5).
- Produces:
  - `CameraState { pub yaw: f32, pub pitch: f32, pub zoom: f32, pub pan: [f32; 2] }`
  - Constants: `MAX_TILT = PI / 20.0`, `TILT_COVERAGE = 0.2`, `MIN_ZOOM = 0.5`, `MAX_ZOOM = 4.0`, `BG_CLEAR_RGBA: [f64; 4]` (solid dark clear color matching `#0b0d12`)
  - `clamp_zoom(zoom: f32) -> f32`, `clamp_pan(pan: [f32; 2], zoom: f32) -> [f32; 2]`, `zoom_around_point(pan: [f32; 2], zoom: f32, factor: f32, anchor: [f32; 2]) -> (f32, [f32; 2])`, `max_tilt_angle(width: u32, height: u32, focal: f32) -> f32`, `clamp_tilt(yaw: f32, pitch: f32, width: u32, height: u32, focal: f32) -> (f32, f32)`, `center_depth(splat_bytes: &[u8], fallback: f32) -> f32`
  - `SplatRenderer::new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self`
  - `SplatRenderer::upload_scene(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &PackedScene)`
  - `SplatRenderer::render_to_pass<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, queue: &wgpu::Queue, camera: &CameraState, viewport_px: (u32, u32), dpr: f32)`
  - `SplatRenderer::render_offscreen_rgba(&self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &CameraState, size: (u32, u32)) -> Result<Vec<u8>, RenderError>`

- [ ] **Step 1: Write failing tests in `camera_and_offscreen.rs`**

```rust
// desktop/crates/splat-render/tests/camera_and_offscreen.rs
#[test]
fn test_camera_math_matches_viewer_zoom_mjs() {
    assert_eq!(clamp_zoom(0.1), 0.5);
    assert_eq!(clamp_zoom(10.0), 4.0);
    assert_eq!(clamp_pan([1.0, -1.0], 1.0), [0.0, 0.0]);
    let (z, p) = zoom_around_point([0.0, 0.0], 1.0, 2.0, [0.25, -0.25]);
    assert!((z - 2.0).abs() < 1e-6);
    assert!((p[0] + 0.25).abs() < 1e-6 && (p[1] - 0.25).abs() < 1e-6);
    let (cy, cp) = clamp_tilt(1.0, 1.0, 1200, 800, 1000.0);
    assert!((cy.hypot(cp) - max_tilt_angle(1200, 800, 1000.0)).abs() < 1e-5);
}

#[test]
fn test_offscreen_render_draws_synthetic_centered_splat() {
    // Request headless wgpu adapter/device (allowing software fallback), upload 1 bright red splat at (0,0,2),
    // render_offscreen_rgba(64, 64) -> assert center pixel R > 200 and corner pixel matches solid dark background.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `camera.rs`, `shader.wgsl`, and `renderer.rs`**

Port `web/viewer.js` vertex/fragment shader (`+ 0.1` EWA screen-space covariance filter, `2.8` sigma quad, `768.0` max radius clamp, `wxyz` quaternion unpacking, `exp(-0.5 * dot(local, local))`, premultiplied alpha `ONE / ONE_MINUS_SRC_ALPHA`, DPR capped at `2.0`), uploading the 32-byte splat buffer as instanced storage/vertex data (`4` vertices per instance).

- [ ] **Step 4: Run tests and clippy**

Run: `cargo test -p splat-render --manifest-path desktop/Cargo.toml; cargo clippy -p splat-render --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-render
git commit -m "feat(splat-render): add wgpu 3D Gaussian splat renderer and camera math"
```

---

### Task 9: `splat-video` — Windows Media Foundation H.264 `.mp4` Orbit Encoder

**Files:**
- Modify: `desktop/crates/splat-video/Cargo.toml` (`windows` crate with `Win32_Media_MediaFoundation`, `Win32_System_Com`, `thiserror`)
- Modify: `desktop/crates/splat-video/src/lib.rs`
- Create: `desktop/crates/splat-video/src/orbit.rs`
- Create: `desktop/crates/splat-video/src/mf_writer.rs`
- Create: `desktop/crates/splat-video/tests/orbit_and_encode.rs`

**Interfaces:**
- Consumes: `SplatRenderer`, `CameraState`, `max_tilt_angle`, `PackedScene` (Tasks 5 & 8).
- Produces:
  - `VideoConfig { pub duration_ms: u32, pub fps: u32, pub max_edge: u32, pub bitrate: u32 }` (`Default`: `4000, 30, 1280, 8_000_000`)
  - `VideoError { MediaFeaturePackMissing(String), Io(std::io::Error), Encode(String), Cancelled }`
  - `export_video_size(width: u32, height: u32, max_edge: u32) -> (u32, u32)`
  - `loop_orbit_angles(progress: f32, max_angle: f32, vertical_ratio: f32) -> (f32, f32)`
  - `encode_rgba_frames_to_mp4(frames: &[Vec<u8>], width: u32, height: u32, out_path: &Path, cfg: &VideoConfig) -> Result<(), VideoError>`
  - `export_loop_mp4(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &SplatRenderer, scene: &PackedScene, out_path: &Path, cfg: &VideoConfig, on_frame: &(dyn Fn(u32, u32) + Sync), cancel: &AtomicBool) -> Result<(), VideoError>`

- [ ] **Step 1: Write failing tests in `orbit_and_encode.rs` (including Review Focus #5)**

```rust
// desktop/crates/splat-video/tests/orbit_and_encode.rs
#[test]
fn test_odd_and_oversized_dimensions_round_to_even_max_1280() {
    assert_eq!(export_video_size(2561, 1441, 1280), (1280, 720));
    assert_eq!(export_video_size(1, 1, 1280), (2, 2));
}

#[test]
fn test_loop_orbit_angles_parity() {
    let (y0, p0) = loop_orbit_angles(0.0, 0.1, 0.5);
    let (y1, p1) = loop_orbit_angles(1.0, 0.1, 0.5);
    assert!((y0 - y1).abs() < 1e-6 && (p0 - p1).abs() < 1e-6);
    assert!(y0.abs() < 1e-6 && (p0 + 0.045).abs() < 1e-6);
}

#[test]
fn test_mf_encodes_valid_ftyp_mp4_from_synthetic_frames() {
    // Encode 6 synthetic 64x64 RGBA frames to temp .mp4 -> assert file exists, size > 512,
    // and bytes[4..8] == b"ftyp" (or skips gracefully only if MF reports MediaFeaturePackMissing).
}

#[test]
fn test_mf_missing_codec_maps_to_media_feature_pack_error() {
    // Assert HRESULT MF_E_TOPO_CODEC_NOT_FOUND / REGDB_E_CLASSNOTREG maps to VideoError::MediaFeaturePackMissing.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `orbit.rs` and `mf_writer.rs`**

Initialize COM (`COINIT_MULTITHREADED`) + `MFStartup` via RAII guard, configure `IMFSinkWriter` (`MFVideoFormat_H264` output, `MFVideoFormat_RGB32` / `NV12` input with top-down stride, `MF_MPEG4SINK_MOOV_BEFORE_MDAT` / faststart when available), write to `.mp4.tmp`, finalize, and atomically rename. Map codec-missing HRESULTs cleanly to `VideoError::MediaFeaturePackMissing`.

- [ ] **Step 4: Run tests and clippy**

Run: `cargo test -p splat-video --manifest-path desktop/Cargo.toml; cargo clippy -p splat-video --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
Expected: PASS, 0 warnings.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-video
git commit -m "feat(splat-video): add Media Foundation H.264 looping MP4 orbit encoder"
```

---

### Task 10: `splat-app` — Native `eframe` Desktop UI, 2D Mask Editor & Background Worker

**Files:**
- Modify: `desktop/crates/splat-app/Cargo.toml` (`eframe` with `wgpu`, `rfd`, `directories`, `crossbeam-channel` or `std::sync::mpsc`)
- Modify: `desktop/crates/splat-app/src/main.rs`
- Create: `desktop/crates/splat-app/src/state.rs`
- Create: `desktop/crates/splat-app/src/worker.rs`
- Create: `desktop/crates/splat-app/src/mask_canvas.rs`
- Create: `desktop/crates/splat-app/src/ui.rs`
- Create: `desktop/crates/splat-app/tests/mask_canvas.rs`

**Interfaces:**
- Consumes: `splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, plus embedded `include_bytes!("../../../web/assets/example.webp")`.
- Produces: Native Windows executable `splat-studio.exe` (`#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]`).
- Key UI/editor types:
  - `MaskTool { Add, Erase }`, `MaskView { Overlay, Cutout }`
  - `MaskEditorState::new(photo: RgbImage, initial_alpha: GrayImage)`, `apply_stroke_segment(...)`, `undo() -> bool` (20-step stack), `reset()`, `set_edge_params(grow: i32, feather: i32)`, `export_mask(&self) -> GrayImage`
  - `AppMode { SubjectFocus, FullScene }`, `StageView { ModelSetup, Empty, MaskEditor, Viewport3D }`
  - `WorkerCommand { CheckOrDownloadModels, ImportModelsFolder(PathBuf), SegmentPhoto(PathBuf), ReconstructLayered(...), ReconstructFull(PathBuf), ExportPly(...), ExportMp4(...) }`

- [ ] **Step 1: Write failing tests in `tests/mask_canvas.rs` (including Review Focus #3)**

```rust
// desktop/crates/splat-app/tests/mask_canvas.rs
#[test]
fn test_mask_editor_brush_20_step_undo_reset_and_edge_clamp() {
    // Paint 22 strokes -> undo 20 times stops at stroke #2, reset() restores initial_alpha,
    // set_edge_params(-99, 99) clamps to (-10, 10) matching tests/mask_editor.test.mjs.
}

#[test]
fn test_no_subject_state_shows_warning_and_allows_switch_to_full() {
    // Feed SegmentResult { no_subject_detected: true, coverage: 0.0, .. } into AppState.
    // Assert AppState sets show_no_subject_banner == true and triggering switch_to_full_scene_command()
    // transitions cleanly to AppMode::FullScene + queues WorkerCommand::ReconstructFull.
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p splat-app --manifest-path desktop/Cargo.toml`
Expected: FAIL with missing modules.

- [ ] **Step 3: Implement `state.rs`, `mask_canvas.rs`, `worker.rs`, `ui.rs`, and `main.rs`**

Wire:
- `worker.rs`: spawns dedicated background worker thread; never runs downloads, ONNX inference, Poisson alignment, `.ply` export, or Media Foundation encoding on the UI thread; handles `Arc<AtomicBool>` cancellation cleanly.
- `ui.rs`: implements the two-pane studio layout from Spec §5.2 (`Open Photo`, `Try Sample`, drag-and-drop, `Subject Focus` / `Full Scene`, `Generate Scene` / `Cancel`, stage timings, GPU/CPU status badge, First-Run Model Setup with Drive links + `Import local models folder`, 2D Mask Editor with live preview texture + hover cursor ring, and `egui_wgpu::Callback` 3D Splat Viewport with tilt/zoom/pan + footer `-`/`100%`/`+` + `.splat`/`.ply`/`Download loop video` save dialogs).

- [ ] **Step 4: Run full workspace tests, clippy, fmt, and launch GUI smoke run**

Run: `cargo fmt --manifest-path desktop/Cargo.toml --check; cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings; cargo test --workspace --manifest-path desktop/Cargo.toml`
Expected: All workspace tests pass, 0 clippy warnings, formatting clean.

- [ ] **Step 5: Commit**

```powershell
git add desktop/crates/splat-app
git commit -m "feat(splat-app): add native egui/wgpu desktop app, mask editor, and background worker"
```

---

### Task 11: NSIS Per-User Windows `.exe` Installer, Clean-Profile E2E Test & Docs Sync

**Files:**
- Create: `desktop/installer/splat-studio.nsi`
- Create: `desktop/installer/build_installer.ps1`
- Modify: `docs/kb/README.md`, `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `README.md`

**Interfaces:**
- Consumes: Release binary `splat-app` (`splat-studio.exe`), `onnxruntime.dll` + `DirectML.dll`, and gitignored `desktop/installer/manifest.local.json` (or `-UseExampleManifest` for local smoke testing).
- Produces: `desktop/installer/SplatStudio-Setup-<version>-x64.exe` (~15–25 MB per-user NSIS installer).

- [ ] **Step 1: Write `desktop/installer/splat-studio.nsi` and `desktop/installer/build_installer.ps1`**

- `splat-studio.nsi`: `RequestExecutionLevel user`, `InstallDir "$LOCALAPPDATA\Programs\SplatStudio"`, installs `splat-studio.exe`, `onnxruntime.dll`, `DirectML.dll`, and `manifest.json`, writes Start Menu + Desktop shortcuts and HKCU `Uninstall\SplatStudio` registry keys, and includes an optional uninstaller checkbox to delete `$LOCALAPPDATA\SplatStudio\models\`.
- `build_installer.ps1`: builds `cargo build --release -p splat-app`, copies release `.exe` + ORT/DirectML DLLs + `manifest.local.json` as `manifest.json` (stopping with clear instructions if missing unless `-UseExampleManifest` is specified), runs `makensis`, and asserts the output `.exe` is `< 35 MB`.

- [ ] **Step 2: Run installer build verification**

Run: `powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1 -UseExampleManifest`
Expected: `desktop/installer/SplatStudio-Setup-0.1.0-x64.exe` created with size in `15–35 MB` range and exit code `0`.

- [ ] **Step 3: Execute Clean-Profile End-to-End Verification**

1. **Before maintainer Google Drive upload (using Local Folder Import):** Install `.exe` into a clean Windows user profile (`%LOCALAPPDATA%\Programs\SplatStudio\`), import `models/onnx` via **"Import local models folder"**, run **Subject Focus** (`example.webp`, edit mask + reconstruct) and **Full Scene**, export `.splat`, `.ply`, and `.mp4` (verify playable H.264 MP4), measure idle RAM (~30–60 MB target) and peak VRAM (≤12 GB), then run uninstaller cleanly.
2. **External Maintainer Handoff Gate (Google Drive Download E2E):** User uploads the 3 ONNX files to Google Drive, puts the real Drive file IDs into gitignored `desktop/installer/manifest.local.json`, rebuilds without `-UseExampleManifest`, and verifies first-run automatic Google Drive download + SHA-256 verification on a clean `%LOCALAPPDATA%\SplatStudio\models\` directory.

- [ ] **Step 4: Sync `docs/kb/` and `README.md` per `AGENTS.md` and run all quality gates**

Update `docs/kb/{README,tools,decisions,run-history}.md` (with `Verified against: <commit>` refreshed) and `README.md` with desktop app build/installer instructions.
Run: `make quality; cargo test --workspace --manifest-path desktop/Cargo.toml`
Expected: All Python (`ruff`, `mypy`, `pytest`) and Rust (`fmt`, `clippy`, `cargo test`) gates pass with zero failures.

- [ ] **Step 5: Commit**

```powershell
git add desktop/installer/splat-studio.nsi desktop/installer/build_installer.ps1 docs/kb README.md
git commit -m "feat(desktop): add NSIS per-user installer and update Splat Studio docs"
```
