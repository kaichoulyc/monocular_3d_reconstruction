# Run History

Verified against: `b06eb85`

## `3a2b93f` — Upstream Import
- Fetched `Hanzo-Huang/sharp-studio-rk3588` (`main`) and reset local `main` onto it.

## `170f642` — Workspace Guidelines
- Committed `AGENTS.md` on top of `upstream/main`.

## `91b5d8c` — Windows Port & End-to-End GPU Verification

- **Environment**: Windows, `NVIDIA GeForce RTX 4090 Laptop GPU` (16376 MiB VRAM, driver `617.42`), `uv 0.12.5`, Python `3.12.14`, `torch==2.8.0+cu128`, `torchvision==0.23.0+cu128`, Node `v24.20.0`.
- **Quality gates**:
  - `uv run --no-sync ruff format --check tests` — passed (1 file).
  - `uv run --no-sync ruff check tests` — passed.
  - `uv run --no-sync mypy tests` — passed (`no issues found in 1 source file`).
  - `uv run --no-sync pytest -v` — 5/5 tests passed in `tests/test_windows_compat.py`.
- **Setup (`.\run.ps1 -SetupOnly`)**:
  - Synced `.venv` with `--python 3.12 --extra cu128`.
  - Downloaded `models/sharp_2572gikvuh.pt` (2.61 GB).
  - Built Vite frontend (`frontend/` -> `web/index.html` + `web/ui/`).
- **Live Server & Inference Probe (`http://127.0.0.1:8765`, input `web/assets/example.webp`)**:
  - `GET /api/status`: `200 OK`, `ready: true`, `backend: "torch"`, `device: "cuda"`.
  - `GET /`: `200 OK` (534 bytes HTML).
  - `POST /api/jobs` + polling: `load: 6.748 s`, `predict: 1.652 s`, `pack: 0.263 s`, `splats: 600000`.
  - `GET /api/jobs/{id}/scene`: `200 OK`, `19,200,000` bytes (`600000 * 32`).
  - `POST` + `GET /api/jobs/{id}/scene.ply`: `200 OK`, `66,061,086` bytes.

## `d63ceee` / `19ec856` — Windows Quick Start & Credits in `README.md`
- Expanded Windows quick start instructions (`run.bat`, `run.ps1` flags, environment variables) and added credit link to `Hanzo-Huang/sharp-studio-rk3588`.

## `146902d` — 3D Viewer Zoom (`0.5x`–`4.0x`), Cursor-Anchored Pan & UI Controls
- **Spec**: `docs/superpowers/specs/2026-12-16-3d-zoom-and-pan-design.md`.
- **Verification**:
  - `node --test tests/viewer_zoom.test.mjs` — 3/3 tests passed.
  - `.\run.ps1 -SetupOnly` — rebuilt Vite frontend (`web/index.html`, `web/ui/`).
  - `ruff format --check`, `ruff check`, `mypy`, `pytest -v` — 5/5 tests passed.

## `b4521d4`..`66f2952` & UI — Layered Subject Reconstruction (`Subject Focus` Mode)
- **Spec**: `docs/superpowers/specs/2026-12-16-layered-subject-reconstruction-design.md`.
- **Implementation**:
  - `b4521d4`..`66f2952`: Added `sharp_studio/layered/` (`matting.py`, `inpaint.py`, `foreground.py`, `merge.py`, `pipeline.py`), `big-lama.pt` download in `run.ps1`, and two-phase `/api/jobs` + `/mask` + `/reconstruct` + `DELETE /api/jobs/{id}` server endpoints.
  - UI & Mask Editor: Added `Subject Focus` / `Full Scene` mode toggle, `web/mask_editor.js` 2D Mask Preview canvas (`Overlay`/`Cutout`, `Add`/`Erase`, brush size, `Undo`/`Reset`, `Edge grow`/`Edge softness`, `Switch to Full Scene`, `Reconstruct 3D`), and layered workflow stages in `web/workflow.js`.
- **Verification**:
  - `node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs` — 6/6 JS tests passed.
  - `.\run.ps1 -SetupOnly` — downloaded `models/big-lama.pt` (196.2 MB) and rebuilt Vite frontend (`web/index.html`, `web/ui/`).
  - `ruff format --check sharp_studio/layered tests`, `ruff check sharp_studio/layered tests`, `mypy sharp_studio/layered tests` — passed (13 source files).
  - `uv run --no-sync pytest -v` — 28/28 tests passed.

## `4d9c0f8` & Live GPU E2E Verification — Layered Subject Reconstruction
- **Fixes**: Added `kornia>=0.7,<1` for `BiRefNet`, updated `MOGE_MODEL_ID` to `microsoft/moge-2-vitl-normal`, clamped `merge_gaussians` opacities to `[1e-5, 1.0 - 1e-4]` for finite `.ply` logits, and added `tests/test_layered_e2e.py` (`make test-e2e`).
- **Live GPU E2E (`SHARP_RUN_E2E=1 uv run --no-sync pytest tests/test_layered_e2e.py -v -s`, input `web/assets/example.webp`)**:
  - `POST /api/jobs?mode=layered` -> `awaiting_mask` -> `GET /api/jobs/{id}/mask` -> `POST /api/jobs/{id}/reconstruct` -> `ready` -> `.splat` + finite `.ply` (1,322,098 vertices) -> `POST /api/jobs?mode=full` -> `ready`: **1/1 passed in 143.05s**.

## Rigid Foreground Alignment & In-Hole Background Push (`DSC_1515.jpg` Fix)
- Removed per-pixel `_clamp_behind_background` in `foreground.py`, added `push_bg_behind_foreground` in `merge.py`, and computed `_estimate_bg_depth_map` on a `<= 384` px grid in `pipeline.py`.
- Verified on `DSC_1515.jpg`: `Aligned FG Z` spans `9.75–9.90 m` rigidly with `0` background splats in front of the subject.

## Fullscreen Mask Toolbar Layout Fix
- Updated `frontend/src/styles.css` so `.preview-card:fullscreen` flexes `#stage` cleanly above `.mask-editor-panel` and `.preview-footer` without cramping buttons, and rebuilt `web/index.html` + `web/ui/`.

## Strict Background-Behind-Foreground Layering
- Updated `push_bg_behind_foreground` (`merge.py`) to push all close background splats (`z < 99th percentile FG * 1.05`) behind the subject, and updated `pack_layered_scene` to serialize `.splat` in strict background-then-foreground order.

## Optional Inpaint & Background Depth Toggles
- Added `Inpaint | No inpaint` (`inpaint_bg`) and `BG behind | BG original` (`push_bg_behind`) toggles to the Mask Preview toolbar (`frontend/src/main.jsx`, `web/app.js`) and backend (`MaskSettings`, `LayeredRunner`, `/reconstruct`), defaulting both to enabled.
- When `inpaint_bg=False`, `_blackout_subject` blacks out the subject cutout before ML-SHARP background inference and `filter_bg_outside_mask` removes background splats projecting inside the cutout.

## Edge Trail Fix & MoGe-2 Background Option
- Added `clean_foreground_edge_depth` and `INTER_NEAREST` depth/normal downsampling in `foreground.py` to eliminate flying rim pixels behind subject silhouettes.
- Added `bg_model` (`"moge"` default | `"sharp"`) across `MaskSettings`, `LayeredRunner`, `/reconstruct`, and the `BG: MoGe-2 | BG: SHARP` Mask Preview toggle.

## Live Post-Generation BG Depth Toggle
- Retained raw FG/BG layers in `{id}.layers.pt` (`retain_layered_state`) and added `POST /api/jobs/{id}/bg-depth` (`repack_layered_scene`) plus a live `BG behind | BG original` toggle in the 3D scene footer (`frontend/src/main.jsx`, `web/app.js`).
- Added `_align_moge_bg_to_fg` in `pipeline.py` to align two-pass MoGe-2 inpainted background scale to the foreground pass on shared unmasked background pixels so `BG original` never obstructs the subject.

## In-Hole Background Occlusion Fix (`BG original`)
- Added `fg_far_bounds` and `push_in_hole_bg_behind_fg` (`merge.py`) so reconstructed background splats inside the inpainted cut-out `hole_mask` are always pushed behind the lifted foreground in both `Z` and radial distance `R` (preserving outside-hole original background depths), and updated `pack_budgeted_scene` to serialize BG before FG so FG wins equal-distance ties.
- Updated `_align_moge_bg_to_fg` and `_merge_moge_outside_normals` (`pipeline.py`) to align Pass 1 MoGe-2 scale on a boundary ring around `hole_mask` and composite Pass 2 geometry/normals outside `hole_mask`.

## Viewer Tilt Angle Increase (`web/viewer.js`)
- Doubled maximum 3D scene tilt from `Math.PI / 40` (4.5°) to `Math.PI / 20` (9°) and increased `TILT_COVERAGE` from `0.095` to `0.2`, extracted into `clampTilt`, rebuilt the Vite UI bundle, and added `clampTilt` coverage in `tests/viewer_zoom.test.mjs`.

## 3D Photo Backdrop Removal & Looping Video Export
- Removed the 2D `<img id="photo">` backdrop behind the 3D scene (`#stage[data-scene] img { display: none; }` in `frontend/src/styles.css`, `photo.hidden = showing` in `web/app.js`, and removed unused `--scene-scale`/`--scene-pan-*` assignments in `web/viewer.js`).
- Added client-side looping 3D orbit video export (`web/video_export.js`, `Download loop video` button in `frontend/src/main.jsx` + `web/app.js`, export hooks in `web/viewer.js`, and unit tests in `tests/video_export.test.mjs`), rebuilt the Vite UI bundle via `run.ps1 -SetupOnly`.

## Tilt-Aware Border Pre-Outpainting
- Added `compute_tilt_border_pad` and `pad_for_outpaint` (`inpaint.py`) sized to the viewer's `9°` max tilt / `0.2` coverage, `ndc_size` lifting (`foreground.py`), `rescale_ndc_gaussians` + out-of-frame `_splats_in_mask` guard (`merge.py`), smooth border depth scale propagation in `pipeline.py`, and full-scene PyTorch border outpainting in `server.py`.

## Hybrid MoGe-2 Inpainted Depth Alignment (`bg_align.py`)
- **Spec**: `docs/superpowers/specs/2026-12-16-moge-inpainted-depth-alignment-design.md`.
- Added `sharp_studio/layered/bg_align.py` (`align_moge_background`) and wired `LayeredRunner._run_moge_bg_and_fg` to run Pass 1 MoGe-2 on the unpadded interior inpainted image, solve damped Poisson `1/Z` stitching inside `hole_mask` (clamped to surrounding real bounds), extrapolate damped `1/Z` edge slopes across the four outer borders, and recompute unit surface normals in filled regions (`tests/test_layered_bg_align.py`).

## Grazing-Angle Gap Fix & Slimmer Foreground Edges
- Added anisotropic grazing-angle slope stretching (`max_grazing_stretch=4.0` in `_lift_moge_background`) and overlap-compensated soft-edge opacity (`opacity_overlap=2.5`, `radius_factor=0.85`, `alpha_threshold=0.05` in `_DEFAULT_FG_CONFIG`) across `foreground.py` and `pipeline.py`, eliminating floor/slanted-surface lines and bulky subject silhouettes (`tests/test_layered_foreground.py`).

## Native Foreground Sharpness, Waffle-Grid Fix & Anti-Bloat Viewer
- **Spec**: `docs/superpowers/specs/2026-12-16-fg-sharpness-and-block-fix-design.md`.
- Replaced `INTER_NEAREST` `(X, Y)` coordinate downsampling in `foreground.py` with uniform pinhole `_pinhole_points_from_depth` + `INTER_AREA` normal downsampling (eliminating non-integer stride square waffle blocks) and smoothed `decontaminate_edge_colors` with alpha-weighted blending.
- Added `_resolve_fg_budget` (`merge.py`) and `_budget_fg_config` (`pipeline.py`), raised default `SHARP_VIEW_SPLATS` to `1_000_000` (`server.py`), updated `_DEFAULT_FG_CONFIG` (`max_long_edge=4096`, `alpha_threshold=0.08`, `radius_factor=1.25`, `max_grazing_stretch=3.0`, `opacity_overlap=2.5`) and MoGe BG `max_grazing_stretch=12.0`, and tightened `web/viewer.js` low-pass variance (`+ 0.3` -> `+ 0.1`) and DPR cap (`1.5` -> `2`), rebuilding `web/ui/` + `web/index.html`.
- **Verification**: `ruff format --check`, `ruff check`, `mypy` (16 source files) passed; `pytest -v` 62 passed, 1 skipped (`test_layered_e2e.py`); `node --test` 10/10 passed; verified visually on `DSC_1256-2.jpg` (`991,160` splats total, `791,212` native FG splats, floor MAE `4.346`, clean 4x face zoom and pixel-exact base-zoom silhouette).

## Guaranteed H.264 MP4 Looping Video Export
- Added `mp4-muxer` to `frontend/package.json` with a Vite alias in `frontend/vite.config.js` and updated `web/video_export.js` (`pickWebCodecsConfig`, `recordWithWebCodecs`, `transcodeToMp4`) + `web/app.js` to export guaranteed `video/mp4` across all browsers (WebCodecs `VideoEncoder` + `mp4-muxer` primary, native `MediaRecorder` MP4 fallback, or `POST /api/video/mp4` server transcode fallback).
- Added `sharp_studio/layered/video.py` (`transcode_to_mp4` via `ffmpeg` `libx264` + `yuv420p` + `+faststart`) and `POST /api/video/mp4` in `sharp_studio/server.py`, plus rebuilt the UI bundle (`run.ps1 -SetupOnly`).
- **Verification**: Added `tests/test_video_mp4.py` and expanded `tests/video_export.test.mjs`; verified `ruff`, strict `mypy` (18 source files), `pytest`, and `node --test` passed.

## SHARP/RKNN Removal & Rename to Splat Studio
- Removed Apple ML-SHARP (`third_party/ml-sharp/`, `LICENSE_MODEL`, checkpoints/runners), RK3588/RKNN code and tooling (`tools/`, `sharp_studio/rknn*.py`, `Dockerfile.compiler`, `run.sh`, `requirements.txt`, `onnx` dep), legacy demo assets (`docs/horse-*.jpg/gif`), and the `push_bg_behind` ("move background to back") UI/API option.
- Migrated all code and tests into `splat_studio/` with self-contained Gaussian/PLY math (`splat_studio/gaussians.py`) and added single-pass MoGe-2 `LayeredRunner.reconstruct_full` with tilt-aware LaMa border outpainting (`splat_studio/layered/pipeline.py`).
- Renamed branding, env vars (`SPLAT_*`), theme key (`splat-theme`), and DOM events (`splat:*`), replaced `README.md` with no images, synced `docs/kb/`, synced `uv` env, rebuilt `web/`, and verified all Python/JS quality gates.

## WebCodecs Missing `decoderConfig` Fallback Fix (`web/video_export.js`)
- Guarded `recordWithWebCodecs` to verify `chunksReceived > 0` and non-empty `meta.decoderConfig.description` before calling `muxer.finalize()`, and caught WebCodecs errors in `recordLoopVideo` to fall back cleanly to `MediaRecorder` + `POST /api/video/mp4` (`ffmpeg`) on browsers where `VideoEncoder` omits AVC decoder metadata (e.g., Firefox).
- Added regression test in `tests/video_export.test.mjs` and rebuilt UI bundle via `run.ps1 -SetupOnly`.

## `ff7ba7f`..`ba4d7b4` & CLI Orchestration — Standalone Full-SH 3DGS CLI (`tools/gs_refine/`) & Live GPU E2E
- **Spec & Plan**: `docs/superpowers/specs/2026-12-17-moge-to-3dgs-cli-design.md`, `docs/superpowers/plans/2026-12-17-moge-to-3dgs-cli.md`.
- **Implementation**: Added standalone Python 3.10 subproject (`tools/gs_refine/`) implementing `image_io.py`, `geom.py`, `init.py`, `cameras.py`, `losses.py`, `difix.py`, `seeding.py`, `optimize.py`, `export.py` (`save_full_sh_ply` + `export_preview_artifacts`), `cli.py`, `__main__.py`, `"setuptools>=68"` in `tools/gs_refine/pyproject.toml`, and `tests/conftest.py` root isolation guard.
- **Subproject Gates (`tools/gs_refine/`)**: `ruff format --check`, `ruff check`, strict `mypy` (`23 source files`), and `pytest` (`92 passed, 2 skipped` in Python `3.10.21`) passed.
- **Live GPU E2E (`GS_REFINE_RUN_E2E=1`, `tests/test_e2e_gpu.py`, `NVIDIA GeForce RTX 4090 Laptop GPU`, `web/assets/example.webp` 512x512, `pad=179` px)**:
  - `--no-difix` (`sh_degree=0`): `301,211` splats, `source_psnr_db=42.567` dB, `source_ssim=0.99436`, peak VRAM `2,930.4` MB, total `11.613` s — PASSED.
  - Full `nvidia/difix_ref` (`sh_degree=3`, `rounds=2`, `views_per_round=12`): `599,994` splats (`298,197` seeded hole splats), `warm_psnr_db=42.572` dB -> `source_psnr_db=43.467` dB, `source_ssim=0.9949`, peak VRAM `3,172.62` MB, total `62.31` s (`stage4_round1: 26.034s`, `stage4_round2: 25.218s`), non-zero `f_rest_0..44`, plus `novel_000..011.png`, `compare_000..011.png`, `metrics.json`, and `turntable.mp4` — PASSED (`2 passed` in `77.16s`).
- **Root Non-Regression**: `ruff format --check`, `ruff check`, strict `mypy` (`22 source files`), `pytest -v` (`48 passed, 1 skipped`), and `node --test` (`14/14` passed) all passed with zero changes to root `pyproject.toml`, `uv.lock`, `run.ps1`, `run.bat`, `splat_studio/`, `web/`, or `frontend/`.

## `da14f2c` — Final-Review Fix Wave (`tools/gs_refine/`)
- **Layered Occluded Geometry (`config.py`, `geom.py`, `init.py`)**: Added optional `extra_points`, `extra_normals`, and `extra_rgb` fields on `GeometryData`, extracted occluded behind-subject geometry (`matte >= 128` inside valid `z_stitched`) while pairing dilated halo `(hole_mask > 0) & (matte < 128)` pixels with LaMa-inpainted RGB, and merged valid occluded points alongside primary grid points in `initialize_gaussians` under `config.init_splats`.
- **CLI Cap & Preview Cleanup (`cli.py`, `export.py`)**: Auto-clamped omitted `--init-splats` to `min(300_000, --max-splats)`, rejected explicit `--init-splats > --max-splats`, cleared stale `novel_*.png` / `compare_*.png` before writing preview artifacts, and bounded `ffmpeg` with `-frames:v`.
- **Typing & E2E Cleanup (`difix.py`, `geom.py`, `optimize.py`, `test_e2e_gpu.py`)**: Added `Any` justification comments, replaced `np.ndarray[Any, ...]` with `NDArray[...]`, and widened `rest_names` energy check across all higher-order SH bands.
- **Verification**: `tools/gs_refine/` passed `ruff format --check`, `ruff check`, strict `mypy` (`23 source files`), and `pytest -v` (`99 passed, 2 skipped`); root non-regression checks passed (`ruff`, strict `mypy` `22 source files`, `pytest` `48 passed, 1 skipped`, `node --test` `14/14` passed).

## `07eaffe` — High-Res 30 FPS Streaming Preview Turntable (`tools/gs_refine/`)
- **Streaming & Quality Upgrade (`config.py`, `optimize.py`, `export.py`, `cli.py`)**: Added `--turntable-fps` (default `30`), `--turntable-frames` (default `120`), and `--preview-edge` (default `1280`), `iter_novel_renders` streaming generator in `optimize.py`, and `encode_turntable_stream` in `export.py` piping contiguous RGB24 frames to `ffmpeg` (`libx264`, `-preset medium`, `-crf 16`, `-profile:v high`, `yuv420p`, `+faststart`) while capturing `views_per_round` evenly spaced `novel_XXX.png` diagnostic stills without saving 120 PNGs to disk.
- **Verification**:
  - `tools/gs_refine/`: `ruff format --check`, `ruff check`, strict `mypy` (`23 source files`), `pytest -q` (**104 passed, 2 skipped**).
  - Live GPU E2E (`GS_REFINE_RUN_E2E=1`): **2 passed in 132.52s** (`--no-difix` 42.546 dB / 2,930.4 MB / 19.8s; full `nvidia/difix_ref` SH-3 43.485 dB / 3,168.57 MB / 102.099s, `stage5_export: 0.91s`).
  - `ffprobe` probe on CLI `--no-difix --preview-dir` `turntable.mp4`: `h264` High profile, `1280x1280`, `30/1` fps, `120` frames, `10,834,726` bps (`5,419,662` bytes).
  - Root non-regression: `ruff`, strict `mypy` (`22 source files`), `pytest -q` (**48 passed, 1 skipped**), `node --test` (**14/14 passed**).

## Phase 0 ONNX Export & DirectML Parity Gate (Desktop)
- **Tooling & Environment**: Added `tools/export_desktop_onnx.py` and `tests/test_export_desktop_onnx.py` (opset `17`, FP32, `onnx==1.18.0`, `onnxscript==0.7.2`, `onnxruntime-directml==1.24.4` on `NVIDIA GeForce RTX 4090 Laptop GPU`, `DmlExecutionProvider` + `CPUExecutionProvider`).
- **Exported Artifacts (`models/onnx/`, single-file FP32 ONNX)**:
  - `birefnet.onnx` (`ZhengPeng7/BiRefNet`, 20 `DeformableConv2d` modules rewritten via `F.grid_sample` + `MatMul`): **`939,128,418` bytes**, SHA-256 `e3cedc747390f952691d61bb12228336706592fee9eb6dd43251c4f9926c26ec`; input `input` `[1, 3, 1024, 1024]` `float32`; output `output` `[1, 1, 1024, 1024]` `float32`.
  - `lama.onnx` (`models/big-lama.pt`, `FourierUnit` 2D `rfft2`/`irfft2` decomposed into dynamic `MatMul` 1D DFT/IDFT tables): **`204,767,117` bytes**, SHA-256 `81e7c0e451b63582f21c7e8eb072479c8a9fa281051d240e8ca0edeb2535d8e9`; inputs `image` `[batch, 3, height, width]` `float32`, `mask` `[batch, 1, height, width]` `float32`; output `inpainted` `[batch, 3, height, width]` `float32`.
  - `moge2.onnx` (`microsoft/moge-2-vitl-normal`, `onnx_compatible_mode=True`): **`1,324,268,895` bytes**, SHA-256 `6a9caee4053c596f9514f89ffc15cf9ddd53c28f774a17b867a7a4d525b3adbc`; inputs `image` `[batch, 3, height, width]` `float32`, `num_tokens` `[]` `int64`; outputs `points` `[batch, height, width, 3]` `float32`, `normal` `[batch, height, width, 3]` `float32`, `mask` `[batch, height, width]` `float32`, `metric_scale` `[1]` `float32`.
- **LaMa Full-Resolution EP Routing**: Empirical probe on `1536×1536` confirmed `DmlExecutionProvider` executes the `MatMul` DFT decomposition natively (`1.17 s`, `102.98 dB` PSNR vs. TorchScript); `lama_fullres_ep = "DirectML"` (with `CPUExecutionProvider` fallback also verified at `1536×1536`, `9.41 s`, `104.11 dB` PSNR).
- **DirectML Parity Gate (`web/assets/example.webp`, `512×512`, `focal_px=502.057`, `pad=92`, `ext=696×696`)**:
  - `birefnet_iou`: **`1.000000`** (`>= 0.98`)
  - `lama_fullres_ep`: **`DirectML`**, `lama_psnr`: **`60.25 dB`** (uint8 outpainted `(696, 696, 3)` vs. PyTorch CUDA oracle, using `postprocess_mask(..., MaskSettings())` before `dilate_inpaint_mask`)
  - `moge_depth_rel_err`: **`0.000967`** (`<= 0.02`)
  - `moge_normal_cos`: **`0.999997`** (`>= 0.98`)
- **Outputs & Verification**: Emitted placeholder `desktop/installer/manifest.example.json` (`REPLACE_WITH_GDRIVE_FILE_ID_<MODEL>`) and golden fixtures under `desktop/crates/splat-core/tests/fixtures/` (`*.bin` gitignored + `example_splat_meta.json`: `341,569` splats, `141,760` FG, `199,809` BG); verified `ruff format --check`, `ruff check`, strict `mypy` (25 source files), `pytest -v` (51 passed, 1 skipped E2E), and `node --test` (14/14 passed).

## `8a99d4a`..`7760a94` — Standalone Rust Desktop Workspace (`splat-core`, `splat-models`, `splat-infer`, `splat-render`, `splat-video`, `splat-app`)
- `8a99d4a` / `4f04973` / `05a0d83` / `a3573c2` / `f88600f`: Implemented pure-Rust `splat-core` (EXIF-aware image loader, mask post-processing, tilt padding, MoGe-2 pre/post-processing, damped Poisson `1/Z` alignment, SVD lifting, `.splat` packer, metric `.ply` exporter) with `23` unit tests + `7` golden parity tests.
- `74ce86a`: Implemented `splat-models` (static `manifest.json` + `config.json` overrides, Google Drive confirmation/resumable `.part` downloader, HTML interstitial/quota rejection, SHA-256 verification, local folder import) with `2` unit tests + `8` mock-server tests.
- `c9024c2` / `663fdcb`: Implemented `splat-infer` (sequential `ort 2.0.0-rc.15` DirectML/CPU runner, full-res LaMa CPU EP fallback, DirectML-to-CPU session drop ordering, cancellation) with `4` unit/mock tests + `1` ignored live ONNX E2E test.
- `e1df5ce`: Implemented `splat-render` (`wgpu 30.0.2` DX12/Vulkan/WARP Gaussian renderer, camera math, offscreen RGBA readback) with `5` camera/offscreen tests.
- `51d0537`: Implemented `splat-video` (even `<= 1280px` clamping, `loop_orbit_angles`, Windows Media Foundation `IMFSinkWriter` H.264 `.mp4` encoding + `MediaFeaturePackMissing` mapping) with `1` MF roundtrip test + `5` orbit/encode tests.
- `f516435` / `7760a94`: Implemented `splat-app` (`eframe`/`egui` 0.38.1 native studio, background worker, 2048px proxy 2D mask editor with native-res export & 20-step undo, `egui_wgpu` 3D viewport, embedded `example.webp`) with `8` tests.

## Task 11 — NSIS Installer, Clean-Profile Smoke E2E, Live DirectML E2E & Full Quality Gates
- **NSIS Installer (`desktop/installer/splat-studio.nsi`, `desktop/installer/build_installer.ps1`)**:
  - Built with `powershell -ExecutionPolicy Bypass -File desktop/installer/build_installer.ps1 -UseExampleManifest` (NSIS `v3.13`, `SetCompressor /SOLID lzma`).
  - Empirical DLL finding: `ort 2.0.0-rc.15` statically links `onnxruntime.lib`, so `splat-studio.exe` (`43,483,648` bytes) + `DirectML.dll` (`18,527,776` bytes) + `manifest.json` (`1,242` bytes) are staged (with optional `onnxruntime.dll` if present).
  - Installer output: `desktop/installer/SplatStudio-Setup-0.1.0-x64.exe`, **`19.19 MB` (`20,120,246` bytes)** (`< 35 MB` limit).
- **Clean-Profile Smoke E2E**:
  - Silent install `/S /D=<sandbox>` (`ExitCode: 0`) verified `splat-studio.exe`, `DirectML.dll`, `manifest.json`, `Uninstall.exe`, Start Menu + Desktop shortcuts, and `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\SplatStudio` keys.
  - Measured idle RAM of installed `splat-studio.exe`: **`214.64 MB` WorkingSet** (`225,062,912` bytes), **`388.5 MB` PrivateBytes** (`407,371,776` bytes) — higher than the initial ~30–60 MB target due to DX12/wgpu swapchain, `egui` font textures, and statically linked ONNX Runtime binary pages.
  - Silent uninstall `Uninstall.exe /S` (`ExitCode: 0`) removed sandbox directory, shortcuts, and HKCU registry keys cleanly.
- **Live DirectML ONNX E2E (`cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture`)**:
  - `LIVE_MOGE2_RAW_POSTPROCESS`: `med_rel_err=0.000981`, `mean_normal_cos=0.999997`.
  - `LIVE_SEGMENT` (`512×512`): `coverage=0.5345`, `no_subject=false`, `birefnet_iou=0.999950`, `elapsed=3.956s`.
  - `LIVE_LAYERED`: `device=DirectMl`, `splats=341569`, `center_depth=1.1139` (`inpaint=1.914s`, `predict_bg=2.978s`, `predict_fg=3.945s`, `merge=0.004s`, `pack=0.339s`).
  - `LIVE_FULL`: `device=DirectMl`, `splats=484416`, `center_depth=1.1056` (`predict=3.032s`, `inpaint=2.212s`, `pack=0.798s`).
  - Passed `1/1` in `22.61s`.
- **Full Quality Gates**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --check`, `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`, `cargo test --workspace --manifest-path desktop/Cargo.toml`: `63` workspace tests passed (`23` + `7` `splat-core`, `2` + `8` `splat-models`, `4` + `1` ignored `splat-infer`, `5` `splat-render`, `1` + `5` `splat-video`, `8` `splat-app`), `0` failed.
  - `ruff format --check splat_studio tests tools` (25 files), `ruff check`, strict `mypy` (25 source files), `pytest -v` (`51` passed, `1` skipped `test_layered_e2e.py`), `node --test` (`14/14` passed).
- **Pending Maintainer Handoff Gate**: Upload `models/onnx/{birefnet,lama,moge2}.onnx` to Google Drive, populate gitignored `desktop/installer/manifest.local.json`, rebuild without `-UseExampleManifest`, and verify first-run Google Drive download on a clean `%LOCALAPPDATA%\SplatStudio\models\` directory.

## `b841f6d` — Final Whole-Branch Fix Wave
- **Installer (`desktop/installer/build_installer.ps1`)**: Reordered manifest selection so `-UseExampleManifest` takes precedence over `manifest.local.json`.
- **Desktop UI & Worker (`splat-app`)**: Added `WorkerEvent::PreviewFailed(String)` so preview decode failures do not evict `ModelSetup` or clear `busy_task`; enabled `"Check / Retry Download"` whenever idle and `!models_ready` (including placeholder-URL setups after editing `config.json` or placing `.onnx` files); updated cancelled download `status_message` to `"Download paused."`; disabled `"Close Setup"` when `!models_ready || busy_task.is_some()`; guarded `Ctrl+Z` undo behind `busy_task.is_none()`.
- **Model Store (`splat-models`)**: Enforced single-component `Component::Normal` filename validation blocking `C:foo.onnx` and NTFS stream names; configured 30s per-operation `reqwest::blocking` read timeout (`build_http_client`) preventing hung sockets from blocking `WorkerHandle::drop` while supporting long multi-chunk downloads.
- **Inference & Math (`splat-core`, `splat-infer`)**: Guarded `recover_shift_known_fov` against `NaN` mask pixels; added zero-dimension and length validation at `reconstruct_layered_inner` entry; added `check_cancel` immediately after `run_lama_inpaint` in `reconstruct_full_inner`; added raw ONNX finiteness checks triggering DirectML->CPU fallback across BiRefNet, LaMa, and MoGe-2; recorded `"prepare"` `StageTiming` (`0.041s` live) in `reconstruct_full_inner`.
- **Tooling & Lockfile**: Committed `desktop/Cargo.lock`, added `tools` to `Makefile` `PY_TARGETS`, and added `desktop/` and `tools/` to `.agents/scripts/check_docs_sync.py` `CODE_PREFIXES` (`tests/test_docs_sync_hook.py` updated).
- **Verification**:
  - Rust gates: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (`74` passed: `1` + `11` `splat-app`, `24` + `7` `splat-core`, `8` + `1` ignored `splat-infer`, `3` + `9` `splat-models`, `5` `splat-render`, `1` + `5` `splat-video`).
  - Live DirectML E2E (`cargo test -p splat-infer -- --ignored --nocapture`): `1/1` passed in `22.87s` (`birefnet_iou=0.999950`, `med_rel_err=0.000981`, `mean_normal_cos=0.999997`, `LIVE_FULL` `prepare=0.041s`, `predict=2.986s`, `inpaint=2.293s`, `pack=0.843s`).
  - NSIS installer (`build_installer.ps1 -UseExampleManifest`): `SplatStudio-Setup-0.1.0-x64.exe`, **`19.19 MB` (`20,121,074` bytes)** (`< 35 MB`).
  - Python + JS gates: `ruff format --check` (`26` files), `ruff check`, strict `mypy` (`26` files), `pytest -v` (`51` passed, `1` skipped `test_layered_e2e.py`), `node --test` (`14/14` passed).

## Manual Compute Device Toggle (`Auto` / `CPU Only`) on `main`
- Added `ComputeDevice::{Auto, Cpu}` + atomic `UserConfig::load`/`save` in `splat-models`, `ExecutionDevice::CpuForced` + `InferenceEngine::with_compute_device` in `splat-infer`, and the sidebar **Compute Device (`Auto (GPU → CPU)` / `CPU Only`)** selector + `"CPU only (manual)"` top-bar badge in `splat-app`.
- **Rust quality gates**: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (`77` passed, `1` ignored live DirectML E2E, `0` failed).

## Hugging Face Model Hosting & Full Google Drive Removal
- **Hugging Face Model Repo (`Kaichoulyc/splat-studio-onnx`)**: Created public, non-gated Hugging Face model repository (`commit 5363311ab04c0d7eac35191bff9dcc8f544abbdf`) containing `birefnet.onnx` (`939,128,418` bytes), `lama.onnx` (`204,767,117` bytes), and `moge2.onnx` (`1,324,268,895` bytes), along with `README.md` (`license: cc-by-nc-sa-4.0`) and `LICENSES/` (`MIT-BiRefNet.txt`, `Apache-2.0-LaMa.txt`, `CC-BY-NC-SA-4.0-MoGe2.txt`), BibTeX citations (`zheng2024birefnet`, `suvorov2021resolution`, `wang2025moge2accuratemonoculargeometry`), and MoGe-2 upstream dataset / Waymo Open Dataset notices.
- **Anonymous Download Verification**: Probed all three `resolve/main/<file>?download=true` URLs via `curl.exe -sIL` with no authentication token; each redirected (`302 Found` -> CDN `200 OK`) with exact `Content-Length` (`939128418`, `204767117`, `1324268895`) and `Accept-Ranges: bytes`.
- **Code & Manifest Cleanup**: Replaced `manifest.example.json` / `manifest.local.json` with tracked `desktop/installer/manifest.json`, removed `gdrive.rs` / `cookies` feature / all `gdrive_file_id` & Google Drive interstitial logic in favor of `splat-models/src/download.rs` (`url` + `mirror_urls`), updated `splat-app` UI/worker/state, simplified `desktop/installer/build_installer.ps1`, and updated `tools/export_desktop_onnx.py` (`write_manifest` with `--hf-repo`).
- **Verification**:
  - Python gates: `ruff format --check` (`24` files), `ruff check`, strict `mypy` (`24` source files), `pytest -v` (`51` passed, `1` skipped `test_layered_e2e.py`).
  - Rust gates: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (`76` passed: `1` + `12` `splat-app`, `24` + `7` `splat-core`, `9` + `1` ignored `splat-infer`, `2` + `10` `splat-models`, `5` `splat-render`, `1` + `5` `splat-video`, `0` failed).
  - NSIS installer (`build_installer.ps1`): `SplatStudio-Setup-0.1.0-x64.exe`, **`19.16 MB` (`20,087,493` bytes)** (`< 35 MB`).

## `ef8b0b9`..`2fb42e5` & Task 5 — macOS Apple Silicon Port Verification & Clippy Cleanup
- **Environment**: macOS Apple Silicon (`aarch64-apple-darwin`), `rustc 1.99.0-nightly (1a98b1e13 2026-08-07)`, `cargo 1.99.0-nightly (c79e8f894 2026-08-04)`, `clippy 0.1.99 (1a98b1e135 2026-08-07)`.
- **Clippy Fix (`desktop/crates/splat-core/src/lifting.rs`)**: Replaced 3 `clippy::needless_range_loop` loops in `downsample_inputs` with `as_chunks::<3>()` / `as_chunks_mut::<3>()` and zipped iterators without changing numerical behavior (`splat-core`: `24` unit + `7` `golden_parity` tests passed).
- **macOS Rust Quality Gates**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check` — passed (`--all` is required for the virtual workspace manifest `desktop/Cargo.toml`; without `--all`, `cargo fmt` fails with `Failed to find targets`).
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings` — passed (`0` warnings, `0` errors).
  - `cargo test --workspace --manifest-path desktop/Cargo.toml` — **`83` passed, `0` failed, `2` ignored** (`splat-app`: `2` + `13`, `splat-core`: `24` + `7`, `splat-infer`: `13` + `2` ignored live ONNX tests, `splat-models`: `2` + `10`, `splat-render`: `5`, `splat-video`: `3` + `4` including native `AVFoundation` roundtrip and drop-cancel tests).
- **Windows Cross-Compilation Check (`x86_64-pc-windows-msvc`)**:
  - `cargo check --workspace --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml` — blocked on macOS by transitive `ring v0.17.14` C compilation (`fatal error: 'assert.h' file not found` without MSVC CRT headers), blocking `splat-models`, `splat-infer`, and `splat-app`.
  - `cargo check -p splat-core -p splat-render -p splat-video --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml` — passed (`0` errors, `0` warnings); `cargo clippy -p splat-core -p splat-render -p splat-video --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml -- -D warnings` also passed (`0` warnings).
- **Live CoreML Parity & Benchmark**:
  - Skipped pending local ONNX model download (`models/onnx/{birefnet,lama,moge2}.onnx`, `~/Library/Application Support/SplatStudio/models/`, and `desktop/crates/splat-core/tests/fixtures/*.bin` are absent locally). `default_platform_policies()` in `desktop/crates/splat-infer/src/pipeline.rs` remains unchanged (`GpuWithCpuFallback` for all three models).
  - Run once weights (and golden fixtures for `test_live_onnx_pipeline_on_example_webp`) are present: `cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture` (or `cargo test -p splat-infer --manifest-path desktop/Cargo.toml test_live_coreml_vs_cpu_benchmark -- --ignored --nocapture` for the CoreML vs. CPU benchmark alone).
- **macOS DMG Build (`./desktop/installer/build_dmg.sh`)**:
  - Rebuilt after the `splat-core` clippy fix: `desktop/installer/SplatStudio-0.1.0-arm64.dmg`, **`17.45 MB` (`18,293,963` bytes)** (`< 50 MB` limit), verified `arm64` Mach-O architecture, valid `Info.plist`, and ad-hoc `codesign --verify --deep --strict`.

## 2026-12-17 (`fcb8eb9`) — Shipping Docs, KB Sync & Final Gate Check
- Expanded [docs/desktop-build-and-ship.md](../desktop-build-and-ship.md) and [README.md](../../README.md) from Windows-only to cover both Windows x64 (`SplatStudio-Setup-0.1.0-x64.exe`, DirectML, Media Foundation) and macOS Apple Silicon `arm64` (`SplatStudio-0.1.0-arm64.dmg`, CoreML, Metal, AVFoundation/VideoToolbox, Gatekeeper first-launch options, and clean-profile checklists).
- Updated [docs/kb/README.md](README.md), [docs/kb/tools.md](tools.md), [docs/kb/decisions.md](decisions.md), and [docs/kb/run-history.md](run-history.md) (`Verified against: fcb8eb9`, macOS `.dmg` & Rust `--all` quick commands).
- Re-verified `cargo fmt --manifest-path desktop/Cargo.toml --all --check` (passed) alongside the `fcb8eb9` macOS gates (`cargo clippy` 0 warnings, `cargo test` `83 passed, 0 failed, 2 ignored`, `SplatStudio-0.1.0-arm64.dmg` `17.45 MB` / `18,293,963` bytes; live CoreML benchmark skipped pending local `.onnx` / `.bin` fixtures).

## Expanded Desktop Image Format Support, `.jpg` Picker Fix & `Info.plist` Metadata
- **Image Decoding & Validation (`splat-core`, `splat-app`)**:
  - Enabled `image` features `jpeg`, `png`, `webp`, `bmp`, `gif`, `tiff`, `ico`, `tga`, `qoi`, and `pnm` cross-platform in `splat-core` (removing duplicate direct `image` dep from `splat-app`).
  - Added macOS ARC Objective-C `ImageIO`/`CoreGraphics` fallback (`desktop/crates/splat-core/src/macos_image.m` compiled via `build.rs` into `splat_macos_image`, wrapped in `macos_image.rs`) so `HEIC`, `HEIF`, `AVIF`, `JP2`, and CMYK/unusual `JPEG` files (including HEIC/AVIF files with a `.jpg` extension) probe and decode cleanly.
  - Unified worker validation on `splat_core::validate_image_header` and updated `rfd` photo dialogs in `splat-app/src/ui.rs` to pass `"public.image"` plus lowercase/uppercase extensions (`"jpg"`, `"JPG"`, `"jpeg"`, `"JPEG"`, `"heic"`, `"HEIC"`, etc.) on macOS.
- **`Info.plist` Metadata (`desktop/installer/build_dmg.sh`)**: Added `CFBundleInfoDictionaryVersion` (`6.0`), `NSPrincipalClass` (`NSApplication`), and `LSApplicationCategoryType` (`public.app-category.graphics-design`).
- **Verification**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check` — passed.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings` — passed (`0` warnings).
  - `cargo test --workspace --manifest-path desktop/Cargo.toml` — **`85` passed, `0` failed, `2` ignored** (`splat-app`: `2` + `13`, `splat-core`: `26` + `7`, `splat-infer`: `13` + `2` ignored live ONNX tests, `splat-models`: `2` + `10`, `splat-render`: `5`, `splat-video`: `3` + `4`).
  - `cargo check -p splat-core -p splat-render -p splat-video --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml` — passed (`0` errors, `0` warnings).

## 2026-12-17 — macOS CoreML Segmentation Hang & Cancel/Quit Freeze Fix
- **Environment**: Apple M4 Pro (12 cores, 24 GB unified RAM), macOS `26.5.2` (`25F84`), `aarch64-apple-darwin`.
- **Root Causes Diagnosed**:
  1. `CoreMLExecutionProvider` (`ComputeUnits::All` + `ModelFormat::MLProgram`) fragmented `birefnet.onnx` into 73+ dynamic subgraphs where `ANECompiler::ValidateUnits` burned 100% CPU / 5.4 GB peak RAM for ~11 minutes inside `OrtApis::CreateSession` (`sample 72447`).
  2. `ort = 2.0.0-rc.15` defaults `SessionBuilder` to `AutoDevicePolicy::MaxEfficiency`, silently registering an unconfigured CoreML EP on macOS even when only `EpBackend::Cpu` is selected; fixed with `.with_auto_device(AutoDevicePolicy::PreferCPU)`.
  3. Empirical M4 Pro (`CPUAndGPU` + `MLProgram` vs. CPU EP `MLAS/NEON`) benchmarks:
     - **BiRefNet (`1024×1024`)**: CPU `1.442s open + 5.801s run = 7.243s` vs. CoreML `>60s` cold compile stall across 70+ subgraphs.
     - **LaMa (`512×512`)**: CPU `0.729s open + 0.634s run = 1.363s` vs. CoreML `8.421s open + 3.125s run = 11.546s` cold / `5.096s open + 1.975s run = 7.072s` warm (`psnr=120.00dB`, 5.2–8.5x slower).
     - **MoGe-2 (`512×512`)**: CPU `0.880s open + 5.782s run = 6.662s` vs. CoreML uncatchable `SIGABRT` in `MPSGraphExecutable.mm:1484` (`'mps.matmul' op contracting dimensions differ 1 & 1024`).
  4. `WorkerHandle::drop` blocked `-[NSApplication terminate:]` in `_pthread_join` / `__ulock_wait` while `splat-worker` was inside ORT C++, and `OrtSessionRunner` / `OrtModelSession` lacked `LoadCanceler::cancel()` / `RunOptions::terminate()` + cancel-before-fallback checks; fixed with bounded `shutdown_with_timeout(500ms)`, `on_exit` `request_shutdown()`, and ORT load/run termination.
- **Fixes Applied**:
  - Updated `splat-infer` (`session.rs`, `pipeline.rs`): set `AutoDevicePolicy::PreferCPU`, macOS `ComputeUnits::CPUAndGPU` + cache subdir `coreml-cache/cpu-and-gpu-mlprogram`, macOS `default_platform_policies()` defaulting all 3 models to `ModelEpPolicy::ForceCpu` with `ExecutionDevice::CpuDefault` (`platform_default()`), `LoadCanceler::cancel()` + `RunOptions::terminate()` 25ms `Condvar` watchers, cancel checks before/after `open_session` and before CPU fallback, and deduplicated `PipelineEvent::Cancelled`.
  - Updated `splat-app` (`worker.rs`, `state.rs`, `ui.rs`): added `"CPU (Apple Silicon)"` badge for `ExecutionDevice::CpuDefault`, `AppState.cancelling` (`"Cancelling…"`), `SplatStudioApp::on_exit` calling `worker.request_shutdown()`, and `WorkerHandle::shutdown_with_timeout(500ms)` detaching blocked threads on timeout.
- **Live `--release` E2E Verification (`cargo test -p splat-infer --release --manifest-path desktop/Cargo.toml test_live_coreml_vs_cpu_benchmark -- --ignored --nocapture`)**:
  - `web/assets/example.webp` (`512×512`):
    - `segment`: `7.822s` (`coverage=0.5345`, `no_subject=false`)
    - `layered`: `15.013s` (`device=CpuDefault`, `splats=341,569`, `center_depth=1.1136`; `inpaint=1.846s`, `predict_bg=6.641s`, `predict_fg=6.493s`, `merge=0.001s`, `pack=0.026s`)
    - `full`: `7.609s` (`device=CpuDefault`, `splats=484,416`, `center_depth=1.1050`; `prepare=0.005s`, `predict=5.496s`, `inpaint=1.936s`, `pack=0.172s`)
  - `eyyuperten-cat-9720087.png` (`3397×5095`):
    - `segment`: `6.109s` (`coverage=0.2909`, `no_subject=false`) — down from ~11 minutes
    - `layered`: `25.416s` (`device=CpuDefault`, `splats=975,789`, `center_depth=1.6768`; `inpaint=4.747s`, `predict_bg=6.216s`, `predict_fg=13.857s`, `merge=0.006s`, `pack=0.069s`)
    - `full`: `18.539s` (`device=CpuDefault`, `splats=968,709`, `center_depth=1.6752`; `prepare=0.033s`, `predict=7.480s`, `inpaint=8.799s`, `pack=2.227s`)
- **Quality Gates & DMG Rebuild**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check` — passed.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings` — passed (`0` warnings).
  - `cargo test --workspace --manifest-path desktop/Cargo.toml` — **`91` passed, `0` failed, `2` ignored** (`splat-app`: `4` + `14`, `splat-core`: `26` + `7`, `splat-infer`: `16` + `2` ignored, `splat-models`: `2` + `10`, `splat-render`: `5`, `splat-video`: `3` + `4`).
  - `cargo check -p splat-core -p splat-render -p splat-video --all-targets --target x86_64-pc-windows-msvc --manifest-path desktop/Cargo.toml` — passed (`0` errors, `0` warnings).
  - `./desktop/installer/build_dmg.sh` — built `desktop/installer/SplatStudio-0.1.0-arm64.dmg` (**`17.49 MB` / `18,343,316` bytes**, `< 50 MB`, `arm64`, valid `Info.plist`, ad-hoc `codesign --verify --deep --strict`).

## 2026-12-18 (`bfb80f0`) — MoGe-3 Pure-PyTorch CPU/CUDA Sparse Refiner (`splat_studio/`)
- **Spec & Plan**: `docs/superpowers/specs/2026-12-18-moge3-cpu-refiner-design.md`, `docs/superpowers/plans/2026-12-18-moge3-cpu-refiner.md`.
- **Implementation**:
  - Added `splat_studio/layered/moge3.py` (`NeighborCache`, `PoolCache`, `build_neighbor_cache`, `SubmanifoldConv3d`, `SparseResBlock3d`, `PoolDown`, `NearestUp`, `Sparse3DUNet`, `MoGe3Model`, `MoGe3InferOptions`) running MoGe-3 (`microsoft/moge-3-vitl`) in pure PyTorch on both CUDA and CPU with zero `FlexGEMM`/`Triton` dependencies.
  - Updated `splat_studio/layered/foreground.py` (`MOGE3_MODEL_ID`, `resolve_moge_version`, `resolve_moge_refine_steps`, `ForegroundGeometryModel`) to default to MoGe-3 (`refine_steps=3`) while preserving `SPLAT_MOGE_VERSION=2` / `SPLAT_MOGE_REFINE_STEPS=0..3` overrides and `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"`.
  - Added `tests/test_moge3_refiner.py` (dense `F.conv3d` & `AvgPool3d` equivalence, boundary safety, FP32 negative-`logz` voxelization, `ConvStack` FP32 autocast restoration, `refine_steps=0..2`, strict checkpoint loading, env validation, and MoGe-2 fallback), updated `tests/test_layered_foreground.py::test_foreground_geometry_model_predict_and_unload`, and pinned `tools/export_desktop_onnx.py` MoGe-2 ONNX parity/fixture oracles (`ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)`, verified by `tests/test_export_desktop_onnx.py`).
- **Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`26` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 26 source files`).
  - `uv run --no-sync pytest -v` — **`61` passed, `1` skipped** (`test_layered_e2e.py`).
- **Live `microsoft/moge-3-vitl` Verification (`web/assets/example.webp`, `512×512`, `focal=502.06`)**:
  - **CUDA (`refine_steps=3`)**: `cold=13.151s` (incl. initial HF weight load), `warm=1.300s`, `z=[0.440, 3.353]`, unit normals (`1.0000`); vs. `refine_steps=0` (`warm=0.141s`, `z=[0.441, 3.587]`, median rel depth diff `0.00487`); vs. MoGe-2 (`warm=0.153s`).
  - **CPU (`refine_steps=3`)**: `cold=25.559s`, `warm=17.943s`, `z=[0.440, 3.360]`, unit normals (`1.0000`); `refine_steps=0`: `cold=7.918s`, `warm=5.301s`.
  - **CUDA vs. CPU (`v3`, `refine_steps=3`)**: median relative depth diff `0.00101`, mean normal cosine `1.000000`.
  - **Live E2E (`SPLAT_RUN_E2E=1 uv run --no-sync pytest tests/test_layered_e2e.py -v -s`)**: **1/1 passed in 29.02s**.

## 2026-12-18 (`adea143`..HEAD) — Subject 360° (SAM 3D Objects + MoGe-3) & Live GPU E2E
- **Spec & Plan**: `docs/superpowers/specs/2026-12-18-sam3d-subject-360-design.md`, `docs/superpowers/plans/2026-12-18-sam3d-subject-360.md`.
- **Implementation**:
  - `splat_studio/layered/sam3d_sparse.py`, `sam3d_models.py`, `sam3d.py`: Pure-PyTorch port of the 4-checkpoint 3DGS inference path of `facebook/sam-3d-objects` (`ss_generator`, `ss_decoder`, `slat_generator`, `slat_decoder_gs`), reusing `NeighborCache` packed-`int64` hashing, sequential `bf16`/`fp16` stage unloading, and `sam3d_status()` / `Sam3DAuthError` gated-access handling (`HF_TOKEN`, `hf auth login`, `SPLAT_SAM3D_DIR`).
  - `splat_studio/layered/subject360_fuse.py`, `subject360.py`, `merge.py`, `pipeline.py`, `model.py`, `server.py`: Hole-only LaMa (`pad=0`), MoGe-3 front + SAM 3D back metric alignment polish (`polish_sam3d_alignment`), front-shell culling + rim color matching (`cull_front_sam3d`), contiguous `[subject_slice, bg_slice]` `.splat` packing (`pack_subject360_scene`), `GET /api/status` `sam3d_available`/`sam3d_detail`, `?mode=subject360`, and sequential `?layer=all|subject` `.ply` export preserving `.pt`.
  - `web/viewer.js`, `web/sort_worker.js`, `web/video_export.js`, `web/workflow.js`, `web/app.js`, `frontend/src/main.jsx`: 360° orbit (`±75°` pitch), off-thread 16-bit counting depth sort (`sortEpoch`/`inFlightEpoch` + `pendingSort` coalescing), `75°..105°` background auto-fade (`bgFadeAlpha`), `Subject 360°` mode toggle, `Scene` / `Subject only` layer toggle + `-subject.ply` export, `subject360Stages` (10 stages), and 6-second 360° turntable H.264 MP4 export (`turntableOrbitAngles`).
  - Added unit tests (`tests/test_sam3d_sparse.py`, `tests/test_sam3d.py`, `tests/test_subject360_fuse.py`, `tests/test_subject360_api.py`, `tests/viewer_360.test.mjs`, `tests/workflow.test.mjs`) and opt-in live GPU E2E (`tests/test_subject360_e2e.py`).
- **Live GPU E2E (`$env:SPLAT_RUN_SAM3D_E2E="1"; uv run --no-sync pytest tests/test_subject360_e2e.py -v -s`, `NVIDIA GeForce RTX 4090 Laptop GPU`, `web/assets/example.webp` 512×512)**:
  - **Result**: **1/1 passed in `101.75s`**, peak CUDA VRAM **`3.80 GiB`** (`< 14 GiB` limit).
  - **Splat & PLY counts**: `splats=548,781`, `subject_splats=348,972` (`moge=141,760`, `sam3d=207,212`), `ply_all=548,781` vertices, `ply_subject=348,972` vertices (all finite).
  - **Stage timings**: `inpaint=2.552s`, `predict_bg=6.568s`, `predict_fg=1.316s`, `complete_360=45.226s`, `fuse=4.860s`, `pack=0.268s`.
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`36` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 36 source files`).
  - `uv run --no-sync pytest -v` — **`102` passed, `2` skipped** (`test_layered_e2e.py`, `test_subject360_e2e.py`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`24/24` passed**.

## 2026-12-18 (`21bffce`..HEAD) — Final Review Fix Wave (`Subject 360°` Branch)
- **Fixes Applied**:
  - `web/viewer.js` (`SplatViewer`): Added `sortWorkerFailed` guard in constructor and `ensureSortWorker()`; updated `worker.onerror` to set `sortWorkerFailed = true`, clear `sortWorker`/`sortInFlight`/`inFlightEpoch`/`pendingSort`, call `worker.terminate?.()`, and fall back synchronously via `sortSync()` + `invalidate()` in `360` mode without deadlocking. Added `FakeWorker` `onerror` fallback test in `tests/viewer_360.test.mjs`.
  - `splat_studio/layered/subject360.py`: Guarded `_fuse_and_push_bg` via `_lift_optional_bg` so `not np.any(geom.bg_alpha >= 0.5)` (e.g., `inpaint_bg=False` + full-frame `255` mask) constructs an empty `Gaussians3D` directly on `fused.subject_ndc.mean_vectors.device` instead of invoking `_lift_moge_background`. Added `test_subject360_no_inpaint_full_frame_mask_produces_zero_bg_scene` in `tests/test_subject360_api.py`.
  - `web/app.js`: Updated `dispatchMode()` to show `selected.mode ?? selectedMode` when `selected.result || selected.pending || selected.phase === "awaiting_mask"`.
  - `pyproject.toml` + `uv.lock`: Declared `"pyyaml>=6,<7"` in `[project.dependencies]` and refreshed `uv.lock` via `uv lock --offline`.
  - Rebuilt Vite bundle (`npm --prefix frontend run build`) and synced `web/index.html` + `web/ui/`.
- **Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`36` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 36 source files`).
  - `uv run --no-sync pytest -v` — **`103` passed, `2` skipped** (`test_layered_e2e.py`, `test_subject360_e2e.py`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-18 (`f2df74f`..HEAD) — Pure-PyTorch SAM 3D Body (`MHR`) + MoGe-3 Person 360° Reconstruction
- **Implementation**:
  - Added pure-PyTorch `facebook/sam-3d-body-dinov3` engine in `splat_studio/layered/sam3d_body_math.py`, `splat_studio/layered/sam3d_body_models.py`, and `splat_studio/layered/sam3d_body.py` (`timm` `vit_huge_plus_patch16_dinov3_qkvb` + SAM promptable decoder/camera heads + TorchScript `assets/mhr_model.pt`, loading all `1,127` checkpoint keys with `0` unexpected and `0` non-MHR missing keys, and matching `scipy.spatial.transform.Rotation` within `< 1e-5`).
  - Added MoGe-3 front-preserving + Laplacian-sculpted fusion & Option A anatomical back texturing in `splat_studio/layered/person360_fuse.py` (`align_mhr_to_moge`, `_expand_silhouette_xy`, `_sculpt_depth_laplacian`, `sculpt_mhr_to_moge`, `color_back_mesh_anatomical`, `_gate_moge_outliers`, `fuse_moge_and_mhr`).
  - Wired `engine="body"|"objects"` end-to-end across `splat_studio/layered/pipeline.py`, `splat_studio/layered/subject360.py`, `splat_studio/server.py` (`sam3d_body_available` / `sam3d_body_detail`, `resolve_subject360_engine`), `frontend/src/main.jsx` (`id="mask-360-engine"` `Body (MHR) | General (Objects)` `ToggleGroup` inside `.mask-actions`), `web/app.js`, and rebuilt Vite assets (`npm --prefix frontend run build`, `2.93s`).
  - Added unit, API, and opt-in E2E tests in `tests/test_sam3d_body.py`, `tests/test_person360_fuse.py`, `tests/test_sam3d_body_e2e.py`, and `tests/test_subject360_api.py`.
- **Gate 0 Verification (`DSC_1256-2.jpg` via `diag_cache.npz` on `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - `MHR inference: 14.12 s` (cold load + inference), peak VRAM **`6.62 GB`** (`< 16 GB`), `Fuse` timing `9.11 s` (covering both debug `sculpt_mhr_to_moge` + `fuse_moge_and_mhr`, ~`4.5 s` per call).
  - `Raw vertex IoU (approx): 0.798` -> `Sculpted IoU (approx): 0.846`, front depth residual vs MoGe-3: **`median=1.00 mm`, `p90=5.87 mm`**.
  - `Splats`: `front(MoGe-3)=410,004`, `back(MHR)=222,702`, `total=632,706`, `Gated outlier pixels=1046`.
  - Visual inspection of `0°`, `0° face closeup`, `45°`, `90°`, and `180°` renders confirmed crisp native MoGe-3 front quality, eliminated waist horizontal streaking, natural crown hair on the back of the head (zero face mirroring), and clean outer-flank back jacket tones without chest medal/badge bleed.
- **Live GPU E2E (`$env:SPLAT_RUN_SAM3D_BODY_E2E='1'; uv run --no-sync pytest tests/test_sam3d_body_e2e.py -v -s`)**:
  - **Result**: **1/1 passed in `22.56s`** (`tests/test_sam3d_body_e2e.py::test_sam3d_body_live_gpu_e2e`).
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`44` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 44 source files`).
  - `uv run --no-sync pytest -v` — **`114` passed, `3` skipped** (`test_layered_e2e.py`, `test_sam3d_body_e2e.py`, `test_subject360_e2e.py`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-19 (`782928c`..HEAD) — Pure-PyTorch LHM++ (`LHMPP-700M-PixelShuffle`) Subject 360° Integration
- **Implementation**:
  - Downloaded public `Damo_XR_Lab/LHMPP-700M-PixelShuffle` (`config.json`, `model.safetensors`, `5.23 GB`) from ModelScope and 9 selective `3DAIGC/LHMPP-Prior` files (incl. `multiHMR_896_L.pt`, `SMPLX_NEUTRAL.npz`, `1_160000.ply`, `cano_1_volume.npz`) from Hugging Face to `%LOCALAPPDATA%\splat-studio\lhmpp\`.
  - Implemented pure-PyTorch LHM++ with zero compiled MSVC/CUDA extensions in `splat_studio/layered/lhmpp_sonata.py` (Z-order/Hilbert serialization, SDPA `SerializedAttention`, `SonataCPE` wrapping `sam3d_sparse.SparseSubmanifoldConv3d`, `SonataPTv3`), `lhmpp_skinning.py` (Rodrigues/Shepperd/LBS + FITE diffused voxel weights), `lhmpp_pose.py` (`MultiHMR` 53-joint SMPL-X pose estimator with neutral A-pose fallback), `lhmpp_models.py` (`LHMPPNet` with exact upstream double-add in `_SD3PMMBlock` and `(0, 4, 1, 2, 3)` spconv weight permute), and `lhmpp.py` (`resolve_lhmpp_checkpoints`, `SPLAT_LHMPP_DIR`, `lhmpp_status`, sequential `LhmppModel`).
  - Implemented `splat_studio/layered/lhmpp_fuse.py` (`srgb_to_linear`, dust filtering `opacity >= 0.05`, MoGe-3 bbox seeding, 9-DoF `align_gaussians_to_silhouette` **without** `warp_gaussians_to_moge`, `trim_bottom_cropped_gaussians` when `alpha[-5:, :] >= 0.5`, and `densify_and_retexture_front_gaussians` with `0.90` front-child opacity floor).
  - Wired `engine="lhmpp"|"body"|"objects"` (default priority `lhmpp -> body -> objects`) across `pipeline.py`, `subject360.py`, `server.py` (`lhmpp_available`/`lhmpp_detail` in `GET /api/status`), `frontend/src/main.jsx` (3-way `#mask-360-engine` `ToggleGroup`), `web/app.js`, and rebuilt Vite bundle (`frontend/dist/` -> `web/`).
  - Added `tests/test_lhmpp.py`, `tests/test_lhmpp_fuse.py`, `tests/test_lhmpp_e2e.py`, and updated `tests/test_subject360_api.py`.
- **Gate 0 Verification (`DSC_1256-2.jpg` on `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - `LHM++ predict: 12.14 s` (cold load + MultiHMR + 700M LHM++ + 160K skinning), peak VRAM **`5.35 GB`** (`< 16 GB`), `fallback_pose=False`, `N=160,000`, all finite, aligned silhouette **`IoU=0.907`**, `0` purple medal bleed on back torso.
  - Final `fuse_moge_and_lhmpp`: `front=432,405`, `back=99,751`, **`total=532,156`** splats; visual inspection of `FINAL_{0deg,0deg_face,45deg,90deg,180deg}.png` confirmed pinhole-free crisp face/eyes/badge/jacket at `0°`, smooth natural 3D nose/chin/head profile at `90°` (fixing the minor kink from Z-warping), and clean back jacket with no medal bleed at `180°`.
- **Live GPU E2E (`$env:SPLAT_RUN_LHMPP_E2E='1'; uv run --no-sync pytest tests/test_lhmpp_e2e.py -v -s`)**:
  - **Result**: **1/1 passed in `50.61s`** (full BiRefNet -> LaMa -> MoGe-3 -> MultiHMR -> LHM++ -> fusion -> `.splat` + `.pt` export on CUDA, `< 16 GB` peak VRAM).
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`53` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 53 source files`).
  - `uv run --no-sync pytest -v` — `122` passed, `4` skipped (`test_layered_e2e.py`, `test_lhmpp_e2e.py`, `test_sam3d_body_e2e.py`, `test_subject360_e2e.py`), plus `test_lhmpp_fuse.py` **`3/3` passed** after tightening float32 opacity assertion (`0.90 - 1e-6`) -> `123` passed total.
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-18 (`7013b26`..HEAD) — Unified Subject 360° Silhouette Alignment, Warp & Tangent-Plane Front Subdivision (`subject360_adapt.py`)
- **Root-Cause Diagnosis (`DSC_1256-2.jpg`, 120 mm telephoto `1955×2932`, `focal=9773.85 px`, `Z≈11.5 m`)**:
  - Same-bin `(bu, bv)` front pairing in the original `polish_sam3d_alignment` yielded zero lateral `(dx, dy)` gradient, leaving a `~40 px` horizontal offset (`IoU=0.749`), while hard-concatenating a nearly flat telephoto MoGe-3 front sheet (`0.11 m` span) onto volumetric SAM 3D (`0.39 m` span) caused double silhouettes and cheek/bun/calf seams at 45°/90°.
- **Implementation**:
  - Added reusable `splat_studio/layered/subject360_adapt.py` (`align_gaussians_to_silhouette`, `warp_gaussians_to_moge`, `retexture_front_gaussians`, `densify_and_retexture_front_gaussians`): bounded 9-DoF silhouette Chamfer + MoGe depth optimization (`scale ∈ [1/1.8, 1.8]`, anisotropy `<= 1.25`, `rot <= 25°`), bidirectional TPS contour warping + ray-aligned coarse MoGe depth anchoring, watertight coarse Z-buffer front-visibility gating without back-side bleed, exposure-calibrated back/side colors, and budget-aware `3×3` / `2×2` / `1×1` tangent-plane front Gaussian subdivision with per-child photo RGB re-projection.
  - Updated `splat_studio/layered/subject360_fuse.py` (`polish_sam3d_alignment`, `fuse_moge_and_sam3d`) and expanded `tests/test_subject360_fuse.py` (`17` tests covering telephoto shift recovery, TPS silhouette expansion, front-only photo retexturing, and budget-aware tangent-plane subdivision).
- **Verification on `DSC_1256-2.jpg` (`diag_cache.npz` -> production `fuse_moge_and_sam3d`)**:
  - `IoU(dil3)`: `0.6882` (raw) -> `0.8862` (aligned) -> `0.9259` (warped) -> **`0.9697`** (final fused, `312,597` subdivided front splats + `96,931` back/side splats in `4.93 s`); visual inspection across `0°`, `45°`, `90°`, and `180°` confirmed single-object geometry and crisp photo front detail without double buns, leg sheets, or back-side bleed.
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`37` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 37 source files`).
  - `uv run --no-sync pytest -v` — **`107` passed, `2` skipped** (`test_layered_e2e.py`, `test_subject360_e2e.py`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-18 (`f2df74f`..HEAD) — Pure-PyTorch SAM 3D Body (`MHR`) + MoGe-3 Person 360° Reconstruction
- **Implementation**:
  - Added pure-PyTorch `facebook/sam-3d-body-dinov3` engine in `splat_studio/layered/sam3d_body_math.py`, `splat_studio/layered/sam3d_body_models.py`, and `splat_studio/layered/sam3d_body.py` (`timm` `vit_huge_plus_patch16_dinov3_qkvb` + SAM promptable decoder/camera heads + TorchScript `assets/mhr_model.pt`, loading all `1,127` checkpoint keys with `0` unexpected and `0` non-MHR missing keys, and matching `scipy.spatial.transform.Rotation` within `< 1e-5`).
  - Added MoGe-3 front-preserving + Laplacian-sculpted fusion & Option A anatomical back texturing in `splat_studio/layered/person360_fuse.py` (`align_mhr_to_moge`, `_expand_silhouette_xy`, `_sculpt_depth_laplacian`, `sculpt_mhr_to_moge`, `color_back_mesh_anatomical`, `_gate_moge_outliers`, `fuse_moge_and_mhr`).
  - Wired `engine="body"|"objects"` end-to-end across `splat_studio/layered/pipeline.py`, `splat_studio/layered/subject360.py`, `splat_studio/server.py` (`sam3d_body_available` / `sam3d_body_detail`, `resolve_subject360_engine`), `frontend/src/main.jsx` (`id="mask-360-engine"` `Body (MHR) | General (Objects)` `ToggleGroup` inside `.mask-actions`), `web/app.js`, and rebuilt Vite assets (`npm --prefix frontend run build`, `2.93s`).
  - Added unit, API, and opt-in E2E tests in `tests/test_sam3d_body.py`, `tests/test_person360_fuse.py`, `tests/test_sam3d_body_e2e.py`, and `tests/test_subject360_api.py`.
- **Gate 0 Verification (`DSC_1256-2.jpg` via `diag_cache.npz` on `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - `MHR inference: 14.12 s` (cold load + inference), peak VRAM **`6.62 GB`** (`< 16 GB`), `Fuse` timing `9.11 s` (covering both debug `sculpt_mhr_to_moge` + `fuse_moge_and_mhr`, ~`4.5 s` per call).
  - `Raw vertex IoU (approx): 0.798` -> `Sculpted IoU (approx): 0.846`, front depth residual vs MoGe-3: **`median=1.00 mm`, `p90=5.87 mm`**.
  - `Splats`: `front(MoGe-3)=410,004`, `back(MHR)=222,702`, `total=632,706`, `Gated outlier pixels=1046`.
  - Visual inspection of `0°`, `0° face closeup`, `45°`, `90°`, and `180°` renders confirmed crisp native MoGe-3 front quality, eliminated waist horizontal streaking, natural crown hair on the back of the head (zero face mirroring), and clean outer-flank back jacket tones without chest medal/badge bleed.
- **Live GPU E2E (`$env:SPLAT_RUN_SAM3D_BODY_E2E='1'; uv run --no-sync pytest tests/test_sam3d_body_e2e.py -v -s`)**:
  - **Result**: **1/1 passed in `22.56s`** (`tests/test_sam3d_body_e2e.py::test_sam3d_body_live_gpu_e2e`).
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`44` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 44 source files`).
  - `uv run --no-sync pytest -v` — **`114` passed, `3` skipped** (`test_layered_e2e.py`, `test_sam3d_body_e2e.py`, `test_subject360_e2e.py`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-19 (`782928c`..HEAD) — Pure-PyTorch LHM++ (`LHMPP-700M-PixelShuffle`) Subject 360° Integration
- **Implementation**:
  - Downloaded public `Damo_XR_Lab/LHMPP-700M-PixelShuffle` (`config.json`, `model.safetensors`, `5.23 GB`) from ModelScope and 9 selective `3DAIGC/LHMPP-Prior` files (incl. `multiHMR_896_L.pt`, `SMPLX_NEUTRAL.npz`, `1_160000.ply`, `cano_1_volume.npz`) from Hugging Face to `%LOCALAPPDATA%\splat-studio\lhmpp\`.
  - Implemented pure-PyTorch LHM++ with zero compiled MSVC/CUDA extensions in `splat_studio/layered/lhmpp_sonata.py` (Z-order/Hilbert serialization, SDPA `SerializedAttention`, `SonataCPE` wrapping `sam3d_sparse.SparseSubmanifoldConv3d`, `SonataPTv3`), `lhmpp_skinning.py` (Rodrigues/Shepperd/LBS + FITE diffused voxel weights), `lhmpp_pose.py` (`MultiHMR` 53-joint SMPL-X pose estimator with neutral A-pose fallback), `lhmpp_models.py` (`LHMPPNet` with exact upstream double-add in `_SD3PMMBlock` and `(0, 4, 1, 2, 3)` spconv weight permute), and `lhmpp.py` (`resolve_lhmpp_checkpoints`, `SPLAT_LHMPP_DIR`, `lhmpp_status`, sequential `LhmppModel`).
  - Implemented `splat_studio/layered/lhmpp_fuse.py` (`srgb_to_linear`, dust filtering `opacity >= 0.05`, MoGe-3 bbox seeding, 9-DoF `align_gaussians_to_silhouette` **without** `warp_gaussians_to_moge`, `trim_bottom_cropped_gaussians` when `alpha[-5:, :] >= 0.5`, and `densify_and_retexture_front_gaussians` with `0.90` front-child opacity floor).
  - Wired `engine="lhmpp"|"body"|"objects"` (default priority `lhmpp -> body -> objects`) across `pipeline.py`, `subject360.py`, `server.py` (`lhmpp_available`/`lhmpp_detail` in `GET /api/status`), `frontend/src/main.jsx` (3-way `#mask-360-engine` `ToggleGroup`), `web/app.js`, and rebuilt Vite bundle (`frontend/dist/` -> `web/`).
  - Added `tests/test_lhmpp.py`, `tests/test_lhmpp_fuse.py`, `tests/test_lhmpp_e2e.py`, and updated `tests/test_subject360_api.py`.
- **Gate 0 Verification (`DSC_1256-2.jpg` on `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - `LHM++ predict: 12.14 s` (cold load + MultiHMR + 700M LHM++ + 160K skinning), peak VRAM **`5.35 GB`** (`< 16 GB`), `fallback_pose=False`, `N=160,000`, all finite, aligned silhouette **`IoU=0.907`**, `0` purple medal bleed on back torso.
  - Final `fuse_moge_and_lhmpp`: `front=432,405`, `back=99,751`, **`total=532,156`** splats; visual inspection of `FINAL_{0deg,0deg_face,45deg,90deg,180deg}.png` confirmed pinhole-free crisp face/eyes/badge/jacket at `0°`, smooth natural 3D nose/chin/head profile at `90°` (fixing the minor kink from Z-warping), and clean back jacket with no medal bleed at `180°`.
- **Live GPU E2E (`$env:SPLAT_RUN_LHMPP_E2E='1'; uv run --no-sync pytest tests/test_lhmpp_e2e.py -v -s`)**:
  - **Result**: **1/1 passed in `50.61s`** (full BiRefNet -> LaMa -> MoGe-3 -> MultiHMR -> LHM++ -> fusion -> `.splat` + `.pt` export on CUDA, `< 16 GB` peak VRAM).
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`53` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 53 source files`).
  - `uv run --no-sync pytest -v` — `122` passed, `4` skipped (`test_layered_e2e.py`, `test_lhmpp_e2e.py`, `test_sam3d_body_e2e.py`, `test_subject360_e2e.py`), plus `test_lhmpp_fuse.py` **`3/3` passed** after tightening float32 opacity assertion (`0.90 - 1e-6`) -> `123` passed total.
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25` passed**.

## 2026-12-19 — Multi-Object SAM 3D Scene Recreation (`splat_studio.scene_objects` + `gs-refine --auto-objects` / `--objects-dir`)
- **Implementation**:
  - `splat_studio/layered/sam3d.py`: Added `Sam3DObjectRequest` and stage-batched `Sam3DObjectsModel.predict_batch` (loads each of the 3 checkpoint stages once across all `K` objects).
  - `splat_studio/layered/subject360_adapt.py`: Added occlusion-aware `occluder_mask` support to `align_gaussians_to_silhouette` and `densify_and_retexture_front_gaussians`, plus `subsample_gaussians_by_importance`.
  - `splat_studio/scene_objects/` (`__init__.py`, `segmenter.py`, `bundle.py`, `cli.py`, `__main__.py`): Mask2Former (`facebook/mask2former-swin-large-coco-instance`) vehicle instance segmentation, custom PNG mask loader, front-to-back depth ordering & overlap resolution, per-object `occluder_mask` unions, versioned Objects Bundle (`schema_version = 1`: `manifest.json`, `masks/*.png`, `objects/*.pt`, `preview_masks.png`).
  - `tools/gs_refine/` (`config.py`, `objects.py`, `geom.py`, `init.py`, `optimize.py`, `cli.py`, `pyproject.toml`): Added `--auto-objects` (spawns root Python 3.12 extractor with `VIRTUAL_ENV` stripped), `--objects-dir`, `--max-objects 8`, `--object-classes car,bus,truck,motorcycle,bicycle`, `--objects-compose-after`, auto-raised default `--max-splats 1_000_000`, `prepare_objects_bg_geometry` (LaMa car-free `bg_init_rgb` + original inner `rgb` supervision), `linear_to_srgb -> rgb_to_sh0`, MoGe-2 road depth scale re-anchoring, Stage 3 depth-anchor masking & held-aside `back_params`, Stage 4 `protected_mask` pruning bypass + `0.15x` geometry grad damping, and `explicit_package_bases = true` in `pyproject.toml`.
- **Full Quality Gates**:
  - Root: `ruff format --check` (`50` files), `ruff check`, strict `mypy` (`50` source files), `pytest -q` — **`122 passed, 3 skipped`** (`27.63s`).
  - `tools/gs_refine/`: `ruff format --check` (`25` files), `ruff check`, strict `mypy gs_refine tests` (`25` source files), `pytest -v` — **`109 passed, 2 skipped`** (`14.79s`).
- **Live GPU E2E (`DSC_2443.jpg`, `3664×4580`, Nikon Z50 II `103 mm` eq., `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - **Stage 0 (`--auto-objects --max-objects 8`)**: Cleanly segmented & reconstructed 8 hero vehicles in front-to-back order (`obj_00_car 40.3m`, `obj_01_car 48.2m`, `obj_02_car 55.9m`, `obj_03_car 58.8m`, `obj_04_car 61.3m`, `obj_05_bus 65.5m`, `obj_06_car 70.6m`, `obj_07_truck 75.7m`; `480,000` object splats, `243.62s` cold incl. initial Mask2Former download). Metric object extents matched real vehicles (`2.2–2.5 m` wide, `3.5–5.4 m` long, `2.1–2.7 m` tall).
  - **Run 1 (`--max-tilt 25.0`, cold)**: `999,980` splats (`480,000` obj + `129,106` seeded), `source_psnr_db=35.922`, `source_ssim=0.98552`, `peak_vram_mb=5304.01`, `total_elapsed_s=414.088s`. (`25°` exceeded the `14.9°` telephoto FOV, swinging novel views outside the frustum.)
  - **Run 2 (`--objects-dir`, `--max-tilt 6.0`, warm bundle reuse)**: `999,968` splats (`480,000` obj + `129,060` seeded), `warm_psnr_db=32.126`, `source_psnr_db=35.87`, `source_ssim=0.98442`, `peak_vram_mb=5310.59`, `total_elapsed_s=125.33s` (`stage1_geometry=6.80s`, `stage2_init=0.84s`, `stage3_warm_fit=11.70s`, `stage4_round1=59.67s`, `stage4_round2=44.52s`, `stage5_export=1.69s`). Sharp source-view alignment with zero double shells or gamma darkening, solid 3D vehicle parallax at `±6°` (`novel_005.png`, `compare_005.png`). Observed artifacts: bottom-left frame-cropped taxi (`obj_00_car`) shows a flat-cut bottom edge; Stage 4 hole seeding still adds mild speckling along occluded street edges.

## 2026-12-19 (`37e5471`..HEAD) — LHM++ Multi-View Sparse CG Distillation (Replacing `0.90` Opacity Floor)
- **Root-Cause Audit (`DSC_1256-2.jpg` under exact `web/viewer.js` `2.8σ` anisotropic math)**:
  - The prior Gate 0 preview used clamped isotropic `<= 4 px` dots, masking how `densify_and_retexture_front_gaussians` + `opacity.clamp(min=0.90)` hardened soft overlapping head splats (raw median opacity `~0.15` on head) into dark chin smears and red lip blotches at `45°–90°`.
  - Gate 0A tested upstream `MLPPixelShuffleDPTHead` (`neural_renderer`, `0.014s–0.023s/view`); it rendered cleanly but was only marginally sharper than raw GS due to `840×504` single-view inputs (~`80 px` head), so it was omitted from production.
- **Implementation**:
  - Added `splat_studio/layered/lhmpp_distill.py`: `DistillCamera`, `DistillConfig`, `DistillInput`, `subdivide_front_energy_preserving` (`2×2` split with energy-preserving opacity `1 - (1 - α)^0.55` capped to `subject_budget`), and `distill_lhmpp_multiview` (1-pass tile-skipped sparse transmittance `W_v`, interior-only photo masking `(alpha >= 0.90) & (trans <= 0.15)`, auto-framed upper-body/head closeup camera, non-conflicting orbit views `(-135°, -90°, -55°, 55°, 90°, 135°, 180°)`, `lam=0.25`, `wt_full=3.0`, `wt_face=5.0`, `wt_orbit=1.0`, `35` Jacobi-preconditioned CG iterations in sRGB space returning linear RGB CPU `Gaussians3D`).
  - Updated `splat_studio/layered/lhmpp_fuse.py` (lowered `_MIN_INIT_OPACITY = 0.02`, removed `_FRONT_OPACITY_FLOOR` and `densify_and_retexture_front_gaussians`, added `device: torch.device | None = None`, runs `distill_lhmpp_multiview` on CUDA and clean aligned raw LHM++ on CPU) and `splat_studio/layered/subject360.py` (passes `device=request.device`).
  - Added `tests/test_lhmpp_distill.py` and updated `tests/test_lhmpp_fuse.py` for soft-opacity preservation and `0.02` dust threshold.
- **Gate 0C-v2 Verification (`DSC_1256-2.jpg`, exact `web/viewer.js` `2.8σ` anisotropic math)**:
  - Subdivided `53,496` front splats → `N=315,876` (`op med=0.313`).
  - Core distill timing: `11.32s` (`vis_0` + 7 orbit refs) + `30.49s` (9 sparse `W_v`, `11.63M` nnz) + `2.33s` (35 CG iters, `clamped pct=1.26%`) = **`44.14s`**, peak VRAM **`0.91 GB`**.
  - `0deg fg MSE: 0.01427 -> 0.00286` (**5.0× drop**); `Face fg MSE: 0.01917 -> 0.00361` (**5.3× drop**); visually confirmed zero shoulder/leg rim ghost, sharp face/badge/zipper/floral print, clean `45°`/`90°` sides, and clean `180°` back.
- **Live GPU E2E (`$env:SPLAT_RUN_LHMPP_E2E='1'; uv run --no-sync pytest tests/test_lhmpp_e2e.py -v -s`)**:
  - **Result**: **`1 passed in 80.78s`** (`< 90s` target, `< 16 GB` peak VRAM).
- **Full Quality Gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py` — passed (`61` files).
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py` — passed.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py` — passed (`Success: no issues found in 61 source files`).
  - `uv run --no-sync pytest -v` — **`133 passed, 4 skipped`** (`27.43s`).
  - `node --test tests/viewer_zoom.test.mjs tests/viewer_360.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs tests/workflow.test.mjs` — **`25/25 passed`**.

## 2026-12-19 (`86a24a8`..HEAD, branch `tiled_highres_3dgs`) — Global-Anchored Tiled High-Res 3DGS (`tools/gs_refine/`)
- **Branch Note**: Prior uncommitted FlexiCubes mesh + Hybrid Viewer work was preserved on branch `flexicubes` (`14a6069`) for future UV-mapped texture PNG baking; `tiled_highres_3dgs` branched cleanly from `main` (`86a24a8`).
- **Implementation**:
  - Added `tools/gs_refine/gs_refine/tiling.py` (`TileWindow`, `TiledMogeRequest`, `compute_tile_grid`, `tile_intrinsics`, `tile_blend_weights`, `align_tile_inv_depth_to_global`, `predict_tiled_moge_geometry`, `refine_tiled_with_difix`, `select_border_tile_windows`).
  - Added `tiled`, `tile_size`, `tile_overlap` in `config.py` and CLI flags (`--tiled`, `--tile-size 1024`, `--tile-overlap 0.25`) with smart `--tiled` defaults (`max_edge=2560`, `warm_steps=900`, `round_steps=1200`, `init_splats=800_000`, `max_splats=1_500_000`) and metrics logging in `cli.py`.
  - Wired tiled MoGe depth into `geom.py`, exact non-overlapping `render_tiled_frame` + shifted-intrinsics tiled source/border/novel crop optimization + CPU-resident uint8 novel target slicing into `optimize.py`, and tiled rendering/Difix/SSIM evaluation into `cli.py`.
  - Added `tools/gs_refine/tests/test_tiling.py` covering grid coverage, exact shifted intrinsics, outer-border blend weights, Huber affine + low-pass residual depth alignment, feathered Difix blending, CLI defaults/overrides, and bounded tiled Stage 3/4 rasterization crops.
- **Live GPU E2E (`DSC_2443.jpg`, `NVIDIA GeForce RTX 4090 Laptop GPU`, `--tiled --max-edge 2560 --max-tilt 6.0 --preview-edge 1920`)**:
  - Working resolution: **`2048×2560`** (`focal_px=7804.52`, `pad_px=717`, `pivot_depth_m=87.8731`).
  - Stage timings & VRAM: `stage1_geometry=20.208s` (`2,941.1 MB`), `stage2_init=4.416s` (`198.0 MB`), `stage3_warm_fit=22.145s` (`2,214.94 MB`), `stage4_round1=189.552s` (`5,794.21 MB`), `stage4_round2=195.32s` (`6,134.45 MB`), `stage5_export=2.414s` (`1,101.33 MB`).
  - **Total**: **`434.135s`**, peak VRAM **`6,134.45 MB`**, **`1,499,825` splats**, `warm_psnr_db=32.303`, `source_psnr_db=31.568`, `source_ssim=0.92832`, `seeded_hole_splats=0`.
  - **Visual inspection (`tiled_detail_crops.png`, `tiled_source_2560.png`, `preview/novel_005.png`, `preview/compare_005.png`)**: Zero tile seams across both full-res source and tilted novel views; feathered tiled Difix cleanly removed dark disocclusion halos between vehicles and sky/borders. Zoomed `512×512` crop MAEs vs. original `2048×2560`: taxi **`3.64`** (legible `29-64` plate, headlights, driver), lanterns **`6.10`**, MPV/pedestrians **`4.76`** (legible `3 62` plate, orange heart sign, bus window passengers), distant traffic **`5.98`**. Minor expected vertical stretching on dark right-hand building side walls at extreme tilt.
- **Quality Gates**:
  - `tools/gs_refine/`: `ruff format --check` (`27` files), `ruff check`, strict `mypy` (`27` source files), `pytest -q` — **`117 passed, 2 skipped`**.
  - Root: `pytest -q` — **`133 passed, 4 skipped`**.

## 2026-12-19 (`8471854`..HEAD, branch `tiled_highres_3dgs`) — Full-Frame MoGe-2 + Parallax-Matched Tiled Difix Curvature Fix
- **Root-Cause Diagnosis (`diag_novel005_global_vs_tiled_moge.png`)**:
  - Sub-cropping telephoto `DSC_2443.jpg` (`14.9°` full-frame FOV -> `7.5°` per `1024×1024` tile) pushed MoGe-2 outside its training FOV distribution, producing `-34%` to `+155%` mid-frequency dome/shear distortion (curved lampposts, tilted `P` sign, sheared bus, curved street).
  - Single-pass full-frame MoGe-2 at `2560×2048` took only **`3.92s`** (`2,990.4 MB` VRAM) with laser-straight geometry.
  - Additionally, unshifted `source_rgb` tile crops paired shifted foreground vehicles (`~500–750 px` parallax at `6°` orbit) with the wrong reference region during Stage 4 tiled Difix.
- **Fixes Applied**:
  - Reverted `geom.py` to single-pass full-frame `moge.predict` (preserving telephoto perspective priors) and removed the unused tiled-MoGe fusion helpers from `tiling.py`.
  - Added `ParallaxContext` + `match_source_tile_window` in `tiling.py` and wired parallax-shifted source reference crops into `refine_tiled_with_difix` (`cli.py`).
  - Updated `tools/gs_refine/tests/test_tiling.py` with identity, translation, boundary-clamp, and parallax-shifted Difix tests.
- **Live GPU E2E (`DSC_2443.jpg`, `dsc2443_tiled_v2`, `--tiled --max-edge 2560 --max-tilt 6.0 --preview-edge 1920`)**:
  - Stage timings & VRAM: `stage1_geometry=13.893s` (`2,990.42 MB`), `stage2_init=4.478s` (`198.0 MB`), `stage3_warm_fit=21.528s` (`2,184.74 MB`), `stage4_round1=185.458s` (`5,793.05 MB`), `stage4_round2=188.302s` (`6,137.47 MB`), `stage5_export=2.525s` (`1,103.09 MB`).
  - **Total**: **`416.265s`**, peak VRAM **`6,137.47 MB`**, **`1,499,603` splats**, `warm_psnr_db=31.743`, `source_psnr_db=31.677` (`+0.11 dB` vs. v1), `source_ssim=0.92928`.
  - **Visual inspection (`novel_005.png`, `compare_005.png`, `tiled_detail_crops.png`)**: Laser-straight left lamppost, upright blue `P` sign, upright solid bus and vehicles, straight street, zero tile seams, and improved `512×512` crop MAEs (`taxi 3.57`, `lanterns 6.07`, `mpv_peds 4.61`, `distant 5.94`).
- **Quality Gates**:
  - `tools/gs_refine/`: `ruff format --check` (`27` files), `ruff check`, strict `mypy` (`27` source files), `pytest -q` — **`117 passed, 2 skipped`**.
  - Root: `pytest -q` — **`133 passed, 4 skipped`**.

## 2026-12-19 (`e6bf81f`..HEAD) — MoGe-3 Default in `tools/gs_refine/` & Full-Frame `3664×4576` Live GPU E2E
- **Implementation**:
  - Merged `tiled_highres_3dgs` (`e6bf81f`) into `main`.
  - Ported pure-PyTorch `moge3.py` (`microsoft/moge-3-vitl`, zero new deps) into `tools/gs_refine/gs_refine/moge3.py` (fixed Python 3.10 `zip(..., strict=True)` and removed redundant `utils3d` `type: ignore`), added `"utils3d.*"` to `tools/gs_refine/pyproject.toml` mypy overrides.
  - Added `moge_version: int = 3` and `moge_refine_steps: int = 3` to `RefineConfig`, updated `MogeGeometryModel` in `geom.py` to default to MoGe-3 (`MOGE3_MODEL_ID`) with `moge_version=2` fallback, added `--moge-version 3|2` and `--moge-refine-steps 0..3` CLI flags + `metrics.json` fields in `cli.py`, and updated `tests/test_geom.py`.
- **Live GPU Full-Frame E2E (`DSC_2443.jpg`, `3664×4576`, 16.8 MP, `--tiled --max-edge 4580 --tile-size 1280 --max-tilt 6.0 --views-per-round 8 --rounds 2 --warm-steps 1200 --round-steps 1600 --init-splats 1200000 --max-splats 2000000 --preview-edge 1920`)**:
  - `moge_version=3`, `moge_refine_steps=3`, `focal_px=13962.774`, `pad_px=1282`, `pivot_depth_m=93.5872`.
  - Stage timings & VRAM: `stage1_geometry=24.162s` (`3,367.42 MB`), `stage2_init=8.856s` (`291.94 MB`), `stage3_warm_fit=39.597s` (`3,517.09 MB`), `stage4_round1=429.815s` (`7,928.13 MB`), `stage4_round2=446.199s` (`8,378.09 MB`), `stage5_export=3.415s` (`1,752.37 MB`).
  - **Total**: **`952.193s`**, peak VRAM **`8,378.09 MB`**, **`1,995,745` splats**, `warm_psnr_db=30.675`, `source_psnr_db=30.555`, `source_ssim=0.8717`.
  - **Visual inspection (`fullframe_detail_crops.png`, `fullframe_source_half.png`, `preview/novel_003.png`, `preview/compare_003.png`)**: Zero tile seams across all `20` tiles (`5×4`); laser-straight left lamppost, upright blue `P` sign, upright solid bus and vehicles, straight street, clean parallax-matched tiled Difix. 1:1 native `512×512` crop MAEs vs. original `3664×4576`: `taxi_plate 3.78` (driver mask/glasses/starburst headlights), `lanterns 7.39` (Kyoto crests/truck vent slats), `mpv_plate 4.40` (legible `京都 530 ろ 3 62`), `street_sign 7.77` (legible `四条通 烏丸通〜 河原町通 迂回にご協力を`).
- **Quality Gates**:
  - `tools/gs_refine/`: `ruff format --check` (`28` files), `ruff check`, strict `mypy` (`28` source files), `pytest -q` — **`118 passed, 2 skipped`**.
  - Root: `pytest -q` — **`133 passed, 4 skipped`**.

## 2026-12-19 (`dc340de`..HEAD) — Web UI `Full Scene` Replacement via `gs-refine` & Tiled SAM 3D Object Detection
- **Implementation**:
  - `splat_studio/scene_objects/{segmenter.py, cli.py}` & `tools/gs_refine/gs_refine/{objects.py, cli.py}`: Added global + overlapping tiled `Mask2FormerSegmenter.predict_tiled` with edge-aware NMS (`merge_tiled_detections`), `--tiled`/`--tile-size`/`--tile-overlap` flags, default `--max-edge 2560` when tiled, forwarded `--tiled`/`--tile-size`/`--tile-overlap`/`--max-edge`/`--moge-version` from `run_auto_objects_extractor`, and auto-raised `--max-splats` to `2_000_000` for `--tiled --auto-objects`.
  - `splat_studio/layered/gs_refine_bridge.py`: Subprocess bridge invoking isolated `tools/gs_refine/.venv` (`VIRTUAL_ENV` stripped) with `fast`/`high`/`full` presets, `auto_max_tilt_deg`, streaming stderr progress callbacks, `pack_full_sh_ply_to_splat` (exact `diag(2*f/W, 2*f/H, 1)` NDC transform + direct sRGB 32-byte `.splat`), and retained lossless SH-3 `.ply`.
  - `splat_studio/layered/pipeline.py` & `splat_studio/server.py`: Replaced `Full Scene` (no subject detection) with `gs-refine` on CUDA (fallback to quick MoGe-3 on CPU or `SPLAT_FULL_BACKEND=legacy`), exposed `gs_refine_available`/`gs_refine_detail` in `GET /api/status`, and accepted `quality` + `auto_objects` on `POST /api/jobs` and `/reconstruct`.
  - `frontend/src/main.jsx`, `web/workflow.js`, `web/app.js` & rebuilt Vite bundle (`index-Ddr9qb2p.js`, `1.29s`): Added **Full Scene quality** (`Fast` / `High` / `Full` with tooltips), **Reconstruct objects (SAM 3D)** toggle, subtitle `MoGe-3 + Full-SH 3DGS + Tiled Difix`, and 8-stage `fullStages`.
  - Tests: Added `tests/test_gs_refine_bridge.py`, expanded `tests/test_scene_objects.py` & `tools/gs_refine/tests/test_objects.py`, and updated `tests/workflow.test.mjs`.
- **Live Verification**:
  - **Tiled Mask2Former (`DSC_2443.jpg`, `--tiled --max-edge 2560 --max-objects 12 --masks-only`)**: **`13.35s`**, cleanly detected `12` front-to-back vehicles (`40.7m`–`89.1m`, incl. distant left-lane cars `79.0m` & `89.1m`) with zero duplicates or clipped tile fragments (`preview_masks.png`).
  - **Live Web API E2E (`POST /api/jobs?mode=full&quality=fast`, `web/assets/example.webp`)**: Hit real CUDA `gs-refine` subprocess -> `phase=ready`, `backend=gs_refine`, `591,315` splats (`geometry=6.32s`, `warm_fit=4.37s`, `refine=25.98s`, `pack=1.211s`), exact `.splat` (`18,922,080` bytes = `591,315 * 32`), lossless `.ply` (`146,647,651` bytes).
  - **Live Browser UI (`http://127.0.0.1:8768/`)**: Zero console/network errors, `Fast` / `High` / `Full` buttons cleanly spaced side-by-side (`final_step_20.png`), `Reconstruct objects (SAM 3D)` enabled, and all 8 workflow steps displayed.
- **Quality Gates**:
  - Root: `ruff format --check` (`63` files), `ruff check`, strict `mypy` (`63` source files), `pytest -q` — **`141 passed, 4 skipped`**; JS `node --test` — **`25/25 passed`**.
  - `tools/gs_refine/`: `ruff format --check` (`28` files), `ruff check`, strict `mypy` (`28` source files), `pytest -q` — **`118 passed, 2 skipped`**.

## 2026-12-19 — SuperSplat-Parity WebGL2 Splat Viewer & `SPV1` Streaming Format
- **Implementation**:
  - `splat_studio/viewer_pack.py`: Added compact GPU-ready `SPV1` binary packer (`64`-byte header, `RGBA32F` metric positions/opacity, `RGBA32UI` FP16 log-scales/unbounded DC/smallest-3 `uint32` quaternions, optional per-band `uint8` SH1–3 textures with channel-major -> basis-major transpose, importance-weighted capping preserving contiguous `subject_splats` prefixes, and atomic writes).
  - `splat_studio/layered/{gs_refine_bridge.py, pipeline.py, subject360.py}` & `splat_studio/server.py`: Wired `SPV1` emission across all workflows (`ewa_filter=0.3` for `gs-refine`, `0.15` for MoGe-3 lifted scenes), raised default `SPLAT_VIEW_SPLATS` to `2500000`, added `GET /api/jobs/{id}/viewer` + `scene["viewer_url"]`, and updated `delete_scene_files` to clean up `.spv1` while keeping legacy `.splat` / `.ply` endpoints intact.
  - `web/sort_worker.js` & `web/viewer.js`: Unified texture-backed WebGL2 pipeline across all modes (`tilt`, `360`, `free`) with lazy SH degree `0..3` GLSL ES 3.00 compilation, smallest-3 quaternion decoding, EWA Jacobian tangent clamping (`±1.3 * halfFov`), Mip-Splatting EWA opacity compensation (`sqrt(detOrig / detBlur)`), tight per-splat `3.33σ` circular quads with `highp` fragment blending and frustum culling, unconditional IEEE-754 float32 log-depth counting sort + behind-camera near-plane culling in both `framed` and `free` modes, and zero-jump **`Framed` | `Free 3D`** navigation (preserving active framed zoom, unrestricted orbit, dolly, 3D pan, `WASD`, and export state save/restore).
  - `web/app.js`, `frontend/src/main.jsx` & rebuilt Vite bundle (`vite build` in `1.35s`, `viewer-B09r9t9q.js`, `index-DZgynyDj.js`): Added `SPV1` primary fetch with legacy `.splat` fallback, fidelity badge text (`Full SH-3 · Mip-AA`), and `#camera-mode-toggle` (`Framed` | `Free 3D`).
  - Tests & Docs: Added `tests/test_viewer_pack.py` and `tests/viewer_fidelity.test.mjs`; updated `tests/viewer_360.test.mjs`, `docs/kb/{tools.md, decisions.md, run-history.md}`, and `README.md`.
- **Quality Gates**:
  - Root Python: `ruff format --check` (`65` files), `ruff check`, strict `mypy` (`65` source files), `pytest -v` — **`149 passed, 4 skipped`**.
  - Frontend & Node: `vite build` (`1.35s`, copied to `web/ui/` + `web/index.html`); `node --test` (all 6 suites) — **`31/31 passed`**.

## 2026-12-19 — Import Exported Splats (`.ply`, `.splat`, `.spv1`)
- **Implementation**:
  - `splat_studio/viewer_pack.py`: Added `allow_negative_z` to `Spv1PackOptions` / `_valid_mask` and distance-safe importance capping, plus `import_ply_to_spv1` (supporting embedded Splat Studio `intrinsic`/`image_size`, inferred monocular telephoto framing, and arbitrary world-space negative-Z `Free 3D` framing), `inspect_splat_file`, and `inspect_spv1_file`.
  - `splat_studio/server.py`: Added streaming `POST /api/scenes/import` (`<= 1.5 GB`, `?filename=...`, `.ply`/`.splat`/`.spv1`) and exposed `max_import_bytes` on `GET /api/status`.
  - `web/viewer.js`, `web/app.js`, `frontend/src/{main.jsx, styles.css}` & rebuilt Vite bundle (`vite build` in `3.01s`, `app-CB1Jqib6.js`, `viewer-Bfv_P-TY.js`, `index-Bw4L0WKW.js`): Added **Import splat** button + drag-and-drop routing, `default_camera_mode` / `orbit_distance` initialization + pose-aware `reset()`, disabled `Photo` toggle when no source image exists, styled `.splat-thumb` icon, and server-side cleanup on remove.
  - Tests & Docs: Expanded `tests/test_viewer_pack.py` and `tests/viewer_fidelity.test.mjs`; updated `docs/kb/{tools.md, decisions.md, run-history.md}` and `README.md`.
- **Quality Gates**:
  - Root Python: `ruff format --check` (`65` files), `ruff check`, strict `mypy` (`65` source files), `pytest -v` — **`151 passed, 4 skipped`** (`150` passed in full run + `10/10` passed in `tests/test_viewer_pack.py` after fixing a Windows temp-file overwrite lock in the test fixture).
  - Frontend & Node: `vite build` (`3.01s`, synced to `web/ui/` + `web/index.html`); `node --test` (all 6 suites) — **`32/32 passed`**.

## 2026-12-19 — Fix GLSL `a0`/`d0` Redefinition in SH Vertex Shader (`web/viewer.js`)
- Scoped `buildShBlock` inside `{ ... }` and prefixed SH locals (`shDir`, `shX/Y/Z`, `shS0..2`, `shA0..3`, `shB0..3`, `shD0..3`, `shC0..14`) to eliminate WebGL2 redefinition errors against `main()`'s `float a0` / `float d0` covariance variables on SH-1/2/3 `.ply` imports. Added a shader declaration regression test across SH degrees `0..3` in `tests/viewer_fidelity.test.mjs`.

## 2026-12-19 (`c1a4fd2`..`5048649`, branch `flexicubes_uv_png`) — Full-Quality UV-Mapped Lossless PNG Texture Baking for FlexiCubes 3D Meshes
- **Implementation**:
  - Added prebuilt Windows `cp312` wheels `xatlas==0.0.11`, `fast-simplification==0.2.0`, and explicit `trimesh>=4.4,<6` to root `pyproject.toml` (zero C++/CUDA compiler required; `tools/gs_refine/` remains isolated in Python 3.10).
  - Ported `SLatMeshDecoder` (`splat_studio/layered/sam3d_mesh.py`, extended `Mesh3D` with `uvs`, `vertex_normals`, `albedo_png`), `include_mesh`/`decode_meshes`/`stage3_mesh` (`sam3d.py`), `apply_aniso_se3_points`/`compute_silhouette_alignment_pose` (`subject360_adapt.py`), `serve.py`, `--hybrid-dir` bundle export (`tools/gs_refine/`), and Spark + Three.js Hybrid Viewer (`frontend/hybrid.html`, `frontend/src/hybrid.js`) onto `main` (`c1a4fd2`).
  - Added pure-PyTorch multi-view 3DGS forward renderer (`splat_studio/scene_objects/gs_render.py`, 16 surrounding cameras at `384px`, de-premultiplied linear RGB), GPU UV PNG baker (`mesh_bake.py`: exact UV G-buffer + camera Z-buffer, `abs(cos_t)` shading check removing double-wall speckle dropouts, native full-resolution photo projection, linear exposure match, EDT gutter/hole dilation), and `mesh_export.py` (`simplify`-before-`fill_holes`, Taubin smoothing, outward-winding guard, 18-view `cull_interior_faces`, `xatlas` `2048×2048` unwrap, `KHR_materials_unlit` GLB + standalone `*_albedo.png`).
  - Upgraded `hybrid.html`/`hybrid.js` with an instant **Unlit (Photo) | Lit (PBR)** shading toggle, max anisotropic filtering on PNG textures, and unified Brightness slider; rebuilt Vite multi-entry bundle (`8.58s`, copied to `web/`).
  - Tests: Added `tests/test_mesh_uv_bake.py` (incl. `cull_interior_faces`, top/bottom UV row orientation, `KHR_materials_unlit`, embedded PNG byte parity), ported `tests/test_sam3d_mesh.py`, and extended `tools/gs_refine/tests/test_hybrid.py` (verifying `_scale_glb_positions_lossless` preserves embedded PNG bytes, `TEXCOORD_0`, `NORMAL`, and `KHR_materials_unlit`).
- **Live GPU Verification (`DSC_2443.jpg`, `3664×4580` native projection)**:
  - **Gate 0 v1 → v2 (`uv_gate0` → `uv_gate0_v2`, 4 vehicles)**: v1 exposed double-walled FlexiCubes interior faces (`dot(fn, fc-ctr)<0 = 0.472`, `34.4%` frontmost faces reversed with `78.9%` black `<12`). Adding `cull_interior_faces`, `abs(cos_t)`, and EDT hole dilation eliminated front hood/door speckles and yielded crisp `42k–49k`-face `4.1–4.6 MB` GLBs with legible license plates (`29-64`, `ろ 3 62`), spoked wheels, glowing headlights, and orange taxi roof lantern (`gate0_all4_uv_views.png`).
  - **Full Hybrid E2E (`dsc2443_hybrid_png`, `--tiled --max-edge 2560 --auto-objects --max-objects 8 --mesh-tex-size 2048 --max-mesh-faces 50000`)**: `1,999,436` fused splats (`1,519,924` car-free street splats + `480,000` object splats), `source_psnr_db=30.532`, `source_ssim=0.91839`, peak VRAM **`6,540.6 MB`**, total **`1,305.36s`** (`stage0_objects=883.16s`, `stage1_geometry=18.72s`, `stage2_init=2.80s`, `stage3_warm_fit=18.12s`, `stage4_round1=213.65s`, `stage4_round2=162.11s`, `stage5_export=3.37s`). All 8 vehicles exported at `39.3k–50.0k` faces with lossless `2048×2048` PNGs (`hero_uv_glbs.png` — bus `obj_05_bus` upgraded from shredded vertex-color wireframe cracks to a solid, smooth bus).
  - **Live Browser Hybrid Viewer (`http://127.0.0.1:8769/hybrid.html?scene=/scene/scene.json`)**: `132–144 FPS` (`~2×` faster than `72 FPS` prototype), `0` console errors, `12/12` HTTP `200` requests across `Hybrid (Unlit)`, `Hybrid (Lit)`, `Meshes Only`, `Street Splats`, and close-up zoom (`final_step_12.png`). Notable follow-ups observed: `binary_fill_holes` on Mask2Former masks would remove small dark driver-head cutouts on `obj_02_car`/`obj_06_car`, and deeper zoom reveals faint street-splat ghosting behind vehicles.
- **Quality Gates**:
  - Root: `ruff format --check` (`70` files), `ruff check`, strict `mypy` (`70` source files), `pytest -q` — **`153 passed, 4 skipped`**.
  - `tools/gs_refine/`: `ruff format --check` (`29` files), `ruff check`, strict `mypy` (`29` source files), `pytest -q` — **`122 passed, 2 skipped`**.
  - JS: `node --test` — **`25/25 passed`**; Vite multi-entry build OK (`8.58s`).

## 2026-12-19 (`5048649`..`dcabcce`, branch `flexicubes_uv_png`) — Watertight FlexiCubes, Mask/Sliver/Bus Fixes, Fallback Splats & Inline Hybrid 3D Web UI
- **Implementation**:
  - **Watertight meshes (`splat_studio/layered/sam3d_mesh.py`, `splat_studio/scene_objects/mesh_export.py`)**: Clamped sparse narrow-band boundary corners (`counts < 8`) to `sdf_avg.clamp(min=1e-3)` in `_scatter_corner_attributes`; replaced per-face `cull_interior_faces` with component-level `cull_interior_components` (keeps largest shell and components with `>= 2%` visible exterior faces).
  - **Mask holes, interior drivers, partial slivers, left-lane coverage & presets (`segmenter.py`, `cli.py`)**: Added `STREET_OBJECT_CLASSES`, `CLASS_PRESETS` (`vehicles|street|all`), `--class-preset`, `--max-occlusion-ratio 0.35`, `--keep-partial-objects`, `--no-class-length-priors`, default `--max-objects 12` when `--tiled`, `scipy.ndimage.binary_fill_holes` + `5×5` close, exterior `person` occluder pass skipping interior drivers (`>= 65%` enclosed inside a vehicle mask), straddling bottom/side partial-sliver rejection (marking skipped masks as `claimed` to prevent cascading slivers behind them), and occlusion checks prior to truncation.
  - **Front-anchored class aspect-ratio prior (`mesh_export.py`)**: Added `CLASS_ASPECT_PRIORS` (`bus (3.2, 3.9, 5.5, 10.8)`, `truck (2.3, 2.8, 3.2, 7.5)`, `car (1.9, 2.3, 2.2, 5.0)`), `LongitudinalStretch`, `compute_front_anchored_stretch`, `apply_stretch_to_mesh`, and `apply_stretch_to_gaussians`.
  - **Per-object fallback splats & Hybrid Viewer (`tools/gs_refine/gs_refine/{config,objects,cli}.py`, `frontend/hybrid.html`, `frontend/src/hybrid.js`)**: Tracked `obj_owner` across optimization, exported `objects/<id>_splat.ply` alongside `.glb`s (`bundle_idx`-matched), added `?embed=1` collapsible HUD, 3-state **`Mesh | Splat | Off`** toggle lazy-loading `_splat.ply`, and live front-anchored **Length** slider (`0.5×–2.5×`).
  - **Inline Hybrid 3D Web UI (`gs_refine_bridge.py`, `pipeline.py`, `server.py`, `frontend/src/main.jsx`, `web/app.js`)**: Added `export_meshes` & `object_preset` query params, safe static route `GET /api/jobs/{id}/hybrid/{rel_path:path}`, `scene["hybrid_url"]`, `<stem>_hybrid/` cleanup, **Export 3D meshes (UV PNG)** + **Objects scope** (`Vehicles | Street | All`) controls, shortened `Focus | 360° | Full Scene` buttons, and inline **`Hybrid 3D`** iframe tab + **Open Fullscreen** link; rebuilt Vite bundle (`4.96s`) into `web/`.
- **Live GPU & Browser Verification (`DSC_2443.jpg`, `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - **Street preset masks (`dsc2443_street_masks`, `--masks-only --tiled --class-preset street --max-objects 20`)**: `77.12s`, `20` objects (`11 car`, `6 person`, `1 traffic light`, `1 bus`, `1 truck`), `TOTAL_MASK_HOLE_PX: 0`.
  - **v4 vehicles masks gate (`dsc2443_v4_masks`, `--masks-only --tiled --class-preset vehicles --max-objects 12`)**: `50.49s`, `12` clean vehicles (zero partial slivers, `TOTAL_MASK_HOLE_PX: 0`, including `4` left-lane rear-facing cars `79.0m–115.2m`).
  - **Full Hybrid v4 E2E (`dsc2443_hybrid_v4`)**: `1,999,255` fused splats (`720,000` object splats), `warm_psnr_db=30.02`, `source_psnr_db=30.477`, `source_ssim=0.91779`, peak VRAM **`6,668.29 MB`**, total **`1,435.558s`** (`stage0_objects=921.81s`, `stage1_geometry=20.84s`, `stage2_init=4.54s`, `stage3_warm_fit=21.69s`, `stage4_round1=226.89s`, `stage4_round2=226.98s`, `stage5_export=3.33s`).
  - **GLB topology & dimensions (`v2 -> v4`)**: Boundary edges dropped from `4238 / 2444` (`v2`) to **`0` on `10/12` vehicles** (`0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0`); connected components dropped from `457 / 888` to **`1–7` solid shells**; `TOTAL_MASK_HOLE_PX: 0` (fixed `obj_07_truck` `2208 px` interior driver hole); Kyoto bus `obj_04_bus` automatically stretched to **`3.36W × 2.56H × 8.66L m`** (vs. `5.11L m` in `v2`); `12/12` fallback `objects/<id>_splat.ply` exported (`59,506–60,000` splats each).
  - **Browser Hybrid v4 (`http://127.0.0.1:8770/hybrid.html?scene=/scene/scene.json`)**: `71–81 FPS`, `0` console/page errors, `0` failed requests (`GET /scene/objects/obj_01_car_splat.ply 200 OK`); confirmed watertight `obj_00_car`, clean right-lane cars & `obj_07_truck` cab, `4` solid left-lane cars, full-length `obj_04_bus` at default `1.00×`, and clean `Mesh -> Splat -> Off -> Mesh` toggle.
  - **Browser Main Web UI (`http://127.0.0.1:8771/` at `1280×800`)**: `0` console/page errors, `7/7` HTTP `200`, non-overlapping `Focus | 360° | Full Scene`, `Export 3D meshes (UV PNG)`, and `Objects scope: Vehicles | Street | All`.
- **Quality Gates**:
  - Root: `ruff format --check` (`70` files), `ruff check`, strict `mypy` (`70` source files), `pytest -q` — **`158 passed, 4 skipped`** (`28.06s`).
  - `tools/gs_refine/`: `ruff format --check` (`29` files), `ruff check`, strict `mypy` (`29` source files), `pytest -q` — **`122 passed, 2 skipped`** (`19.59s`).
  - JS: `node --test` — **`25/25 passed`** (`821ms`).

## 2026-12-19 (`b06eb85`..HEAD) — Documentation Overhaul, Policy Expansion & Feature Guides
- **Policy & Hook (`AGENTS.md`, `.agents/scripts/check_docs_sync.py`, `tests/test_docs_sync_hook.py`)**:
  - Expanded `AGENTS.md` Documentation Sync Policy to require updating `README.md` for main/user-facing features and documenting all added model/library licenses (incl. non-commercial/gated/bundled prior terms) in `README.md` and `THIRD_PARTY_NOTICES.md`, plus maintaining per-feature "how it works" guides in `docs/kb/features/*.md`.
  - Added `THIRD_PARTY_NOTICES.md` to `DOC_FILES` in `check_docs_sync.py`, updated deny/continue reminders, and expanded `tests/test_docs_sync_hook.py`.
- **`README.md` & `THIRD_PARTY_NOTICES.md`**:
  - Refreshed Overview, Features, Quick Start, env vars, Project Layout, CLI comments, and test commands to match `b06eb85` (`Focus | 360° | Full Scene`, `gs-refine` Full Scene bridge, tiled Mask2Former, watertight FlexiCubes UV PNG baking, inline Hybrid 3D viewer, `SPV1` viewer, splat import).
  - Updated license tables & notices to cover all active models/libraries, correcting **Mask2Former** from `Apache-2.0` to `CC BY-NC 4.0 (Model Zoo weights, non-commercial); MIT (code)`, adding **MoGe-3**, **LHM++** (explicitly noting separate non-commercial licenses for bundled **Multi-HMR** and **SMPL-X**), **SAM 3D Body (MHR)**, **SAM 3D Objects**, and MIT libraries (**Spark**, **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**), plus BibTeX citations for MoGe-3, LHM++, Multi-HMR, SAM 3D Body, SAM 3D Objects, and Mask2Former.
- **Knowledge Base (`docs/kb/`)**:
  - Added 6 per-feature guides under `docs/kb/features/`: `subject-focus.md`, `subject-360.md`, `full-scene-and-gs-refine.md`, `multi-object-and-hybrid-meshes.md`, `viewer-import-and-video.md`, and `desktop-app.md`.
  - Refreshed `docs/kb/{README.md, tools.md, decisions.md, run-history.md}` against `b06eb85` (fixing stale MoGe-2 references in `tools.md`, indexing `docs/kb/features/`, listing missing test files, and adding cross-references in `decisions.md`).
