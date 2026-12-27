# Run History

Verified against: `0909542` + two-beat unified hurricane spiral close (`point_cloud_globe_animation`)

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

## 2026-12-19 — Multi-Object SAM 3D Scene Recreation (`splat_studio.scene_objects` + `gs-refine --auto-objects` / `--objects-dir`)
- **Implementation**:
  - `splat_studio/layered/sam3d.py`: Added `Sam3DObjectRequest` and stage-batched `Sam3DObjectsModel.predict_batch` (loads each of the 3 checkpoint stages once across all `K` objects).
  - `splat_studio/scene_objects/align.py`: Added occlusion-aware `occluder_mask` support to `align_gaussians_to_silhouette` and `densify_and_retexture_front_gaussians`, plus `subsample_gaussians_by_importance`. *(Later decoupled from removed 360° modules.)*
  - `splat_studio/scene_objects/` (`__init__.py`, `segmenter.py`, `bundle.py`, `cli.py`, `__main__.py`): Mask2Former (`facebook/mask2former-swin-large-coco-instance`) vehicle instance segmentation, custom PNG mask loader, front-to-back depth ordering & overlap resolution, per-object `occluder_mask` unions, versioned Objects Bundle (`schema_version = 1`: `manifest.json`, `masks/*.png`, `objects/*.pt`, `preview_masks.png`).
  - `tools/gs_refine/` (`config.py`, `objects.py`, `geom.py`, `init.py`, `optimize.py`, `cli.py`, `pyproject.toml`): Added `--auto-objects` (spawns root Python 3.12 extractor with `VIRTUAL_ENV` stripped), `--objects-dir`, `--max-objects 8`, `--object-classes car,bus,truck,motorcycle,bicycle`, `--objects-compose-after`, auto-raised default `--max-splats 1_000_000`, `prepare_objects_bg_geometry` (LaMa car-free `bg_init_rgb` + original inner `rgb` supervision), `linear_to_srgb -> rgb_to_sh0`, MoGe-2 road depth scale re-anchoring, Stage 3 depth-anchor masking & held-aside `back_params`, Stage 4 `protected_mask` pruning bypass + `0.15x` geometry grad damping, and `explicit_package_bases = true` in `pyproject.toml`.
- **Full Quality Gates**:
  - Root: `ruff format --check` (`50` files), `ruff check`, strict `mypy` (`50` source files), `pytest -q` — **`122 passed, 3 skipped`** (`27.63s`).
  - `tools/gs_refine/`: `ruff format --check` (`25` files), `ruff check`, strict `mypy gs_refine tests` (`25` source files), `pytest -v` — **`109 passed, 2 skipped`** (`14.79s`).
- **Live GPU E2E (`DSC_2443.jpg`, `3664×4580`, Nikon Z50 II `103 mm` eq., `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - **Stage 0 (`--auto-objects --max-objects 8`)**: Cleanly segmented & reconstructed 8 hero vehicles in front-to-back order (`obj_00_car 40.3m`, `obj_01_car 48.2m`, `obj_02_car 55.9m`, `obj_03_car 58.8m`, `obj_04_car 61.3m`, `obj_05_bus 65.5m`, `obj_06_car 70.6m`, `obj_07_truck 75.7m`; `480,000` object splats, `243.62s` cold incl. initial Mask2Former download). Metric object extents matched real vehicles (`2.2–2.5 m` wide, `3.5–5.4 m` long, `2.1–2.7 m` tall).
  - **Run 1 (`--max-tilt 25.0`, cold)**: `999,980` splats (`480,000` obj + `129,106` seeded), `source_psnr_db=35.922`, `source_ssim=0.98552`, `peak_vram_mb=5304.01`, `total_elapsed_s=414.088s`. (`25°` exceeded the `14.9°` telephoto FOV, swinging novel views outside the frustum.)
  - **Run 2 (`--objects-dir`, `--max-tilt 6.0`, warm bundle reuse)**: `999,968` splats (`480,000` obj + `129,060` seeded), `warm_psnr_db=32.126`, `source_psnr_db=35.87`, `source_ssim=0.98442`, `peak_vram_mb=5310.59`, `total_elapsed_s=125.33s` (`stage1_geometry=6.80s`, `stage2_init=0.84s`, `stage3_warm_fit=11.70s`, `stage4_round1=59.67s`, `stage4_round2=44.52s`, `stage5_export=1.69s`). Sharp source-view alignment with zero double shells or gamma darkening, solid 3D vehicle parallax at `±6°` (`novel_005.png`, `compare_005.png`). Observed artifacts: bottom-left frame-cropped taxi (`obj_00_car`) shows a flat-cut bottom edge; Stage 4 hole seeding still adds mild speckling along occluded street edges.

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
  - `splat_studio/layered/{gs_refine_bridge.py, pipeline.py}` & `splat_studio/server.py`: Wired `SPV1` emission across all workflows (`ewa_filter=0.3` for `gs-refine`, `0.15` for MoGe-3 lifted scenes), raised default `SPLAT_VIEW_SPLATS` to `2500000`, added `GET /api/jobs/{id}/viewer` + `scene["viewer_url"]`, and updated `delete_scene_files` to clean up `.spv1` while keeping legacy `.splat` / `.ply` endpoints intact.
  - `web/sort_worker.js` & `web/viewer.js`: Unified texture-backed WebGL2 pipeline across all modes (`tilt`, `free`) with lazy SH degree `0..3` GLSL ES 3.00 compilation, smallest-3 quaternion decoding, EWA Jacobian tangent clamping (`±1.3 * halfFov`), Mip-Splatting EWA opacity compensation (`sqrt(detOrig / detBlur)`), tight per-splat `3.33σ` circular quads with `highp` fragment blending and frustum culling, unconditional IEEE-754 float32 log-depth counting sort + behind-camera near-plane culling in both `framed` and `free` modes, and zero-jump **`Framed` | `Free 3D`** navigation (preserving active framed zoom, unrestricted orbit, dolly, 3D pan, `WASD`, and export state save/restore).
  - `web/app.js`, `frontend/src/main.jsx` & rebuilt Vite bundle (`vite build` in `1.35s`, `viewer-B09r9t9q.js`, `index-DZgynyDj.js`): Added `SPV1` primary fetch with legacy `.splat` fallback, fidelity badge text (`Full SH-3 · Mip-AA`), and `#camera-mode-toggle` (`Framed` | `Free 3D`).
  - Tests & Docs: Added `tests/test_viewer_pack.py` and `tests/viewer_fidelity.test.mjs`; updated `docs/kb/{tools.md, decisions.md, run-history.md}` and `README.md`.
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
  - Ported `SLatMeshDecoder` (`splat_studio/layered/sam3d_mesh.py`, extended `Mesh3D` with `uvs`, `vertex_normals`, `albedo_png`), `include_mesh`/`decode_meshes`/`stage3_mesh` (`sam3d.py`), `apply_aniso_se3_points`/`compute_silhouette_alignment_pose` (now in `splat_studio/scene_objects/align.py`), `serve.py`, `--hybrid-dir` bundle export (`tools/gs_refine/`), and Spark + Three.js Hybrid Viewer (`frontend/hybrid.html`, `frontend/src/hybrid.js`) onto `main` (`c1a4fd2`).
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
  - **Inline Hybrid 3D Web UI (`gs_refine_bridge.py`, `pipeline.py`, `server.py`, `frontend/src/main.jsx`, `web/app.js`)**: Added `export_meshes` & `object_preset` query params, safe static route `GET /api/jobs/{id}/hybrid/{rel_path:path}`, `scene["hybrid_url"]`, `<stem>_hybrid/` cleanup, **Export 3D meshes (UV PNG)** + **Objects scope** (`Vehicles | Street | All`) controls, shortened `Focus | Full Scene` buttons, and inline **`Hybrid 3D`** iframe tab + **Open Fullscreen** link; rebuilt Vite bundle (`4.96s`) into `web/`.
- **Live GPU & Browser Verification (`DSC_2443.jpg`, `NVIDIA GeForce RTX 4090 Laptop GPU`)**:
  - **Street preset masks (`dsc2443_street_masks`, `--masks-only --tiled --class-preset street --max-objects 20`)**: `77.12s`, `20` objects (`11 car`, `6 person`, `1 traffic light`, `1 bus`, `1 truck`), `TOTAL_MASK_HOLE_PX: 0`.
  - **v4 vehicles masks gate (`dsc2443_v4_masks`, `--masks-only --tiled --class-preset vehicles --max-objects 12`)**: `50.49s`, `12` clean vehicles (zero partial slivers, `TOTAL_MASK_HOLE_PX: 0`, including `4` left-lane rear-facing cars `79.0m–115.2m`).
  - **Full Hybrid v4 E2E (`dsc2443_hybrid_v4`)**: `1,999,255` fused splats (`720,000` object splats), `warm_psnr_db=30.02`, `source_psnr_db=30.477`, `source_ssim=0.91779`, peak VRAM **`6,668.29 MB`**, total **`1,435.558s`** (`stage0_objects=921.81s`, `stage1_geometry=20.84s`, `stage2_init=4.54s`, `stage3_warm_fit=21.69s`, `stage4_round1=226.89s`, `stage4_round2=226.98s`, `stage5_export=3.33s`).
  - **GLB topology & dimensions (`v2 -> v4`)**: Boundary edges dropped from `4238 / 2444` (`v2`) to **`0` on `10/12` vehicles** (`0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0`); connected components dropped from `457 / 888` to **`1–7` solid shells**; `TOTAL_MASK_HOLE_PX: 0` (fixed `obj_07_truck` `2208 px` interior driver hole); Kyoto bus `obj_04_bus` automatically stretched to **`3.36W × 2.56H × 8.66L m`** (vs. `5.11L m` in `v2`); `12/12` fallback `objects/<id>_splat.ply` exported (`59,506–60,000` splats each).
  - **Browser Hybrid v4 (`http://127.0.0.1:8770/hybrid.html?scene=/scene/scene.json`)**: `71–81 FPS`, `0` console/page errors, `0` failed requests (`GET /scene/objects/obj_01_car_splat.ply 200 OK`); confirmed watertight `obj_00_car`, clean right-lane cars & `obj_07_truck` cab, `4` solid left-lane cars, full-length `obj_04_bus` at default `1.00×`, and clean `Mesh -> Splat -> Off -> Mesh` toggle.
  - **Browser Main Web UI (`http://127.0.0.1:8771/` at `1280×800`)**: `0` console/page errors, `7/7` HTTP `200`, non-overlapping `Focus | Full Scene`, `Export 3D meshes (UV PNG)`, and `Objects scope: Vehicles | Street | All`.
- **Quality Gates**:
  - Root: `ruff format --check` (`70` files), `ruff check`, strict `mypy` (`70` source files), `pytest -q` — **`158 passed, 4 skipped`** (`28.06s`).
  - `tools/gs_refine/`: `ruff format --check` (`29` files), `ruff check`, strict `mypy` (`29` source files), `pytest -q` — **`122 passed, 2 skipped`** (`19.59s`).
  - JS: `node --test` — **`25/25 passed`** (`821ms`).

## 2026-12-19 (`b06eb85`..HEAD) — Documentation Overhaul, Policy Expansion & Feature Guides
- **Policy & Hook (`AGENTS.md`, `.agents/scripts/check_docs_sync.py`, `tests/test_docs_sync_hook.py`)**:
  - Expanded `AGENTS.md` Documentation Sync Policy to require updating `README.md` for main/user-facing features and documenting all added model/library licenses (incl. non-commercial/gated/bundled prior terms) in `README.md` and `THIRD_PARTY_NOTICES.md`, plus maintaining per-feature "how it works" guides in `docs/kb/features/*.md`.
  - Added `THIRD_PARTY_NOTICES.md` to `DOC_FILES` in `check_docs_sync.py`, updated deny/continue reminders, and expanded `tests/test_docs_sync_hook.py`.
- **`README.md` & `THIRD_PARTY_NOTICES.md`**:
  - Refreshed Overview, Features, Quick Start, env vars, Project Layout, CLI comments, and test commands to match `b06eb85` (`gs-refine` Full Scene bridge, tiled Mask2Former, watertight FlexiCubes UV PNG baking, inline Hybrid 3D viewer, `SPV1` viewer, splat import).
  - Updated license tables & notices to cover all active models/libraries, correcting **Mask2Former** from `Apache-2.0` to `CC BY-NC 4.0 (Model Zoo weights, non-commercial); MIT (code)`, adding **MoGe-3**, **SAM 3D Objects**, and MIT libraries (**Spark**, **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**), plus BibTeX citations.
- **Knowledge Base (`docs/kb/`)**:
  - Added per-feature guides under `docs/kb/features/`: `subject-focus.md`, `full-scene-and-gs-refine.md`, `multi-object-and-hybrid-meshes.md`, `viewer-import-and-video.md`, and `desktop-app.md`.
  - Refreshed `docs/kb/{README.md, tools.md, decisions.md, run-history.md}` against `b06eb85` (fixing stale MoGe-2 references in `tools.md`, indexing `docs/kb/features/`, listing missing test files, and adding cross-references in `decisions.md`).

## 2026-12-19 — Removal of Subject 360° Mode & Exclusive Models from `main`
- **Decoupled Shared Helpers**:
  - Inlined `_compute_cov_inverse` into `splat_studio/scene_objects/gs_render.py`.
  - Extracted only the SAM 3D pose conversion, occlusion-aware silhouette alignment, front retexturing, and importance subsampling helpers used by Full Scene multi-object extraction into `splat_studio/scene_objects/align.py`.
  - Preserved `sam3d.py`, `sam3d_models.py`, `sam3d_sparse.py`, `sam3d_mesh.py`, and `GET /api/status` `sam3d_available`/`sam3d_detail` strictly for Full Scene `--auto-objects` and mesh export.
- **Removed 360°-Only Code, UI, Tests & Docs**:
  - Deleted 14 Python modules in `splat_studio/layered/` (`lhmpp*.py`, `sam3d_body*.py`, `person360_fuse.py`, `subject360*.py`) and 10 test files in `tests/` plus `tests/viewer_360.test.mjs` (migrating the 3 general sorting/worker tests into `tests/viewer_fidelity.test.mjs` and the 2 `transform_sam3d_to_opencv` tests into `tests/test_scene_objects.py`).
  - Removed `mode="subject360"`, `?layer=subject`, `resolve_subject360_engine`, `resolve_ply_layer`, `lhmpp_*`/`sam3d_body_*` status fields, `pack_subject360_scene`, 360° UI toggles/engine selectors/layer toggle, 360° viewer orbit/auto-fade/layer-slicing paths, and the 6-second turntable video export branch.
  - Deleted `docs/kb/features/subject-360.md` and the 2026-12-18 spec/plan; updated `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/{README.md, tools.md, decisions.md, run-history.md, features/subject-focus.md, features/viewer-import-and-video.md}`.
- **Quality Gates**:
  - Root: `ruff format --check` (`49` files), `ruff check`, strict `mypy` (`49` source files) — passed (`0` issues).
  - Root `pytest`: **`128 passed, 1 skipped`** (`test_layered_e2e.py`, `16.68s`).
  - JS `node --test`: **`27/27 passed`** (`112.03ms`).
  - Frontend `vite build`: built cleanly (`5.63s`, copied to `web/`).
  - `tools/gs_refine/` `pytest`: **`122 passed, 2 skipped`** (`31.53s`).

## 2026-12-20 — Fix HTTP 404 on Hybrid Scene Access (Sliding TTL & Reconstruct Forwarding)
- **Root Cause**: `hybrid_asset()` called `prune(state)` before looking up `job`, and `TTL` was hardcoded to `3600`s without refreshing on access, so opening **Hybrid 3D** more than 1 hour after job completion deleted `<id>_hybrid/` and returned `404`. Additionally, `POST /api/jobs/{id}/reconstruct` and `web/app.js` did not forward `export_meshes` / `object_preset` when switching from Focus mask preview to Full Scene.
- **Fixes**:
  - `splat_studio/server.py`: Added `SPLAT_JOB_TTL` env var (default `86400`s, validated positive), `_touch_finished_job()` called before `prune(state)` in `hybrid_asset()` / `ply_job()` and on access in `scene_file()` / `viewer_file()`, and added `export_meshes` / `object_preset` parsing and pre-mutation validation (alongside `resolve_full_quality`) in `reconstruct_endpoint()`.
  - `web/app.js`: Forwarded `export_meshes` and `object_preset` in `reconstructEntry()` for `targetMode === "full"`.
  - `frontend/src/hybrid.js`: Added an actionable 404 expiration/restart hint in `loadScene()`; rebuilt Vite bundle into `web/`.
  - `tests/test_gs_refine_bridge.py`: Added `test_hybrid_asset_refreshes_ttl_and_does_not_prune_requested_job` and `test_reconstruct_full_forwards_export_meshes_and_preset`.
- **Quality Gates**:
  - Root: `ruff format --check` (`49` files), `ruff check`, strict `mypy` (`49` source files) — passed (`0` issues).
  - Root `pytest -q`: **`130 passed, 1 skipped`** (`19.66s`).
  - JS `node --test`: **`27/27 passed`** (`130.97ms`).
  - Frontend `vite build`: succeeded (`11.25s`, copied to `web/`).

## 2026-12-20 — Automatic Post-Generation Asset Autosave (`autosave/`)
- **Implementation**:
  - `.gitignore`: Added `/autosave/`.
  - `splat_studio/autosave.py`: Added `AutosaveRequest`, `resolve_autosave_dir()`, `sanitize_filename_stem()`, `build_autosave_folder_name()`, and `autosave_generation_assets()` saving `source.<ext>`, `mask.png`, `scene.splat`, `scene.spv1`, `scene.ply` (exporting from `.pt` via `export_retained_ply` when needed), `hybrid/` bundle tree, and atomic `metadata.json` into `<autosave_root>/<sanitized_stem>-<8-hex>/`. Controlled via `SPLAT_AUTOSAVE` and `SPLAT_AUTOSAVE_DIR`.
  - `splat_studio/server.py`: Added optional `filename: str | None = None` query parameter to `POST /api/jobs` and `_maybe_autosave()` invoked in executor before `finally:` unlinks temporary uploads for both `process_full_job` and `reconstruct_job` (setting `scene["autosave_dir"]`; skipping `POST /api/scenes/import`).
  - `web/app.js`: Appended `&filename=${encodeURIComponent(entry.name)}` to `POST /api/jobs` in `run(entry)`.
  - `tests/conftest.py` & `tests/test_autosave.py`: Isolated all pytest runs to `tmp_path / "autosave"` and added unit + API integration coverage for sanitization, env controls, Full Scene + hybrid autosave, Subject Focus mask + `.pt`→`.ply` autosave, disable flag, and import exclusion.
- **Quality Gates**:
  - Root: `ruff format --check` (`52` files), `ruff check`, strict `mypy` (`52` source files) — passed (`0` issues).
  - Root `pytest -q`: **`136 passed, 1 skipped`** (`13.52s`).
  - JS `node --test`: **`27/27 passed`** (`99.88ms`).

## 2026-12-20 — Full Scene Loading from Autosave Structure
- **Implementation**:
  - `splat_studio/autosave.py`: Saved `workflow` timings in `metadata.json` and added `AutosavePaths`, `validate_autosave_folder_name()`, `resolve_autosave_folder()`, `find_autosave_source()`, `source_media_type()`, `autosave_spv1_cache_path()`, `autosave_paths_from_folder()`, `autosave_paths_from_job()`, `normalize_autosave_relpath()`, `map_import_relpath_to_job_path()`, `read_autosave_metadata()`, `list_autosaves()`, and `build_loaded_scene_descriptor()` (with cached `.ply`→`.spv1` fallback).
  - `splat_studio/server.py`: Added `GET /api/autosaves`, `POST /api/autosaves/import`, `GET /api/autosaves/{folder}` + `/source`, `/mask`, `/viewer`, `/scene`, `/scene.ply`, `/hybrid/{rel_path:path}`, and `GET /api/jobs/{identifier}/source`; extracted shared `_serve_hybrid_file()`; extended `delete_scene_files()` to remove `.metadata.json` and `.source.*`.
  - `frontend/src/main.jsx`, `frontend/src/styles.css`, `web/app.js`: Added **Load autosave folder** (`webkitdirectory` picker), **Saved scenes** sidebar list with refresh, `/?autosave=<folder>` deep linking, auto-refresh after generation, and safe handling of loaded autosave entries (source photo tab, 3D scene, Hybrid 3D tab, downloads, and removal without deleting saved files). Rebuilt Vite bundle into `web/`.
  - `tests/test_autosave.py`: Added coverage for listing, full load with hybrid bundle & traversal guards, layered mask serving & `.ply`-only cached `.spv1` conversion, external folder import & cleanup on delete, and disabled state.
- **Quality Gates**:
  - Root: `ruff format --check` (`52` files), `ruff check`, strict `mypy` (`52` source files) — passed (`0` issues).
  - Root `pytest -q`: **`140 passed, 1 skipped`** (`20.02s`).
  - JS `node --test`: **`27/27 passed`** (`107.92ms`).
  - Frontend `vite build`: succeeded (`4.09s`, copied to `web/`).

## 2026-12-20 — Unified Optical Darkroom Web UI & Native Hybrid 3D Review
- **Worktree Sync**: Fast-forwarded onto `main` (`ed12eee`) so autosave endpoints, **Load autosave folder** (`webkitdirectory`), **Saved scenes** list, and `/?autosave=<folder>` deep linking are preserved.
- **Unified Studio & Native Hybrid 3D Engine (`frontend/src/`)**:
  - Replaced the boxed 3-column dashboard, imperative `web/app.js` controller, and separate iframe viewer (`frontend/hybrid.html`, `frontend/src/hybrid.js`) with a full-bleed (`100dvh`) **Optical Darkroom** SPA (`App.jsx`, `useStudioStore.js`, `lib/api.js`, `lib/theme.js`, `TopBar`, `LeftDock`, `ViewportStage`, `RightInspector`, `AxisGizmo`, `TelemetryBar`, `ShortcutsDialog`).
  - Added Radix UI primitives (`switch`, `slider`, `tooltip`, `popover`, `dialog`), live 4-swatch accent switcher (`Cine Amber`, `Electric Cyan`, `Rangefinder Mint`, `Signal Vermilion` synced to CSS tokens and Three.js bounding-box wireframes), Dark/Light toggle, Zen mode (`Z`), keyboard shortcuts (`?`), **Original Photo Compare Overlay** (`0–100%`, `C`), and collapsible docks/telemetry bar.
  - Added `frontend/src/engines/hybridEngine.js` + `hybridHelpers.js` embedding **Spark + Three.js** natively with `ResizeObserver`, `rAF` pause/resume across tabs, raycast 3D click-to-select & hover wireframes, floating 3D object tag, smooth fly-to (`F`), Axis Gizmo presets, Scene Outliner search/class filters/batch actions, per-object `Mesh | Splat | Off` lazy fallback toggles (`M`/`S`/`H`), and front-anchored `Length` scaling (`0.5×–2.5×`).
- **Backend, CLI & Redirect (`splat_studio/server.py`, `autosave.py`, `scene_objects/serve.py`, `web/hybrid.html`, `run.ps1`)**:
  - Set both `scene["hybrid_scene_url"]` and `scene["hybrid_url"]` (`/?hybrid=...`) in `server.py` and `autosave.py`; added `"hybrid_scene_url"` to `_STALE_SCENE_KEYS`.
  - Updated `serve.py` default URL to `/?hybrid=/scene/scene.json`, replaced `web/hybrid.html` with a minimal redirect page, simplified `frontend/vite.config.js` to a single entry, and cleared stale `web/ui/*` chunks in `run.ps1`.
- **Browser Verification Fixes**:
  - Fixed `Eileen Collins` example selection when `server.example === false` (select cleanly + fetch `/assets/example.webp` blob on **Generate Scene** instead of sending an empty `POST /api/jobs`).
  - Widened Appearance popover (`w-64`, `whitespace-nowrap`) so `Vermilion` never truncates.
  - Guarded `Escape` against clearing 3D selection while a Radix Popover/Dialog is open.
  - Added `AmbientLight` + calibrated key/fill lights in `HybridEngine` so `Lit PBR` solid meshes illuminate cleanly in Dark mode, routed wireframe mode through `unlitMat` for crisp colored edges in both shading modes, and deepened light-mode `amber`/`cyan` accents.
- **Quality Gates**:
  - Frontend `vite build`: succeeded (`5.02s`, copied to `web/`).
  - JS `node --test` (incl. new `tests/hybrid_engine.test.mjs`): **`34/34 passed`**.
  - Root Python (`main` `.venv`): `ruff format --check` (`52` files), `ruff check`, strict `mypy` (`52` source files) — passed (`0` issues); `pytest -q` — **`141 passed, 1 skipped`**.
  - Live browser check (`1440×900`): verified `:8765` (landing, `Eileen Collins` selection, `Vermilion` swatch, shortcuts dialog) and `:8769/hybrid.html?scene=/scene/scene.json` redirect -> `/?hybrid=%2Fscene%2Fscene.json` (0 `<iframe>` elements, native WebGL rendering, selection bbox, floating tag, inline Length slider, Axis Gizmo, `Escape` guard, `Lit PBR` solid lighting, crisp wireframe edges in Unlit mode; note `Lit PBR + Wireframe` was switched to `unlitMat` in the final rebuild).

## 2026-12-20 — Fix Photo & Mask Viewport Sizing for High-Res Portrait Images
- **Root Cause**: `ViewportStage.jsx` wrapped `<img id="photo">` and `<canvas id="mask-canvas">` in `grid place-items-center`, whose implicit row track expanded to the image's intrinsic height (e.g., `4032×6048` portrait `DSC_3630.jpg`) instead of constraining `max-h-full` to the viewport.
- **Fix**: Switched both Photo and Mask layers in `frontend/src/components/studio/ViewportStage.jsx` to `flex items-center justify-center overflow-hidden p-4` with `h-full w-full min-h-0 min-w-0 rounded object-contain` (`web/mask_editor.js` `#canvasCoords` already maps `object-fit: contain` bounds via `getBoundingClientRect()`).
- **Verification**: Rebuilt `web/` (`vite build`, `3.78s`), passed `node --test` (`34/34`), and verified `DSC_3630.jpg` (`4032×6048`, 2:3 portrait) live on `:8767` (`#photo` `866×803.2` fully inside `#stage` `892×829.2` at `1440×900`, and `706×703.2` inside `732×729.2` at `1280×800`, zero overflow, zero console errors).

## 2026-12-20 — Remove Duplicate Overlay Slider & Fix See-Through Focus Subjects
- **Duplicate Overlay Slider**: Removed the redundant `Photo Overlay` slider from `SplatInspector` (`RightInspector.jsx`), keeping the single `Overlay` slider in the bottom floating HUD pill (`ViewportStage.jsx`, visible across all viewport widths when a source photo exists).
- **See-Through Subject Fix (`DSC_3630-964d2952`)**:
  - **Root Cause**: Unoptimized MoGe-3 lifted `layered` scenes (`4032×6048`, `2.26M` dense FG splats projecting to ~`0.16px` 1-sigma radius) were packed with `antialiased=True, ewa_filter=0.15`. Mip-Splatting's `sqrt(detOrig/detBlur)` factor crushed FG opacity from `0.975` to `0.14` (85% see-through) while leaving larger BG splats at `~0.96`.
  - **Fix**: Changed `pipeline.py` (Focus & MoGe-3 fallback) and `viewer_pack.py` default `pack_gaussians_to_spv1` to `ewa_filter=0.1, antialiased=False` (keeping `gs-refine` `pack_full_sh_ply_to_spv1` at `0.3, True`), and updated `web/viewer.js` `uploadSpv1Scene` to disable `useMipComp` and cap `ewaFilter <= 0.1` on lifted scenes so existing autosaves render solid immediately.
- **Verification**: Added regression test in `tests/viewer_fidelity.test.mjs`; rebuilt `web/` (`vite build`); JS `node --test` (`35/35`), Python `ruff`/`mypy` (`52` files, `0` issues), and `pytest -q` passed.

## 2026-12-21 — BiRefNet Background Defocus Preview & Subject-in-Focus PNG Export
- **Implementation**:
  - Added `splat_studio/layered/defocus.py` (`DefocusSettings`, `compute_defocus_sigma`, `apply_background_defocus`, `render_focus_png_bytes`) with halo-free normalized convolution over background-only pixels (`bg_weight = clip(1 - alpha * 1.5, 0, 1)`), resolution-independent sigma scaling (`max(0.5, max(W, H) * 0.025 * strength^1.35)`), and `INTER_AREA`/`INTER_LINEAR` downsample acceleration above `sigma = 8.0`.
  - Added `POST /api/jobs/{identifier}/focus-image` in `splat_studio/server.py` (JSON or multipart edited `mask`, `defocus_strength` in `[0.0, 1.0]`, `edge_grow`, `edge_feather`), rendering full-res lossless PNGs via `asyncio.to_thread` while refreshing `_paused_at`, leaving `{id}.mask.png` untouched, and keeping the job in `awaiting_mask` so 3D reconstruction stays sharp.
  - Extended `web/mask_editor.js` (`clampDefocusStrength`, `applyDefocusPreview`, `view="defocus"`, `setDefocusStrength`, snapshot persistence) with a downsampled `<= 512px` `O(1)` sliding-window normalized-convolution preview.
  - Updated `frontend/src/lib/api.js`, `useStudioStore.js`, `RightInspector.jsx`, and `ViewportStage.jsx` with the 3-way `Overlay | Cutout | Defocus` toggle, `Background defocus` (`0–100%`) slider, `Export Focus PNG` button (and compact bottom HUD `Export PNG` button), and `DEFOCUS <N>%` telemetry.
  - Added unit/API/JS tests in `tests/test_layered_defocus.py`, `tests/test_layered_api.py`, and `tests/mask_editor.test.mjs`.
- **Quality Gates** (verified via main `.venv` and `frontend/node_modules` junction):
  - `ruff format --check` (`54` files), `ruff check`, strict `mypy` (`54` source files) — passed (`0` issues).
  - `pytest -v`: **`150 passed, 1 skipped`** (`46.14s`).
  - JS `node --test`: **`38/38 passed`** (`166.88ms`).
  - Frontend `vite build`: succeeded (`9.62s`, synced to `web/`).

## 2026-12-21 — SAM 3 Interactive Multi-Point & Concept/Instance Mask Refinement
- **Dependencies & Compatibility**:
  - Upgraded root `pyproject.toml` / `uv.lock` from `transformers>=4.48,<5` to `transformers>=5.0,<6` (resolved `transformers==5.27.1`, `huggingface-hub==2.8.0`).
  - Updated `splat_studio/layered/matting.py` (`SubjectMattingModel._ensure_loaded`) to pass `low_cpu_mem_usage=False` and cast `.float()` so `ZhengPeng7/BiRefNet` loads and runs cleanly in FP32 without `transformers 5.x` meta-tensor or FP16 mismatch errors.
  - Updated `tests/test_autosave.py` multipart payload syntax for `httpx==0.29.0` strict typing.
- **Implementation**:
  - Added `splat_studio/layered/sam3_refine.py` (`Sam3Refiner`, `SamPointPrompt`, `SamPointResult`, `SamTextInstance`, `Sam3AuthError`, `resolve_sam3_model_ref`, `sam3_status`) integrating gated `facebook/sam3` (`Sam3TrackerModel` with cached per-job image embeddings + `Sam3Model` text/concept instance segmentation), unloading the inactive model on switch and releasing all VRAM before Phase 2 3D reconstruction.
  - Updated `splat_studio/server.py` with `sam3_available`/`sam3_detail` on `GET /api/status`, `POST /api/jobs/{id}/sam-points`, `POST /api/jobs/{id}/sam-text`, `GET /api/jobs/{id}/sam-instances/{index}`, pre-3D `sam3_refiner.unload()`, and cache cleanup on prune/delete/shutdown.
  - Extended `web/mask_editor.js` (`combineMaskWithSam`, `unionMasks`, `interactionMode="brush"|"sam"`, `samAction="add"|"remove"|"replace"`, left/right-click pin overlay, non-destructive live preview across `Overlay`/`Cutout`/`Defocus`, single-step undo apply, snapshot persistence).
  - Updated `frontend/src/lib/api.js`, `useStudioStore.js`, `App.jsx` (`Enter`/`Escape` shortcuts), `RightInspector.jsx`, and `ViewportStage.jsx` with **`Brush | SAM 3`** mode switcher, **`+ Add | − Remove | Replace`**, **`+ Include | − Exclude`** pin controls, **Find by concept** text input with clickable instance chips, `Apply`/`Discard` actions, and `SAM 3 Refine` runtime status.
  - Added `tests/test_sam3_refine.py` and expanded `tests/test_layered_api.py` and `tests/mask_editor.test.mjs`.
  - Documented **SAM 3** (`facebook/sam3`, Meta SAM License, gated) in `README.md`, `THIRD_PARTY_NOTICES.md`, and `docs/kb/`.
- **Live GPU Smoke Tests** (`NVIDIA GeForce RTX 4090 Laptop GPU`, `web/assets/example.webp`):
  - **BiRefNet (`transformers 5.27.1`, FP32):** `OK` (`(512, 512) uint8`, coverage `0.5345`).
  - **SAM 3 (`facebook/sam3`):** `status: (True, None)`; click 1 `63.61s` (incl. initial ~3.4 GB download + load + encode, `iou: 0.523`); click 2 (cached embeddings) **`0.046s`** (`iou: 0.89`); text `"person"` `7.87s` (incl. model swap load) -> `1` instance (`score: 0.983`, `bbox: (20, 16, 362, 512)`, `area: 0.406`); clean `unload()` (`121.5 MB` allocated).
- **Quality Gates**:
  - `ruff format --check` (`56` files), `ruff check`, strict `mypy` (`56` source files) — passed (`0` issues).
  - `pytest`: **`156 passed, 1 skipped`** (`test_layered_api.py` 9/9 re-run green after `sam_text_endpoint` pre-validation fix).
  - JS `node --test`: **`41/41 passed`** (`119.95ms`).
  - Frontend `vite build`: succeeded (`11.86s`, synced to `web/`).

## 2026-12-21 — Simplify SAM 3 UX to Two-Step "Select, then Act"
- **UX Fix**: Removed the stacked `Apply mode (+ Add / − Remove / Replace)` + `Point prompt (+ Include / − Exclude)` toggles in favor of an unmistakable two-step flow:
  - **1. Select object:** Left-click cyan **Pick** / right-click amber **Trim** pins (or **Find by concept** instance chips) render as a bright **cyan selection highlight + contour outline** over the current mask view (`web/mask_editor.js`).
  - **2. Apply to subject:** Three explicit buttons — **`Add to Subject`**, **`Remove from Subject`**, and **`Replace Subject`** (plus `Clear selection`) — with live hover preview (`setSamHoverAction`) showing the exact outcome before committing as a single undo step. Removed `Enter` auto-apply shortcut; kept `Escape` to clear selection.
- **Verification**: JS `node --test` (**`41/41 passed`**), `vite build` (`6.30s`), Python `ruff` (`56` files, `0` issues), and `pytest tests/test_layered_api.py tests/test_sam3_refine.py` passed.

## 2026-12-21 — Fix SAM 3 Semi-Transparent Subject Holes (`DSC_6972.jpg`)
- **Root Cause**: On `DSC_6972.jpg` (`1753×1169`), passing raw `sigmoid(logits)` from `Sam3TrackerModel` turned classification logits into patchy semi-transparent blotches (up to `32.56%` of the frame in `(20..235)/255` on 2-point prompts), `multimask_output=False` without prior mask logits dropped IoU from `0.949` to `0.869`, and upscaling `288×288` masks left `14–33` tiny pinholes (`0.08–0.35%` of FG area).
- **Fix (`splat_studio/layered/sam3_refine.py`)**: Always use `multimask_output=True`, binarize at `mask_threshold=0.0` (`binarize=True`), and clean both point and text masks via `_clean_sam_binary_mask` (fill tiny interior holes `<= 0.5%` of FG area while protecting holes containing negative `Trim` points, drop tiny isolated sprinkles `< 64 px`). Added `test_clean_sam_mask_fills_pinholes_and_respects_negative_points` in `tests/test_sam3_refine.py`.
- **Verification**: Live `DSC_6972.jpg` (`1pt`/`2pt`/`3pt` & text `"girl in black"`): `semi(20..235)=0.0000`, `interior_holes=0`, `hole_px=0`, `uniq=[0, 255]`, IoU `0.766` / `0.949` / `0.955`, text score `0.941`. `ruff format --check`, `ruff check`, strict `mypy` (`56` files, `0` issues), and `pytest` (**`157 passed, 1 skipped`**, `22.66s`) all passed.

## 2026-12-21 — Wider Edge Softness (`0..30px`) & Tight BiRefNet Rerun on Fixed Subject
- **Implementation**:
  - Expanded `MAX_EDGE_FEATHER` from `10` to `30` across `MaskSettings` (`splat_studio/layered/matting.py`), `DefocusSettings` (`splat_studio/layered/defocus.py`), `clampEdgeParams` (`web/mask_editor.js`), and the `Edge softness` `<Slider>` (`RightInspector.jsx`).
  - Upgraded `blur1D` in `web/mask_editor.js` to an `O(1)` sliding-window 2-pass separable box blur (`r = max(1, round(f * 0.65))`) so wide `10–30px` feathers render smoothly and instantaneously in live preview.
  - Added `refine_mask_with_birefnet` (`splat_studio/layered/matting.py`), `LayeredRunner.matting` (`pipeline.py`), and `POST /api/jobs/{identifier}/refine-birefnet` (`server.py`): unloads `Sam3Refiner`, crops tightly around `mask >= 0.5` (`12%` pad, min `24px`), blurs far distractors outside the dilated elliptical band (`sigma = max(8.0, band * 0.75)`), reruns BiRefNet at `1024×1024`, gates with `max(biref * outer_soft, inner_soft)`, unloads BiRefNet in `finally`, and returns lossless grayscale `image/png` without mutating `{id}.mask.png` or leaving `awaiting_mask`.
  - Added `replaceWorkingMask` (`web/mask_editor.js`), `refineMaskBiRefNetJson`/`refineMaskBiRefNetMultipart` (`api.js`), `birefBusy` & `refineWithBiRefNet` (`useStudioStore.js`), and the **`Refine Edges (BiRefNet)`** button (`RightInspector.jsx`) committing the refined matte as a single undo step.
- **Visual Band-Width Tuning (`DSC_6972.jpg`)**:
  - Initial `band = clamp(2.5%, 12..48px)` yielded `band=44px`, dropping the hair bun and swallowing an adjacent background girl's black leg (`iou=0.9134`, `holes=2`).
  - A sweep (`10, 16, 24, 44px`) showed `band=16px` maximized IoU (`0.9480`) with `holes=0`, clean hair bun, and zero leg bleed. Tightened constants to `_REFINE_BAND_FRACTION = 0.01`, `_REFINE_MIN_BAND = 8`, `_REFINE_MAX_BAND = 18`.
  - Verified live on `DSC_6972.jpg`: `"girl in black"` (`iou=0.9484`, `soft_edge_frac=0.0156`, `holes=0`), `"woman in black"` (`iou=0.9490`, `soft_edge_frac=0.0156`, `holes=0`).
- **Quality Gates**:
  - `ruff format --check` (`56` files), `ruff check`, strict `mypy` (`56` source files) — `0` issues.
  - JS `node --test`: **`43/43 passed`** (`100ms`).
  - `pytest`: **`159 passed, 1 skipped`**.
  - Frontend `vite build`: succeeded (`5.36s`, synced to `web/`).

## Phases 1–5: Scene Effects, Sky Depth Fix, 3D Lanterns, Light & Water Animations + Isolated `tools/water_flow/`
- **Sky depth root-cause fix (`tools/gs_refine/gs_refine/geom.py`)**: Verified live on `DSC_2443.jpg` that MoGe-3 `out["mask"]` accurately marks sky (`invalid=0.870` top band, `0.000` buildings/street) — discarding it had placed sky splats at `median z = 79.4 m` in front of `132–448 m` buildings. Fixed with `predict_with_mask`, padded vertical principal point `cy = pad + height * 0.5`, LaMa continuation behind rooflines, and protected far-sphere sky Gaussians.
- **Quality gates**:
  - Root Python (`ruff format --check`, `ruff check`, `mypy --strict`): passed (`16` new/modified files). `uv run --no-sync pytest -q`: **`170 passed, 1 skipped`**.
  - `tools/gs_refine` (`ruff`, `mypy --strict` 30 files): passed. `pytest -q`: **`123 passed, 2 skipped`**.
  - `tools/water_flow` (`ruff`, `mypy --strict` 5 files): passed. `pytest -q`: **`2 passed`**.
  - Frontend: `npm --prefix frontend run build` (`1772` modules, synced to `web/`), `node --test` (all 7 suites): **`46 passed`**.
- **Live GPU Verification (RTX 4090 Laptop, 16 GB VRAM)**:
  - **`DSC_2443-8ed15fdf`**: Sky Dome Fill (`sky_dome.jpg` + `sky_mask.png`, `clip_depth_m = 243.86 m`), Auto Lights (`48` emitters: `headlight: 16`, `lantern: 23`, `streetlight: 3`, `taillight: 6`), Hero + Instanced Lanterns (`hero_lantern_00.glb`, `hero_lantern_01.glb` + `111` top-pivot instances appended preserving `12` existing vehicle/person meshes).
  - **`DSC_2427-waterfx`**: `gs-refine` High 2560px (`1,499,944` splats, `330.8s`), `water_mask.png` excluding heron/legs/stones/rocks, `preset = "waterfall_cascade"`, `water_splats_b.ply`, LTX-Video (`7s` @ `768×512`, `25` frames, `20` steps) + RAFT `flow_map.png` (`flow_source = "ai_ltx_raft"`).
  - **`DSC_2691-waterfx`**: `gs-refine` High 2560px (`1,499,973` splats, `270.7s`), `water_mask.png` excluding both boats/boatman/oar/ducks/wall, LTX-Video + RAFT `flow_map.png`, `preset = "rippling_river"`.
  - **`DSC_3698-waterfx`**: `gs-refine` High 2560px, `sky_dome.jpg` enabled, `water_mask.png` excluding swan boats/pier/dock, `preset = "calm_lake"`, `mist.enabled = True`, LTX-Video + RAFT `flow_map.png` (`34.7s`).

## Sky Functionality Removal
- Removed **Sky Dome Fill** (`splat_studio/scene_effects/sky_fill.py`, `POST /api/scenes/{scene_ref}/effects/auto-sky`, `SkyEffect`, `frontend/src/engines/skyDomeFx.js`, near-sky `dyno` clip uniforms/shader block, `EffectsPanel` Sky card, `runAutoSky`/`triggerAutoSky`) and **`gs-refine` Stage 1 far-sphere sky synthesis** (`--no-sky-fill`, `sky_fill`, `GeometryData.sky_*`, `geom.py` sky mask/shell/LaMa helpers, `init.py` `build_sky_gaussians`, `cli.py` `_attach_sky_gaussians`).
- Restored `predict` directly on `ForegroundGeometryModel` and `MogeGeometryModel` (removing `predict_with_mask`), while preserving empty-object `--hybrid-dir` export, Lights, 3D Props/Lanterns, Water & Mist, and AI Water Flow.
- Replaced `tests/test_sky_fill.py` with `tests/test_scene_effects.py` (including legacy `"sky"` JSON key backward-compatibility test) and deleted `tools/gs_refine/tests/test_sky_layer.py`.

## Multi-Item 3D Transformation, Unified Outliner & Non-Destructive Cutout/Inpainting
- **Implementation**:
  - Added `splat_studio/scene_objects/prop_inpaint.py` (hardlink-safe `street_3dgs_base.ply` backup/restore, depth-gated foreground splat cutout, per-item `_splat.ply` fallback export for instanced items, LaMa + MoGe-3 Poisson `1/Z` alignment scaled to PLY depth, schema-preserving Full-SH/SH-0 PLY lifting, and `save_metric_gaussians_ply`).
  - Upgraded `splat_studio/scene_objects/lantern_assets.py` (multi-prompt parsing/slugging, light/sway gating, cross-prompt IoU deduplication, single-batch SAM 3D supporting `unique` and `instanced` modes, additive `scene.json` merging preserving cars and prior prompts, `update_manifest_visibility`, `remove_manifest_props`, and optional `cutout_inpaint`).
  - Updated `splat_studio/scene_effects/routes.py` (`extract-props` multi-prompt upgrade plus `PATCH /props/visibility`, `POST /props/remove`, `POST /props/cutout-inpaint`, and `POST /props/restore-street`) and `splat_studio/server.py` (`Cache-Control: no-cache` for `.json`, `.ply`, and `.glb` hybrid assets).
  - Updated `frontend/src/engines/hybridEngine.js`, `hybridHelpers.js`, `lib/api.js`, `state/useStudioStore.js`, `components/studio/EffectsPanel.jsx`, and `components/studio/RightInspector.jsx` to unify cars, unique props, and hero instances in one Scene Outliner with 3D picking, per-item `Mesh | Splat | Off` persistence, category toggles/removal, multi-item prompt queue, and non-destructive cutout/restore controls.
- **Quality gates**:
  - `ruff format --check` (`71` files), `ruff check`, strict `mypy` (`71` source files): `FMT=0 LINT=0 MYPY=0`.
  - `pytest -q`: **`180 passed, 1 skipped`** (`tests/test_prop_inpaint.py` + `tests/test_lantern_assets.py` re-verified `12 passed` after strict typing edits).
  - `node --test` (all 7 suites): **`49 passed, 0 failed`**.
  - `npm --prefix frontend run build`: succeeded (`5.33s`, `1772` modules).
  - *Note*: Live GPU inference was not re-run in this worktree (isolated tests mock LaMa/MoGe-3/SAM 3/SAM 3D).

## 2026-12-25 — Animated Volumetric Car Headlight Rays & Vivid Light FX (merged into `main`)
- **Root causes fixed**:
  - `LightFx` sprites and cones previously used `renderOrder = 0` at `z = -15..-60m` behind `SparkRenderer` (`z = 0`, `renderOrder = 0`), causing 3DGS splats to paint over additive lighting effects. Fixed with `renderOrder = 12` (volumetric ray cones & crossed axial blades) and `renderOrder = 14` (procedural GLSL glow/starburst billboards) plus a subtle camera-ward depth bias.
  - Headlight cones previously rotated `(0, -1, 0)` by `rotation.x = +π/2`, aiming **backwards** (`-Z`) into the car body instead of `+Z` toward the camera/road. Fixed via `computeBeamDirectionGltf(light)` + `Quaternion.setFromUnitVectors`.
  - Upgraded static faint shaders to animated dual-shell volumetric ray cones + crossed axial crepuscular ray blades (strictly `2π`-periodic in `evalLightPhase`), procedural GLSL starburst/bloom billboards with distance-aware size floor, dual-lobe highlight-preserving splat emissive bounce in `splatEffectsDyno.js` (now also wired to `fusedMesh` and `dynoFxB`), synchronized warm glow pulsing on swaying 3D lantern props, stronger defaults in `lights.py`/`lantern_assets.py`, backward-compatible schema fields (`light_boost`, `cone_yaw_deg`, `cone_pitch_deg`, `ray_intensity`), and expanded **Effects & FX** controls (`Light Visibility`, place-kind selector, per-light flicker/speed/halo/ray/yaw/pitch sliders).
- **Post-merge quality gates (`main`)**:
  - `ruff format --check`, `ruff check`, strict `mypy` (`70` source files): passed (`0` issues).
  - `uv run --no-sync pytest -v`: **`183 passed, 1 skipped`** (`21.89s`).
  - JS `node --test` (all 8 suites): **`58 passed, 0 failed`**.
  - `npm --prefix frontend run build`: succeeded (`5.28s`, `1774` modules).

## 2026-12-25 — Fix Empty Scene Outliner After Merging Light Glow + Unified Instances
- **Root cause**: `_loadInstances` in `frontend/src/engines/hybridEngine.js` called `_prepareMeshMaterials(gltf.scene)` on cached `heroRoot` *before* `heroRoot.clone(true)`. Because Three.js `Object3D.copy()` JSON-serializes `userData`, `node.userData.unlitMat.clone()` threw `TypeError` on the first instanced lantern, aborting `loadScene` after `manifest.objects` were added to the scene and before `_emitObjects()` ran — leaving 3D objects visible while `Scene Outliner (0)` stayed empty.
- **Fix**: Prepare materials *after* `clone(true)`, clone `MeshBasicMaterial` inside `_prepareMeshMaterials` for per-instance color isolation, wrap per-instance setup in `try/catch`, deduplicate texture disposal via `seenTextures`, and emit `_emitObjects()` after `manifest.objects` load as well. Added regression test in `tests/hybrid_engine.test.mjs`.

## 2026-12-25 — Light Rays Speed Regulation, Wind Sway Pivot Fix & Object-Type Filtering
- **Light rays speed**: Added backward-compatible `ray_speed` (`0.0`–`4.0`, default `1.0`) to both `SceneEffects` (global multiplier) and `LightEmitter` (per-light multiplier), exposed **Light Rays Speed** and per-light **Ray Speed** sliders (`0.00×`–`4.00×`, `Paused` at `0`) in `EffectsPanel.jsx`, switched `HybridEngine` live playback to a continuous `animTime` clock (wrapping `dyno` water `uTime` modulo `loop_duration_s` and GLSL `uPhase` uniforms modulo `2π`), and added `evalRayPhase` in `lightFx.js` driving cones, blades, and headlight starbursts.
- **Wind sway fix**: Wrapped world-space `manifest.objects[]` GLB meshes in local `swayGroup -> pivotOffset -> meshRoot` pivot hierarchies (`top` for hanging props, `bottom` for foliage/grounded objects) while keeping front-anchored `lengthRoot` stretching intact, populated deterministic `baseSwayAmp`/`swayPhase` defaults for both `objects[]` and `instances[]`, reset `rotation.x/z` cleanly to `0` when wind is disabled, emitted `sway_amp`/`sway_phase` in `_finalize_unique_plan()`, split hanging vs. foliage sway keywords in `lantern_assets.py`, skipped `isInstance` entries in `resetAllLengths()`, and decoupled instanced lantern glow pulsing (`hasGlow = isLightPropType(...)`) from wind sway.
- **Wind object-type filtering**: Added `wind_object_types: tuple[str, ...] | None = None` to `SceneEffects` (`None` = Auto, explicit list = selected types only, `[]` = None), pure helpers in `hybridHelpers.js`, and **Wind targets** (`Auto` / `All` / `None` + per-class toggle chips) in `EffectsPanel.jsx`.
- **Quality gates**:
  - `ruff format --check`, `ruff check`, strict `mypy` (`70` source files, via main repo `.venv` with `PYTHONPATH` pointing to this worktree): passed (`FMT=0 LINT=0 MYPY=0`).
  - `pytest -v`: **`184 passed, 1 skipped`** (`25.04s`).
  - `node --test` (all 8 `.mjs` suites): **`62 passed, 0 failed`**.
  - `npm --prefix frontend run build`: succeeded (`5.74s`, `1774` modules) and synced into `web/`.

## 2026-12-25 — Smooth C2 Custom Camera Paths, Additive Start/End Holds & Photo Overlay Transitions
- **Implementation**:
  - Upgraded `frontend/src/engines/cameraPath.js` from C1 Catmull-Rom to a globally **C2-continuous uniform cubic B-spline** with Thomas (natural open, reflected phantom endpoints) and Sherman-Morrison (periodic closed loop) control-point solvers, a **Path Smoothness (`0..1`)** blending slider with strictly pinned start/end poses, **rotation- and FOV-aware arc-length parameterization**, **additive Start/End Hold timeline** (`resolveMotionTimeline`, `remapHoldTimeToCameraU`, `smootherstep` hold boundary easing across presets and loops), **`evaluateOverlayOpacity`** (Intro + optional Outro crossfade curves), and prebuilt **`createCameraMotionSampler`**.
  - Extended `splat_studio/scene_effects/schema.py` with frozen `OverlayTransition` and `CameraMotion.{smoothness, start_hold_s, end_hold_s, overlay_transition}` (backward-compatible parsing and clamping).
  - Updated `frontend/src/engines/hybridEngine.js` (cached `cameraPreviewSampler`, `exportLoopDurationOverride`, and live `onPreviewOverlayOpacity` callback), `frontend/src/engines/hybridVideoExport.js` (vertical-FOV-aligned 2D canvas photo compositing in both WebCodecs High and Server FFmpeg Ultra CRF 14), and `web/video_export.js` (matching additive holds and photo crossfade compositing in WebCodecs and MediaRecorder).
  - Wired `useStudioStore.js` (including one-click `insertHomeCameraKeyframe`), `ViewportStage.jsx` (60fps direct `img.style.opacity` preview without React re-renders), `RightInspector.jsx`, `EffectsPanel.jsx`, and `VideoExportPanel.jsx` (`Path Smoothness`, `Start Hold`/`End Hold`, `Total Xs` badge, `Photo → Scene Fade` with Intro/Outro toggles & sliders, and `Insert Home as #1` helper).
- **Quality gates**:
  - `node --test` (all 8 suites): **`66 passed, 0 failed`**.
  - `npm --prefix frontend run build`: succeeded (`6.11s`, `1774` modules).
  - `ruff format --check` (`70 files already formatted`), `ruff check` (`All checks passed!`), strict `mypy` (`Success: no issues found in 70 source files`).
  - `pytest -v tests/test_scene_effects.py tests/test_video_mp4.py tests/test_docs_sync_hook.py`: **`15 passed in 9.13s`**.

## 2026-12-26 — Optical Darkroom Native Rust Desktop Overhaul & Optional Python/CUDA Bridge (`desktop/`)
- **Implementation**:
  - Added standalone web-parity modules across 7 Rust crates (`splat-core`: `defocus.rs`, `spv1.rs`, `ply_import.rs`, `autosave.rs`, `MAX_EDGE_FEATHER = 30`; `splat-models`: `ThemeMode`, `AccentPreset`, `DEFAULT_PYTHON_BRIDGE_URL`, `UserConfig` studio fields; `splat-infer`: `SceneResult.spv1`, `refine_mask_with_birefnet`; `splat-render`: split `SPV1` storage buffers `<= 40 MB`, SH0–3, `Free 3D` + `AxisPreset` + fly-to, async 65k-bucket log-depth sorter, native `wgpu` Hybrid 3D viewer via `gltf` + zero-readback `render_to_color_view` + per-item uniform buffers + ray-AABB picking; `splat-video`: C2 cubic B-spline `camera_path.rs` + additive holds + photo fade + `ExportVideoOptions` + `export_camera_path_mp4` + `export_hybrid_mp4`; new `splat-bridge`: pure-Rust `reqwest` blocking client for optional local Python/CUDA server).
  - Replaced monolithic `desktop/crates/splat-app/src/ui.rs` with modular Optical Darkroom `src/ui/` (`top_bar`, `left_dock`, `right_inspector`, `viewport_stage`, `model_setup`, `telemetry_bar`, `shortcuts`, `video_panel`, `effects_panel`), `theme.rs` (Dark/Light + 4 live accents), and `flow_brush.rs` (2D Water Flow Brush modal). Zero-readback Hybrid 3D renders via `egui_wgpu::Renderer::register_native_texture`.
  - Preserved `#[cfg(target_os = "macos")]` / `#[cfg(target_os = "windows")]` guards across `splat-core`, `splat-infer`, `splat-video`, and `splat-app` (`public.image`, `device_badge_copy`).
- **Quality gates (Windows x64, `rustc 1.100.1`)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`107 passed, 0 failed, 1 ignored`** (`splat-app`: 3 unit + 17 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 34 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7, `splat-video`: 2 unit + 6 `orbit_and_encode`).
- **Windows NSIS Installer (`desktop/installer/build_installer.ps1`)**:
  - Release build: `splat-studio.exe` (`47,438,336` bytes / `45.24 MB`), `DirectML.dll` (`18,527,776` bytes / `17.67 MB`).
  - Installer: `SplatStudio-Setup-0.1.0-x64.exe` (**`19.96 MB` / `20,929,053` bytes**, strictly `< 35 MB`, LZMA solid compression).

## 2026-12-26 — Fix Desktop Base Camera Framing & Hybrid `scene.json` Schema Parity
- **Root causes fixed**:
  - `HybridSceneManifest` (`splat-render/src/hybrid_types.rs`) missed the nested `camera` object (`fov_y_deg`, `focal_px`, `image_hw`, `pivot_depth_m`) and `glb_file`/`splat_file`/`hero_glb`/`position_gltf`/`rotation_y`/vector-`scale` aliases, leaving telephoto scenes at hardcoded `45°` FOV (~2.5× too far). Fixed parsing, added `home_free_camera()`/`home_camera_pose()`, preloaded initial `display == "splat"` object splats, and converted `.glb` positions/normals from glTF Y-up to OpenCV (`gltf_to_cv_pos`).
  - `parse_spv1_bytes` (`splat-core/src/spv1.rs`) hardcoded `1280×720, focal=1280.0`, and `handle_load_autosave_folder` ignored saved `width`/`height`/`focal`/`depth` in `metadata.json`. Wired `infer_camera_framing`, `Spv1Scene::vertical_fov_deg()`, `apply_camera_metadata`, and `AutosaveSceneMeta::depth`.
  - Replaced hardcoded `FreeCameraState::default()` (`distance=2.0, fov=45°`) across `AppState` (`home_free_camera()`), `Reset View (R)`, Axis Gizmo snap (preserving FOV), `Insert Home as #1`, camera path overlay, and MP4 exports (`handle_export_camera_path_mp4`, `handle_export_hybrid_mp4`), and widened dolly clamp to `[0.05, 2000.0]`.
- **Regression tests added**: `test_spv1_infers_telephoto_fov_and_applies_metadata_override` (`splat-core`), `test_hybrid_manifest_parses_nested_camera_and_aliases` (`splat-render`), and `test_home_free_camera_uses_telephoto_spv1_and_hybrid_metadata` (`splat-app`).

## 2026-12-26 — Hybrid 3D Mesh sRGB/GLB, Mesh↔Splat Toggle & Additive Lighting FX
- **Meshes**: Matched `.glb` albedo texture format to target sRGB-ness (`Rgba8Unorm` on `Bgra8Unorm` surfaces) for full photo brightness, expanded `gltf_image_to_rgba` (`R8`, `R8G8`, `R8G8B8`, `R8G8B8A8`, `R16G16B16`, `R16G16B16A16`), and exposed `loaded_mesh_count()`.
- **Mesh ↔ Splat Toggle**: Updated `ViewportResources::sync_hybrid_from_state` to automatically call `ensure_object_splat_loaded` for every item with `display == Splat && has_splat` (fixing `S`, `All Splat`, and `Key::S`), and guarded batch `All Mesh` / `All Splat` buttons by `has_mesh` / `has_splat`.
- **Lighting FX (`lightFx.js` + `splatEffectsDyno.js` parity)**: Raised `MAX_DYN_LIGHTS` to `64`, ported the dual-lobe highlight-preserving splat emissive bounce to `shader.wgsl` (uploaded to street, fused, and object splats), added additive `fx_pipeline` (`vs_fx`/`fs_fx`) in `hybrid_mesh.wgsl` / `hybrid.rs` for camera-facing starburst/bloom halos and dual-shell volumetric headlight/streetlight ray cones + crossed axial blades (OpenCV beam conversion via `compute_beam_dir_cv`), and added per-light `Halo`, `Speed`, `Yaw`, and `Pitch` sliders in `effects_panel.rs`.
- **Regression tests added**: `test_hybrid_lighting_renders_additive_halo_and_cone` and `test_hybrid_mesh_and_splat_toggle_renders_both` (`splat-render`).

## 2026-12-26 — Fix Desktop Camera Motion Preview Feedback Loop & glTF/OpenCV Parity
- **Root causes fixed**:
  - `video_panel.rs` previously passed `current_camera_pose(state)` (the already-animated `free_camera`) back into `CameraMotionSampler::new(...)` every frame, causing a runaway 60 FPS feedback loop. Anchored preview strictly to fixed `state.home_free_camera()`, recorded `camera_preview_started_at`, switched `Framed -> Free3D` on preview start, restored home on stop, and reset preview state on scene changes.
  - Aligned camera motion and keyframe storage/jumping/overlay/MP4 export to **glTF Y-up** (`cv_to_gltf_pos` / `gltf_to_cv_pos`) matching web-saved `effects.json` and `camera_path.rs`, and added live Photo → Scene Fade overlay compositing over Hybrid 3D.
- **Regression test added**: `test_preset_motion_stays_bounded_around_home_pose_in_gltf_and_cv` (`splat-video`).

## 2026-12-26 — Open / Export Hybrid Scene in Blender
- **Implementation**:
  - Added self-contained Blender importer template [open_in_blender.py.tmpl](../../splat_studio/scene_objects/templates/open_in_blender.py.tmpl) (Blender `3.6–5.x` compatible, pure-Python coordinate/camera/light/PLY helpers + `bpy` scene builder with `SplatStudio_Hybrid` collections, matched vertical-fit camera & optional `custom_path` keyframes, `POINT`/`SPOT` lights, linked hero instances, unlit/`Principled BSDF` shading, KIRI 3DGS auto-detection, and zero-addon Geometry Nodes `Mesh to Points` + `Emission` 3DGS fallback).
  - Added [blender_export.py](../../splat_studio/scene_objects/blender_export.py) (Blender binary discovery with `SPLAT_BLENDER_BIN`/`BLENDER_PATH` and strict `blender*` stem validation, script renderer/writer, headless `.blend` builder, detached GUI launcher, combined visible-mesh `hybrid_meshes.glb` packer, and CLI entrypoint).
  - Exposed `blender_available`/`blender_path`/`blender_detail` in `GET /api/status`, `.py`/`.blend` MIME & `no-cache` handling in `_serve_hybrid_file`, and `/api/scenes/{scene_ref}/blender/{status,export,script,blend,meshes.glb}` endpoints in `splat_studio/scene_effects/routes.py`.
  - Added **Blender** export section (**Open in Blender**, **`.py Script`**, **`.blend`**, **`Meshes .glb`**) to `RightInspector.jsx`, API helpers in `frontend/src/lib/api.js`, and `hybridActions.exportToBlender` in `frontend/src/state/useStudioStore.js`.
  - Added `tests/test_blender_export.py` (9 tests covering script compilation/defaults, OpenCV/glTF→Blender coordinate/camera/light math, binary 3DGS PLY parsing & capping, env/override executable validation, mocked `build_blend_file`/`launch_in_blender`, `export_combined_glb`, CLI, and FastAPI routes).
- **Quality gates**:
  - `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py`: **`72 files already formatted`**.
  - `uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py`: **`All checks passed!`**.
  - `uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py`: **`Success: no issues found in 72 source files`**.
  - `uv run --no-sync pytest -v`: **`194 passed, 2 skipped in 31.97s`**.
  - `npm --prefix frontend run build`: succeeded (`1774 modules`, `4.42s`) and synced to `web/`.
  - `node --test` (all 8 `.mjs` suites): **`69 passed, 0 failed`**.
  - Note: Blender is not installed locally in this environment, so live Blender GUI / headless `.blend` execution was verified via mocked subprocess tests and pure-Python script execution.

## 2026-12-26 — Phase 1: Core 3D Splat Scene, Camera, Renderer, Import & HUD Parity (`desktop/`)
- **Commits**: `1183d2f`, `c11caf0`, `3d7494c`, `c3b368d`, `1fb4e15`, plus Task 5.
- **Changes**:
  - **Zero-copy sharing, AA & world framing (`1183d2f`, `c11caf0`)**: Stored `SceneResult.spv1` as `Arc<Spv1Scene>`, added `AppState::active_spv1()` with cached outlier-resistant `world_framing()` (median center + `2.2 * p90` distance, skipped when metadata overrides both `focus_center` and `orbit_distance`), persisted optional framing/AA fields in autosave `metadata.json`, and added lifted-scene `effective_ewa_and_aa`.
  - **Import parity (`3d7494c`)**: Routed `.splat` through `import_scene_file` keeping negative-Z finite splats with isotropic proportions and `default_free_camera = true`; added ASCII `intrinsic`/`image_size` parsing, trailing `list`/element offset handling, and `90%` positive-Z & `5th/95th` opacity-filtered framing in `ply_import.rs`.
  - **Async sort wake-up, coalescing & sRGB targets (`c3b368d`)**: Added repaint wake callback + single-flight pose coalescing to `AsyncSplatSorter` / `SplatRenderer` / `HybridRenderer` (`street_splats`, `fused_splats`, `object_splats`), `target_is_srgb` -> `srgb_to_linear` conversion in `shader.wgsl`, and sRGB-aware `StudioPalette::wgpu_clear_color(target_is_srgb)`.
  - **Camera & overlay parity (`1fb4e15`)**: Fixed `AxisPreset::{Top, Left, Right}` and added `Bottom`, steep-pitch-safe `opencv_look_at_rot`, `wrap_angle_delta`, camera-relative `pan_free_camera`, `clamp_scene_tilt`, `Framed↔Free` focal/zoom parity, `dt`-scaled `WASD`/`QE`, `framed_photo_rect`, and height-matched `compare_overlay_rect` for Hybrid 3D.
  - **3D Axis Gizmo, centered HUD & Hybrid telemetry (Task 5)**: Added `project_axis_gizmo_axes` and interactive `render_axis_gizmo_3d` (OpenCV depth-sorted painter order `.rev()`, front-to-back hit-testing, smooth `fly_anim` snap preserving `fov_deg`), anchored bottom HUD centered inside `stage_rect` (`Framed | Free 3D`, `- / 100% / +`, `Overlay %`, `Wire`, `Focus`, `Reset`, `Fullscreen`), changed `HybridUiState::fps` to `f32` updated via EMA (`0.85 * old + 0.15 * inst_fps`), and rendered Hybrid telemetry (`f≈XXmm`, splat count, object count, live FPS) via `telemetry_bar.rs` + `viewport_stage.rs`.
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`140 passed, 0 failed, 1 ignored`** (`splat-app`: 4 unit + 23 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 46 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 1 unit + 19 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 1 Final Review Fixes & Hybrid `WASD` Shortcut Gating (`desktop/`)
- **Fixes**:
  - **Legacy autosave `is_lifted` (`worker.rs`)**: Extracted `apply_loaded_autosave_metadata(spv, loaded)` and derived `spv.is_lifted` when `loaded.is_lifted` is `None` (`mode == "layered"` or `mode == "full" && sh_degree == 0 && ewa_filter <= 0.2`) after applying validated metadata.
  - **Hybrid shortcut conflict & `PanFree` hazard (`ui/{mod, viewport_stage, shortcuts}.rs`)**: Guarded plain-key Hybrid `W`/`S`/`M`/`H`/`F` shortcuts to `!shift && !RMB && !ctrl && !command && !alt`, gated Hybrid `WASD`/`QE` flight to `(shift || RMB) && !ctrl && !command && !alt` (keeping `Free 3D` unmodified), updated `shortcuts.rs`, and shifted `ViewportDrag::PanFree::start_target` by the `fly_move_free_camera` delta.
  - **`opencv_look_at_rot` pole guard & `pending_sort` (`splat-render/src/renderer.rs`)**: Raised pole guard from `0.96` to `0.9999` (above `MAX_FREE_PITCH = 89°`) and cleared `pending_sort = None` whenever `!is_in_flight()` and `!need_sort`.
  - **`fly_anim`, `switch_splat_camera_mode` & wake callback (`viewport_stage.rs`, `right_inspector.rs`)**: Added Euclidean `target` and `fov_deg` terms to `step_fly_anim`, cancelled `fly_anim` on pointer drag start / scroll / arrow / zoom / `WASD`/`QE`, made `switch_splat_camera_mode` `pub(crate)` wrapping `yaw` before `clamp_scene_tilt` (removing the duplicate in `right_inspector.rs`), and cached the sort wake `Arc` on `ViewportResources` / `SplatGpuResource`.
  - **PLY / SPV1 / telemetry minors (`ply_import.rs`, `spv1.rs`, `telemetry_bar.rs`, `viewport_stage.rs`)**: Always consumed all `image_size` rows in `parse_ascii_meta` (tracking `valid`), switched Binary LE trailing metadata loop to `checked_mul`/`checked_add`, guarded infinite `orbit_dist` in `world_framing()`, used unique PID+UUID temp path with drop guard in `test_import_scene_file_routes_splat_to_isotropic_importer`, added `.is_finite()` check on `hybrid_fps` in `telemetry_bar.rs`, and switched Hybrid FPS EMA to `stable_dt`.
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`154 passed, 0 failed, 1 ignored`** (`splat-app`: 11 unit + 23 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 49 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 2 unit + 22 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 2: Hybrid 3D Scene, GLB Meshes, Unified Splat Compositing & Outliner Parity (`desktop/`)
- **Commits**: `b610e9c`, `11cbbcc`, `899faea`, `574fa40`, plus Task 5.
- **Changes**:
  - **Schema & standalone hybrid folders (`b610e9c`)**: Added `street_rev`, `visible`, optional `display`, anisotropic `scale: [f32; 3]`, `tint_rgb`, `sway_amp`, `sway_phase`, `cutout` alias, and `resolve_initial_display` in `hybrid_types.rs`; updated `autosave.rs` to discover and open standalone `scene.json` folders alongside `hybrid/scene.json`.
  - **Unified splat compositor & negative load cache (`11cbbcc`)**: Added `Spv1Scene::layer_flags`, `MAX_COMPOSED_SPLATS`, and SH-harmonizing `merge_spv1_layers` (`spv1.rs`); bound optional `layer_flags_buf` at `@group(0) @binding(7)` (`renderer.rs`, `shader.wgsl`); merged `street` + visible `Splat` objects + optional `phase_b_ply` into `composed_splats` for global depth sorting and added `failed_splat_paths` negative caching until reload or `street_rev` bump (`hybrid.rs`).
  - **GLTF node graph, multi-primitive PBR & transformed wireframes (`899faea`)**: Traversed full GLTF node TRS graphs into per-primitive GPU draws with inverse-transpose normals, linear-space Lit PBR + up to 4 dynamic `effects.lights` point lights, separate depth-read/no-write alpha-blended pass, and per-item transformed `LineList` wireframes (`hybrid.rs`, `hybrid_mesh.wgsl`).
  - **Front-anchored stretch, live triangle picking & overlay gating (`574fa40`)**: Anchored length stretch at real mesh `bounds_min[2]` (`z_front`), added live `item_world_bounds` and Möller–Trumbore triangle ray picking across transformed primitives, gated picking/overlays/tags in `Street`/`Fused` modes and for `Splat`/`Off` items, and cleared hover on pointer leave (`hybrid.rs`, `viewport_stage.rs`).
  - **Outliner parity, guarded `M`/`S`/`H` shortcuts & docs sync (Task 5)**: Added `HybridUiState::has_fused_ply` (synced from `hyb.fused_ply_rel.is_some()` in `viewport_stage.rs`, resetting `Fused` to `Hybrid` on reload when absent) and `apply_hybrid_display_shortcut` (`state.rs`, routed from `Key::M`/`S`/`H` in `ui/mod.rs`, enforcing `has_mesh`/`has_splat`, skipping same-mode no-ops, returning `BridgePatchPropsVisibility` on bridge-backed scenes, and sending when `bridge_ready()`); updated `right_inspector.rs` with `Fused` disabling, `0.2..=2.5` Brightness and `0.5..=2.5` Len sliders, `summarize_object_classes`/`matches_outliner_filter` class chips, `Inst`/`Cut` badges, `item.id` subtitle, single-click select vs double-click/`Focus` fly-to, batch `Reset len` and per-item `1×` skipping instances, and Objects tab `Cut out & Inpaint Active` / `Restore Street` buttons; added `test_hybrid_display_shortcut_guards_capability_and_emits_bridge_patch` and `test_hybrid_outliner_class_filter_and_summary` (`tests/mask_canvas.rs`).
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`169 passed, 0 failed, 1 ignored`** (`splat-app`: 11 unit + 25 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 52 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 2 unit + 32 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 2 Final Review Fixes (`desktop/`)
- **Base commit**: `d792fed`.
- **Changes**:
  - **Alpha-blended mesh pass order (`hybrid.rs`)**: Moved the `mesh_blend_pipeline` draw pass to immediately after the depth-tested Gaussian splat pass so translucent meshes still depth-test against opaque meshes while alpha-compositing over background splats (`test_hybrid_blended_mesh_stays_visible_over_farther_street_splat`).
  - **`clear_scene()` generation bump (`renderer.rs`)**: Incremented `scene_generation` and reset `positions_cpu` + `async_sorter` to an empty `Arc` so stale in-flight sorts never retain old positions or wake the UI (`test_clear_scene_bumps_generation_and_drops_sorter_positions`).
  - **Shared GLB albedo deduplication & guards (`hybrid.rs`, `hybrid_mesh.wgsl`)**: Moved decoded images to `LoadedGlbAsset::images` with `albedo_image_idx: Option<usize>` per primitive, moved `asset` by value into `upload_glb_mesh` uploading each unique image once (plus one shared 1×1 white fallback `TextureView`) and moving `triangles` directly, updated bounds only after `!indices.is_empty()` from indexed vertices, rejected malformed/overflowed RGBA lengths (`test_validate_decoded_rgba_rejects_zero_overflow_and_length_mismatch`, `test_glb_texture_dedup_and_empty_index_bounds_guard`), and guarded `linear_to_srgb` with `pow(max(l, vec3<f32>(1e-7)), ...)` against D3D12/DXC `pow(0.0, ...)` NaNs.
  - **Adapter-bounded compositor cap & street-splat dedup (`hybrid.rs`)**: Computed `effective_cap` from `min(MAX_COMPOSED_SPLATS, min(max_buffer_size, max_storage_buffer_binding_size) / 16).max(1)` with a stderr warning on subsampling (`test_compute_composed_splat_cap_bounds_to_adapter_limits`); added `use_composed_splats` so default Hybrid scenes route directly to `street_splats` without duplicating VRAM or load-time sorting (`test_hybrid_avoids_duplicating_street_splats_when_no_extra_layers`).
  - **Minor cleanups (`hybrid_types.rs`, `hybrid.rs`, `viewport_stage.rs`)**: Treated empty/whitespace `display` strings as `None` in `resolve_initial_display`, logged `import_scene_file` errors in `load_splat_with_neg_cache`, and reset `class_filter`, `selected_id`, and `hovered_id` when reloading a different Hybrid scene (`test_apply_hybrid_scene_reload_reset_clears_only_on_different_scene`).
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`176 passed, 0 failed, 1 ignored`** (`splat-app`: 12 unit + 25 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 52 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7 unit + 33 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 3: Scene Effects, GPU Water/Mist Shaders, Flow Brush & Wind/Prop Categories (`desktop/`)
- **Commits**: `524a721`, `e478590`, `cd3ddfb`, `d5eed06`, `5743ce0`, plus Task 5.
- **Changes**:
  - **Flow Brush RGBA parity & lazy undo (`524a721`, `e478590`)**: Fixed `FlowBrushState` (`flow_brush.rs`) to the `R=vx, G=vy, B=turbulence, A=mask` contract with photo-aspect sizing up to `768px`, `Flow`/`AddMask`/`Foam`/`Erase` tools, directional arrow overlay, `undo`/`reset`, `> 0.5px` drag threshold keeping `last_pt` anchored with deferred undo snapshots, `HybridUiState::flow_map_rev` (`state.rs`), and full open/save lifecycle (`ui/mod.rs`).
  - **GPU image-UV water shader (`cd3ddfb`)**: Bound `flow_tex`/`flow_samp` at `@group(0) @binding(8..9)` in `renderer.rs`/`shader.wgsl`, added `SplatWaterUniforms`, `upload_flow_map_rgba`/`clear_flow_map`, 3 presets (`calm_lake`, `rippling_river`, `waterfall_cascade` dual-phase cyclic advection) with shimmer glints/foam gated to `layer_flag == 0u | 2u`, and lazy `flow_map.png` + `phase_b_ply` loading keyed by `flow_map_rev` in `hybrid.rs`.
  - **Drifting FBM atmospheric mist (`d5eed06`)**: Added `mist_pipeline` + `vs_mist`/`fs_mist` (`hybrid.rs`, `hybrid_mesh.wgsl`) rendering 3 periodic FBM mist planes in OpenCV `+Z` between blended meshes and light FX.
  - **Light FX, 3D click-to-place & lantern glow (`5743ce0`)**: Added Fresnel cone normals (`FxVertex::normal`, `LineUniforms::camera_pos`), headlight-only crossed axial blades and full `±180°` yaw (`beam_direction_cv`), billboarded `selected_light_id` 3D selection ring, `pick_world_point` mesh/plane raycast, `is_light_prop_type` emissive lantern glow pulse, `Place Light` click-to-place toggle, `apply_light_kind_defaults` (`"traffic_light"`, `"steady"`), and aligned per-light sliders (`effects_panel.rs`, `viewport_stage.rs`).
  - **Wind sway parity, Water/Wind/Extracted Categories UI & docs (Task 5)**: Ported `HANGING_SWAY_KEYWORDS` (11), `GROUND_SWAY_KEYWORDS` (12), `is_hanging_sway_type`, `is_default_wind_type`, `default_sway_params`, `normalize_object_type_key`, and `is_object_wind_enabled` in `hybrid.rs` (re-exported in `splat-render/src/lib.rs`), fixed `pivot` resolution for both `objects[]` and `instances[]`, and implemented dual-axis `Z + X` sway clamped to `±0.35`. Updated `effects_panel.rs` & `right_inspector.rs` with Water Preset selector, integer `1..=4×` water speed slider (also synced in `flow_brush.rs` to match `shader.wgsl`'s `max(1.0, round(spd))`), `AI Flow` gating on `ai_water_flow_available`, `prop_heroes` clamped to `1..=3`, **Wind targets** (`Auto` / `All` / `None` + per-class chips), **Extracted Categories** (`summarize_prompt_groups`, group toggle + `BridgePatchPropsVisibility`, inspect-in-outliner prompt search jump via `matches_outliner_filter`, `Cut` badge, and delete wired to `BridgeRemoveProps`), and added `test_wind_sway_pivots_stagger_dual_axis_and_empty_filter` + `test_prompt_groups_summary_and_wind_targets_filtering`.
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`188 passed, 0 failed, 1 ignored`** (`splat-app`: 12 unit + 29 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 52 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7 unit + 41 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 3 Final Review Fixes (`desktop/`)
- **Base commit**: `2106bed`.
- **Changes**:
  - **Async `flow_map_rev` race (`state.rs`, `worker.rs`, `ui/mod.rs`)**: Added `WorkerEvent::LocalFlowMapSaved`, emitted strictly after `write_bytes_atomic` succeeds in `WorkerCommand::SaveLocalFlowMap`; incremented `HybridUiState::flow_map_rev` inside `handle_worker_event` and removed the premature synchronous bump in `ui/mod.rs` (`test_local_flow_map_saved_increments_flow_map_rev`).
  - **Periodic `angle_x` wind sway loop seam (`hybrid.rs`)**: Changed `angle_x` from `cos(phase_rad * 0.5 + p * 1.3) * amp * 0.45 * wind_sway` to `cos(phase_rad + p * 1.3) * amp * 0.5 * wind_sway` matching `frontend/src/engines/hybridEngine.js:449-450`, and added `0.0` vs `TAU` loop-seam assertions in `test_wind_sway_pivots_stagger_dual_axis_and_empty_filter`.
  - **`fused_splats` flow map sync (`hybrid.rs`)**: Added `clear_all_flow_maps` and uploaded/cleared `flow_map.png` on `self.fused_splats` inside `sync_flow_map`, and cleared `loaded_flow_key`/`failed_flow_key` in `ensure_fused_loaded` so the active flow map uploads on the next render (`test_hybrid_fused_splats_receives_flow_map_sync`).
  - **`fs_line` & `fs_fx` `target_is_srgb` parity (`hybrid.rs`, `hybrid_mesh.wgsl`)**: Passed `target_is_srgb` in `LineUniforms::camera_pos.w` (instead of hardcoded `1.0`), linearized `fs_line` RGB on sRGB targets, and linearized `fs_fx` base `col` before multiplying by HDR `energy`/`alpha` across halo/cone/blade branches (`test_hybrid_line_and_fx_srgb_unorm_targets_match_brightness`).
  - **Portrait Flow Brush canvas fit (`flow_brush.rs`)**: Extracted `fit_flow_canvas_size` to fit portrait and landscape photos uniformly inside `(clamp(available_width, 240, 680), 440)` preserving aspect ratio (`test_flow_brush_canvas_fit_preserves_portrait_and_landscape_aspect`).
  - **Grazing-angle `pick_world_point` clamp (`hybrid.rs`)**: Accepted `z = pivot_depth_m` fallback intersection only when `t > 0.0 && t <= (plane_z * 4.0).clamp(40.0, 180.0)`, falling back to `orig + dir * plane_z.clamp(4.0, 180.0)` on grazing horizon rays (`test_light_selection_ring_and_pick_world_point_fallback`).
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`192 passed, 0 failed, 1 ignored`** (`splat-app`: 13 unit + 30 `mask_canvas`, `splat-bridge`: 2, `splat-core`: 52 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7 unit + 43 `camera_and_offscreen`, `splat-video`: 2 unit + 7 `orbit_and_encode`).

## 2026-12-26 — Phase 4: Video Export & Camera Path Parity (`desktop/`)
- **Commits**: `ef07324`, `5bfe1e6`, `97333a2`, `9fa9516`, `132a897`, `8193d43`, plus Phase 4 final-review fixes.
- **Changes**:
  - **One-way timestamps, target upscaling, bilinear photo fade & 50 Mbps MF fallback (`ef07324`)**: Added `CameraMotionSampler::{is_one_way, sample_frame_time_sec}` so `one_way` paths span `[0, total_duration_s]` evenly (final frame hits `u == 1.0` and outro opacity `1.0`), `resolve_export_dimensions` for proportional upscaling/downscaling to even `max_edge` dims, `MAX_H264_BITRATE_BPS` (`50_000_000`), bilinear cover-fit `fit_photo_overlay_rgba`, and Windows Media Foundation frame-0 software retry on hardware `WriteSample` error.
  - **Live-vs-export `HybridRenderSnapshot` & full-res photo loader (`5bfe1e6`)**: Added `HybridRenderSnapshot` and `HybridRenderer::apply_render_snapshot` (`hybrid.rs`), `AppState::hybrid_render_snapshot` (`state.rs`), and `load_full_res_overlay_photo` (`worker.rs`, decoding source `photo_path` at full resolution with `preview_photo` fallback).
  - **Framed keyframe capture/jump, world-space home pose & preview sync/cancel (`97333a2`, `9fa9516`)**: Added `current_camera_pose_for_view` (Framed `framed_to_free` conversion), `home_camera_pose_cv(state, is_hybrid)` (world-space `default_free_camera` scenes & source-aware export home pose), `AppState::camera_preview_time_s` & `stop_camera_preview` (stopping on drag/scroll/WASD/tab switch/`Go` and resetting `compare_opacity` when Photo Fade is enabled), `Go` switching `Framed -> Free3D`, `needs_reload` guard on `item_overrides`, and `can_save_local_effects` guarding `SaveLocalEffects` during `needs_reload`.
  - **3D Splat path overlay, `Export Source` switcher & export guard (`132a897`, `8193d43`)**: Added `project_splat_path_overlay` + `render_splat_path_overlay` (`viewport_stage.rs`, clipped C2 polyline with culled-gap splitting + numbered keyframe dots using column-major `Mat3::to_cols_array_2d()` OpenCV projection), `resolve_export_uses_hybrid` (`state.rs`), `Export Source` (`Hybrid 3D | 3D Splat`) segmented toggle in `video_panel.rs` and `left_dock.rs`, guarded MP4 export button, and set `ActiveTask::ExportingMp4` / `progress_pct = Some(0)` strictly inside the `worker.send(...)` branches.
  - **Final-review fixes (this commit)**:
    - **Cold Hybrid `Option<SceneEffects>` snapshot guard (`hybrid.rs`, `state.rs`, `worker.rs`)**: Changed `HybridRenderSnapshot::effects` to `Option<SceneEffects>`, returning `None` when `needs_reload` so `apply_render_snapshot` preserves newly loaded `effects.json` and `handle_export_hybrid_mp4` replaces `opts.camera_motion` from `hybrid.effects.camera_motion` (`test_hybrid_apply_render_snapshot_preserves_loaded_effects_when_none`).
    - **`effects_dirty` flush & `BridgeSaveEffects` (`video_panel.rs`, `effects_panel.rs`, `viewport_stage.rs`)**: Flushed `SaveLocalEffects` + `BridgeSaveEffects` (guarded by `can_save_local_effects` / `!needs_reload`) on discrete edits or pointer release when `effects_dirty` is true, and cleared `effects_dirty` on flush, manual `Save Effects`, and Hybrid scene reload (`test_apply_hybrid_scene_reload_reset_clears_only_on_different_scene`).
    - **Photo overlay fallback & `.ply`/`.splat` gating (`video_panel.rs`, `left_dock.rs`)**: Defined `has_photo = state.preview_photo.is_some()`, gated Intro/Outro/Insert Home sub-controls, preview opacity, and export `photo_path` on `has_photo`, and forwarded `preview_photo` alongside `photo_path` (including cold Hybrid exports with `needs_reload`) so worker fallback is reachable (`test_build_mp4_export_command_overlay_fallback_and_ply_gate`).
    - **Preview playing restore & cancel paths (`state.rs`, `video_panel.rs`, `viewport_stage.rs`, `ui/mod.rs`)**: Added `AppState::camera_preview_prev_playing` saved on Hybrid preview start and restored in `stop_camera_preview`, and cancelled preview on double-click reset, 3D Axis Gizmo click, `switch_splat_camera_mode`, bottom HUD camera buttons (`Framed`/`Free 3D`/zoom/`Reset`/`Focus`), `R`/`F` shortcuts, and outliner `fly_to_item` (`test_camera_preview_prev_playing_save_and_restore`).
    - **Dead `ExportMp4` removal, MF buffer drop & shared export helpers (`state.rs`, `worker.rs`, `mf_writer.rs`, `video_panel.rs`, `left_dock.rs`)**: Removed unused `WorkerCommand::ExportMp4` / `handle_export_mp4` / `VideoConfig` / `export_loop_mp4` from `splat-app` (keeping `splat_video::export_loop_mp4`), explicitly dropped `sample` and `buffer` before Media Foundation frame-0 software retry, and extracted shared `render_export_source_toggle`, `build_mp4_export_command`, and `dispatch_mp4_export` helpers in `video_panel.rs`.
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - Touched crate tests: **`116 passed, 0 failed`** (`splat-video`: 2 unit + 11 `orbit_and_encode`, `splat-render`: 7 unit + 45 `camera_and_offscreen` with `--test-threads=1`, `splat-app`: 14 unit + 37 `mask_canvas`).

## 2026-12-26 — Phase 5: Bridge-First Focus, Mask Parity, Server Autosaves, UI Hygiene, Telemetry & Docs (`desktop/`)
- **Commits**: `d9cc0d9`, `04ec447`, `0924b2e`, `f91ba22`, `8442a4d`, plus Task 5.
- **Changes**:
  - **Bridge protocol fixes (`d9cc0d9`)**: Fixed autosave ref normalization, 3-tier probe (1.5s) / op (30s) / long GPU (600s) timeouts, added missing job/effects/props endpoints, and added sidecar downloads in `splat-bridge`.
  - **Mask Editor & Defocus parity (`04ec447`)**: Added single-click brush dabs, single-pass normalized-convolution bilinear `Defocus` preview (`defocus.rs`, `mask_canvas.rs`), and SAM 3 two-step point/text/instance parity.
  - **ISO-8601 autosaves & server listing (`0924b2e`)**: Added ISO-8601 timestamps, `SPLAT_AUTOSAVE_DIR` support, Focus metadata persistence (`autosave.rs`, `spv1.rs`), and unified Local + Server entries in LeftDock Saved Scenes.
  - **Bridge-first Focus & cache sync (`f91ba22`, `8442a4d`)**: Enabled bridge-first **Focus** mode with hardened job polling, remote cache sync, effects preservation on auto-import, shared meta helper, and stale hybrid/job state cleanup on `BridgeJobFinished` / `TaskCancelled` / `select_source_by_id`.
  - **UI state hygiene, shortcuts, drop handling, telemetry & docs (Task 5)**:
    - Centralized `AppState::reset_scene_state()` (`state.rs`) clearing per-scene mask/SAM/`bridge_job_id`/Hybrid/camera state (while preserving general UI preferences `sub_tab_effects`, `prompt_list`, `prop_mode`, `prop_heroes`, `prop_max_per_prompt`, `prop_cutout`, `outliner_query`, `playing`) across `select_photo`, `select_source_by_id`, `remove_source` (including resetting to empty `Photo` view when last source is removed), `SceneImported`, `AutosaveLoaded`, `SceneFinished`, and `BridgeJobFinished`; synced `camera_mode` to `spv.default_free_camera` on all 5 load/import/switch paths.
    - Added `is_supported_image_path` (`state.rs`) gating `has_photo()` and `switch_view_tab(ViewTab::Photo)` so imported `.ply`/`.splat` scenes disable and block the empty `Photo` tab.
    - Added Full Scene **Object Preset** selector (`Vehicles` / `Street` / `All`) bound to `full_object_preset` when `full_auto_objects && sam3d_ok` (`left_dock.rs`).
    - Guarded global shortcuts (`1–4`, `Z`, `[`, `]`, `?`, `R`, `C`) with `!ctrl && !command && !alt`, scoped `Ctrl+Z`/`Cmd+Z` to `ViewTab::Mask`, made `Escape` clear active SAM preview/pins in `ViewTab::Mask` first, added `is_autosave_or_hybrid_dir` (`state.rs`), and updated `handle_dropped_files` (`ui/mod.rs`) to ignore drops while busy and load autosave/standalone `hybrid/` directories.
    - Added `AppState::stage_definitions_for_run` (5 Bridge Full Scene stages: `objects`, `geometry`, `warm_fit`, `refine`, `preview`), extended `friendly_stage_label`, and added `compute_live_total_seconds` + active proportional footer bar segment in `telemetry_bar.rs`.
    - Added 4 regression tests in `desktop/crates/splat-app/tests/mask_canvas.rs` (`test_reset_scene_state_on_select_photo_and_remove_source_preserves_ui_prefs`, `test_imported_splat_has_no_photo_and_blocks_photo_tab`, `test_live_total_seconds_and_bridge_full_stage_definitions`, `test_is_autosave_or_hybrid_dir_detection`).
- **Quality gates (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml` (note: `splat-render/camera_and_offscreen` hit a transient DX12 multi-thread `0xc0000005` under parallel threads and passed cleanly with `--test-threads=1`): **`240 passed, 0 failed, 1 ignored`** (`splat-app`: 23 unit + 48 `mask_canvas`, `splat-bridge`: 10, `splat-core`: 58 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7 unit + 45 `camera_and_offscreen`, `splat-video`: 2 unit + 11 `orbit_and_encode`).
  - **Final-review fix wave (2 Critical + 5 Important + 7 Minor)**:
    - Fixed Focus Mask Editor recovery (`focal`/`coverage` `segment_result` retained for local ONNX fallback on mid-session failure/cancel + `Back to Photo` for bridge-only users), startup bridge-first `CheckOrDownloadModels` skipping auto-download when connected + `can_run_pipeline()` `ModelSetup` exits (`auto_download_skipped: bool` keeps `DownloadingModels` active on manual retry while bridge-connected), `SourceItem` `bridge_scene_ref`/`local_autosave_dir` persistence across source switches, error-propagating server autosave loading with `.splat`-only fallback, `SavedScenesListed { include_server }` merge preserving server entries on local refresh, `AI Flow` auto-import enablement + `BridgeFetchEffectsMeta` on `BridgeSceneRefBound`, Bridge Full Scene telemetry during `Switch to Full Scene`, `sam_pending_fetches`, `"bin"` hybrid extension, URL-encoded `hybrid_scene_json_url_for_ref`, `Escape` clearing SAM chip selection, shared `splat_core::saved_at_sort_key`, stale timing/error cleanup on `SceneImported`/`AutosaveLoaded`, and 3-tier timeout docs wording.
  - Verification (Windows x64): `cargo fmt --all --check` passed; `cargo clippy --workspace --all-targets -- -D warnings` passed (0 warnings); `cargo test --workspace` passed **`244 passed, 0 failed, 1 ignored`** (`splat-app`: 24 unit + 51 `mask_canvas`, `splat-bridge`: 10, `splat-core`: 58 unit + 7 `golden_parity`, `splat-infer`: 16 + 1 ignored, `splat-models`: 2 unit + 11 `downloader`, `splat-render`: 7 unit + 45 `camera_and_offscreen`, `splat-video`: 2 unit + 11 `orbit_and_encode`).

## 2026-12-26 — Auto-Start Local Python/CUDA Backend in Desktop App (`desktop/`)
- **Changes**:
  - Extended `UserConfig` (`splat-models/src/manifest.rs`) with backwards-compatible `python_bridge_auto_start: bool` (default `true`) and `python_bridge_dir: Option<String>`.
  - Added `desktop/crates/splat-app/src/bridge_launcher.rs` (`parse_local_bridge_target` loopback-only guard, `resolve_python_backend_root` checking `python_bridge_dir` → `SPLAT_STUDIO_ROOT` → exe/cwd ancestors → compile-time repo root, `resolve_backend_launch_spec` preferring `.venv` Python then `uv run --no-sync python`, `ManagedBridgeProcess` with Windows `CREATE_NO_WINDOW`, `python_bridge.log`, clean `Drop`/shutdown termination of app-owned child only, and `read_log_tail`).
  - Wired `WorkerCommand::StartPythonBridge`, `WorkerEvent::{BridgeStarting, BridgeStartFailed}`, non-blocking async startup when local ONNX models are already ready, synchronous pre-download launch when models are missing and a local backend is available, `BRIDGE · STARTING…` top-bar pill (`top_bar.rs`), and `Auto-start` checkbox + `Start Backend` button (`right_inspector.rs`).
  - Added unit tests for loopback parsing, backend root priority, launch spec, log tail, legacy `UserConfig` defaults, and `BridgeStarting`/`BridgeStartFailed`/`BridgeStatusChecked` state transitions.
- **Verification (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`250 passed, 0 failed, 1 ignored`**.

## 2026-12-26 — Kill Full Python Backend Process Tree on App Shutdown (`desktop/`)
- **Root cause**: `uv`-created `.venv\Scripts\python.exe` is a 45 KB trampoline launcher stub spawning the real CPython process as a child; `Child::kill()` only killed the stub, leaving `uvicorn`/CUDA orphaned on port `8765`. `ManagedBridgeProcess` also lacked a `closed` latch preventing late spawns racing `request_shutdown()`.
- **Changes**:
  - Added Windows-only `windows = "0.62"` features (`Win32_Foundation`, `Win32_System_JobObjects`, `Win32_System_Threading`) in `desktop/crates/splat-app/Cargo.toml`.
  - Upgraded `ManagedBridgeProcess` (`bridge_launcher.rs`) with `WindowsProcessJob` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + hidden `taskkill /PID /T /F` fallback), Unix `process_group(0)` + `-pgid` `TERM`/`KILL` termination, mutex-released termination, and `shutdown()` `closed` latch (used by `WorkerHandle::request_shutdown` and `Drop`).
  - Kept `stop()` non-latching for mid-session retry/cancel flows inside `try_start_and_wait_for_bridge`.
  - Added `managed_bridge_shutdown_kills_entire_process_tree_and_blocks_respawn` Windows unit test verifying grandchild termination and post-shutdown respawn rejection.
- **Verification (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`251 passed, 0 failed, 1 ignored`** (including `managed_bridge_shutdown_kills_entire_process_tree_and_blocks_respawn`).

## 2026-12-26 — Accept Camera MPF/MPO JPEGs (`splat_studio/`, `tools/gs_refine/`)
- **Root cause**: Pillow identifies Nikon/camera `.JPG` files carrying a CIPA MPF APP2 embedded preview block (e.g., `DSC_2525.JPG`, 3 frames, primary `5568×3712` RGB) as `image.format == "MPO"`, which was rejected by `SUPPORTED_FORMATS` with `"Choose a JPEG, PNG, or WebP image."` and unmapped in `autosave.FORMAT_TO_EXT`.
- **Changes**:
  - Added `"MPO"` to `SUPPORTED_FORMATS` in `splat_studio/model.py` and `tools/gs_refine/gs_refine/image_io.py`, and `"MPO": ".jpg"` to `FORMAT_TO_EXT` in `splat_studio/autosave.py`.
  - Added MPO regression tests in `tests/test_windows_compat.py` (`test_read_image_and_autosave_accept_mpo_jpeg`) and `tools/gs_refine/tests/test_config_and_io.py` (`test_load_image_accepts_mpo_jpeg`).
- **Verification (Windows x64)**:
  - Root: `ruff format --check`, `ruff check`, `mypy` (3 files) passed; `pytest tests/test_windows_compat.py tests/test_autosave.py -v` **16 passed**.
  - `tools/gs_refine`: `ruff format --check`, `ruff check`, `mypy` (2 files) passed; `pytest tests/test_config_and_io.py -v` **11 passed**.
  - Live `DSC_2525.JPG` check: `read_image` returned `(3712, 5568, 3) uint8`, focal `18250.667`, ext `.jpg`; `load_and_prepare_image(..., max_edge=1024)` returned `(680, 1024, 3) uint8`, focal `3356.444`, `orig_hw=(3712, 5568)`.

## 2026-12-26 — Fix Expanded Processing Stages Card Overflow (`desktop/`)
- **Root cause**: `render_telemetry_bar` (`telemetry_bar.rs`) placed stage cards inside `ui.horizontal_wrapped`, and each card's inner `Layout::right_to_left` expanded to consume the entire remaining panel width (only `min_width = 126` was set, no `max_width`), pushing stages 2..N off-screen to the right.
- **Changes**:
  - Replaced `horizontal_wrapped` with explicit responsive rows computed by `stage_card_grid_layout(avail_width, stage_count)` using bounded `allocate_ui_with_layout` / `set_width` / `set_max_width` cards (`inner_w = card_w - 18`).
  - Added `stage_card_grid_layout_fits_within_available_width` and headless `egui` test `expanded_telemetry_bar_keeps_all_stage_cards_inside_viewport`.
- **Verification (Windows x64)**:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`: **passed**.
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`: **passed (0 warnings)**.
  - `cargo test --workspace --manifest-path desktop/Cargo.toml`: **`253 passed, 0 failed, 1 ignored`** (including `stage_card_grid_layout_fits_within_available_width` and `expanded_telemetry_bar_keeps_all_stage_cards_inside_viewport`).

## 2026-12-26 (`7ae5e9c`..`54443f8`) — Retire Web UI, Shell Launchers, Standalone ONNX Stack & Installers
- **Commits**: `7ae5e9c` (relocate `assets/example.webp`), `4851276` (`splat-core` ONNX removal + `config.rs`/`math.rs`), `560f9cf` (retire `web/`, `frontend/`, `run.ps1`, `run.bat`, `export_desktop_onnx.py`, `serve.py`, `/api/video/*`), `92687a8` (`splat-render`/`splat-video` on `Spv1Scene` + trimmed `BridgeStatus`), `0d7a65d` (retire `splat-infer`, `splat-models`, `ModelSetup`, `desktop/installer/`, `docs/desktop-build-and-ship.md`), `54443f8` (reset device badge to `Offline` when bridge disabled).
- **Stale doc comment cleanup**: Removed `and web/viewer.js` from `desktop/crates/splat-core/src/spv1.rs:3` and `Web UI` / `web/viewer.js` from `splat_studio/layered/gs_refine_bridge.py:1,360` (strictly comment-only).
- **Docs sync**: Updated `AGENTS.md`, `README.md`, `THIRD_PARTY_NOTICES.md`, `docs/kb/{README,tools,decisions,run-history}.md`, and all 6 guides under `docs/kb/features/` (`Verified against: 54443f8`).
- **Quality gates (Windows x64, main repo venvs with `PYTHONPATH=.`)**:
  - **Root Python (`splat_studio`, `tests`):** `ruff format --check` **passed** (`67` files), `ruff check` **passed**, `mypy` **passed** (`67` source files), `pytest -v` **`185 passed, 1 skipped`** (`13.55s`).
  - **`tools/gs_refine` (Python `3.10.21`):** `ruff check` **passed**, `mypy` **passed** (`29` source files), `pytest -v` **`123 passed, 2 skipped, 2 warnings`** (`9.90s`). `ruff format --check` flagged 1 preexisting line (`tools/gs_refine/gs_refine/objects.py:529`, from `3e4a1e4`, under `ruff 0.17.7`); left untouched in this docs commit.
  - **Rust workspace (5 crates: `splat-app`, `splat-bridge`, `splat-core`, `splat-render`, `splat-video`):** `cargo fmt --all --check` **passed**, `cargo clippy --workspace --all-targets -- -D warnings` **passed** (`0` warnings), `cargo test --workspace` **`204 passed, 0 failed, 0 ignored`**.
- **End-to-end smoke check (`desktop/target/release/splat-studio.exe`, `26,469,376` bytes)**:
  - **Auto-start & clean shutdown (`SPLAT_STUDIO_ROOT=C:\Users\Ruste\projects\gausian_splatting`):** Port `8765` free before launch; app launched (`PID 21844`, `MainWindowTitle: 'Splat Studio'`, no `ModelSetup` screen), auto-started the Python backend in `2s` (`PID 25736` listening on `127.0.0.1:8765`). `CloseMainWindow()` returned `True`, `WaitForExit(5000)` returned `True`, port `8765` listeners after: `0`, uvicorn processes after: `0`. (Note: that run pointed at the main repo checkout on `f47d2eb`, so its `GET /` returned legacy HTML and `/api/status` included `ffmpeg_available`/`example`.)
  - **Worktree headless backend check (`splat_studio.server:app` from worktree via main venv Python, `PYTHONPATH=<worktree>`):** Ready after `1s`; `GET /` returned `{"service":"splat-studio","status":"ok"}`; `GET /api/status` returned `ready: true`, `device: "cuda"`, `sam3d_available: true`, `sam3_available: true`, `ffmpeg_available` absent (`False`), `example` absent (`False`). Launched `splat-studio.exe` against the live worktree backend (`Title='Splat Studio'`, alive after `3s`), closed cleanly via `CloseMainWindow()` (`WaitForExit(5000): True`), stopped test server, port `8765` listeners after: `0`, uvicorn processes after: `0`.
  - **Manual GUI click-checks left for user:** Interactive photo upload → Focus/Mask Editor/SAM 3/Defocus → Reconstruct 3D → Hybrid 3D object picking/Flow Brush/MP4 export inside the desktop window.

## 2026-12-26 — MoGe-3 Point-Cloud Presentation & Transitions (`desktop/`, `splat_studio/`)
- **Commits**: `dbbb6e1`..`580d7bb` (merged with `main` `ebc9bcd`).
- **Summary**:
  - **Bridge & Schema (`dbbb6e1`, `2da648a`, `a641d2e`, `27eb9ff`)**: Added Path 1 point-cloud bookend fields to `OverlayTransition` (`intro_mode`, `outro_mode`, `photo_to_cloud_s`, `point_cloud_preset`, `point_cloud_continuous_leak`, `__post_init__` normalization), `splat_studio/point_cloud.py` (`MGP1` codec + warm `PointCloudExtractor` with 60s idle TTL and heavy-job unload), and `POST /api/pointcloud/moge3`.
  - **Core & Bridge Client (`0806c66`, `3416029`)**: Added `splat-core/src/point_cloud.rs` (`MGP1` codec, SHA-256 `m3`-first disk cache, `k = 3.0m / center_depth_m` normalization, 5 pairing strategies, `MorphTarget::{Cloud, SinglePoint}` hook) and `BridgeClient::extract_moge3_point_cloud`. (Retired ONNX MoGe-2 fallback removed when merging `main`'s 5-crate architecture; cached `.mgp1` clouds remain playable offline.)
  - **Renderer & Modifier Stack (`c7909bb`, `1c432e5`, `e0be7e0`, `ecf31b2`)**: Added `PointCloudRenderer`, `point_cloud.wgsl`, and `point_cloud_types.rs` (split `<= 16 MB` storage buffers at `1M` points, WBOIT `SoftSolid` with `Rgba16Float`-safe weights, linear HDR `AdditiveGlow` resolve matching sRGB preview and `Rgba8Unorm` export, `1080px`-normalized radius, 8-slot modifier stack, 4 built-in presets, `PointCloudPresetStore`).
  - **Video, App Worker & UI (`c3ade4e`, `31b4de8`, `1218e3b`, `1794cdc`, `5e02e51`, `580d7bb`)**: Added `splat-video/src/point_cloud_video.rs` (`export_point_cloud_mp4`, exact Home endpoints + bell arc), Path 1 Hybrid 3D bookends (`evaluate_bookend_weights`, Home return legs, `composite_bookend_layers_rgba`, shared `point_cloud_cache_dir` helper, autosave `source.*` → `preview_photo` fallback, `m3` re-probe, opaque/no-photo overlay guards), `PointCloudUiState`, `Point Cloud` tab (`5`, Single Cloud Mode, wrapping timeline HUD), and Hybrid bookend controls in `video_panel.rs`.

## 2026-12-26 (`32d9337`..`8ecdd22`) — Interactive 3D Point-Cloud Globe Web App & Packer CLI
- **Commits**: `32d9337` (`globe/` Vite Three.js scaffold, `GLP1`/`EDOT` loaders, LRU cache, Natural Earth dots), `4f2ec01` (`MGP1`/`GLP1` codecs, normalization, disk cache), `649112c` (geo math, screen-space clustering, `CameraRig`, `EarthLayer`), `5d2d601` (merged `ContainerLayer` orbital-merge shader + `FullCloudLayer`), `0d68dcf` (GLSL-ES-safe `smoothstep`/`pow` fixes), `8735e21` (`EarthLayer` tests), `b653b57` (`places.yaml`, EXIF GPS, direct `MoGe3Model.infer`, `--demo` CLI), `2252614` (`.pack_state.json` LOD/`max_edge` invalidation), `7932b5b` (3-level `GlobeApp` state machine + overlays), `c9aab2c` (stale-async guards, pill clamping), `98592e0` (hidden `?director=1` Director mode + WebCodecs MP4 export), `247d8d4` (preview retry loop fix, frame-0 Earth brightness pop fix, canvas-only pill toggle note).
- **Docs sync**: Created `docs/kb/features/point-cloud-globe.md` and updated `docs/kb/{README,tools,decisions,run-history}.md` (`Verified against: 247d8d4`), `README.md`, and `THIRD_PARTY_NOTICES.md` (Natural Earth 110m Public Domain, `three` 0.172.0 MIT, `mp4-muxer` 5.2.2 MIT with upstream deprecation advisory, `world-atlas` 2.0.2 & `topojson-client` 3.1.0 ISC build-time only).
- **Full Verification Gates (Windows x64)**:
  - **Root Python (`splat_studio`, `tests`, `UV_PROJECT_ENVIRONMENT` = main repo `.venv`):** `ruff format --check` **passed** (`76` files), `ruff check` **passed**, `mypy` **passed** (`76` source files), `pytest -v` **`198 passed, 1 skipped`** (`23.51s`; skipped `test_layered_e2e.py`).
  - **Web (`globe/`):** `npm --prefix globe run typecheck` **passed**, `npm --prefix globe run test` **passed** (`5` test files, `56 passed`, `642ms`), `npm --prefix globe run build` **passed** (`25` modules, `1.12s`, `DirectorPanel` chunk `47.65 kB`; Vite advisory on `index` chunk > 500 kB due to `three`).
  - **Web without Director (`VITE_ENABLE_DIRECTOR=false npm --prefix globe run build`):** **passed** (`20` modules, `984ms`, `DirectorPanel` chunk omitted).
  - **Isolation check (`git diff --name-only ebc9bcd..HEAD`):** `172` changed files (corrected from `165` after docs and final fix wave), **`0` changes inside `desktop/`, `frontend/`, or `web/`**.
  - **Final-review fix wave (`a0bbfd3`):** Hardened `EarthLayer.ts` GLSL ES (`1.0 - smoothstep`, guarded `pow(max(...))`, `gl_PointSize <= 24.0 * uPixelRatio`), added positive-domain guards in `glp1.ts` (`readHeader` + `computePhotoFovYDeg`), keyed full-cloud LRU/inflight/loaded state by `photo.full_cloud` (`getFullCloudKey`), locked Director frame 0 (`livingShiftEnabled: false`, `cameraArcDeg: 0`, smooth shift ramp during `collapse_to_container`), added smooth camera position/FOV bridging across `collapse_to_container` and interactive `opening_full`/`closing_full`, added dynamic H.264 codec level probing (`avc1.640028..avc1.640034`) + post-flush `encoderError` check + `try`/`finally` `MediaStream` cleanup in `VideoExporter.ts`, fast-canceled unloaded `opening_container` without swirl/ripple, kept `containerOverlay` non-interactive on `containerError`, and reset interactive state cleanly when exiting Director preview/export.
  - **Post-fix Web gates (`globe/`, Windows x64):** `npm --prefix globe run typecheck` **passed**, `npm --prefix globe run test` **passed** (`5` test files, **`64 passed`**, `658ms`), `npm --prefix globe run build` **passed** (`25` modules, `1.14s`, `DirectorPanel-BBPvG7mg.js` `48.25 kB`, `index-DP65NIs8.js` `552.18 kB`), `VITE_ENABLE_DIRECTOR=false npm --prefix globe run build` **passed** (`20` modules, `1.03s`, `DirectorPanel` chunk omitted, `index-BzpOoDs2.js` `550.72 kB`). Python files were untouched since the `198 passed, 1 skipped` verification run.

## 2026-12-27 (`b61f9e2`..HEAD) — Point-Cloud Globe UX, Visual & Performance Polish
- **Changes (5 user-reported UX fixes):**
  - **Comfortable Earth framing:** Raised `DEFAULT_GLOBE_DISTANCE` `2.75 → 3.7` and `MAX_GLOBE_DISTANCE` `2.85 → 4.6` across `CameraRig.ts`, `globe/public/data/manifest.json`, `splat_studio/globe_export/{demo,packer}.py`, `FinaleTimeline.ts`, and `GlobeApp.ts` open/close tweens (`2.65` open, `3.35` close); tuned `EarthLayer` `gl_PointSize` numerator `2.6 → 3.15` (keeping `24.0 * uPixelRatio` cap).
  - **Obsidian & Warm Amber theme:** Centralized palette in `globe/src/scene/theme.ts` (`#08080a` bg, `#0e0c0a` WebGL backdrop, `#d6d2c8` front / `#35322d` back dots, `#0f0e0d` shell, `#f5efe6` ink, `#e0a458` / `#f7d399` amber accents) and replaced all green CSS/GLSL tokens across `EarthLayer.ts`, `ContainerLayer.ts`, `FullCloudLayer.ts`, `FinaleTimeline.ts`, `index.html`, and `styles.css`.
  - **Mini clouds in front of container:** Added an in-scene rounded-rect WebGL backdrop mesh (`ContainerLayer.getBackdropObject()`, `renderOrder = 15`) aligned via shared `computeContainerFrameRect` behind `ContainerLayerPoints` (`renderOrder = 20`); made DOM `.container-glass` interior transparent (`background: transparent; backdrop-filter: none;`).
  - **Compact merge-to-pin animation:** Reduced orbital swirl `ringRadius` (`0.24..0.68 → 0.06..0.17`), `liftHeight` (`0.32..0.88 → 0.06..0.19`), `swirlTurns` (`1.35..2.35 → 0.65..1.15`), turbulence (`0.08 → 0.025`), `flightBoost` (`1.4 → 0.45`), and `CONTAINER_CLOSE_DURATION_SEC` (`2.8s → 2.1s`).
  - **Eliminated transition/resume hitches:** Removed live CSS `backdrop-filter: blur()` over WebGL across `.container-glass`, `.beacon-pill`, `.globe-brand`, `.interaction-hint`, `.hud-btn`, and `.director-panel`; pooled SVG leader-line nodes and cached button/label/style state in `BeaconOverlay.ts`; cached frame bounds/opacity in `ContainerOverlay.ts`; cached `setGridLayout` camera/viewport signature in `GlobeApp.ts`; paused a dedicated `earthTimeSec` clock while `earthFrozen` so Earth ripples/motion resume without jumping forward.
- **Verification Gates (Windows x64):**
  - **Web (`globe/`):** `typecheck` **passed**, `vitest run` **`5` files / `66 passed`** (`707ms`), default `vite build` **passed** (`26` modules, `1.14s`), `VITE_ENABLE_DIRECTOR=false vite build` **passed** (`21` modules, `990ms`, `DirectorPanel` omitted). Stray green-color scan in `globe/src` and `globe/index.html` returned `0` hits.
  - **Root Python (`UV_PROJECT_ENVIRONMENT` = main repo `.venv`):** `ruff format --check` **passed** (`79` files), `ruff check` **passed**, strict `mypy` **passed** (`48` source files), `pytest -q` **`218 passed, 1 skipped`** (`22.25s`).
  - Also resolved a preexisting git conflict marker in `docs/kb/run-history.md` header lines `3–7`.

## 2026-12-27 (`9732170`..`b558135`) — 3DGS-Always Morph Transitions, Seamless Hybrid Bookends & DaVinci-Ready MP4 Export
- **Commits:**
  - `9732170`: `feat(core): add Spv1Scene morph normalization and zero-alpha-doubling pairing` (`splat-core/src/splat_morph.rs`: `normalize_spv1_for_morph` with external world-space `+Z` framing, `pair_spv1_scenes` zeroing resting alpha on cloned anchors, `from_native_single`, `DEFAULT_SPLAT_MORPH_BUDGET = 1_500_000`, `MAX_SPLAT_MORPH_BUDGET = 2_500_000`).
  - `9738b66`: `feat(render): add unified SplatMorphRenderer with 3DGS rest parity and bokeh morphing` (`splat_morph.rs` / `splat_morph.wgsl`: `SplatRenderer` resting parity in both `SoftSolid` and `AdditiveGlow`, packed SH buffers keeping vertex storage bindings at 7 `<= 8`, `bokeh_blend`, `PreviewBudgetCap`, async `sort_splats_depth`, `DEFAULT_POINT_BUDGET = 1_500_000`, `MAX_POINT_BUDGET = 2_500_000`).
  - `a4e8375`: `feat(render): add cutout-aware Hybrid bookend splat resolver and FX check` (`HybridRenderer::resolve_bookend_spv1` prioritizing `fused.ply` / autosave / visible objects over holed `street.spv1` when `cutout_applied` meshes are active and excluding `phase_b_spv1`; `has_active_mesh_or_fx()`).
  - `510e955`: `feat(video): add DaVinci-ready FFmpeg libx264 writer, VideoQuality tiers, and MF High Profile fallback` (`ffmpeg_writer.rs`: 8-bit `yuv420p` High Profile Rec.709 `+faststart`, `SPLAT_FFMPEG_PATH` override, `VideoQuality::{Standard, High, Master}` CRF `18`/`15`/`12`, upgraded Media Foundation High Profile fallback up to `MAX_H264_BITRATE_BPS = 120_000_000`).
  - `3b93826`: `feat(video): wire SplatMorphRenderer into Path 1 living-leak bookends and Path 2 export` (`export_hybrid_mp4_with_bookends` direct vs. crossfade via `has_active_mesh_or_fx()`, exact Hybrid OpenCV pose, `export_point_cloud_mp4` on `SplatMorphRenderer`).
  - `0ea6f8e` / `382cca3` / `b558135`: `splat-app` Transition Studio & Path 1 3DGS-always wiring (`splat_cache/<hash16>_gsrefine_high.spv1`, strict `gs_refine_available` gate with zero MoGe-3 fallback, `SavedScenesListed` refresh merge, active Hybrid pose & bookend cache invalidation on reload, `"Heritage Leak"` + `continuous_leak = true` default on enabling bookends, Saved Scene pickers, `.spv1`/`.ply`/`.splat`/`scene.json` loading, `PreviewBudgetCap`, `bokeh_blend`, and `VideoQuality` selector + encoder badge).
- **Isolation:** `git diff --name-only d2fe04b..b558135` stayed strictly inside `desktop/crates/{splat-core,splat-render,splat-video,splat-app}` (zero changes to `globe/`, `MGP1`, or retired `frontend/`/`web/`).
- **Full Verification Gates (Windows x64):**
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check` — **passed** (`exit 0`).
  - `cargo clippy --manifest-path desktop/Cargo.toml --workspace --all-targets -- -D warnings` — **passed** (`exit 0`, 0 warnings).
  - `cargo test --manifest-path desktop/Cargo.toml --workspace -- --test-threads=1` — **`270 passed, 0 failed, 0 ignored`** (`splat-app`: `50` unit + `52` `mask_canvas`, `splat-bridge`: `13`, `splat-core`: `57`, `splat-render`: `27` unit + `45` `camera_and_offscreen`, `splat-video`: `15` unit + `11` `orbit_and_encode`).
  - `uv run --no-sync pytest tests/test_point_cloud.py -q` — **`13 passed` in `3.79s`** (`exit 0`).

## 2026-12-27 (`0909542`..HEAD) — Two-Beat Unified Hurricane Spiral Close Animation
- **Changes:**
  - **Two-beat close timing (`GlobeApp.ts`, `FinaleTimeline.ts`, `state.ts`):** Extended `CONTAINER_CLOSE_DURATION_SEC` to `2.3s` with `CONTAINER_CLOSE_FADE_END_FRAC = 0.15` (container border/header/backdrop fade completely), `HURRICANE_START_FRAC = 0.20` (brief floating beat holding mini clouds in place before vortex motion starts), and `CLOSE_CAMERA_PULLBACK_START_FRAC = 0.34` (gentle pullback deferred until hurricane is underway). Added `containerAnchorDistance` on `SceneEvalState` and locked mini-cloud world layout in both live mode (skipping `setGridLayout` during `closing_container`) and Director mode (`tmpAnchorCamera`).
  - **Unified hurricane spiral shader (`ContainerLayer.ts`):** Smoothly dampened living shift/breathing as `uMergeProgress` starts (`calmWeight`), eliminated outward ring puff and camera-ward `liftHeight`, and replaced them with monotonic inward contraction (`pow(safeT, 1.65)`), accelerating hurricane rotation (`2.2..3.1` turns, `pow(safeT, 1.85)`) with smooth radial shear delay (`rNorm * 0.14 + aSeed * 0.04`), subtle coherent wind drift (`0.014`), downward funnel to the globe surface (`pow(safeT, 1.35)`), reduced `flightBoost` (`0.25`), and photo → champagne → amber-gold ignition into the pin ripple (`mergeProgress >= 0.92`).
  - **Tests:** Updated `stateMachine.test.ts` and `finaleTimeline.test.ts` to verify Beat 1 (container gone, clouds anchored, zero merge/pullback) and Beat 2 monotonic hurricane ramp + single-shot impact ripple.
- **Verification Gates (Windows x64):**
  - **Web (`globe/`):** `typecheck` **passed**, `vitest run` **`5` files / `67 passed`** (`1.41s`), default `vite build` **passed** (`26` modules, `2.48s`, `DirectorPanel-DBai0yaV.js` `48.37 kB`, `index-Dxqhbdpl.js` `557.77 kB`), `VITE_ENABLE_DIRECTOR=false vite build` **passed** (`21` modules, `1.04s`, `DirectorPanel` omitted, `index-BQrxXdbS.js` `556.27 kB`). Python files were untouched.
