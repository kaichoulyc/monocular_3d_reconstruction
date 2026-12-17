# Run History

Verified against: `07eaffe`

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
