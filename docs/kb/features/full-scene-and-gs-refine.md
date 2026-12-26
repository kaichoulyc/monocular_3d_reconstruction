# Full Scene & Standalone `gs-refine` CLI

Verified against: `54443f8`

## Purpose

**Full Scene** (`mode="full"`) reconstructs an entire photograph into a photorealistic, anti-aliased, degree-3 Spherical Harmonics (SH-3) 3D Gaussian scene. On CUDA (when `tools/gs_refine/.venv` is synced), the Python backend delegates to the isolated **`gs-refine`** optimization pipeline (`tools/gs_refine/`), supporting high-resolution tiled fitting, parallax-matched **Difix3D+** novel-view refinement, and optional multi-object **SAM 3D** / **FlexiCubes** reconstruction. On CPU-only systems (or with `SPLAT_FULL_BACKEND=legacy`), it falls back to single-pass **MoGe-3** + tilt-aware **LaMa** border outpainting.

## End-to-End Pipeline & Data Flow

### Subprocess Bridge (`splat_studio/layered/gs_refine_bridge.py`)

- Checks CUDA availability and `tools/gs_refine/.venv`; strips `VIRTUAL_ENV` from the child process so root Python `3.12` (`torch 2.8.0+cu128`) and `tools/gs_refine/` Python `3.10` (`torch 2.4.1+cu124`, prebuilt `gsplat==1.5.3`) stay strictly isolated.
- Quality presets:
  - **`fast` (`1024px`):** Single-pass full-frame optimization without tiling.
  - **`high` (`2560px`, default):** `--tiled` with `1.5M` max splats (`2.0M` when `--auto-objects` is enabled).
  - **`full` (Full Frame):** `--tiled` up to native camera resolution with `2.0M` max splats.
- Streams stderr progress stages (`objects`, `geometry`, `warm_fit`, `refine`, `pack`, `preview`) back into `GET /api/jobs/{id}` (rendered by `splat-app/src/ui/telemetry_bar.rs`).
- Converts the retained lossless SH-3 `.ply` into:
  - `SPV1` (`ewa_filter=0.3`, default cap `2,500,000` so `high`/`full` scenes render 100% of their splats with view-dependent SH-3 lighting),
  - Legacy 32-byte `.splat` via `pack_full_sh_ply_to_splat` (applying exact `diag(2*f/W, 2*f/H, 1)` NDC scaling and direct sRGB without double gamma),
  - Retained lossless SH-3 `.ply` served directly for download, and optional `hybrid_scene_url` pointing to `/api/jobs/{id}/hybrid/scene.json` when `export_meshes=True`.

### `gs-refine` 5-Stage Pipeline (`tools/gs_refine/gs_refine/`)

All stages operate in metric OpenCV camera space (`+X` right, `+Y` down, `+Z` forward) and unload heavy models (`gc.collect()` + `torch.cuda.empty_cache()`) between stages to fit comfortably within 16 GB VRAM:

0. **Stage 0 (Optional — `objects.py`):** When `--auto-objects` is passed, spawns `python -m splat_studio.scene_objects` in the root Python 3.12 environment (`VIRTUAL_ENV` stripped) to build a versioned Objects Bundle (or reuses `--objects-dir`). See [multi-object-and-hybrid-meshes.md](multi-object-and-hybrid-meshes.md).
1. **Stage 1 — Geometry & Borders (`image_io.py`, `geom.py`, `moge3.py`):**
   - Loads EXIF-transposed RGB, extracts focal length (or `--focal-mm`), resizes to 8px-aligned `--max-edge`.
   - Runs **single-pass full-frame** pure-PyTorch **MoGe-3** (`microsoft/moge-3-vitl`, default `--moge-version 3 --moge-refine-steps 3`; `--moge-version 2` fallback). **Sub-crop MoGe tiling is intentionally avoided** because telephoto sub-crops fall outside MoGe's training FOV distribution and cause `-34%` to `+155%` dome/shear distortion.
   - Runs **LaMa** (`models/big-lama.pt`) border outpainting + damped `1/Z` edge extrapolation (or bounded-frustum `pad=0` if `big-lama.pt` is missing). When objects are present, `prepare_objects_bg_geometry` LaMa-inpaints the dilated object union mask for initialization while retaining original inner photo pixels for Stage 3/4 supervision.
2. **Stage 2 — Initialization (`init.py`):** Lifts metric OpenCV Gaussians (`means`, `quats`, `log_scales`, `opacity_logits`, `sh0`, `shN`) up to `--init-splats` (`min(300_000, --max-splats)`, or `min(800_000, --max-splats)` under `--tiled`).
3. **Stage 3 — Warm Fit (`optimize.py`, `losses.py`, `tiling.py`):**
   - Optimizes degree-0 Gaussians with `gsplat` Mip-Splatting anti-aliasing (`rasterize_mode="antialiased"`, `render_mode="RGB+ED"`), pure-PyTorch 11×11 Gaussian SSIM + L1 photometric loss, Huber metric depth anchor (`beta=0.05`, excluding `object_union_mask`), and scale/anisotropy regularization.
   - In `--tiled` mode, optimizes **one unified `.ply`** via exact shifted-principal-point `tile_size × tile_size` crop supervision (`tile_intrinsics`) so VRAM stays flat even at `3664×4576`+.
   - Holds object `back_params` aside untouched during warm fit.
4. **Stage 4 — Progressive Difix3D+ & Full-SH Refinement (`cameras.py`, `difix.py`, `seeding.py`, `optimize.py`, `tiling.py`):** *(Skipped with `--no-difix`, which defaults `--sh-degree 0`.)*
   - Generates progressive orbit rounds (`--rounds 2`, `--views-per-round 12`, `--max-tilt 20.0`).
   - Runs self-hosted `nvidia/difix_ref` (`AutoencoderKL` + `UNet2DConditionModel`, single-step `t=199`, `ref_image = source_rgb`). In `--tiled` mode, `ParallaxContext` + `match_source_tile_window` shift each source reference tile to match foreground parallax before feathered blending (`refine_tiled_with_difix`).
   - Between rounds, `seed_hole_gaussians` fills disoccluded holes (`alpha < 0.5`) aligned by Huber inverse depth on `alpha >= 0.85` pixels up to `--max-splats`.
   - Protects object `back_params` via `protected_mask` (bypassing `DefaultStrategy` pruning/reset and damping geometry grads to `0.15x` while freeing `sh0`/`sh_n`).
   - Progressively distills full SH (`--sh-degree 3`) while keeping the unperturbed source photo anchored.
5. **Stage 5 — Export & Preview (`export.py`, `optimize.py`):**
   - Filters corrupt/low-opacity splats and writes atomic binary full-SH `.ply` (`f_dc_0..2`, channel-major `f_rest_0..44`).
   - With `--hybrid-dir`, also exports `street_3dgs.ply`, lossless-scaled `objects/*.glb`, per-object `objects/*_splat.ply` fallbacks, `fused_3dgs.ply`, and `scene.json`.
   - With `--preview-dir`, streams `iter_novel_renders` (`--turntable-frames 120`, `--turntable-fps 30`, `--preview-edge 1280`) over raw RGB24 stdin into `ffmpeg` (`libx264`, `-crf 16`, `yuv420p`, `+faststart`), writes `novel_XXX.png`, `compare_XXX.png`, and `metrics.json`.

## Key Invariants & Edge Cases

- Root `pyproject.toml` and `tools/gs_refine/pyproject.toml` remain strictly isolated (with a self-contained copy of `moge3.py` in `tools/gs_refine/gs_refine/moge3.py`).
- `--init-splats > --max-splats` is rejected; `--tile-size` must be a multiple of 8 (`>= 256`); `--tile-overlap` must be in `[0.1, 0.5]`.
- Object metric depth is re-anchored to `gs-refine`'s MoGe road depth (clamped `[0.5, 2.0]`).
- Full-frame `moge_version=3` prevents telephoto curvature; `metrics.json` records `tiled`, `tile_size`, `tile_overlap`, `moge_version`, `moge_refine_steps`, `objects_count`, `object_splats`, and `objects_dir`.

## Controls, API, CLI & Environment Variables

- **UI:** `Full Scene` mode toggle, **Full Scene quality** (`Fast | High | Full`), **Reconstruct objects (SAM 3D)** checkbox, **Export 3D meshes (UV PNG)** checkbox, **Objects scope** (`Vehicles | Street | All`), inline **Hybrid 3D** tab when meshes exist.
- **API:** `GET /api/status` exposes `gs_refine_available`/`gs_refine_detail`; `POST /api/jobs` and `/reconstruct` accept `quality`, `auto_objects`, `export_meshes`, `object_preset`.
- **CLI:** `uv --directory tools/gs_refine run --no-sync gs-refine <image> -o <out.ply>` with `--tiled`, `--tile-size`, `--tile-overlap`, `--max-edge`, `--moge-version 3|2`, `--moge-refine-steps 0..3`, `--no-difix`, `--auto-objects`, `--objects-dir`, `--class-preset`, `--max-objects`, `--hybrid-dir`, `--mesh-tex-size`, `--max-mesh-faces`, `--preview-dir`.
- **Env vars:** `SPLAT_FULL_BACKEND` (`auto` default | `legacy`), `SPLAT_MOGE_VERSION`, `SPLAT_MOGE_REFINE_STEPS`, `SPLAT_VIEW_SPLATS`.

## Fallbacks & Failure Modes

- If CUDA or `tools/gs_refine/.venv` is absent (or `SPLAT_FULL_BACKEND=legacy`), backend `Full Scene` automatically falls back to `LayeredRunner.reconstruct_full` (single-pass MoGe-3 + tilt-aware LaMa borders).
- Missing `models/big-lama.pt` in CLI mode falls back cleanly to bounded-frustum `pad=0`.
- Non-commercial upstream licenses apply to **MoGe-3 / MoGe-2** (`CC BY-NC-SA 4.0`), **Difix3D+** (`NVIDIA License`), and **Mask2Former** (`CC BY-NC 4.0`).
