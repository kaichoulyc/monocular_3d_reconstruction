# MoGe-2 to Real 3D Gaussian Splatting CLI (`gs-refine`)

**Date:** 2026-12-17
**Status:** Pending user approval
**Scope:** Standalone secondary CLI tool (`tools/gs_refine/`)

## Intent & Why

Today, Splat Studio converts MoGe-2's per-pixel 3D points and surface normals directly into fixed-size, pixel-aligned flat oriented discs carrying flat RGB color (degree-0 spherical harmonics only). While those files load in `.splat` and `.ply` viewers, they behave like a lifted colored point cloud: there is no differentiable photometric fitting, no adaptive anisotropic Gaussian covariance or density control, no Mip-Splatting anti-aliasing during optimization, limited 2.5D shell coverage, and no view-dependent shading.

The goal of this project is a **standalone, non-breaking secondary CLI tool** that starts from a **single photograph** and MoGe-2's metric 3D geometry and produces **real 3D Gaussian Splats** delivering **photorealistic, view-dependent rendering without surface holes or aliasing**, exported as a standard full-SH binary `.ply` for external 3DGS viewers (SuperSplat, PlayCanvas, PostShot, Blender, SIBR).

## Goals, Non-Goals, and Anti-Goals

### Goals
- **Standalone isolated CLI tool:** lives in `tools/gs_refine/` with its own `pyproject.toml`, `uv.lock`, and `uv`-managed Python 3.10 `.venv`, invokable via `uv --directory tools/gs_refine run gs-refine <image> -o <out.ply>` (and `python -m gs_refine`).
- **Zero disruption to existing tools:** root `pyproject.toml`, `uv.lock`, `run.ps1`, `run.bat`, `splat_studio/`, `web/`, and `frontend/` remain 100% untouched.
- **Photorealistic, anti-aliased 3DGS:** iterative differentiable optimization via `gsplat` with Mip-Splatting anti-aliasing (`rasterize_mode="antialiased"`), adaptive anisotropic shape fitting, and adaptive density control (split/clone/prune or MCMC under a strict splat budget).
- **Seamless hole-free parallax (±20° default):** default LaMa border outpainting + damped inverse-depth extension, combined with progressive single-step reference-conditioned view refinement (`nvidia/difix_ref`) and inter-round depth-lifted hole seeding so newly exposed disocclusions become real 3D Gaussians rather than stretched foreground edges.
- **View-dependent rendering:** full Spherical Harmonics up to degree 3 (`f_dc_0..2` + `f_rest_0..44`) trained across the source photo and Difix-refined novel views and exported in standard 3DGS `.ply` channel-major order.
- **Fast local fallback mode (`--no-difix`):** runs only the MoGe-2 + border-outpaint + `gsplat` anti-aliased 3DGS optimization (~20–45s, zero generative drift, degree-0 SH by default).
- **16 GB VRAM Windows compatibility:** sequential load/unload of LaMa, MoGe-2, `nvidia/difix_ref`, and `gsplat` optimization with explicit `gc.collect()` + `torch.cuda.empty_cache()` between stages so peak VRAM stays safely under 16 GB on an RTX 4090 Laptop GPU.

### Non-Goals
- Modifying the live Web UI, FastAPI server, or the 32-byte `.splat` streaming viewer (deferred until the standalone CLI proves its visual quality).
- Multi-photo or video Structure-from-Motion (COLMAP) capture pipelines.
- Full 360° back-of-object hallucination (targets front-facing to moderate-wide parallax, roughly ±15°–35°).
- CPU-only `gsplat` optimization (CUDA is required; fail fast with a clear actionable error if CUDA is unavailable).

### Anti-Goals
- Modifying or risking breakage in root `pyproject.toml`, `uv.lock`, `run.ps1`, or any existing `Subject Focus` / `Full Scene` feature.
- Hallucinating over the original photograph: the source camera view is never passed through Difix and stays strongly anchored in both RGB and depth.
- Geometry collapse, spiky needles, or rubber-sheet stretching across empty disocclusion holes.
- Malformed `.ply` exports (NaNs, non-finite logits/log-scales, non-unit quaternions, or wrong `f_rest` channel ordering).

## Constraints

- **Target hardware & OS:** Windows 11, NVIDIA RTX 4090 Laptop GPU (16 GB VRAM), no local CUDA Toolkit (`nvcc`) or MSVC build toolchain on `PATH`.
- **Prebuilt Windows wheel constraint (verified):** `gsplat`'s latest official prebuilt Windows binary wheel is `gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl` (Python 3.10 + PyTorch 2.4 + CUDA 12.4 via `https://docs.gsplat.studio/whl/pt24cu124`). Isolating `tools/gs_refine/` on Python 3.10 + PyTorch 2.4 + CUDA 12.4 lets `uv` install both `gsplat` (zero compilation) and `diffusers==0.25.1` + `peft` (required natively by `nvidia/difix_ref`'s custom UNet/VAE) cleanly without conflicting with the main app's Python 3.12 + PyTorch 2.8 + CUDA 12.8 stack.
- **Model licensing:** `nvidia/difix_ref` carries NVIDIA's non-commercial / research-only license (plus SD-Turbo license); explicitly approved by the user for this personal research/fun project.
- **No remote `pipeline_difix.py` on HF (verified):** `nvidia/difix_ref` hosts `unet/unet_2d_condition.py` and `vae/autoencoder_kl.py` but does not ship `pipeline_difix.py` on Hugging Face, and `DifixPipeline` is not built into `diffusers`. Therefore `tools/gs_refine/gs_refine/difix.py` must provide a clean, self-contained single-step `DifixRefiner` pipeline implementation using `diffusers==0.25.1` + `peft` loading the `nvidia/difix_ref` checkpoint components directly.
- **Code quality gates (`AGENTS.md`):** PEP 8, 80-char line length, strict `mypy`, `ruff`, small single-purpose functions (target 10–25 lines, cap 40), <= 5 parameters (use dataclasses), max nesting depth 2, cyclomatic complexity <= 8, Google-style docstrings, and updated `docs/kb/` + `README.md` alongside code commits.

## Approaches Considered

After ruling out heavy video-diffusion NVS models (e.g., Stable Virtual Camera / SEVA, which require Linux/FlashAttention and 24+ GB VRAM) and feed-forward single-image models (e.g., Apple ML-SHARP, which lack true SH view-dependence and were previously removed from this repo), three viable approaches were evaluated:

1. **Approach 1 — MoGe-2 + Layered Inpaint + Anti-Aliased `gsplat` Optimization:** Fast (~20–45s), faithful, no diffusion weights, solves aliasing and modest holes—but warped/inpainted views carry flat RGB, so higher-order SH cannot learn real view-dependent reflections or speculars.
2. **Approach 2 — MoGe-2 + `gsplat` + Single-Step Diffusion View Refinement (`nvidia/difix_ref`) — Full SH 3DGS *(Selected)*:** Combines MoGe-2 warm-start + default border outpainting + anti-aliased `gsplat` optimization with progressive `nvidia/difix_ref` view refinement, inter-round depth-lifted hole seeding, and full degree-3 SH distillation. Delivers photorealistic sharpness, anti-aliasing, seamless wider parallax (~20–35°), and genuine view-dependent shading in 16 GB VRAM on Windows, while keeping Approach 1 available via `--no-difix`.
3. **Approach 3 — 2D Gaussian Surfels (`2DGS`) Optimization + `gsplat`:** Produces crisp watertight geometry on hard surfaces, but looks harsher/plasticky on volumetric details like hair, fur, foliage, and translucent edges compared to 3D Gaussians.

**User decisions:**
- Selected **Approach 2**, built first as a standalone CLI tool without touching existing tools.
- Confirmed `nvidia/difix_ref` non-commercial/research license is acceptable.
- Selected **isolated subproject (`tools/gs_refine/`)** with its own `uv` Python 3.10 + PyTorch 2.4 + CUDA 12.4 environment.
- Selected **default border outpainting + inter-round depth-lifted hole seeding** so ±20° tilt stays seamless edge-to-edge.

## Architecture & Decided Behavior

### Subproject Layout (`tools/gs_refine/`)
- `tools/gs_refine/pyproject.toml` & `tools/gs_refine/uv.lock`:
  - `requires-python = ">=3.10,<3.11"` (matching `gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl`).
  - Explicit `pytorch-cu124` index (`torch==2.4.1`, `torchvision==0.19.1`) and explicit `gsplat-pt24cu124` index (`https://docs.gsplat.studio/whl/pt24cu124`, `gsplat==1.5.3`).
  - `diffusers==0.25.1`, `peft`, `accelerate`, `transformers`, `huggingface-hub`, `safetensors`, `moge` (same pinned commit as root), `einops`, `numpy`, `opencv-python-headless`, `pillow`, `plyfile`, `scipy`.
  - Pure-PyTorch differentiable SSIM (no `fused-ssim` native build dependency).
  - Dev group: `ruff`, `mypy`, `pytest`.
  - Console entrypoint: `gs-refine = "gs_refine.cli:main"`.
- Package modules under `tools/gs_refine/gs_refine/`:
  - `cli.py` / `__main__.py`: CLI argument parsing, device/checkpoint checks, stage orchestration, timing/metrics output.
  - `config.py`: Frozen dataclasses (`RefineConfig`, `CameraPose`, `SceneBundle`, `StageMetrics`).
  - `geom.py`: EXIF image load + focal estimation, working-resolution resize (multiple of 8), MoGe-2 metric depth/normal prediction, default LaMa border outpainting (reusing `../../models/big-lama.pt`, overridable via `--lama-checkpoint`) + damped `1/Z` border depth extrapolation + normal recomputation, and optional `--layered` BiRefNet + LaMa behind-subject initialization.
  - `init.py`: Metric OpenCV camera-space Gaussian warm-start (`means`, `quats`, `log_scales`, `opacity_logits`, `sh0`, `shN`) directly from 3D points and surface normals, with `--init-splats` spatial budget cap.
  - `cameras.py`: Orbit camera pose generation around scene pivot depth across progressive angle tiers.
  - `losses.py`: Pure-PyTorch SSIM, photometric L1+SSIM loss, Huber/L1 metric depth anchor loss, scale/anisotropy regularization, and smooth higher-order SH (`shN`) L2 regularization.
  - `difix.py`: Self-contained `DifixRefiner` built directly on `diffusers==0.25.1` + `peft` loading `nvidia/difix_ref` (`unet`, `vae`, `scheduler`, `tokenizer`, `text_encoder`) in `fp16` on CUDA for 1-step reference-conditioned view enhancement (`timesteps=[199]`, `guidance_scale=0.0`, `ref_image=source_photo`).
  - `seeding.py`: Inter-round disocclusion hole detection (`alpha < hole_alpha_thresh`), MoGe-2 depth estimation on Difix-repaired novel views, inverse-depth alignment to confident rendered expected depth (`alpha >= 0.85`), and metric 3D Gaussian seeding of newly filled hole pixels within `--max-splats` headroom.
  - `optimize.py`: `gsplat` differentiable rasterization (`rasterize_mode="antialiased"`, `render_mode="RGB+ED"`), progressive SH degree schedule, warm-fit stage, multi-view distillation stage, and adaptive density control.
  - `export.py`: Finite/opacity filtering, standard binary 3DGS `.ply` writer (`x, y, z, nx, ny, nz, f_dc_0..2, f_rest_0..44` channel-major, clamped `opacity` logits, `scale_0..2` log-scales, unit `rot_0..3` `(w, x, y, z)`), and optional `--preview-dir` render/comparison/turntable/JSON export.
- Tests under `tools/gs_refine/tests/`: fast CPU unit tests (mocking `gsplat`/`diffusers`/MoGe) + opt-in GPU E2E test (`GS_REFINE_RUN_E2E=1`).

### Coordinate Space
- Operates end-to-end in **metric OpenCV camera space** (`+X` right, `+Y` down, `+Z` forward), matching MoGe-2 `points_3d`/`normals`, `gsplat` pinhole cameras, and standard 3DGS `.ply` viewers with zero NDC round-trip distortion.

### Sequential 5-Stage Pipeline (16 GB VRAM Budget)
Every heavy model (LaMa, BiRefNet if `--layered`, MoGe-2, `nvidia/difix_ref`) is loaded only for its stage, unloaded immediately after, and followed by `gc.collect()` + `torch.cuda.empty_cache()`.

1. **Stage 1 — Image Prep, MoGe-2 Geometry & Default Border Outpainting (`geom.py`)**
   - Load EXIF-oriented RGB and focal length (optional `--focal-mm` override). Resize long edge to `--max-edge` (default `1024`, dimensions rounded to multiples of 8).
   - Run MoGe-2 (`microsoft/moge-2-vitl-normal`) for metric `points_3d` and `normals`. Unload MoGe-2.
   - Unless `--no-border-outpaint` is passed (or `big-lama.pt` is unavailable, in which case warn clearly and fall back to bounded-frustum masked loss), compute symmetric border padding sized for `--max-tilt`, outpaint borders with LaMa, and extrapolate damped `1/Z` border depths + recomputed normals along exact pinhole rays. Unload LaMa.
   - If `--layered` is passed, also run BiRefNet subject matting + LaMa behind-subject inpainting + second MoGe-2 pass with damped Poisson `1/Z` hole stitching to seed occluded background geometry behind large foreground subjects.

2. **Stage 2 — Metric Gaussian Warm-Start (`init.py`)**
   - Lift valid interior + border points into metric `Gaussians`: `means` from `points_3d`, `quats` aligned to normals + grazing tangent frame, `log_scales` from half-pixel footprint `z / (2 * focal_px)` with grazing stretch cap and `0.15` normal thickness, `opacity_logits` at `logit(0.9)`, `sh0` from sRGB via `rgb_to_sh0`, `shN` initialized to zeros (`K = (sh_degree + 1)^2 - 1`).
   - Subsample uniformly if initial count exceeds `--init-splats` (default `300_000`), reserving headroom up to `--max-splats` (default `600_000`).

3. **Stage 3 — Warm Photometric Fit (`optimize.py`)**
   - Optimize for `--warm-steps` (default `500`) against the exact source photo (plus lower-weighted extended border anchor if border outpainting ran) with `gsplat.rasterization(..., rasterize_mode="antialiased", render_mode="RGB+ED", sh_degree=0)`.
   - Losses: `(1 - lambda_ssim) * L1 + lambda_ssim * (1 - SSIM)` (`lambda_ssim = 0.2`), Huber depth loss against MoGe-2 depth, and scale/anisotropy regularization to prevent spiky splats.

4. **Stage 4 — Progressive `nvidia/difix_ref` Refinement & Hole Seeding (`cameras.py`, `difix.py`, `seeding.py`)** *(skipped when `--no-difix` is set)*
   - For `round_idx` in `1..--rounds` (default `2`, angle fraction `round_idx / rounds * --max-tilt`, default `10°` then `20°`):
     1. Generate `--views-per-round` (default `12`) novel poses orbiting the median foreground/center depth pivot (elliptical yaw + pitch + subtle dolly).
     2. Render `(RGB, ED, alpha)` for each novel pose via `gsplat`; release temporary buffers and clear CUDA cache.
     3. Load `nvidia/difix_ref` (`fp16` on CUDA), enhance each novel render conditioned on `ref_image = source_photo`, unload Difix, and clear CUDA cache.
     4. **Depth-lifted hole seeding:** For novel views with meaningful low-alpha disocclusion pixels (`alpha < 0.5`), load MoGe-2 once, estimate depth/normals on the Difix-repaired images, align `1/Z` to confident rendered `ED` pixels (`alpha >= 0.85`), unproject ONLY the hole pixels into metric camera space as fresh Gaussians (respecting `--max-splats`), and unload MoGe-2.
     5. Resume `gsplat` optimization for `--round-steps` (default `800`) sampling the **exact source photo** (oversampled / higher loss weight + depth anchor, never touched by Difix) and the **Difix-repaired novel views** (L1 + SSIM loss, stepping SH degree up to `--sh-degree`, plus gentle L2 regularization on `shN`).

5. **Stage 5 — Validation & Export (`export.py`)**
   - Filter non-finite attributes, non-positive scales, and opacity `< 1/255`.
   - Export standard binary 3DGS `.ply` with full SH (`f_dc_0..2`, `f_rest_0..44` channel-major when `sh_degree=3`).
   - If `--preview-dir` is given, render verification novel views, save before/after Difix comparison strips, optionally encode a turntable MP4 (if `ffmpeg` is on `PATH`), and write `metrics.json` (source PSNR/SSIM, splat count, SH degree, stage timings, peak VRAM).

### CLI Interface (Sensible Defaults Proposed — Adjustable)
```powershell
uv --directory tools/gs_refine run gs-refine INPUT_IMAGE `
  [-o OUTPUT_PLY] `
  [--no-difix] `
  [--no-border-outpaint] `
  [--layered] `
  [--max-edge 1024] `
  [--max-tilt 20.0] `
  [--rounds 2] `
  [--views-per-round 12] `
  [--warm-steps 500] `
  [--round-steps 800] `
  [--sh-degree 3] `
  [--init-splats 300000] `
  [--max-splats 600000] `
  [--focal-mm FLOAT] `
  [--lama-checkpoint PATH] `
  [--preview-dir DIR] `
  [--seed 42]
```

### Verification Strategy
- **Unit tests (`tools/gs_refine/tests/`, always runnable on CPU without GPU):**
  - Orbit camera generation (`cameras.py`): pivot targeting, angle bounds, progressive round scaling.
  - Metric warm-start (`init.py`): finite tensors, normal alignment, sRGB->SH0 conversion, `--init-splats` cap.
  - Losses (`losses.py`): pure-PyTorch SSIM identity/sensitivity, Huber depth anchor, scale/SH regularization.
  - Hole seeding (`seeding.py`): inverse-depth alignment accuracy and hole-only unprojection under `--max-splats`.
  - Full-SH `.ply` export (`export.py`): exact vertex schema, channel-major `f_rest` order for SH degrees `0..3`, finite clamped logits/log-scales, unit quaternions.
  - CLI parsing and clean error messages when CUDA is missing.
- **GPU E2E verification (opt-in via `GS_REFINE_RUN_E2E=1` on `web/assets/example.webp`):**
  - Verifies both `--no-difix` and full `nvidia/difix_ref` runs complete within 16 GB VRAM, source-view PSNR >= 28 dB, zero NaNs in `.ply`, and non-zero `f_rest` coefficients in full mode.
- **Non-regression check:** root `make quality` and JS `node --test` continue to pass unchanged.

### What's Left to the Builder
- Exact Adam per-parameter learning rates, exponential `means` LR decay schedule, and densification intervals (following standard `gsplat` conventions tuned for single-photo + Difix).
- Choice between `gsplat.DefaultStrategy` and `gsplat.MCMCStrategy` for stable densification under `--max-splats`.
- Exact pure-PyTorch 11x11 Gaussian SSIM kernel implementation.
- Exact stderr progress logging format during optimization rounds.
- Exact `DifixRefiner` checkpoint loading details against `nvidia/difix_ref`'s repo layout (`unet`, `vae`, `scheduler`, `tokenizer`, `text_encoder`) verified against the live HF repo during implementation.
