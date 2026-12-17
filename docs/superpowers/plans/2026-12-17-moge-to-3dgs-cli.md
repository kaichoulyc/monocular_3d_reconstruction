# MoGe-2 to Real 3D Gaussian Splatting CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `tools/gs_refine/`, a standalone isolated Python 3.10 CLI (`gs-refine`) that turns a single photo + MoGe-2 geometry into photorealistic, anti-aliased, hole-free, view-dependent 3D Gaussian Splats (`.ply` with full degree-3 SH) without modifying any existing Splat Studio tools.

**Architecture:** Isolated `uv` subproject (`tools/gs_refine/`) running a 5-stage sequential GPU pipeline (16 GB VRAM safe): (1) EXIF image prep + MoGe-2 metric depth/normals + default LaMa border outpainting & damped `1/Z` extension (plus optional `--layered`), (2) metric OpenCV camera-space Gaussian warm-start, (3) `gsplat` Mip-Splatting anti-aliased warm photometric fit, (4) progressive `nvidia/difix_ref` single-step reference-conditioned view refinement + inter-round MoGe-2 depth-lifted hole seeding + full-SH distillation (skippable via `--no-difix`), and (5) binary full-SH `.ply` + optional preview export.

**Tech Stack:** Python 3.10 (`uv`), PyTorch `2.4.1+cu124`, `gsplat==1.5.3` (`pt24cu124` prebuilt `cp310-win_amd64` wheel), `diffusers==0.25.1`, `peft`, `moge` (pinned commit `07444410f1e33f402353b99d6ccd26bd31e469e8`), `plyfile`, `opencv-python-headless`, `scipy`, `ruff`, strict `mypy`, `pytest`.

**Spec:** [docs/superpowers/specs/2026-12-17-moge-to-3dgs-cli-design.md](../specs/2026-12-17-moge-to-3dgs-cli-design.md)

## Global Constraints

- Root `pyproject.toml`, `uv.lock`, `run.ps1`, `run.bat`, `splat_studio/`, `web/`, and `frontend/` MUST remain 100% untouched.
- `tools/gs_refine/pyproject.toml` pins `requires-python = ">=3.10,<3.11"`, `torch==2.4.1` + `torchvision==0.19.1` from `pytorch-cu124`, `gsplat==1.5.3` from `https://docs.gsplat.studio/whl/pt24cu124`, and `diffusers==0.25.1` + `peft` (zero local CUDA/MSVC compilation).
- Pure-PyTorch differentiable SSIM (no `fused-ssim` native extension).
- Metric OpenCV camera space end-to-end (`+X` right, `+Y` down, `+Z` forward).
- Sequential GPU memory discipline: unload heavy models + `gc.collect()` + `torch.cuda.empty_cache()` between stages; peak VRAM < 16 GB on RTX 4090 Laptop GPU.
- `AGENTS.md` Python rules apply across `tools/gs_refine/gs_refine/` and `tools/gs_refine/tests/`: 80-char line length, `ruff format`/`ruff check`, strict `mypy`, functions <= 40 lines, <= 5 params (use dataclasses), nesting <= 2, cyclomatic complexity <= 8, Google-style docstrings, specific exceptions, context managers for I/O.
- `docs/kb/` and `README.md` MUST be updated alongside the final tool commit per `AGENTS.md`.

## Review Focus

- **RF-1 (EXIF & non-multiple-of-8 inputs):** EXIF-rotated portrait photos, images whose resized sides are not multiples of 8, or non-positive `--focal-mm` must transpose accurately, round cleanly to multiples of 8 with scaled `focal_px`, or fail with `ValueError` (pinned in Task 1).
- **RF-2 (Missing LaMa checkpoint & non-finite MoGe depth):** Missing `models/big-lama.pt` must emit a clear warning and fall back to bounded-frustum mode instead of crashing; NaN/Inf/non-positive MoGe-2 depth pixels must be masked out cleanly before border extrapolation or lifting (pinned in Task 2).
- **RF-3 (Corrupt Gaussian filtering & SH layout):** Non-finite attributes, non-positive scales, and opacity `< 1/255` must be filtered prior to `.ply` export; `sh_degree=0` must omit `f_rest_*` while `sh_degree=3` must serialize `f_rest_0..44` in Inria/SuperSplat channel-major `[R, G, B]` order with finite clamped logits `[-12, 12]` and unit quaternions (pinned in Task 3).
- **RF-4 (Degenerate orbit poses):** Shallow pivot depths or extreme aspect ratios must never place novel cameras behind the scene (`Z <= 0`) or produce singular/inverted look-at frames (pinned in Task 4).
- **RF-5 (Unalignable novel views & splat-cap overflow):** Hole seeding on a novel view with `< 5%` confident rendered pixels (`alpha >= 0.85`) or zero remaining `--max-splats` headroom must safely no-op without divide-by-zero or exceeding `--max-splats` (pinned in Task 6).

---

## File Structure

- `tools/gs_refine/pyproject.toml` — Isolated Python 3.10 project, Cu124 + `gsplat` wheel indexes, `gs-refine` entrypoint, `ruff`/`mypy`/`pytest` config.
- `tools/gs_refine/gs_refine/__init__.py` — Package version and public exports.
- `tools/gs_refine/gs_refine/config.py` — Frozen dataclasses (`RefineConfig`, `PreparedImage`, `GeometryData`, `CameraPose`, `GaussianParams`, `NovelRender`, `StageMetrics`).
- `tools/gs_refine/gs_refine/image_io.py` — EXIF-aware image loading, focal estimation/`--focal-mm` override, multiple-of-8 resizing.
- `tools/gs_refine/gs_refine/geom.py` — MoGe-2 wrapper, LaMa border outpainter, damped `1/Z` border depth extrapolation + normal recomputation, optional `--layered` BiRefNet + damped Poisson `1/Z` hole stitching.
- `tools/gs_refine/gs_refine/init.py` — Metric OpenCV Gaussian warm-start (`means`, `quats`, `log_scales`, `opacity_logits`, `sh0`, `shN`) and `--init-splats` subsampling.
- `tools/gs_refine/gs_refine/cameras.py` — Scene pivot depth estimation and progressive elliptical orbit pose generation.
- `tools/gs_refine/gs_refine/losses.py` — Pure-PyTorch 11x11 Gaussian SSIM, masked L1+SSIM photometric loss, Huber metric depth anchor, scale/anisotropy reg, and smooth `shN` L2 reg.
- `tools/gs_refine/gs_refine/difix.py` — Self-contained `DifixRefiner` loading `nvidia/difix_ref` (`diffusers==0.25.1` + `peft`), 1-step `ref_image`-conditioned enhancement with sliced VAE skips, and clean VRAM unload.
- `tools/gs_refine/gs_refine/seeding.py` — Low-alpha hole detection, robust inverse-depth alignment to rendered expected depth, and world-space metric Gaussian seeding within `--max-splats`.
- `tools/gs_refine/gs_refine/optimize.py` — `gsplat` anti-aliased rasterizer wrapper (`RGB+ED`), warm-fit loop, progressive Difix distillation loop, and `DefaultStrategy` density control.
- `tools/gs_refine/gs_refine/export.py` — Full-SH binary 3DGS `.ply` writer and `--preview-dir` render/comparison/turntable/JSON export.
- `tools/gs_refine/gs_refine/cli.py` & `__main__.py` — CLI parser, CUDA/checkpoint validation, sequential 5-stage runner.
- `tools/gs_refine/tests/test_*.py` — Fast CPU unit tests (mocking GPU models) + opt-in `test_e2e_gpu.py` (`GS_REFINE_RUN_E2E=1`).

---

### Task 1: Subproject Scaffolding, Config Dataclasses & EXIF Image Prep

**Files:**
- Create: `tools/gs_refine/pyproject.toml`
- Create: `tools/gs_refine/gs_refine/__init__.py`
- Create: `tools/gs_refine/gs_refine/config.py`
- Create: `tools/gs_refine/gs_refine/image_io.py`
- Test: `tools/gs_refine/tests/test_config_and_io.py`

**Interfaces:**
- Consumes: none.
- Produces:
  - `RefineConfig` (frozen dataclass with all spec CLI defaults: `max_edge=1024`, `max_tilt_deg=20.0`, `rounds=2`, `views_per_round=12`, `warm_steps=500`, `round_steps=800`, `sh_degree=3`, `init_splats=300_000`, `max_splats=600_000`, `use_difix=True`, `border_outpaint=True`, `layered=False`, `focal_mm=None`, `lama_checkpoint=Path("../../models/big-lama.pt")`, `preview_dir=None`, `seed=42`).
  - `PreparedImage(rgb: NDArray[np.uint8], focal_px: float, orig_hw: tuple[int, int])`.
  - `CameraPose(world_to_cam: NDArray[np.float32], angle_deg: float, name: str)`.
  - `GeometryData(rgb: NDArray[np.uint8], points_3d: NDArray[np.float32], normals: NDArray[np.float32], valid_mask: NDArray[np.bool_], source_mask: NDArray[np.bool_], focal_px: float, pad: int)`.
  - `GaussianParams(means: torch.Tensor, quats: torch.Tensor, log_scales: torch.Tensor, opacity_logits: torch.Tensor, sh0: torch.Tensor, sh_n: torch.Tensor)`.
  - `NovelRender(pose: CameraPose, rgb: NDArray[np.uint8], depth: NDArray[np.float32], alpha: NDArray[np.float32], fixed_rgb: NDArray[np.uint8] | None = None)`.
  - `StageMetrics(stage: str, elapsed_s: float, peak_vram_mb: float)`.
  - `load_and_prepare_image(path: Path, max_edge: int, focal_mm: float | None = None) -> PreparedImage`.

- [ ] **Step 1: Create `tools/gs_refine/pyproject.toml` and verify isolated `uv sync` + prebuilt `gsplat` wheel**

Configure `tools/gs_refine/pyproject.toml` with `requires-python = ">=3.10,<3.11"`, explicit `pytorch-cu124` (`https://download.pytorch.org/whl/cu124`) and `gsplat-pt24cu124` (`https://docs.gsplat.studio/whl/pt24cu124`) indexes, `torch==2.4.1`, `torchvision==0.19.1`, `gsplat==1.5.3`, `diffusers==0.25.1`, `peft>=0.10,<0.14`, `accelerate>=0.27,<1`, `transformers>=4.38,<4.47`, `huggingface-hub>=0.23,<0.26`, `safetensors>=0.4,<1`, `moge @ git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8`, `einops`, `numpy<2`, `opencv-python-headless`, `pillow`, `plyfile`, `scipy`, `kornia>=0.7,<1`, `timm==1.0.20`, dev deps (`ruff`, `mypy`, `pytest`), `line-length = 80`, strict `mypy`, and `[project.scripts] gs-refine = "gs_refine.cli:main"`.

Run:
```powershell
uv --directory tools/gs_refine sync --python 3.10
uv --directory tools/gs_refine run python -c "import torch, gsplat, diffusers, peft; print(torch.__version__, torch.cuda.is_available(), gsplat.__version__, diffusers.__version__)"
```
Expected: Exit code `0`; prints `2.4.1+cu124 True 1.5.3 0.25.1` with zero source compilation.

- [ ] **Step 2: Write failing tests in `tools/gs_refine/tests/test_config_and_io.py` (covers RF-1)**

```python
def test_default_config_matches_spec() -> None:
    cfg = RefineConfig()
    assert cfg.max_edge == 1024
    assert cfg.max_tilt_deg == 20.0
    assert cfg.rounds == 2
    assert cfg.views_per_round == 12
    assert cfg.sh_degree == 3
    assert cfg.init_splats == 300_000
    assert cfg.max_splats == 600_000


def test_load_image_exif_transpose_and_multiple_of_8(tmp_path: Path) -> None:
    # Create a 605x301 landscape RGB JPEG with EXIF Orientation=6 (90 deg CW).
    # Verify transposed portrait dims are multiples of 8, <= 256, and focal_px scales cleanly.
    ...
    prepared = load_and_prepare_image(jpg_path, max_edge=256, focal_mm=50.0)
    h, w = prepared.rgb.shape[:2]
    assert h > w
    assert h % 8 == 0 and w % 8 == 0
    assert max(h, w) <= 256
    assert prepared.focal_px > 0.0


def test_load_image_rejects_non_positive_focal_mm(tmp_path: Path) -> None:
    ...
    with pytest.raises(ValueError, match="focal_mm"):
        load_and_prepare_image(png_path, max_edge=256, focal_mm=0.0)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_config_and_io.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 4: Implement `gs_refine/__init__.py`, `gs_refine/config.py`, and `gs_refine/image_io.py`**

Implement all frozen dataclasses in `config.py` and `load_and_prepare_image` in `image_io.py` (supports JPEG/PNG/WebP under 32 MP, applies `ImageOps.exif_transpose`, extracts EXIF 35mm focal tags `41989`/`37386` with 30mm fallback unless `focal_mm` override is provided, validates `focal_mm > 0`, resizes long edge to `max_edge` and rounds both sides down to nearest positive multiple of 8 with proportional `focal_px` scaling).

- [ ] **Step 5: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_config_and_io.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: All tests PASS; ruff and strict mypy report 0 errors.

- [ ] **Step 6: Commit**

```powershell
git add -- tools/gs_refine/pyproject.toml tools/gs_refine/uv.lock tools/gs_refine/gs_refine/__init__.py tools/gs_refine/gs_refine/config.py tools/gs_refine/gs_refine/image_io.py tools/gs_refine/tests/test_config_and_io.py
git commit -m "feat(gs-refine): scaffold isolated py310 subproject, config, and image IO"
```

---

### Task 2: Geometry Stage — MoGe-2 Metric Depth, Default LaMa Border Outpainting & Damped `1/Z` Extension

**Files:**
- Create: `tools/gs_refine/gs_refine/geom.py`
- Test: `tools/gs_refine/tests/test_geom.py`

**Interfaces:**
- Consumes: `PreparedImage`, `RefineConfig` from `gs_refine.config`.
- Produces:
  - `MogeGeometryModel`: `.predict(rgb: NDArray[np.uint8], focal_px: float, device: torch.device) -> tuple[NDArray[np.float32], NDArray[np.float32]]` and `.unload() -> None`.
  - `LamaOutpainter(checkpoint: Path)`: `.inpaint(rgb: NDArray[np.uint8], mask: NDArray[np.uint8], device: torch.device) -> NDArray[np.uint8]` and `.unload() -> None`.
  - `compute_border_pad(width: int, height: int, focal_px: float, max_tilt_deg: float) -> int`.
  - `extrapolate_border_geometry(points_3d: NDArray[np.float32], normals: NDArray[np.float32], focal_px: float, pad: int) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]`.
  - `prepare_scene_geometry(prepared: PreparedImage, config: RefineConfig, device: torch.device, moge: MogeGeometryModel | None = None, lama: LamaOutpainter | None = None) -> GeometryData`.

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_geom.py` (covers RF-2)**

```python
def test_extrapolate_border_geometry_sanitizes_non_finite_depth() -> None:
    pts = _planar_points(32, 48, z=2.0, focal=60.0)
    pts[5, 5, 2] = np.nan
    pts[6, 6, 2] = -1.0
    nrm = np.broadcast_to(np.array([0.0, 0.0, -1.0], np.float32), pts.shape).copy()
    ext_pts, ext_nrm, valid = extrapolate_border_geometry(pts, nrm, 60.0, pad=8)
    assert ext_pts.shape == (48, 64, 3)
    assert np.all(np.isfinite(ext_pts[valid]))
    assert np.all(ext_pts[valid, 2] > 0.0)
    assert not valid[8 + 5, 8 + 5]
    assert not valid[8 + 6, 8 + 6]


def test_prepare_scene_geometry_falls_back_when_lama_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = RefineConfig(
        border_outpaint=True,
        lama_checkpoint=tmp_path / "missing-lama.pt",
    )
    geom = prepare_scene_geometry(
        _dummy_prepared(32, 48), cfg, torch.device("cpu"), moge=_FakeMoge()
    )
    assert geom.pad == 0
    assert geom.rgb.shape[:2] == (32, 48)
    assert np.all(geom.source_mask)
    assert "big-lama" in caplog.text.lower() or "border" in caplog.text.lower()


def test_prepare_scene_geometry_outpaints_borders_when_available(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    cfg = RefineConfig(border_outpaint=True, lama_checkpoint=ckpt, max_tilt_deg=15.0)
    geom = prepare_scene_geometry(
        _dummy_prepared(64, 64),
        cfg,
        torch.device("cpu"),
        moge=_FakeMoge(),
        lama=_FakeLama(),
    )
    assert geom.pad > 0
    assert geom.rgb.shape[:2] == (64 + 2 * geom.pad, 64 + 2 * geom.pad)
    assert int(geom.source_mask.sum()) == 64 * 64
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_geom.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/geom.py`**

Implement `MogeGeometryModel` (`microsoft/moge-2-vitl-normal`, `fp16` on CUDA, explicit `.unload()` with `gc.collect()` + `torch.cuda.empty_cache()`), `LamaOutpainter` (TorchScript `big-lama.pt`, padded to multiple of 8, explicit `.unload()`), `compute_border_pad` (`ceil(focal_px * tan(radians(max_tilt_deg)) * 1.15)` capped at `0.35 * min(w, h)`), `extrapolate_border_geometry` (sanitizes NaN/Inf/`<= 1e-4` depths, separable damped `1/Z` edge-slope extrapolation on the 4 borders along exact pinhole rays + finite-difference unit normal recomputation on borders while preserving exact interior points/normals), optional `--layered` path (BiRefNet matte + LaMa behind-subject inpaint + second MoGe-2 pass + damped sparse Poisson `1/Z` hole stitching), and `prepare_scene_geometry` (logging a clear warning and setting `pad=0` if `lama_checkpoint` does not exist).

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_geom.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/geom.py tools/gs_refine/tests/test_geom.py
git commit -m "feat(gs-refine): add MoGe-2 geometry and default LaMa border outpainting"
```

---

### Task 3: Metric Gaussian Warm-Start & Full-SH Binary `.ply` Export

**Files:**
- Create: `tools/gs_refine/gs_refine/init.py`
- Create: `tools/gs_refine/gs_refine/export.py`
- Test: `tools/gs_refine/tests/test_init_and_export.py`

**Interfaces:**
- Consumes: `GeometryData`, `GaussianParams`, `RefineConfig` from `gs_refine.config`.
- Produces:
  - `rgb_to_sh0(srgb_01: torch.Tensor) -> torch.Tensor`.
  - `initialize_gaussians(geom: GeometryData, config: RefineConfig, device: torch.device) -> GaussianParams`.
  - `save_full_sh_ply(params: GaussianParams, output_path: Path, sh_degree: int) -> int` (returns count of valid exported vertices).

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_init_and_export.py` (covers RF-3)**

```python
def test_initialize_gaussians_respects_init_splats_and_sh_dims() -> None:
    geom = _synthetic_geom(64, 64)
    cfg = RefineConfig(init_splats=500, sh_degree=3)
    params = initialize_gaussians(geom, cfg, torch.device("cpu"))
    assert params.means.shape == (500, 3)
    assert params.quats.shape == (500, 4)
    assert params.log_scales.shape == (500, 3)
    assert params.opacity_logits.shape == (500,)
    assert params.sh0.shape == (500, 1, 3)
    assert params.sh_n.shape == (500, 15, 3)
    assert torch.allclose(params.sh_n, torch.zeros_like(params.sh_n))
    norms = torch.linalg.norm(params.quats, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_save_full_sh_ply_channel_major_and_filters_corrupt(tmp_path: Path) -> None:
    # Build 4 splats: 1 valid, 1 NaN mean, 1 opacity < 1/255, 1 extreme log_scale.
    # For valid splat, set distinct sh_n[0, k, c] = 100*c + k to verify channel-major layout:
    # f_rest_0..14 == R(k=0..14), f_rest_15..29 == G(k=0..14), f_rest_30..44 == B(k=0..14).
    ...
    out = tmp_path / "scene.ply"
    kept = save_full_sh_ply(params, out, sh_degree=3)
    assert kept == 1
    ply = PlyData.read(out)["vertex"]
    names = [p.name for p in ply.properties]
    assert "f_rest_0" in names and "f_rest_44" in names
    assert float(ply["f_rest_0"][0]) == pytest.approx(0.0)
    assert float(ply["f_rest_15"][0]) == pytest.approx(100.0)
    assert float(ply["f_rest_30"][0]) == pytest.approx(200.0)
    assert -12.0 <= float(ply["opacity"][0]) <= 12.0


def test_save_full_sh_ply_degree_zero_omits_f_rest(tmp_path: Path) -> None:
    ...
    kept = save_full_sh_ply(params_deg0, tmp_path / "dc.ply", sh_degree=0)
    assert kept > 0
    names = [p.name for p in PlyData.read(tmp_path / "dc.ply")["vertex"].properties]
    assert not any(n.startswith("f_rest_") for n in names)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_init_and_export.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/init.py` and `tools/gs_refine/gs_refine/export.py`**

- `init.py`: Lift valid metric `(x, y, z)` points directly in OpenCV camera space. Build tangent frame `[t1, t2, n]` from normals + view direction, compute half-pixel metric footprint `r_xy = z / (2 * focal_px) * 1.25` (scaled up by `sqrt(N_valid / init_splats)` when subsampling uniformly to `init_splats`), grazing stretch capped at `4.0`, normal thickness `0.15 * r_xy`, `log_scales = log(clamp(radii, 1e-6, 10.0))`, unit quaternions `(w, x, y, z)` via `scipy.spatial.transform.Rotation`, `opacity_logits = logit(0.9)`, `sh0 = (srgb_01 - 0.5) / sqrt(1 / (4 * pi))`, `sh_n = zeros((N, (sh_degree + 1)**2 - 1, 3))`.
- `export.py`: Filter non-finite rows, `log_scales` outside `[-14, 4]`, and `sigmoid(opacity_logits) < 1/255`. Normalize quaternions. Clamp `opacity` logits to `[-12.0, 12.0]`. Reshape `sh_n` from `(N, K, 3)` via `.transpose(1, 2).reshape(N, 3 * K)` so `f_rest` is exact Inria/SuperSplat channel-major `[R_0..K-1, G_0..K-1, B_0..K-1]`. Write binary `.ply` with `x, y, z, nx, ny, nz, f_dc_0..2, [f_rest_0..], opacity, scale_0..2, rot_0..3`.

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_init_and_export.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/init.py tools/gs_refine/gs_refine/export.py tools/gs_refine/tests/test_init_and_export.py
git commit -m "feat(gs-refine): add metric Gaussian warm-start and full-SH PLY exporter"
```

---

### Task 4: Orbit Camera Trajectories & Pure-PyTorch Differentiable Losses

**Files:**
- Create: `tools/gs_refine/gs_refine/cameras.py`
- Create: `tools/gs_refine/gs_refine/losses.py`
- Test: `tools/gs_refine/tests/test_cameras_and_losses.py`

**Interfaces:**
- Consumes: `CameraPose` from `gs_refine.config`.
- Produces:
  - `compute_pivot_depth(points_3d: NDArray[np.float32], valid_mask: NDArray[np.bool_]) -> float`.
  - `generate_orbit_poses(pivot_depth: float, angle_deg: float, num_views: int, round_idx: int) -> list[CameraPose]`.
  - `ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor` (inputs `(B, 3, H, W)` in `[0, 1]`).
  - `photometric_loss(pred: torch.Tensor, target: torch.Tensor, lambda_ssim: float = 0.2, mask: torch.Tensor | None = None) -> torch.Tensor`.
  - `depth_anchor_loss(rendered_depth: torch.Tensor, target_depth: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor`.
  - `scale_anisotropy_loss(log_scales: torch.Tensor, max_ratio: float = 10.0, max_scale: float = 0.5) -> torch.Tensor`.
  - `sh_regularization_loss(sh_n: torch.Tensor) -> torch.Tensor`.

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_cameras_and_losses.py` (covers RF-4)**

```python
def test_orbit_poses_target_pivot_and_stay_in_front_of_scene() -> None:
    poses = generate_orbit_poses(pivot_depth=0.25, angle_deg=20.0, num_views=12, round_idx=1)
    assert len(poses) == 12
    pivot = np.array([0.0, 0.0, 0.25, 1.0], dtype=np.float32)
    for pose in poses:
        w2c = pose.world_to_cam
        assert w2c.shape == (4, 4)
        assert np.linalg.det(w2c[:3, :3]) == pytest.approx(1.0, abs=1e-4)
        cam_pivot = w2c @ pivot
        assert cam_pivot[2] > 0.05  # Pivot strictly in front of camera
        assert abs(cam_pivot[0]) < 1e-4 and abs(cam_pivot[1]) < 1e-4


def test_ssim_and_photometric_losses_behave_correctly() -> None:
    img = torch.rand(1, 3, 32, 32)
    assert float(ssim_loss(img, img)) == pytest.approx(0.0, abs=1e-5)
    noisy = (img + 0.2).clamp(0.0, 1.0)
    assert float(photometric_loss(noisy, img)) > 0.05


def test_scale_anisotropy_and_sh_reg_penalize_outliers() -> None:
    spiky = torch.tensor([[0.0, -5.0, -5.0]], requires_grad=True)
    loss = scale_anisotropy_loss(spiky, max_ratio=5.0, max_scale=0.5)
    loss.backward()
    assert float(loss) > 0.0 and spiky.grad is not None
    sh_n = torch.ones((10, 15, 3))
    assert float(sh_regularization_loss(sh_n)) == pytest.approx(1.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_cameras_and_losses.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/cameras.py` and `tools/gs_refine/gs_refine/losses.py`**

- `cameras.py`: `compute_pivot_depth` takes median `z` of valid central 50% crop (clamped `>= 0.1`). `generate_orbit_poses` distributes `num_views` azimuth angles around an elliptical yaw (`±angle_deg`) / pitch (`±0.6 * angle_deg`) ring with subtle golden-angle phase offset per `round_idx` and safe radius `pivot_depth`, building right-handed OpenCV `world_to_cam` matrices (`+Z` looking at `(0, 0, pivot_depth)`, `+Y` down).
- `losses.py`: 11x11 separable Gaussian window pure-PyTorch SSIM (`C1=0.01^2, C2=0.03^2`), optional spatial weight mask for `photometric_loss`, Huber (`smooth_l1_loss`, `beta=0.05`) metric depth anchor, anisotropy ratio penalty `relu(s_max / s_min - max_ratio)` + oversize penalty `relu(s_max - max_scale)`, and mean-squared `sh_n` penalty.

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_cameras_and_losses.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/cameras.py tools/gs_refine/gs_refine/losses.py tools/gs_refine/tests/test_cameras_and_losses.py
git commit -m "feat(gs-refine): add orbit camera generator and pure-PyTorch 3DGS losses"
```

---

### Task 5: Self-Contained `nvidia/difix_ref` Single-Step View Refiner

**Files:**
- Create: `tools/gs_refine/gs_refine/difix.py`
- Test: `tools/gs_refine/tests/test_difix.py`

**Interfaces:**
- Consumes: `torch`, `diffusers==0.25.1`, `peft`, `transformers`, `huggingface_hub`.
- Produces:
  - `DifixRefiner(model_id: str = "nvidia/difix_ref", timestep: int = 199, prompt: str = "remove degradation")`:
    - `.load(device: torch.device) -> None`
    - `.refine(novel_rgb: NDArray[np.uint8], ref_rgb: NDArray[np.uint8], seed: int = 42) -> NDArray[np.uint8]`
    - `.unload() -> None`

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_difix.py`**

```python
def test_difix_refiner_forward_slices_skip_acts_and_returns_uint8() -> None:
    refiner = DifixRefiner()
    refiner._inject_components_for_test(_FakeDifixComponents())
    novel = np.full((64, 80, 3), 120, dtype=np.uint8)
    ref = np.full((64, 80, 3), 200, dtype=np.uint8)
    out = refiner.refine(novel, ref, seed=42)
    assert out.shape == (64, 80, 3)
    assert out.dtype == np.uint8
    assert refiner._components.vae.decoder.last_skip_batch_size == 1


def test_difix_refiner_unload_clears_components() -> None:
    refiner = DifixRefiner()
    refiner._inject_components_for_test(_FakeDifixComponents())
    refiner.unload()
    assert refiner._components is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_difix.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/difix.py`**

Download/resolve `nvidia/difix_ref` via `huggingface_hub.snapshot_download`. Load `<snap>/vae/autoencoder_kl.py` (`AutoencoderKL`) and `<snap>/unet/unet_2d_condition.py` (`UNet2DConditionModel`) via `importlib.util.spec_from_file_location`, alongside `DDPMScheduler`, `CLIPTokenizer`, `CLIPTextModel` in `torch.float16` on CUDA (or `float32` on CPU). Precompute text embeddings once for `"remove degradation"` duplicated to batch size `2`. In `.refine(novel_rgb, ref_rgb, seed)`: pad to multiple of 8 if needed, normalize `[novel, ref]` to `[-1, 1]` `(2, 3, H, W)`, encode with `vae.encode` (`scaling_factor * latent_dist.sample(generator)`), run 1 UNet + `scheduler.step` at `timesteps=[199]` (`guidance_scale=0.0`), slice `latents[:1]` and slice `[b[:1] for b in vae.encoder.current_down_blocks]` onto `vae.decoder.incoming_skip_acts`, decode, crop back to original `(H, W)`, denormalize to `uint8` `[0, 255]`. `.unload()` drops references + `gc.collect()` + `torch.cuda.empty_cache()`.

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_difix.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/difix.py tools/gs_refine/tests/test_difix.py
git commit -m "feat(gs-refine): add self-contained nvidia/difix_ref single-step refiner"
```

---

### Task 6: Inter-Round Depth-Lifted Disocclusion Hole Seeding

**Files:**
- Create: `tools/gs_refine/gs_refine/seeding.py`
- Test: `tools/gs_refine/tests/test_seeding.py`

**Interfaces:**
- Consumes: `GaussianParams`, `NovelRender`, `RefineConfig` from `gs_refine.config`; `MogeGeometryModel` from `gs_refine.geom`; `rgb_to_sh0` from `gs_refine.init`.
- Produces:
  - `detect_hole_mask(alpha: NDArray[np.float32], threshold: float = 0.5) -> NDArray[np.bool_]`.
  - `align_inverse_depth(moge_z: NDArray[np.float32], rendered_z: NDArray[np.float32], confident_mask: NDArray[np.bool_]) -> NDArray[np.float32] | None` (returns `None` when `< 5%` of pixels are confident).
  - `seed_hole_gaussians(renders: list[NovelRender], params: GaussianParams, focal_px: float, moge: MogeGeometryModel, config: RefineConfig, device: torch.device) -> tuple[GaussianParams, int]` (returns updated `GaussianParams` and number of newly seeded splats).

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_seeding.py` (covers RF-5)**

```python
def test_align_inverse_depth_recovers_affine_scale_shift() -> None:
    true_z = np.full((32, 32), 2.5, dtype=np.float32)
    true_z[:, 16:] = 5.0
    moge_z = 1.0 / (0.5 * (1.0 / true_z) + 0.1)
    conf = np.ones((32, 32), dtype=bool)
    aligned = align_inverse_depth(moge_z, true_z, conf)
    assert aligned is not None
    assert np.allclose(aligned, true_z, rtol=1e-2)


def test_align_inverse_depth_returns_none_when_too_few_confident_pixels() -> None:
    z = np.ones((20, 20), dtype=np.float32)
    conf = np.zeros((20, 20), dtype=bool)
    conf[0, :5] = True  # 1.25% < 5%
    assert align_inverse_depth(z, z, conf) is None


def test_seed_hole_gaussians_respects_max_splats_headroom() -> None:
    params = _dummy_params(n=95, sh_degree=3)
    cfg = RefineConfig(max_splats=100, sh_degree=3)
    updated, added = seed_hole_gaussians(
        [_dummy_novel_render_with_hole()],
        params,
        focal_px=50.0,
        moge=_FakeMoge(),
        config=cfg,
        device=torch.device("cpu"),
    )
    assert added <= 5
    assert updated.means.shape[0] <= 100
    assert updated.sh_n.shape[1] == 15
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_seeding.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/seeding.py`**

Compute hole mask `alpha < 0.5`; skip views with `< 0.5%` hole pixels or `fixed_rgb is None`. If any view qualifies and `headroom = max_splats - N > 0`, run MoGe-2 once across qualifying views (and unload immediately after). For each view, fit robust Huber/least-squares affine alignment `(a, b)` in `1/Z` (`1/z_aligned = a * (1/z_moge) + b`, requiring `>= 5%` confident pixels `alpha >= 0.85` and `a > 0`), clamp aligned depth to `[0.5 * min_conf_z, 2.0 * max_conf_z]`, unproject ONLY hole pixels via pinhole rays into camera space, transform points and normals into world metric space via `inv(pose.world_to_cam)`, build metric Gaussian attributes (`sh_n = 0`, `opacity_logits = logit(0.8)`), subsample evenly if candidates exceed `headroom`, and concatenate onto `params`.

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_seeding.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/seeding.py tools/gs_refine/tests/test_seeding.py
git commit -m "feat(gs-refine): add inter-round depth-lifted disocclusion hole seeding"
```

---

### Task 7: `gsplat` Anti-Aliased 3DGS Optimizer & Progressive Distillation Loop

**Files:**
- Create: `tools/gs_refine/gs_refine/optimize.py`
- Test: `tools/gs_refine/tests/test_optimize.py`

**Interfaces:**
- Consumes: `GaussianParams`, `GeometryData`, `CameraPose`, `NovelRender`, `RefineConfig` from `gs_refine.config`; losses from `gs_refine.losses`.
- Produces:
  - `RasterizerFn` protocol `(params, w2c, K, width, height, sh_degree) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` (returns `(rgb_hw3, depth_hw, alpha_hw)`).
  - `gsplat_rasterize(...)` implementing `gsplat.rasterization(..., rasterize_mode="antialiased", render_mode="RGB+ED", packed=False)`.
  - `render_novel_views(params: GaussianParams, poses: list[CameraPose], focal_px: float, image_hw: tuple[int, int], sh_degree: int, rasterizer: RasterizerFn = gsplat_rasterize) -> list[NovelRender]`.
  - `run_warm_fit(params: GaussianParams, geom: GeometryData, config: RefineConfig, rasterizer: RasterizerFn = gsplat_rasterize) -> tuple[GaussianParams, float]` (returns updated params and final source PSNR).
  - `run_distillation_round(params: GaussianParams, geom: GeometryData, novel_views: list[NovelRender], config: RefineConfig, round_idx: int, rasterizer: RasterizerFn = gsplat_rasterize) -> tuple[GaussianParams, float]`.

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_optimize.py`**

```python
def test_warm_fit_reduces_loss_with_mock_rasterizer() -> None:
    geom = _synthetic_geom(16, 16)
    params = initialize_gaussians(geom, RefineConfig(init_splats=64, sh_degree=1), torch.device("cpu"))
    cfg = RefineConfig(warm_steps=15, sh_degree=1, max_splats=128)
    updated, psnr = run_warm_fit(params, geom, cfg, rasterizer=_DifferentiableMockRasterizer())
    assert psnr > 15.0
    assert updated.means.shape[0] <= 128


def test_distillation_round_updates_higher_order_sh() -> None:
    geom = _synthetic_geom(16, 16)
    params = initialize_gaussians(geom, RefineConfig(init_splats=64, sh_degree=3), torch.device("cpu"))
    novel = [_dummy_fixed_novel_render(16, 16)]
    cfg = RefineConfig(round_steps=12, sh_degree=3, max_splats=128)
    updated, _ = run_distillation_round(
        params, geom, novel, cfg, round_idx=1, rasterizer=_DifferentiableMockRasterizer()
    )
    assert float(updated.sh_n.abs().max()) > 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_optimize.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `tools/gs_refine/gs_refine/optimize.py`**

Implement `gsplat_rasterize` using `gsplat.rasterization(means, quats, exp(log_scales), sigmoid(opacity_logits), cat([sh0, sh_n], dim=1), viewmats=w2c[None], Ks=K[None], width=width, height=height, sh_degree=sh_degree, rasterize_mode="antialiased", render_mode="RGB+ED")`. Use per-parameter Adam learning rates (`means`: `1.6e-4 * scene_scale` with exponential decay, `sh0`: `2.5e-3`, `sh_n`: `1.25e-4`, `opacity_logits`: `5e-2`, `log_scales`: `5e-3`, `quats`: `1e-3`). When running with real `gsplat` on CUDA, integrate `gsplat.DefaultStrategy` capped so densification pauses once `N >= config.max_splats`. In `run_distillation_round`, oversample the exact source photo (every 2nd step with `depth_anchor_loss` + full weight, never Difix-modified) and step active SH degree smoothly up to `config.sh_degree`, adding `0.005 * sh_regularization_loss(sh_n)`.

- [ ] **Step 4: Run tests + ruff + mypy**

Run:
```powershell
uv --directory tools/gs_refine run pytest tests/test_optimize.py -v
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
```
Expected: PASS; 0 lint/mypy errors.

- [ ] **Step 5: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/optimize.py tools/gs_refine/tests/test_optimize.py
git commit -m "feat(gs-refine): add gsplat anti-aliased optimizer and distillation loop"
```

---

### Task 8: CLI Orchestrator, Preview Diagnostics, Docs Sync & Live GPU E2E Verification

**Files:**
- Modify: `tools/gs_refine/gs_refine/export.py` (add `export_preview_artifacts`)
- Create: `tools/gs_refine/gs_refine/cli.py`
- Create: `tools/gs_refine/gs_refine/__main__.py`
- Test: `tools/gs_refine/tests/test_cli.py`
- Test: `tools/gs_refine/tests/test_e2e_gpu.py`
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, `README.md`

**Interfaces:**
- Consumes: all prior `gs_refine` modules (`config`, `image_io`, `geom`, `init`, `cameras`, `difix`, `seeding`, `optimize`, `export`).
- Produces:
  - `export_preview_artifacts(preview_dir: Path, renders: list[NovelRender], metrics: dict[str, object]) -> None` (writes novel PNGs, side-by-side raw-vs-Difix comparison strips, `metrics.json`, and optional `turntable.mp4` via `ffmpeg` if on `PATH`).
  - `parse_args(argv: list[str] | None = None) -> tuple[Path, Path, RefineConfig]`.
  - `run_pipeline(input_path: Path, output_ply: Path, config: RefineConfig) -> dict[str, object]`.
  - `main(argv: list[str] | None = None) -> int`.

- [ ] **Step 1: Write failing tests in `tools/gs_refine/tests/test_cli.py` and `tools/gs_refine/tests/test_e2e_gpu.py`**

```python
def test_parse_args_defaults_and_no_difix_override(tmp_path: Path) -> None:
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"stub")
    src, out, cfg = parse_args([str(img), "--no-difix", "--max-tilt", "15"])
    assert src == img
    assert out == tmp_path / "photo_3dgs.ply"
    assert cfg.use_difix is False
    assert cfg.sh_degree == 0  # Auto-defaults to 0 when --no-difix unless explicitly passed
    assert cfg.max_tilt_deg == 15.0


def test_main_fails_gracefully_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    img = tmp_path / "photo.png"
    img.write_bytes(b"stub")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code = main([str(img)])
    assert code != 0
    assert "cuda" in capsys.readouterr().err.lower()
```

Add `tools/gs_refine/tests/test_e2e_gpu.py` gated by `@pytest.mark.skipif(os.environ.get("GS_REFINE_RUN_E2E") != "1", reason="GPU E2E opt-in")` running both `--no-difix` and full `nvidia/difix_ref` modes on `../../web/assets/example.webp`, asserting source PSNR `>= 28.0` dB, finite `.ply` vertices, non-zero `f_rest` in full mode, and peak VRAM `< 15_500` MB.

- [ ] **Step 2: Run CLI unit tests to verify they fail**

Run: `uv --directory tools/gs_refine run pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `export_preview_artifacts`, `cli.py`, and `__main__.py`**

Wire Stages 1–5 sequentially in `run_pipeline`, recording wall time + `torch.cuda.max_memory_allocated()` per stage, calling `gc.collect()` + `torch.cuda.empty_cache()` between stages, skipping Stage 4 when `not config.use_difix`, writing the binary full-SH `.ply` atomically via `.ply.tmp` + `.replace()`, and invoking `export_preview_artifacts` when `config.preview_dir` is set.

- [ ] **Step 4: Run full `tools/gs_refine` quality gates (unit tests + ruff + mypy)**

Run:
```powershell
uv --directory tools/gs_refine run ruff format --check gs_refine tests
uv --directory tools/gs_refine run ruff check gs_refine tests
uv --directory tools/gs_refine run mypy gs_refine tests
uv --directory tools/gs_refine run pytest -v
```
Expected: All unit tests PASS, 1 skipped (`test_e2e_gpu.py`), 0 ruff/mypy errors.

- [ ] **Step 5: Run live GPU E2E verification on `web/assets/example.webp`**

Run:
```powershell
$env:GS_REFINE_RUN_E2E="1"; uv --directory tools/gs_refine run pytest tests/test_e2e_gpu.py -v -s; Remove-Item Env:GS_REFINE_RUN_E2E
```
Expected: PASS on RTX 4090 Laptop GPU; source PSNR >= 28 dB; peak VRAM < 15.5 GB; valid full-SH `.ply` with non-zero `f_rest_*`.

- [ ] **Step 6: Verify root Splat Studio non-regression & sync documentation (`AGENTS.md`)**

Update `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, and `README.md` with the new standalone `tools/gs_refine/` CLI tool, its isolated Python 3.10 setup, usage examples, and verified GPU E2E metrics. Refresh `Verified against:` lines.

Run root quality gates to prove zero breakage:
```powershell
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v
node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs tests/video_export.test.mjs
```
Expected: Every root Python and JS gate PASSES unchanged.

- [ ] **Step 7: Commit**

```powershell
git add -- tools/gs_refine/gs_refine/export.py tools/gs_refine/gs_refine/cli.py tools/gs_refine/gs_refine/__main__.py tools/gs_refine/tests/test_cli.py tools/gs_refine/tests/test_e2e_gpu.py docs/kb/ README.md
git commit -m "feat(gs-refine): wire standalone 3DGS refinement CLI, E2E test, and docs"
```
