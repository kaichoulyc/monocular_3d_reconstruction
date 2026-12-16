# Layered Subject Reconstruction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `Subject Focus (Layered)` reconstruction pipeline that segments and refines the main subject mask with an interactive Mask Preview pause, inpaints the background hole with LaMa, reconstructs the background with ML-SHARP and the foreground with MoGe-2 pixel-aligned 3D Gaussians, and merges both into the existing `.splat` preview and `.ply` export.

**Architecture:** Phase 1 runs high-res BiRefNet matting on upload and pauses in `awaiting_mask` while the frontend presents a 2D Mask Preview canvas (Overlay/Cutout, Add/Erase brush, Undo/Reset, edge grow/feather sliders, Switch to Full Scene). Phase 2 runs sequentially on the single-worker executor—offloading each model after its stage to keep peak VRAM under 12 GB—and converts MoGe-2 metric 3D points + surface normals into ML-SHARP's NDC-scaled `Gaussians3D` coordinate space (`x_ndc = X * 2*focal / (Z * width)`, `y_ndc = Y * 2*focal / (Z * height)`, `z_ndc = Z`) so `pack_scene` and `unproject_gaussians` `.ply` export work seamlessly on the merged `Gaussians3D`.

**Tech Stack:** Python 3.12 (`uv`), PyTorch 2.8.0 (`cu128`/`cpu`), BiRefNet (`transformers`), LaMa TorchScript (`big-lama.pt`), MoGe-2 (`moge`), FastAPI, React 19, Vite 6, WebGL 2, `ruff`, strict `mypy`, `pytest`, `node --test`.

**Spec:** `docs/superpowers/specs/2026-12-16-layered-subject-reconstruction-design.md`

## Global Constraints

- **Platform & Runtime**: Windows 10/11, Python `>=3.11,<3.13` (pinned 3.12 via `uv`), PyTorch `2.8.0` (`cu128` or `cpu`), Node `>=22`.
- **VRAM Budget**: Peak VRAM `< 12 GB` on 16 GB RTX 4090 Laptop via sequential stage execution and GPU offloading + `torch.cuda.empty_cache()` between stages.
- **No Custom C++/CUDA Extensions**: Pure PyTorch / Python wheels only; no `diff-gaussian-rasterization` or MSVC build requirements.
- **Upstream Preservation**: Do not modify `third_party/ml-sharp/` or RK3588 RKNN pipelines (`SHARP_BACKEND=rknn` forces `mode=full`).
- **Python Quality Rules (`AGENTS.md`)**: 80-char line length, `ruff format` + `ruff check`, strict `mypy` on `sharp_studio/layered/` and `tests/`, functions `<= 40` lines (target 10–25) with `<= 5` parameters (use dataclasses), max nesting depth 2, Google-style docstrings, no bare `except:`.
- **Documentation Sync Policy**: Update `docs/kb/` (`tools.md`, `decisions.md`, `run-history.md`, `README.md`) and `README.md` in the final commit alongside code/test changes.

## Review Focus

1. **Portrait against distant sky/backdrop**: `align_foreground_depth` must bias toward the nearest/lower boundary ring (25th percentile of valid `Z_bg_ring`) and clamp `scale` to `[0.5, 2.0]` when the ring is far behind the subject, plus enforce foreground-in-front-of-background margin.
2. **High-MP uploads (up to 32 MP)**: `predict_fg` caps working resolution at `1536` px long edge; `pack_layered_scene` downsamples excess foreground splats (>67% of `LIMIT`) spatially/uniformly (never by opacity, preserving hair edges) and scales `(sx, sy)` by `sqrt(len(fg) / fg_kept)` to prevent pinholes.
3. **Multiple paused jobs**: `awaiting_mask` jobs must NOT count against `MAX_ACTIVE = 3`; enforce a separate `MAX_PAUSED = 8` cap with 30-min (`1800` s) idle TTL and `DELETE /api/jobs/{id}` cleanup.
4. **Odd / non-multiple-of-8 image dimensions in LaMa**: `pad_to_multiple(..., multiple=8)` reflects borders before LaMa inference and `unpad_image` crops back to exact `(H, W)` so arbitrary aspect ratios never crash or shift pixels.
5. **No-edit reconstruction & Full Scene fallback**: `POST /api/jobs/{id}/reconstruct` without a new `mask` file reuses `{id}.mask.png`; `mode="full"` runs standard ML-SHARP on retained `{id}.upload` without requiring re-upload.

---

## File Structure

- **Create `sharp_studio/layered/__init__.py`**: Package exports for layered pipeline types and runner.
- **Create `sharp_studio/layered/matting.py`**: `MaskSettings`, `postprocess_mask`, `dilate_inpaint_mask`, `compute_coverage`, `is_no_subject`, `SubjectMattingModel` (lazy BiRefNet wrapper).
- **Create `sharp_studio/layered/inpaint.py`**: `pad_to_multiple`, `unpad_image`, `BackgroundInpainter` (lazy LaMa TorchScript wrapper).
- **Create `sharp_studio/layered/foreground.py`**: `ForegroundConfig`, `align_foreground_depth`, `decontaminate_edge_colors`, `normals_to_quaternions`, `lift_foreground_gaussians`, `ForegroundGeometryModel` (lazy MoGe-2 wrapper).
- **Create `sharp_studio/layered/merge.py`**: `merge_gaussians`, `pack_layered_scene` (67% foreground budget, spatial downsampling, back-to-front `.splat`).
- **Create `sharp_studio/layered/pipeline.py`**: `LayeredRunner` orchestrating Phase 1 (`segment_image`) and Phase 2 (`reconstruct_layered`) with VRAM offloading.
- **Modify `pyproject.toml`, `Makefile`, `run.ps1`**: Add layered dependencies, extend `PY_TARGETS` / `mypy` scoping to `sharp_studio/layered`, download `models/big-lama.pt` in `run.ps1` if missing.
- **Modify `sharp_studio/server.py`**: Add `mode` query param on `POST /api/jobs`, `GET /api/jobs/{id}/mask`, `POST /api/jobs/{id}/reconstruct`, `DELETE /api/jobs/{id}`, `MAX_PAUSED = 8`, `PAUSED_TTL = 1800`.
- **Create `web/mask_editor.js`**: Pure-JS 2D canvas mask editor state/rendering (Overlay/Cutout, Add/Erase brush, Undo/Reset, live edge grow/feather preview, export PNG blob).
- **Modify `web/workflow.js`, `web/app.js`, `frontend/src/main.jsx`, `frontend/src/styles.css`**: Mode toggle, Mask Preview UI controls, layered workflow stages, multi-photo paused state.
- **Create Tests**: `tests/test_layered_matting.py`, `tests/test_layered_inpaint.py`, `tests/test_layered_foreground.py`, `tests/test_layered_merge.py`, `tests/test_layered_api.py`, `tests/mask_editor.test.mjs`.
- **Modify Docs**: `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, `README.md`.

---

### Task 1: Dependencies, Quality Gate Scoping & Package Scaffold

**Files:**
- Modify: `pyproject.toml`
- Modify: `Makefile`
- Create: `sharp_studio/layered/__init__.py`
- Test: `tests/test_layered_matting.py` (smoke import check)

**Interfaces:**
- Produces: `sharp_studio.layered` package; `PY_TARGETS = tests sharp_studio/layered` in `Makefile`.

- [ ] **Step 1: Add layered dependencies and mypy/ruff scoping in `pyproject.toml` and `Makefile`**
  Add `"einops>=0.8,<1"`, `"moge @ git+https://github.com/microsoft/MoGe.git"`, `"opencv-python-headless>=4.10,<5"`, `"safetensors>=0.4,<1"`, `"transformers>=4.48,<5"` to `pyproject.toml` `dependencies`. Update `[[tool.mypy.overrides]]` so `sharp_studio.layered.*` is NOT ignored by `mypy` (keep `sharp_studio.model`, `sharp_studio.server`, `sharp_studio.rknn*`, `sharp.*` in the ignore list, plus `moge.*`, `cv2.*`, `transformers.*` `ignore_missing_imports = true`). Set `PY_TARGETS = tests sharp_studio/layered` in `Makefile`.

- [ ] **Step 2: Create `sharp_studio/layered/__init__.py`**
  Expose package docstring and `__all__: list[str] = []` (populated as submodules land).

- [ ] **Step 3: Verify quality gates run cleanly on empty package**
  Run: `uv run --no-sync ruff format --check sharp_studio/layered tests; uv run --no-sync ruff check sharp_studio/layered tests; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS (0 errors).

- [ ] **Step 4: Commit**
  ```powershell
  git add -- pyproject.toml Makefile sharp_studio/layered/__init__.py
  git commit -m "build: scaffold sharp_studio.layered and quality gates" -- pyproject.toml Makefile sharp_studio/layered/__init__.py
  ```

---

### Task 2: Mask Post-Processing & BiRefNet Matting

**Files:**
- Create: `sharp_studio/layered/matting.py`
- Create: `tests/test_layered_matting.py`

**Interfaces:**
- Consumes: `sharp_studio.layered`
- Produces:
  - `@dataclass(frozen=True) class MaskSettings`: `edge_grow: int = 0`, `edge_feather: int = 1`
  - `postprocess_mask(mask: np.ndarray, settings: MaskSettings) -> np.ndarray` (returns float32 `(H, W)` in `[0.0, 1.0]`)
  - `dilate_inpaint_mask(alpha: np.ndarray) -> np.ndarray` (returns uint8 `(H, W)` binary `{0, 255}` dilated by `clamp(round(max(H, W) * 0.01), 8, 32)` px from `alpha > 0.05`)
  - `compute_coverage(mask: np.ndarray) -> float`
  - `is_no_subject(mask: np.ndarray) -> bool` (`True` if coverage `< 0.01` or `> 0.95`)
  - `class SubjectMattingModel`: `predict(rgb: np.ndarray, device: torch.device) -> np.ndarray` (uint8 `(H, W)` alpha), `unload() -> None`

- [ ] **Step 1: Write failing tests in `tests/test_layered_matting.py`**
  - `test_postprocess_mask_grow_shrink_and_feather()`: 64x64 square mask; verify `edge_grow=2` increases foreground area, `edge_grow=-2` decreases it, `edge_feather=2` produces soft intermediate values in `(0.0, 1.0)`.
  - `test_dilate_inpaint_mask_scales_and_clamps()`: verify `alpha > 0.05` is dilated by `>= 8` px on 100x100 and `<= 32` px on 4000x4000.
  - `test_is_no_subject_bounds()`: verify all-zero mask (`0%`) and 98%-filled mask return `True`, while 25%-filled mask returns `False`.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `uv run --no-sync pytest tests/test_layered_matting.py -v`
  Expected: FAIL with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 3: Implement `sharp_studio/layered/matting.py`**
  Implement `MaskSettings` (clamping `edge_grow` to `[-10, 10]` and `edge_feather` to `[0, 10]`), OpenCV morphological dilation/erosion + Gaussian blur in `postprocess_mask`, scaled dilation in `dilate_inpaint_mask`, `compute_coverage`, `is_no_subject`, and `SubjectMattingModel` wrapping `ZhengPeng7/BiRefNet` via `transformers.AutoModelForImageSegmentation.from_pretrained(..., trust_remote_code=True)` with `1024x1024` resize + sigmoid output resized back to `(H, W)` and explicit `.to("cpu")` + `torch.cuda.empty_cache()` in `unload()`.

- [ ] **Step 4: Run tests and quality gates**
  Run: `uv run --no-sync pytest tests/test_layered_matting.py -v; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```powershell
  git add -- sharp_studio/layered/matting.py tests/test_layered_matting.py
  git commit -m "feat(layered): add mask post-processing and BiRefNet matting" -- sharp_studio/layered/matting.py tests/test_layered_matting.py
  ```

---

### Task 3: LaMa Background Inpainting

**Files:**
- Create: `sharp_studio/layered/inpaint.py`
- Create: `tests/test_layered_inpaint.py`
- Modify: `run.ps1` (download `models/big-lama.pt` when missing)

**Interfaces:**
- Consumes: `dilate_inpaint_mask` output `(H, W)` uint8 `{0, 255}`
- Produces:
  - `LAMA_CHECKPOINT = ROOT / "models/big-lama.pt"`
  - `pad_to_multiple(image: np.ndarray, multiple: int = 8) -> tuple[np.ndarray, tuple[int, int]]`
  - `unpad_image(image: np.ndarray, original_hw: tuple[int, int]) -> np.ndarray`
  - `class BackgroundInpainter`: `inpaint(rgb: np.ndarray, hole_mask: np.ndarray, device: torch.device) -> np.ndarray` (uint8 `(H, W, 3)`), `unload() -> None`

- [ ] **Step 1: Write failing tests in `tests/test_layered_inpaint.py`**
  - `test_pad_and_unpad_odd_dimensions()`: pass `(103, 127, 3)` and `(103, 127)` arrays to `pad_to_multiple(..., 8)`; assert padded H and W are multiples of 8, and `unpad_image` restores exact `(103, 127, 3)` values.
  - `test_background_inpainter_preserves_unmasked_pixels(tmp_path)`: mock `torch.jit.load` returning a dummy module outputting a constant image; verify `BackgroundInpainter.inpaint` preserves original `rgb` pixels where `hole_mask == 0` and uses the model output where `hole_mask > 0`.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `uv run --no-sync pytest tests/test_layered_inpaint.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `sharp_studio/layered/inpaint.py` and update `run.ps1`**
  Implement `pad_to_multiple` (reflect padding via `cv2.copyMakeBorder`), `unpad_image`, and `BackgroundInpainter` loading `big-lama.pt` via `torch.jit.load(..., map_location="cpu")` lazily, running at `<= 1536` px working resolution if larger and blending back into original `rgb` on the masked region, plus `unload()`. Update `run.ps1` to download `https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt` to `models/big-lama.pt` if missing or empty.

- [ ] **Step 4: Run tests and quality gates**
  Run: `uv run --no-sync pytest tests/test_layered_inpaint.py -v; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```powershell
  git add -- sharp_studio/layered/inpaint.py tests/test_layered_inpaint.py run.ps1
  git commit -m "feat(layered): add LaMa background inpainting and checkpoint setup" -- sharp_studio/layered/inpaint.py tests/test_layered_inpaint.py run.ps1
  ```

---

### Task 4: MoGe-2 Foreground Geometry, Depth Alignment & Oriented 3DGS Lifting

**Files:**
- Create: `sharp_studio/layered/foreground.py`
- Create: `tests/test_layered_foreground.py`

**Interfaces:**
- Consumes: `Gaussians3D` from `sharp.utils.gaussians` (via `sharp_studio.model.model_sources()`)
- Produces:
  - `@dataclass(frozen=True) class ForegroundConfig`: `max_long_edge: int = 1536`, `alpha_threshold: float = 0.02`, `radius_factor: float = 1.1`, `normal_thickness: float = 0.15`
  - `align_foreground_depth(fg_points: np.ndarray, alpha: np.ndarray, bg_depth_map: np.ndarray) -> np.ndarray`
  - `decontaminate_edge_colors(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray`
  - `normals_to_quaternions(normals: np.ndarray) -> np.ndarray` (`(N, 4)` `(w, x, y, z)` unit quaternions)
  - `lift_foreground_gaussians(...) -> Gaussians3D` (parameters: `rgb, alpha, points_3d, normals, focal_px, config`) — returns `Gaussians3D` in **ML-SHARP NDC-scaled space** (`mean_vectors` `(1, N, 3)`, `singular_values` `(1, N, 3)`, `quaternions` `(1, N, 4)`, `colors` `(1, N, 3)` linear RGB, `opacities` `(1, N)`)
  - `class ForegroundGeometryModel`: `predict(rgb: np.ndarray, focal_px: float, device: torch.device) -> tuple[np.ndarray, np.ndarray]` (`points_3d (H,W,3)`, `normals (H,W,3)`), `unload() -> None`

- [ ] **Step 1: Write failing tests in `tests/test_layered_foreground.py`**
  - `test_align_foreground_depth_distant_sky_guard()`: foreground `Z=1.5`, background ring has upper half at `Z=40.0` (sky) and lower half at `Z=1.8`; verify `align_foreground_depth` uses lower-25th percentile / clamps `scale` within `[0.5, 2.0]` rather than pushing subject to `40.0`.
  - `test_align_foreground_depth_in_front_of_background()`: foreground boundary overlaps slightly behind `bg_depth_map`; verify aligned foreground `Z` is strictly `<= bg_depth_map` at foreground pixels.
  - `test_normals_to_quaternions_unit_and_aligned()`: verify `(0, 0, 1)` normal yields identity `(1, 0, 0, 0)` and arbitrary normals yield unit-norm quaternions whose rotated `+Z` matches input normal.
  - `test_lift_foreground_gaussians_ndc_and_color()`: verify output shapes `(1, N, ...)`, `alpha >= 0.02` filtering, linear RGB conversion, and NDC-scaled `(X*2*focal/(Z*W), Y*2*focal/(Z*H), Z)` coordinates.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `uv run --no-sync pytest tests/test_layered_foreground.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `sharp_studio/layered/foreground.py`**
  Implement `ForegroundConfig`, `align_foreground_depth` (25th-percentile boundary ring ratio clamped to `[0.5, 2.0]` + per-pixel foreground-in-front margin), `decontaminate_edge_colors`, `normals_to_quaternions`, `lift_foreground_gaussians` (downsampling input grids to `config.max_long_edge` if needed, converting sRGB->linear RGB, computing NDC-scaled positions and scales), and `ForegroundGeometryModel` wrapping `Ruicheng/moge-2-vitl-normal` via `moge.model.v2.MoGeModel.from_pretrained(...)` + `unload()`.

- [ ] **Step 4: Run tests and quality gates**
  Run: `uv run --no-sync pytest tests/test_layered_foreground.py -v; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```powershell
  git add -- sharp_studio/layered/foreground.py tests/test_layered_foreground.py
  git commit -m "feat(layered): add MoGe-2 foreground geometry and 3DGS lifting" -- sharp_studio/layered/foreground.py tests/test_layered_foreground.py
  ```

---

### Task 5: Layer Merging, Reserved-Budget Packing & Layered Pipeline

**Files:**
- Create: `sharp_studio/layered/merge.py`
- Create: `sharp_studio/layered/pipeline.py`
- Create: `tests/test_layered_merge.py`

**Interfaces:**
- Consumes: `SubjectMattingModel`, `MaskSettings`, `postprocess_mask`, `dilate_inpaint_mask`, `is_no_subject` (`matting.py`); `BackgroundInpainter` (`inpaint.py`); `ForegroundGeometryModel`, `ForegroundConfig`, `align_foreground_depth`, `lift_foreground_gaussians` (`foreground.py`); `pack_scene`, `retain_gaussians`, `input_tensor`, `load_predictor`, `device_for` (`sharp_studio.model`)
- Produces:
  - `merge_gaussians(fg: Gaussians3D, bg: Gaussians3D) -> Gaussians3D`
  - `pack_layered_scene(fg: Gaussians3D, bg: Gaussians3D, output: Path, limit: int, camera_xy: tuple[float, float]) -> dict[str, Any]`
  - `class LayeredRunner`:
    - `segment(source: Path, mask_out: Path) -> dict[str, Any]` (`width`, `height`, `focal`, `coverage`, `no_subject_detected`)
    - `reconstruct(source: Path, mask_path: Path, splat_out: Path, settings: MaskSettings, sharp_predictor: Any, device: torch.device, limit: int, publish: Callable[[str, int], None], step: Callable[[str], None]) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_layered_merge.py`**
  - `test_pack_layered_scene_reserves_fg_budget_and_scales_radii(tmp_path)`: `fg` has 1,000 splats (including 200 low-opacity `0.1` hair splats) and `bg` has 1,000 splats; pack with `limit=600`. Assert total packed splats `== 600`, `fg` gets `~402` (`round(600 * 0.67)`), low-opacity hair splats are retained via spatial stride (not dropped by opacity), and packed `fg` in-plane scales are multiplied by `sqrt(1000 / 402)`.
  - `test_merge_gaussians_concatenates_for_ply()`: verify `merge_gaussians(fg, bg)` concatenates all 5 `Gaussians3D` tensors along dim 1.
  - `test_layered_runner_reconstruct_calls_stages_in_order(tmp_path)`: with mocked matting/inpaint/MoGe-2/ML-SHARP models, verify `reconstruct` invokes `inpaint`, `predict_bg`, `predict_fg`, `merge`, `pack`, writes `.splat` and `.pt`, and returns expected metadata dict.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `uv run --no-sync pytest tests/test_layered_merge.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `sharp_studio/layered/merge.py` and `sharp_studio/layered/pipeline.py`**
  In `merge.py`: implement `merge_gaussians` and `pack_layered_scene` (reserving `min(fg_count, round(limit * 0.67))` via deterministic spatial index stride + `sqrt(fg_count / fg_kept)` scale compensation on `(sx, sy)`, top-opacity selection for remaining `bg` budget, then delegating to `pack_scene` on the combined subset). In `pipeline.py`: implement `LayeredRunner` managing sequential model execution and calling `unload()` between stages (`segment` -> `inpaint` -> `predict_bg` -> `predict_fg` -> `merge` -> `pack`).

- [ ] **Step 4: Run tests and quality gates**
  Run: `uv run --no-sync pytest tests/test_layered_merge.py -v; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```powershell
  git add -- sharp_studio/layered/merge.py sharp_studio/layered/pipeline.py tests/test_layered_merge.py
  git commit -m "feat(layered): add layer merging, budget packing, and pipeline" -- sharp_studio/layered/merge.py sharp_studio/layered/pipeline.py tests/test_layered_merge.py
  ```

---

### Task 6: Two-Phase FastAPI Endpoints & Paused-Job Lifecycle

**Files:**
- Modify: `sharp_studio/server.py`
- Create: `tests/test_layered_api.py`

**Interfaces:**
- Consumes: `LayeredRunner`, `MaskSettings` (`sharp_studio.layered.pipeline`, `matting`)
- Produces:
  - `MAX_PAUSED = 8`, `PAUSED_TTL = 1800`
  - `POST /api/jobs?mode=layered|full` (defaults to `"layered"` when `BACKEND == "torch"`, forced `"full"` when `BACKEND == "rknn"`)
  - `GET /api/jobs/{identifier}/mask` (returns `{id}.mask.png` with `image/png`)
  - `POST /api/jobs/{identifier}/reconstruct` (multipart or JSON: optional `mask` PNG upload, `mode="layered"|"full"`, `edge_grow`, `edge_feather`)
  - `DELETE /api/jobs/{identifier}` (cancels paused job and deletes `{id}.upload`, `{id}.mask.png`, scene files)

- [ ] **Step 1: Write failing tests in `tests/test_layered_api.py`**
  - `test_layered_job_pauses_at_awaiting_mask_and_serves_mask(monkeypatch)`: mock `LayeredRunner.segment`; upload PNG to `POST /api/jobs?mode=layered`, poll until `phase == "awaiting_mask"`, verify `GET /api/jobs/{id}/mask` returns `200` `image/png`.
  - `test_paused_jobs_do_not_exhaust_max_active(monkeypatch)`: create 4 paused `awaiting_mask` jobs (`> MAX_ACTIVE = 3`) and verify all 4 succeed (`202`) while `MAX_PAUSED = 8` is enforced separately.
  - `test_reconstruct_without_mask_reuses_auto_mask_and_supports_full_fallback(monkeypatch)`: verify `POST /api/jobs/{id}/reconstruct` with JSON `{edge_grow: 1, edge_feather: 2}` reuses `{id}.mask.png` and reaches `ready`; verify another paused job with `mode="full"` runs `Runner.process` on `{id}.upload` without re-upload.
  - `test_delete_paused_job_cleans_up_files()`: verify `DELETE /api/jobs/{id}` returns `200` and removes job + temp files.

- [ ] **Step 2: Run tests to verify they fail**
  Run: `uv run --no-sync pytest tests/test_layered_api.py -v`
  Expected: FAIL (endpoints missing / `awaiting_mask` not implemented).

- [ ] **Step 3: Update `sharp_studio/server.py`**
  Add `MAX_PAUSED = 8`, `PAUSED_TTL = 1800`, `mode` parameter on `POST /api/jobs`, `segment_job` background task transitioning to `phase="awaiting_mask"`, `GET /api/jobs/{id}/mask`, `POST /api/jobs/{id}/reconstruct` (supporting both `multipart/form-data` with optional `mask` file and `application/json`), `DELETE /api/jobs/{id}`, and update `prune()` + `delete_scene_files()` to clean up `.upload` and `.mask.png` on expiry/completion.

- [ ] **Step 4: Run tests and quality gates**
  Run: `uv run --no-sync pytest tests/test_windows_compat.py tests/test_layered_api.py -v; uv run --no-sync mypy sharp_studio/layered tests`
  Expected: PASS.

- [ ] **Step 5: Commit**
  ```powershell
  git add -- sharp_studio/server.py tests/test_layered_api.py
  git commit -m "feat(server): add two-phase layered job endpoints and mask lifecycle" -- sharp_studio/server.py tests/test_layered_api.py
  ```

---

### Task 7: Frontend Mode Toggle, Mask Preview Editor, Workflow Stages & Docs Sync

**Files:**
- Create: `web/mask_editor.js`
- Create: `tests/mask_editor.test.mjs`
- Modify: `web/workflow.js`
- Modify: `web/app.js`
- Modify: `frontend/src/main.jsx`
- Modify: `frontend/src/styles.css`
- Modify: `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, `README.md`

**Interfaces:**
- Consumes: `GET /api/jobs/{id}/mask`, `POST /api/jobs/{id}/reconstruct`, `DELETE /api/jobs/{id}`, `POST /api/jobs?mode=layered|full`
- Produces:
  - `MaskEditor` class in `web/mask_editor.js` (`load(photoImg, maskImg)`, `setTool("add"|"erase")`, `setBrushSize(px)`, `setView("overlay"|"cutout")`, `setEdgeParams(grow, feather)`, `undo()`, `reset()`, `isDirty()`, `exportMaskBlob()`)
  - `Workflow.configure(backend, mode)` in `web/workflow.js` supporting `"layered"` stages (`upload`, `queue`, `segment`, `inpaint`, `predict_bg`, `predict_fg`, `merge`, `pack`, `preview`)

- [ ] **Step 1: Write failing JS unit tests in `tests/mask_editor.test.mjs`**
  Test pure helper logic exported from `web/mask_editor.js`: `applyBrushStroke` (Add sets alpha=255, Erase sets alpha=0 within radius), `undo` restores prior buffer, `reset` restores initial auto-mask and clears `isDirty()`, and `clampEdgeParams` clamps `grow` to `[-10, 10]` and `feather` to `[0, 10]`.

- [ ] **Step 2: Run JS tests to verify they fail**
  Run: `node --test tests/mask_editor.test.mjs`
  Expected: FAIL (`Cannot find module '../web/mask_editor.js'`).

- [ ] **Step 3: Implement `web/mask_editor.js`, update `web/workflow.js`, `web/app.js`, `frontend/src/main.jsx`, `frontend/src/styles.css`**
  - `web/mask_editor.js`: 2D canvas editor with `Overlay` / `Cutout` rendering, `Add` / `Erase` brush + size, `Undo` stack, `Reset`, live edge grow/feather preview, and `exportMaskBlob()`.
  - `frontend/src/main.jsx` & `styles.css`: `Subject Focus` / `Full Scene` mode toggle in Source card; Mask Preview toolbar & canvas in Preview card when `phase === "awaiting_mask"` (`Overlay`/`Cutout`, `Add`/`Erase`, brush size, `Undo`, `Reset`, `Edge grow`, `Edge softness`, `Switch to Full Scene`, `Reconstruct 3D`, plus `no_subject_detected` alert).
  - `web/workflow.js` & `web/app.js`: Layered workflow stages, polling `awaiting_mask`, per-photo paused mask state in `sources`, and `Reconstruct 3D` / `Switch to Full Scene` API calls.

- [ ] **Step 4: Build frontend, run all JS & Python quality gates**
  Run:
  ```powershell
  node --test tests/viewer_zoom.test.mjs tests/mask_editor.test.mjs
  .\run.ps1 -SetupOnly
  uv run --no-sync ruff format --check sharp_studio/layered tests
  uv run --no-sync ruff check sharp_studio/layered tests
  uv run --no-sync mypy sharp_studio/layered tests
  uv run --no-sync pytest -v
  ```
  Expected: All JS tests, frontend build, ruff, mypy, and pytest pass.

- [ ] **Step 5: Update `docs/kb/` and `README.md` per Documentation Sync Policy**
  Update `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, and `README.md` with the new layered pipeline, API endpoints, `big-lama.pt` / BiRefNet / MoGe-2 stack, and `Verified against` commit.

- [ ] **Step 6: Commit**
  ```powershell
  git add -- web/ frontend/ tests/mask_editor.test.mjs docs/kb/ README.md
  git commit -m "feat(ui): add layered mode toggle and mask preview editor" -- web/ frontend/ tests/mask_editor.test.mjs docs/kb/ README.md
  ```
