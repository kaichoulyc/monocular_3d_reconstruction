# MoGe-3 Pure-PyTorch CPU/CUDA Sparse Refiner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `splat_studio/` default monocular geometry estimation from MoGe-2 to MoGe-3 (`microsoft/moge-3-vitl`) using a pure-PyTorch sparse 3D refiner that runs identically on CUDA and CPU with zero `FlexGEMM`/`Triton` dependencies.

**Architecture:** Keep the pinned `moge` package in `pyproject.toml` for the base `moge.model.v2.MoGeModel` (`remap_output="exp"`), add a self-contained `splat_studio/layered/moge3.py` implementing the 5-level `Sparse3DUNet` refiner (packed `int64` neighbor hashing, active-edge 3×3×3 submanifold convs, `torch.unique` mean pooling, cached-index nearest unpooling) and `MoGe3Model`, and update `ForegroundGeometryModel` in `splat_studio/layered/foreground.py` to default to MoGe-3 with `SPLAT_MOGE_VERSION` (`3` default | `2`) and `SPLAT_MOGE_REFINE_STEPS` (`0..3`, default `3`).

**Tech Stack:** Python 3.12 (`uv`), PyTorch 2.8, pinned `moge` (`07444410f1e33f402353b99d6ccd26bd31e469e8`), `utils3d`, `huggingface-hub`, `ruff`, strict `mypy`, `pytest`.

**Spec:** [2026-12-18-moge3-cpu-refiner-design.md](../specs/2026-12-18-moge3-cpu-refiner-design.md)

## Global Constraints

- Keep the pinned `moge` commit (`07444410f1e33f402353b99d6ccd26bd31e469e8`) in `pyproject.toml`; do NOT add `flex-gemm`, `triton`, or C++/CUDA build deps.
- Do NOT modify `desktop/`, `tools/export_desktop_onnx.py`, `desktop/installer/manifest.json`, or `tools/gs_refine/`.
- Keep `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"` exported in `splat_studio/layered/foreground.py`.
- Python style & quality rules (`AGENTS.md`): `uv run --no-sync`, PEP 8, max line length `80`, strict `mypy`, functions `<= 40` lines, `<= 5` parameters, max nesting depth `2`, cyclomatic complexity `<= 8`, branches `<= 10`, Google-style docstrings.
- Match upstream MoGe-3 FP32 safety: run `points_head` and `normal_head` output projections in FP32 even under CUDA FP16 autocast, and always run `voxelize` (`refiner_depth_resolution=256`) and residual `logz` updates in FP32.
- All code/test commits must keep `docs/kb/` and `README.md` synced (use `DOCS_SYNC_SKIP=1` only on intermediate TDD commits if needed, and complete full `docs/kb/` + `README.md` updates in Task 4).

## Review Focus

1. **Packed-key boundary wrap-around:** Voxels at `i=0`, `j=0`, `z=0` or upper grid bounds must never wrap into adjacent rows/columns during 3×3×3 neighbor lookup (`Task 1`).
2. **Negative `logz` & FP32 voxelization under FP16:** Close-range negative `logz` (`< 1 m`) and FP16 input tensors must produce non-negative `int32` `z_idx` quantized in FP32 without bin collapse/jitter (`Task 2`).
3. **Invalid environment variable values:** Invalid `SPLAT_MOGE_VERSION` (e.g. `"4"`, `"abc"`) or out-of-range `SPLAT_MOGE_REFINE_STEPS` (e.g. `"-1"`, `"9"`, `"foo"`) must raise `ValueError` (`Task 3`).
4. **Explicit `model_id` / MoGe-2 backward compatibility:** `MOGE_MODEL_ID` remains `"microsoft/moge-2-vitl-normal"`, and `SPLAT_MOGE_VERSION=2` or an explicit MoGe-2 `model_id` loads `moge.model.v2.MoGeModel` cleanly without constructing `Sparse3DUNet` (`Task 3`).
5. **Zero-step bypass & active-edge memory safety:** `refine_steps=0` skips `Sparse3DUNet` cleanly while returning valid `(points, normal)`, and `SubmanifoldConv3d` filters active neighbor edges (`valid = nb < M`, direct center tap) without allocating `[M, 27, C]` (`Task 1` & `Task 2`).

---

### Task 1: Pure-PyTorch Sparse 3D Primitives & `Sparse3DUNet`

**Files:**
- Create: `splat_studio/layered/moge3.py`
- Test: `tests/test_moge3_refiner.py`

**Interfaces:**
- Produces in `splat_studio/layered/moge3.py`:
  - `NeighborCache(neighbors: torch.Tensor, num_voxels: int)`
  - `PoolCache(coarse_coords: torch.Tensor, coarse_shape: torch.Size, inverse: torch.Tensor, counts: torch.Tensor)`
  - `build_neighbor_cache(coords: torch.Tensor, shape: torch.Size) -> NeighborCache`
  - `SubmanifoldConv3d(in_channels: int, out_channels: int, kernel_size: int = 3)` with `.weight` shape `(out_channels, 3, 3, 3, in_channels)` and `.bias` shape `(out_channels,)`
  - `SparseResBlock3d(channels: int, out_channels: int | None = None)`
  - `PoolDown(in_ch: int, out_ch: int, factor: int)`
  - `NearestUp(in_ch: int, out_ch: int, factor: int)`
  - `Sparse3DUNet(in_channels: int, out_channels: int, encoder_channels: int, model_channels: list[int], encoder_blocks_per_level: int | list[int], decoder_blocks_per_level: int | list[int], bottleneck_blocks: int = 1, downsample_factors: list[int] | None = None, encoder_downsample: int = 16)`
    - `forward(self, feats: torch.Tensor, coords: torch.Tensor, shape: torch.Size, encoder_feature: torch.Tensor) -> torch.Tensor`

- [ ] **Step 1: Write failing unit tests for sparse primitives, boundary safety, and `Sparse3DUNet`**

Create `tests/test_moge3_refiner.py` with tests:
- `test_submanifold_conv3d_matches_dense_conv3d_and_boundary_safety`:
  - Create a `shape = torch.Size([1, 4, 4, 4, 3])` dense grid containing boundary voxels at `(0, 0, 0)`, `(0, 0, 3)`, `(0, 3, 0)`, `(0, 3, 3)`, `(3, 3, 3)` and interior voxels `(1, 1, 1)`, `(1, 2, 1)`.
  - Run `SubmanifoldConv3d(3, 5)` on sparse `(feats, coords, shape)` and compare against `F.conv3d` (with `weight.permute(0, 4, 1, 2, 3)` and `padding=1`), asserting `torch.allclose(..., atol=1e-5)` at all active coordinates (verifying tap order `(di, dj, dz) in [-1, 0, 1]^3` and zero cross-border wrap-around).
  - Also assert `build_neighbor_cache` sets out-of-bounds neighbors to `num_voxels` (`M`) and center tap `13` to `arange(M)`.
- `test_pool_down_and_nearest_up_match_dense`:
  - Build a `[1, 4, 4, 4, 2]` sparse tensor, run `PoolDown(2, 4, factor=2)` then `NearestUp(4, 2, factor=2)` using cached `inverse` indices, and verify output shape/coords match skip coords and pooled features match manual group-mean + linear projection (`atol=1e-5`).
- `test_sparse_unet_strict_state_dict_and_zero_init`:
  - Construct `Sparse3DUNet(in_channels=3, out_channels=1, encoder_channels=8, model_channels=[4, 8], encoder_blocks_per_level=1, decoder_blocks_per_level=1, bottleneck_blocks=1, downsample_factors=[2], encoder_downsample=2)`.
  - Verify `init_weights()` zeroes `out_proj` and `conv2`, check expected `state_dict()` keys (`input_proj.weight`, `down_stages.0.0.conv1.weight`, `downsample_blocks.0.linear.weight`, `encoder_fuse.weight`, `fuse_proj.0.weight`, `fuse_proj.2.weight`, `bottleneck_stage.0.norm1.weight`, `upsample_blocks.0.linear.weight`, `up_stages.0.0.conv2.bias`, `out_proj.weight`), reload `load_state_dict(..., strict=True)`, run `forward(...)` on `[1, 4, 4, 3]` voxels with `encoder_feature` of shape `[1, 8, 2, 2]`, and assert output shape `(16, 1)` equals zeros (`atol=1e-6`).

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'splat_studio.layered.moge3'`.

- [ ] **Step 3: Implement sparse coordinate caching, `SubmanifoldConv3d`, `SparseResBlock3d`, `PoolDown`, `NearestUp`, and `Sparse3DUNet` in `splat_studio/layered/moge3.py`**

Key implementation details:
- Pack `(b, i, j, z)` into `int64` keys via mixed-radix strides `(H*W*Z, W*Z, Z, 1)` after clamping/verifying non-negative indices (`coords` shape `(M, 4)`). Sort keys once (`sort_order`) and keep `sorted_keys` + `sort_order`.
- In `build_neighbor_cache(coords, shape)`: compute 27 `(di, dj, dz)` offsets in `[-1, 0, 1]^3`, check `(0 <= ni < H) & (0 <= nj < W) & (0 <= nz < Z)` before packing query keys, binary-search via `torch.searchsorted`, verify exact key equality `sorted_keys[pos.clamp_max(M - 1)] == q_key`, and set misses to sentinel `M`.
- In `SubmanifoldConv3d.forward(feats, coords, shape, neighbor_cache)`: reshape `weight` `(Co, 27, Ci)`, seed `out = feats @ weight[:, 13, :].T + bias` (center tap `13`, no gather needed), then loop `tap in range(27)` skipping `13`, filtering `valid = nb < M`, and accumulating `out.index_add_(0, dst_idx, feats[src_idx] @ weight[:, tap, :].T)` — never allocating `[M, 27, C]`.
- In `PoolDown`: divide `(i, j, z)` by `factor`, `torch.unique(coarse_keys, sorted=True, return_inverse=True)` to get `unique_keys` and `inverse`, scatter-mean `feats` with `index_add_` + `counts`, apply `self.linear`, and return `PoolCache`.
- In `NearestUp`: apply `self.linear(feats)` then index `feats[pool_cache.inverse]` so upsampled coordinates and ordering match the skip connection identically.
- Keep `Sparse3DUNet` parameter/module names identical to upstream `Ruicheng/MoGe-3` (`input_proj`, `encoder_fuse`, `fuse_proj`, `down_stages`, `downsample_blocks`, `bottleneck_stage`, `upsample_blocks`, `up_stages`, `out_proj`). Keep all functions `<= 40` lines and cyclomatic complexity `<= 8`.

- [ ] **Step 4: Run tests and quality gates for Task 1**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py -v`
Expected: PASS (3/3).
Run: `uv run --no-sync ruff check splat_studio/layered/moge3.py tests/test_moge3_refiner.py; uv run --no-sync mypy splat_studio/layered/moge3.py tests/test_moge3_refiner.py`
Expected: PASS with zero lint/type errors.

- [ ] **Step 5: Commit Task 1**

Run (with `DOCS_SYNC_SKIP=1` for intermediate TDD commit):
```powershell
$env:DOCS_SYNC_SKIP="1"; git add -- splat_studio/layered/moge3.py tests/test_moge3_refiner.py; if ($LASTEXITCODE -eq 0) { git commit -m "feat(moge3): add pure-PyTorch sparse 3D U-Net refiner primitives" -- splat_studio/layered/moge3.py tests/test_moge3_refiner.py }
```

---

### Task 2: `MoGe3Model` Checkpoint Loader, Voxelizer & Inference

**Files:**
- Modify: `splat_studio/layered/moge3.py`
- Test: `tests/test_moge3_refiner.py`

**Interfaces:**
- Consumes: `Sparse3DUNet` from Task 1; `moge.model.v2.MoGeModel`, `moge.utils.geometry_torch` (`normalized_view_plane_uv`, `recover_focal_shift`), `utils3d.pt` (`intrinsics_from_focal_center`, `depth_map_to_point_map`), `huggingface_hub.hf_hub_download`.
- Produces in `splat_studio/layered/moge3.py`:
  - `MoGe3Model(nn.Module)`:
    - `__init__(self, base: MoGeModel, refiner: Sparse3DUNet | None, refiner_depth_resolution: float = 256.0)`
    - `@classmethod def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **hf_kwargs: Any) -> MoGe3Model`
    - `def voxelize(self, point_coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Size, torch.Tensor]`
    - `def forward(self, image: torch.Tensor, num_tokens: int, refine_steps: int = 3) -> dict[str, torch.Tensor]`
    - `@torch.inference_mode() def infer(self, image: torch.Tensor, *, num_tokens: int | None = None, resolution_level: int = 9, force_projection: bool = True, apply_mask: bool = True, fov_x: float | None = None, refine_steps: int = 3, use_fp16: bool = False) -> dict[str, torch.Tensor]`

- [ ] **Step 1: Write failing tests for `MoGe3Model` voxelization, zero-step bypass, refinement loop, and checkpoint loading**

Add to `tests/test_moge3_refiner.py`:
- `test_voxelize_forces_fp32_and_handles_negative_logz`:
  - Pass an FP16 `[1, 4, 4, 3]` `point_coord` tensor containing `logz` spanning `[-3.2, 4.5]` (including close-range `< 1 m` negative log-depths) into `MoGe3Model.voxelize`.
  - Assert `feats.dtype == torch.float32`, `logz.dtype == torch.float32`, `coords.dtype == torch.int32`, `coords[:, 3].min().item() == 0`, and adjacent `logz` differing by `1 / 256` map to distinct `z_idx` bins.
- `test_moge3_forward_zero_steps_skips_refiner_and_multistep_updates_logz`:
  - Build a tiny `MoGe3Model` with a mocked/tiny `base` (`MoGeModel` or stub with `encoder`, `neck`, `points_head`, `normal_head`, `mask_head`, `scale_head`, `remap_output="exp"`, `num_tokens_range=[16, 32]`) and a real tiny `Sparse3DUNet`.
  - Spy on `refiner.forward`: assert `refine_steps=0` invokes `refiner` `0` times and returns valid `points` and `normal`; assert `refine_steps=2` invokes `refiner` `2` times and shifts output depth relative to `refine_steps=0` when `out_proj.bias` is non-zero.
  - Assert `infer(..., fov_x=60.0, apply_mask=False, refine_steps=0)` returns `"points"` and `"normal"` with shapes `(H, W, 3)` and finite values.
- `test_moge3_from_pretrained_loads_local_checkpoint_strictly`:
  - Save a synthetic checkpoint `{"model_config": {...}, "model": {...}}` (base keys + `refiner.*` keys) to `tmp_path / "model.pt"` with `torch.save`.
  - Patch `MoGeModel` constructor / small config so it builds quickly on CPU, call `MoGe3Model.from_pretrained(tmp_path / "model.pt")`, and assert `refiner` weights load with `strict=True` and `eval()` mode is set.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py -v`
Expected: FAIL with `ImportError: cannot import name 'MoGe3Model'`.

- [ ] **Step 3: Implement `MoGe3Model` in `splat_studio/layered/moge3.py`**

Key implementation details:
- `from_pretrained`: resolve local path or `hf_hub_download(repo_id=..., repo_type="model", filename="model.pt", **hf_kwargs)`, load with `torch.load(checkpoint_path, map_location="cpu", weights_only=True)`, construct `MoGeModel` from base config keys (`encoder`, `neck`, `points_head`, `mask_head`, `normal_head`, `scale_head`, `num_tokens_range`, `remap_output="exp"`), load base weights (`{k: v for k, v in state.items() if not k.startswith("refiner.")}`, `strict=True`), construct `Sparse3DUNet(**config["refiner"])` if `"refiner"` in `config`, load refiner weights (`{k.removeprefix("refiner."): v ...}`, `strict=True`), and call `.eval()`.
- In `forward`:
  - Run `self.base.encoder` + 5-level `normalized_view_plane_uv` pyramid + `self.base.neck` (reusing `features[0]` as `refiner_feature` — encoder features + level-0 UV, 1026 channels for ViT-L).
  - Run `points_head` and `normal_head` final 1×1 output projection under `torch.autocast(device_type=device.type, dtype=torch.float32, enabled=True)` (matching upstream `fp32_output_projection=True`), plus `mask_head` and `scale_head`.
  - If `refine_steps > 0`: detach `refiner_feature`, convert `raw_coord` to `(B, H0, W0, 3)` float32 `(x/z, y/z, logz)`, run `refine_steps` iterations of `voxelize` + `self.refiner` + `logz + delta_logz`.
  - Bilinear-interpolate `coords` to `(img_h, img_w)`, apply `self.base._remap_points`, normalize `normal`, sigmoid `mask`, exp `metric_scale`.
- In `infer`:
  - Validate `refine_steps >= 0` (raise `ValueError` if negative or if `refine_steps > 0 and self.refiner is None`).
  - Handle `(3, H, W)` vs `(B, 3, H, W)`, `num_tokens` from `num_tokens_range` + `resolution_level`, CUDA FP16 autocast when `use_fp16=True`, FP32 `recover_focal_shift` (with known `fov_x` if supplied), `utils3d.pt.depth_map_to_point_map` when `force_projection=True`, `metric_scale` multiplication, and `apply_mask` filtering.

- [ ] **Step 4: Run tests and quality gates for Task 2**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py -v`
Expected: PASS (all tests in `test_moge3_refiner.py`).
Run: `uv run --no-sync ruff check splat_studio/layered/moge3.py tests/test_moge3_refiner.py; uv run --no-sync mypy splat_studio/layered/moge3.py tests/test_moge3_refiner.py`
Expected: PASS with zero lint/type errors.

- [ ] **Step 5: Commit Task 2**

Run (with `DOCS_SYNC_SKIP=1` for intermediate TDD commit):
```powershell
$env:DOCS_SYNC_SKIP="1"; git add -- splat_studio/layered/moge3.py tests/test_moge3_refiner.py; if ($LASTEXITCODE -eq 0) { git commit -m "feat(moge3): implement MoGe3Model loader, FP32 voxelizer, and infer" -- splat_studio/layered/moge3.py tests/test_moge3_refiner.py }
```

---

### Task 3: Wire MoGe-3 Default & Env-Var Controls into `ForegroundGeometryModel`

**Files:**
- Modify: `splat_studio/layered/foreground.py`
- Modify: `tests/test_moge3_refiner.py`
- Test: `tests/test_layered_foreground.py`, `tests/test_moge3_refiner.py`

**Interfaces:**
- Consumes: `MoGe3Model` from Task 2; `moge.model.v2.MoGeModel`.
- Produces in `splat_studio/layered/foreground.py`:
  - `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"` (preserved unchanged)
  - `MOGE3_MODEL_ID = "microsoft/moge-3-vitl"`
  - `resolve_moge_version(override: int | None = None) -> int` (reads `SPLAT_MOGE_VERSION`, default `3`, accepts `2` or `3`, else raises `ValueError`)
  - `resolve_moge_refine_steps(override: int | None = None) -> int` (reads `SPLAT_MOGE_REFINE_STEPS`, default `3`, accepts `0..3`, else raises `ValueError`)
  - `ForegroundGeometryModel(model_id: str | None = None, *, moge_version: int | None = None, refine_steps: int | None = None)` preserving `.predict(rgb, focal_px, device)` and `.unload()`

- [ ] **Step 1: Write failing tests for env-var resolution, default MoGe-3 dispatch, and MoGe-2 fallback**

Add to `tests/test_moge3_refiner.py`:
- `test_resolve_moge_env_vars_and_validation(monkeypatch)`:
  - Default (unset): `resolve_moge_version() == 3`, `resolve_moge_refine_steps() == 3`.
  - Valid overrides: `SPLAT_MOGE_VERSION="2"` -> `2`, `SPLAT_MOGE_REFINE_STEPS="0"` -> `0`, `"3"` -> `3`.
  - Invalid values: `SPLAT_MOGE_VERSION="4"` or `"abc"` raises `ValueError`; `SPLAT_MOGE_REFINE_STEPS="-1"`, `"4"`, `"foo"` raises `ValueError`.
- `test_foreground_geometry_model_defaults_to_moge3_and_forwards_refine_steps(monkeypatch)`:
  - Monkeypatch `MoGe3Model.from_pretrained` and `moge.model.v2.MoGeModel.from_pretrained` with lightweight fakes.
  - Default `ForegroundGeometryModel()` loads `MOGE3_MODEL_ID` (`"microsoft/moge-3-vitl"`) via `MoGe3Model.from_pretrained`, calls `.infer(..., fov_x=..., apply_mask=False, refine_steps=3, use_fp16=False)` on CPU, and returns `(points, normal)` float32 arrays.
  - With `SPLAT_MOGE_REFINE_STEPS="1"`, passes `refine_steps=1`.
  - With `SPLAT_MOGE_VERSION="2"`, loads `MOGE_MODEL_ID` (`"microsoft/moge-2-vitl-normal"`) via `v2.MoGeModel.from_pretrained` and does not pass `refine_steps`.
  - Explicit `ForegroundGeometryModel(MOGE_MODEL_ID)` when env unset preserves MoGe-2 compatibility (`v2.MoGeModel` or version `2` when `model_id == MOGE_MODEL_ID` and `moge_version is None`), and `MOGE_MODEL_ID == "microsoft/moge-2-vitl-normal"`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py -v`
Expected: FAIL with `ImportError: cannot import name 'MOGE3_MODEL_ID'`.

- [ ] **Step 3: Update `splat_studio/layered/foreground.py`**

Key implementation details:
- Keep `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"` and add `MOGE3_MODEL_ID = "microsoft/moge-3-vitl"`.
- Implement `resolve_moge_version` and `resolve_moge_refine_steps` using `os.environ.get(...)` with clear `ValueError` messages on invalid inputs.
- In `ForegroundGeometryModel.__init__`:
  - If `moge_version is None` and `model_id == MOGE_MODEL_ID`, resolve version as `2`; otherwise use `resolve_moge_version(moge_version)`.
  - Resolve `self._model_id = model_id or (MOGE3_MODEL_ID if self._version == 3 else MOGE_MODEL_ID)`.
  - Resolve `self._refine_steps = resolve_moge_refine_steps(refine_steps)`.
- In `_ensure_loaded` and `predict`: load `MoGe3Model` when `self._version == 3` and pass `refine_steps=self._refine_steps` to `model.infer(...)`; otherwise load `moge.model.v2.MoGeModel` and keep the existing v2 `infer(...)` call.

- [ ] **Step 4: Run unit tests and quality gates**

Run: `uv run --no-sync pytest tests/test_moge3_refiner.py tests/test_layered_foreground.py tests/test_layered_api.py tests/test_export_desktop_onnx.py -v`
Expected: PASS (all tests pass).
Run: `uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py; uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py; uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py`
Expected: PASS.

- [ ] **Step 5: Commit Task 3**

Run (with `DOCS_SYNC_SKIP=1` for intermediate TDD commit):
```powershell
$env:DOCS_SYNC_SKIP="1"; git add -- splat_studio/layered/foreground.py tests/test_moge3_refiner.py; if ($LASTEXITCODE -eq 0) { git commit -m "feat(foreground): default ForegroundGeometryModel to MoGe-3 with env knobs" -- splat_studio/layered/foreground.py tests/test_moge3_refiner.py }
```

---

### Task 4: Verification, Live GPU/CPU Probe & Documentation Sync

**Files:**
- Modify: `docs/kb/tools.md`
- Modify: `docs/kb/decisions.md`
- Modify: `docs/kb/run-history.md`
- Modify: `docs/kb/README.md`
- Modify: `README.md`

- [ ] **Step 1: Run full quality gates across the Python workspace**

Run:
```powershell
uv run --no-sync ruff format --check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync ruff check splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync mypy splat_studio tests tools/export_desktop_onnx.py
uv run --no-sync pytest -v
```
Expected: All format, lint, strict mypy, and pytest checks pass (only `test_layered_e2e.py` skipped when `SPLAT_RUN_E2E` is unset).

- [ ] **Step 2: Run live `microsoft/moge-3-vitl` probe on `web/assets/example.webp` (CUDA + CPU)**

Run a short `uv run --no-sync python -c ...` check (with `BypassSandbox: true` if `microsoft/moge-3-vitl` is not yet cached in HF cache) that loads `web/assets/example.webp` via `read_image`, runs `ForegroundGeometryModel.predict`:
1. On `cuda` (if available) with `refine_steps=3` and `refine_steps=0`.
2. On `cpu` with `refine_steps=3` and `refine_steps=0` (and optionally `SPLAT_MOGE_VERSION=2` for comparison).
Verify finite `points` and `normal` outputs, expected `(H, W, 3)` shapes, positive depths, unit normals, and record exact measured wall-clock timings. Also run `SPLAT_RUN_E2E=1 uv run --no-sync pytest tests/test_layered_e2e.py -v -s` if CUDA is present.

- [ ] **Step 3: Update `docs/kb/` and `README.md` with observed results and new MoGe-3 architecture**

Update:
- `docs/kb/tools.md`: document `splat_studio/layered/moge3.py` (`MoGe3Model`, `Sparse3DUNet`), `SPLAT_MOGE_VERSION`, `SPLAT_MOGE_REFINE_STEPS`, and `microsoft/moge-3-vitl` default (`desktop/` stays on MoGe-2 ONNX).
- `docs/kb/decisions.md`: add standing decision for MoGe-3 pure-PyTorch CPU/CUDA sparse refiner in `splat_studio/` without `FlexGEMM`/`Triton`.
- `docs/kb/run-history.md`: append a dated entry recording exact test counts, quality gates, and measured CUDA/CPU `microsoft/moge-3-vitl` probe timings on `web/assets/example.webp`.
- `docs/kb/README.md` & `README.md`: update user-facing MoGe-3 mention / env vars (`SPLAT_MOGE_VERSION`, `SPLAT_MOGE_REFINE_STEPS`) and refresh `Verified against: <commit>` in all updated `docs/kb/*.md` files.

- [ ] **Step 4: Re-verify docs-sync check and commit documentation updates**

Run:
```powershell
uv run --no-sync python scripts/check_docs_sync.py
git add -- docs/kb/README.md docs/kb/tools.md docs/kb/decisions.md docs/kb/run-history.md README.md
if ($LASTEXITCODE -eq 0) { git commit -m "docs: document MoGe-3 pure-PyTorch sparse refiner and verification" -- docs/kb/README.md docs/kb/tools.md docs/kb/decisions.md docs/kb/run-history.md README.md }
```
Expected: Clean working tree for all tracked files (`git status --short` shows only pre-existing untracked outputs if any).
