# MoGe-3 with Pure-PyTorch CPU/CUDA Sparse Refiner (`splat_studio/`)

Date: 2026-12-18
Status: Approved

## Intent & Why

Upgrade the Splat Studio Python web app (`splat_studio/`) from MoGe-2 (`microsoft/moge-2-vitl-normal`) to MoGe-3 (`microsoft/moge-3-vitl`) as the default monocular geometry estimator. MoGe-3 introduces a Self-Guided Sparse 3D Refiner (SSR) that lifts coarse 2D-decoded point maps onto a sparse log-depth voxel shell and refines them with 3D sparse convolutions, sharpening thin structures and silhouettes while avoiding 2D depth-bleed artifacts.

Upstream `microsoft/MoGe` v3 depends on `FlexGEMM` (Triton GPU kernels with no CPU fallback and no macOS wheels), which would break `uv sync --extra cpu` and CPU execution. Because MoGe-3's base model matches `moge.model.v2.MoGeModel` (`remap_output="exp"`) and its refiner (`~158 MB`) reduces to two index-table primitives, we can run the entire MoGe-3 pipeline natively in pure PyTorch across both CUDA and CPU with zero `FlexGEMM`/`Triton` dependencies.

## Goals

- Default `ForegroundGeometryModel` (`splat_studio/layered/foreground.py`) to MoGe-3 (`microsoft/moge-3-vitl`, 1.5 GB, `CC BY-NC-SA 4.0`).
- Implement MoGe-3's Self-Guided Sparse 3D Refiner (`Sparse3DUNet`, `model_channels=[32, 64, 128, 256, 512]`, `downsample_factors=[2, 2, 2, 2]`, 1 ResBlock/level, `encoder_channels=1026`, `refiner_depth_resolution=256`) in pure PyTorch running identically on CUDA and CPU:
  - Packed `int64` coordinate sorting + vectorized `torch.searchsorted` `[M, 27]` neighbor table with explicit coordinate bounds checking (no wrap-around) and per-level cache reuse across down, bottleneck, and up stages.
  - Active-edge 3×3×3 `SubmanifoldConv3d` (`weight` shape `(Co, 3, 3, 3, Ci)` matching `FlexGEMM` checkpoint layout) with direct center tap (`tap=13`) and `valid = nb < M` filtering so empty manifold slots are skipped and no `[M, 27, C]` tensor is materialized.
  - `PoolDown` (`torch.unique` on packed coarse `int64` keys + `index_add_` mean pooling) caching `inverse` parent indices for $O(1)$ `NearestUp` (`linear(feats)[inverse]`).
- Expose environment-variable controls:
  - `SPLAT_MOGE_VERSION`: `"3"` (default) or `"2"` (MoGe-2 fallback for A/B comparison).
  - `SPLAT_MOGE_REFINE_STEPS`: integer in `0..3` (default `3` on both CUDA and CPU for parity).
- Preserve `ForegroundGeometryModel.predict(rgb, focal_px, device)` and `unload()` signatures so `splat_studio/layered/pipeline.py` and `splat_studio/server.py` need no structural changes, and keep `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"` exported so `tools/export_desktop_onnx.py` stays untouched.

## Non-Goals

- No changes to the Rust desktop app (`desktop/`), `tools/export_desktop_onnx.py`, `desktop/installer/manifest.json`, or `tools/gs_refine/`.
- No web UI selector or new HTTP API endpoints for switching MoGe versions or refinement steps.
- No support for `microsoft/moge-3-vitg` (5.0 GB).

## Anti-Goals

- Never add `flex-gemm`, `triton`, or custom C++/CUDA build dependencies to `pyproject.toml`.
- Never break `uv sync --extra cpu`, `make quality`, or existing MoGe-2 ONNX export tests (`tests/test_export_desktop_onnx.py`).

## Constraints

- Keep the pinned `moge` commit (`07444410f1e33f402353b99d6ccd26bd31e469e8`) in `pyproject.toml` unchanged.
- Match upstream MoGe-3 (`Ruicheng/MoGe-3` `v3.py`, `sparse_unet.py`, `flex_sparse_blocks.py`, `conv_stack.py`):
  - Run `points_head` and `normal_head` output projections in FP32 even under CUDA FP16 autocast (`fp32_output_projection=True` behavior).
  - Always run `_voxelize` (`refiner_depth_resolution=256`) and residual `logz` updates in FP32 so 1/256 log-depth binning never jitters under FP16.
  - Resize refined `(x/z, y/z, logz)` before `_remap_points("exp")`, recover `(focal, shift)` via `recover_focal_shift` with known `fov_x`, project `depth_map_to_point_map`, and multiply by `metric_scale`.
- Follow `AGENTS.md`: `uv`, PEP 8, 80-char line length, strict `mypy`, functions `<= 40` lines, `<= 5` parameters, max nesting depth `2`, cyclomatic complexity `<= 8`, branches `<= 10`, Google-style docstrings, and `docs/kb/` + `README.md` sync in the code commit.

## Approaches Considered

- **Approach A (Chosen): Pure-PyTorch sparse 3D refiner in `splat_studio/layered/moge3.py`** — Keeps the pinned `moge` dependency for the base `MoGeModel(remap_output="exp")` and implements `Sparse3DUNet` + `MoGe3Model` in pure PyTorch. One code path, zero install risk, identical behavior on CUDA and CPU.
- **Approach B (Rejected): Pure-PyTorch + optional `FlexGEMM` CUDA fast path** — Adds two sparse conv backends to maintain and test plus Windows Triton fragility for minor single-photo latency gain.
- **Approach C (Rejected): ONNX Runtime split graphs in Python** — Introduces `onnxruntime`/`onnxruntime-gpu` CUDA/cuDNN version coupling into a pure-PyTorch Python backend and requires a separate ONNX export step.

## Architecture & Key Modules

1. **`splat_studio/layered/moge3.py` (new)**:
   - Coordinate packing & neighbor indexing (`NeighborCache`, `PoolCache`, `build_neighbor_cache`).
   - Sparse 3D U-Net primitives (`SubmanifoldConv3d`, `SparseResBlock3d`, `PoolDown`, `NearestUp`, `Sparse3DUNet`) matching upstream `refiner.*` `state_dict` keys exactly.
   - `MoGe3Model`: loads `microsoft/moge-3-vitl` `model.pt` (`weights_only=True`) into `moge.model.v2.MoGeModel` (base, `strict=True`) and `Sparse3DUNet` (`refiner.*`, `strict=True`); implements `voxelize`, `forward`, and `infer`.
2. **`splat_studio/layered/foreground.py` (modified)**:
   - Keeps `MOGE_MODEL_ID = "microsoft/moge-2-vitl-normal"`, adds `MOGE3_MODEL_ID = "microsoft/moge-3-vitl"`.
   - Adds `resolve_moge_version()` and `resolve_moge_refine_steps()` reading `SPLAT_MOGE_VERSION` and `SPLAT_MOGE_REFINE_STEPS` with strict validation.
   - Updates `ForegroundGeometryModel` to default to MoGe-3 and dispatch cleanly to `MoGe3Model` or `v2.MoGeModel`.
3. **Tests (`tests/test_moge3_refiner.py`, `tests/test_layered_foreground.py`)**:
   - Dense `F.conv3d` & `AvgPool3d` equivalence, packed-key boundary safety, FP32 voxelization with negative `logz`, zero-step bypass, strict checkpoint loading, env-var validation, and MoGe-2 fallback compatibility.
   - Live `web/assets/example.webp` smoke and timing check on CUDA and CPU (`refine_steps=3` and `refine_steps=0`).

## Left to the Builder

- Decompose helpers to satisfy line-length, parameter-count, nesting-depth, and cyclomatic-complexity rules.
- Verify exact `(di, dj, dz)` 3×3×3 tap ordering against `FlexGEMM`'s `(Co, 3, 3, 3, Ci)` weight layout and `F.conv3d`.
- Update `docs/kb/` and `README.md` alongside the implementation commit.
