# Standing Decisions

Verified against: `7242a43`

1. **Git remote layout**:
   - `origin` points to `https://github.com/kaichoulyc/monocular_gausian_splatting.git`.
   - `upstream` points to `https://github.com/Hanzo-Huang/sharp-studio-rk3588.git`.
   - `AGENTS.md` is committed on `main` ahead of `upstream/main`.

2. **`uv` dependency management with mutually exclusive PyTorch extras**:
   - `pyproject.toml` defines `cu128` and `cpu` optional extras backed by explicit `pytorch-cu128` and `pytorch-cpu` indexes and marked conflicting under `[tool.uv]`.
   - `requires-python = ">=3.11,<3.13"` aligns with upstream `torch==2.8.0`, `torchvision==0.23.0`, and `onnx==1.18.0` wheel availability; `run.ps1` pins `--python 3.12`.

3. **Full PyTorch backend on Windows (`SHARP_BACKEND=torch`)**:
   - Windows runs the full Apple ML-SHARP checkpoint (`models/sharp_2572gikvuh.pt`) directly on CUDA or CPU instead of RKNN NPU stages.
   - Upstream RK3588 files (`run.sh`, `sharp_studio/rknn*.py`, `tools/*.py`, `Dockerfile.compiler`) and `third_party/ml-sharp/` are preserved unmodified.

4. **Windows-specific runtime guards**:
   - `sharp_studio/server.py` explicitly registers `.js`, `.mjs`, and `.css` MIME types so Windows registry defaults do not serve ES modules as `text/plain`.
   - `TemporaryDirectory` uses `ignore_cleanup_errors=True` to avoid Windows file-lock `PermissionError` on server shutdown.
   - `sharp_studio/model.py` wraps `torch.load(..., mmap=True)` in `_load_weights()` with an automatic `mmap=False` fallback on `(OSError, RuntimeError)`.
   - `run.ps1` uses `$BindHost` instead of `$Host` to avoid colliding with PowerShell's read-only `$Host` automatic variable, and prefers `curl.exe` over `Invoke-WebRequest` for large checkpoint downloads.

5. **Quality gate scoping**:
   - `ruff` (`line-length = 80`) and strict `mypy` are enforced on our maintained Python files (`tests/`, `.agents/scripts/check_docs_sync.py`), with `[[tool.mypy.overrides]]` silencing untyped upstream `sharp_studio.*` and `sharp.*` modules so upstream code is not churned unnecessarily.

6. **3D viewer zoom & pan model**:
   - Uses cursor-anchored lens zoom (`0.5x`–`4.0x`) + 2D screen-space pan (right-drag, middle-drag, `Shift`+left-drag, two-finger pinch/pan) rather than full 3D camera dolly, avoiding single-photo occlusion holes while keeping left-drag for 3D depth parallax.

7. **Documentation sync enforcement**:
   - `AGENTS.md` requires updating `docs/kb/` (and `README.md` when user-facing) in the same commit as code/test changes, enforced automatically by `.agents/hooks.json` + `.agents/scripts/check_docs_sync.py` (`DOCS_SYNC_SKIP=1` for purely internal refactors).

8. **Layered Subject Reconstruction (`Subject Focus` mode)**:
   - Uses a two-phase pipeline (`awaiting_mask` pause after BiRefNet matting, then sequential LaMa inpainting, ML-SHARP background, MoGe-2 foreground lifting, and NDC-space `Gaussians3D` merge) with explicit model offloading + `torch.cuda.empty_cache()` between stages to keep peak VRAM under 12 GB on a 16 GB RTX 4090 Laptop GPU without custom C++/CUDA extensions.
   - `SHARP_BACKEND=rknn` forces `mode=full` so upstream RK3588 NPU pipelines remain unchanged.
