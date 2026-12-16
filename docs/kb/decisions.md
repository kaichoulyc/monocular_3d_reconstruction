# Standing Decisions

Verified against: `91b5d8c`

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
   - `ruff` (`line-length = 80`) and strict `mypy` are enforced on our maintained Python files (`tests/`), with `[[tool.mypy.overrides]]` silencing untyped upstream `sharp_studio.*` and `sharp.*` modules so upstream code is not churned unnecessarily.
