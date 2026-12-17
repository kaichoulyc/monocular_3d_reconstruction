# Standing Decisions

Verified against: `ba4d7b4`

1. **Pure MoGe-2 + Self-Contained Gaussian Math (`Splat Studio`)**:
   - All Apple ML-SHARP checkpoints/sources (`third_party/ml-sharp/`), RK3588/RKNN NPU tooling (`tools/`, `rknn*.py`, `Dockerfile.compiler`, `run.sh`), and `push_bg_behind` ("move background to back") options were removed.
   - 3D Gaussian math (`Gaussians3D`, quaternion/covariance transforms, unprojection, binary `.ply` export) lives directly in `splat_studio/gaussians.py` under strict `mypy`.

2. **`uv` dependency management with mutually exclusive PyTorch extras**:
   - `pyproject.toml` defines `cu128` and `cpu` optional extras backed by explicit `pytorch-cu128` and `pytorch-cpu` indexes and marked conflicting under `[tool.uv]`.
   - `requires-python = ">=3.11,<3.13"` aligns with `torch==2.8.0` and `torchvision==0.23.0` wheel availability; `run.ps1` pins `--python 3.12`.

3. **Windows-specific runtime guards**:
   - `splat_studio/server.py` explicitly registers `.js`, `.mjs`, and `.css` MIME types so Windows registry defaults do not serve ES modules as `text/plain`.
   - `TemporaryDirectory` uses `ignore_cleanup_errors=True` to avoid Windows file-lock `PermissionError` on server shutdown and during temp video conversion cleanup.
   - `run.ps1` uses `$BindHost` instead of `$Host` to avoid colliding with PowerShell's read-only `$Host` automatic variable, and prefers `curl.exe` over `Invoke-WebRequest` for downloading `big-lama.pt`.

4. **Quality gate scoping**:
   - `ruff` (`line-length = 80`) and strict `mypy` are enforced across `splat_studio/` and `tests/` (with only `splat_studio.server` route wrappers ignored for untyped FastAPI handlers).

5. **3D viewer zoom, pan, and video export**:
   - Uses cursor-anchored lens zoom (`0.5x`–`4.0x`) + 2D screen-space pan (right-drag, middle-drag, `Shift`+left-drag, two-finger pinch/pan) alongside bounded `9°` tilt parallax backed by tilt-matched border outpainting.
   - Video export guarantees H.264 `.mp4` across browsers using WebCodecs + `mp4-muxer`, native `MediaRecorder` MP4, or server-side `ffmpeg` conversion (`/api/video/mp4`).

6. **Documentation sync enforcement**:
   - `AGENTS.md` requires updating `docs/kb/` (and `README.md` when user-facing) in the same commit as code/test changes, enforced automatically by `.agents/hooks.json` + `.agents/scripts/check_docs_sync.py` (`DOCS_SYNC_SKIP=1` for purely internal refactors).

7. **Layered & Full-Scene MoGe-2 Architecture**:
   - **Subject Focus** (`mode="layered"`) pauses at `awaiting_mask` after BiRefNet matting, then runs sequential LaMa inpainting/outpainting, two-pass MoGe-2 geometry + inverse-depth alignment (`bg_align.py`), in-hole occlusion protection (`push_in_hole_bg_behind_fg`), native-budget FG lifting, and `.splat` / `.pt` packing with explicit CUDA cache clears between stages.
   - **Full Scene** (`mode="full"`) runs single-pass MoGe-2 with optional tilt-aware LaMa border outpainting via `LayeredRunner.reconstruct_full`.

8. **Isolated Python 3.10 Subproject for `gs-refine` (`tools/gs_refine/`)**:
   - Kept 100% isolated from root `pyproject.toml` / `uv.lock` / `splat_studio/` so `gsplat==1.5.3` (`pt24cu124` prebuilt `cp310-win_amd64` wheel on PyTorch `2.4.1+cu124`), `diffusers==0.25.1` + `peft`, and `setuptools>=68` (imported by `gsplat.cuda._backend`) run on Windows with zero local CUDA/MSVC compilation.
   - Uses pure-PyTorch 11x11 Gaussian SSIM (`gs_refine/losses.py`) instead of native `fused-ssim`, and self-hosts `nvidia/difix_ref` (`gs_refine/difix.py`) directly from HF components (`AutoencoderKL` with sliced VAE skip acts + `UNet2DConditionModel`) since `pipeline_difix.py` is not shipped on Hugging Face.
   - Runs end-to-end in metric OpenCV camera space (`+X` right, `+Y` down, `+Z` forward), unloads heavy models with `gc.collect()` + `torch.cuda.empty_cache()` between stages to fit comfortably inside 16 GB VRAM, anchors the unperturbed source photo in RGB and metric depth, and auto-defaults `--sh-degree 0` when `--no-difix` is passed without an explicit `--sh-degree`.
