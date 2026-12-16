# Layered Subject Reconstruction Design

- **Date**: 2026-12-16
- **Status**: Draft — Pending Approval

## Intent & Why

SHARP Studio currently sends the entire photo as-is into Apple ML-SHARP (`models/sharp_2572gikvuh.pt`), which causes two major issues on portrait and people photos:

1. **Loss of facial likeness and fine detail**: ML-SHARP predicts Gaussian splat colors and geometry through a neural decoder, which softens eyes, skin texture, hair, and facial proportions so the reconstructed person starts resembling themselves less.
2. **Background interference and edge tearing**: Unwanted background competes for the 600k preview splat budget (`SHARP_VIEW_SPLATS`), and slight camera rotation reveals stretched/ghosted splats around the subject's silhouette.

The goal of this iteration is **small-rotation 3D depth parallax** (roughly ±10–15° tilt/orbit) where the **person remains sharp and unmistakably looks like themselves**, while the **background still provides a natural sense of 3D depth** behind them—laying the foundation for a future looping short-video export.

## Goals, Non-Goals, and Anti-Goals

### Goals
- **High-resolution subject segmentation & edge matting**: Automatically segment the primary subject (person) and refine fine edges such as hair strands.
- **Interactive Mask Preview / Pause step**: Pause after segmentation so the user can inspect the mask (overlay or cutout view), paint Add/Erase corrections with an adjustable brush (with Undo/Reset), tune edge grow/shrink and softness sliders, switch to Full Scene if preferred, and trigger 3D reconstruction.
- **Background hole-filling**: Cut out the confirmed subject and inpaint the missing region in the background image cleanly.
- **Separate layered reconstruction**:
  - Reconstruct the inpainted background with **ML-SHARP** for smooth, continuous background depth with no occlusion holes behind the subject.
  - Reconstruct the foreground subject with a **pixel-faithful metric geometry model** (**MoGe-2**, with **Apple Depth Pro** as a documented fallback) that lifts exact original photo pixels and alpha matte into oriented 3D Gaussian splats.
- **Camera-space alignment & export parity**: Align foreground and background depth scales into the same camera space, merge them into a unified `.splat` preview (preserving `.ply` export parity), and display the result in the existing WebGL 2 viewer.
- **Mode selection & safe fallback**: Provide a `Subject Focus (Layered)` default mode and a `Full Scene (ML-SHARP)` mode, with automatic detection when no clear subject is segmented (`<1%` or `>95%` coverage).

### Non-Goals
- **Looping video export** (MP4/WebM camera trajectory): Deferred to a later iteration after layered reconstruction quality is verified.
- **Wide-angle (30°–360°) human reconstruction or pose animation**: Out of scope for this iteration.
- **RK3588 NPU/RKNN layered pipeline**: Layered mode targets `SHARP_BACKEND=torch` (CUDA/CPU); RKNN continues to run `Full Scene` mode only.
- **Modifying `third_party/ml-sharp/`**: Upstream Apple ML-SHARP source remains unmodified.

### Anti-Goals
- No generative face re-synthesis or hallucination that alters the person's identity.
- No regression to existing `Full Scene` mode, 3D viewer zoom/pan (`0.5x`–`4.0x`), or `.ply` export.
- No dependency on custom Windows C++/CUDA extensions (such as `diff-gaussian-rasterization`) that complicate `uv` installation on Windows.

## Constraints

- **Platform & Runtime**: Windows 10/11, Python 3.12 via `uv`, PyTorch 2.8.0 (`cu128` or `cpu`), FastAPI + Uvicorn backend, React 19 + Vite 6 + WebGL 2 frontend.
- **VRAM Budget**: Target GPU is NVIDIA RTX 4090 Laptop (16 GB VRAM). Peak VRAM must stay safely under ~12 GB by running each stage sequentially, moving inactive models off GPU (or unloading/clearing CUDA cache between stages), and never holding BiRefNet, LaMa, ML-SHARP, and MoGe-2 on GPU simultaneously.
- **Code Quality & Sync**: All new Python code must follow `AGENTS.md` (80-char line length, `ruff`, strict `mypy`, small single-purpose functions, Google-style docstrings) and update `docs/kb/` + `README.md` in the same commit.

## Approaches Considered

### Approach 1: Photo-Fidelity Layered 3DGS (Selected)
- **Pipeline**: BiRefNet (or BEN2) high-res alpha matting -> Mask Preview pause -> LaMa background inpainting -> ML-SHARP on inpainted background + MoGe-2 (metric 3D point map & surface normals) lifting exact original RGB pixels into tangent-plane oriented 3D Gaussians for the foreground -> camera-space depth alignment and merge.
- **Why selected**: Preserves 100% of the subject's original facial pixels and fine details (zero neural identity drift), produces crisp hair/silhouette edges, gives the inpainted background real ML-SHARP depth, runs in pure PyTorch on Windows, and directly matches the small-rotation parallax use case.
- **Trade-off**: Designed for small-to-moderate rotations (±10–15°), not 90°/360° orbits where the unseen back of the head must be hallucinated.

### Approach 2: Dedicated 3D Human Avatar Model (LHM / LHM++) + ML-SHARP Background (Deferred — Future Research)
- **Pipeline**: Same matting + LaMa + ML-SHARP background, paired with a single-image 3D human Gaussian model (**LHM / LHM++**) for the person.
- **Why deferred**: Much heavier Windows setup (SMPL-X/body-pose fitting + multi-GB checkpoints), assumes clean single-person framing, and generative reconstruction can still subtly soften or alter facial likeness compared to the original photo. Recorded as a future research direction if wider rotations (30°–360°) or avatar animation are needed later.

### Approach 3: Two-Pass Cropped ML-SHARP (Not Chosen)
- **Pipeline**: Run ML-SHARP once on the inpainted background and a second time tightly cropped around the person, masking and merging splats.
- **Why rejected**: ML-SHARP's neural decoder still predicts splat colors rather than preserving exact photo pixels, so facial likeness and fine skin/eye details remain softer than Approach 1.

## System Design

### 1. Mode Selection & API Lifecycle

- **Mode parameter**: `POST /api/jobs?mode=layered|full`
  - Default is `layered` when `SHARP_BACKEND=torch`, and forced `full` when `SHARP_BACKEND=rknn`.
- **Full Scene (`mode=full`)**: Preserves the existing single-phase pipeline unchanged (`upload -> queue -> load -> prepare -> predict -> pack -> preview`).
- **Layered (`mode=layered`) — Two-Phase Job Lifecycle**:
  - **Phase 1 (`segment` -> `awaiting_mask`)**:
    1. Read and EXIF-correct the uploaded image (`read_image`), keeping `{id}.upload` in temporary storage.
    2. Run the matting model (BiRefNet) to produce an 8-bit grayscale alpha matte `{id}.mask.png` at source image resolution. *(Builder/design call: segment the primary salient subject generally rather than gating strictly on a person detector, since the Mask Preview pause and `Switch to Full Scene` button let the user override non-portrait shots.)*
    3. Compute foreground coverage (`mean(mask > 128)`). If coverage is `< 1%` or `> 95%`, set `no_subject_detected: true` in the job status so the UI can warn the user and offer a one-click switch to `Full Scene`.
    4. Transition job to `phase: "awaiting_mask"` (paused, waiting for user confirmation).
    5. Serve the generated mask via `GET /api/jobs/{id}/mask` (`image/png`).
    6. **Capacity & Cleanup** *(Builder/design call)*: Paused `awaiting_mask` jobs do not hold GPU or executor resources, so they do not count against `MAX_ACTIVE = 3` (which guards active inference). Instead, cap paused jobs separately (e.g., `MAX_PAUSED = 8`) with a 30-minute idle TTL; `DELETE /api/jobs/{id}` cancels a paused job and deletes its temp files immediately.
  - **Phase 2 (`POST /api/jobs/{id}/reconstruct`)**:
    - Accepts JSON or multipart payload with:
      - `mode`: `"layered"` (default) or `"full"` (switches the paused job to run Full Scene ML-SHARP on `{id}.upload`).
      - `mask`: optional edited 8-bit grayscale PNG mask (if the user painted Add/Erase strokes). If omitted, reuses `{id}.mask.png`.
      - `edge_grow`: integer in `[-10, 10]` pixels (default `0`). Positive dilates, negative erodes the mask before feathering.
      - `edge_feather`: integer in `[0, 10]` pixels (default `1`). Gaussian blur radius applied to mask edges for smooth alpha transition.
    - Returns `202 Accepted` and queues Phase 2 on the single-worker `ThreadPoolExecutor`.

### 2. Reconstruction & Layer Merging Pipeline (Phase 2)

1. **Mask Post-Processing (`alpha_fg`)**:
   - Load confirmed mask, apply `edge_grow` (morphological dilation/erosion) and `edge_feather` (Gaussian blur) to produce normalized float alpha `alpha_fg` in `[0, 1]`.
2. **Background Inpainting (`inpaint`)**:
   - Create a dilated binary hole mask from `(alpha_fg > 0.05)` expanded by ~12–16 px (scaled proportionally for high-res images, clamped to `[8, 32]` px) so foreground edge fringe does not bleed into the background.
   - Run **LaMa** (Fourier-convolution large-mask inpainting) on the RGB image + dilated hole mask to produce a clean `bg_rgb`.
3. **Background 3D Reconstruction (`predict_bg`)**:
   - Run **ML-SHARP** on `bg_rgb` using the original image's focal length to obtain `bg_gaussians` (`Gaussians3D`).
   - Offload/free intermediate tensors as needed before foreground geometry estimation.
4. **Foreground Metric Geometry & Pixel-Aligned Splats (`predict_fg`)**:
   - Run **MoGe-2** (pure PyTorch metric 3D point map + surface normal estimator) on the **original full RGB image** (not a tight crop) so full scene perspective and relative scale are preserved. *(Builder/design call: Apple Depth Pro is documented as an architectural fallback only if MoGe-2 hits Windows/`uv` compatibility issues during implementation, not built as a second active backend.)*
   - **Working Resolution & Splat Density** *(Builder/design call)*: Cap `predict_fg` at a `1536` px long-edge working resolution (matching ML-SHARP's `SIZE = 1536`) for both `.pt`/`.ply` and `.splat` generation so high-megapixel uploads do not balloon to 5M–10M+ splats.
   - **Camera-Space Depth Alignment** *(Builder/design call)*:
     - Sample a boundary ring immediately outside the dilated foreground mask. Because portrait backgrounds/sky behind the head can be much farther away than the subject, bias toward the nearest/ground-contact portion of the ring (e.g., 25th percentile of valid `Z_bg_ring` pixels) and fall back toward MoGe-2's native metric scale (`scale ≈ 1.0`, clamped to `[0.5, 2.0]`) when the ring is far behind the foreground.
     - Enforce a per-pixel foreground-in-front-of-background margin so foreground splats never sit behind the inpainted background surface at the same pixel.
   - **Gaussian Splat Construction**:
     - Select foreground pixels with `alpha_fg >= 0.02`.
     - **Position**: Aligned 3D point `(X, Y, Z)` in ML-SHARP's camera coordinate space.
     - **Color**: Exact original pixel RGB converted to linear RGB (with mild boundary color decontamination near `0.02 <= alpha_fg < 0.85` to avoid dark/bright haloing from the original backdrop).
     - **Opacity**: `alpha_fg`.
     - **Orientation & Scale**: Orient each splat's local Z-axis along the estimated surface normal (converted to quaternion `(w, x, y, z)`). Set tangent-plane radii `(sx, sy)` to `~1.1 * (Z / focal)` (scaled proportionally if spatially strided) and normal thickness `sz` to `0.15 * sx` (flat disk-like surface splats).
5. **Merge, Pack & Export (`merge` -> `pack`)**:
   - Concatenate `fg_gaussians` and `bg_gaussians` into a single `Gaussians3D` object.
   - Save the merged `Gaussians3D` to `{id}.pt` so `POST /api/jobs/{id}/scene.ply` exports the complete merged metric `.ply` scene without changes to the export endpoint.
   - Pack `{id}.splat` using a **reserved foreground splat budget**: allocate up to `min(len(fg), round(LIMIT * 0.67))` (400k of the default 600k `SHARP_VIEW_SPLATS`) to foreground splats—*(Builder/design call)* if foreground splats exceed the budget, downsample **spatially/uniformly** (not by opacity, which would strip semi-transparent hair edges) and scale `(sx, sy)` by `sqrt(len(fg) / fg_kept)` to prevent pinholes. Fill the remaining budget (`LIMIT - fg_kept`) with the highest-opacity background splats, then sort all kept splats back-to-front by squared distance.

### 3. Frontend Mask Preview & Workflow UI

- **Mode Toggle**: In the Source card (`frontend/src/main.jsx`), add a compact toggle between **Subject Focus** (default on PyTorch) and **Full Scene**.
- **Mask Preview Canvas** (shown in the Preview card whenever `job.phase === "awaiting_mask"`):
  - *(Builder/design call)* Multiple photos in the sidebar `Photos` list can each hold their own `awaiting_mask` state independently when switching between them.
  - **View toggle**: `Overlay` (translucent tinted mask over photo) vs `Cutout` (subject over checkerboard/neutral backdrop).
  - **Brush controls**: `Add` / `Erase` tool toggle, brush size slider, `Undo` (client-side stroke history), and `Reset` (restore original auto-mask).
  - **Edge refinement sliders**: `Edge grow` (`-10` to `+10` px) and `Edge softness` (`0` to `10` px) previewed live on the 2D canvas.
  - **Actions**: `Switch to Full Scene` (falls back to ML-SHARP on the original photo) and `Reconstruct 3D` (uploads edited mask only if modified, plus slider values, to `POST /api/jobs/{id}/reconstruct`).
  - If `no_subject_detected` is true, display an inline notice banner suggesting `Switch to Full Scene` or painting the subject manually.
- **Workflow Stages (`web/workflow.js`)**:
  - When running in `layered` mode, display the layered pipeline stages (`upload`, `queue`, `segment`, `inpaint`, `predict_bg`, `predict_fg`, `merge`, `pack`, `preview`) with live per-stage timings.

## What's Left to the Builder

- Exact module decomposition under `sharp_studio/` (e.g. `matting.py`, `inpaint.py`, `foreground.py`, `merge.py`) within `AGENTS.md` function-length and complexity limits.
- Exact Hugging Face model IDs, dependency pinning in `pyproject.toml`, and optional automatic checkpoint prefetching in `run.ps1 -SetupOnly`.
- Exact 2D canvas stroke smoothing, zoom-to-fit, and keyboard shortcut polish for the Mask Preview editor.
- Unit tests (mocked model outputs, mask post-processing, depth-ring alignment, splat budget merging, API state transitions) and live GPU verification on RTX 4090.

## Future Research

- **Dedicated 3D Human Avatar Models (LHM / LHM++)**: Investigate integrating LHM/LHM++ as an optional "Full 3D Human" mode for >20° orbits, back-of-head synthesis, and animatable avatars once Windows dependency compatibility and identity fidelity are benchmarked.
- **Looping Short-Video Export**: Add a client-side or server-side camera trajectory renderer (gentle elliptical/sinusoidal parallax loop) exporting MP4/WebM directly from the layered 3DGS scene.
