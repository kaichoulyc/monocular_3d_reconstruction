# Subject 360°: Pure-PyTorch SAM 3D Objects + MoGe-3 Front-Shell Fusion

**Date:** 2026-12-18
**Status:** Draft (pending user approval)
**Target:** Python Web Studio (`splat_studio/`, `web/`, `frontend/`) on Windows CUDA (16 GB VRAM)

---

## 1. Intent and Why

Upgrading Splat Studio's foreground geometry backbone to MoGe-3 (`microsoft/moge-3-vitl`) produced a major visual jump in front-facing foreground fidelity, especially for people (faces, hair, clothing edges). However, MoGe-3 only reconstructs the camera-facing 2.5D shell, and the 3D viewer locks camera motion to ±9° tilt so missing sides and backs stay hidden.

The goal of **Subject 360°** is to let users orbit a full **360° around a person** (or any foreground subject) inside the reconstructed scene from a **single mixed in-the-wild photo** — sitting, half-body, unusual poses, loose clothing, props, or partial occlusions — while **preserving MoGe-3's native pixel-sharp front-view fidelity** rather than replacing the foreground with a softer avatar. Because full 360° rotation makes outer side-border outpainting useless, Subject 360° skips outer border outpainting while keeping behind-the-subject hole inpainting so angled views remain clean.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Full 360° orbit of the subject in the scene:** Generate a complete, pose-preserving 360° 3D Gaussian representation of the segmented subject using Meta's `facebook/sam-3d-objects` conditioned directly on the photo, mask, and MoGe-3 metric pointmap.
- **Preserve MoGe-3 front quality:** Keep MoGe-3's native-resolution, edge-cleaned front splats for camera-facing visible pixels, seamlessly handing off to SAM 3D's aligned Gaussians for sides, thickness, and back.
- **Mixed in-the-wild robustness:** Work directly in the photo's exact pose without canonical A-pose / SMPL-X assumptions (handling sitting, tight crops, loose clothing, props, and occlusions).
- **Clean scene backdrop for 360° viewing:** Skip outer border outpainting (`pad = 0`), keep behind-the-subject LaMa hole inpainting when `Inpaint` is enabled, and push in-hole background splats behind the *full 360° subject volume* (not just the front shell).
- **Correct 360° WebGL rendering & export:** Dynamically sort splats back-to-front in `web/viewer.js` when orbiting, orbit around the subject's true 3D centroid `(cx, cy, cz)`, smoothly auto-fade background splats past ~90° yaw in `Scene` mode so the subject's back is never occluded during 360° orbits or turntable exports, provide an instant `Scene | Subject only` toggle, and export a 360° turntable H.264 MP4 from `Download loop video`.
- **Pure-PyTorch native integration on Windows 16 GB VRAM:** Run inside the existing Python 3.12 `splat_studio` environment (`.\run.ps1`) with zero MSVC/CUDA custom-extension compilation (`spconv`, `pytorch3d`, `kaolin`, `nvdiffrast`, `flash-attn`) and strict sequential `bf16`/`fp16` checkpoint loading fitting comfortably in 16 GB VRAM (~7–9 GB peak).

### Non-Goals
- **Rigging / animation / re-posing** of the reconstructed person (static pose-preserving 3D scene).
- **360° full-environment / behind-camera hallucination** (the background remains the captured photo's 3D stage/diorama; looking from behind the person toward the original camera shows open space, or the user can switch to `Subject only`).
- **Rust / ONNX desktop app (`desktop/`) or `tools/gs_refine/` CLI integration** (Python Web Studio only in this project; existing `Subject Focus` and `Full Scene` modes remain unchanged).
- **Mesh / GLB export from SAM 3D** (3DGS output only; `slat_decoder_mesh`, `slat_encoder`, and `ss_encoder` checkpoints are not downloaded or run).
- **Multi-subject per-instance separation** (one segmented foreground mask per job, matching the existing Mask Editor).

### Anti-Goals (Failure Conditions Even If Code Runs)
- **Soft/blurry front face:** Replacing MoGe-3's front shell with raw SAM 3D front splats so the original camera view looks noticeably softer than `Subject Focus`.
- **Front-on-top-of-back sorting glitch:** Rotating 180° behind the person and seeing their front face render over the back of their head due to stale static splat ordering.
- **Backdrop slicing through the person:** In-hole background splats positioned behind the front shell but intersecting the person's back half.
- **Off-center swing-out:** Orbiting around `(0, 0, focusDepth)` instead of the person's 3D centroid so off-center subjects fly out of frame.
- **Rear-camera backdrop occlusion:** Background walls or inpainted hole splats sitting between the rear camera and the subject's back at `yaw ≈ 180°` in `Scene` mode.
- **Windows compiler / WSL requirement or OOM on 16 GB VRAM:** Breaking `.\run.ps1` one-click startup or crashing with CUDA OOM on an RTX 4090 Laptop (16 GB VRAM).

---

## 3. Constraints

- **Hardware & OS:** Windows 11, NVIDIA RTX 4090 Laptop GPU (16 GB VRAM), Python 3.12 (`uv` + `torch==2.8.0+cu128`, `torchvision==0.23.0+cu128`). Pure-PyTorch CPU execution should remain importable/testable for unit tests, though live `Subject 360°` inference targets CUDA (CPU runs with an explicit warning or slower fallback).
- **Gated Checkpoint Access:** `facebook/sam-3d-objects` is a gated Hugging Face model under the SAM License. The user already has access, but the local Python environment may not yet have a saved token. Support both:
  1. Standard Hugging Face auth (`hf auth login` / `HF_TOKEN` env var) downloading **only** the required 3DGS files (`checkpoints/pipeline.yaml`, `ss_generator.{yaml,ckpt}`, `ss_decoder.{yaml,ckpt}`, `slat_generator.{yaml,ckpt}`, `slat_decoder_gs.{yaml,ckpt}` or `slat_decoder_gs_4.{yaml,ckpt}` — ~12 GB total) on demand into the HF cache.
  2. Local pre-downloaded checkpoint directory override via `SPLAT_SAM3D_DIR` (pointing to a directory containing `pipeline.yaml` and the `.yaml`/`.ckpt` files).
  3. Clear, actionable HTTP/UI error message if authentication or files are missing (never crashing server startup or breaking `Subject Focus` / `Full Scene`).
- **Code & Quality Standards (`AGENTS.md`):** PEP 8, 80-char max line length, strict `mypy`, `ruff`, small single-purpose functions (<= 40 lines, <= 5 params, nesting <= 2, cyclomatic complexity <= 8), `make quality` + `node --test`, and synchronized `docs/kb/` + `README.md` updates.

---

## 4. Approaches Considered

### Dropped Before Shortlisting
- **Canonical A-pose human avatar models (`LHM` / `LHM++`, `IDOL`) and `PSHuman`:** Reconstruct humans in a canonical standing pose and rely on SMPL-X fitting to re-pose back to the input photo. They fail on mixed in-the-wild shots (sitting, tight half-body crops, loose garments, props, occlusions) and do not align tightly to MoGe-3's exact foreground silhouette.
- **Full `Hunyuan3D-2.1` (Shape + Paint):** Requires ~29 GB VRAM combined plus compiled Windows CUDA texture rasterizers, and still yields a mesh requiring conversion and external scene pose alignment.

### Three Shortlisted Approaches
1. **Pure-PyTorch `TRELLIS-image-large` + MoGe-3 Front-Shell Fusion:** Ungated MIT 3DGS generator (~15–25s, pure-PyTorch sparse convs), aligned post-hoc to MoGe-3's front points. Fast and clean, but generic object prior can make human anatomy sculptural and lacks native MoGe pointmap layout conditioning.
2. **Meta `SAM 3D Objects` (MoGe-Pointmap Native) + MoGe-3 Front-Shell Fusion *(Selected)*:** Uses `facebook/sam-3d-objects`, which natively accepts `(RGB, mask, MoGe pointmap)` and outputs both the 360° 3DGS and its metric 6-DoF scene layout `(rotation, translation, scale)`, with stronger real-world human proportions. Ported as a pure-PyTorch 3DGS-only runner inside `splat_studio/` using sequential `bf16`/`fp16` stage loading (~7–9 GB peak VRAM) and reusing MoGe-3's pure-PyTorch sparse 3D conv primitives.
3. **3DGS Completion + Short MoGe-3-Anchored `gsplat` Refinement:** Starts from Approach 1 or multi-view diffusion (Era3D/Zero123++), then runs ~300 steps of `gsplat` optimization (via the isolated Python 3.10 `tools/gs_refine/` env) to eliminate any front/back seam. Slower (~1–2 min) and adds cross-environment plumbing.

### Why Approach 2 Was Picked
The user already has Hugging Face access to `facebook/sam-3d-objects`, explicitly wants mixed in-the-wild shots, and chose native pure-PyTorch integration inside `splat_studio/`. SAM 3D Objects is uniquely suited to this codebase because it consumes our existing BiRefNet mask + MoGe-3 metric pointmap natively and predicts scene-aligned 3D Gaussians in one feed-forward pipeline. Keeping the fusion step modular also leaves room for an optional future seam-refinement pass if real-photo inspection ever calls for it.

---

## 5. User Experience and Interface Design

### Reconstruction Mode Selector (`frontend/src/main.jsx`, `web/app.js`)
Extend the existing `Reconstruction mode` toggle group in the Source sidebar from 2 items to 3:

```text
Reconstruction mode:  [ Subject Focus | Subject 360° | Full Scene ]
```

- `Subject 360°` uses mode value `"subject360"`.
- Phase 1 works identically to `Subject Focus`: uploads the image, runs BiRefNet matting, and pauses in `awaiting_mask` with the 2D Mask Editor (`Overlay`/`Cutout`, `Add`/`Erase`, `Inpaint`/`No inpaint`, brush/grow/softness sliders, `Undo`/`Reset`, `Switch to Full Scene`, `Reconstruct 3D`).
- Users can toggle between `Subject Focus` and `Subject 360°` before clicking `Reconstruct 3D` (passing `mode` to `POST /api/jobs/{id}/reconstruct`).

### Workflow Stages (`web/workflow.js`)
Add `subject360Stages`:
1. `upload` — Upload photo
2. `queue` — Wait for processor
3. `segment` — Segment subject
4. `inpaint` — Inpaint background *(skipped/fast when `No inpaint`)*
5. `predict_bg` — Background 3D
6. `predict_fg` — Foreground 3D
7. `complete_360` — Complete 360° subject *(SAM 3D Objects)*
8. `fuse` — Align & fuse 360° subject
9. `pack` — Pack preview
10. `preview` — Load 3D preview

### 3D Spatial Preview Controls (`frontend/src/main.jsx`, `web/app.js`, `web/viewer.js`)
When a loaded scene has `orbit_mode === "360"`:
- **Free 360° orbit:** Left-drag / arrow keys rotate horizontally with **unclamped 360° yaw** (`-∞` to `+∞`, wrapped cleanly) and **pitch clamped to ±75°** (`±5π/12`) to prevent gimbal flip, orbiting around `scene.focus_center = [cx, cy, cz]`.
- **Zoom & pan:** Keep existing cursor-anchored lens zoom (`0.5x`–`4.0x`) and Shift/right-drag pan.
- **Backdrop toggle *(proposal — agent call)*:** Show a compact toggle in the 3D preview footer only when `scene.orbit_mode === "360"` and background splats exist:
  ```text
  3D preview footer:  [ Scene | Subject only ]   [ Reset ]  [ - 100% + ]
  ```
  Switching between `Scene` and `Subject only` is instantaneous (client-side, zero network call) by sorting/drawing either all `scene.splats` or only the contiguous subject prefix `scene.subject_splats`. In `Scene` mode, background splats stay at full opacity across the front hemisphere and **auto-fade smoothly behind ~90°** (`75° → 105°` yaw) so orbiting behind the person and exporting a `Scene`-mode 360° turntable video remain unobstructed.
- **PLY export:** `Download PLY` passes `?layer=subject` when the viewer is currently set to `Subject only`, or exports the full scene (`layer=all`) when set to `Scene`, so users can download either the complete 3D diorama or a clean standalone 360° person `.ply`.
- **Loop video export (`web/video_export.js`):** When `scene.orbit_mode === "360"`, `Download loop video` exports a seamless **6-second 360° turntable orbit** at 30 fps (180 frames, `yaw = 2π * progress`, gentle `pitch = -0.06 * sin(2π * progress)` or flat `0°`), keeping the active `Scene | Subject only` layer selection and synchronously depth-sorting every frame before capture.

---

## 6. End-to-End Pipeline Architecture (`splat_studio/layered/`)

Add `LayeredRunner.reconstruct_subject360(request: ReconstructRequest)` in `splat_studio/layered/pipeline.py` (or delegate to a dedicated `splat_studio/layered/subject360.py` orchestrator called by `LayeredRunner` to keep `pipeline.py` under complexity limits):

1. **Prepare & Mask (`prepare`):** Load RGB + EXIF focal length (`read_image`), load edited mask, apply `postprocess_mask` (`edge_grow`, `edge_feather`) -> `alpha`, compute `hole_mask = dilate_inpaint_mask(alpha)`.
2. **Hole-Only Background Inpainting (`inpaint`):**
   - If `settings.inpaint_bg` is `True`: run `BackgroundInpainter.inpaint` with **`pad = 0`** (no `compute_tilt_border_pad`, no `pad_for_outpaint`) so only the occluded hole behind the subject is filled, then immediately `unload()` LaMa.
   - If `settings.inpaint_bg` is `False`: use `_blackout_subject(rgb, alpha)` (skipping LaMa).
3. **MoGe-3 Background & Foreground Geometry (`predict_bg`, `predict_fg`):**
   - Run `ForegroundGeometryModel` (MoGe-3) on the unpadded inpainted background (if `inpaint_bg`) and original RGB, align background via `align_moge_background(..., pad=0)`, then immediately `unload()` MoGe-3 + `torch.cuda.empty_cache()`.
   - Run `clean_foreground_edge_depth(fg_pts, fg_nrm, alpha)` and `decontaminate_edge_colors(rgb, alpha)` to produce MoGe-3's sharp front geometry & colors in metric OpenCV space.
4. **Pure-PyTorch SAM 3D Objects Completion (`complete_360`):**
   - Pass `(rgb, binary_mask, clean_pts, focal)` into `Sam3DObjectsModel.predict(...)`.
   - Internally loads and unloads the 4 checkpoints strictly sequentially in `bf16`/`fp16`, returning canonical/camera-aligned 3D Gaussians in metric OpenCV camera space + layout metadata (`rotation`, `translation`, `scale`).
   - Immediately unload SAM 3D + `gc.collect()` + `torch.cuda.empty_cache()`.
5. **Metric Alignment Polish & Front-Shell Fusion (`fuse`):**
   - Run `fuse_moge_and_sam3d(...)` (`splat_studio/layered/subject360_fuse.py`) in metric OpenCV camera space to polish alignment against MoGe-3's solid foreground points, cull SAM 3D splats occluded/duplicated by MoGe-3's visible front shell, blend grazing rim splats, and convert the fused 360° subject into Splat Studio's NDC-scaled `Gaussians3D`.
   - Compute `focus_center` (median/trimmed metric `(cx, cy, cz)` centroid of the fused 360° subject).
   - Lift background Gaussians (`_lift_moge_background`, capped at `200_000` splats).
   - Run `push_in_hole_bg_behind_fg(raw_bg_g, fused_subject_g, hole_mask, camera_xy)` using the **full fused 360° subject** so the inpainted hole backdrop is pushed behind the person's back, never intersecting their torso.
6. **Budgeting, Packing & Retention (`pack`):**
   - Reserve `bg_budget = min(200_000, round(limit * 0.25))` and give all remaining slots (`>= 75%` of `limit`, up to `limit - bg_kept`) to the 360° subject (keeping SAM 3D's surviving back/side splats intact first, then sizing MoGe-3's front-shell lift budget to fill the remaining subject budget).
   - Pack `.splat` with **contiguous layer layout**: subject splats at indices `[0, subject_splats)` followed by background splats at `[subject_splats, total_splats)` (each slice pre-sorted back-to-front for the initial front camera so frame 0 renders cleanly even before the first interactive sort).
   - Retain `Gaussians3D` + `subject_splats` count in `{id}.pt` so `POST /api/jobs/{id}/scene.ply?layer=all|subject` exports full metric `.ply` on demand.
   - Return `scene` metadata including `orbit_mode: "360"`, `focus_center: [cx, cy, cz]`, and `subject_splats: int`.

---

## 7. Pure-PyTorch SAM 3D Objects 3DGS Runner

### Module Layout
- **`splat_studio/layered/sam3d_sparse.py`:** Pure-PyTorch sparse 3D tensor & convolution primitives (`SparseTensor`, `SparseConv3d`, `SparseSubmanifoldConv3d`, `SparseResBlock`, sparse downsample/upsample) reusing the exact packed-`int64` `NeighborCache` + active-edge matmul design already proven in `splat_studio/layered/moge3.py` (factoring shared `NeighborCache` helpers cleanly if appropriate). Also provides pure-PyTorch SE(3) / quaternion / 6D-rotation utilities (reusing `splat_studio/gaussians.py`) so `pytorch3d` is never imported.
- **`splat_studio/layered/sam3d.py`:** Self-contained pure-PyTorch `Sam3DObjectsModel` implementing only the 3DGS inference path of `facebook/sam-3d-objects`:
  1. **Checkpoint Resolution & Auth (`resolve_sam3d_checkpoints`):**
     - Checks `SPLAT_SAM3D_DIR` env var first; if unset, downloads only the required 3DGS files from `facebook/sam-3d-objects` via `huggingface_hub.hf_hub_download` (respecting `HF_TOKEN` / cached login).
     - Reads `checkpoints/pipeline.yaml` to select the exact GS decoder checkpoint (`slat_decoder_gs` vs `slat_decoder_gs_4`), sampling steps, CFG scales, and `downsample_ss_dist`.
     - Raises a typed `Sam3DAuthError(ValueError)` with clear login instructions (`hf auth login` / `HF_TOKEN` / `SPLAT_SAM3D_DIR`) on HTTP 401/403 gated-repo errors.
  2. **Stage 1 — Image & Pointmap Conditioning + Sparse Structure Flow (`ss_generator` + `ss_decoder`):**
     - Load DINOv2 image encoder (`dinov2_vitl14_reg` weights from the checkpoint/HF cache) + pointmap encoder, preprocess cropped & full image + mask + MoGe-3 metric pointmap following upstream `InferencePipelinePointMap` normalization.
     - Run `ss_generator` (flow matching with SDPA — `F.scaled_dot_product_attention`, no `flash-attn`) in `bf16` (fallback `fp16` on older GPUs, `fp32` on CPU) to predict coarse 16³ occupancy latent + layout `(rotation, translation, scale)`.
     - Decode occupancy with dense 3D CNN `ss_decoder` to active voxel coordinates `(M, 4)` at 64³ resolution (respecting `downsample_ss_dist` if needed for VRAM).
     - Unload `ss_generator`, `ss_decoder`, and Stage-1 embedders; `gc.collect()` + `torch.cuda.empty_cache()`.
  3. **Stage 2 — Sparse Latent Flow (`slat_generator`):**
     - Load `slat_generator` in `bf16`/`fp16` and run sparse flow matching over the active voxels conditioned on DINOv2 image tokens (using PyTorch SDPA).
     - Unload `slat_generator`; `gc.collect()` + `torch.cuda.empty_cache()`.
  4. **Stage 3 — Gaussian Splat Decoding (`slat_decoder_gs` / `slat_decoder_gs_4`):**
     - Load `slat_decoder_gs` in `bf16`/`fp16` (FP32 head projection for numerical stability) and decode sparse latents into canonical Z-up 3D Gaussians (`xyz`, `scales`, `quaternions`, `opacities`, `sh0`/RGB) using pure-PyTorch sparse convolutions.
     - Unload `slat_decoder_gs`; `gc.collect()` + `torch.cuda.empty_cache()`.

### Peak VRAM Budget (16 GB RTX 4090 Laptop)
- Stage 1 (`ss_generator` ~6.7 GB FP32 -> ~3.4 GB `bf16` + DINOv2 ~0.6 GB + `ss_decoder` ~0.15 GB + activations): **~6–8 GB peak**.
- Stage 2 (`slat_generator` ~4.9 GB FP32 -> ~2.5 GB `bf16` + DINOv2 ~0.6 GB + activations): **~5–7 GB peak**.
- Stage 3 (`slat_decoder_gs` ~0.17 GB + sparse conv activations): **~2–4 GB peak**.
- Every stage unloads completely before the next begins, and MoGe-3 / BiRefNet / LaMa are already unloaded before Stage 1 starts.

### Milestone 0 De-Risking Gate (First Implementation Step)
Because `facebook/sam-3d-objects` is gated and not yet cached on this machine, the **very first implementation task** must:
1. Verify access to `checkpoints/pipeline.yaml` and all 4 `.yaml`/`.ckpt` state dicts (using the user's `HF_TOKEN` / `hf auth login` or `SPLAT_SAM3D_DIR`) and inspect exact architecture keys & upstream `facebookresearch/sam-3d-objects` forward-pass equations.
2. Verify `load_state_dict(..., strict=True)` on all 4 modules with zero missing/unexpected keys and finite Gaussian outputs on a single test image before wiring the UI/viewer.
3. If any upstream submodule uses an unexpected non-standard op that cannot be faithfully ported in pure PyTorch with parity, stop and report before proceeding.

---

## 8. Coordinate Alignment & MoGe-3 Front-Shell Fusion (`subject360_fuse.py`)

All alignment and fusion runs in **metric OpenCV camera space** (`+X` right, `+Y` down, `+Z` forward, isotropic meters) before converting to Splat Studio's NDC-scaled `Gaussians3D`:

1. **SAM 3D Canonical -> Metric OpenCV Camera Transform:**
   - Apply SAM 3D's exact layout transform (`scale`, `rotation`, `translation`) and axis-basis conversion (canonical Z-up / PyTorch3D camera basis -> OpenCV `+X right, +Y down, +Z forward`), transforming Gaussian centers, rotations (quaternions), and scales properly (using `splat_studio/gaussians.py` covariance/quaternion transforms so anisotropic splats rotate accurately).
   - Keep only finite, positive-depth (`Z > 1e-4`), positive-scale, non-trivial-opacity (`opacity >= 1/255`) Gaussians.
2. **Bounded Metric Alignment Polish (Locking SAM 3D to MoGe-3):**
   - Build a clean target point set from reliable interior MoGe-3 foreground pixels (`alpha >= 0.85`, valid finite depth).
   - Project SAM 3D Gaussians onto the camera image plane into a coarse grid (e.g., `128x128` bins over the subject bbox); in each bin containing both valid MoGe-3 interior depth and SAM 3D splats, take the frontmost SAM 3D depth quantile (10th percentile) as the visible-front correspondence.
   - Solve a robust Huber-weighted similarity refinement (clamped isotropic scale `s ∈ [0.85, 1.18]`, translation `Δt`, optional tiny rotation `<= 8°` around the subject centroid) minimizing 3D point-to-point + depth error between SAM 3D's visible front and MoGe-3's interior front.
   - Apply the refined transform to all SAM 3D Gaussians (positions, scales, quaternions).
3. **Camera-Facing Front Culling & Grazing-Rim Handoff:**
   - Compute subject metric depth span `D_span = p95(Z_moge_fg) - p05(Z_moge_fg)` and a per-pixel MoGe-3 depth map `Z_moge(u, v)` + foreground surface normal `|n_z(u, v)|` + Euclidean distance `d_rim(u, v)` inward from the silhouette edge (`alpha >= 0.5`).
   - Define the front-shell clearance margin `eps_z = max(0.025, 0.08 * max(D_span, 0.1))`.
   - For each aligned SAM 3D Gaussian `i` projecting to `(u_i, v_i)` inside `alpha >= 0.5`:
     - If `Z_i <= Z_moge(u_i, v_i) + eps_z`:
       - Compute a smooth interior-front confidence `w_front ∈ [0, 1]` from silhouette interior distance (`d_rim` ramp over ~4–8 px) and front-facing normal (`|n_z|` ramp from `0.25` to `0.55`).
       - Scale SAM 3D Gaussian `i`'s opacity by `(1 - w_front)` and drop any Gaussian whose resulting opacity falls below `1/255`.
     - If `Z_i > Z_moge(u_i, v_i) + eps_z` (the sides, occluded limbs, and back) or `(u_i, v_i)` lies outside `alpha >= 0.5`: keep at full opacity.
   - Optional mild rim color matching: compute median linear RGB ratio between MoGe-3 rim pixels and surviving SAM 3D rim splats, clamped to `[0.9, 1.1]` per channel, to avoid harsh brightness steps at ~90° side views.
4. **NDC Conversion & Merging:**
   - Convert surviving SAM 3D Gaussians from metric OpenCV space to Splat Studio's NDC-scaled `Gaussians3D` using `apply_transform` with `diag(2*f/W, 2*f/H, 1)` (the exact inverse of `get_unprojection_matrix` in `splat_studio/gaussians.py`).
   - Concatenate `[moge_fg_g, sam3d_back_g]` into `fused_subject_g` (retaining `subject_splats = moge_fg_kept + sam3d_kept`).

---

## 9. 360° WebGL Viewer, Dynamic Depth Sorting & Turntable Export

### Shader & Camera (`web/viewer.js`)
- Replace `uniform float focusDepth` with **`uniform vec3 focusCenter`** (defaults to `[0, 0, focusDepth]` for `tilt` scenes; set to `scene.focus_center` for `360` scenes).
- Vertex shader transforms around the true 3D focus point:
  ```glsl
  vec3 point = worldToCamera * (center * ndcToCamera - focusCenter) + focusCenter;
  ```
- Camera controls:
  - When `orbitMode === "tilt"` (existing `layered` / `full`): unchanged `clampTilt` (±9°).
  - When `orbitMode === "360"`: unclamped horizontal `yaw`, vertical `pitch` clamped to `[-75°, +75°]`.
  - Keep `reset()` returning to `[0, 0]` (exact original photo camera view!), `zoom = 1`, `pan = [0, 0]`.

### Dynamic Back-to-Front Depth Sorting (`web/viewer.js` + optional Web Worker)
- Only enabled when `orbitMode === "360"` (zero overhead for existing `tilt` scenes!).
- Retain the raw `ArrayBuffer` (or parsed `Float32Array` xyz positions + `Uint32Array` 8-word splat records) on load.
- Implement a fast **16-bit counting sort** (65,536 depth buckets over camera-space view-ray projection `d_i = dot(viewDir, pos_i)` mapped from `[minD, maxD]` to `[0, 65535]`) over active splats `[0 .. activeCount)` where `activeCount = showBackground ? scene.splats : scene.subject_splats`:
  - Re-sort whenever camera view direction changes by `> 0.025 rad` (~1.5°), or when toggling `Scene | Subject only`, or on every frame during `setExportAngles` video export.
  - Upload reordered splat buffer via `gl.bufferSubData` (or index-texture / instanced-order buffer — **builder's choice** between `Uint32Array` 32-byte record copy vs a 4-byte `sortIndex` vertex buffer + data texture; both are standard WebGL2, and an instanced 4-byte index buffer + `RGBA32UI`/`RGBA32F` texture avoids copying 32 MB per sort!).
  - Run interactive sorts off the main thread in a lightweight Web Worker (with single in-flight coalescing so rapid drags never queue up stale sorts) and keep a synchronous path for `setExportAngles` during video export.

### Background Auto-Fade Behind ~90° (`web/viewer.js`, `web/video_export.js`)
- Define `bgFadeAlpha(yaw)` from wrapped `|yaw| ∈ [0, π]`: `1.0` for `|yaw| <= 75°`, a smooth Hermite (`smoothstep`) ramp from `1.0` to `0.0` across `75°..105°`, and `0.0` for `|yaw| >= 105°`.
- When `showBackground === false` (`Subject only`) **or** `bgFadeAlpha(yaw) === 0`, the sorter and draw call operate strictly on the contiguous subject slice `[0, scene.subject_splats)` (skipping background sorting and rendering completely on the back hemisphere).
- When `showBackground === true` and `0 < bgFadeAlpha(yaw) <= 1`, tag each active splat with its layer (`isBackground = index >= scene.subject_splats`, carried in the vertex attribute/sort record or data texture) and multiply background splat alpha by `uniform float bgAlpha` in the shader so interleaved depth sorting works cleanly across the `75°..105°` fade band.
- For `Download loop video` in `Scene` mode, `setExportAngles` updates `bgAlpha` per frame alongside the synchronous depth sort so the turntable MP4 smoothly dissolves the backdrop behind the subject and brings it back as the orbit returns to the front.

### Loop Video Export (`web/video_export.js`)
- Add `turntableOrbitAngles(progress, pitchAmplitude = 0.06)` sweeping `yaw = progress * Math.PI * 2` and `pitch = -pitchAmplitude * Math.sin(progress * Math.PI * 2)`.
- When exporting a `360` scene, use `durationMs = 6000` (6 seconds, 180 frames at 30 fps) and `turntableOrbitAngles`, calling `viewer.setExportAngles` (which sorts synchronously before `draw()`).

---

## 10. Server & API Contract (`splat_studio/server.py`)

- **`resolve_mode(raw_mode)`:** Accept `"layered"`, `"subject360"`, and `"full"`.
- **`GET /api/status`:** Add `sam3d_available: bool` (true if `SPLAT_SAM3D_DIR` contains `pipeline.yaml` OR HF token is present / weights already cached) and `sam3d_detail: str | None` so the UI can show a helpful non-blocking hint if credentials aren't set yet (without blocking users from selecting the mode or using `Subject Focus` / `Full Scene`).
- **`POST /api/jobs?mode=subject360`:** Runs Phase 1 BiRefNet segmentation and pauses at `awaiting_mask` (same paused-job slot limits as `layered`).
- **`POST /api/jobs/{id}/reconstruct`:** Accepts `mode` (`"layered"` | `"subject360"` | `"full"`) alongside `mask`, `edge_grow`, `edge_feather`, and `inpaint_bg` so users can even switch between `Subject Focus` and `Subject 360°` right from the Mask Editor.
- **Job `scene` payload additions (backward-compatible):**
  - `orbit_mode`: `"tilt"` (for `layered`/`full`) or `"360"` (for `subject360`)
  - `focus_center`: `[cx, cy, cz]` (metric camera space, present for `subject360`)
  - `subject_splats`: `int` (present for `subject360`, contiguous prefix length of subject splats in `.splat`)
- **`POST /api/jobs/{id}/scene.ply?layer=all|subject`:** Defaults to `layer=all`. When `layer=subject` is requested on a `subject360` job, slices the retained `.pt` Gaussians to `[:subject_splats]` before `unproject_gaussians` + `save_ply`.

---

## 11. Verification & Documentation Sync

- **Unit tests (CPU, fast, no checkpoint downloads):**
  - `tests/test_sam3d_sparse.py`: pure-PyTorch sparse conv/pool/upsample parity against dense `nn.Conv3d`, plus pure-PyTorch quaternion/6D-rotation/SE(3) math tests.
  - `tests/test_subject360_fuse.py`: synthetic metric sphere/front-shell fusion tests verifying coordinate transforms, similarity polish convergence, front-surface culling + rim feathering, `push_in_hole_bg_behind_fg` behind the full 360° back half, contiguous `[subject_splats, bg_splats]` packing, and `pad=0` no-border-outpainting.
  - `tests/test_subject360_api.py`: FastAPI mock-runner tests for `mode=subject360`, mask-stage mode switching, `sam3d` auth-error handling, `orbit_mode`/`focus_center`/`subject_splats` payloads, and `/scene.ply?layer=subject`.
  - `tests/viewer_360.test.mjs` & `tests/video_export.test.mjs`: unclamped 360° yaw + ±75° pitch clamp, 16-bit depth counting sort correctness at 0°/90°/180°, `Scene | Subject only` active count, `bgFadeAlpha(yaw)` across `0°`, `75°`, `90°`, `105°`, `180°`, and wrapped angles (`±360°`, `-180°`) plus active-splat slicing when `bgFadeAlpha === 0`, and `turntableOrbitAngles`.
- **Opt-in live GPU E2E (`SPLAT_RUN_SAM3D_E2E=1`):**
  - `tests/test_subject360_e2e.py`: Runs full `Subject 360°` on a real person photo on CUDA, checks `load_state_dict(strict=True)`, peak VRAM `< 14 GB`, finite `.splat`/`.ply`, and saves front/side/back sanity diagnostics.
- **Quality gates & Docs Sync:** `make quality`, `node --test`, `.\run.ps1 -SetupOnly` (Vite rebuild), and updates to `docs/kb/tools.md`, `docs/kb/decisions.md`, `docs/kb/run-history.md`, `docs/kb/README.md`, and `README.md`.

---

## 12. Decisions Left to the Builder

- Exact internal helper factoring between `splat_studio/layered/moge3.py` and `splat_studio/layered/sam3d_sparse.py` (sharing `NeighborCache` directly vs lightweight shared sparse module).
- WebGL2 sorted-rendering mechanics in `web/viewer.js` (sorted 32-byte `ArrayBuffer` re-upload vs 4-byte instanced index buffer + data texture, and Web Worker message protocol).
- Exact tuning constants for the front-culling depth margin (`eps_z`), rim ramp width (`d_rim`), and similarity-polish Huber delta, validated visually during live GPU E2E.
- Exact UI micro-copy and icon choice for `Subject 360°` and `Scene | Subject only` matching existing shadcn/ui styling in `frontend/src/main.jsx`.
