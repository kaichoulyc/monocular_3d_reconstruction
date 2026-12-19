# Hunyuan3D Subject 360° Research & Dual-Pass Bust Grafting

Verified against: `99287fc` (`improve_back_geometry_reconstruction`)

**Powered by Tencent Hunyuan** — This document records the research, diagnostics, quantitative measurements, and engineering decisions made on branch `improve_back_geometry_reconstruction` to overcome flat/toy-like back geometry and distorted head/face proportions in single-image **Subject 360°** human reconstruction.

## 1. Problem Statement & Single-Frame Limits

Parametric naked-body regression (`SAM 3D Body` / MHR and `LHM++` / SMPL-X) preserves front appearance reasonably well on standing human photos, but produces flat or toy-like back geometry because:

- Parametric human templates encode an idealized unclothed torso/limbs rather than real clothing volume, jackets, collars, hair buns, or accessories.
- Front-to-back depth inferred solely from a single monocular frame lacks direct observation of occluded rear contours, causing silhouette extrusion rather than genuine sculpted 3D relief.

Switching to a **3D generative shape prior** (`tencent/Hunyuan3D-2.1` Shape) paired with **multi-view diffusion painting** (`tencent/Hunyuan3D-2 / hunyuan3d-paint-v2-0`) and **native high-res real-photo front anchoring** breaks through the parametric flatness limit while staying strictly single-frame.

## 2. Pure-PyTorch Architecture & Constraints

To keep Windows setup friction-free and avoid requiring MSVC/CUDA C++ toolchains:

- **Zero compiled extensions:** No `custom_rasterizer`, `nvdiffrast`, or `xatlas`. All geometry extraction (`skimage.measure.marching_cubes`), multi-view orthographic/perspective rasterization, and fusion run in pure PyTorch / NumPy / SciPy.
- **Sequential stage offloading (`6.42 GB` peak VRAM):** DINOv2-Large, `HunYuanDiTPlain`, `ShapeDecoderVAE`, Paint `AutoencoderKL` (encode/decode), and dual-stream `UNet2p5DConditionModel` load and unload one stage at a time, staying well under the `14.5 GB` E2E budget on a 16 GB RTX 4090 Laptop GPU.
- **Baked text conditioning:** Using `learned_text_clip_gen` and `learned_text_clip_ref` embeddings baked into the Paint UNet eliminates loading `CLIPTextModel`, saving `~1.4 GB` VRAM.
- **Attribution & isolation:** Carries the required *"Powered by Tencent Hunyuan"* notice in `README.md` under the Tencent Hunyuan Community License. `tools/gs_refine/` and `desktop/` remained untouched.

## 3. Core Geometric & Rendering Findings

Key fixes required to make pure-PyTorch Hunyuan3D produce coherent, upright, halo-free 3D Gaussians:

- **Interleaved DiT attention layout:** `HunYuanDiTPlain` stores upstream QKV/KV weights interleaved; matching `cat -> view -> split` is mandatory for valid latents.
- **Sentinel cleanup on Marching Cubes:** `np.nan` sentinel voxels produce non-finite `marching_cubes` vertices; stripping non-finite vertices before floater removal prevents downstream NaNs.
- **Dual normal conventions:** Paint-v2-0 expects unflipped `vertex_normals` for multi-view conditioning, while surface splat orientation and visibility require signed-volume `outward_normals`. Keeping both strictly separate avoids dark/inverted shading.
- **Canonical-to-OpenCV frame & isotropic alignment:** `canonical_to_opencv_base_rotation()` computes `diag([1, 1, -1]) @ w2c_front[:3, :3]`, and pure 7-DoF isotropic similarity alignment preserves genuine depth proportion (`Z/X ≈ 0.83–0.86`) without Z-axis flattening.
- **Paint background dilation:** Dilating synthesized Paint view colors into the background via `distance_transform_edt` eliminates grey silhouette halos around back-facing edges.
- **Surface splat packing:** Stratified barycentric surface-tangent sampling (`opacity=0.92`, `radius_factor=1.45`, `s_n=0.15*s_t`) yields dense, watertight coverage without point-cloud gaps.

## 4. Iteration 1 — Face Occlusion, Right-Cheek Bleed & Telephoto Depth (`443c2ca`)

Diagnosed on `DSC_1256-2.jpg` (`2932×2932`, subject at `11.56 m`):

### 4.1 Stage C Front-Projection Bugs

- A coarse point-splatted front Z-buffer with loose `eps_z` (~5 cm) allowed occluded collar and purple medal-ribbon pixels to bleed onto the neck.
- A wide front-photo blend cone (`cos ∈ [0.15, 0.42]`) smeared grazing right-cheek edge pixels across the cheek.
- Global 7-DoF alignment left ~12 px chin/jaw overhang, creating dark chin gashes.

**Fixes:** Added exact arbitrary-depth rectangular perspective triangle rasterization (`rasterize_depth_zbuffer` in `hunyuan3d_raster.py`, 40-bit normalized CUDA scatter-min with CPU fallback), tightened `eps_z = max(0.008, 0.018 * z_span)`, narrowed the blend cone (`_smoothstep(0.35, 0.65, -nrm_z)`, `front_vis < -0.30`), and added `dt_in` rim erosion.

### 4.2 Quantitative Telephoto `MoGe-3` Depth Finding

Testing whole-body raw `MoGe-3` depth sculpting (`P2`) dropped depth proportion from **`Z/X = 0.828` to `0.682`** and pancaked the hair bun. Measuring `MoGe-3` vs. Hunyuan3D mesh depth directly explained why:

| Region | Depth Correlation (`MoGe-3` vs. Mesh) | Metric Span Note |
| --- | --- | --- |
| Full body | `0.315` (poor — foreshortened telephoto depth) | Unreliable global Z target |
| Head (top 18%) | **`0.952`** (strong local correlation) | `z_moge = 0.093 m` vs. `z_mesh = 0.190 m` |

The affine mapping on the head region was `z_mesh ≈ 1.754 * z_moge - 8.713`.

**Fix:** `sculpt_mesh_front_to_moge` combines a gentle interior-pinned TPS XY silhouette snap with **head-only (top 18%) affine-matched SPD screened Laplacian CG sculpting**, preserving back/body volume (`Z/X = 0.851` on `256³`, `0.861` on `320³ / 40`). This single-pass path remains active for close-up portraits where no bust crop is needed.

## 5. Iteration 2 — Dual-Pass Bust Sculpting & Collar Grafting (`99287fc`)

After Iteration 1, three head/neck issues persisted on full-body photos: bloated/rounded face proportions, a nearly non-existent compressed neck, and slight right-vs-left cheek convexity asymmetry under a slight 3/4 gaze.

### 5.1 Token-Resolution Root Cause

In a `518×518` DINOv2 input framing a standing full-body photo, the head spans only **`~3×4 = 12` patch tokens**. Cropping head + shoulders into a dedicated bust pass expands the face to **`~21×21 = 441` tokens** — **~36× higher conditioning resolution** — and gives `Hunyuan3D-Paint-v2-0` ~25× sharper texture detail across the face, ears, neck, and hair.

### 5.2 Automatic Bust Detection (`hunyuan3d_bust.py`)

No UI toggle is required; `detect_bust_crop(rgb, mask)` triggers automatically only on full-body framing:

- Uses bundled OpenCV frontal and profile Haar cascades (`cv2.data.haarcascades`).
- Rejects jacket/chest false positives (e.g., on `DSC_1256-2.jpg`, Haar returned both the real face `(933, 403, 263, 263)` at `cy=534` and a larger chest box `(1025, 707, 360, 360)` at `cy=887`) by enforcing `cy <= y0 + 0.22 * subj_h`, `fw >= 0.04 * subj_h`, `fh <= 0.28 * subj_h`, and sorting topmost-first.
- Triggers only when `fh / subj_h < 0.28` (skips close-up portraits, which run single-pass `320³ / 40`).
- Provides a standing-silhouette neck-pinch fallback when Haar misses and `subj_h / subj_w >= 1.55`.
- Places the collar seam at `y_seam = int(y_neck + 0.24 * (y_cut - y_neck))` — raised from an earlier `0.45` cut to sit right at the collar-to-shoulder transition.

### 5.3 Batched Zero-Extra-VRAM Inference & Scheduler Bug Fix

`run_hunyuan3d_shape_batch` (`256³ / 30` default) and `run_hunyuan3d_paint_batch` execute `[full, bust]` sequentially inside each stage load, keeping peak VRAM identical at **`6.42 GB`**.

- **Bug caught by live GPU E2E:** Reusing `EulerAncestralDiscreteScheduler` across `[full, bust]` inside `run_hunyuan3d_paint_batch` left `step_index = 25` after the full-body loop, raising `IndexError: index 26 is out of bounds for dimension 0 with size 26` on the bust pass.
- **Fix:** Call `sched.set_timesteps(cfg.num_inference_steps, device=device)` at the start of `_run_denoise_loop` in `splat_studio/layered/hunyuan3d_paint.py`. (`hunyuan3d_shape.py` was already stateless across batch items.)

### 5.4 Seamless Joint 2D+3D Collar/Shoulder Grafting (`hunyuan3d_fuse.py`)

- **Joint alignment (`align_bust_to_body_and_silhouette`):** Pure 7-DoF isotropic similarity combining 2D bust silhouette Chamfer loss with a 3D collar/shoulder overlap `cKDTree` anchor (`40.0 * loss_3d`).
- **Collar seam blending (`_blend_bust_seam_to_body`):** Zero displacement above `y_neck_m`, then a smooth cubic ramp pulling lower bust collar/shoulders flush onto `full_verts_cv` at `y_seam_m` (clamped `<= 0.05 m`).
- **Grafting & texture matching:** Bust faces `y <= y_seam_m` + body faces `y > y_seam_m - 0.012`, `40%` bust / `60%` body splat budget, separate Paint baking and `_exposure_match_paint` against `fg_rgb`.
- **Back-seam color feathering (`_feather_bust_back_seam_color`):** Gently matches the back-of-bust jacket ratio to the body ring just below `y_seam_m`, eliminating the horizontal sage-green brightness seam on the `180°` back view.

## 6. Measured Progression & Benchmarks (`DSC_1256-2.jpg`, RTX 4090 Laptop 16 GB)

| Milestone | Commit | Total E2E Time | `complete_360` | Peak VRAM | Total / Subject Splats | Metric Span `[X, Y, Z]` | `Z/X` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline single-pass (`256³ / 30`) | `b6cf9af` | `125.14 s` | `82.02 s` | `6.42 GB` | `569,784` / `420,000` | `[0.746, 2.633, 0.621]` | `0.832` |
| Iteration 1 (`320³ / 40` + P1/P2b) | `443c2ca` | `136.61 s` | `92.64 s` | `6.42 GB` | `569,784` / `420,000` | `[0.727, 2.629, 0.627]` | `0.861` |
| Iteration 2 (Auto Dual-Pass Bust Graft) | `99287fc` | `182.93 s` | `129.41 s` | `6.42 GB` | `600,000` / `450,216` | `[0.744, 2.648, 0.620]` | `0.834` |

Additional Gate 0 / unit-test metrics for `99287fc`:

- Bust detection: `box=(684, 271, 1373, 1069)`, `face=(936, 403, 1196, 663)`, `y_neck=702`, `y_seam=776`, `y_cut=1014`.
- Gate 0 bust pass: Shape `51.89 s` (`V=158,346`, `F=316,688`), Paint `31.36 s`, fused `420,000` splats (`168,000` bust), `Z/X = 0.839`.
- Full test suite: `pytest -v` **`164 passed, 5 skipped`** (`31.39 s`), live E2E **`1 passed`** (`182.93 s`), `node --test` **`33/33 passed`** (`0.84 s`), `ruff`/`mypy` strict clean across `74` source files, AST function audit **`0` over-limit functions**.
- Visual result: slim oval face, distinct slender neck emerging from a crisp 3D sculpted zip collar with wrapping purple medal ribbon, balanced symmetric cheeks, and seamless `180°` back jacket.

## 7. Remaining Limitations & Future Work

- **Slight Paint-v2-0 cheek shading crease:** On `+45°`/`+90°` closeups under a 3/4 gaze, `Hunyuan3D-Paint-v2-0` still introduces a subtle texture shading crease near the left cheek/mouth corner, even though underlying geometry is slim and symmetric.
- **Dual-pass runtime:** Full-body reconstruction runs in `~183 s` (`~46 s` slower than Iteration 1 single-pass) due to the second Shape + Paint pass. Caching or distilling fewer inference steps on the full-body pass could recover latency without hurting head quality.
- **Multi-subject & extreme occlusion:** `detect_bust_crop` assumes a single primary human subject per cutout; extreme side/back-turned poses fall back to the neck-pinch heuristic or single-pass `320³ / 40`.

## Related Files

- `splat_studio/layered/hunyuan3d_bust.py` — automatic Haar/neck-pinch bust crop & seam detector
- `splat_studio/layered/hunyuan3d_shape.py` — pure-PyTorch DINOv2, MoE DiT, ShapeVAE, batched runner
- `splat_studio/layered/hunyuan3d_raster.py` — Paint orthographic & exact perspective triangle Z-buffer rasterizers
- `splat_studio/layered/hunyuan3d_paint.py` — dual-stream Paint-v2-0 UNet, batched runner, scheduler reset
- `splat_studio/layered/hunyuan3d.py` — checkpoint resolver & automatic dual-pass vs. portrait orchestrator
- `splat_studio/layered/hunyuan3d_fuse.py` — alignment, head-only MoGe-3 sculpting, collar grafting, back-seam feathering
- `docs/kb/run-history.md` — chronological verification entries
- `docs/kb/tools.md` & `docs/kb/decisions.md` — system architecture and standing decisions
