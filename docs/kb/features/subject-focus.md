# Subject Focus (`Focus` / Layered Mode)

Verified against: `ce4a872` (+ `Edge softness` `0..30px` & `Refine Edges (BiRefNet)` rerun)

## Purpose

**Subject Focus** (`mode="layered"`) turns a single photograph into a clean, tilt-explorable layered 3D Gaussian scene (`±9°` parallax in Framed mode, or unrestricted in Free 3D) by separating the foreground subject from the occluded background, reconstructing both layers in unified metric geometry, and keeping reconstructed behind-subject background splats from poking through the subject silhouette.

## End-to-End Pipeline & Data Flow

1. **Phase 1 — Upload & Matting (`POST /api/jobs?mode=layered`):**
   - Validates and loads the image via `read_image` (EXIF transpose, focal length extraction from EXIF tags `41989`/`37386` with 30 mm fallback).
   - `SubjectMattingModel` (`splat_studio/layered/matting.py`) runs **BiRefNet** (`ZhengPeng7/BiRefNet`) to generate an 8-bit grayscale subject alpha mask and computes `coverage` / `is_no_subject`.
   - The job pauses at `phase="awaiting_mask"`, exposing `GET /api/jobs/{id}/mask`.
2. **Interactive Mask Refinement, SAM 3 & Background Defocus (`web/mask_editor.js`, `splat_studio/layered/sam3_refine.py`, `splat_studio/layered/defocus.py`):**
   - Users inspect the mask in `Overlay`, `Cutout`, or `Defocus` mode, paint with `Add` / `Erase` brushes (with `Undo` / `Reset`), tune morphological `Edge grow` (`-10..+10px`) and Gaussian `Edge softness` (`0..30px`, rendered via a 2-pass `O(1)` sliding-window box blur in `web/mask_editor.js`), click **Refine Edges (BiRefNet)** (`POST /api/jobs/{id}/refine-birefnet`) to rerun BiRefNet tightly around their fixed subject mask, and choose `Inpaint` vs. `No inpaint`.
   - **SAM 3 refinement (`Tool Mode: SAM 3`, requires `transformers>=5.0` and gated `facebook/sam3` access):** Uses a two-step **Select, then Act** workflow so users never juggle nested `+ Add`/`− Remove` and `+ Include`/`− Exclude` toggles:
     - **1. Select object** — either via **multi-point prompts (`Sam3TrackerModel`)** (left-click cyan **Pick** / right-click amber **Trim** pins; click an existing pin to remove it; cached image embeddings) or **concept / instance prompts (`Sam3Model`)** (`POST /api/jobs/{id}/sam-text`, clickable `#1 · 94%` chips, `All` / `None`). Active selections render as a bright **cyan highlight + contour outline** over the current mask view.
     - **2. Apply to subject** — click **`Add to Subject`**, **`Remove from Subject`**, or **`Replace Subject`** (hovering any button live-previews the exact resulting mask before committing). Committing pushes a single snapshot onto the 20-step `Undo` stack; `Escape` clears an active selection. `Sam3Refiner.unload()` always releases GPU VRAM before Phase 2 3D reconstruction starts.
   - Users can adjust **Background defocus** strength (`0%–100%`, default `50%`) to preview out-of-focus non-subject regions in real time (downsampled `O(1)` sliding-window normalized-convolution blur in `web/mask_editor.js`, auto-switching to `Defocus` view on slider drag) and click **Export Focus PNG** (`POST /api/jobs/{id}/focus-image`) to download a full-resolution lossless PNG (`<name>-focus.png`) with the sharp subject composited over a halo-free defocused background. Exporting keeps the job paused in `awaiting_mask` (refreshing `_paused_at`) without modifying the stored mask or affecting 3D reconstruction (which remains sharp).
   - Users can also switch the paused job to `Full Scene` before resuming.
3. **Phase 2 — Sequential Reconstruction (`POST /api/jobs/{id}/reconstruct`):**
   - `LayeredRunner.reconstruct` (`splat_studio/layered/pipeline.py`) runs each heavy stage sequentially with explicit unloading and `torch.cuda.empty_cache()` between stages:
     1. **Mask post-processing (`matting.py`):** Applies `MaskSettings` (`edge_grow`, `edge_feather`, `inpaint_bg`) via `postprocess_mask` and creates the dilated `hole_mask` (`dilate_inpaint_mask`).
     2. **Inpainting & border outpainting (`inpaint.py`):** Computes symmetric tilt-matched padding (`compute_tilt_border_pad`, matched to `9°` max tilt / `0.2` coverage) via `pad_for_outpaint`, and runs **LaMa** (`models/big-lama.pt`) to fill the occluded subject hole (when `inpaint_bg=True`) and outpaint the four outer borders.
     3. **Two-pass geometry (`foreground.py`, `moge3.py`):** Runs **MoGe-3** (`microsoft/moge-3-vitl` by default, or **MoGe-2** when `SPLAT_MOGE_VERSION=2`) on the unpadded inpainted background (Pass 1) and the original photo (Pass 2).
     4. **Inverse-depth alignment (`bg_align.py`):** `align_moge_background` aligns Pass 1 background geometry to Pass 2 on shared real background pixels, solves a damped Poisson `1/Z` system across the occluded `hole_mask`, extrapolates damped `1/Z` edge slopes across the four outpainted borders, and recomputes unit surface normals.
     5. **Foreground & background lifting (`foreground.py`):** Cleans flying silhouette rim depth (`clean_foreground_edge_depth`), reduces edge color bleed (`decontaminate_edge_colors`), and lifts both layers into pixel-aligned, SVD-oriented `Gaussians3D` in NDC space.
     6. **Occlusion guard, budget merge & packing (`merge.py`, `viewer_pack.py`):** `push_in_hole_bg_behind_fg` ensures in-hole background splats stay behind foreground depth `Z` and radial distance `R` without disturbing real outside background depth. `_resolve_fg_budget` reassigns unused BG splat slots to FG, `pack_budgeted_scene` serializes BG before FG on distance ties, and the server writes `.spv1` (`SPV1`), `.splat`, and retained `.pt` for on-demand metric `.ply` export.

## Models, Algorithms & Coordinate Spaces

- **SAM 3 (`facebook/sam3`, `splat_studio/layered/sam3_refine.py`):** Gated Meta model loaded lazily via `transformers>=5.0` (`Sam3TrackerModel` with `multimask_output=True`, cached embeddings, and `mask_threshold=0.0, binarize=True` because raw logits are classification scores, not opacity mattes; `Sam3Model` for text/concept instance segmentation). Both paths run `_clean_sam_binary_mask` to fill tiny interior pinholes (`<= 0.5%` of FG area, minimum `64 px`) while preserving holes containing negative `Trim` points and dropping tiny isolated sprinkles (`< 64 px`). At most one of the two SAM 3 models stays on device at once to cap VRAM.
- **BiRefNet** (`ZhengPeng7/BiRefNet`): High-resolution dichotomous image segmentation producing the initial `[0, 255]` alpha matte (loaded with `low_cpu_mem_usage=False` and cast to `.float()` for `transformers 5.x` compatibility). `refine_mask_with_birefnet` supports a second tight pass on a user-fixed mask: it pads the foreground bounding box (`12%`, min `24px`), builds softened elliptical outer dilation and inner erosion envelopes (`band = clamp(1.0%, 8..18px)`, `sigma = max(2.0, band * 0.25)`), blurs far distractors outside the dilated band (`sigma = max(8.0, band * 0.75)`), runs BiRefNet at `1024×1024`, and gates output via `max(biref * outer_soft, inner_soft)` so fine hair/edges recover cleanly without bleeding into adjacent same-color distractors or reopening interior holes.
- **LaMa** (`models/big-lama.pt`, TorchScript): Fourier-convolution inpainting for occluded behind-subject holes and symmetric tilt border outpainting.
- **Pure-PyTorch MoGe-3 (`splat_studio/layered/moge3.py`):** Pairs the shared `moge.model.v2.MoGeModel` ViT-L backbone (`remap_output="exp"`) with a pure-PyTorch 5-level `Sparse3DUNet` refiner (`[32, 64, 128, 256, 512]` channels, `refiner_depth_resolution=256.0`, `NeighborCache` packed `int64` sort + `torch.searchsorted`, active-edge `SubmanifoldConv3d`, `PoolDown`/`NearestUp`, FP32 `voxelize`). Runs identically on CUDA and CPU with zero `FlexGEMM`/`Triton` dependencies.
- **Uniform Pinhole Lifting:** Uses `_pinhole_points_from_depth` and `INTER_AREA` normal downsampling instead of `INTER_NEAREST` `(X, Y)` strides to prevent square waffle-grid artifacts at high foreground resolution.
- **Anisotropic Grazing Stretching:** Tangentially stretches slanted-surface Gaussians (`max_grazing_stretch=3.0` FG, `12.0` BG) and applies overlap-compensated opacity (`opacity_overlap=2.5`, `radius_factor=1.25`, `alpha_threshold=0.08`) so floors and walls remain gap-free without bloating silhouettes.
- **Background Defocus (`splat_studio/layered/defocus.py`):** Uses normalized convolution over background-only pixels (`bg_weight = clip(1 - alpha * 1.5, 0, 1)`) so bright foreground colors do not bleed into defocused background silhouettes. Resolution-independent sigma follows `max(0.5, max(W, H) * 0.025 * strength^1.35)` (`0.0` returns an exact RGB copy). For `sigma > 8.0`, Gaussian blur downscales with `INTER_AREA`, blurs at `sigma <= 8.0`, and upscales with `INTER_LINEAR` before compositing the full-resolution sharp subject.
- **Coordinate Space:** Lifting occurs in metric/NDC camera space (`+X` right, `+Y` down, `+Z` forward); unprojection via `splat_studio/gaussians.py` emits metric OpenCV coordinates for `.ply` and `SPV1`.

## Key Invariants & Edge Cases

- Opacities are clamped before logit conversion so exported `.ply` files never contain `NaN`/`Inf`.
- When `inpaint_bg=False`, the pipeline skips hole inpainting and filters background splats inside the cutout mask so no ghost subject texture remains behind the lifted foreground.
- `_budget_fg_config` dynamically scales foreground resolution (`max_long_edge=4096`) to fill up to the viewer splat budget without exceeding `SPLAT_VIEW_SPLATS`.
- `push_in_hole_bg_behind_fg` only modifies splats inside `hole_mask`, leaving unoccluded real background depth untouched.
- BG splats are emitted before FG splats on equal-distance ties so subject edges win cleanly.

## Controls, API & Environment Variables

- **UI:** Mode toggle `Focus` (or `Subject Focus` in Mask Preview), Mask Editor controls (`Overlay`/`Cutout`/`Defocus`, `Brush`/`SAM 3`, `Add`/`Erase`, `Brush`, SAM 3 `Pick`/`Trim` pins, `Undo pin`, `Clear`, **Find by concept**, instance chips, `Add to Subject`/`Remove from Subject`/`Replace Subject` with hover preview, `Edge grow` `-10..+10px`, `Edge softness` `0..30px`, `Refine Edges (BiRefNet)`, `Background defocus`, `Export Focus PNG` / bottom HUD `Export PNG`, `Inpaint`/`No inpaint`, `Undo`, `Reset`, `Switch to Full Scene`, `Reconstruct 3D`).
- **API:** `POST /api/jobs?mode=layered`, `GET /api/jobs/{id}/mask`, `POST /api/jobs/{id}/sam-points`, `POST /api/jobs/{id}/sam-text`, `GET /api/jobs/{id}/sam-instances/{index}`, `POST /api/jobs/{id}/refine-birefnet` (optional multipart `mask` or stored disk mask; unloads SAM 3, returns full-res grayscale `image/png` without mutating `{id}.mask.png` or leaving `awaiting_mask`), `POST /api/jobs/{id}/focus-image` (JSON or multipart edited `mask`, `defocus_strength` in `[0, 1]`, `edge_grow`, `edge_feather`; returns full-res `image/png` attachment without advancing the job), `POST /api/jobs/{id}/reconstruct` (multipart edited `mask`, `edge_grow`, `edge_feather`, `inpaint_bg`), `DELETE /api/jobs/{id}`, `GET /api/jobs/{id}/viewer`, `GET /api/jobs/{id}/scene`, `POST`/`GET /api/jobs/{id}/scene.ply`.
- **Env vars:** `SPLAT_MOGE_VERSION` (`3` default | `2`), `SPLAT_MOGE_REFINE_STEPS` (`0`–`3`, default `3`), `SPLAT_SAM3_MODEL` (default `facebook/sam3`), `SPLAT_SAM3_DIR` (optional local directory), `HF_TOKEN`, `SPLAT_TORCH_DEVICE` (`auto` | `cuda` | `mps` | `cpu`), `SPLAT_VIEW_SPLATS` (default `2500000`).

## Fallbacks & Failure Modes

- Setting `SPLAT_MOGE_VERSION=2` falls back cleanly to `microsoft/moge-2-vitl-normal` (also used as the parity oracle for Desktop ONNX export).
- If BiRefNet detects almost no foreground (`is_no_subject`), the Mask Preview shows a warning banner letting the user paint manually or switch to `Full Scene`.
- In the standalone native Rust Desktop app (`desktop/`), `Subject Focus` mirrors this architecture using ONNX Runtime (`birefnet.onnx`, `lama.onnx`, `moge2.onnx`).
