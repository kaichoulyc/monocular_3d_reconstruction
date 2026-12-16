# Hybrid Inverse-Depth Alignment for MoGe-2 Inpainted Background

**Date:** 2026-12-16
**Mode:** Subject Focus (`bg_model="moge"`)

## Intent & Problem

When viewing a layered scene in **Subject Focus (`bg_model="moge"`)**, both the behind-subject LaMa cut-out hole and the four pre-outpainted outer borders can stand out from the real background in depth:
1. A smoothed per-pixel scale ratio map smears across the frame border and hole boundary, leaving a visible depth step/ledge where real pixels meet inpainted pixels.
2. Soft LaMa-filled textures cause MoGe-2 to drift or bulge forward on outer borders and inside holes.
3. Running Pass 1 MoGe-2 on the padded canvas creates a field-of-view mismatch against Pass 2 on the original image.

## Goals / Non-Goals / Anti-Goals

- **Goals:** Zero depth step at both the cut-out hole boundary and all four frame edges; drift-free straight walls/floors on outer borders; subtle multi-plane structure preserved inside behind-subject holes; flush surface normals in all filled regions; exact preservation of unmasked Pass 2 background geometry and normals.
- **Non-Goals:** Changing ML-SHARP (`bg_model="sharp"`), Full Scene mode, or foreground lifting.
- **Anti-Goals:** Spurious forward bulges inside the cut-out hole or depth explosions on steep outer edges.

## Approaches Considered

1. **Option 1 — Single-pass continuation:** Drop Pass 1 MoGe-2 and solve smooth `1 / Z` continuation everywhere from unmasked pixels. Fast and seam-free, but smooths across multi-plane transitions (e.g. floor-to-wall creases) inside large holes.
2. **Option 2 — Two-pass Poisson stitching everywhere:** Keep Pass 1 on the padded image and solve Poisson across both hole and outer borders. Eliminates seams, but Pass 1 can still bend blurry one-sided outer borders.
3. **Option 3 — Hybrid (Selected):** Because generation speed is not a constraint, combine **damped Poisson `1 / Z` stitching inside the cut-out hole** (guided by Pass 1 run on the unpadded interior image at exact Pass 2 FOV/resolution) with **damped `1 / Z` edge-slope continuation on the four outer borders**, followed by **surface normal recomputation** on filled regions.

## Architecture

Implemented in `sharp_studio/layered/bg_align.py` (`align_moge_background(MogeBgAlignInput)`) and wired into `LayeredRunner._run_moge_bg_and_fg` (`sharp_studio/layered/pipeline.py`):

1. **Pass 1 on unpadded interior:** `bg_rgb[pad:pad+H, pad:pad+W]` matches Pass 2's `(H, W)` resolution and FOV.
2. **Stage 1 (Cut-out hole):** Lock unmasked pixels to Pass 2 `1 / Z`, solve a sparse 5-point Poisson system in `1 / Z` (at `<= 256px` long edge) guided by boundary-scaled, `0.5`-damped Pass 1 `1 / Z` gradients, clamp hole values to surrounding real background `1 / Z` bounds, upsample, and overwrite only `hole_mask > 0`.
3. **Stage 2 (Four outer borders):** Separable horizontal-then-vertical damped edge-slope extrapolation in `1 / Z` outward from the completed interior frame edges, reconstructed along exact pinhole camera rays.
4. **Stage 3 (Normals & compositing):** Recompute surface normals on `(H_ext, W_ext)` from the stitched 3D point grid (orientation-matched to Pass 2) and composite exact Pass 2 `fg_pts` and `fg_nrm` on all unmasked real background pixels.
