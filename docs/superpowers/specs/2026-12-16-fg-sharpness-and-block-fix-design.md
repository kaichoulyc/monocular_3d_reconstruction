# Foreground Native Sharpness, Waffle-Grid Fix & Anti-Bloat Viewer

Date: 2026-12-16
Status: Approved (Option 2)

## Root Causes

1. **Square-block waffle grid (`sharp_studio/layered/foreground.py`)**:
   `_downsample_inputs` resized `points_3d` with `cv2.INTER_NEAREST`. On non-integer downscale ratios (e.g. `1955 x 2932` -> `1024 x 1536`, ratio `1.909`), `(X, Y)` splat coordinates snap unevenly between `1 px` and `2 px` steps, bunching adjacent rows/columns while pulling neighbors apart into visible square waffle tiles.
2. **Screen-door pinholes (`sharp_studio/layered/pipeline.py`)**:
   `_DEFAULT_FG_CONFIG.radius_factor = 0.85` shrank Gaussian disks slightly below lattice diagonal coverage, leaving tiny dark gaps between adjacent interior splats when zoomed in.
3. **Underutilized foreground resolution & base-zoom silhouette bloom (`pipeline.py`, `merge.py`, `foreground.py`, `server.py`, `web/viewer.js`)**:
   - Hard-capping FG at `max_long_edge = 1536` discarded ~73% of pixels before masking (`218k` splats emitted out of `402k` budget on a `13.6%` subject portrait).
   - Fixed `+ 0.3` low-pass variance in `web/viewer.js` and `100%` edge replacement in `decontaminate_edge_colors` inflated silhouettes at base zoom (`~576 x 864`) and softened fine detail; `devicePixelRatio` was capped at `1.5`.
   - Telephoto grazing floors near 86 deg still showed faint residual lines at `max_grazing_stretch = 4.0`.

## Design (Option 2)

- **Uniform pinhole downsampling (`foreground.py`)**: When downsampling, resize only depth `Z` with `INTER_NEAREST` (preventing flying mid-air edge splats), reconstruct `(X, Y)` on an exact uniform pinhole pixel lattice via `_pinhole_points_from_depth`, resize normals with `INTER_AREA` before normalizing, and preserve exact NDC frame scaling (`base_ndc * scale`).
- **Alpha-weighted edge decontamination (`foreground.py`)**: Blend edge pixels smoothly toward estimated interior foreground colors weighted by `clip(alpha / 0.95, 0, 1)` rather than replacing dark antialiased outer pixels 100%, keeping solid interior pixels (`alpha >= 0.95`) untouched.
- **Budget-adaptive FG resolution & unused BG reallocation (`pipeline.py`, `merge.py`, `server.py`)**:
  - Increase default `SHARP_VIEW_SPLATS` to `1_000_000`.
  - `_resolve_fg_budget` guarantees at least `round(limit * 0.67)` for foreground while reassigning any unused background budget (`limit - bg_valid`) to foreground (e.g., ~800k FG when MoGe BG uses ~200k).
  - `_DEFAULT_FG_CONFIG` sets `max_long_edge=4096`, `alpha_threshold=0.08`, `radius_factor=1.25`, `normal_thickness=0.15`, `max_grazing_stretch=3.0`, `opacity_overlap=2.5`. `_budget_fg_config` keeps native resolution whenever masked FG pixels fit within `fg_budget` (clamped at `4096`), scaling proportionally only when needed.
  - Increase MoGe background `max_grazing_stretch` from `4.0` to `12.0`.
- **Crisper WebGL viewer (`web/viewer.js`)**: Lower screen-space EWA low-pass variance from `+ 0.3` to `+ 0.1` and raise `devicePixelRatio` cap from `1.5` to `2`.
