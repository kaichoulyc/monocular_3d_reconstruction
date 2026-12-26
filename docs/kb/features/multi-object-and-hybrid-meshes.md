# Multi-Object Extraction, UV-Mapped FlexiCubes Meshes & Hybrid 3D Viewer

Verified against: `3e4a1e4` (+ Multi-Item 3D Transformation & Cutout/Inpainting)

## Purpose

This subsystem detects individual foreground objects (vehicles, street props, or arbitrary COCO classes) in wide or telephoto street photographs, reconstructs each object as a 3D Gaussian cloud via **SAM 3D Objects**, optionally decodes watertight **FlexiCubes** `.glb` meshes baked with `2048×2048` lossless UV-mapped PNG textures (combining 20-view 3DGS renders with unscaled native full-resolution photo projection), and lets users inspect them alongside the surrounding Full-SH 3DGS scene in an inline **Hybrid 3D** viewer (`Spark + Three.js`).

## End-to-End Pipeline & Data Flow

1. **Detection & Mask Curation (`splat_studio/scene_objects/segmenter.py`):**
   - Lazy-loads **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`).
   - Supports `--class-preset vehicles|street|all` (`"*"` wildcard) and custom `--classes` / `--masks-dir`.
   - In `--tiled` mode, `predict_tiled` combines a global pass with overlapping tile passes (`--tile-size 1024`, `--tile-overlap 0.25`, default `--max-edge 2560`, `--max-objects 12`) using edge-aware NMS (`merge_tiled_detections`) that prefers unclipped tile masks for small/distant objects and global masks for large foreground objects.
   - Runs an automatic exterior `person` occluder pass (skipping interior drivers `>= 65%` enclosed inside a vehicle mask).
   - Seals interior windshield/cutout holes via `scipy.ndimage.binary_fill_holes` + `5×5` ellipse morphological close.
   - Filters straddling bottom/side partial slivers **prior to truncation** (`--max-occlusion-ratio 0.35`, overridable via `--keep-partial-objects`), marking skipped closer masks as `claimed` so cascading slivers behind them are also rejected.
   - Ranks detections by prominence (`area_px / max(median_depth_m, 0.5)`), orders front-to-back by metric depth, resolves overlap, and stores per-object `occluder_mask` unions.
2. **Stage-Batched SAM 3D Reconstruction (`splat_studio/scene_objects/cli.py`, `splat_studio/layered/sam3d*.py`):**
   - Runs `Sam3DObjectsModel.predict_batch`, loading each checkpoint stage once per batch to keep VRAM flat.
   - Applies occlusion-aware bounded 9-DoF silhouette/depth alignment (`occluder_mask` zeroes `dt_out` penalty and excludes closer occluders from RGB sampling so partially hidden vehicles are not squashed).
   - Unloads stages cleanly between steps.
3. **Watertight FlexiCubes Mesh Decoding & Cleaning (`sam3d_mesh.py`, `mesh_export.py`):** *(When `--export-meshes` is enabled.)*
   - `SLatMeshDecoder` clamps sparse narrow-band boundary corners (`counts < 8`) to `sdf_avg.clamp(min=1e-3)` in `_scatter_corner_attributes` so dual quads close cleanly into watertight shells.
   - Cleans meshes via dust-island pruning, `fill_holes`, `fast_simplification` quadric decimation (`--max-mesh-faces 50000`), non-shrinking Taubin smoothing, outward-winding guard, and component-only exterior culling (`cull_interior_components`, keeping the largest shell and components with `>= 2%` visible exterior faces — never punching per-face holes into exterior shells).
   - Applies front-anchored longitudinal class aspect-ratio priors (`CLASS_ASPECT_PRIORS`: `bus (3.2, 3.9, 5.5, 10.8)`, `truck (2.3, 2.8, 3.2, 7.5)`, `car (1.9, 2.3, 2.2, 5.0)`, disableable with `--no-class-length-priors`) consistently to both mesh and Gaussians (`compute_front_anchored_stretch`, `apply_stretch_to_mesh`, `apply_stretch_to_gaussians`).
4. **Full-Quality UV-Mapped Lossless PNG Baking (`gs_render.py`, `mesh_bake.py`, `mesh_export.py`):**
   - `xatlas` unwraps each mesh (`2048×2048`, `padding=4`, `blockAlign=True`).
   - `gs_render.py` renders 20 surrounding OpenCV views of the object's 3DGS cloud in pure PyTorch (de-premultiplied linear RGB + alpha).
   - `mesh_bake.py` rasterizes a GPU UV G-buffer (`rasterize_uv_gbuffer`) and camera triangle Z-buffer (`rasterize_camera_zbuffer`), bakes side/roof/back texels from the 20 3DGS renders with kNN fallback (`bake_multiview_gs_to_uv`), projects front texels from the **unscaled native full-resolution photo** (`project_native_photo_to_uv`, eroded silhouette + occluder exclusion), matches linear exposure and blends across grazing angles (`match_exposure_and_blend`), and dilates UV gutters via EDT (`dilate_uv_gutters`).
   - Exports lossless PNG-embedded `KHR_materials_unlit` `.glb` files (plus optional standalone `*_albedo.png` unless `--no-save-texture-png`) with area-weighted vertex normals.
5. **Versioned Objects Bundle (`bundle.py`, `schema_version = 1`):**
   - Writes `manifest.json`, `masks/<id>.png`, `objects/<id>.pt` (metric OpenCV `means`, `quats_wxyz`, `scales`, `opacities`, `colors_linear`, `front_mask`), optional `objects/<id>.glb` + `objects/<id>_albedo.png`, and color-coded `preview_masks.png`.
   - Exchanged across the root Python `3.12` / `tools/gs_refine` Python `3.10` boundary so neither environment pollutes the other.
6. **Hybrid Export & Native Viewer (`tools/gs_refine/`, `serve.py`, `frontend/src/engines/hybridEngine.js`, `frontend/src/components/studio/`):**
   - `gs-refine --hybrid-dir <dir>` tracks `obj_owner` per splat across optimization and exports `street_3dgs.ply`, lossless-scaled `objects/*.glb`, per-object fallback `objects/*_splat.ply`, `fused_3dgs.ply`, and `scene.json`.
   - `HybridEngine` (`frontend/src/engines/hybridEngine.js`) renders **Spark (`@sparkjsdev/spark`) + Three.js** natively inside the main Splat Studio **Optical Darkroom** SPA (zero `<iframe>`, zero separate viewer HTML), unifying `manifest.objects` (cars + unique prompt-extracted items) and `manifest.instances` (hero-instanced prompt items) in one **Scene Outliner**. Switching tabs pauses/resumes the `rAF` loop without tearing down the WebGL context.
   - Supports `Hybrid | Meshes Only | Street Splats | Fused Splats`, `Unlit Photo | Lit PBR` shading, `Wireframe` (`W`), `Brightness`, **3D raycast click-to-select & hover bounding-box highlight** (synced live to the Studio accent color), floating projected 3D object tag, smooth **fly-to-object** (`F` / double-click / Focus button), interactive **Axis Gizmo** (`Front/Top/Side`), **Original Photo Compare Overlay** (`0–100%`, `C` toggles `50%`, vertically FOV-aligned), **Scene Outliner** with search, dynamic class filter chips, batch buttons (`All Mesh`, `All Splat`, `All Off`, `Reset len`), per-object **`Mesh | Splat | Off`** lazy fallback toggles (`M`/`S`/`H`, persisted to `scene.json` via `PATCH /api/scenes/{ref}/props/visibility`), `Inst`/`Cut` micro-badges, a live front-anchored **`Length`** slider (`0.5×–2.5×` for non-instanced objects), and quick **`Cut out & Inpaint Active`** / **`Restore Street`** actions for prompt-extracted items.
   - Served standalone via `python -m splat_studio.scene_objects.serve <hybrid_dir> --port 8769` (`/?hybrid=/scene/scene.json`); legacy `/hybrid.html?scene=<url>` redirects cleanly to `/?hybrid=<url>`.
7. **Blender Export & Open in Blender (`splat_studio/scene_objects/blender_export.py`, `templates/open_in_blender.py.tmpl`):**
   - Generates a self-contained, zero-dependency `open_in_blender.py` script (compatible with Blender `3.6–5.x`) that builds a `SplatStudio_Hybrid` collection hierarchy (`Camera`, `Objects`, `Instances`, `Splats`, `Lights`), optionally builds a standalone `hybrid_scene.blend` headlessly (`--background --factory-startup`), launches Blender GUI detached, or packs visible `objects/*.glb` + placed `instances` into a single `hybrid_meshes.glb`.
   - **Coordinate alignment:** OpenCV (`street_3dgs.ply`, `fused_3dgs.ply`, `objects/*_splat.ply`, `lights[*].position_cv`) maps via `Rx(-90°)` `(x, y, z) -> (x, z, -y)`; glTF Y-up (`objects/*.glb` imported automatically by Blender's glTF importer, `instances[*].position_gltf`, `camera_motion.keyframes`) maps via `Rx(+90°)` `(x, y, z) -> (x, -z, y)`, with instance scales `(sx, sz, sy)` and `rotation_euler = (0, 0, rotation_y)`.
   - **Camera & Lights:** Sets vertical-fit camera (`sensor_height = 24.0`, exact `focal_px / H` lens mm) at `(0, 0, 0)` looking down `+Y` (`rotation_euler = (π/2, 0, 0)`), `Camera_Pivot` at `(0, pivot_depth_m, 0)`, optional `effects.json` `custom_path` keyframes (`ping_pong`, `closed`, `one_way`), and `POINT`/`SPOT` lights matching `computeBeamDirectionGltf` in `lightFx.js`.
   - **Zero-addon 3DGS fallback + KIRI detection:** Parses binary little-endian 3DGS `.ply` files with vectorized NumPy, filters non-finite/low-opacity splats (`min_opacity=0.05`), importance-caps to `--max-splats` (default `400000`), converts SH0 DC → linear RGB + alpha and log-scale → radius, and attaches a reusable Geometry Nodes `SplatStudio_PointSplats` modifier (`Mesh to Points` → `Emission`). Uses Blender's KIRI 3DGS operator automatically if installed (`--splat-mode auto|kiri|points|none`).
   - **Shading parity:** `--shading lit` rewires imported unlit/Emission materials to `Principled BSDF` preserving the baked `Image Texture` (handling Blender 4+ `"Specular IOR Level"` vs. 3.6 `"Specular"`).

## Key Invariants & Edge Cases

- `xatlas`, `fast-simplification`, and `trimesh` install from prebuilt Windows `cp312` wheels in root `pyproject.toml` with zero C++/CUDA compiler required.
- `_scale_glb_positions_lossless` in `gs-refine` scales vertex positions without re-encoding embedded PNG bytes, `TEXCOORD_0`, `NORMAL`, or `KHR_materials_unlit`.
- `binary_fill_holes` runs before occlusion checks and truncation so interior glass/driver holes do not split masks or fail silhouette alignment.
- Straddling closer masks that fail partial-sliver checks are still marked `claimed` to prevent cascading sliver detections behind them.
- `cull_interior_components` operates strictly at connected-component granularity so exterior shells stay watertight.
- `find_blender_executable` validates explicit overrides (`blender_path` / `--blender-bin`) to ensure the file exists and its stem starts with `blender`, preventing arbitrary executable launches.

## Controls, API & CLI

- **Web UI (Full Scene & Hybrid 3D):** **SAM 3D Objects**, **UV PNG Meshes**, **Objects scope** (`Vehicles | Street | All`), unified top-bar **`Photo | Mask | 3D Splat | Hybrid 3D`** mode switcher, **Scene Outliner** (search, class filters, batch actions), 3D object picking + `F` fly-to, **Photo Overlay** slider, **Blender** export section (**Open in Blender**, **`.py Script`**, **`.blend`**, **`Meshes .glb`**), **Appearance** accent palette switcher, **Zen mode** (`Z`), and **Shortcuts** (`?`).
- **API:** `GET /api/jobs/{id}/hybrid/{rel_path:path}` and `GET /api/autosaves/{folder}/hybrid/{rel_path:path}` serve hybrid artifacts safely (including `.py` and `.blend`). Ready scenes return both `scene["hybrid_scene_url"]` (raw `scene.json` URL) and `scene["hybrid_url"]` (`/?hybrid=<scene_json_url>`). Blender endpoints under `/api/scenes/{scene_ref}/blender/`: `GET status`, `POST export` (`action: "script" | "launch" | "build_blend" | "glb"`), `GET script`, `GET blend`, and `GET meshes.glb`.
- **CLI:**
  - `uv run --no-sync python -m splat_studio.scene_objects <image> -o <bundle_dir>` (`--masks-only`, `--masks-dir`, `--classes`, `--class-preset vehicles|street|all`, `--max-objects`, `--max-occlusion-ratio`, `--keep-partial-objects`, `--tiled`, `--tile-size`, `--tile-overlap`, `--max-edge`, `--export-meshes`, `--max-mesh-faces`, `--mesh-tex-size 512|1024|2048|4096`, `--no-save-texture-png`, `--no-class-length-priors`, `--seed`).
  - `uv run --no-sync python -m splat_studio.scene_objects.serve <hybrid_dir> --port 8769`.
  - `uv run --no-sync python -m splat_studio.scene_objects.blender_export <hybrid_dir>` (`--output-script PATH`, `--build-blend [PATH]`, `--launch`, `--export-glb [PATH]`, `--shading unlit|lit`, `--max-splats N`, `--no-splats`, `--include-fused`, `--splat-mode auto|points|kiri|none`, `--blender-bin PATH`). Env vars: `SPLAT_BLENDER_BIN`, `BLENDER_PATH`.

## Fallbacks & Failure Modes

- If a FlexiCubes mesh looks suboptimal for a specific vehicle, switch that object live to **`Splat`** in the Hybrid 3D viewer to lazy-load its matched `objects/<id>_splat.ply` fallback without re-running reconstruction.
- **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`) Model Zoo weights are **CC BY-NC 4.0** (non-commercial), and **SAM 3D Objects** (`facebook/sam-3d-objects`) is gated under the **SAM License**; missing HF auth disables object extraction without affecting basic Web UI modes.
