# Scene Effects, 3D Props, Light & Water Animations

Verified against: `54443f8`

## Purpose

This subsystem extends Splat Studio's native Rust `wgpu` **Hybrid 3D** viewer (`splat-render/src/hybrid.rs`) and `gs-refine` reconstruction pipeline with:

1. **Real-Time 3D Light-Source Animation** — Auto-detects headlights, taillights, red paper lanterns, streetlights, and traffic signals via SAM 3 + luminance/color peak clustering, unprojects them to metric 3D, and animates them at 60 FPS inside the native `wgpu` / WGSL renderer (`splat-render/src/hybrid.rs`, `hybrid_mesh.wgsl`, `shader.wgsl`) via `SplatFxLight` emissive bounce on street/fused/water phase-B splats, additive `fx_pipeline` glow/starburst billboards, Fresnel volumetric cones + headlight-only crossed axial blades (`beam_direction_cv`, forward `+Z` aim with per-light yaw/pitch), synchronized emissive/glow pulsing on swaying 3D lantern props (`is_light_prop_type`), up to 4 dynamic Lit PBR point lights, and click-to-place hand editing.
2. **Multi-Item Prompt-to-3D Transformation & Instanced Props (`lantern_assets.py`, `prop_inpaint.py`)** — Accepts a multi-item prompt list (comma/newline-separated queue) and **merges additively** into `hybrid/scene.json` without deleting existing cars or prior prompt categories. Each prompt is segmented separately via tiled open-vocabulary SAM 3 (with cross-prompt IoU deduplication `>= 0.55`) and reconstructed in a single stage-batched SAM 3D call in either **`Unique 3D`** mode (individual world-space `.glb` + `_splat.ply` per detected item inside `objects[]`) or **`Instanced Hero`** mode (`1–3` hero `.glb` assets per category inside `instances[]`, top-pivot for swaying props / bottom-center for ground props). Auto-lights (`auto_prop:<slug>`) and wind sway are gated to matching prompt keywords so benches, mailboxes, and statues stay grounded and unlit.
3. **Non-Destructive 3D Splat Cutout & Background Inpainting (`prop_inpaint.py`)** — Optionally cuts out active prompt items from `street_3dgs.ply` during extraction or on demand after disabling unwanted items 1-by-1. Creates a true copy `street_3dgs_base.ply` (hardlink-safe, never mutating `../scene.ply`), removes depth-gated foreground splats inside each active item's dilated `prop_masks/<id>.png` (preserving deeper background/sky splats and exporting removed splats as per-item `_splat.ply` fallbacks for instanced entries), inpaints holes via LaMa + MoGe-3 Poisson `1/Z` alignment scaled to the PLY's depth range, lifts hole pixels using the exact vertex `dtype` of `street_3dgs_base.ply` (`sh_degree=0` or `sh_degree=3` with `f_rest_*`), and supports one-click **Restore Street** rollback.
4. **GPU Water Animation & Flow Brush** — Auto-segments water via SAM 3 while subtracting dilated static subjects (birds, boats, people, rocks, piers), initializes an RGBA flow map from MoGe-3 surface slopes (`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`), renders `Calm Lake`, `Rippling River`, and *Make It Flow* dual-phase Eulerian `Waterfall Cascade` animations inside `shader.wgsl` (`SplatWaterUniforms`), adds optional periodic drifting lake mist planes (`mist_pipeline`), and provides an interactive 2D Flow Brush editor.
5. **Isolated AI Water Flow Extractor (`tools/water_flow/`)** — Optional isolated Python 3.12 CUDA 12.8 subproject running **LTX-Video** (`Lightricks/LTX-Video`, BF16 with CPU offload & tiled VAE) followed by `torchvision` **RAFT** dense optical flow to populate `flow_map.png` automatically.

## Coordinate Conventions

- **OpenCV Camera Space** (`.ply`, `GeometryData`, `splat-render` / `shader.wgsl`): `+X` right, `+Y` down, `+Z` forward. Photo UV projection: `u = (x/z)*(f/W)+0.5`, `v = (y/z)*(f/H)+0.5`.
- **glTF Y-up Space** (stored in `scene.json` `instances[]` / `camera_motion` / `.glb` assets; converted to OpenCV inside `splat-render/src/hybrid.rs`): `pos_gltf = (x_cv, -y_cv, -z_cv)`.

## End-to-End Architecture & Files

- **`tools/gs_refine/gs_refine/{objects, cli}.py`**: Empty-object `--hybrid-dir` export so every Full Scene gets a Hybrid 3D bundle.
- **`splat_studio/scene_effects/`**:
  - `schema.py` — Versioned `hybrid/effects.json` dataclasses (`SceneEffects` incl. `light_boost`, `ray_speed`, `wind_object_types`, `LightEmitter` incl. `cone_yaw_deg`/`cone_pitch_deg`/`ray_intensity`/`ray_speed`, `WaterEffect`, `MistEffect`, `CameraMotion`, `CameraKeyframe`). Unknown legacy keys (such as `"sky"`) are ignored on load and omitted on save.
  - `manifest.py` — `ensure_hybrid_manifest` creates minimal `hybrid/scene.json` for older/legacy autosaves.
  - `lights.py` — SAM 3 + bright/saturated core clustering into 3D `LightEmitter`s with deduplication and luminance fallback.
  - `water.py` — SAM 3 water minus static subjects, MoGe-3 slope classification & RGBA flow encoding, and `water_splats_b.ply` extraction for dual-phase advection.
  - `ai_water_flow.py` — Subprocess bridge invoking `tools/water_flow/.venv` (strips `VIRTUAL_ENV`).
  - `routes.py` — FastAPI `/api/scenes/{scene_ref}/effects*` endpoints supporting both live `job_id` and `autosave:<folder>`.
- **`splat_studio/scene_objects/lantern_assets.py`**, **`prop_inpaint.py`** & **`segmenter.py` (`Sam3ConceptSegmenter`)**: Per-prompt tiled SAM 3 segmentation + cross-prompt IoU dedup, single-batch SAM 3D reconstruction (`unique` or `instanced` mode with hanging vs. foliage sway pivot anchors and consistent `sway_amp`/`sway_phase` metadata), additive `scene.json` merging, visibility persistence, category/ID removal with light cleanup, and non-destructive `street_3dgs_base.ply` cutout + LaMa/MoGe-3 PLY lifting.
- **`tools/water_flow/`**: Isolated Python 3.12 subproject (`LTXImageToVideoPipeline` + `raft_large`).
- **`desktop/crates/splat-render/src/{hybrid,hybrid_mesh.wgsl,hybrid_types,renderer,shader.wgsl}`**: Native `wgpu` rendering of dynamic light point lights (up to 4 in Lit PBR), Fresnel volumetric light cones & headlight-only crossed axial blades (`±180°` yaw), billboarded `selected_light_id` 3D ring, lantern glow pulsing, 3 drifting periodic FBM mist planes, `TAU`-periodic dual-axis wind sway (`HANGING_SWAY_KEYWORDS`/`GROUND_SWAY_KEYWORDS`, `wind_object_types`), image-UV masked water animation (`calm_lake`, `rippling_river`, dual-phase `waterfall_cascade` with lazy `phase_b_ply`), and `flow_map_rev`-keyed `flow_map.png` synchronization across `street_splats`, `composed_splats`, and `fused_splats`.
- **`desktop/crates/splat-app/src/{ui/effects_panel.rs,flow_brush.rs}`**: Inspector **Objects | Effects & FX** tab, global **Light Visibility** (`light_boost`) & **Light Rays Speed** (`ray_speed`, `0.00×`–`4.00×`), click-to-place light editing, per-light controls, **Wind Sway** + **Wind targets** object-type toggle chips, **AI Flow** (enabled on local autosaves when bridge is ready), deterministic MP4 export, and RGBA **2D Flow Brush** modal (`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`). (The legacy `frontend/src/` React/SparkJS viewer was retired in `560f9cf`.)

## API & CLI

- **REST API:**
  - `GET / PUT /api/scenes/{scene_ref}/effects`
  - `POST /api/scenes/{scene_ref}/effects/auto-lights`
  - `POST /api/scenes/{scene_ref}/effects/extract-props` (`prompts[]`, `mode: "unique"|"instanced"`, `heroes`, `max_per_prompt`, `cutout_inpaint`, `replace_existing`)
  - `PATCH /api/scenes/{scene_ref}/props/visibility` (persists per-item `mesh|splat|off` into `scene.json`)
  - `POST /api/scenes/{scene_ref}/props/remove` (removes by `prompt` slug or `ids[]`, cleaning linked `auto_prop:*` lights & masks)
  - `POST /api/scenes/{scene_ref}/props/cutout-inpaint` (depth-gated cutout + LaMa/MoGe-3 hole lifting with `street_3dgs_base.ply` backup)
  - `POST /api/scenes/{scene_ref}/props/restore-street` (lossless rollback from `street_3dgs_base.ply`)
  - `POST /api/scenes/{scene_ref}/effects/auto-water`
  - `POST /api/scenes/{scene_ref}/effects/ai-water-flow`
  - `PUT /api/scenes/{scene_ref}/effects/flow-map`
- **CLI:**
  - `uv run --no-sync python -m splat_studio.scene_objects.lantern_assets <scene_dir> --prompt "red paper lantern,japanese lantern" --heroes 2`
  - `uv --directory tools/water_flow run --no-sync water-flow <source.jpg> --water-mask <water_mask.png> -o <flow_map.png>`

## Key Invariants & Fallbacks

- All light oscillations, volumetric ray shafts/pulses (at integer `ray_speed`), starburst breathing, lantern glow pulses, mist drifts, wind sway (`default_sway_params`, `is_object_wind_enabled`), and dual-phase water weights use harmonics of `2π / loop_duration_s` (`eval_light_phase`, `eval_ray_phase` in `splat-render/src/hybrid.rs`) so integer-speed MP4 exports loop seamlessly (`f(0) == f(T)`).
- In `HybridRenderer`, `fx_pipeline` (additive volumetric cones, axial blades, halos, and selection ring) and `mist_pipeline` render after Gaussian splats and opaque meshes while depth-testing against foreground occluders, keeping `SplatFxLight` emissive bounce and `SplatWaterUniforms` synced across street, composed, and fused splats.
- Object and instance meshes apply front-anchored longitudinal length stretch around `z_front` (from `mesh.bounds_min[2]`) and `TAU`-periodic dual-axis wind sway pivoted at OpenCV top/bottom bounds (`HANGING_SWAY_KEYWORDS` / `GROUND_SWAY_KEYWORDS`, filtered by `wind_object_types` via `is_object_wind_enabled`).
- New schema fields (`light_boost`, `ray_speed`, `wind_object_types`, `cone_yaw_deg`, `cone_pitch_deg`, `ray_intensity`) default safely when absent (`ray_speed=1.0`, `wind_object_types=None` for Auto mode) so legacy `effects.json` files remain fully compatible.
- Dual-phase advection weights satisfy `wA(t) + wB(t) === 1.0` for every `t`.
- If `tools/water_flow/.venv` is absent, `ai_water_flow_status()` returns a clean install hint without blocking slope-based or hand-painted Flow Brush workflows.
- `tools/water_flow` stays strictly isolated from root `.venv` (`transformers>=5.0` for SAM 3) and `tools/gs_refine/.venv` (`diffusers==0.25.1` for Difix3D+).
