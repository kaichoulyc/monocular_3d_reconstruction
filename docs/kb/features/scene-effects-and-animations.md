# Scene Effects, 3D Props, Light & Water Animations

Verified against: `bef5b08` (+ ray speed & wind object-type controls)

## Purpose

This subsystem extends Splat Studio's **Hybrid 3D** viewer (`Spark + Three.js`) and `gs-refine` reconstruction pipeline with:

1. **Real-Time 3D Light-Source Animation** — Auto-detects headlights, taillights, red paper lanterns, streetlights, and traffic signals via SAM 3 + luminance/color peak clustering, unprojects them to metric 3D, and animates them at 60 FPS with a composable SparkJS `dyno` splat emissive shader (street, fused, and water phase-B splats), procedural GLSL glow/starburst billboards (`renderOrder = 14`, camera-ward depth bias, distance-aware size floor), dual-shell animated volumetric cones + crossed axial crepuscular ray blades (`renderOrder = 12`, forward `+Z` headlight aim with per-light yaw/pitch), synchronized emissive/glow pulsing on swaying 3D lantern props, dynamic `PointLight` bounce, and click-to-place hand editing.
2. **Multi-Item Prompt-to-3D Transformation & Instanced Props (`lantern_assets.py`, `prop_inpaint.py`)** — Accepts a multi-item prompt list (comma/newline-separated queue) and **merges additively** into `hybrid/scene.json` without deleting existing cars or prior prompt categories. Each prompt is segmented separately via tiled open-vocabulary SAM 3 (with cross-prompt IoU deduplication `>= 0.55`) and reconstructed in a single stage-batched SAM 3D call in either **`Unique 3D`** mode (individual world-space `.glb` + `_splat.ply` per detected item inside `objects[]`) or **`Instanced Hero`** mode (`1–3` hero `.glb` assets per category inside `instances[]`, top-pivot for swaying props / bottom-center for ground props). Auto-lights (`auto_prop:<slug>`) and wind sway are gated to matching prompt keywords so benches, mailboxes, and statues stay grounded and unlit.
3. **Non-Destructive 3D Splat Cutout & Background Inpainting (`prop_inpaint.py`)** — Optionally cuts out active prompt items from `street_3dgs.ply` during extraction or on demand after disabling unwanted items 1-by-1. Creates a true copy `street_3dgs_base.ply` (hardlink-safe, never mutating `../scene.ply`), removes depth-gated foreground splats inside each active item's dilated `prop_masks/<id>.png` (preserving deeper background/sky splats and exporting removed splats as per-item `_splat.ply` fallbacks for instanced entries), inpaints holes via LaMa + MoGe-3 Poisson `1/Z` alignment scaled to the PLY's depth range, lifts hole pixels using the exact vertex `dtype` of `street_3dgs_base.ply` (`sh_degree=0` or `sh_degree=3` with `f_rest_*`), and supports one-click **Restore Street** rollback.
4. **GPU Water Animation & Flow Brush** — Auto-segments water via SAM 3 while subtracting dilated static subjects (birds, boats, people, rocks, piers), initializes an RGBA flow map from MoGe-3 surface slopes (`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`), renders `Calm Lake`, `Rippling River`, and *Make It Flow* dual-phase Eulerian `Waterfall Cascade` animations inside SparkJS `dyno`, adds optional periodic drifting lake mist planes, and provides an interactive 2D Flow Brush editor.
5. **Isolated AI Water Flow Extractor (`tools/water_flow/`)** — Optional isolated Python 3.12 CUDA 12.8 subproject running **LTX-Video** (`Lightricks/LTX-Video`, BF16 with CPU offload & tiled VAE) followed by `torchvision` **RAFT** dense optical flow to populate `flow_map.png` automatically.

## Coordinate Conventions

- **OpenCV Camera Space** (`.ply`, `GeometryData`, SparkJS `SplatMesh.objectModifier` `splat.center`): `+X` right, `+Y` down, `+Z` forward. Photo UV projection (`flipY = false`): `u = (x/z)*(f/W)+0.5`, `v = (y/z)*(f/H)+0.5`.
- **glTF / Three.js Y-up Space** (`.glb` meshes, halos, cones, mist planes, `PointLight`): `pos_gltf = (x_cv, -y_cv, -z_cv)`.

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
- **`frontend/src/engines/{splatEffectsDyno, lightFx, waterFx, hybridEngine, hybridHelpers}.js`**: Single composable SparkJS `dyno` `objectModifier` handling dual-lobe highlight-preserving light emissive bounce (`RGBA32F` `MAX_DYNO_LIGHTS × 2` `DataTexture` wired to street, fused, and water phase-B splats) and water modes (`calm_lake`, `rippling_river`, dual-phase `waterfall_cascade`), paired with Three.js `renderOrder = 14` procedural GLSL starburst/bloom billboards, `renderOrder = 12` animated dual-shell volumetric ray cones + crossed axial ray blades (`computeBeamDirectionGltf`, `evalRayPhase` with global + per-light `ray_speed` and `wrapRadians`), continuous live playback clock with modulo-wrapped shader time, mist planes, in-place local pivot wrappers for `manifest.objects[]` (top-center for hanging props, bottom-center for foliage/grounded objects) enabling wind sway on `Unique 3D` and legacy meshes, clean tilt reset when disabled, `wind_object_types` filtering (`Auto` / explicit list / `All` / `None`), and decoupled emissive glow pulsing on light-type instanced props.
- **`frontend/src/components/studio/{EffectsPanel, FlowBrushEditor}.jsx`**: Inspector **Objects | Effects & FX** tab, global **Light Visibility** (`light_boost`) & **Light Rays Speed** (`ray_speed`, `0.00×`–`4.00×` / `Paused`), place-kind selector + click-to-place light editing, per-light intensity/flicker/speed/radius/halo/ray controls (including ray speed, yaw/pitch aiming, length, spread, ray strength), **Wind Sway** + **Wind targets** object-type toggle chips (`Auto` / `All` / `None`), deterministic looping MP4 export (`stepAnimationTime`), and 2D Flow Brush editor.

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

- All light oscillations, volumetric ray shafts/pulses (at integer `ray_speed`), starburst breathing, lantern glow pulses, mist drifts, wind sway, and dual-phase water weights use harmonics of `2π / loop_duration_s` (`evalLightPhase`, `evalRayPhase`) so integer-speed MP4 exports loop seamlessly (`f(0) === f(T)`). Live playback advances `animTime` continuously and wraps shader phase uniforms modulo `2π` (and `dyno` water `uTime` modulo `loop_duration_s`) so fractional `ray_speed` values never jump at loop boundaries.
- Volumetric light cones/blades (`renderOrder = 12`) and glow billboards (`renderOrder = 14`) always render after `SparkRenderer` (`renderOrder = 0`) with a subtle camera-ward depth bias so additive effects layer cleanly above 3DGS splats without surface clipping while respecting foreground occluders.
- World-space `manifest.objects[]` GLB meshes are wrapped in a local `swayGroup -> pivotOffset -> meshRoot` pivot hierarchy (`box.max.y` for hanging props, `box.min.y` for foliage/grounded objects) so wind sway rotates objects in place while `setObjectLength` continues stretching `lengthRoot` (`meshRoot`) around `frontMaxZ`.
- New schema fields (`light_boost`, `ray_speed`, `wind_object_types`, `cone_yaw_deg`, `cone_pitch_deg`, `ray_intensity`) default safely when absent (`ray_speed=1.0`, `wind_object_types=None` for Auto mode) so legacy `effects.json` files remain fully compatible.
- Dual-phase advection weights satisfy `wA(t) + wB(t) === 1.0` for every `t`.
- If `tools/water_flow/.venv` is absent, `ai_water_flow_status()` returns a clean install hint without blocking slope-based or hand-painted Flow Brush workflows.
- `tools/water_flow` stays strictly isolated from root `.venv` (`transformers>=5.0` for SAM 3) and `tools/gs_refine/.venv` (`diffusers==0.25.1` for Difix3D+).
