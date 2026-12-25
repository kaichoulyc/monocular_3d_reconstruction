# Scene Effects, 3D Props, Light & Water Animations

Verified against: `3e4a1e4` (+ sky functionality removed)

## Purpose

This subsystem extends Splat Studio's **Hybrid 3D** viewer (`Spark + Three.js`) and `gs-refine` reconstruction pipeline with:

1. **Real-Time 3D Light-Source Animation** — Auto-detects headlights, taillights, red paper lanterns, streetlights, and traffic signals via SAM 3 + luminance/color peak clustering, unprojects them to metric 3D, and animates them at 60 FPS with a composable SparkJS `dyno` splat emissive shader, depth-tested additive halos, soft Fresnel volumetric cones, dynamic `PointLight` bounce, and click-to-place hand editing.
2. **Hero SAM 3D + 3D Instanced Props (`lantern_assets.py`)** — Detects repeated architectural/festival props (such as Kyoto *chochin* red paper lanterns) via tiled open-vocabulary SAM 3, reconstructs `1–3` sharpest hero `.glb` meshes with top-pivot normalization for pendulum wind sway, places metric-depth 3D instances in `hybrid/scene.json`, and links warm `lantern_flicker` emitters in `hybrid/effects.json`.
3. **GPU Water Animation & Flow Brush** — Auto-segments water via SAM 3 while subtracting dilated static subjects (birds, boats, people, rocks, piers), initializes an RGBA flow map from MoGe-3 surface slopes (`R = vx`, `G = vy`, `B = turbulence/foam`, `A = water_mask`), renders `Calm Lake`, `Rippling River`, and *Make It Flow* dual-phase Eulerian `Waterfall Cascade` animations inside SparkJS `dyno`, adds optional periodic drifting lake mist planes, and provides an interactive 2D Flow Brush editor.
4. **Isolated AI Water Flow Extractor (`tools/water_flow/`)** — Optional isolated Python 3.12 CUDA 12.8 subproject running **LTX-Video** (`Lightricks/LTX-Video`, BF16 with CPU offload & tiled VAE) followed by `torchvision` **RAFT** dense optical flow to populate `flow_map.png` automatically.

## Coordinate Conventions

- **OpenCV Camera Space** (`.ply`, `GeometryData`, SparkJS `SplatMesh.objectModifier` `splat.center`): `+X` right, `+Y` down, `+Z` forward. Photo UV projection (`flipY = false`): `u = (x/z)*(f/W)+0.5`, `v = (y/z)*(f/H)+0.5`.
- **glTF / Three.js Y-up Space** (`.glb` meshes, halos, cones, mist planes, `PointLight`): `pos_gltf = (x_cv, -y_cv, -z_cv)`.

## End-to-End Architecture & Files

- **`tools/gs_refine/gs_refine/{objects, cli}.py`**: Empty-object `--hybrid-dir` export so every Full Scene gets a Hybrid 3D bundle.
- **`splat_studio/scene_effects/`**:
  - `schema.py` — Versioned `hybrid/effects.json` dataclasses (`SceneEffects`, `LightEmitter`, `WaterEffect`, `MistEffect`, `CameraMotion`, `CameraKeyframe`). Unknown legacy keys (such as `"sky"`) are ignored on load and omitted on save.
  - `manifest.py` — `ensure_hybrid_manifest` creates minimal `hybrid/scene.json` for older/legacy autosaves.
  - `lights.py` — SAM 3 + bright/saturated core clustering into 3D `LightEmitter`s with deduplication and luminance fallback.
  - `water.py` — SAM 3 water minus static subjects, MoGe-3 slope classification & RGBA flow encoding, and `water_splats_b.ply` extraction for dual-phase advection.
  - `ai_water_flow.py` — Subprocess bridge invoking `tools/water_flow/.venv` (strips `VIRTUAL_ENV`).
  - `routes.py` — FastAPI `/api/scenes/{scene_ref}/effects*` endpoints supporting both live `job_id` and `autosave:<folder>`.
- **`splat_studio/scene_objects/lantern_assets.py`** & **`segmenter.py` (`Sam3ConceptSegmenter`)**: Global + tiled SAM 3 prompt segmentation, SAM 3D hero `.glb` baking, top-pivot normalization (`y = max_y`), metric instancing into `scene.json` `instances[]`, and linked light emitters.
- **`tools/water_flow/`**: Isolated Python 3.12 subproject (`LTXImageToVideoPipeline` + `raft_large`).
- **`frontend/src/engines/{splatEffectsDyno, lightFx, waterFx, hybridEngine}.js`**: Single composable SparkJS `dyno` `objectModifier` handling light emissive boost (`RGBA32F` `MAX_DYNO_LIGHTS × 2` `DataTexture`) and water modes (`calm_lake`, `rippling_river`, dual-phase `waterfall_cascade`), paired with Three.js halos, volumetric cones, mist planes, and top-pivot wind sway.
- **`frontend/src/components/studio/{EffectsPanel, FlowBrushEditor}.jsx`**: Inspector **Objects | Effects & FX** tab, click-to-place light editing, deterministic looping MP4 export (`stepAnimationTime`), and 2D Flow Brush editor.

## API & CLI

- **REST API:**
  - `GET / PUT /api/scenes/{scene_ref}/effects`
  - `POST /api/scenes/{scene_ref}/effects/auto-lights`
  - `POST /api/scenes/{scene_ref}/effects/extract-props`
  - `POST /api/scenes/{scene_ref}/effects/auto-water`
  - `POST /api/scenes/{scene_ref}/effects/ai-water-flow`
  - `PUT /api/scenes/{scene_ref}/effects/flow-map`
- **CLI:**
  - `uv run --no-sync python -m splat_studio.scene_objects.lantern_assets <scene_dir> --prompt "red paper lantern,japanese lantern" --heroes 2`
  - `uv --directory tools/water_flow run --no-sync water-flow <source.jpg> --water-mask <water_mask.png> -o <flow_map.png>`

## Key Invariants & Fallbacks

- All light oscillations, mist drifts, wind sway, and dual-phase water weights use integer harmonic multiples of `2π / loop_duration_s` so MP4 exports loop seamlessly (`f(0) === f(T)`).
- Dual-phase advection weights satisfy `wA(t) + wB(t) === 1.0` for every `t`.
- If `tools/water_flow/.venv` is absent, `ai_water_flow_status()` returns a clean install hint without blocking slope-based or hand-painted Flow Brush workflows.
- `tools/water_flow` stays strictly isolated from root `.venv` (`transformers>=5.0` for SAM 3) and `tools/gs_refine/.venv` (`diffusers==0.25.1` for Difix3D+).
