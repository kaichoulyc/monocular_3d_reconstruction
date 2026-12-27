# Interactive 3D Point-Cloud Globe Web App & Packer CLI

Verified against: `832944d` + two-beat unified hurricane spiral close animation

## Purpose

The **Interactive 3D Point-Cloud Globe** is a standalone static **Three.js + TypeScript + GLSL** web application (`globe/`) paired with an offline Python packer CLI (`splat_studio/globe_export/`). It showcases photo-reconstructed 3D point clouds across geographic locations in one shared WebGL2 canvas, completely isolated from the native Rust desktop studio (`desktop/`).

## End-to-End Architecture & 3-Level Experience

The app implements a deterministic 3-level state machine (`TransitionController` in `globe/src/scene/GlobeApp.ts`):

1. **Level 1 — Globe (`globe`):**
   - Renders the committed Natural Earth 110m dot-matrix sphere (`earth_dots.bin`, `EDOT` v1, 35,000 dots, `420,016` bytes) at radius `R = 1.0`, framed at `DEFAULT_GLOBE_DISTANCE = 3.7` (`MAX_GLOBE_DISTANCE = 4.6`, `MIN_GLOBE_DISTANCE = 1.35`, ~68% viewport height with breathing room), plus connecting great-circle arcs and pulsing warm-amber ripples (`#e0a458`).
   - Uses screen-space regional clustering (`globe/src/scene/Clustering.ts`, base radius `56px`, smoothly relaxing to `0px` between camera distances `1.85` and `1.42`) and deterministic screen-space pill de-overlap with viewport clamping, cached label elements, and pooled SVG leader-line nodes (`BeaconOverlay.ts`).
2. **Level 2 — Hybrid Location Container (`container`):**
   - Clicking a place pauses/dims the Earth background (`earthFrozen = true`, `earthDimFactor = 0.35`, hiding globe beacons, freezing the dedicated `earthTimeSec` clock so ripples/shimmer resume seamlessly without jumping forward) and opens a location container holding **1–12** photo mini point clouds (`8,000` pts default real, `2,000` `--demo`) arranged in an adaptive grid inside a single merged `BufferGeometry` (`ContainerLayer.ts`).
   - The dark rounded obsidian backdrop plane (`#0e0c0a`, `renderOrder = 15`) is rendered in **WebGL behind the mini clouds** (`renderOrder = 20`) using shared `computeContainerFrameRect` bounds, while the HTML overlay frame stays interior-transparent (`background: transparent; backdrop-filter: none;`) with only the amber hairline border, title/close button, and invisible cell hover targets so the 3D mini clouds render crisply in front with zero compositor blur stalls.
   - Closing uses a **two-beat unified hurricane spiral** (`CONTAINER_CLOSE_DURATION_SEC = 2.3s`):
     - **Beat 1 (`0..0.20`):** The container border, header, and WebGL obsidian backdrop fade out completely by `0.15` (`CONTAINER_CLOSE_FADE_END_FRAC`) while the camera holds still and all mini clouds stay anchored in their exact 3D world positions.
     - **Beat 2 (`0.20..1.00`, `HURRICANE_START_FRAC`):** Right from those locked positions (zero outward jump and zero lift toward the camera), the whole grid spins together around the pin (`2.2..3.1` accelerating turns) with slight radial shear delay so outer edges trail into curved spiral arms. Radius and depth contract monotonically downward onto the globe surface as colors warm from photo RGB into champagne/amber (`#f7d399` → `#e0a458`), triggering the amber impact ripple at `mergeProgress >= 0.92`. Camera pullback waits until `0.34` (`CLOSE_CAMERA_PULLBACK_START_FRAC`) while clouds stay locked in 3D world space (and Director mode carries `containerAnchorDistance` for parity).
3. **Level 3 — Full 3D Point Cloud (`full`):**
   - Selecting a tile fades/pauses the container and opens the high-detail full cloud (`FullCloudLayer.ts`, `250,000` pts default real, `12,000` `--demo`) with Home camera at `(0, 0, 0)` looking down `-Z` and vertical FOV `fov_y = 2 * atan((height / 2) / focal_px)`.
   - Keeps at most **3** parsed full clouds resident in CPU memory via `FullCloudLruCache` (`FULL_CLOUD_CACHE_LIMIT = 3`), keyed by `photo.full_cloud` (unique per place, avoiding `photo.id` collisions across places) alongside `fullCloudInflight` and `loadedFullCloudKey`. GPU `BufferGeometry` disposal happens when `FullCloudLayer.setCloud` replaces the active cloud.
   - Manifest entries include a nullable `hybrid` field (`{ scene_json_url, splat_url } | null`) reserved as a future `photo.hybrid` hook for streaming full Gaussian/mesh scenes without changing the manifest schema.

### Background-Pause & Shader Invariants

- Lower levels are frozen/hidden while higher levels are active so only one level renders at full interactive cost at a time.
- GLSL ES vertex/fragment shaders (`EarthLayer.ts`, `ContainerLayer.ts`, `FullCloudLayer.ts`) avoid undefined behavior: inverted `smoothstep(hi, lo, x)` calls are expressed as `1.0 - smoothstep(lo, hi, x)`, fractional `pow(...)` bases are guarded (`max(1.0 - ndotv, 1e-4)` in `EarthLayer.ts` and `localT > 0.0` / `max(localT, 1e-6)` in `ContainerLayer.ts`), and `EarthLayer.ts` caps `gl_PointSize` at `24.0 * uPixelRatio` (`<= 48.0px` at DPR 2) (`0d68dcf`, `a0bbfd3`).
- `earthDimFactor` direction: `0.0` = full brightness, `1.0` = maximum dim (level-2 container settles at `CONTAINER_EARTH_DIM = 0.35`).
- Camera transition continuity: `CameraRig.applyDeterministicPose` blends smoothly from Home `(0, 0, 0), photoFovY` to the container globe pose `(0, 0, globeDistance), 42°` across `collapse_to_container` via `smoothstep(0.0, 0.85, collapseProgress)`, and interactive `opening_full`/`closing_full` use `applyBlendedInteractivePose` (`a0bbfd3`).
- Visual palette (`globe/src/scene/theme.ts` `GLOBE_THEME` + `globe/src/styles.css`): **Obsidian & Warm Amber** — `#08080a` globe background (`#000000` at Director frame 0 blending smoothly to `#08080a`), `#0e0c0a` in-scene WebGL container backdrop, `#d6d2c8` front dots, `#35322d` back dots, `#0f0e0d` globe shell, `#f5efe6` ink, `#e0a458` / `#f7d399` warm amber accents, rims, arcs, ripples, and merge trail. CSS omits live `backdrop-filter: blur()` over the WebGL canvas to eliminate GPU compositor frame hitches.

## Coordinate Spaces

- **Globe (Three.js right-handed Y-up, `R = 1.0`):**
  - `phi = (90 - latDeg) * DEG2RAD`, `theta = (lonDeg + 180) * DEG2RAD`
  - `(-sin(phi) * cos(theta), cos(phi), sin(phi) * sin(theta))`
- **Photo point clouds:**
  - Normalized in OpenCV space (`+X` right, `+Y` down, `+Z` forward) by `k = 3.0 / center_depth_m` (`CANONICAL_STAGE_DEPTH_M = 3.0`), then converted to Three.js Y-up `(x, -y, -z)`.
  - Vertical FOV `fov_y` is preserved across mismatched Director export aspect ratios.

## Binary Formats & Python Packer CLI (`splat_studio/globe_export/`)

### `GLP1` v1 (Web Delivery Format)

- **Header (`56` bytes, `<4sIIIIff3f3fI`):** magic `b"GLP1"`, `version=1`, `point_count`, `width`, `height`, `focal_px`, `center_depth_m`, `bounds_min` (3×`f32`), `bounds_scale` (3×`f32`), `flags`.
- **Point record (`12` bytes, `<3H3BBH`):** quantized `u16` `(x, y, z)`, sRGB `u8` `(r, g, b)`, Sobel edge weight `u8`, deterministic seed `u16`.
- `parseGlp1` (`globe/src/data/glp1.ts`) validates magic, version, finite header floats, positive `width`/`height`/`focalPx`/`centerDepthM`, non-negative bounds scale, and exact buffer length, throwing `Glp1ParseError` on corrupt/truncated payloads. `computePhotoFovYDeg` rejects non-positive or non-finite inputs with `RangeError`.

### `MGP1` v1 (Shared Cache Interop Format)

- **Header (`64` bytes, `<4sIIIIffII28x`):** magic `b"MGP1"`, `version=1`, `point_count`, `width`, `height`, `focal_px`, `center_depth_m`, `model_tag`, reserved flags/padding.
- **Point record (`20` bytes):** `xyz` (`3×f32` OpenCV metric), `rgb` (`3×u8`), `edge` (`u8`, BT.709 `compute_edge_weight` from `splat_studio.point_cloud`), `nrm` (`3×i8`, unit-normalized with `[0, 0, -127]` fallback), `pad` (`u8`).
- `glp1.py` reuses `MGP1_*` constants, `compute_edge_weight`, and `pack_mgp1` directly from `splat_studio.point_cloud`, and `packer.py` delegates extraction to the shared `PointCloudExtractor` (clamping `max_edge` to `256..1536`, `apply_mask=True`, EXIF `41989 → 37386 → None` auto-recovered FOV, `cv2.INTER_AREA` resize, unloading in `finally`).
- Cached atomically by photo content hash (`photo_cache_hash`, 16-char SHA-256 hex prefix) under the platform-default `%LOCALAPPDATA%\SplatStudio\point_clouds` (Windows), `~/Library/Application Support/SplatStudio/point_clouds` (macOS), or `$XDG_DATA_HOME/SplatStudio/point_clouds` (`~/.local/share/...`, Linux — matching Rust `BaseDirs::data_local_dir()`). Corrupt, truncated, or non-finite `.mgp1` cache files are rejected cleanly and trigger transparent re-extraction.

### `EDOT` v1 (Natural Earth Dot Matrix)

- Generated offline by `globe/scripts/generate-earth-dots.mjs` using `world-atlas` (`110m` land) + `topojson-client` (build-time devDependencies only) and committed at `globe/public/data/earth_dots.bin`.
- **Header (`16` bytes):** magic `"EDOT"`, `version=1`, `count=35000`, `flags` + `35000 × 12` bytes (`xyz` `f32`), total `420,016` bytes.

### CLI (`python -m splat_studio.globe_export`)

- **Real mode (`places.yaml`):** Validates `1..12` photos per place (`MAX_PHOTOS_PER_PLACE = 12`), extracts EXIF GPS (with S/W negation and zero-denominator rational guards in `exif_gps.py`), reuses cached `MGP1` clouds, or delegates to the shared `splat_studio.point_cloud.PointCloudExtractor` (`max_edge` clamped `256..1536`, `apply_mask=True`, auto-recovered FOV when EXIF focal tags are absent; no `gs-refine` or BiRefNet dependency).
- **Cache invalidation (`.pack_state.json`, `2252614`):** Existing `GLP1` outputs are reused only when source hash, `max_edge`, `mini_points`, and `full_points` match `.pack_state.json`; pass `--force` to rebuild unconditionally.
- **Demo mode (`--demo`):** Fast CPU procedural generator (`demo.py`) writing 6 places × 10 scenes = 120 `.glp1` files plus `manifest.json` (`mini=2000`, `full=12000` by default).

```powershell
# Generate CPU synthetic demo bundle into globe/public/data
uv run --no-sync python -m splat_studio.globe_export --demo -o globe/public/data

# Pack real photos defined in places.yaml (uses MGP1 cache + MoGe-3)
uv run --no-sync python -m splat_studio.globe_export places.yaml -o globe/public/data
```

## Static Build & Hidden Director Mode (`globe/`)

- **Subpath-safe static build:** `globe/vite.config.ts` sets `base: "./"`, and all runtime fetches (`manifest.json`, `earth_dots.bin`, `*.glp1`) resolve against `import.meta.env.BASE_URL` via `resolveAssetUrl`.
- **Hidden Director Mode (`?director=1`):**
  - Dynamically imported only when `?director=1` is present **and** `import.meta.env.VITE_ENABLE_DIRECTOR !== "false"`. Building with `VITE_ENABLE_DIRECTOR=false` removes `DirectorPanel` completely from the output bundle.
  - Drives the deterministic 5-phase finale timeline (`hold_full` → `collapse_to_container` → `container_hold` → `merge_to_pin` → `outro_spin`) from a pure scalar `timeSec` clock (`FinaleTimeline.ts`).
  - Frame 0 of `hold_full` enforces `livingShiftEnabled: false` and `cameraArcDeg: 0` (exact `(0, 0, 0)` looking down `-Z` with zero tilt/Z-breath), smoothly ramps `earthDimFactor` from `1.0` (max dim) down to `CONTAINER_EARTH_DIM` (`0.35`) during `collapse_to_container` to avoid a brightness pop, ramps living-shift weight via `smoothstep(0.0, 0.25, collapseProgress)`, and stops the preview `rAF` retry loop if preloading fails (`247d8d4`, `a0bbfd3`).
  - Exiting Director preview (`Live View`) or finishing export calls `restoreInteractiveViewport()`, which resets cleanly to Level 1 `globe` whenever `preloadPlaceForDirector` mutated scene state (`a0bbfd3`).
  - Exports video via WebCodecs `VideoEncoder` with dynamic H.264 High Profile level probing ordered by macroblock capacity (`avc1.640028` L4.0, `avc1.64002a` L4.2, `avc1.640033` L5.1, `avc1.640034` L5.2) + `mp4-muxer` MP4 (checking `encoderError` after `encoder.flush()`), falling back to `MediaRecorder` WebM (VP9/VP8) with `try`/`finally` `MediaStream` track cleanup when WebCodecs H.264 is unavailable. Note: `mp4-muxer` is deprecated upstream in favor of Mediabunny.
  - **Canvas-only capture:** Video exports read frames directly from the WebGL `<canvas>`, so DOM overlays (place pills, titles, and HUD buttons) are excluded from rendered MP4/WebM files (`Show place pill (state/preview only)` toggle in `DirectorPanel.ts`).

## Controls, Scripts & Env Vars

- **Web URL query:** `?director=1` unlocks the floating collapsible Director panel.
- **Build env var:** `VITE_ENABLE_DIRECTOR=false` strips Director code at build time.
- **NPM scripts (`globe/package.json`):** `npm --prefix globe run dev`, `typecheck`, `test`, `build`.
- **CLI flags (`splat_studio.globe_export`):** `places.yaml` | `--demo`, `-o`/`--out-dir`, `--mgp1-cache-dir`, `--max-edge` (default `1024`), `--mini-points` (`8000` real / `2000` demo), `--full-points` (`250000` real / `12000` demo), `--force`.

## Failure & Fallback Modes

- Missing/corrupt `.mgp1` cache entries are discarded and transparently re-extracted via `MoGe3Model.infer`.
- Missing GPS (both manual `lat`/`lon` and EXIF GPS) or `0` / `>12` photos raise actionable `ValueError`s naming the offending place.
- Corrupt or truncated `GLP1`/`EDOT` payloads throw typed errors (`Glp1ParseError`, `EarthDotsParseError`) surfaced in the boot error UI or container/cloud overlay without crashing the renderer.
- Browsers without WebCodecs H.264 High Profile support automatically fall back to `MediaRecorder` WebM export.
