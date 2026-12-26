# Interactive 3D Point-Cloud Globe Web App & Video Finale Design

Date: 2026-12-26
Status: Draft — Pending User Approval
Scope: Standalone Static Web App (`globe/`) + Offline Python Packer CLI (`splat_studio/globe_export/`)
Out of Scope: Native Rust Desktop App (`desktop/`), Retired Web UI (`frontend/`, `web/`), Hybrid 3D Mesh/Splat Viewing (deferred to a future phase; manifest & UI hooks reserved)

---

## 1. Intent & Why

This project serves two connected goals that share one unified 3D visual language:

1. **Interactive Public 3D Portfolio Globe:** A standalone web application inspired by `point-cloud-globe.animatebox.dev` that can be deployed to any static web server/CDN so visitors can explore the real-world places where photographs and 3D reconstructions were captured. Visitors spin and zoom a translucent dot-matrix Earth, click a marked location (or zoom into a regional cluster of nearby spots) to open a dark-glass **Location Container** holding 10–12 photos as gently shifting miniature 3D point clouds, click any mini cloud to inspect its **full 3D point cloud**, and watch all 10–12 mini clouds release into an orbital swirl and collapse into that single glowing pin on the globe when the container closes.
2. **Cinematic Showcase Video Finale (Hidden Director Mode):** The user assembles multi-photo travel showcase videos in an external video editor (NLE) using MoGe-3 point-cloud transitions (`docs/superpowers/specs/2026-12-26-moge3-point-cloud-transitions-design.md`). Playing the exact reverse of navigating into a location produces the finale clip:
   `Last Photo Full 3D Point Cloud → collapses into Location Container (10–12 living mini 3D clouds) → Container dissolves into orbital swirl → all points merge into one glowing pin on the rotating Earth globe`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **100% Static Deployable Web App (`globe/`):** Builds to a self-contained static `dist/` bundle (Vite + TypeScript + Three.js + custom GLSL shaders) deployable to any static host or server (Nginx, Cloudflare Pages, Vercel, Netlify, S3, VPS) with zero backend server, zero database, and zero GPU required at serving time.
- **`animatebox.dev`-Grade Visual Polish:** Deep dark teal-black backdrop (`#04110e`), hollow translucent dot-matrix continents (~35,000 jittered dots, dimmed back hemisphere visible through transparent oceans), subtle dashed 3D arcs between locations, periodic & on-impact mint-emerald (`#35d6a0`) radial pulse ripples, and dark translucent (`#0b1f1a`) floating beacon pills (`• PLACE +` / `×`).
- **Close-Proximity Regional Clustering:** Smooth scroll/pinch zoom plus dynamic screen-space regional clustering (`• JAPAN · 3 +`) so multiple spots in the same country or city never overlap at full-globe view and cleanly separate on cluster click or zoom-in.
- **Hybrid 3-Level UX & Performance Discipline:**
  - **Level 1 (Globe):** Active spin, arcs, ripples, pins/clusters.
  - **Level 2 (Location Container):** Dark-glass translucent container displaying 10–12 photos as living mini 3D point clouds (4×3 grid, responsive on smaller screens) inside the **same WebGL2 canvas** while globe spin/ripples freeze and dim behind it. On close, the glass frame dissolves and all mini-cloud points sweep in an orbital swirl before funneling into the exact `(lat, lon)` surface pin, firing a pulse ripple.
  - **Level 3 (Full 3D Point Cloud):** Clicking any mini cloud expands it smoothly and loads its full-detail point cloud on demand while pausing and hiding both the globe and all other mini clouds.
- **Hidden Director Mode (`?director=1`) with Deterministic Video Export:** Invisible to normal public visitors; drives the entire 3-level choreography from a pure scalar `timeSec` clock and exports clean, zero-UI, zero-dropped-frame **H.264 MP4** (WebCodecs + `mp4-muxer`, with `MediaRecorder` WebM fallback) matching MoGe-3 Home pinhole framing at frame 0.
- **Offline Python Packer CLI (`splat_studio/globe_export/`):** Reads a declarative `places.yaml`, extracts EXIF GPS (with manual `lat`/`lon` overrides), reuses cached MoGe-3 `MGP1` point clouds from the desktop transition agent whenever present (or runs single-pass MoGe-3 locally), and writes compact quantized **mini** + **full** web binary clouds (`GLP1`) plus `manifest.json` (reserving an optional `hybrid` slot for the later Hybrid 3D phase).
- **Out-of-the-Box Demo Mode:** Includes a fast CPU `--demo` generator producing multi-region synthetic 3D point clouds (including a tight regional cluster + global locations, 10–12 scenes per place) so the web app, Director export, and tests run immediately without GPU weights.

### Non-Goals
- **No Hybrid 3D (`.glb` meshes / Gaussian Splats) viewer right now:** Explicitly deferred to a follow-up phase; only reserve clean optional metadata fields (`photo.hybrid`) and an extensible Level 3 mode slot.
- **No public backend API, user authentication, or visitor upload/editing UI.**
- **No changes to `desktop/`** and **no revival of retired `frontend/` or `web/` directories**.
- **No external map tile/API keys** (Mapbox, Google Maps, etc.); Earth continent dots are generated from bundled Public Domain Natural Earth 110m landmass geometry.

### Anti-Goals
- **"Dot soup":** Floating semi-transparent photo point clouds directly over bright continent dots while browsing so photos become unreadable.
- **Overlapping unclickable pins** when 3–6 locations sit in the same region.
- **Simultaneous full-budget rendering** of the globe, 12 mini clouds, and a full 3D cloud at the same time on visitor laptops/phones.
- **Frame-rate-dependent physics** in Director Mode that causes stutter, timing drift, or dropped frames during video export.
- **Visible framing/FOV jump** between the end of a MoGe-3 desktop clip (`MGP1` Home pose) and frame 0 of the Video Finale.

---

## 3. Constraints

- **Coordinate Systems & Seam Parity:**
  - **Globe world space:** Right-handed Three.js Y-up sphere of radius `R = 1.0` (`+Y` North Pole). Geographic `(latDeg, lonDeg)` maps deterministically via `phi = (90 - latDeg) * DEG2RAD`, `theta = (lonDeg + 180) * DEG2RAD`, `(x, y, z) = (-R * sin(phi) * cos(theta), R * cos(phi), R * sin(phi) * sin(theta))`.
  - **Photo point-cloud space:** Input `MGP1` / MoGe-3 clouds use OpenCV camera space (`+X` right, `+Y` down, `+Z` forward). The packer applies the exact perspective-invariant depth normalization from the MoGe-3 transition spec (`k = 3.0 / center_depth_m` around `(0, 0, 0)`, where `center_depth_m` is the median valid `z`) and converts to Three.js camera space `(x, -y, -z)` (`+X` right, `+Y` up, `-Z` forward). At Home camera `(0, 0, 0)` looking down `-Z` with vertical FOV `fov_y = 2 * atan((height / 2) / focal_px)`, every point projects to its exact source pixel — matching MoGe-3 desktop clips pixel-for-pixel.
- **Aspect Ratio Preservation (Director & Level 3):** Whenever the canvas or export resolution aspect ratio differs from the photo's native aspect ratio, `CameraRig` preserves vertical FOV `fov_y` and renders against the `#000000` (frame 0) / `#04110e` backdrop with zero stretching or cropping—matching the MoGe-3 desktop transition spec's pinhole rule.
- **Earth Landmass Asset Storage:** `globe/public/data/earth_dots.bin` (~420 KB, ~35,000 unit-sphere surface points) is generated once offline from Public Domain Natural Earth 110m land polygons and committed directly in the repo so `globe_export` / `--demo` stay 100% offline with zero Python geospatial dependencies. (Attribution is recorded in `THIRD_PARTY_NOTICES.md`.)
- **Web Payload & Browser Memory Budgets:**
  - Earth globe landmass dots: ~35,000 points (~420 KB uncompressed / ~180 KB gzipped).
  - Mini LOD (`mini_cloud`): default `8,000` points/photo (`4,000..12,000` configurable), `12` bytes/point = ~96 KB raw (~55 KB gzipped); a 12-photo location transfers under ~1 MB total.
  - Full LOD (`full_cloud`): default `250,000` points/photo (`100,000..500,000` configurable), `12` bytes/point = ~3.0 MB raw (~1.8 MB gzipped), fetched on demand with an in-memory LRU cache capped at `3` resident full clouds.
- **Static Relative Paths:** All asset fetches resolve relative to `import.meta.env.BASE_URL` so `globe/dist/` deploys cleanly at both domain root (`/`) and subpaths (`/globe/`).
- **Browser Compatibility:** Targets WebGL2 across modern desktop and mobile browsers (Chrome, Edge, Safari, Firefox). Director MP4 export uses WebCodecs `VideoEncoder` + `mp4-muxer` where supported, falling back cleanly to `MediaRecorder` WebM with a clear status note in the Director panel.
- **Repo Quality & Documentation Gates:**
  - Python (`splat_studio/globe_export/`, `tests/`): PEP 8, max line length 80, strict `mypy`, `ruff`, Google docstrings, `uv run --no-sync`, `pytest`.
  - Web (`globe/`): TypeScript strict mode (`npm run typecheck`), unit tests (`npm run test` via Vitest), production build (`npm run build`).
  - Docs sync: update `docs/kb/` (including `docs/kb/features/`), `README.md`, and `THIRD_PARTY_NOTICES.md` (covering Natural Earth Public Domain data and new JS libraries) when implementation lands.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
| --- | --- | --- | --- |
| **1. Static Three.js Web App (`globe/`) + Offline Python Packer CLI (`splat_studio/globe_export/`)** | Standalone Vite + TypeScript + Three.js + custom GLSL web app serving pre-baked `GLP1` mini/full LOD point clouds from static files, with hidden Director Mode (`?director=1`) exporting deterministic H.264 MP4 via WebCodecs + `mp4-muxer`. Python CLI reuses cached MoGe-3 `MGP1` clouds and reads EXIF GPS. | **Pros:** Zero backend/GPU needed on public server; effortless static hosting anywhere; single shared WebGL2 scene enables seamless orbital collapse; Three.js makes future Hybrid 3D (`.glb` + Gaussian splats) a clean extension. **Cons:** Adding new places requires running the local packer CLI and uploading the updated static data folder. | **Selected** |
| **2. Three.js Web App + Live FastAPI Backend Server** | Same Three.js frontend talking dynamically to a Python FastAPI server serving live Splat Studio autosaves, generating LODs on request, and optionally piping Director frames to server-side `ffmpeg`. | **Pros:** No separate pack step locally; server `ffmpeg` works regardless of browser WebCodecs. **Cons:** Much heavier to host publicly (must run and harden a Python server); public visitors still require pre-baked lightweight LODs to avoid slow on-the-fly conversion. | Rejected |
| **3. Raw Vanilla WebGL2 + Zero-Framework JS + Offline Python Packer** | Same static architecture and Python packer as Approach 1, but hand-written WebGL2 buffers, camera math, raycasting, and DOM controls with no Three.js. | **Pros:** Smallest JS bundle (~40 KB) and zero third-party rendering dependencies. **Cons:** Re-invents 3D orbit controls, smooth camera slerp, and mini-cloud hit-testing; significantly harder to add Hybrid 3D (`.glb` meshes + Gaussian Splats) in the future phase. | Rejected |

---

## 5. System Design

### 5.1 Repository & Directory Layout

- `globe/` — Standalone Vite + TypeScript + Three.js web app:
  - `package.json`, `tsconfig.json`, `vite.config.ts`, `index.html`
  - `src/types/` — `manifest.ts`, `state.ts` (typed manifest, 3-level state machine, Director timeline config)
  - `src/data/` — `glp1.ts` (`GLP1` binary parser + LRU cache), `earthDots.ts` (pre-baked Natural Earth 110m dot cloud loader), `manifestLoader.ts`
  - `src/scene/` — `GlobeApp.ts` (single WebGL2 renderer & deterministic clock), `EarthLayer.ts` (dot-matrix continents, dashed 3D arcs, radial pulse ripples), `ContainerLayer.ts` (merged GPU buffer for 10–12 mini 3D clouds + orbital swirl/merge vertex shader), `FullCloudLayer.ts` (full-detail single photo point cloud + orbit/home camera), `CameraRig.ts` (deterministic spherical/pinhole camera choreography), `Clustering.ts` (dynamic screen-space regional pin clustering & horizon culling)
  - `src/ui/` — `BeaconOverlay.ts` (floating `#0b1f1a` pills for clusters & places), `ContainerOverlay.ts` (dark translucent glass frame, header, hover title, close/back controls), `FullCloudHud.ts` (minimal back-to-set, reset camera, future Hybrid 3D slot), `DirectorPanel.ts` (lazy-loaded only when `?director=1`)
  - `src/video/` — `VideoExporter.ts` (deterministic frame-stepping WebCodecs H.264 + `mp4-muxer`, MediaRecorder WebM fallback)
  - `public/data/` — static `manifest.json`, `earth_dots.bin`, and `places/<place_id>/*.glp1` (populated by `splat_studio.globe_export` or `--demo`)
- `splat_studio/globe_export/` — Offline Python packer CLI:
  - `__init__.py`, `__main__.py` (`python -m splat_studio.globe_export`)
  - `config.py` (`places.yaml` dataclass schema & validation; enforces `1..12` photos per place)
  - `exif_gps.py` (EXIF `GPSInfo` `0x8825` DMS→decimal lat/lon + optional EXIF focal length reader)
  - `glp1.py` (`GLP1` binary encoder/decoder, stratified downsampling, quantization, self-contained `MGP1` reader/writer)
  - `packer.py` (cache-first MoGe-3 extraction via `MGP1` cache → `MoGe3Model.infer`, writes static bundle without touching `earth_dots.bin`)
  - `demo.py` (fast CPU synthetic multi-region dataset generator for `--demo`; preserves committed `earth_dots.bin` or writes a deterministic fixture if absent)

---

### 5.2 Compact Web Point-Cloud Format (`GLP1`) & `manifest.json`

To keep downloads tiny for public visitors while preserving 3D depth precision, surface edge weights, and deterministic animation seeds:

1. **`GLP1` Binary Container (little-endian):**
   - **48-byte Header (`<4sIIIIff3f3fI`):**
     - `magic`: `b"GLP1"` (4 bytes)
     - `version`: `u32 = 1`
     - `point_count`: `u32`
     - `image_width`: `u32`, `image_height`: `u32`
     - `focal_px`: `f32` (at `image_width × image_height`)
     - `center_depth_m`: `f32` (canonical `3.0` after perspective-invariant normalization)
     - `bounds_min`: `[f32; 3]` (Three.js Y-up camera space `(x, y, z)` minimum)
     - `bounds_scale`: `[f32; 3]` (`max - min`, clamped `>= 1e-5` per axis)
     - `flags`: `u32` (reserved, `0`)
   - **Per-Point Record (12 bytes/point, `<3H3BBH`):**
     - `qx, qy, qz`: `u16` (`0..65535` quantized across `[bounds_min, bounds_min + bounds_scale]`, yielding sub-millimeter precision within the 3m stage)
     - `r, g, b`: `u8` (sRGB color)
     - `edge_weight`: `u8` (`0..255` → `0.0..1.0`, enabling edge-biased glow/shift)
     - `seed_u16`: `u16` (`0..65535` → `0.0..1.0`, deterministic per-point stagger/swirl seed)
2. **Static `manifest.json` Schema:**
   ```json
   {
     "version": 1,
     "generated_at": "2026-12-26T22:00:00Z",
     "default_view": { "lat": 35.0, "lon": 135.7, "distance": 2.75 },
     "arcs": [{ "from": "kyoto-gion", "to": "tokyo-shinjuku" }],
     "places": [
       {
         "id": "kyoto-gion",
         "name": "Kyoto — Gion",
         "region": "Japan",
         "lat": 35.0037,
         "lon": 135.7785,
         "description": "Evening streets and wooden machiya alleys.",
         "photos": [
           {
             "id": "dsc_2443",
             "title": "Hanamikoji Dusk",
             "width": 1024,
             "height": 768,
             "focal_px": 920.5,
             "mini_cloud": "places/kyoto-gion/dsc_2443_mini.glp1",
             "full_cloud": "places/kyoto-gion/dsc_2443_full.glp1",
             "hybrid": null
           }
         ]
       }
     ]
   }
   ```
   - `photo.hybrid` is reserved as `null` for now (future shape: `{ "scene_json_url": "...", "splat_url": "..." }`).

3. **Inlined `MGP1` Cache Interop Contract (Self-Contained on This Branch):**
   To share disk cache hits cleanly with the desktop MoGe-3 transition feature without requiring an unmerged branch dependency, `splat_studio/globe_export/glp1.py` implements the exact `MGP1` v1 layout directly:
   - **Cache filename:** `<sha256_prefix_16>_m<model_tag>_e<max_edge>.mgp1` (lowercase hex SHA-256 prefix of raw photo bytes; `model_tag` = `3` for MoGe-3, `2` for MoGe-2; lookup prefers `m3` over `m2`).
   - **64-byte little-endian header:** `<4sIIIIffII` + 28 zero bytes (`magic = b"MGP1"`, `version = 1`, `point_count`, `image_width`, `image_height`, `focal_px`, `center_depth_m`, `model_tag`, `flags = 0`).
   - **20-byte point record:** `<3f3BB3bB` (`x, y, z` OpenCV metric `float32`, `r, g, b` sRGB `uint8`, `edge_weight` `uint8`, quantized normal `nx, ny, nz` `int8`, `reserved = 0`).
   - **Derived fields:** `center_depth_m` is the median of finite `z > 0` points (rejecting empty or non-positive depth clouds); `edge_weight` (`0..1`) combines Sobel gradient magnitudes of `log(max(depth, 1e-3))` and grayscale luminance, normalized to `[0, 1]`.

---

### 5.3 Offline Python Packer CLI (`splat_studio/globe_export/`)

Command:
```powershell
# Pack real places from places.yaml into globe/public/data/
uv run --no-sync python -m splat_studio.globe_export places.yaml -o globe/public/data

# Or generate the synthetic multi-region demo bundle on CPU (no GPU/weights needed)
uv run --no-sync python -m splat_studio.globe_export --demo -o globe/public/data
```

Key behaviors:
- **`places.yaml` Flexibility & Photo Cap:** Each place entry accepts `id`, `name`, `region`, optional `description`, optional manual `lat`/`lon`, and `1..12` `sources` (individual image paths, globs, or Splat Studio `autosave/<scene>` folders from which `source.*` is resolved automatically). Places with `> 12` photos fail validation with a clear message recommending splitting into nearby sub-places (which zoomable regional clustering separates cleanly).
- **GPS Extraction & Fallback:** Reads EXIF `GPSInfo` (`0x8825`) from each photo (converting rational DMS + N/S/E/W refs to signed decimal degrees). If a place omits manual `lat`/`lon`, uses the median valid EXIF GPS of its photos; if neither manual coordinates nor photo GPS exist, fails with a clear actionable error naming the place.
- **`MGP1` Cache Reuse & Direct `MoGe3Model` Inference:** Computes the 16-char SHA-256 hash of raw photo bytes and checks `--mgp1-cache-dir` (defaulting to `%LOCALAPPDATA%\SplatStudio\point_clouds\` on Windows / `~/Library/Application Support/SplatStudio/point_clouds/` on macOS), preferring `m3` over `m2`. On cache miss, `packer.py` invokes `MoGe3Model.infer` directly (not `ForegroundGeometryModel.predict`) with `MoGe3InferOptions(apply_mask=True, fov_x=exif_fov_x_or_none, refine_steps=resolve_moge_refine_steps(None), use_fp16=device.type == "cuda")`, so photos without EXIF 35mm-equivalent focal length use MoGe-3's auto-recovered intrinsics and valid-pixel mask cleanly (leaving `splat_studio/layered/foreground.py` untouched). Writes the `MGP1` cache atomically before packing.
- **LOD Generation:** Normalizes depth around `(0, 0, 0)` by `k = 3.0 / center_depth_m`, converts OpenCV → Three.js Y-up `(x, -y, -z)`, and produces stratified spatially uniform `mini` (`--mini-points`, default `8000`) and `full` (`--full-points`, default `250000`) `GLP1` binaries. Skips unchanged photos automatically on re-runs unless `--force` is passed.

---

### 5.4 Interactive 3-Level WebGL2 Experience (`globe/src/`)

#### Level 1 — Dot-Matrix Earth Globe & Regional Clustering
- **Earth Landmass Cloud:** ~35,000 jittered surface dots pre-sampled from Public Domain Natural Earth 110m land polygons (`earth_dots.bin`). Rendered in a custom GLSL `Points` shader with:
  - Per-dot size jitter and soft anti-aliased circular falloff.
  - Depth/facing attenuation: bright pale ice-mint (`#e6fff6`) on the front hemisphere, smoothly fading to dimmed translucent teal on the limb and back hemisphere (transparent ocean so rear continents remain faintly visible, matching `point-cloud-globe.animatebox.dev`).
  - Up to `4` simultaneous radial pulse ripples (`uRipples[4]`: 3D unit origin on sphere + start time + radius/strength) that momentarily enlarge and tint affected continent dots bright mint-emerald (`#35d6a0`). Ambient pulses fire gently every few seconds; closing a container triggers a strong targeted impact ripple at that pin's exact `(lat, lon)`.
- **Connecting Arcs:** Subtle dashed 3D elevated quadratic/cubic Bezier arcs over the globe surface connecting places listed in `manifest.arcs` (or consecutive places if omitted).
- **Zoomable Regional Clustering (`Clustering.ts`):**
  - Drag to rotate smoothly with gentle inertia; scroll wheel / pinch smoothly adjusts camera distance (`[1.35, 2.85]`).
  - Each frame while in Level 1, front-hemisphere places are projected to screen pixels and greedily clustered whenever two markers fall within `56px` (always respecting `region` labels when summarizing, e.g. `• JAPAN · 3 +`).
  - Clicking a **cluster pill** smoothly rotates and zooms the camera in toward the cluster's bounding sphere so individual place pins spread apart and become clickable.
  - Clicking an **individual place pill** (`• KYOTO — GION +`) transitions into Level 2.

#### Level 2 — Hybrid Location Container (Living Mini 3D Clouds + Orbital Collapse)
- **Opening Transition (`0.9s`):** Camera smoothly orbits & zooms to frame the selected pin; `mini_cloud` files for the location's 10–12 photos fetch in parallel (with a subtle shimmer on slots while loading) and upload into **one merged `THREE.BufferGeometry`** (`ContainerLayer.ts`).
- **Open State (Clarity + Performance):**
  - **Background Pause:** Once the container settles open, globe idle rotation and ambient ripple updates freeze (`globeFrozen = true`), and the globe dims gently (`~35%` opacity) behind the dark translucent glass container (`rgba(11, 31, 26, 0.72)` with subtle `#35d6a0` hairline border) so continent dots never bleed through as "dot soup".
  - **Adaptive Living Mini-Cloud Grid (`1..12` photos):** Displays the location's mini 3D clouds in camera-aligned 3D cells matching the glass container's grid slots (`10–12` → 4×3, `5–9` → 3 columns with centered last row, `1–4` → balanced 2×2 or single row; adapting cleanly to 3×4 or 2×N on narrow screens). All mini clouds run a single GPU vertex shader providing synchronized gentle 3D shifting/parallax breathing (`±3°` subtle sway + soft micro-drift).
  - **Hover & Selection:** Pointer hover raycasts/maps to the active grid cell, tilting that mini cloud gently toward the cursor and showing its photo title. Clicking any mini cloud transitions to Level 3.
- **Closing Transition — The Orbital Swirl & Merge into Pin (`2.8s` interactive / configurable in Director Mode):**
  1. **Frame Dissolve (`0.00–0.18`):** Glass container border, backdrop tint, and header fade smoothly to `0`; globe unfreezes and begins easing back to a regional/global framing.
  2. **Orbital Lift & Swirl (`0.18–0.68`):** Every point across all 10–12 mini clouds detaches from its grid cell in a staggered wave (driven by `aPhotoIndex`, radial distance, and `aSeed`), lifting into 3D space above the globe and sweeping along a curved **orbital vortex trajectory** while briefly desaturating toward luminous ice-mint / `#35d6a0` so the 3D particle stream reads crisply against space.
  3. **Pin Convergence & Impact (`0.68–1.00`):** All ~100k points funnel tightly along converging spiral arcs directly onto the exact 3D `(lat, lon)` surface coordinate of the place's pin, collapsing into a glowing spark as a **mint-emerald radial pulse ripple** sweeps across the surrounding continent dots and the globe resumes gentle idle spin.

#### Level 3 — Full 3D Point Cloud View
- **Opening (`1.0s`):** Clicking a mini cloud fades out the container frame and sibling mini clouds while smoothly zooming the selected mini cloud from its grid slot into full-screen Home framing. In parallel, `full_cloud` (`250k` pts) fetches on demand (or hits the 3-item LRU cache) and smoothly crossfades in over the mini cloud.
- **Open State (Clarity + Performance):**
  - **Full Background Pause:** Both `EarthLayer` and `ContainerLayer` are **completely skipped** (zero simulation ticks, zero draw calls) so 100% of GPU budget renders the active full 3D point cloud at 60 FPS.
  - **Controls:** Smooth Free 3D orbit/pan/zoom around the normalized 3m stage, `R` to reset to Home camera, subtle living shift toggle, `← Back to Set` (`Esc`) to collapse back into the container, and an inactive/hidden architectural hook for future `Hybrid 3D` when `photo.hybrid` is non-null.
  - **Closing (`0.9s`):** Resets smoothly toward Home, crossfades back to the mini cloud, shrinks smoothly into its 4×3 slot as the other mini clouds and glass container reappear, and returns to Level 2.

---

### 5.5 Hidden Director Mode & Deterministic Video Finale Export (`?director=1`)

- **Visibility:** Hidden completely from normal visitors. Loaded only when `?director=1` is present in the URL (and optionally compile-time gated via `VITE_ENABLE_DIRECTOR=true|false` for production static builds).
- **Deterministic Clock Architecture:** All scene layers (`EarthLayer`, `ContainerLayer`, `FullCloudLayer`, `CameraRig`) accept an explicit `SceneEvalState` computed purely from scalar `timeSec`. Interactive browsing advances `timeSec` via `requestAnimationFrame` delta; Director playback and video export evaluate `SceneEvalState` directly at exact `t = frameIndex / fps`, guaranteeing 100% deterministic frame-by-frame output with zero timing drift.
- **Video Finale Sequence (5 Configurable Segments):**
  1. **`Hold Full Cloud` (`0.5s` default):** Starts locked at exact Home pinhole camera of the chosen final photo (`full_cloud`), on `#000000` (optionally transitioning smoothly to `#04110e` as the container/globe enter so frame 0 matches a MoGe-3 desktop clip cut seamlessly!).
  2. **`Collapse to Container` (`1.8s` default):** Full 3D cloud shrinks smoothly into its cell inside the Location Container while the remaining 9–11 mini 3D clouds bloom into their cells, all gently shifting in sync.
  3. **`Container Showcase` (`2.0s` default):** Holds the living 4×3 set of mini 3D clouds cleanly (with interactive `×`/close UI chrome hidden automatically on export; place title optional).
  4. **`Orbital Swirl & Merge to Pin` (`3.2s` default):** Glass container dissolves; all 10–12 clouds sweep through the orbital vortex and collapse into the glowing `(lat, lon)` pin on the Earth, firing the mint-emerald pulse ripple.
  5. **`Globe Outro Spin` (`2.5s` default):** Camera pulls back smoothly while the dot-matrix Earth spins gently with the newly lit location beacon (and optional connecting arcs).
- **Export Pipeline (`VideoExporter.ts`):**
  - Selectable place + starting ("last") photo, aspect/resolution (`1920×1080`, `1080×1920`, `2560×1440`, `3840×2160`, or `Match Photo` — preserving vertical FOV `fov_y` on `#000000` whenever preset and photo aspect ratios differ), FPS (`24 / 30 / 60`), bitrate, and segment durations.
  - Preloads the chosen place's `mini` clouds + the starting photo's `full` cloud before starting capture.
  - Primary path: **WebCodecs `VideoEncoder` (`avc1.640028` / H.264 High Profile) + `mp4-muxer`** producing a clean downloadable `.mp4` with frame-by-frame backpressure (`encoder.encodeQueueSize`) so zero frames are ever dropped even at 4K/60fps.
  - Fallback path: when WebCodecs H.264 is unsupported in the user's browser, falls back to `canvas.captureStream` + `MediaRecorder` WebM with a clear notice in the Director UI.

---

## 6. Design Calls Made (For User Review)

1. **Isolated directory layout (`globe/` + `splat_studio/globe_export/`):** Keeps the standalone web app cleanly separate from `desktop/` without touching or reviving retired `frontend/` or `web/`.
2. **Quantized 12-byte `GLP1` binary format + two LOD tiers (`mini = 8k` pts, `full = 250k` pts) + 3-cloud LRU cache:** Keeps a 12-photo location under ~1 MB for fast web browsing while delivering crisp full-view detail and bounded browser VRAM/RAM.
3. **Committed pre-baked Natural Earth 110m landmass dots (`globe/public/data/earth_dots.bin`, ~420 KB / ~35k dots):** Achieves the exact `animatebox.dev` hollow dot-matrix Earth look with zero map API keys, zero Python geo dependencies, and 100% offline packer/`--demo` execution.
4. **Dynamic screen-space regional clustering (`56px` threshold) + scroll/pinch zoom (`1.35..2.85`):** Prevents overlapping unclickable pins in dense regions while preserving a clean minimal globe at default distance.
5. **Single merged `BufferGeometry` for `1..12` mini clouds in Level 2 (hard cap of `12` photos/place):** Keeps the grid, GPU buffer, and orbital swirl simple, bounded, and under ~1 MB per click; larger sets split cleanly into nearby sub-places separated by regional clustering.
6. **Self-contained `MGP1` contract + direct `MoGe3Model.infer` call:** Inlines the `MGP1` v1 byte/cache format so `globe_export` needs no unmerged worktree dependency, and calls `MoGe3Model.infer` directly to preserve valid-pixel masks, auto-recovered FOV when EXIF focal is missing, and `resolve_moge_refine_steps` without modifying `foreground.py`.
7. **Backdrop bridge (`#000000 → #04110e`), `fov_y`-preserving framing, & chrome-free Director export:** Guarantees frame 0 matches a MoGe-3 desktop clip seam on pure black with zero stretch/crop across export presets before smoothly transitioning into the `#04110e` deep teal-black globe atmosphere.
8. **Built-in CPU `--demo` dataset generator:** Lets the app, orbital collapse, regional clustering, and Director video export be built, tested, and previewed immediately without waiting for GPU MoGe-3 extraction.

---

## 7. What's Left to the Builder

- Exact Natural Earth 110m land-polygon sampling implementation and exact GLSL vortex/curl-noise turbulence equations for the orbital swirl.
- Exact responsive CSS layout details for the translucent glass container (desktop 4×3, tablet 3×4, mobile 2×N), Director control panel layout, and accessibility keyboard focus styles.
- Exact Vitest and pytest unit/integration test cases covering `GLP1` round-trips, EXIF GPS parsing, clustering math, deterministic timeline states, and build verification.
