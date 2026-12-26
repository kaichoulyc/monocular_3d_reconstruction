# Interactive 3D Point-Cloud Globe Web App & Video Finale Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone static Three.js + GLSL 3D point-cloud globe web app (`globe/`) with zoomable regional clustering, a 3-level interactive experience (Globe ↔ Hybrid Glass Location Container with orbital merge ↔ Full 3D Point Cloud), hidden Director Mode with deterministic H.264 MP4 finale export, and an offline Python packer CLI (`splat_studio/globe_export/`).

**Architecture:** `splat_studio/globe_export/` reads `places.yaml`, extracts EXIF GPS/focal metadata, reuses cached `MGP1` point clouds (or runs `MoGe3Model.infer` directly), normalizes depth around `(0, 0, 0)` (`k = 3.0 / center_depth_m`), and writes compact quantized `GLP1` mini (`8k` pts) + full (`250k` pts) web binaries and `manifest.json` (plus a fast CPU `--demo` generator). `globe/` renders all 3 levels inside one shared WebGL2 canvas over a committed pre-baked Natural Earth 110m dot cloud (`earth_dots.bin`), freezing/hiding lower levels when higher levels open, merging all 1–12 mini clouds in a single `BufferGeometry` for the orbital swirl → pin collapse shader, and driving hidden `?director=1` video exports from a pure scalar `timeSec` clock via WebCodecs + `mp4-muxer` (with WebM fallback).

**Tech Stack:** Python 3.12 (`uv`, `PyTorch`, `MoGe-3`, `Pillow`, `NumPy`, `PyYAML`, `pytest`, `ruff`, `mypy`), TypeScript 5, Vite, Three.js + custom GLSL, `mp4-muxer`, Vitest, `world-atlas` + `topojson-client` (build-time offline dot generation only).

**Spec:** `docs/superpowers/specs/2026-12-26-point-cloud-globe-design.md`

## Global Constraints

- **Isolation:** All web code lives in `globe/` and all Python packer code lives in `splat_studio/globe_export/`. Never modify `desktop/`, and never create or revive `frontend/` or `web/`.
- **Coordinate Spaces & Seam Parity:** Globe uses right-handed Three.js Y-up sphere `R = 1.0` (`phi = (90 - latDeg) * DEG2RAD`, `theta = (lonDeg + 180) * DEG2RAD`, `(-sin(phi)*cos(theta), cos(phi), sin(phi)*sin(theta))`). Photo clouds normalize in OpenCV space by `k = 3.0 / center_depth_m` and convert to Three.js Y-up `(x, -y, -z)`; Home camera sits at `(0, 0, 0)` looking down `-Z` with vertical FOV `fov_y = 2 * atan((height / 2) / focal_px)`, preserving `fov_y` across mismatched export aspect ratios.
- **Payloads & Memory:** `earth_dots.bin` (~35k dots, ~420 KB committed offline); `GLP1` mini LOD default `8,000` pts (`4k..12k`, 12B/pt); `GLP1` full LOD default `250,000` pts (`100k..500k`, 12B/pt) with LRU cache capped at `3` resident full clouds; `1..12` photos per place hard limit.
- **Static Relative Paths:** All web fetches resolve against `import.meta.env.BASE_URL` so `globe/dist/` works at both `/` and subpaths.
- **Visual Palette:** `#04110e` globe bg (`#000000` at Director frame 0 bridging smoothly to `#04110e`), `#0b1f1a` glass/pills, `#e6fff6` front dots/ink, `#35d6a0` mint-emerald accent & pulse ripples.
- **Quality & Docs Gates:** Python max line length 80, strict `mypy`, Google docstrings, `uv run --no-sync` (`ruff format --check`, `ruff check`, `mypy`, `pytest`); Web `npm run typecheck`, `npm run test`, `npm run build`; Docs Sync Policy (`docs/kb/`, `README.md`, `THIRD_PARTY_NOTICES.md`).

## Review Focus

- **Corrupt, truncated, or NaN-containing `.mgp1` cache file on disk:** `read_mgp1_bytes` / `lookup_cached_mgp1` must reject bad magic/version/length or non-finite values cleanly instead of panicking or poisoning `GLP1`, allowing transparent re-extraction. (Pinned in Task 1.)
- **Empty valid depth mask or non-positive median depth (`center_depth_m <= 0`):** `normalize_and_convert_to_threejs` and `pack_mgp1` must raise a clear `ValueError` instead of dividing by zero or emitting NaNs. (Pinned in Task 1.)
- **Place with `0` or `>12` photos, or missing both manual `lat`/`lon` and EXIF GPS:** `load_places_config` and `pack_places` must fail with an actionable `ValueError` naming the offending place. (Pinned in Task 2.)
- **South/West EXIF GPS coordinates and malformed zero-denominator EXIF rational tuples:** `extract_exif_gps` must negate S/W coordinates accurately and safely return `None` on corrupt rational values instead of raising `ZeroDivisionError`. (Pinned in Task 2.)
- **Truncated/corrupt `GLP1` network payload or opening >3 full clouds in one session:** `parseGlp1` must throw a typed error without crashing the renderer, and `FullCloudLruCache` must evict entries beyond capacity `3` and invoke a disposal callback so GPU buffers do not leak. (Pinned in Task 3.)

---

## File Structure

| File | Responsibility |
| --- | --- |
| `splat_studio/globe_export/__init__.py` *(create)* | Package exports for `globe_export`. |
| `splat_studio/globe_export/glp1.py` *(create)* | `MGP1` v1 reader/writer + SHA-256 `m3`-first cache, `compute_edge_weight`, depth normalization + OpenCV→Three.js conversion, stratified downsampling, `GLP1` v1 encoder/decoder. |
| `splat_studio/globe_export/exif_gps.py` *(create)* | EXIF `GPSInfo` (`0x8825`) DMS→signed decimal degrees + optional EXIF 35mm-equivalent `fov_x` extractor. |
| `splat_studio/globe_export/config.py` *(create)* | `places.yaml` dataclasses, source resolution (files/globs/Splat Studio autosaves), `1..12` photo cap validation. |
| `splat_studio/globe_export/packer.py` *(create)* | Cache-first `MGP1` → direct `MoGe3Model.infer` pipeline, incremental LOD writer, `manifest.json` generator. |
| `splat_studio/globe_export/demo.py` *(create)* | Fast CPU synthetic multi-region demo generator (3-spot Japan regional cluster + global cities, 10–12 procedural 3D clouds/place). |
| `splat_studio/globe_export/__main__.py` *(create)* | CLI entrypoint (`python -m splat_studio.globe_export [places.yaml | --demo] -o <dir>`). |
| `.gitignore` *(modify)* | Ignore `/globe/node_modules/` and `/globe/dist/`. |
| `globe/package.json`, `tsconfig.json`, `vite.config.ts`, `index.html` *(create)* | Standalone Vite + TypeScript + Three.js + Vitest project configuration. |
| `globe/scripts/generate-earth-dots.mjs` & `globe/public/data/earth_dots.bin` *(create)* | Offline Natural Earth 110m land-polygon sampler and committed 35,000-dot `EDOT` binary (~420 KB). |
| `globe/src/types/{manifest,state}.ts` *(create)* | Typed manifest, 3-level state machine, `SceneEvalState`, and Director timeline types. |
| `globe/src/data/{glp1,earthDots,manifestLoader}.ts` *(create)* | `GLP1` parser + 3-slot `FullCloudLruCache`, `EDOT` loader, `BASE_URL`-relative manifest fetcher. |
| `globe/src/scene/{geo,Clustering,CameraRig,EarthLayer}.ts` *(create)* | Geographic projection, 56px dynamic regional clustering + horizon culling, deterministic `CameraRig`, dot-matrix Earth + dashed arcs + 4-slot radial pulse ripples. |
| `globe/src/scene/{ContainerLayer,FullCloudLayer}.ts` *(create)* | Merged `BufferGeometry` for `1..12` mini clouds + living shift + 3-phase orbital swirl/merge shader; on-demand Full 3D Cloud layer. |
| `globe/src/scene/GlobeApp.ts` *(create)* | Single WebGL2 renderer, 3-level state transitions, background-pause enforcement, deterministic `renderAtState`. |
| `globe/src/ui/{BeaconOverlay,ContainerOverlay,FullCloudHud}.ts`, `src/styles.css`, `src/main.ts` *(create)* | `animatebox.dev`-styled beacon pills, dark translucent glass container, minimal Level 3 HUD, responsive styles, lazy `?director=1` bootstrap. |
| `globe/src/video/{FinaleTimeline,VideoExporter}.ts`, `globe/src/ui/DirectorPanel.ts` *(create)* | Pure 5-segment deterministic finale evaluator, WebCodecs H.264 + `mp4-muxer` (WebM fallback) exporter, hidden Director UI. |
| `docs/kb/features/point-cloud-globe.md` *(create)* & `docs/kb/*.md`, `README.md`, `THIRD_PARTY_NOTICES.md` *(modify)* | Architecture docs, CLI usage, and Natural Earth / Three.js / `mp4-muxer` attributions. |

---

### Task 1: Python `MGP1` / `GLP1` Binary Codecs, Normalization & Cache (`splat_studio/globe_export/glp1.py`)

**Files:**
- Create: `splat_studio/globe_export/__init__.py`
- Create: `splat_studio/globe_export/glp1.py`
- Test: `tests/test_globe_glp1.py`

**Interfaces:**
- Consumes: `numpy`, `scipy`/`cv2` (already in root `pyproject.toml`)
- Produces:
  - Constants: `MGP1_MAGIC = b"MGP1"`, `MGP1_HEADER_BYTES = 64`, `MGP1_POINT_STRIDE = 20`, `GLP1_MAGIC = b"GLP1"`, `GLP1_HEADER_BYTES = 56`, `GLP1_POINT_STRIDE = 12`, `CANONICAL_STAGE_DEPTH_M = 3.0`
  - Dataclasses: `Mgp1Cloud(width, height, focal_px, center_depth_m, model_tag, points_xyz, colors_rgb, edge_weight, normals)` and `Glp1Cloud(width, height, focal_px, center_depth_m, bounds_min, bounds_scale, points_xyz, colors_rgb, edge_weight, seeds)`
  - Functions:
    - `photo_cache_hash(image_bytes: bytes) -> str` (16 lowercase hex chars of SHA-256)
    - `compute_edge_weight(depth_map: NDArray[np.float32], rgb: NDArray[np.uint8]) -> NDArray[np.float32]`
    - `pack_mgp1(cloud: Mgp1Cloud) -> bytes` & `parse_mgp1(blob: bytes) -> Mgp1Cloud`
    - `lookup_cached_mgp1(cache_dir: Path, hash16: str, max_edge: int) -> Mgp1Cloud | None` (`m3` preferred over `m2`; ignores corrupt files)
    - `write_mgp1_atomic(cache_dir: Path, hash16: str, max_edge: int, cloud: Mgp1Cloud) -> Path`
    - `normalize_and_convert_to_threejs(points_cv: NDArray[np.float32], center_depth_m: float) -> NDArray[np.float32]` (scales by `3.0 / center_depth_m`, maps `(x, y, z) -> (x, -y, -z)`)
    - `stratified_downsample_indices(count: int, target_count: int) -> NDArray[np.int64]`
    - `build_glp1_from_mgp1(cloud: Mgp1Cloud, target_points: int) -> Glp1Cloud`
    - `pack_glp1(cloud: Glp1Cloud) -> bytes` & `parse_glp1(blob: bytes) -> Glp1Cloud`

- [ ] **Step 1: Write failing tests in `tests/test_globe_glp1.py`**

```python
from pathlib import Path
import numpy as np
import pytest
from splat_studio.globe_export.glp1 import (
    CANONICAL_STAGE_DEPTH_M,
    GLP1_HEADER_BYTES,
    GLP1_POINT_STRIDE,
    MGP1_HEADER_BYTES,
    MGP1_POINT_STRIDE,
    Mgp1Cloud,
    build_glp1_from_mgp1,
    compute_edge_weight,
    lookup_cached_mgp1,
    normalize_and_convert_to_threejs,
    pack_glp1,
    pack_mgp1,
    parse_glp1,
    parse_mgp1,
    photo_cache_hash,
    write_mgp1_atomic,
)


def test_mgp1_and_glp1_round_trip_and_projection_parity() -> None:
    pts = np.array(
        [[0.2, -0.4, 6.0], [-0.5, 0.3, 9.0], [0.0, 0.0, 12.0]],
        dtype=np.float32,
    )
    rgb = np.array([[255, 128, 10], [10, 200, 50], [20, 30, 40]], dtype=np.uint8)
    edge = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0]] * 3, dtype=np.float32)
    mgp = Mgp1Cloud(640, 480, 520.0, 9.0, 3, pts, rgb, edge, nrm)
    mgp_blob = pack_mgp1(mgp)
    assert len(mgp_blob) == MGP1_HEADER_BYTES + 3 * MGP1_POINT_STRIDE
    assert parse_mgp1(mgp_blob).center_depth_m == pytest.approx(9.0)

    glp = build_glp1_from_mgp1(mgp, target_points=3)
    glp_blob = pack_glp1(glp)
    assert len(glp_blob) == GLP1_HEADER_BYTES + 3 * GLP1_POINT_STRIDE
    decoded = parse_glp1(glp_blob)
    assert decoded.center_depth_m == pytest.approx(CANONICAL_STAGE_DEPTH_M)
    # Pinhole projection invariant: (x/-z) in Three.js == (x/z) in OpenCV
    np.testing.assert_allclose(
        decoded.points_xyz[:, 0] / (-decoded.points_xyz[:, 2]),
        pts[:, 0] / pts[:, 2],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        decoded.points_xyz[:, 1] / (-decoded.points_xyz[:, 2]),
        -pts[:, 1] / pts[:, 2],
        atol=1e-3,
    )


def test_corrupt_or_nan_mgp1_rejected_and_cache_prefers_m3(tmp_path: Path) -> None:
    h = photo_cache_hash(b"hello-photo")
    assert len(h) == 16
    bad_m3 = tmp_path / f"{h}_m3_e1024.mgp1"
    bad_m3.write_bytes(b"MGP1" + b"\x00" * 10)  # truncated (Review Focus #1)
    pts = np.array([[0.1, 0.2, 3.0]], dtype=np.float32)
    rgb = np.array([[100, 150, 200]], dtype=np.uint8)
    edge = np.array([0.4], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
    m2 = Mgp1Cloud(64, 64, 80.0, 3.0, 2, pts, rgb, edge, nrm)
    write_mgp1_atomic(tmp_path, h, 1024, m2)
    found = lookup_cached_mgp1(tmp_path, h, 1024)
    assert found is not None and found.model_tag == 2
    with pytest.raises(ValueError):
        parse_mgp1(bad_m3.read_bytes())


def test_empty_or_non_positive_depth_rejected() -> None:
    # Review Focus #2
    empty = np.zeros((0, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="no valid points"):
        normalize_and_convert_to_threejs(empty, 3.0)
    with pytest.raises(ValueError, match="center_depth_m"):
        normalize_and_convert_to_threejs(
            np.array([[0.0, 0.0, 1.0]], dtype=np.float32), 0.0
        )


def test_compute_edge_weight_highlights_depth_step() -> None:
    depth = np.full((16, 16), 2.0, dtype=np.float32)
    depth[:, 8:] = 10.0
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    w = compute_edge_weight(depth, rgb)
    assert w.shape == (16, 16) and float(w[:, 7:9].max()) > 0.7
    assert float(w[:, 0:3].mean()) < 0.1
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run --no-sync pytest tests/test_globe_glp1.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'splat_studio.globe_export'`).

- [ ] **Step 3: Implement `splat_studio/globe_export/__init__.py` and `splat_studio/globe_export/glp1.py`**

Implement vectorized NumPy structured-dtype packing/unpacking for `MGP1` (`<4sIIIIffII` + 28B padding = 64B header, `<3f3BB3bB` = 20B payload) and `GLP1` (`<4sIIIIff3f3fI` = 56B header, `<3H3BBH` = 12B payload), rejecting truncated payloads, invalid magic/version, `point_count == 0`, non-finite coordinates, or `center_depth_m <= 0`. Keep all functions <= 40 lines, <= 5 params, PEP 8 80-char width, strict mypy.

- [ ] **Step 4: Run tests & Python quality checks**

Run: `uv run --no-sync pytest tests/test_globe_glp1.py -v; uv run --no-sync ruff check splat_studio/globe_export tests/test_globe_glp1.py; uv run --no-sync mypy splat_studio/globe_export tests/test_globe_glp1.py`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- splat_studio/globe_export/__init__.py splat_studio/globe_export/glp1.py tests/test_globe_glp1.py
git commit -m "feat(globe-export): add MGP1/GLP1 codecs, normalization, and disk cache"
```

---

### Task 2: Python `places.yaml` Config, EXIF GPS/Focal, Packer & `--demo` CLI (`splat_studio/globe_export/`)

**Files:**
- Create: `splat_studio/globe_export/exif_gps.py`
- Create: `splat_studio/globe_export/config.py`
- Create: `splat_studio/globe_export/packer.py`
- Create: `splat_studio/globe_export/demo.py`
- Create: `splat_studio/globe_export/__main__.py`
- Test: `tests/test_globe_export_cli.py`

**Interfaces:**
- Consumes: Task 1 (`splat_studio.globe_export.glp1`), `splat_studio.layered.moge3.{MoGe3Model, MoGe3InferOptions}`, `splat_studio.layered.foreground.resolve_moge_refine_steps`, `splat_studio.model.device_for`, `splat_studio.autosave.SOURCE_CANDIDATE_NAMES`
- Produces:
  - `extract_exif_gps(path: Path) -> tuple[float, float] | None` (signed `(lat, lon)`; safe on corrupt/zero-denominator rationals)
  - `extract_exif_fov_x(path: Path, width: int, height: int) -> float | None` (returns `None` when EXIF focal tags are absent so `MoGe3Model.infer` auto-recovers intrinsics)
  - `MAX_PHOTOS_PER_PLACE = 12`, `PlaceSpec`, `GlobeExportConfig`, `load_places_config(yaml_path: Path) -> GlobeExportConfig`
  - `PackOptions(out_dir, mgp1_cache_dir, max_edge=1024, mini_points=8000, full_points=250000, force=False)`
  - `pack_places(config: GlobeExportConfig, options: PackOptions, extractor=None) -> Path` (returns written `manifest.json` path; invokes `MoGe3Model.infer(apply_mask=True, fov_x=exif_fov_x_or_none, refine_steps=resolve_moge_refine_steps(None), use_fp16=device.type=="cuda")` on cache miss; skips unchanged outputs unless `force=True`; never deletes `earth_dots.bin`)
  - `generate_demo_bundle(out_dir: Path, mini_points: int = 2000, full_points: int = 12000) -> Path` (generates 6 places: 3 tight Japan cluster spots `kyoto-gion`, `kyoto-arashiyama`, `osaka-dotonbori` + `tokyo-shinjuku`, `berlin-mitte`, `reykjavik-harbor`, 10–12 procedural 3D clouds each, `manifest.json`, and `places/*/*.glp1`)
  - CLI `python -m splat_studio.globe_export [places.yaml | --demo] -o <out_dir> [--mgp1-cache-dir <dir>] [--mini-points N] [--full-points N] [--force]`

- [ ] **Step 1: Write failing tests in `tests/test_globe_export_cli.py`**

```python
import json
from pathlib import Path
from PIL import Image
import pytest
from splat_studio.globe_export.config import MAX_PHOTOS_PER_PLACE, load_places_config
from splat_studio.globe_export.demo import generate_demo_bundle
from splat_studio.globe_export.exif_gps import dms_to_decimal, extract_exif_gps
from splat_studio.globe_export.glp1 import parse_glp1


def test_dms_to_decimal_handles_south_west_and_zero_denominator() -> None:
    # Review Focus #4
    assert dms_to_decimal(((35, 1), (0, 1), (1332, 100)), "S") == pytest.approx(
        -35.0037, abs=1e-4
    )
    assert dms_to_decimal(((74, 1), (0, 1), (216, 10)), "W") == pytest.approx(
        -74.006, abs=1e-4
    )
    assert dms_to_decimal(((35, 0), (0, 1), (0, 1)), "N") is None


def test_places_config_enforces_photo_cap_and_missing_gps(tmp_path: Path) -> None:
    # Review Focus #3
    imgs = []
    for idx in range(MAX_PHOTOS_PER_PLACE + 1):
        p = tmp_path / f"img_{idx}.jpg"
        Image.new("RGB", (32, 24), (10, 20, 30)).save(p)
        imgs.append(str(p))
    too_many = tmp_path / "too_many.yaml"
    too_many.write_text(
        "places:\n  - id: big\n    name: Big\n    region: Japan\n"
        "    lat: 35.0\n    lon: 135.7\n    sources:\n"
        + "".join(f"      - {p}\n" for p in imgs),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="big"):
        load_places_config(too_many)

    no_gps = tmp_path / "no_gps.yaml"
    no_gps.write_text(
        f"places:\n  - id: lost\n    name: Lost\n    region: X\n"
        f"    sources:\n      - {imgs[0]}\n",
        encoding="utf-8",
    )
    cfg = load_places_config(no_gps)
    assert cfg.places[0].lat is None
    assert extract_exif_gps(Path(imgs[0])) is None


def test_demo_bundle_generates_valid_manifest_and_glp1_files(tmp_path: Path) -> None:
    manifest_path = generate_demo_bundle(tmp_path, mini_points=256, full_points=1024)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert len(data["places"]) >= 6
    japan_places = [p for p in data["places"] if p["region"] == "Japan"]
    assert len(japan_places) >= 3
    first_photo = data["places"][0]["photos"][0]
    assert first_photo["hybrid"] is None
    mini = parse_glp1((tmp_path / first_photo["mini_cloud"]).read_bytes())
    full = parse_glp1((tmp_path / first_photo["full_cloud"]).read_bytes())
    assert len(mini.points_xyz) == 256
    assert len(full.points_xyz) == 1024
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run --no-sync pytest tests/test_globe_export_cli.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `exif_gps.py`, `config.py`, `packer.py`, `demo.py`, and `__main__.py`**

Ensure:
- `packer.py` checks `lookup_cached_mgp1` first, calls `MoGe3Model.infer` directly on miss (using `extract_exif_fov_x` → `float | None`), writes atomic `MGP1` cache, resolves missing place coordinates via median EXIF GPS of its photos (raising `ValueError` naming `place.id` if none found), skips unchanged `GLP1` files unless `force=True`, and preserves any existing `earth_dots.bin`.
- `demo.py` generates visually distinct procedural 3D scenes (torii arches, street corridors, towers, bridges, coastal cliffs, lantern rows) so the interactive globe and orbital swirl look vivid immediately.

- [ ] **Step 4: Run tests & Python quality checks**

Run: `uv run --no-sync pytest tests/test_globe_glp1.py tests/test_globe_export_cli.py -v; uv run --no-sync ruff check splat_studio/globe_export tests/test_globe_glp1.py tests/test_globe_export_cli.py; uv run --no-sync mypy splat_studio/globe_export tests/test_globe_glp1.py tests/test_globe_export_cli.py`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- splat_studio/globe_export/ tests/test_globe_export_cli.py
git commit -m "feat(globe-export): add places config, EXIF GPS, MoGe-3 packer, and --demo CLI"
```

---

### Task 3: Standalone `globe/` Scaffold, Types, Data Loaders (`GLP1`, `EDOT`, LRU Cache) & Committed `earth_dots.bin`

**Files:**
- Modify: `.gitignore`
- Create: `globe/package.json`, `globe/tsconfig.json`, `globe/vite.config.ts`, `globe/index.html`
- Create: `globe/scripts/generate-earth-dots.mjs`, `globe/public/data/earth_dots.bin`
- Create: `globe/src/types/manifest.ts`, `globe/src/types/state.ts`
- Create: `globe/src/data/glp1.ts`, `globe/src/data/earthDots.ts`, `globe/src/data/manifestLoader.ts`
- Test: `globe/tests/data.test.ts`

**Interfaces:**
- Consumes: Task 1 `GLP1` binary layout & Task 2 `manifest.json` schema (`--demo` output)
- Produces:
  - `globe/public/data/earth_dots.bin`: `EDOT` v1 (16-byte header `<4sIII` = `b"EDOT"`, `version = 1`, `count = 35000`, `flags = 0`, followed by `count * 12` bytes of unit-sphere `[f32; 3]` landmass points sampled offline from Public Domain Natural Earth `world-atlas/land-110m.json`).
  - `Manifest`, `PlaceEntry`, `PhotoEntry`, `ArcEntry`, `DefaultView`, `HybridRef` in `src/types/manifest.ts`
  - `AppLevel = "globe" | "container" | "full"`, `DirectorConfig`, `SceneEvalState` in `src/types/state.ts`
  - `GLP1_HEADER_BYTES = 56`, `Glp1Data`, `parseGlp1(buffer: ArrayBuffer): Glp1Data`, `FullCloudLruCache<T>(maxEntries = 3, onEvict?: (val: T) => void)` in `src/data/glp1.ts`
  - `EarthDotsData`, `parseEarthDots(buffer: ArrayBuffer): EarthDotsData`, `loadEarthDots(): Promise<EarthDotsData>` in `src/data/earthDots.ts`
  - `resolveAssetUrl(relativePath: string): string` (honors `import.meta.env.BASE_URL`), `loadManifest(): Promise<Manifest>` in `src/data/manifestLoader.ts`

- [ ] **Step 1: Scaffold `globe/` config files, update `.gitignore` (`/globe/node_modules/`, `/globe/dist/`), install dependencies (`three`, `mp4-muxer`, dev: `vite`, `typescript`, `@types/three`, `vitest`, `world-atlas`, `topojson-client`), and write `globe/tests/data.test.ts`**

Exact 56-byte `GLP1` header layout (`<4sIIIIff3f3fI`): magic `0..3`, version `4..7`, count `8..11`, width `12..15`, height `16..19`, focal `20..23`, center_depth `24..27`, bounds_min `28..39`, bounds_scale `40..51`, flags `52..55`.

```ts
import { describe, expect, it, vi } from "vitest";
import { FullCloudLruCache, GLP1_HEADER_BYTES, parseGlp1 } from "../src/data/glp1";
import { parseEarthDots } from "../src/data/earthDots";

function makeGlp1Buffer(count: number): ArrayBuffer {
  const buf = new ArrayBuffer(GLP1_HEADER_BYTES + count * 12);
  const view = new DataView(buf);
  [0x47, 0x4c, 0x50, 0x31].forEach((b, i) => view.setUint8(i, b));
  view.setUint32(4, 1, true);
  view.setUint32(8, count, true);
  view.setUint32(12, 1024, true);
  view.setUint32(16, 768, true);
  view.setFloat32(20, 900, true);
  view.setFloat32(24, 3.0, true);
  view.setFloat32(28, -1, true);
  view.setFloat32(32, -1, true);
  view.setFloat32(36, -5, true);
  view.setFloat32(40, 2, true);
  view.setFloat32(44, 2, true);
  view.setFloat32(48, 2, true);
  view.setUint32(52, 0, true);
  return buf;
}
```

Write tests asserting:
- Valid `GLP1` (56B header + `N * 12` bytes) decodes positions, sRGB colors, `edgeWeights`, and `seeds` accurately.
- Truncated or wrong-magic `GLP1` / `EDOT` throws a typed `Error` (Review Focus #5).
- `FullCloudLruCache` with capacity `3` evicts the least-recently-used entry on the 4th insert and calls `onEvict` exactly once per evicted entry (Review Focus #5).
- Committed `globe/public/data/earth_dots.bin` parses cleanly with `30_000..40_000` unit-length vectors (`|len - 1.0| < 1e-3`).

- [ ] **Step 2: Run test to verify failure**

Run: `npm --prefix globe run test`
Expected: FAIL (`src/data/glp1.ts` missing).

- [ ] **Step 3: Implement `types/{manifest,state}.ts`, `data/{glp1,earthDots,manifestLoader}.ts`, `scripts/generate-earth-dots.mjs`, generate `public/data/earth_dots.bin` and demo bundle**

Run `node globe/scripts/generate-earth-dots.mjs` to write `globe/public/data/earth_dots.bin` (~35,000 Fibonacci/jittered land dots from `world-atlas/land-110m.json`), and run `uv run --no-sync python -m splat_studio.globe_export --demo -o globe/public/data` to generate initial demo data.

- [ ] **Step 4: Run Vitest & TypeScript check**

Run: `npm --prefix globe run typecheck; npm --prefix globe run test`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- .gitignore globe/package.json globe/package-lock.json globe/tsconfig.json globe/vite.config.ts globe/index.html globe/scripts/ globe/public/data/earth_dots.bin globe/src/types/ globe/src/data/ globe/tests/data.test.ts
git commit -m "feat(globe): scaffold Vite Three.js app, GLP1/EDOT loaders, LRU cache, and Natural Earth dots"
```

---

### Task 4: Geographic Math, Regional Clustering, Deterministic `CameraRig` & `EarthLayer`

**Files:**
- Create: `globe/src/scene/geo.ts`
- Create: `globe/src/scene/Clustering.ts`
- Create: `globe/src/scene/CameraRig.ts`
- Create: `globe/src/scene/EarthLayer.ts`
- Test: `globe/tests/sceneMath.test.ts`

**Interfaces:**
- Consumes: Task 3 (`Manifest`, `PlaceEntry`, `EarthDotsData`, `SceneEvalState`)
- Produces:
  - `latLonToVec3(latDeg: number, lonDeg: number, radius?: number): THREE.Vector3` & `vec3ToLatLon(v: THREE.Vector3): { lat: number; lon: number }`
  - `ClusterMarker { id, kind: "place" | "cluster", label, region, count, screenX, screenY, opacity, places: PlaceEntry[], anchor: THREE.Vector3 }`
  - `computeScreenClusters(places, globeMatrix, camera, viewport, clusterRadiusPx = 56): ClusterMarker[]` (greedy screen-space clustering on front hemisphere with smooth limb fade)
  - `computePhotoFovYDeg(height: number, focalPx: number): number` (`2 * atan((height / 2) / focalPx) * RAD2DEG`)
  - `CameraRig` (manages `THREE.PerspectiveCamera`, globe drag/inertia + scroll/pinch zoom clamped to `[1.35, 2.85]`, cluster zoom target computation, Level 3 Free 3D orbit/pan/zoom + `resetToHome()`, and pure `applyDeterministicPose(state)`)
  - `EarthLayer` (dot-matrix continent `THREE.Points` with custom GLSL shader supporting `#e6fff6` front / dimmed back hemisphere, `uRipples[4]` `#35d6a0` radial pulse waves, `triggerRipple(unitPos, timeSec, strength)`, dashed 3D elevated Bezier arcs, `setFrozen(bool)`, `setDimFactor(0..1)`, `setVisible(bool)`)

- [ ] **Step 1: Write failing tests in `globe/tests/sceneMath.test.ts`**

Test:
- `latLonToVec3` / `vec3ToLatLon` round-trip across poles, equator, and negative S/W coordinates within `1e-4`.
- `computeScreenClusters` groups 3 nearby Japan spots (`kyoto-gion`, `kyoto-arashiyama`, `osaka-dotonbori`) into 1 cluster pill `JAPAN · 3` at `distance = 2.75`, and separates them into 3 distinct `kind: "place"` markers when zoomed in to `distance = 1.40`.
- Back-hemisphere places are culled from visible markers.
- `computePhotoFovYDeg(768, 920.5)` returns exact `2 * atan(384 / 920.5) * 180 / PI` and remains invariant regardless of viewport width/aspect ratio.

- [ ] **Step 2: Run test to verify failure**

Run: `npm --prefix globe run test`
Expected: FAIL.

- [ ] **Step 3: Implement `geo.ts`, `Clustering.ts`, `CameraRig.ts`, and `EarthLayer.ts`**

Implement `EarthLayer` GLSL shader with soft anti-aliased circular discs, per-dot deterministic size jitter, front/back hemisphere alpha & tint ramp, and 4-slot radial great-circle pulse waves (`acos(dot(vUnitPos, uRippleOrigin[i]))`).

- [ ] **Step 4: Run Vitest & TypeScript check**

Run: `npm --prefix globe run typecheck; npm --prefix globe run test`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- globe/src/scene/geo.ts globe/src/scene/Clustering.ts globe/src/scene/CameraRig.ts globe/src/scene/EarthLayer.ts globe/tests/sceneMath.test.ts
git commit -m "feat(globe): add geo math, screen-space clustering, CameraRig, and EarthLayer"
```

---

### Task 5: Level 2 `ContainerLayer` (Merged Mini-Clouds + Orbital Merge Shader) & Level 3 `FullCloudLayer`

**Files:**
- Create: `globe/src/scene/ContainerLayer.ts`
- Create: `globe/src/scene/FullCloudLayer.ts`
- Test: `globe/tests/containerLayout.test.ts`

**Interfaces:**
- Consumes: Task 3 (`Glp1Data`), Task 4 (`computePhotoFovYDeg`)
- Produces:
  - `GridSlot { index, row, col, ndcX, ndcY, widthNdc, heightNdc }`
  - `computeAdaptiveGrid(photoCount: number, viewportAspect: number): GridSlot[]` (`10..12` → 4×3 desktop / 3×4 narrow / 2×N portrait; `5..9` → 3 cols centered last row; `1..4` → 2×2 or single row)
  - `ContainerLayer`:
    - `loadPlaceClouds(clouds: Glp1Data[], targetPinWorld: THREE.Vector3): void` (merges all `1..12` mini clouds into ONE `THREE.BufferGeometry` with `aLocalPos`, `aColor`, `aEdge`, `aSeed`, `aPhotoIndex`, `aCellIndex`)
    - `setGridLayout(slots: GridSlot[], camera: THREE.PerspectiveCamera): void`
    - `setHoverIndex(index: number, pointerLocalX: number, pointerLocalY: number): void`
    - `updateUniforms(params: { timeSec, openProgress, mergeProgress, dimOthersIndex, dimOthersAmount, targetPinWorld, viewportHeight }): void`
    - `dispose(): void`
  - `FullCloudLayer`:
    - `setCloud(cloud: Glp1Data): void`, `setCrossfade(miniOpacity, fullOpacity): void`, `update(timeSec, shiftEnabled, viewportHeight, collapseProgress, targetCellCenter, targetCellScale): void`, `setVisible(bool)`, `dispose(): void`

- [ ] **Step 1: Write failing tests in `globe/tests/containerLayout.test.ts`**

Test:
- `computeAdaptiveGrid` returns non-overlapping centered NDC slots inside `[-0.85, 0.85]` for counts `1`, `4`, `7`, `10`, and `12` on both desktop (`16/9`) and mobile portrait (`9/16`) aspect ratios.
- Every slot has positive width/height and deterministic ordering matching photo index `0..N-1`.

- [ ] **Step 2: Run test to verify failure**

Run: `npm --prefix globe run test`
Expected: FAIL.

- [ ] **Step 3: Implement `ContainerLayer.ts` and `FullCloudLayer.ts`**

Key shader mechanics in `ContainerLayer.ts`:
- `mergeProgress == 0`: renders each mini cloud inside its camera-aligned 3D grid cell with synchronized gentle `±3°` living shift + pointer hover tilt.
- `mergeProgress` in `(0..1]`: staggered per-point release (`aPhotoIndex` + `aSeed`) → lifted curved 3D orbital swirl above the globe with luminous ice-mint (`#e6fff6` → `#35d6a0`) mid-flight desaturation → spiral funnel convergence onto exact `uTargetPinWorld` so all points collapse cleanly into a bright spark on the globe surface at `mergeProgress == 1.0`.
- Both layers compute resolution-independent soft circular dot sizes scaled by `viewportHeight / 1080.0`.

- [ ] **Step 4: Run Vitest & TypeScript check**

Run: `npm --prefix globe run typecheck; npm --prefix globe run test`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- globe/src/scene/ContainerLayer.ts globe/src/scene/FullCloudLayer.ts globe/tests/containerLayout.test.ts
git commit -m "feat(globe): add merged ContainerLayer orbital-merge shader and FullCloudLayer"
```

---

### Task 6: Interactive 3-Level `GlobeApp` Orchestrator & Public UI Overlays

**Files:**
- Create: `globe/src/scene/GlobeApp.ts`
- Create: `globe/src/ui/BeaconOverlay.ts`
- Create: `globe/src/ui/ContainerOverlay.ts`
- Create: `globe/src/ui/FullCloudHud.ts`
- Create: `globe/src/styles.css`
- Create: `globe/src/main.ts`
- Test: `globe/tests/stateMachine.test.ts`

**Interfaces:**
- Consumes: Tasks 3–5 (`Manifest`, `FullCloudLruCache`, `EarthLayer`, `ContainerLayer`, `FullCloudLayer`, `CameraRig`, `computeScreenClusters`)
- Produces:
  - `TransitionController` (pure testable 3-level state machine: `globe` ↔ `container` ↔ `full`, enforcing `earthFrozen` in Level 2 open and `earthVisible = false, containerVisible = false` in Level 3 open, and firing pin impact ripple when container close hits `mergeProgress >= 0.92`)
  - `GlobeApp` (owns `THREE.WebGLRenderer` with `preserveDrawingBuffer: false` interactively / offscreen-safe rendering, exposes `renderAtEvalState(state: SceneEvalState, width?: number, height?: number)` and `preloadPlaceForDirector(placeId, photoId)` for Task 7 Director Mode)
  - Public DOM overlays matching `point-cloud-globe.animatebox.dev` (`#04110e`, `#0b1f1a`, `#e6fff6`, `#35d6a0`, `DM Sans`), responsive dark-glass container frame with hover photo title & `×` close, Level 3 minimal HUD (`← Back to Set`, `Reset View (R)`, living-shift toggle, inactive future `Hybrid 3D` hook only when `photo.hybrid !== null`), and lazy dynamic import of `DirectorPanel` strictly when `?director=1` and `import.meta.env.VITE_ENABLE_DIRECTOR !== "false"`.

- [ ] **Step 1: Write failing state-machine tests in `globe/tests/stateMachine.test.ts`**

Test:
- Opening a place transitions `globe → opening_container → container`, freezing `earthFrozen = true` and dimming `earthDimFactor = 0.35` once settled.
- Opening a photo transitions `container → opening_full → full`, setting `earthVisible = false` and `containerVisible = false` once settled.
- Closing Level 3 returns cleanly to `container` (`earthVisible = true`, `earthFrozen = true`).
- Closing Level 2 runs `closing_container` (`mergeProgress: 0 → 1`), unfreezes the globe, emits the impact ripple event once, and returns to `globe`.

- [ ] **Step 2: Run test to verify failure**

Run: `npm --prefix globe run test`
Expected: FAIL.

- [ ] **Step 3: Implement `GlobeApp.ts`, `BeaconOverlay.ts`, `ContainerOverlay.ts`, `FullCloudHud.ts`, `styles.css`, and `main.ts`**

Wire `Esc` (close Full → Container → Globe) and `R` (reset Level 3 camera to Home). Keep `main.ts` free of any Director UI code unless `?director=1` triggers dynamic `import("./ui/DirectorPanel")`.

- [ ] **Step 4: Run Vitest, TypeScript check, and Vite build**

Run: `npm --prefix globe run typecheck; npm --prefix globe run test; npm --prefix globe run build`
Expected: All PASS; `globe/dist/` builds cleanly.

- [ ] **Step 5: Commit**

```powershell
git add -- globe/src/scene/GlobeApp.ts globe/src/ui/BeaconOverlay.ts globe/src/ui/ContainerOverlay.ts globe/src/ui/FullCloudHud.ts globe/src/styles.css globe/src/main.ts globe/tests/stateMachine.test.ts
git commit -m "feat(globe): wire 3-level GlobeApp state machine and public overlays"
```

---

### Task 7: Hidden Director Mode (`?director=1`), Deterministic Finale Timeline & WebCodecs MP4 Exporter

**Files:**
- Create: `globe/src/video/FinaleTimeline.ts`
- Create: `globe/src/video/VideoExporter.ts`
- Create: `globe/src/ui/DirectorPanel.ts`
- Test: `globe/tests/finaleTimeline.test.ts`

**Interfaces:**
- Consumes: Task 6 (`GlobeApp.renderAtEvalState`, `GlobeApp.preloadPlaceForDirector`), Task 4 (`computePhotoFovYDeg`), `mp4-muxer`
- Produces:
  - `FinaleDurations { holdFullSec: 0.5, collapseToContainerSec: 1.8, containerHoldSec: 2.0, mergeToPinSec: 3.2, outroSpinSec: 2.5 }`
  - `FinaleExportOptions { placeId, startPhotoId, durations, width, height, fps, bitrateMbps, showPlacePillOnGlobe }`
  - `resolveExportDims(preset: "1080p" | "vertical" | "1440p" | "4k" | "match", photoWidth: number, photoHeight: number): { width: number; height: number }` (guarantees even dimensions for H.264)
  - `evaluateFinaleState(timeSec: number, durations: FinaleDurations): SceneEvalState` (pure deterministic function: frame 0 has `bgHex = "#000000"`, exact Home camera, `fullOpacity = 1`, `earthVisible = false`, `containerVisible = false`; smoothly bridges backdrop `#000000 → #04110e` during collapse; drives `mergeProgress: 0 → 1` and targeted pin impact ripple; ends on rotating globe)
  - `exportFinaleVideo(app: GlobeApp, opts: FinaleExportOptions, onProgress, signal: AbortSignal): Promise<{ blob: Blob; filename: string; codecLabel: string }>` (WebCodecs `VideoEncoder` `avc1.640028` + `mp4-muxer` with `encodeQueueSize` backpressure; automatic `MediaRecorder` WebM fallback when WebCodecs H.264 is unavailable)
  - `mountDirectorPanel(app: GlobeApp, manifest: Manifest): void` (floating collapsible panel shown only on `?director=1`, hidden cleanly during frame capture)

- [ ] **Step 1: Write failing tests in `globe/tests/finaleTimeline.test.ts`**

Test:
- At `t = 0`: `phase === "hold_full"`, `fullOpacity === 1`, `earthVisible === false`, `containerVisible === false`, `backdropBlend === 0` (`#000000`), `hideChrome === true`.
- At midpoint of `containerHoldSec`: `phase === "container_hold"`, `containerOpacity === 1`, `mergeProgress === 0`, `earthFrozen === true`.
- At `mergeToPinSec` boundaries: `mergeProgress` ramps monotonically `0 → 1`, triggers `impactRippleActive === true` at convergence.
- At `t = totalDuration`: `phase === "outro_spin"`, `earthVisible === true`, `containerVisible === false`, `backdropBlend === 1` (`#04110e`).
- `resolveExportDims` always returns even integers for every preset including odd-dimension `Match Photo` inputs.

- [ ] **Step 2: Run test to verify failure**

Run: `npm --prefix globe run test`
Expected: FAIL.

- [ ] **Step 3: Implement `FinaleTimeline.ts`, `VideoExporter.ts`, and `DirectorPanel.ts`**

Ensure `VideoExporter` awaits `encoder.encodeQueueSize < 4` between frames for backpressure, closes every `VideoFrame` immediately after `encode()`, handles `AbortSignal` cleanly without leaving the canvas resized, and restores interactive viewport size in `finally`.

- [ ] **Step 4: Run Vitest, TypeScript check, and production Vite build (both default & `VITE_ENABLE_DIRECTOR=false`)**

Run: `npm --prefix globe run typecheck; npm --prefix globe run test; npm --prefix globe run build`
Expected: All PASS.

- [ ] **Step 5: Commit**

```powershell
git add -- globe/src/video/ globe/src/ui/DirectorPanel.ts globe/tests/finaleTimeline.test.ts
git commit -m "feat(globe): add hidden Director mode, deterministic finale timeline, and WebCodecs MP4 export"
```

---

### Task 8: Documentation Sync, Third-Party Notices & Full Verification Gate

**Files:**
- Create: `docs/kb/features/point-cloud-globe.md`
- Modify: `docs/kb/README.md`
- Modify: `docs/kb/tools.md`
- Modify: `docs/kb/decisions.md`
- Modify: `docs/kb/run-history.md`
- Modify: `README.md`
- Modify: `THIRD_PARTY_NOTICES.md`

**Interfaces:**
- Consumes: Final HEAD commit & verified test outputs from Tasks 1–7.
- Produces: Synchronized KB feature guide, `README.md` quick start & feature listing, `THIRD_PARTY_NOTICES.md` entries (Natural Earth 110m Public Domain, `three` MIT, `mp4-muxer` MIT, `world-atlas` ISC), and refreshed `Verified against:` commits per `AGENTS.md`.

- [ ] **Step 1: Write `docs/kb/features/point-cloud-globe.md` and update `docs/kb/*.md`, `README.md`, and `THIRD_PARTY_NOTICES.md`**

Document:
- Purpose & 3-level architecture (`Globe ↔ Hybrid Glass Location Container ↔ Full 3D Point Cloud`), background-pause invariants, and future `photo.hybrid` hook.
- `GLP1` (56B header + 12B point) & inlined `MGP1` cache interop format, `splat_studio.globe_export` CLI (`places.yaml` + `--demo`), EXIF GPS & direct `MoGe3Model.infer` policy.
- `globe/` static build, `earth_dots.bin` (`EDOT` Natural Earth 110m), screen-space regional clustering (`56px`), and hidden `?director=1` deterministic WebCodecs MP4 export.
- Refresh `Verified against: <commit>` on all updated `docs/kb/**/*.md` files.

- [ ] **Step 2: Run full Python + Web verification gates & isolation check**

Run:
```powershell
uv run --no-sync ruff format --check splat_studio tests
uv run --no-sync ruff check splat_studio tests
uv run --no-sync mypy splat_studio tests
uv run --no-sync pytest -v
npm --prefix globe run typecheck
npm --prefix globe run test
npm --prefix globe run build
git diff --name-only ebc9bcd..HEAD
```
Expected: All gates exit 0 with zero errors/warnings, and `git diff --name-only` confirms zero changes inside `desktop/`, `frontend/`, or `web/`.

- [ ] **Step 3: Commit documentation sync**

```powershell
git add -- docs/kb/ README.md THIRD_PARTY_NOTICES.md
git commit -m "docs(kb): document interactive 3D point-cloud globe web app and packer CLI"
```
