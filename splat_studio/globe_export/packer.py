"""Cache-first MoGe-3 packer emitting GLP1 clouds and manifest.json."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from splat_studio.autosave import SOURCE_CANDIDATE_NAMES
from splat_studio.globe_export.config import (
    MAX_PHOTOS_PER_PLACE,
    GlobeExportConfig,
    PlaceSpec,
)
from splat_studio.globe_export.exif_gps import (
    extract_exif_fov_x,
    extract_exif_gps,
    load_oriented_rgb,
)
from splat_studio.globe_export.glp1 import (
    Glp1Cloud,
    Mgp1Cloud,
    build_glp1_from_mgp1,
    compute_edge_weight,
    lookup_cached_mgp1,
    pack_glp1,
    parse_glp1,
    photo_cache_hash,
    write_mgp1_atomic,
)
from splat_studio.layered.foreground import (
    MOGE3_MODEL_ID,
    resolve_moge_refine_steps,
)
from splat_studio.layered.moge3 import MoGe3InferOptions, MoGe3Model
from splat_studio.model import device_for

_MIN_DEPTH_M = 1e-4
_PACK_STATE_FILENAME = ".pack_state.json"
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
ExtractorFn = Callable[[Path, int], Mgp1Cloud]


@dataclass(frozen=True)
class _PackContext:
    """Shared packing state passed across place and photo helpers."""

    options: PackOptions
    extractor: ExtractorFn
    state: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _PhotoTarget:
    """Identity and source path for one photo being packed."""

    place_id: str
    photo_id: str
    source_path: Path


@dataclass(frozen=True)
class PackOptions:
    """Configuration controlling LOD budgets, caching, and output path."""

    out_dir: Path
    mgp1_cache_dir: Path | None = None
    max_edge: int = 1024
    mini_points: int = 8000
    full_points: int = 250000
    force: bool = False


def default_mgp1_cache_dir() -> Path:
    """Return the platform-default SplatStudio MGP1 point-cloud cache dir."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData")
        if root.name == "AppData":
            root = root / "Local"
        return root / "SplatStudio" / "point_clouds"
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "SplatStudio"
            / "point_clouds"
        )
    xdg = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return xdg / "SplatStudio" / "point_clouds"


def write_bytes_atomic(target: Path, data: bytes) -> None:
    """Atomically write bytes to ``target`` via a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.stem}_", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)


def _resize_long_edge(image: Image.Image, max_edge: int) -> Image.Image:
    """Downscale ``image`` preserving aspect ratio when exceeding max_edge."""
    width, height = image.size
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return image
    scale = float(max_edge) / float(long_edge)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _build_mgp1_from_infer(
    rgb: NDArray[np.uint8],
    out: dict[str, torch.Tensor],
) -> Mgp1Cloud:
    """Convert raw ``MoGe3Model.infer`` outputs into a validated Mgp1Cloud."""
    height, width = rgb.shape[:2]
    points = out["points"].detach().float().cpu().numpy()
    normals = out["normal"].detach().float().cpu().numpy()
    mask = out["mask"].detach().cpu().numpy().astype(bool)
    depth = out["depth"].detach().float().cpu().numpy().astype(np.float32)
    intrinsics = out["intrinsics"].detach().float().cpu().numpy()

    valid = (
        mask
        & np.isfinite(points).all(axis=-1)
        & np.isfinite(normals).all(axis=-1)
        & (points[..., 2] > _MIN_DEPTH_M)
    )
    if not np.any(valid):
        raise ValueError("MoGe-3 returned no valid finite depth points")
    center_depth_m = float(np.median(points[valid, 2]))
    if not math.isfinite(center_depth_m) or center_depth_m <= 0.0:
        raise ValueError(f"Invalid center_depth_m: {center_depth_m}")
    focal_px = float(intrinsics[1, 1]) * float(height)
    edge_map = compute_edge_weight(depth, rgb)
    return Mgp1Cloud(
        width=width,
        height=height,
        focal_px=focal_px,
        center_depth_m=center_depth_m,
        model_tag=3,
        points_xyz=np.asarray(points[valid], dtype=np.float32),
        colors_rgb=np.asarray(rgb[valid], dtype=np.uint8),
        edge_weight=np.asarray(edge_map[valid], dtype=np.float32),
        normals=np.asarray(normals[valid], dtype=np.float32),
    )


class _LazyMoGe3Extractor:
    """Lazy wrapper calling ``MoGe3Model.infer`` directly on cache misses."""

    def __init__(self) -> None:
        self._model: MoGe3Model | None = None
        self._device: torch.device | None = None
        self._refine_steps = resolve_moge_refine_steps(None)

    def _ensure_model(self) -> tuple[MoGe3Model, torch.device]:
        if self._model is None or self._device is None:
            device = device_for()
            model = MoGe3Model.from_pretrained(MOGE3_MODEL_ID)
            model.eval()
            model.to(device)
            self._model = model
            self._device = device
        return self._model, self._device

    def __call__(self, source_path: Path, max_edge: int) -> Mgp1Cloud:
        model, device = self._ensure_model()
        pil_rgb = _resize_long_edge(load_oriented_rgb(source_path), max_edge)
        rgb = np.asarray(pil_rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        fov_x = extract_exif_fov_x(source_path, width, height)
        tensor = (
            torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32))
            .div(255.0)
            .to(device)
        )
        opts = MoGe3InferOptions(
            apply_mask=True,
            fov_x=fov_x,
            refine_steps=self._refine_steps,
            use_fp16=(device.type == "cuda"),
        )
        out = model.infer(tensor, opts)
        return _build_mgp1_from_infer(rgb, out)


def _photo_id_and_title(source_path: Path, seen: set[str]) -> tuple[str, str]:
    """Derive a unique slug ID and display title for a source photo."""
    base_stem = (
        source_path.parent.name
        if source_path.name.lower() in SOURCE_CANDIDATE_NAMES
        else source_path.stem
    )
    slug = _SLUG_RE.sub("_", base_stem.lower()).strip("_") or "photo"
    candidate = slug
    suffix = 2
    while candidate in seen:
        candidate = f"{slug}_{suffix}"
        suffix += 1
    seen.add(candidate)
    title = base_stem.replace("_", " ").replace("-", " ").strip().title()
    return candidate, title or candidate


def _resolve_place_coords(place: PlaceSpec) -> tuple[float, float]:
    """Return manual place coordinates or median EXIF GPS from its photos."""
    if place.lat is not None and place.lon is not None:
        return (place.lat, place.lon)
    samples = [
        gps
        for src in place.sources
        if (gps := extract_exif_gps(src)) is not None
    ]
    if not samples:
        raise ValueError(
            f"Place '{place.id}' has no manual lat/lon and no EXIF GPS tags"
        )
    lats = [pt[0] for pt in samples]
    lons = [pt[1] for pt in samples]
    return (float(statistics.median(lats)), float(statistics.median(lons)))


def _load_pack_state(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Load previous pack parameters from ``.pack_state.json`` if valid."""
    state_path = out_dir / _PACK_STATE_FILENAME
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def _save_pack_state(
    out_dir: Path,
    state: dict[str, dict[str, Any]],
) -> None:
    """Atomically write ``.pack_state.json`` recording pack parameters."""
    state_path = out_dir / _PACK_STATE_FILENAME
    payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
    write_bytes_atomic(state_path, payload.encode("utf-8"))


def _state_matches(
    entry: dict[str, Any] | None,
    hash16: str,
    options: PackOptions,
) -> bool:
    """Return whether stored pack state matches hash and target options."""
    if entry is None:
        return False
    return (
        entry.get("hash16") == hash16
        and entry.get("max_edge") == options.max_edge
        and entry.get("mini_points") == options.mini_points
        and entry.get("full_points") == options.full_points
    )


def _try_reuse_glp1(
    mini_path: Path,
    full_path: Path,
    hash16: str,
    entry: dict[str, Any] | None,
    options: PackOptions,
) -> Glp1Cloud | None:
    """Return parsed full GLP1 if existing outputs match pack parameters."""
    if options.force or not (mini_path.is_file() and full_path.is_file()):
        return None
    if not _state_matches(entry, hash16, options):
        return None
    try:
        parse_glp1(mini_path.read_bytes())
        return parse_glp1(full_path.read_bytes())
    except ValueError:
        return None


def _pack_single_photo(
    target: _PhotoTarget,
    ctx: _PackContext,
) -> tuple[dict[str, Any], str, str]:
    """Pack one photo into mini/full GLP1 binaries and return manifest meta."""
    options = ctx.options
    mini_rel = f"places/{target.place_id}/{target.photo_id}_mini.glp1"
    full_rel = f"places/{target.place_id}/{target.photo_id}_full.glp1"
    mini_path = options.out_dir / mini_rel
    full_path = options.out_dir / full_rel
    state_key = f"{target.place_id}/{target.photo_id}"
    hash16 = photo_cache_hash(target.source_path.read_bytes())

    reused = _try_reuse_glp1(
        mini_path, full_path, hash16, ctx.state.get(state_key), options
    )
    if reused is not None:
        meta = {
            "width": reused.width,
            "height": reused.height,
            "focal_px": round(reused.focal_px, 4),
        }
        return meta, mini_rel, full_rel

    cache_dir = options.mgp1_cache_dir or default_mgp1_cache_dir()
    mgp1 = lookup_cached_mgp1(cache_dir, hash16, options.max_edge)
    if mgp1 is None:
        mgp1 = ctx.extractor(target.source_path, options.max_edge)
        write_mgp1_atomic(cache_dir, hash16, options.max_edge, mgp1)

    mini_cloud = build_glp1_from_mgp1(mgp1, options.mini_points)
    full_cloud = build_glp1_from_mgp1(mgp1, options.full_points)
    write_bytes_atomic(mini_path, pack_glp1(mini_cloud))
    write_bytes_atomic(full_path, pack_glp1(full_cloud))
    ctx.state[state_key] = {
        "hash16": hash16,
        "max_edge": options.max_edge,
        "mini_points": options.mini_points,
        "full_points": options.full_points,
    }
    meta = {
        "width": full_cloud.width,
        "height": full_cloud.height,
        "focal_px": round(full_cloud.focal_px, 4),
    }
    return meta, mini_rel, full_rel


def _default_view_dict(
    config: GlobeExportConfig,
    place_entries: list[dict[str, Any]],
) -> dict[str, float]:
    """Build manifest default_view dict from config or first packed place."""
    if config.default_view is not None:
        dv = config.default_view
        return {"lat": dv.lat, "lon": dv.lon, "distance": dv.distance}
    first = place_entries[0]
    return {
        "lat": float(first["lat"]),
        "lon": float(first["lon"]),
        "distance": 2.75,
    }


def _arcs_list(
    config: GlobeExportConfig,
    place_entries: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build manifest arcs list from config or sequential place chain."""
    if config.arcs:
        return [{"from": arc.from_id, "to": arc.to_id} for arc in config.arcs]
    return [
        {"from": place_entries[i]["id"], "to": place_entries[i + 1]["id"]}
        for i in range(len(place_entries) - 1)
    ]


def _pack_place(
    place: PlaceSpec,
    ctx: _PackContext,
) -> dict[str, Any]:
    """Validate and pack all photos belonging to one place."""
    count = len(place.sources)
    if count == 0 or count > MAX_PHOTOS_PER_PLACE:
        raise ValueError(
            f"Place '{place.id}': expected 1..{MAX_PHOTOS_PER_PLACE} photos, "
            f"got {count}"
        )
    lat, lon = _resolve_place_coords(place)
    seen_ids: set[str] = set()
    photos: list[dict[str, Any]] = []
    for src in place.sources:
        photo_id, title = _photo_id_and_title(src, seen_ids)
        target = _PhotoTarget(place.id, photo_id, src)
        meta, mini_rel, full_rel = _pack_single_photo(target, ctx)
        photos.append(
            {
                "id": photo_id,
                "title": title,
                "width": meta["width"],
                "height": meta["height"],
                "focal_px": meta["focal_px"],
                "mini_cloud": mini_rel,
                "full_cloud": full_rel,
                "hybrid": None,
            }
        )
    entry: dict[str, Any] = {
        "id": place.id,
        "name": place.name,
        "region": place.region,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "photos": photos,
    }
    if place.description:
        entry["description"] = place.description
    return entry


def pack_places(
    config: GlobeExportConfig,
    options: PackOptions,
    extractor: ExtractorFn | None = None,
) -> Path:
    """Pack configured places into static GLP1 files and ``manifest.json``.

    Preserves any existing ``earth_dots.bin`` inside ``options.out_dir``.

    Args:
        config: Validated ``GlobeExportConfig``.
        options: Packing and cache options.
        extractor: Optional custom extractor for testing or alternate backends.

    Returns:
        Path to the written ``manifest.json``.

    Raises:
        ValueError: If options, photo counts, or coordinates are invalid.
    """
    if options.mini_points <= 0 or options.full_points <= 0:
        raise ValueError("mini_points and full_points must be positive")
    if options.max_edge <= 0:
        raise ValueError("max_edge must be positive")
    if not config.places:
        raise ValueError("Config must contain at least one place")

    active_extractor = extractor or _LazyMoGe3Extractor()
    options.out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _PackContext(
        options=options,
        extractor=active_extractor,
        state=_load_pack_state(options.out_dir),
    )
    place_entries = [_pack_place(place, ctx) for place in config.places]
    manifest = {
        "version": 1,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "default_view": _default_view_dict(config, place_entries),
        "arcs": _arcs_list(config, place_entries),
        "places": place_entries,
    }
    _save_pack_state(options.out_dir, ctx.state)
    manifest_path = options.out_dir / "manifest.json"
    payload = json.dumps(manifest, indent=2) + "\n"
    write_bytes_atomic(manifest_path, payload.encode("utf-8"))
    return manifest_path
