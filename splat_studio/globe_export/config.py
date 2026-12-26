"""YAML configuration schema and validation for globe export."""

from __future__ import annotations

import glob
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml  # type: ignore[import-untyped]

from splat_studio.autosave import SOURCE_CANDIDATE_NAMES

MAX_PHOTOS_PER_PLACE = 12


@dataclass(frozen=True)
class PlaceSpec:
    """Declarative specification for one globe location."""

    id: str
    name: str
    region: str
    sources: tuple[Path, ...]
    lat: float | None = None
    lon: float | None = None
    description: str = ""


@dataclass(frozen=True)
class ArcSpec:
    """Declarative connecting arc between two place IDs."""

    from_id: str
    to_id: str


@dataclass(frozen=True)
class DefaultViewSpec:
    """Initial camera framing over the dot-matrix globe."""

    lat: float
    lon: float
    distance: float


@dataclass(frozen=True)
class GlobeExportConfig:
    """Top-level configuration parsed from ``places.yaml``."""

    places: tuple[PlaceSpec, ...]
    arcs: tuple[ArcSpec, ...] = ()
    default_view: DefaultViewSpec | None = None


def _require_str(mapping: dict[object, object], key: str, ctx: str) -> str:
    """Extract a non-empty string field from a YAML mapping."""
    raw = mapping.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{ctx}: '{key}' must be a non-empty string")
    return raw.strip()


def _optional_float(
    mapping: dict[object, object],
    key: str,
    ctx: str,
) -> float | None:
    """Extract an optional finite float field from a YAML mapping."""
    raw = mapping.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{ctx}: '{key}' must be a number")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{ctx}: '{key}' must be finite")
    return val


def _validate_lat_lon(
    lat: float | None,
    lon: float | None,
    place_id: str,
) -> None:
    """Validate optional manual latitude/longitude pair bounds."""
    if (lat is None) != (lon is None):
        raise ValueError(
            f"Place '{place_id}': specify both 'lat' and 'lon' or neither"
        )
    if lat is not None and not -90.0 <= lat <= 90.0:
        raise ValueError(f"Place '{place_id}': lat out of [-90, 90]: {lat}")
    if lon is not None and not -180.0 <= lon <= 180.0:
        raise ValueError(f"Place '{place_id}': lon out of [-180, 180]: {lon}")


def _resolve_dir_source(folder: Path, place_id: str) -> Path:
    """Resolve an autosave scene folder to its ``source.*`` image file."""
    for name in SOURCE_CANDIDATE_NAMES:
        candidate = folder / name
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(
        f"Place '{place_id}': directory '{folder}' has no source image"
    )


def _expand_source_entry(
    entry: object,
    base_dir: Path,
    place_id: str,
) -> list[Path]:
    """Expand one source path, glob, or autosave directory into image paths."""
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError(f"Place '{place_id}': source must be a path string")
    raw_text = entry.strip()
    path_obj = Path(raw_text)
    full_pattern = str(
        path_obj if path_obj.is_absolute() else base_dir / path_obj
    )
    if glob.has_magic(full_pattern):
        matches = sorted(Path(p) for p in glob.glob(full_pattern))
        if not matches:
            raise ValueError(
                f"Place '{place_id}': glob matched no files: {raw_text}"
            )
        return [
            _resolve_dir_source(p, place_id) if p.is_dir() else p.resolve()
            for p in matches
        ]
    resolved = Path(full_pattern)
    if resolved.is_dir():
        return [_resolve_dir_source(resolved, place_id)]
    if not resolved.is_file():
        raise ValueError(
            f"Place '{place_id}': source path not found: {resolved}"
        )
    return [resolved.resolve()]


def _parse_place(raw: object, base_dir: Path) -> PlaceSpec:
    """Parse and validate a single place entry from YAML."""
    if not isinstance(raw, dict):
        raise TypeError("Each entry in 'places' must be a mapping")
    data = cast(dict[object, object], raw)
    place_id = _require_str(data, "id", "places[]")
    ctx = f"Place '{place_id}'"
    name = _require_str(data, "name", ctx)
    region = _require_str(data, "region", ctx)
    raw_desc = data.get("description", "")
    description = raw_desc.strip() if isinstance(raw_desc, str) else ""
    lat = _optional_float(data, "lat", ctx)
    lon = _optional_float(data, "lon", ctx)
    _validate_lat_lon(lat, lon, place_id)

    raw_sources = data.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"{ctx}: 'sources' must be a non-empty list")
    expanded: list[Path] = []
    for entry in raw_sources:
        expanded.extend(_expand_source_entry(entry, base_dir, place_id))
    if len(expanded) > MAX_PHOTOS_PER_PLACE:
        raise ValueError(
            f"{ctx}: has {len(expanded)} photos, max is "
            f"{MAX_PHOTOS_PER_PLACE}; split into nearby sub-places"
        )
    return PlaceSpec(
        id=place_id,
        name=name,
        region=region,
        sources=tuple(expanded),
        lat=lat,
        lon=lon,
        description=description,
    )


def _parse_arcs(raw_arcs: object) -> tuple[ArcSpec, ...]:
    """Parse optional connecting arcs from YAML."""
    if raw_arcs is None:
        return ()
    if not isinstance(raw_arcs, list):
        raise TypeError("'arcs' must be a list of {from, to} mappings")
    arcs: list[ArcSpec] = []
    for entry in raw_arcs:
        if not isinstance(entry, dict):
            raise TypeError("Each arc entry must be a mapping")
        data = cast(dict[object, object], entry)
        arcs.append(
            ArcSpec(
                from_id=_require_str(data, "from", "arcs[]"),
                to_id=_require_str(data, "to", "arcs[]"),
            )
        )
    return tuple(arcs)


def _parse_default_view(raw_view: object) -> DefaultViewSpec | None:
    """Parse optional initial camera view from YAML."""
    if raw_view is None:
        return None
    if not isinstance(raw_view, dict):
        raise TypeError("'default_view' must be a mapping")
    data = cast(dict[object, object], raw_view)
    lat = _optional_float(data, "lat", "default_view")
    lon = _optional_float(data, "lon", "default_view")
    dist = _optional_float(data, "distance", "default_view")
    if lat is None or lon is None or dist is None or dist <= 0.0:
        raise ValueError(
            "default_view requires finite 'lat', 'lon', and positive 'distance'"
        )
    return DefaultViewSpec(lat=lat, lon=lon, distance=dist)


def load_places_config(yaml_path: Path) -> GlobeExportConfig:
    """Load and validate a ``places.yaml`` configuration file.

    Args:
        yaml_path: Path to the YAML config file.

    Returns:
        Validated ``GlobeExportConfig`` with resolved source paths.

    Raises:
        TypeError: If YAML field types are invalid.
        ValueError: If schema values, coordinates, paths, or photo limits fail.
    """
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw_doc: object = yaml.safe_load(handle)
    if not isinstance(raw_doc, dict):
        raise TypeError(f"{yaml_path}: expected a YAML mapping at root")
    doc = cast(dict[object, object], raw_doc)
    raw_places = doc.get("places")
    if not isinstance(raw_places, list) or not raw_places:
        raise ValueError("'places' must be a non-empty list")

    base_dir = yaml_path.resolve().parent
    places: list[PlaceSpec] = []
    seen_ids: set[str] = set()
    for entry in raw_places:
        spec = _parse_place(entry, base_dir)
        if spec.id in seen_ids:
            raise ValueError(f"Duplicate place id: '{spec.id}'")
        seen_ids.add(spec.id)
        places.append(spec)
    return GlobeExportConfig(
        places=tuple(places),
        arcs=_parse_arcs(doc.get("arcs")),
        default_view=_parse_default_view(doc.get("default_view")),
    )
