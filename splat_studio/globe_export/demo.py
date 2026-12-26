"""Fast CPU procedural 3D point-cloud demo bundle generator."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from splat_studio.globe_export.glp1 import (
    Mgp1Cloud,
    build_glp1_from_mgp1,
    pack_glp1,
)
from splat_studio.globe_export.packer import write_bytes_atomic

_DEMO_WIDTH = 1024
_DEMO_HEIGHT = 768
_DEMO_FOCAL_PX = 880.0
_RGB = tuple[int, int, int]


@dataclass(frozen=True)
class _DemoPlaceDef:
    """Metadata and scene preset list for one synthetic globe location."""

    id: str
    name: str
    region: str
    lat: float
    lon: float
    description: str
    scenes: tuple[tuple[str, str], ...]


_DEMO_PLACES: tuple[_DemoPlaceDef, ...] = (
    _DemoPlaceDef(
        id="kyoto-gion",
        name="Kyoto — Gion",
        region="Japan",
        lat=35.0037,
        lon=135.7785,
        description="Vermilion torii gates and lantern-lit machiya alleys.",
        scenes=(
            ("hanamikoji_dusk", "torii"),
            ("yasaka_lanterns", "lantern_row"),
            ("shrine_approach", "torii"),
            ("gion_corridor", "corridor"),
            ("tatsumi_bridge", "bridge"),
            ("pagoda_vista", "tower"),
            ("back_alley_glow", "lantern_row"),
            ("cedar_gate", "torii"),
            ("canal_walk", "bridge"),
            ("night_teahouse", "lantern_row"),
        ),
    ),
    _DemoPlaceDef(
        id="kyoto-arashiyama",
        name="Kyoto — Arashiyama",
        region="Japan",
        lat=35.0094,
        lon=135.6668,
        description="Bamboo corridors, misty bridges, and cedar slopes.",
        scenes=(
            ("bamboo_grove", "corridor"),
            ("togetsukyo_span", "bridge"),
            ("river_cliffs", "cliffs"),
            ("temple_gate", "torii"),
            ("evening_lanterns", "lantern_row"),
            ("bamboo_bend", "corridor"),
            ("katsura_bank", "cliffs"),
            ("observation_tower", "tower"),
            ("dawn_crossing", "bridge"),
            ("moss_shrine", "torii"),
        ),
    ),
    _DemoPlaceDef(
        id="osaka-dotonbori",
        name="Osaka — Dotonbori",
        region="Japan",
        lat=34.6687,
        lon=135.5013,
        description="Canal reflections, glowing lanterns, and footbridges.",
        scenes=(
            ("canal_neon", "lantern_row"),
            ("ebisubashi_arch", "bridge"),
            ("arcade_canyon", "corridor"),
            ("tower_glow", "tower"),
            ("lantern_facade", "lantern_row"),
            ("waterfront_span", "bridge"),
            ("shrine_alley", "torii"),
            ("skyline_deck", "tower"),
            ("yokocho_lane", "corridor"),
            ("night_quay", "lantern_row"),
        ),
    ),
    _DemoPlaceDef(
        id="tokyo-shinjuku",
        name="Tokyo — Shinjuku",
        region="Japan",
        lat=35.6938,
        lon=139.7034,
        description="Glass high-rise canyons and late-night neon alleys.",
        scenes=(
            ("west_skyscrapers", "tower"),
            ("omoide_lane", "lantern_row"),
            ("neon_corridor", "corridor"),
            ("torii_courtyard", "torii"),
            ("overpass_span", "bridge"),
            ("metro_spire", "tower"),
            ("rain_alley", "lantern_row"),
            ("station_canyon", "corridor"),
            ("park_arch", "bridge"),
            ("midnight_tower", "tower"),
        ),
    ),
    _DemoPlaceDef(
        id="berlin-mitte",
        name="Berlin — Mitte",
        region="Germany",
        lat=52.52,
        lon=13.405,
        description="TV tower spires, colonnades, and Spree river bridges.",
        scenes=(
            ("tv_tower_dusk", "tower"),
            ("museum_colonnade", "corridor"),
            ("spree_crossing", "bridge"),
            ("alexanderplatz", "tower"),
            ("courtyard_arch", "torii"),
            ("river_promenade", "bridge"),
            ("lantern_market", "lantern_row"),
            ("arcade_passage", "corridor"),
            ("spire_silhouette", "tower"),
            ("canal_locks", "bridge"),
        ),
    ),
    _DemoPlaceDef(
        id="reykjavik-harbor",
        name="Reykjavik — Harbor",
        region="Iceland",
        lat=64.1466,
        lon=-21.9426,
        description="Basalt cliffs, harbor beacons, and crisp twilight seas.",
        scenes=(
            ("basalt_headland", "cliffs"),
            ("harbor_beacon", "tower"),
            ("north_pier", "bridge"),
            ("sea_stacks", "cliffs"),
            ("dusk_promenade", "lantern_row"),
            ("fjord_corridor", "corridor"),
            ("cliff_trail", "cliffs"),
            ("lighthouse_point", "tower"),
            ("harbor_bridge", "bridge"),
            ("coastal_mist", "cliffs"),
        ),
    ),
)

_DEMO_ARCS: tuple[tuple[str, str], ...] = (
    ("kyoto-gion", "kyoto-arashiyama"),
    ("kyoto-gion", "osaka-dotonbori"),
    ("kyoto-gion", "tokyo-shinjuku"),
    ("tokyo-shinjuku", "reykjavik-harbor"),
    ("reykjavik-harbor", "berlin-mitte"),
    ("berlin-mitte", "kyoto-gion"),
)


def _sample_box(
    rng: np.random.Generator,
    count: int,
    bounds: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ],
    color: _RGB,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Sample jittered points inside an axis-aligned 3D OpenCV box."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    pts = np.column_stack(
        [
            rng.uniform(x0, x1, count),
            rng.uniform(y0, y1, count),
            rng.uniform(z0, z1, count),
        ]
    ).astype(np.float32)
    jitter = rng.integers(-18, 19, size=(count, 3))
    base = np.asarray(color, dtype=np.int16)
    rgb = np.clip(base + jitter, 0, 255).astype(np.uint8)
    return pts, rgb


def _merge_parts(
    parts: list[tuple[NDArray[np.float32], NDArray[np.uint8]]],
    rng: np.random.Generator,
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Concatenate and deterministically shuffle geometry parts."""
    pts = np.concatenate([p[0] for p in parts], axis=0)
    rgb = np.concatenate([p[1] for p in parts], axis=0)
    order = rng.permutation(len(pts))
    return pts[order], rgb[order]


def _build_torii_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build vermilion torii arch, stone pathway, and dusk sky backdrop."""
    q = max(1, n // 10)
    return [
        _sample_box(
            rng, q, ((-1.15, -0.88), (-1.1, 1.3), (2.7, 3.0)), (225, 62, 42)
        ),
        _sample_box(
            rng, q, ((0.88, 1.15), (-1.1, 1.3), (2.7, 3.0)), (225, 62, 42)
        ),
        _sample_box(
            rng, q, ((-1.75, 1.75), (-1.22, -0.92), (2.6, 3.05)), (238, 72, 46)
        ),
        _sample_box(
            rng, q, ((-1.45, 1.45), (-0.72, -0.52), (2.68, 2.98)), (215, 58, 38)
        ),
        _sample_box(
            rng, q * 2, ((-2.2, 2.2), (1.05, 1.35), (2.0, 5.4)), (66, 76, 82)
        ),
        _sample_box(
            rng, q, ((-0.65, 0.65), (-0.45, 0.75), (4.3, 4.65)), (200, 54, 36)
        ),
        _sample_box(
            rng, q * 3, ((-3.8, 3.8), (-2.4, 0.8), (5.5, 6.2)), (48, 86, 98)
        ),
    ]


def _build_lantern_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build receding alley walls lined with warm glowing lanterns."""
    q = max(1, n // 12)
    parts = [
        _sample_box(
            rng, q * 2, ((-2.3, -1.35), (-1.4, 1.4), (1.9, 5.5)), (54, 46, 48)
        ),
        _sample_box(
            rng, q * 2, ((1.35, 2.3), (-1.4, 1.4), (1.9, 5.5)), (54, 46, 48)
        ),
        _sample_box(
            rng, q * 2, ((-1.45, 1.45), (1.1, 1.4), (1.8, 5.6)), (40, 52, 56)
        ),
    ]
    for idx in range(6):
        z = 2.2 + idx * 0.55
        side = -1.15 if idx % 2 == 0 else 1.15
        hue = (255, 184, 72) if idx % 3 else (248, 92, 68)
        parts.append(
            _sample_box(
                rng,
                q,
                ((side - 0.16, side + 0.16), (-0.55, -0.15), (z, z + 0.25)),
                hue,
            )
        )
    return parts


def _build_corridor_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build deep colonnade / bamboo corridor with luminous overhead canopy."""
    q = max(1, n // 12)
    parts = [
        _sample_box(
            rng, q * 2, ((-1.4, 1.4), (1.0, 1.3), (1.8, 5.8)), (48, 66, 62)
        ),
        _sample_box(
            rng, q * 2, ((-2.2, 2.2), (-1.6, -1.15), (2.2, 5.8)), (56, 148, 112)
        ),
    ]
    for idx in range(4):
        z = 2.1 + idx * 0.9
        parts.append(
            _sample_box(
                rng,
                q,
                ((-1.55, -1.25), (-1.4, 1.15), (z, z + 0.25)),
                (86, 198, 138),
            )
        )
        parts.append(
            _sample_box(
                rng,
                q,
                ((1.25, 1.55), (-1.4, 1.15), (z, z + 0.25)),
                (86, 198, 138),
            )
        )
    return parts


def _build_tower_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build central skyscraper / spire silhouette with lit window bands."""
    q = max(1, n // 10)
    return [
        _sample_box(
            rng,
            q * 2,
            ((-0.42, 0.42), (-1.35, 1.1), (2.7, 3.25)),
            (88, 142, 168),
        ),
        _sample_box(
            rng, q, ((-0.78, 0.78), (-0.7, -0.45), (2.6, 3.35)), (74, 218, 184)
        ),
        _sample_box(
            rng, q, ((-0.12, 0.12), (-2.1, -1.3), (2.9, 3.05)), (236, 255, 248)
        ),
        _sample_box(
            rng, q * 2, ((-2.1, -1.0), (-0.5, 1.15), (3.4, 4.3)), (64, 92, 118)
        ),
        _sample_box(
            rng, q * 2, ((1.0, 2.1), (-0.35, 1.15), (3.5, 4.4)), (72, 106, 128)
        ),
        _sample_box(
            rng, q * 2, ((-2.8, 2.8), (1.05, 1.35), (2.1, 5.2)), (38, 56, 62)
        ),
    ]


def _build_bridge_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build arched bridge deck crossing reflective water plane."""
    q = max(1, n // 10)
    t = rng.uniform(-2.1, 2.1, q * 3).astype(np.float32)
    arch_y = (0.35 + 0.14 * (t * t) - 0.55).astype(np.float32)
    arch_z = rng.uniform(2.6, 3.3, q * 3).astype(np.float32)
    arch_pts = np.column_stack([t, arch_y, arch_z]).astype(np.float32)
    arch_rgb = np.tile(np.array([[222, 198, 162]], dtype=np.uint8), (q * 3, 1))
    return [
        (arch_pts, arch_rgb),
        _sample_box(
            rng, q * 3, ((-3.2, 3.2), (0.85, 1.2), (2.0, 5.6)), (34, 108, 126)
        ),
        _sample_box(
            rng,
            q * 2,
            ((-2.2, 2.2), (-0.75, -0.58), (2.7, 3.2)),
            (142, 224, 198),
        ),
        _sample_box(
            rng, q * 2, ((-3.0, 3.0), (-1.9, 0.2), (4.9, 5.6)), (58, 96, 114)
        ),
    ]


def _build_cliff_parts(
    rng: np.random.Generator,
    n: int,
) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
    """Build coastal basalt cliff terrace over turquoise-slate sea."""
    q = max(1, n // 10)
    return [
        _sample_box(
            rng, q * 3, ((-2.6, -0.25), (-1.2, 0.95), (2.3, 4.4)), (68, 78, 86)
        ),
        _sample_box(
            rng,
            q * 2,
            ((-2.4, -0.55), (-1.35, -0.85), (2.4, 4.1)),
            (92, 134, 112),
        ),
        _sample_box(
            rng, q * 3, ((-0.4, 3.2), (0.82, 1.15), (2.0, 5.6)), (44, 132, 148)
        ),
        _sample_box(
            rng, q, ((-0.65, -0.15), (0.72, 0.9), (2.2, 4.8)), (226, 248, 244)
        ),
        _sample_box(
            rng, q, ((1.1, 2.6), (-1.65, 0.35), (4.6, 5.4)), (78, 168, 142)
        ),
    ]


def _generate_scene_cloud(
    scene_kind: str,
    seed: int,
    base_points: int,
) -> Mgp1Cloud:
    """Create a deterministic synthetic Mgp1Cloud for one preset scene."""
    rng = np.random.default_rng(seed)
    builders = {
        "torii": _build_torii_parts,
        "lantern_row": _build_lantern_parts,
        "corridor": _build_corridor_parts,
        "tower": _build_tower_parts,
        "bridge": _build_bridge_parts,
        "cliffs": _build_cliff_parts,
    }
    builder = builders.get(scene_kind, _build_torii_parts)
    pts, rgb = _merge_parts(builder(rng, base_points), rng)
    angle = float(rng.uniform(-0.18, 0.18))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rot_x = pts[:, 0] * cos_a - (pts[:, 2] - 3.2) * sin_a
    rot_z = pts[:, 0] * sin_a + (pts[:, 2] - 3.2) * cos_a + 3.2
    pts[:, 0] = rot_x
    pts[:, 2] = np.maximum(rot_z, 0.6)
    center_depth = float(np.median(pts[:, 2]))
    edge = rng.uniform(0.15, 0.95, len(pts)).astype(np.float32)
    normals = np.tile(np.array([[0.0, 0.0, -1.0]], np.float32), (len(pts), 1))
    return Mgp1Cloud(
        width=_DEMO_WIDTH,
        height=_DEMO_HEIGHT,
        focal_px=_DEMO_FOCAL_PX,
        center_depth_m=center_depth,
        model_tag=3,
        points_xyz=pts.astype(np.float32),
        colors_rgb=rgb.astype(np.uint8),
        edge_weight=edge,
        normals=normals,
    )


def _write_demo_place(
    place: _DemoPlaceDef,
    place_idx: int,
    out_dir: Path,
    counts: tuple[int, int],
) -> dict[str, Any]:
    """Generate and write GLP1 mini/full clouds for one demo location."""
    mini_points, full_points = counts
    base_points = max(full_points, 2048)
    photos: list[dict[str, Any]] = []
    for photo_idx, (photo_id, scene_kind) in enumerate(place.scenes):
        seed = 10_000 + place_idx * 97 + photo_idx * 13
        mgp1 = _generate_scene_cloud(scene_kind, seed, base_points)
        mini_cloud = build_glp1_from_mgp1(mgp1, mini_points)
        full_cloud = build_glp1_from_mgp1(mgp1, full_points)
        mini_rel = f"places/{place.id}/{photo_id}_mini.glp1"
        full_rel = f"places/{place.id}/{photo_id}_full.glp1"
        write_bytes_atomic(out_dir / mini_rel, pack_glp1(mini_cloud))
        write_bytes_atomic(out_dir / full_rel, pack_glp1(full_cloud))
        photos.append(
            {
                "id": photo_id,
                "title": photo_id.replace("_", " ").title(),
                "width": _DEMO_WIDTH,
                "height": _DEMO_HEIGHT,
                "focal_px": _DEMO_FOCAL_PX,
                "mini_cloud": mini_rel,
                "full_cloud": full_rel,
                "hybrid": None,
            }
        )
    return {
        "id": place.id,
        "name": place.name,
        "region": place.region,
        "lat": place.lat,
        "lon": place.lon,
        "description": place.description,
        "photos": photos,
    }


def generate_demo_bundle(
    out_dir: Path,
    mini_points: int = 2000,
    full_points: int = 12000,
) -> Path:
    """Generate a lightweight synthetic multi-region globe demo bundle.

    Writes ``manifest.json`` and ``places/*/*.glp1`` without modifying any
    existing ``earth_dots.bin`` in ``out_dir``.

    Args:
        out_dir: Output data directory (typically ``globe/public/data``).
        mini_points: Target point count per mini LOD cloud.
        full_points: Target point count per full LOD cloud.

    Returns:
        Path to the written ``manifest.json``.
    """
    if mini_points <= 0 or full_points <= 0:
        raise ValueError("mini_points and full_points must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    places = [
        _write_demo_place(place, idx, out_dir, (mini_points, full_points))
        for idx, place in enumerate(_DEMO_PLACES)
    ]
    manifest = {
        "version": 1,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "default_view": {"lat": 35.0, "lon": 135.7, "distance": 2.75},
        "arcs": [{"from": a, "to": b} for a, b in _DEMO_ARCS],
        "places": places,
    }
    manifest_path = out_dir / "manifest.json"
    payload = json.dumps(manifest, indent=2) + "\n"
    write_bytes_atomic(manifest_path, payload.encode("utf-8"))
    return manifest_path
