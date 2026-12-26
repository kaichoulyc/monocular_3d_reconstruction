"""MGP1 / GLP1 binary codecs, normalization, and disk cache utilities."""

from __future__ import annotations

import hashlib
import math
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

MGP1_MAGIC = b"MGP1"
MGP1_VERSION = 1
MGP1_HEADER_BYTES = 64
MGP1_POINT_STRIDE = 20

GLP1_MAGIC = b"GLP1"
GLP1_VERSION = 1
GLP1_HEADER_BYTES = 56
GLP1_POINT_STRIDE = 12

CANONICAL_STAGE_DEPTH_M = 3.0

_MIN_BOUNDS_SCALE = 1e-5
_MGP1_HEADER_FMT = "<4sIIIIffII28x"
_GLP1_HEADER_FMT = "<4sIIIIff3f3fI"
_MGP1_RECORD_DTYPE = np.dtype(
    [
        ("xyz", "<f4", 3),
        ("rgb", "u1", 3),
        ("edge", "u1"),
        ("nrm", "i1", 3),
        ("pad", "u1"),
    ]
)
_GLP1_RECORD_DTYPE = np.dtype(
    [
        ("qxyz", "<u2", 3),
        ("rgb", "u1", 3),
        ("edge", "u1"),
        ("seed", "<u2"),
    ]
)

Vec3f = tuple[float, float, float]


@dataclass(frozen=True)
class Mgp1Cloud:
    """Metric OpenCV-space point cloud cached in MGP1 v1 format."""

    width: int
    height: int
    focal_px: float
    center_depth_m: float
    model_tag: int
    points_xyz: NDArray[np.float32]
    colors_rgb: NDArray[np.uint8]
    edge_weight: NDArray[np.float32]
    normals: NDArray[np.float32]


@dataclass(frozen=True)
class Glp1Cloud:
    """Quantized Three.js Y-up point cloud packed in GLP1 v1 format."""

    width: int
    height: int
    focal_px: float
    center_depth_m: float
    bounds_min: Vec3f
    bounds_scale: Vec3f
    points_xyz: NDArray[np.float32]
    colors_rgb: NDArray[np.uint8]
    edge_weight: NDArray[np.float32]
    seeds: NDArray[np.float32]


def photo_cache_hash(image_bytes: bytes) -> str:
    """Return the 16-char lowercase SHA-256 hex prefix of photo bytes."""
    return hashlib.sha256(image_bytes).hexdigest()[:16]


def _sobel_magnitude(field: NDArray[np.float32]) -> NDArray[np.float32]:
    """Compute Sobel gradient magnitude on a 2D float32 field."""
    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy).astype(np.float32)


def compute_edge_weight(
    depth_map: NDArray[np.float32],
    rgb: NDArray[np.uint8],
) -> NDArray[np.float32]:
    """Combine log-depth and luminance Sobel gradients into [0, 1] weights.

    Args:
        depth_map: Metric depth array of shape ``(H, W)``.
        rgb: sRGB uint8 image array of shape ``(H, W, 3)``.

    Returns:
        Normalized float32 edge weight map of shape ``(H, W)`` in ``[0, 1]``.

    Raises:
        ValueError: If input dimensions or shapes do not match.
    """
    if depth_map.ndim != 2:
        raise ValueError("depth_map must be 2D")
    if rgb.ndim != 3 or rgb.shape[:2] != depth_map.shape or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3) matching depth_map")
    if depth_map.size == 0:
        return np.empty(depth_map.shape, dtype=np.float32)

    safe_depth = np.nan_to_num(depth_map, nan=1.0, posinf=1.0, neginf=1.0)
    log_depth = np.log(np.maximum(safe_depth, np.float32(1e-3))).astype(
        np.float32
    )
    rgb_f = rgb.astype(np.float32) / np.float32(255.0)
    luma = (
        np.float32(0.299) * rgb_f[..., 0]
        + np.float32(0.587) * rgb_f[..., 1]
        + np.float32(0.114) * rgb_f[..., 2]
    ).astype(np.float32)

    depth_grad = _sobel_magnitude(log_depth)
    luma_grad = _sobel_magnitude(luma)
    combined = depth_grad + np.float32(0.5) * luma_grad
    peak = float(combined.max())
    if peak <= 1e-6 or not math.isfinite(peak):
        return np.zeros(depth_map.shape, dtype=np.float32)
    return np.clip(combined / np.float32(peak), 0.0, 1.0).astype(np.float32)


def _require_positive_finite(name: str, value: float) -> float:
    """Validate that a scalar value is finite and strictly positive."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return float(value)


def _require_finite_vec3(
    name: str,
    vec: Vec3f,
    positive: bool = False,
) -> Vec3f:
    """Validate a 3-element float tuple for finiteness and positivity."""
    if len(vec) != 3:
        raise ValueError(f"{name} must have 3 components")
    for val in vec:
        if not math.isfinite(val) or (positive and val <= 0.0):
            raise ValueError(f"{name} contains invalid component: {val}")
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _validate_base_arrays(
    points_xyz: NDArray[np.float32],
    colors_rgb: NDArray[np.uint8],
    edge_weight: NDArray[np.float32],
) -> int:
    """Validate point cloud array shapes and finiteness, returning count."""
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    count = int(points_xyz.shape[0])
    if count == 0:
        raise ValueError("Point cloud has no valid points")
    if not np.all(np.isfinite(points_xyz)):
        raise ValueError("points_xyz contains non-finite values")
    if colors_rgb.shape != (count, 3):
        raise ValueError("colors_rgb shape mismatch")
    if edge_weight.shape != (count,) or not np.all(np.isfinite(edge_weight)):
        raise ValueError("edge_weight shape mismatch or non-finite")
    return count


def _validate_array(
    name: str,
    values: NDArray[np.float32],
    expected_shape: tuple[int, ...],
) -> None:
    """Validate array shape and finiteness."""
    if values.shape != expected_shape or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} has invalid shape or non-finite values")


def _validate_dimensions(width: int, height: int, focal_px: float) -> None:
    """Validate image dimensions and focal length."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")
    _require_positive_finite("focal_px", focal_px)


def pack_mgp1(cloud: Mgp1Cloud) -> bytes:
    """Serialize an Mgp1Cloud into MGP1 v1 binary bytes.

    Args:
        cloud: Input metric OpenCV-space point cloud.

    Returns:
        Serialized MGP1 byte payload.

    Raises:
        ValueError: If metadata, depth, or point arrays are invalid.
    """
    _validate_dimensions(cloud.width, cloud.height, cloud.focal_px)
    _require_positive_finite("center_depth_m", cloud.center_depth_m)
    if cloud.model_tag < 0:
        raise ValueError("model_tag must be non-negative")
    pts = np.asarray(cloud.points_xyz, dtype=np.float32)
    count = _validate_base_arrays(pts, cloud.colors_rgb, cloud.edge_weight)
    _validate_array("normals", cloud.normals, (count, 3))

    header = struct.pack(
        _MGP1_HEADER_FMT,
        MGP1_MAGIC,
        MGP1_VERSION,
        count,
        cloud.width,
        cloud.height,
        cloud.focal_px,
        cloud.center_depth_m,
        cloud.model_tag,
        0,
    )
    records = np.empty(count, dtype=_MGP1_RECORD_DTYPE)
    records["xyz"] = pts
    records["rgb"] = cloud.colors_rgb.astype(np.uint8, copy=False)
    records["edge"] = np.rint(
        np.clip(cloud.edge_weight, 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    records["nrm"] = np.rint(np.clip(cloud.normals, -1.0, 1.0) * 127.0).astype(
        np.int8
    )
    records["pad"] = 0
    return header + records.tobytes()


def _unpack_mgp1_header(
    blob: bytes,
) -> tuple[int, int, int, float, float, int]:
    """Unpack and validate an MGP1 v1 header."""
    if len(blob) < MGP1_HEADER_BYTES:
        raise ValueError("Truncated MGP1 header")
    (
        magic,
        version,
        count,
        width,
        height,
        focal_px,
        center_depth_m,
        model_tag,
        _flags,
    ) = struct.unpack_from(_MGP1_HEADER_FMT, blob, 0)
    if magic != MGP1_MAGIC:
        raise ValueError(f"Invalid MGP1 magic: {magic!r}")
    if version != MGP1_VERSION:
        raise ValueError(f"Unsupported MGP1 version: {version}")
    if count == 0:
        raise ValueError("MGP1 payload has no valid points")
    _validate_dimensions(width, height, focal_px)
    _require_positive_finite("center_depth_m", center_depth_m)
    expected_len = MGP1_HEADER_BYTES + count * MGP1_POINT_STRIDE
    if len(blob) != expected_len:
        raise ValueError(
            f"MGP1 length mismatch: got {len(blob)}, expected {expected_len}"
        )
    return (count, width, height, focal_px, center_depth_m, model_tag)


def parse_mgp1(blob: bytes) -> Mgp1Cloud:
    """Parse and validate an MGP1 v1 binary payload.

    Args:
        blob: Raw MGP1 bytes.

    Returns:
        Decoded Mgp1Cloud with float32 coordinates and normalized attributes.

    Raises:
        ValueError: If magic/version/size is invalid or values are non-finite.
    """
    count, width, height, focal_px, center_depth_m, model_tag = (
        _unpack_mgp1_header(blob)
    )
    records = np.frombuffer(
        blob, dtype=_MGP1_RECORD_DTYPE, count=count, offset=MGP1_HEADER_BYTES
    )
    xyz = np.array(records["xyz"], dtype=np.float32, copy=True)
    if not np.all(np.isfinite(xyz)):
        raise ValueError("MGP1 points contain non-finite coordinates")
    edge = records["edge"].astype(np.float32) / np.float32(255.0)
    normals = np.clip(
        records["nrm"].astype(np.float32) / np.float32(127.0), -1.0, 1.0
    ).astype(np.float32)
    return Mgp1Cloud(
        width=width,
        height=height,
        focal_px=focal_px,
        center_depth_m=center_depth_m,
        model_tag=model_tag,
        points_xyz=xyz,
        colors_rgb=np.array(records["rgb"], dtype=np.uint8, copy=True),
        edge_weight=edge,
        normals=normals,
    )


def _mgp1_cache_path(
    cache_dir: Path,
    hash16: str,
    model_tag: int,
    max_edge: int,
) -> Path:
    """Return canonical MGP1 cache filename for a hash, model tag, and edge."""
    return cache_dir / f"{hash16}_m{model_tag}_e{max_edge}.mgp1"


def lookup_cached_mgp1(
    cache_dir: Path,
    hash16: str,
    max_edge: int,
) -> Mgp1Cloud | None:
    """Look up a valid cached MGP1 cloud, preferring m3 over m2.

    Corrupt, truncated, or NaN-containing cache files are ignored so the
    caller can transparently re-extract the point cloud.
    """
    if not cache_dir.is_dir():
        return None
    for model_tag in (3, 2):
        candidate = _mgp1_cache_path(cache_dir, hash16, model_tag, max_edge)
        if not candidate.is_file():
            continue
        try:
            with candidate.open("rb") as handle:
                blob = handle.read()
            return parse_mgp1(blob)
        except (OSError, ValueError, struct.error):
            continue
    return None


def write_mgp1_atomic(
    cache_dir: Path,
    hash16: str,
    max_edge: int,
    cloud: Mgp1Cloud,
) -> Path:
    """Atomically serialize and write an MGP1 cache entry to disk."""
    blob = pack_mgp1(cloud)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = _mgp1_cache_path(cache_dir, hash16, cloud.model_tag, max_edge)
    fd, tmp_name = tempfile.mkstemp(
        dir=cache_dir, prefix=f".{target.stem}_", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def normalize_and_convert_to_threejs(
    points_cv: NDArray[np.float32],
    center_depth_m: float,
) -> NDArray[np.float32]:
    """Scale OpenCV points to canonical 3m depth and flip to Three.js Y-up.

    Args:
        points_cv: OpenCV metric points ``(N, 3)`` with ``+X`` right,
            ``+Y`` down, ``+Z`` forward.
        center_depth_m: Median valid depth in meters before normalization.

    Returns:
        Normalized Three.js Y-up coordinates ``(N, 3)`` as ``(x, -y, -z)``.

    Raises:
        ValueError: If points are empty/non-finite or depth is non-positive.
    """
    if points_cv.ndim != 2 or points_cv.shape[1] != 3:
        raise ValueError("points_cv must have shape (N, 3)")
    if points_cv.shape[0] == 0:
        raise ValueError("Point cloud has no valid points")
    _require_positive_finite("center_depth_m", center_depth_m)

    pts = np.asarray(points_cv, dtype=np.float32)
    if not np.all(np.isfinite(pts)):
        raise ValueError("points_cv contains non-finite values")
    scale = np.float32(CANONICAL_STAGE_DEPTH_M / center_depth_m)
    scaled = pts * scale
    out = np.empty_like(scaled, dtype=np.float32)
    out[:, 0] = scaled[:, 0]
    out[:, 1] = -scaled[:, 1]
    out[:, 2] = -scaled[:, 2]
    return out


def stratified_downsample_indices(
    count: int,
    target_count: int,
) -> NDArray[np.int64]:
    """Select deterministic spatially stratified indices across [0, count).

    Uses one jittered sample per disjoint index stratum so row-major image
    arrays never exhibit column-aliasing stripes.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    if target_count >= count:
        return np.arange(count, dtype=np.int64)

    edges = np.arange(target_count + 1, dtype=np.int64) * count // target_count
    spans = edges[1:] - edges[:-1]
    rng = np.random.default_rng(seed=(count * 1_000_003 + target_count))
    offsets = rng.integers(0, spans, dtype=np.int64)
    return (edges[:-1] + offsets).astype(np.int64)


def build_glp1_from_mgp1(
    cloud: Mgp1Cloud,
    target_points: int,
) -> Glp1Cloud:
    """Normalize, downsample, and build a Glp1Cloud from an Mgp1Cloud."""
    _validate_dimensions(cloud.width, cloud.height, cloud.focal_px)
    count = _validate_base_arrays(
        cloud.points_xyz, cloud.colors_rgb, cloud.edge_weight
    )
    indices = stratified_downsample_indices(count, target_points)
    pts_three = normalize_and_convert_to_threejs(
        cloud.points_xyz[indices], cloud.center_depth_m
    )
    xyz_min = pts_three.min(axis=0)
    xyz_max = pts_three.max(axis=0)
    bounds_min: Vec3f = (
        float(xyz_min[0]),
        float(xyz_min[1]),
        float(xyz_min[2]),
    )
    bounds_scale: Vec3f = (
        max(float(xyz_max[0] - xyz_min[0]), _MIN_BOUNDS_SCALE),
        max(float(xyz_max[1] - xyz_min[1]), _MIN_BOUNDS_SCALE),
        max(float(xyz_max[2] - xyz_min[2]), _MIN_BOUNDS_SCALE),
    )

    seed_key = len(pts_three) ^ (cloud.width << 16) ^ cloud.height
    rng = np.random.default_rng(seed=seed_key)
    seeds = rng.random(len(pts_three), dtype=np.float32)

    return Glp1Cloud(
        width=cloud.width,
        height=cloud.height,
        focal_px=cloud.focal_px,
        center_depth_m=CANONICAL_STAGE_DEPTH_M,
        bounds_min=bounds_min,
        bounds_scale=bounds_scale,
        points_xyz=pts_three,
        colors_rgb=cloud.colors_rgb[indices].copy(),
        edge_weight=cloud.edge_weight[indices].copy(),
        seeds=seeds,
    )


def _encode_glp1_records(
    cloud: Glp1Cloud,
    pts: NDArray[np.float32],
    bounds_min: Vec3f,
    bounds_scale: Vec3f,
) -> bytes:
    """Quantize and serialize GLP1 point records."""
    min_arr = np.asarray(bounds_min, dtype=np.float32)
    scale_arr = np.maximum(
        np.asarray(bounds_scale, dtype=np.float32),
        np.float32(_MIN_BOUNDS_SCALE),
    )
    norm_xyz = np.clip((pts - min_arr) / scale_arr, 0.0, 1.0)
    records = np.empty(len(pts), dtype=_GLP1_RECORD_DTYPE)
    records["qxyz"] = np.rint(norm_xyz * 65535.0).astype(np.uint16)
    records["rgb"] = cloud.colors_rgb.astype(np.uint8, copy=False)
    records["edge"] = np.rint(
        np.clip(cloud.edge_weight, 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    records["seed"] = np.rint(np.clip(cloud.seeds, 0.0, 1.0) * 65535.0).astype(
        np.uint16
    )
    return records.tobytes()


def pack_glp1(cloud: Glp1Cloud) -> bytes:
    """Serialize a Glp1Cloud into quantized GLP1 v1 binary bytes.

    Args:
        cloud: Normalized Three.js-space point cloud.

    Returns:
        Serialized GLP1 byte payload (56-byte header + 12 bytes/point).

    Raises:
        ValueError: If metadata, bounds, or point arrays are invalid.
    """
    _validate_dimensions(cloud.width, cloud.height, cloud.focal_px)
    _require_positive_finite("center_depth_m", cloud.center_depth_m)
    b_min = _require_finite_vec3("bounds_min", cloud.bounds_min)
    b_scale = _require_finite_vec3(
        "bounds_scale", cloud.bounds_scale, positive=True
    )
    pts = np.asarray(cloud.points_xyz, dtype=np.float32)
    count = _validate_base_arrays(pts, cloud.colors_rgb, cloud.edge_weight)
    _validate_array("seeds", cloud.seeds, (count,))
    header = struct.pack(
        _GLP1_HEADER_FMT,
        GLP1_MAGIC,
        GLP1_VERSION,
        count,
        cloud.width,
        cloud.height,
        cloud.focal_px,
        cloud.center_depth_m,
        *b_min,
        *b_scale,
        0,
    )
    return header + _encode_glp1_records(cloud, pts, b_min, b_scale)


def _unpack_glp1_header(
    blob: bytes,
) -> tuple[int, int, int, float, float, Vec3f, Vec3f]:
    """Unpack and validate a GLP1 v1 header."""
    if len(blob) < GLP1_HEADER_BYTES:
        raise ValueError("Truncated GLP1 header")
    unpacked = struct.unpack_from(_GLP1_HEADER_FMT, blob, 0)
    magic, version, count, width, height, focal_px, center_depth_m = unpacked[
        :7
    ]
    bounds_min: Vec3f = (
        float(unpacked[7]),
        float(unpacked[8]),
        float(unpacked[9]),
    )
    bounds_scale: Vec3f = (
        float(unpacked[10]),
        float(unpacked[11]),
        float(unpacked[12]),
    )
    if magic != GLP1_MAGIC:
        raise ValueError(f"Invalid GLP1 magic: {magic!r}")
    if version != GLP1_VERSION:
        raise ValueError(f"Unsupported GLP1 version: {version}")
    if count == 0:
        raise ValueError("GLP1 payload has no valid points")
    _validate_dimensions(width, height, focal_px)
    _require_positive_finite("center_depth_m", center_depth_m)
    _require_finite_vec3("bounds_min", bounds_min)
    _require_finite_vec3("bounds_scale", bounds_scale, positive=True)
    expected_len = GLP1_HEADER_BYTES + count * GLP1_POINT_STRIDE
    if len(blob) != expected_len:
        raise ValueError(
            f"GLP1 length mismatch: got {len(blob)}, expected {expected_len}"
        )
    return (
        count,
        width,
        height,
        focal_px,
        center_depth_m,
        bounds_min,
        bounds_scale,
    )


def parse_glp1(blob: bytes) -> Glp1Cloud:
    """Parse and validate a GLP1 v1 binary payload.

    Args:
        blob: Raw GLP1 bytes.

    Returns:
        Decoded Glp1Cloud in Three.js Y-up space.

    Raises:
        ValueError: If header, version, bounds, or byte length are invalid.
    """
    (
        count,
        width,
        height,
        focal_px,
        center_depth_m,
        bounds_min,
        bounds_scale,
    ) = _unpack_glp1_header(blob)
    records = np.frombuffer(
        blob, dtype=_GLP1_RECORD_DTYPE, count=count, offset=GLP1_HEADER_BYTES
    )
    min_arr = np.asarray(bounds_min, dtype=np.float32)
    scale_arr = np.asarray(bounds_scale, dtype=np.float32)
    q_norm = records["qxyz"].astype(np.float32) / np.float32(65535.0)
    points_xyz = (min_arr + q_norm * scale_arr).astype(np.float32)

    return Glp1Cloud(
        width=width,
        height=height,
        focal_px=focal_px,
        center_depth_m=center_depth_m,
        bounds_min=bounds_min,
        bounds_scale=bounds_scale,
        points_xyz=points_xyz,
        colors_rgb=np.array(records["rgb"], dtype=np.uint8, copy=True),
        edge_weight=records["edge"].astype(np.float32) / np.float32(255.0),
        seeds=records["seed"].astype(np.float32) / np.float32(65535.0),
    )
