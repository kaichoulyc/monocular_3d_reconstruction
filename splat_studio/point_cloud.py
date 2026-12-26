"""Single-pass MoGe-3 point-cloud extraction and MGP1 binary packing."""

from __future__ import annotations

import math
import struct
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import UnidentifiedImageError

from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.model import device_for, read_image

MGP1_MAGIC: bytes = b"MGP1"
MGP1_VERSION: int = 1
MGP1_HEADER_BYTES: int = 64
MGP1_POINT_STRIDE: int = 20

MIN_MAX_EDGE: int = 256
MAX_MAX_EDGE: int = 1536
DEFAULT_MAX_EDGE: int = 1024

_HEADER_STRUCT = struct.Struct("<4sIIIIffII")
_HEADER_PAD = b"\x00" * (MGP1_HEADER_BYTES - _HEADER_STRUCT.size)
_POINT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("r", "u1"),
        ("g", "u1"),
        ("b", "u1"),
        ("edge", "u1"),
        ("nx", "i1"),
        ("ny", "i1"),
        ("nz", "i1"),
        ("reserved", "u1"),
    ]
)

_MIN_DEPTH = 1e-4
_MIN_EDGE_DEPTH = 1e-3
_DEPTH_EDGE_GAIN = 1.2
_LUMA_EDGE_GAIN = 2.0
_LUMA_EDGE_WEIGHT = 0.6


def clamp_max_edge(max_edge: int) -> int:
    """Clamp extraction long edge to the supported ``256..1536`` range."""
    return max(MIN_MAX_EDGE, min(MAX_MAX_EDGE, int(max_edge)))


def _sobel_magnitude(field: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Compute 3x3 Sobel gradient magnitude for a single-channel field."""
    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3)
    return np.asarray(np.hypot(gx, gy), dtype=np.float32)


def _log_depth_edge(
    depth: npt.NDArray[np.float32],
    valid: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    """Compute ``[0, 1]`` log-depth discontinuity magnitude."""
    if not np.any(valid):
        return np.zeros(depth.shape, dtype=np.float32)
    fill = float(np.median(depth[valid]))
    safe = np.where(valid, np.maximum(depth, _MIN_EDGE_DEPTH), fill)
    log_d = np.log(safe.astype(np.float32))
    mag = _sobel_magnitude(log_d)
    edge = 1.0 - np.exp(-mag * _DEPTH_EDGE_GAIN)
    return np.asarray(np.where(valid, edge, 0.0), dtype=np.float32)


def _luminance_edge(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    """Compute ``[0, 1]`` grayscale luminance edge magnitude."""
    rgb_f = rgb.astype(np.float32) * (1.0 / 255.0)
    luma = (
        0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]
    ).astype(np.float32)
    mag = _sobel_magnitude(luma)
    return np.asarray(1.0 - np.exp(-mag * _LUMA_EDGE_GAIN), dtype=np.float32)


def compute_edge_weight(
    depth_map: npt.NDArray[np.float32],
    rgb: npt.NDArray[np.uint8],
) -> npt.NDArray[np.float32]:
    """Compute per-pixel ``[0, 1]`` edge weights for particle leaking.

    Combines 3x3 Sobel gradient magnitude on ``log(max(depth, 1e-3))`` with
    grayscale luminance edge magnitude. Pixels with non-finite or non-positive
    depth receive weight ``0.0``.

    Args:
        depth_map: Depth array of shape ``(H, W)``.
        rgb: RGB image array of shape ``(H, W, 3)``.

    Returns:
        Float32 array of shape ``(H, W)`` clamped to ``[0.0, 1.0]``.
    """
    depth_arr = np.asarray(depth_map, dtype=np.float32)
    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    if depth_arr.ndim != 2 or rgb_arr.shape != (*depth_arr.shape, 3):
        raise ValueError("depth_map (H, W) and rgb (H, W, 3) must match.")
    valid = np.isfinite(depth_arr) & (depth_arr > _MIN_EDGE_DEPTH)
    depth_edge = _log_depth_edge(depth_arr, valid)
    luma_edge = _luminance_edge(rgb_arr)
    combined = np.maximum(depth_edge, _LUMA_EDGE_WEIGHT * luma_edge)
    out = np.where(valid, np.clip(combined, 0.0, 1.0), 0.0)
    return np.asarray(out, dtype=np.float32)


def _quantize_normals(
    normals: npt.NDArray[np.float32],
) -> npt.NDArray[np.int8]:
    """Normalize 3D vectors and quantize symmetrically to ``int8``."""
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    safe_mask = np.isfinite(norms) & (norms > 1e-6)
    fallback = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    unit = np.where(safe_mask, normals / np.maximum(norms, 1e-6), fallback)
    scaled = np.rint(np.clip(unit, -1.0, 1.0) * 127.0)
    return np.asarray(np.clip(scaled, -127.0, 127.0), dtype=np.int8)


def _validate_pack_arrays(
    points_xyz: npt.NDArray[np.float32],
    colors_rgb: npt.NDArray[np.uint8],
    normals: npt.NDArray[np.float32],
    edge_weight: npt.NDArray[np.float32],
) -> int:
    """Validate shapes, finiteness, and non-empty point count for packing."""
    count = int(points_xyz.shape[0])
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3).")
    if count == 0:
        raise ValueError("Point cloud has no valid points.")
    if colors_rgb.shape != (count, 3) or normals.shape != (count, 3):
        raise ValueError("colors_rgb and normals must have shape (N, 3).")
    if edge_weight.shape != (count,):
        raise ValueError("edge_weight must have shape (N,).")
    if not bool(np.all(np.isfinite(points_xyz))):
        raise ValueError("points_xyz must contain only finite values.")
    return count


def _validate_pack_scalars(
    image_hw: tuple[int, int],
    focal_px: float,
    center_depth_m: float,
    model_tag: int,
) -> tuple[int, int]:
    """Validate scalar MGP1 header metadata and return ``(width, height)``."""
    height, width = int(image_hw[0]), int(image_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_hw dimensions must be positive.")
    if not math.isfinite(focal_px) or focal_px <= 0.0:
        raise ValueError("focal_px must be finite and positive.")
    if not math.isfinite(center_depth_m) or center_depth_m <= 0.0:
        raise ValueError("center_depth_m must be finite and positive.")
    if model_tag < 0:
        raise ValueError("model_tag must be non-negative.")
    return width, height


def pack_mgp1(
    points_xyz: npt.NDArray[np.float32],
    colors_rgb: npt.NDArray[np.uint8],
    normals: npt.NDArray[np.float32],
    edge_weight: npt.NDArray[np.float32],
    image_hw: tuple[int, int],
    focal_px: float,
    center_depth_m: float,
    model_tag: int,
    flags: int = 0,
) -> bytes:
    """Serialize a point cloud into the compact little-endian MGP1 format.

    Header layout (64 bytes): ``<4sIIIIffII`` followed by 28 zero bytes.
    Record layout (20 bytes): ``<3f3BB3bB`` (XYZ, RGB, edge_u8, normal_i8, 0).

    Args:
        points_xyz: Finite ``(N, 3)`` float32 OpenCV-space coordinates.
        colors_rgb: ``(N, 3)`` uint8 sRGB colors.
        normals: ``(N, 3)`` float32 surface normals.
        edge_weight: ``(N,)`` float32 leak edge weights in ``[0, 1]``.
        image_hw: Source ``(height, width)`` dimensions.
        focal_px: Camera focal length in pixels.
        center_depth_m: Positive median scene depth in meters.
        model_tag: Source model identifier (``3`` = MoGe-3, ``2`` = MoGe-2).
        flags: Reserved bitflags (default ``0``).

    Returns:
        Serialized ``MGP1`` binary payload.
    """
    pts = np.asarray(points_xyz, dtype=np.float32)
    cols = np.asarray(colors_rgb, dtype=np.uint8)
    nrms = np.asarray(normals, dtype=np.float32)
    edges = np.asarray(edge_weight, dtype=np.float32)

    count = _validate_pack_arrays(pts, cols, nrms, edges)
    width, height = _validate_pack_scalars(
        image_hw, focal_px, center_depth_m, model_tag
    )
    edge_u8 = np.asarray(
        np.clip(np.rint(np.nan_to_num(edges, nan=0.0) * 255.0), 0.0, 255.0),
        dtype=np.uint8,
    )
    nrm_i8 = _quantize_normals(nrms)

    records = np.empty(count, dtype=_POINT_DTYPE)
    records["x"] = pts[:, 0]
    records["y"] = pts[:, 1]
    records["z"] = pts[:, 2]
    records["r"] = cols[:, 0]
    records["g"] = cols[:, 1]
    records["b"] = cols[:, 2]
    records["edge"] = edge_u8
    records["nx"] = nrm_i8[:, 0]
    records["ny"] = nrm_i8[:, 1]
    records["nz"] = nrm_i8[:, 2]
    records["reserved"] = 0

    header = (
        _HEADER_STRUCT.pack(
            MGP1_MAGIC,
            MGP1_VERSION,
            count,
            width,
            height,
            float(focal_px),
            float(center_depth_m),
            int(model_tag),
            int(flags),
        )
        + _HEADER_PAD
    )
    return header + records.tobytes()


def _decode_and_resize(
    image_bytes: bytes,
    max_edge: int,
) -> tuple[npt.NDArray[np.uint8], float]:
    """Decode image bytes via ``read_image`` and cap longest edge."""
    if not image_bytes:
        raise ValueError("Choose an image to upload.")
    with tempfile.TemporaryDirectory(prefix="splat-pc-") as tmpdir:
        path = Path(tmpdir) / "input.img"
        path.write_bytes(image_bytes)
        try:
            rgb, focal_px = read_image(path)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                "Choose a valid JPEG, PNG, or WebP image."
            ) from exc

    height, width = rgb.shape[:2]
    limit = clamp_max_edge(max_edge)
    long_edge = max(height, width)
    if long_edge <= limit:
        return rgb, focal_px
    scale = limit / float(long_edge)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    resized = np.asarray(
        cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.uint8,
    )
    return resized, focal_px * (new_w / float(width))


def _filter_valid_cloud(
    points_hw: npt.NDArray[np.float32],
    normals_hw: npt.NDArray[np.float32],
    rgb: npt.NDArray[np.uint8],
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.uint8],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    float,
]:
    """Filter invalid/non-positive depth pixels and return median depth."""
    depth_map = np.asarray(points_hw[..., 2], dtype=np.float32)
    edge_hw = compute_edge_weight(depth_map, rgb)
    valid = (
        np.isfinite(points_hw).all(axis=-1)
        & (depth_map > _MIN_DEPTH)
        & np.isfinite(normals_hw).all(axis=-1)
    )
    pts = np.asarray(points_hw[valid], dtype=np.float32)
    if pts.shape[0] == 0:
        raise ValueError("Point cloud has no valid points.")
    center_depth = float(np.median(pts[:, 2]))
    if not math.isfinite(center_depth) or center_depth <= 0.0:
        raise ValueError("center_depth_m must be finite and positive.")
    return (
        pts,
        np.asarray(rgb[valid], dtype=np.uint8),
        np.asarray(normals_hw[valid], dtype=np.float32),
        np.asarray(edge_hw[valid], dtype=np.float32),
        center_depth,
    )


class PointCloudExtractor:
    """Warm-cached single-pass MoGe-3 / MoGe-2 point-cloud extractor.

    Keeps the loaded geometry model resident between consecutive requests and
    releases it after ``IDLE_TTL_SECONDS`` of inactivity or explicit
    ``unload()`` calls before heavy reconstruction/matting jobs.
    """

    IDLE_TTL_SECONDS: float = 60.0

    def __init__(self) -> None:
        """Initialize an empty extractor without loading model weights."""
        self._lock = threading.Lock()
        self._model: ForegroundGeometryModel | None = None
        self._loaded_version: int | None = None
        self.last_used_monotonic: float | None = None

    def _ensure_model_locked(
        self,
        moge_version: int,
    ) -> ForegroundGeometryModel:
        if self._model is not None and self._loaded_version != moge_version:
            self._unload_locked()
        if self._model is None:
            self._model = ForegroundGeometryModel(moge_version=moge_version)
            self._loaded_version = moge_version
        return self._model

    def _unload_locked(self) -> None:
        model = self._model
        self._model = None
        self._loaded_version = None
        self.last_used_monotonic = None
        if model is not None:
            model.unload()

    def extract(
        self,
        image_bytes: bytes,
        max_edge: int = DEFAULT_MAX_EDGE,
        moge_version: int = 3,
    ) -> bytes:
        """Run single-pass geometry inference and pack an ``MGP1`` payload.

        Args:
            image_bytes: Encoded JPEG, MPO, PNG, or WebP image bytes.
            max_edge: Maximum output long edge, clamped to ``256..1536``.
            moge_version: MoGe version to execute (``2`` or ``3``).

        Returns:
            Serialized ``MGP1`` binary bytes.

        Raises:
            ValueError: If image bytes, version, or predicted depth are invalid.
        """
        if moge_version not in (2, 3):
            raise ValueError(f"moge_version must be 2 or 3, got {moge_version}")
        rgb, focal_px = _decode_and_resize(image_bytes, max_edge)
        height, width = rgb.shape[:2]
        with self._lock:
            model = self._ensure_model_locked(moge_version)
            try:
                points_hw, normals_hw = model.predict(
                    rgb, focal_px, device_for()
                )
            finally:
                self.last_used_monotonic = time.monotonic()

        pts, cols, nrms, edges, center_depth = _filter_valid_cloud(
            points_hw, normals_hw, rgb
        )
        return pack_mgp1(
            pts,
            cols,
            nrms,
            edges,
            (height, width),
            focal_px,
            center_depth,
            model_tag=moge_version,
        )

    def unload(self) -> None:
        """Unload any cached model immediately and clear CUDA memory."""
        with self._lock:
            self._unload_locked()

    def is_idle(self, now: float | None = None) -> bool:
        """Return ``True`` when a cached model exceeded ``IDLE_TTL_SECONDS``.

        Uses a non-blocking lock acquire so callers on the event loop never
        stall behind an in-flight ``extract()`` call.
        """
        current = time.monotonic() if now is None else now
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._model is None or self.last_used_monotonic is None:
                return False
            return (current - self.last_used_monotonic) > self.IDLE_TTL_SECONDS
        finally:
            self._lock.release()

    def maybe_unload_idle(self, now: float | None = None) -> None:
        """Unload the cached model if idle beyond ``IDLE_TTL_SECONDS``."""
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._model is None or self.last_used_monotonic is None:
                return
            if (current - self.last_used_monotonic) <= self.IDLE_TTL_SECONDS:
                return
            self._unload_locked()
