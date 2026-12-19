"""Global-anchored tiling utilities for high-resolution depth, 3DGS, & Difix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

__all__ = [
    "TileWindow",
    "TiledMogeRequest",
    "align_tile_inv_depth_to_global",
    "compute_tile_grid",
    "predict_tiled_moge_geometry",
    "refine_tiled_with_difix",
    "select_border_tile_windows",
    "tile_blend_weights",
    "tile_intrinsics",
]

_MIN_DEPTH = 1e-4
_GLOBAL_MOGE_EDGE = 1024
_HUBER_ITERS = 6
_MIN_BLEND_WEIGHT = 0.02
_RESIDUAL_MAX_EDGE = 128


class MogePredictorLike(Protocol):
    """Minimal protocol for MoGe geometry inference."""

    def predict(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Predict metric 3D points and unit surface normals."""


class DifixRefinerLike(Protocol):
    """Minimal protocol for reference-conditioned Difix view refinement."""

    def refine(
        self,
        novel_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        seed: int = 42,
    ) -> NDArray[np.uint8]:
        """Refine one novel view using the reference RGB image."""


@dataclass(frozen=True)
class TileWindow:
    """Axis-aligned pixel crop window inside a full-resolution frame."""

    y0: int
    x0: int
    y1: int
    x1: int
    row: int
    col: int

    @property
    def height(self) -> int:
        """Window height in pixels."""
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        """Window width in pixels."""
        return self.x1 - self.x0


@dataclass(frozen=True)
class TiledMogeRequest:
    """Inputs for global-anchored overlapping tiled MoGe geometry."""

    rgb: NDArray[np.uint8]
    focal_px: float
    tile_size: int
    overlap: float
    device: torch.device


def _align_down_8(value: int) -> int:
    return value if value < 8 else (value // 8) * 8


def _axis_starts(length: int, win: int, overlap: float) -> list[int]:
    if length <= win:
        return [0]
    if overlap <= 0.0:
        stride = win
    else:
        stride = max(8, _align_down_8(int(round(win * (1.0 - overlap)))))
    max_start = length - win
    count = math.ceil(max_start / stride) + 1
    raw = np.linspace(0.0, float(max_start), num=count)
    starts: list[int] = []
    for idx, val in enumerate(raw):
        is_end = idx in (0, count - 1)
        pos = int(round(val)) if is_end else _align_down_8(int(round(val)))
        clamped = max(0, min(max_start, pos))
        if not starts or clamped != starts[-1]:
            starts.append(clamped)
    return starts


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int,
    overlap: float,
) -> list[TileWindow]:
    """Compute a covering grid of ``TileWindow`` crops across ``(H, W)``.

    Args:
        height: Full image height in pixels.
        width: Full image width in pixels.
        tile_size: Target square tile edge in pixels.
        overlap: Fractional overlap in ``[0.0, 0.5]`` (``0.0`` partitions).

    Returns:
        Row-major list of ``TileWindow`` instances covering the full frame.
    """
    if height <= 0 or width <= 0 or tile_size < 1:
        raise ValueError("height, width, and tile_size must be positive.")
    win_h = _align_down_8(min(height, tile_size))
    win_w = _align_down_8(min(width, tile_size))
    if height <= win_h and width <= win_w:
        return [TileWindow(0, 0, height, width, 0, 0)]
    y_starts = _axis_starts(height, win_h, overlap)
    x_starts = _axis_starts(width, win_w, overlap)
    windows: list[TileWindow] = []
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            windows.append(TileWindow(y0, x0, y0 + win_h, x0 + win_w, row, col))
    return windows


def tile_intrinsics(
    full_w: int,
    full_h: int,
    focal_px: float,
    win: TileWindow,
    device: torch.device,
) -> torch.Tensor:
    """Build exact shifted-principal-point ``3x3`` intrinsics for a tile.

    Args:
        full_w: Full image width in pixels.
        full_h: Full image height in pixels.
        focal_px: Isotropic pinhole focal length in pixels.
        win: Crop window inside the full frame.
        device: Target PyTorch device for the intrinsics matrix.

    Returns:
        ``(3, 3)`` float32 pinhole matrix ``K_tile`` matching full-frame rays.
    """
    return torch.tensor(
        [
            [focal_px, 0.0, full_w * 0.5 - win.x0],
            [0.0, focal_px, full_h * 0.5 - win.y0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )


def _feather_1d(
    length: int,
    margin: int,
    has_start: bool,
    has_end: bool,
) -> NDArray[np.float32]:
    weights = np.ones(length, dtype=np.float32)
    eff = max(1, min(margin, length // 2))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, eff, dtype=np.float32))
    ramp = np.maximum(ramp, _MIN_BLEND_WEIGHT)
    if has_start:
        weights[:eff] = np.minimum(weights[:eff], ramp)
    if has_end:
        weights[length - eff :] = np.minimum(
            weights[length - eff :], ramp[::-1]
        )
    return weights


def tile_blend_weights(
    win: TileWindow,
    full_hw: tuple[int, int],
    overlap: float,
) -> NDArray[np.float32]:
    """Compute separable raised-cosine blend weights for an interior tile.

    Outer image borders stay at weight ``1.0`` to avoid edge darkening.

    Args:
        win: Crop window inside ``full_hw``.
        full_hw: Full image ``(height, width)`` in pixels.
        overlap: Fractional overlap used to size interior feather margins.

    Returns:
        Float32 weight map of shape ``(win.height, win.width)``.
    """
    full_h, full_w = full_hw
    my = max(1, int(round(win.height * max(overlap, 0.0))))
    mx = max(1, int(round(win.width * max(overlap, 0.0))))
    wy = _feather_1d(win.height, my, win.y0 > 0, win.y1 < full_h)
    wx = _feather_1d(win.width, mx, win.x0 > 0, win.x1 < full_w)
    return np.asarray(wy[:, None] * wx[None, :], dtype=np.float32)


def _weighted_affine(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    w: NDArray[np.float64],
) -> tuple[float, float] | None:
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return None
    xm = float(np.sum(w * x) / w_sum)
    ym = float(np.sum(w * y) / w_sum)
    dx = x - xm
    denom = float(np.sum(w * dx * dx))
    if denom <= 1e-18:
        return None
    slope = float(np.sum(w * dx * (y - ym)) / denom)
    return slope, ym - slope * xm


def _fit_huber_affine(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float]:
    med_x = float(np.median(x))
    med_y = float(np.median(y))
    fallback = (med_y / max(med_x, _MIN_DEPTH), 0.0)
    if float(np.std(x)) < 1e-7:
        return fallback
    fit = _weighted_affine(x, y, np.ones_like(x))
    if fit is None or fit[0] <= 0.0:
        return fallback
    y_scale = max(abs(med_y), 1e-6)
    for _ in range(_HUBER_ITERS):
        res = np.abs(y - (fit[0] * x + fit[1]))
        mad = float(np.median(np.abs(res - np.median(res))))
        delta = max(1.4826 * mad, 1e-4 * y_scale)
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
        nxt = _weighted_affine(x, y, w)
        if nxt is None or not (math.isfinite(nxt[0]) and nxt[0] > 0.0):
            break
        fit = nxt
    return fit


def _lowpass_residual(
    residual: NDArray[np.float32],
    valid: NDArray[np.bool_],
) -> NDArray[np.float32]:
    height, width = residual.shape[:2]
    long_edge = max(height, width)
    scale = min(1.0, _RESIDUAL_MAX_EDGE / float(long_edge))
    wh = max(4, round(height * scale))
    ww = max(4, round(width * scale))
    clean = np.where(valid, residual, 0.0).astype(np.float32)
    mask_f = valid.astype(np.float32)
    small_r = cv2.resize(clean, (ww, wh), interpolation=cv2.INTER_AREA)
    small_m = cv2.resize(mask_f, (ww, wh), interpolation=cv2.INTER_AREA)
    sigma = max(2.0, min(wh, ww) / 6.0)
    blur_r = cv2.GaussianBlur(small_r, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blur_m = cv2.GaussianBlur(small_m, (0, 0), sigmaX=sigma, sigmaY=sigma)
    small_out = blur_r / np.maximum(blur_m, 1e-4)
    return np.asarray(
        cv2.resize(small_out, (width, height), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )


def align_tile_inv_depth_to_global(
    tile_z: NDArray[np.float32],
    global_inv: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Align tile inverse depth to global guide preserving sharp edges.

    Fits a robust Huber affine transform on ``1/Z`` and adds a low-frequency
    residual field so global scale, road slope, and tilt match the full frame.

    Args:
        tile_z: Metric depth map predicted on one crop ``(h, w)``.
        global_inv: Corresponding global inverse-depth guide ``(h, w)``.

    Returns:
        Aligned inverse-depth map ``(h, w)`` float32.
    """
    valid = (
        np.isfinite(tile_z)
        & (tile_z > _MIN_DEPTH)
        & np.isfinite(global_inv)
        & (global_inv > _MIN_DEPTH)
    )
    if int(np.sum(valid)) < 16:
        return global_inv.astype(np.float32, copy=True)
    inv_tile = np.where(
        valid, 1.0 / np.maximum(tile_z, _MIN_DEPTH), 0.0
    ).astype(np.float32)
    x = inv_tile[valid].astype(np.float64)
    y = global_inv[valid].astype(np.float64)
    slope, shift = _fit_huber_affine(x, y)
    affine_inv = (slope * inv_tile + shift).astype(np.float32)
    delta_low = _lowpass_residual(global_inv - affine_inv, valid)
    g_vals = global_inv[valid]
    low = max(_MIN_DEPTH, float(np.min(g_vals)) * 0.5)
    high = max(low, float(np.max(g_vals)) * 2.0)
    aligned = np.clip(affine_inv + delta_low, low, high).astype(np.float32)
    return np.asarray(np.where(valid, aligned, global_inv), dtype=np.float32)


def _unproject_pinhole_points(
    z_map: NDArray[np.float32], focal_px: float
) -> NDArray[np.float32]:
    height, width = z_map.shape[:2]
    f_safe = max(focal_px, 1e-3)
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / f_safe
    v = (np.arange(height, dtype=np.float32) + 0.5 - height * 0.5) / f_safe
    gx, gy = np.meshgrid(u, v)
    return np.asarray(
        np.stack([gx * z_map, gy * z_map, z_map], axis=-1), dtype=np.float32
    )


def _normals_from_points(pts: NDArray[np.float32]) -> NDArray[np.float32]:
    height, width = pts.shape[:2]
    if height < 2 or width < 2:
        out = np.zeros_like(pts, dtype=np.float32)
        out[..., 2] = -1.0
        return out
    dx = np.empty_like(pts)
    dy = np.empty_like(pts)
    dx[:, 1:-1] = (pts[:, 2:] - pts[:, :-2]) * 0.5
    dx[:, 0] = pts[:, 1] - pts[:, 0]
    dx[:, -1] = pts[:, -1] - pts[:, -2]
    dy[1:-1, :] = (pts[2:, :] - pts[:-2, :]) * 0.5
    dy[0, :] = pts[1, :] - pts[0, :]
    dy[-1, :] = pts[-1, :] - pts[-2, :]
    cross = np.cross(dx, dy).astype(np.float32)
    norms = np.linalg.norm(cross, axis=-1, keepdims=True)
    unit = np.where(norms > 1e-8, cross / np.maximum(norms, 1e-8), 0.0)
    flip = np.sum(unit * np.array([0.0, 0.0, -1.0], np.float32), axis=-1) < 0.0
    unit = np.where(flip[..., None], -unit, unit)
    bad = norms[..., 0] <= 1e-8
    if np.any(bad):
        unit[bad] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    return np.asarray(unit, dtype=np.float32)


def _global_inv_depth(
    req: TiledMogeRequest, moge: MogePredictorLike
) -> NDArray[np.float32]:
    height, width = req.rgb.shape[:2]
    long_edge = max(height, width)
    scale = min(1.0, _GLOBAL_MOGE_EDGE / float(long_edge))
    if scale < 1.0:
        gw = max(8, round(width * scale))
        gh = max(8, round(height * scale))
        g_rgb = np.asarray(
            cv2.resize(req.rgb, (gw, gh), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
        g_focal = req.focal_px * (gw / float(width))
    else:
        g_rgb = req.rgb
        g_focal = req.focal_px
    g_pts, _ = moge.predict(g_rgb, g_focal, req.device)
    g_z = np.asarray(g_pts[..., 2], dtype=np.float32)
    if g_z.shape != (height, width):
        g_z = np.asarray(
            cv2.resize(g_z, (width, height), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    return np.asarray(1.0 / np.maximum(g_z, _MIN_DEPTH), dtype=np.float32)


def predict_tiled_moge_geometry(
    req: TiledMogeRequest,
    moge: MogePredictorLike,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Run global-anchored overlapping tiled MoGe depth and unproject points.

    Args:
        req: Image, focal length, tiling configuration, and compute device.
        moge: Lazy-loading ``MogeGeometryModel`` (or compatible test fake).

    Returns:
        Tuple ``(points_3d, normals)`` at full ``req.rgb`` resolution.
    """
    height, width = req.rgb.shape[:2]
    if max(height, width) <= req.tile_size:
        return moge.predict(req.rgb, req.focal_px, req.device)
    global_inv = _global_inv_depth(req, moge)
    inv_accum = np.zeros((height, width), dtype=np.float64)
    w_accum = np.zeros((height, width), dtype=np.float64)
    for win in compute_tile_grid(height, width, req.tile_size, req.overlap):
        tile_rgb = req.rgb[win.y0 : win.y1, win.x0 : win.x1]
        t_pts, _ = moge.predict(tile_rgb, req.focal_px, req.device)
        t_z = np.asarray(t_pts[..., 2], dtype=np.float32)
        g_slice = global_inv[win.y0 : win.y1, win.x0 : win.x1]
        aligned = align_tile_inv_depth_to_global(t_z, g_slice)
        weights = tile_blend_weights(win, (height, width), req.overlap)
        inv_accum[win.y0 : win.y1, win.x0 : win.x1] += weights * aligned
        w_accum[win.y0 : win.y1, win.x0 : win.x1] += weights
    fused_inv = (inv_accum / np.maximum(w_accum, 1e-6)).astype(np.float32)
    z_fused = (1.0 / np.maximum(fused_inv, _MIN_DEPTH)).astype(np.float32)
    pts = _unproject_pinhole_points(z_fused, req.focal_px)
    return pts, _normals_from_points(pts)


def refine_tiled_with_difix(
    novel_rgb: NDArray[np.uint8],
    source_rgb: NDArray[np.uint8],
    difix: DifixRefinerLike,
    tile_cfg: tuple[int, float, int],
) -> NDArray[np.uint8]:
    """Refine a high-resolution novel view via feathered overlapping tiles.

    Args:
        novel_rgb: Rendered novel RGB uint8 image ``(H, W, 3)``.
        source_rgb: Reference source RGB uint8 image ``(H, W, 3)``.
        difix: Loaded ``DifixRefiner`` (or compatible test fake).
        tile_cfg: Tuple ``(tile_size, overlap, base_seed)``.

    Returns:
        Blended Difix-refined RGB uint8 image ``(H, W, 3)``.
    """
    tile_size, overlap, base_seed = tile_cfg
    height, width = novel_rgb.shape[:2]
    if max(height, width) <= tile_size:
        return difix.refine(novel_rgb, source_rgb, seed=base_seed)
    rgb_accum = np.zeros((height, width, 3), dtype=np.float64)
    w_accum = np.zeros((height, width), dtype=np.float64)
    windows = compute_tile_grid(height, width, tile_size, overlap)
    for idx, win in enumerate(windows):
        n_tile = novel_rgb[win.y0 : win.y1, win.x0 : win.x1]
        s_tile = source_rgb[win.y0 : win.y1, win.x0 : win.x1]
        fixed = difix.refine(n_tile, s_tile, seed=base_seed + idx)
        weights = tile_blend_weights(win, (height, width), overlap)
        rgb_accum[win.y0 : win.y1, win.x0 : win.x1] += weights[
            ..., None
        ] * fixed.astype(np.float64)
        w_accum[win.y0 : win.y1, win.x0 : win.x1] += weights
    blended = rgb_accum / np.maximum(w_accum[..., None], 1e-6)
    return np.asarray(np.clip(np.round(blended), 0.0, 255.0), dtype=np.uint8)


def select_border_tile_windows(
    ext_hw: tuple[int, int],
    pad: int,
    tile_size: int,
) -> list[TileWindow]:
    """Select ``tile_size`` crop windows covering the four padded borders.

    Args:
        ext_hw: Extended canvas ``(height, width)`` in pixels.
        pad: Symmetric border padding width in pixels.
        tile_size: Tile crop window edge in pixels.

    Returns:
        Deduplicated list of ``TileWindow`` crops touching the border strips.
    """
    ext_h, ext_w = ext_hw
    windows = compute_tile_grid(ext_h, ext_w, tile_size, 0.25)
    if pad <= 0 or len(windows) <= 1:
        return windows
    border_wins = [
        win
        for win in windows
        if (
            win.y0 < pad
            or win.x0 < pad
            or win.y1 > ext_h - pad
            or win.x1 > ext_w - pad
        )
    ]
    return border_wins or windows
