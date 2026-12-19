"""Tiling utilities for high-res gsplat optimization & parallax Difix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray

__all__ = [
    "ParallaxContext",
    "TileWindow",
    "compute_tile_grid",
    "match_source_tile_window",
    "refine_tiled_with_difix",
    "select_border_tile_windows",
    "tile_blend_weights",
    "tile_intrinsics",
]

_MIN_DEPTH = 1e-4
_MIN_BLEND_WEIGHT = 0.02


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
class ParallaxContext:
    """Novel-view depth and pose context for source-tile parallax matching."""

    depth_hw: NDArray[np.float32]
    world_to_cam: NDArray[np.float32]
    focal_px: float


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


def match_source_tile_window(
    win: TileWindow,
    ctx: ParallaxContext,
    full_hw: tuple[int, int],
) -> TileWindow:
    """Reproject a novel-view tile center back to source-frame coordinates.

    Args:
        win: Novel-view tile window.
        ctx: Rendered novel depth, ``world_to_cam`` matrix, and ``focal_px``.
        full_hw: Full frame ``(height, width)`` in pixels.

    Returns:
        Source ``TileWindow`` with identical size centered on the matched
        region and clamped inside ``full_hw``.
    """
    full_h, full_w = full_hw
    depth_crop = ctx.depth_hw[win.y0 : win.y1, win.x0 : win.x1]
    valid = np.isfinite(depth_crop) & (depth_crop > _MIN_DEPTH)
    if not np.any(valid):
        return win
    z_med = float(np.median(depth_crop[valid]))
    focal = max(float(ctx.focal_px), 1e-3)
    uc = 0.5 * (win.x0 + win.x1)
    vc = 0.5 * (win.y0 + win.y1)
    p_cam = np.array(
        [
            (uc - full_w * 0.5) * z_med / focal,
            (vc - full_h * 0.5) * z_med / focal,
            z_med,
            1.0,
        ],
        dtype=np.float64,
    )
    try:
        c2w = np.linalg.inv(np.asarray(ctx.world_to_cam, dtype=np.float64))
    except np.linalg.LinAlgError:
        return win
    p_world = c2w @ p_cam
    if not np.all(np.isfinite(p_world)) or p_world[2] <= _MIN_DEPTH:
        return win
    u_src = focal * (p_world[0] / p_world[2]) + full_w * 0.5
    v_src = focal * (p_world[1] / p_world[2]) + full_h * 0.5
    x0 = int(round(u_src - win.width * 0.5))
    y0 = int(round(v_src - win.height * 0.5))
    x0 = max(0, min(full_w - win.width, x0))
    y0 = max(0, min(full_h - win.height, y0))
    return TileWindow(y0, x0, y0 + win.height, x0 + win.width, win.row, win.col)


def refine_tiled_with_difix(
    novel_rgb: NDArray[np.uint8],
    source_rgb: NDArray[np.uint8],
    difix: DifixRefinerLike,
    tile_cfg: tuple[int, float, int],
    parallax: ParallaxContext | None = None,
) -> NDArray[np.uint8]:
    """Refine a high-resolution novel view via feathered overlapping tiles.

    Args:
        novel_rgb: Rendered novel RGB uint8 image ``(H, W, 3)``.
        source_rgb: Reference source RGB uint8 image ``(H, W, 3)``.
        difix: Loaded ``DifixRefiner`` (or compatible test fake).
        tile_cfg: Tuple ``(tile_size, overlap, base_seed)``.
        parallax: Optional novel-view depth/pose context to shift each source
            reference crop to match the novel tile's projected viewpoint.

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
        src_win = (
            match_source_tile_window(win, parallax, (height, width))
            if parallax is not None
            else win
        )
        n_tile = novel_rgb[win.y0 : win.y1, win.x0 : win.x1]
        s_tile = source_rgb[src_win.y0 : src_win.y1, src_win.x0 : src_win.x1]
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
