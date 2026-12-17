"""Orbit camera trajectory generation in metric OpenCV camera space."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gs_refine.config import CameraPose

_MIN_PIVOT_DEPTH = 0.1
_DEFAULT_PIVOT_DEPTH = 1.0
_MAX_TILT_DEG = 80.0
_PITCH_RATIO = 0.6
_DOLLY_AMPLITUDE = 0.04
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass(frozen=True)
class _OrbitSpec:
    safe_pivot: float
    safe_angle_deg: float
    num_views: int
    round_idx: int
    phase: float


def compute_pivot_depth(
    points_3d: NDArray[np.float32],
    valid_mask: NDArray[np.bool_],
) -> float:
    """Estimate scene orbit pivot depth from the central 50% crop.

    Args:
        points_3d: Metric OpenCV 3D points of shape ``(H, W, 3)``.
        valid_mask: Boolean mask of valid points of shape ``(H, W)``.

    Returns:
        Median positive finite Z depth in the central 50% crop (falling back
        to all valid pixels, then ``1.0`` if none exist), clamped ``>= 0.1``.

    Raises:
        ValueError: If ``points_3d`` is not ``(H, W, 3)`` or ``valid_mask``
            shape does not match ``(H, W)``.
    """
    if points_3d.ndim != 3 or points_3d.shape[2] != 3:
        raise ValueError("points_3d must have shape (H, W, 3).")
    if valid_mask.shape != points_3d.shape[:2]:
        raise ValueError("valid_mask shape must match points_3d[:2].")

    z_map = points_3d[..., 2]
    finite_pos = valid_mask & np.isfinite(z_map) & (z_map > 0.0)
    height, width = z_map.shape
    y0, y1 = height // 4, max(height // 4 + 1, (3 * height) // 4)
    x0, x1 = width // 4, max(width // 4 + 1, (3 * width) // 4)
    center_mask = finite_pos[y0:y1, x0:x1]

    if np.any(center_mask):
        depth = float(np.median(z_map[y0:y1, x0:x1][center_mask]))
    elif np.any(finite_pos):
        depth = float(np.median(z_map[finite_pos]))
    else:
        depth = _DEFAULT_PIVOT_DEPTH
    return max(_MIN_PIVOT_DEPTH, depth)


def _validate_orbit_inputs(
    pivot_depth: float,
    angle_deg: float,
    num_views: int,
    round_idx: int,
) -> tuple[float, float]:
    if not math.isfinite(pivot_depth):
        raise ValueError("pivot_depth must be finite.")
    if not math.isfinite(angle_deg) or angle_deg < 0.0:
        raise ValueError("angle_deg must be finite and non-negative.")
    if num_views < 1:
        raise ValueError("num_views must be at least 1.")
    if round_idx < 0:
        raise ValueError("round_idx must be non-negative.")
    safe_pivot = max(_MIN_PIVOT_DEPTH, float(pivot_depth))
    safe_angle = min(float(angle_deg), _MAX_TILT_DEG)
    return safe_pivot, safe_angle


def _look_at_opencv(
    cam_pos: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.float32]:
    forward = target - cam_pos
    dist = float(np.linalg.norm(forward))
    if dist < 1e-6:
        raise ValueError("Camera position coincides with orbit pivot.")
    forward = forward / dist

    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        fallback_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        right = np.cross(forward, fallback_up)
    right = right / float(np.linalg.norm(right))

    down = np.cross(forward, right)
    down = down / float(np.linalg.norm(down))

    rot = np.stack([right, down, forward], axis=0)
    trans = -rot @ cam_pos
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = rot.astype(np.float32)
    w2c[:3, 3] = trans.astype(np.float32)
    return w2c


def _build_single_pose(index: int, spec: _OrbitSpec) -> CameraPose:
    theta = spec.phase + (2.0 * math.pi * index) / spec.num_views
    yaw = math.radians(spec.safe_angle_deg) * math.cos(theta)
    pitch = math.radians(_PITCH_RATIO * spec.safe_angle_deg) * math.sin(theta)
    radius = spec.safe_pivot * (1.0 + _DOLLY_AMPLITUDE * math.sin(2.0 * theta))

    offset = np.array(
        [
            radius * math.sin(yaw) * math.cos(pitch),
            radius * math.sin(pitch),
            -radius * math.cos(yaw) * math.cos(pitch),
        ],
        dtype=np.float64,
    )
    target = np.array([0.0, 0.0, spec.safe_pivot], dtype=np.float64)
    w2c = _look_at_opencv(target + offset, target)
    cos_tilt = float(np.clip(float(w2c[2, 2]), -1.0, 1.0))
    tilt_deg = float(math.degrees(math.acos(cos_tilt)))
    return CameraPose(
        world_to_cam=w2c,
        angle_deg=tilt_deg,
        name=f"round{spec.round_idx}_view{index:02d}",
    )


def generate_orbit_poses(
    pivot_depth: float,
    angle_deg: float,
    num_views: int,
    round_idx: int,
) -> list[CameraPose]:
    """Generate right-handed OpenCV orbit camera poses around the pivot.

    Distributes ``num_views`` azimuths on an elliptical yaw/pitch ring with a
    golden-angle phase offset per ``round_idx``, targeting ``(0, 0, Z_pivot)``.

    Args:
        pivot_depth: Target pivot Z depth in meters (clamped ``>= 0.1``).
        angle_deg: Maximum yaw tilt in degrees (clamped ``<= 80.0``).
        num_views: Number of camera poses to generate (``>= 1``).
        round_idx: Progressive refinement round index (``>= 0``).

    Returns:
        List of ``CameraPose`` objects with right-handed ``4x4`` extrinsics.

    Raises:
        ValueError: If inputs are non-finite or outside valid bounds.
    """
    safe_pivot, safe_angle = _validate_orbit_inputs(
        pivot_depth, angle_deg, num_views, round_idx
    )
    phase = max(0, round_idx - 1) * _GOLDEN_ANGLE
    spec = _OrbitSpec(
        safe_pivot=safe_pivot,
        safe_angle_deg=safe_angle,
        num_views=num_views,
        round_idx=round_idx,
        phase=phase,
    )
    return [_build_single_pose(idx, spec) for idx in range(num_views)]
