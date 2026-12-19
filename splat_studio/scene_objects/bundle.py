"""Versioned on-disk bundle writer for multi-object SAM 3D scenes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from splat_studio.gaussians import Gaussians3D
from splat_studio.scene_objects.segmenter import DetectedObject

BUNDLE_SCHEMA_VERSION = 1

_OVERLAY_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 89, 94),
    (25, 130, 196),
    (138, 201, 38),
    (255, 202, 58),
    (106, 76, 147),
    (0, 187, 249),
    (241, 91, 181),
    (255, 146, 76),
    (72, 202, 228),
    (168, 218, 220),
)


@dataclass(frozen=True)
class ObjectBundleEntry:
    """Manifest metadata for one segmented (and optionally 3D) object."""

    id: str
    label: str
    score: float
    mask_file: str
    splat_file: str | None
    median_depth_m: float
    bbox_xyxy: tuple[int, int, int, int]
    splat_count: int
    front_splat_count: int
    occluder_ids: tuple[str, ...]
    mesh_file: str | None = None
    mesh_face_count: int = 0
    texture_file: str | None = None
    texture_size: int = 0


@dataclass(frozen=True)
class SceneObjectsManifest:
    """Top-level ``manifest.json`` describing an exported objects bundle."""

    schema_version: int
    image_hw: tuple[int, int]
    focal_px: float
    moge_version: int
    objects: tuple[ObjectBundleEntry, ...]


def save_mask_png(mask_u8: npt.NDArray[np.uint8], out_path: Path) -> None:
    """Write a single-channel uint8 binary mask PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_u8, mode="L").save(out_path)


def save_preview_masks(
    rgb: npt.NDArray[np.uint8],
    objects: Sequence[DetectedObject],
    out_path: Path,
) -> None:
    """Render a color-coded numbered mask overlay PNG for visual review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = rgb.astype(np.float32).copy()
    for idx, obj in enumerate(objects):
        color = np.array(
            _OVERLAY_PALETTE[idx % len(_OVERLAY_PALETTE)], dtype=np.float32
        )
        sel = obj.mask >= 128
        canvas[sel] = canvas[sel] * 0.45 + color * 0.55
    bgr = cv2.cvtColor(
        np.clip(canvas, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR
    )
    for idx, obj in enumerate(objects):
        r, g, b = _OVERLAY_PALETTE[idx % len(_OVERLAY_PALETTE)]
        x0, y0, x1, y1 = obj.bbox_xyxy
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (b, g, r), 2)
        caption = f"{idx}:{obj.label} {obj.median_depth_m:.1f}m"
        text_y = max(18, y0 - 6)
        cv2.putText(
            bgr,
            caption,
            (x0, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr,
            caption,
            (x0, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (b, g, r),
            1,
            cv2.LINE_AA,
        )
    rgb_out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb_out, mode="RGB").save(out_path)


def save_object_splats(
    out_path: Path,
    front_cam: Gaussians3D,
    back_cam: Gaussians3D,
) -> tuple[int, int]:
    """Serialize metric OpenCV front/back Gaussians to a CPU ``.pt`` bundle.

    Args:
        out_path: Destination ``.pt`` file path.
        front_cam: Front-visible photo-retextured Gaussians.
        back_cam: Side/back volumetric SAM 3D Gaussians.

    Returns:
        Tuple ``(total_splats, front_splats)``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f_pos = front_cam.mean_vectors[0].detach().cpu().to(torch.float32)
    b_pos = back_cam.mean_vectors[0].detach().cpu().to(torch.float32)
    f_n = int(f_pos.shape[0])
    b_n = int(b_pos.shape[0])
    payload = {
        "means": torch.cat([f_pos, b_pos], dim=0).contiguous(),
        "quats_wxyz": torch.cat(
            [
                front_cam.quaternions[0].detach().cpu().to(torch.float32),
                back_cam.quaternions[0].detach().cpu().to(torch.float32),
            ],
            dim=0,
        ).contiguous(),
        "scales": torch.cat(
            [
                front_cam.singular_values[0].detach().cpu().to(torch.float32),
                back_cam.singular_values[0].detach().cpu().to(torch.float32),
            ],
            dim=0,
        ).contiguous(),
        "opacities": torch.cat(
            [
                front_cam.opacities.reshape(-1)
                .detach()
                .cpu()
                .to(torch.float32),
                back_cam.opacities.reshape(-1).detach().cpu().to(torch.float32),
            ],
            dim=0,
        ).contiguous(),
        "colors_linear": torch.cat(
            [
                front_cam.colors[0].detach().cpu().to(torch.float32),
                back_cam.colors[0].detach().cpu().to(torch.float32),
            ],
            dim=0,
        ).contiguous(),
        "front_mask": torch.cat(
            [
                torch.ones(f_n, dtype=torch.bool),
                torch.zeros(b_n, dtype=torch.bool),
            ],
            dim=0,
        ).contiguous(),
    }
    torch.save(payload, out_path)
    return f_n + b_n, f_n


def write_bundle_manifest(
    bundle_dir: Path, manifest: SceneObjectsManifest
) -> Path:
    """Write ``manifest.json`` atomically into ``bundle_dir``."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    target = bundle_dir / "manifest.json"
    tmp = bundle_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "ObjectBundleEntry",
    "SceneObjectsManifest",
    "save_mask_png",
    "save_object_splats",
    "save_preview_masks",
    "write_bundle_manifest",
]
