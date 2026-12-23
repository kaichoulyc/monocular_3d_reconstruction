"""Helpers to ensure every Full Scene has a lightweight ``hybrid/scene.json``."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

from splat_studio.autosave import read_autosave_metadata
from splat_studio.model import read_image


@dataclass(frozen=True)
class EnsureManifestRequest:
    """Inputs for creating or verifying a minimal ``hybrid/scene.json``."""

    hybrid_dir: Path
    source_path: Path | None
    scene_ply: Path
    focal_px: float | None = None
    image_hw: tuple[int, int] | None = None
    pivot_depth_m: float = 20.0


def _infer_camera_meta(
    req: EnsureManifestRequest,
) -> tuple[float, tuple[int, int]]:
    if req.focal_px is not None and req.image_hw is not None:
        return float(req.focal_px), req.image_hw
    if req.source_path is not None and req.source_path.is_file():
        rgb, focal = read_image(req.source_path)
        return float(focal), (int(rgb.shape[0]), int(rgb.shape[1]))
    return 1000.0, (1024, 1024)


def ensure_hybrid_manifest(req: EnsureManifestRequest) -> Path:
    """Ensure ``hybrid/scene.json`` exists, creating a minimal one if absent."""
    req.hybrid_dir.mkdir(parents=True, exist_ok=True)
    scene_json = req.hybrid_dir / "scene.json"
    if scene_json.is_file():
        return scene_json
    street_ply = req.hybrid_dir / "street_3dgs.ply"
    if not street_ply.is_file() and req.scene_ply.is_file():
        try:
            street_ply.hardlink_to(req.scene_ply)
        except OSError:
            shutil.copy2(req.scene_ply, street_ply)
    focal_px, (height, width) = _infer_camera_meta(req)
    fov_y = 2.0 * math.degrees(math.atan(height / (2.0 * max(focal_px, 1e-3))))
    manifest: dict[str, object] = {
        "schema_version": 1,
        "camera": {
            "fov_y_deg": round(fov_y, 3),
            "focal_px": round(focal_px, 3),
            "image_hw": [height, width],
            "pivot_depth_m": round(float(req.pivot_depth_m), 4),
        },
        "street_ply": "street_3dgs.ply",
        "fused_ply": None,
        "street_splats": None,
        "objects": [],
    }
    tmp = req.hybrid_dir / "scene.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(scene_json)
    return scene_json


def read_camera_meta_from_scene(
    hybrid_dir: Path, autosave_dir: Path | None = None
) -> tuple[float | None, tuple[int, int] | None, float]:
    """Read ``(focal_px, (H, W), pivot_depth_m)`` from ``scene.json``/meta."""
    scene_json = hybrid_dir / "scene.json"
    if scene_json.is_file():
        try:
            with scene_json.open("r", encoding="utf-8") as handle:
                raw: object = json.load(handle)
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict) and isinstance(raw.get("camera"), dict):
            cam = raw["camera"]
            focal = cam.get("focal_px")
            hw = cam.get("image_hw")
            pivot = cam.get("pivot_depth_m", 20.0)
            parsed_hw = (
                (int(hw[0]), int(hw[1]))
                if isinstance(hw, list) and len(hw) == 2
                else None
            )
            parsed_f = float(focal) if isinstance(focal, (int, float)) else None
            return parsed_f, parsed_hw, float(pivot)
    if autosave_dir is not None:
        meta = read_autosave_metadata(autosave_dir / "metadata.json")
        scene = meta.get("scene")
        if isinstance(scene, dict):
            focal = scene.get("focal")
            h, w = scene.get("height"), scene.get("width")
            d = scene.get("depth", 20.0)
            hw_t = (
                (int(h), int(w))
                if isinstance(h, (int, float)) and isinstance(w, (int, float))
                else None
            )
            f_t = float(focal) if isinstance(focal, (int, float)) else None
            d_t = float(d) if isinstance(d, (int, float)) else 20.0
            return f_t, hw_t, d_t
    return None, None, 20.0
