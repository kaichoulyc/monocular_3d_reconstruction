"""Objects-bundle loader, color/depth conversion, and extractor runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from gs_refine.config import GaussianParams, RefineConfig
from gs_refine.init import rgb_to_sh0

BUNDLE_SCHEMA_VERSION = 1
_MIN_DEPTH = 1e-4
_MIN_DEPTH_SCALE = 0.5
_MAX_DEPTH_SCALE = 2.0
_MIN_OPACITY_EPS = 1e-5
_MIN_SCALE = 1e-6


@dataclass(frozen=True)
class LoadedObjectsBundle:
    """Loaded SAM 3D object Gaussians split into front and protected back."""

    union_mask_inner: NDArray[np.uint8]
    front_params: GaussianParams
    back_params: GaussianParams
    object_count: int


@dataclass(frozen=True)
class _BundleLoadCtx:
    """Shared target grid, MoGe-2 depth ref, and tensor settings."""

    objects_dir: Path
    target_hw: tuple[int, int]
    moge2_depth_ref: NDArray[np.float32] | None
    k_rest: int
    device: torch.device


def linear_to_srgb(linear_rgb: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB values in ``[0, 1]`` to IEC 61966-2-1 sRGB."""
    clamped = linear_rgb.clamp(0.0, 1.0)
    low = clamped * 12.92
    high = 1.055 * torch.pow(clamped.clamp(min=1e-8), 1.0 / 2.4) - 0.055
    return torch.where(clamped <= 0.0031308, low, high).clamp(0.0, 1.0)


def _empty_params(k_rest: int, device: torch.device) -> GaussianParams:
    return GaussianParams(
        means=torch.zeros((0, 3), dtype=torch.float32, device=device),
        quats=torch.zeros((0, 4), dtype=torch.float32, device=device),
        log_scales=torch.zeros((0, 3), dtype=torch.float32, device=device),
        opacity_logits=torch.zeros((0,), dtype=torch.float32, device=device),
        sh0=torch.zeros((0, 1, 3), dtype=torch.float32, device=device),
        sh_n=torch.zeros((0, k_rest, 3), dtype=torch.float32, device=device),
    )


def _cat_params(
    items: list[GaussianParams], ctx: _BundleLoadCtx
) -> GaussianParams:
    if not items:
        return _empty_params(ctx.k_rest, ctx.device)
    if len(items) == 1:
        return items[0]
    return GaussianParams(
        means=torch.cat([p.means for p in items], dim=0),
        quats=torch.cat([p.quats for p in items], dim=0),
        log_scales=torch.cat([p.log_scales for p in items], dim=0),
        opacity_logits=torch.cat([p.opacity_logits for p in items], dim=0),
        sh0=torch.cat([p.sh0 for p in items], dim=0),
        sh_n=torch.cat([p.sh_n for p in items], dim=0),
    )


def _read_manifest(objects_dir: Path) -> dict[str, Any]:
    # JSON manifest contains nested heterogeneous lists/dicts.
    manifest_path = objects_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Objects bundle manifest not found: {manifest_path}"
        )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest JSON in {manifest_path}")
    version = int(data.get("schema_version", -1))
    if version != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported objects bundle schema_version={version} "
            f"(expected {BUNDLE_SCHEMA_VERSION})."
        )
    return cast(dict[str, Any], data)


def _load_single_mask(
    mask_path: Path, target_hw: tuple[int, int]
) -> NDArray[np.uint8]:
    height, width = target_hw
    with Image.open(mask_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    if gray.shape[:2] != (height, width):
        gray = np.asarray(
            cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    return np.asarray((gray >= 128).astype(np.uint8) * 255, dtype=np.uint8)


def load_objects_masks(
    objects_dir: Path, target_hw: tuple[int, int]
) -> NDArray[np.uint8]:
    """Load and union all object masks resized to ``target_hw``."""
    manifest = _read_manifest(objects_dir)
    height, width = target_hw
    union = np.zeros((height, width), dtype=np.uint8)
    for entry in manifest.get("objects", []):
        mask_rel = entry.get("mask_file")
        if not mask_rel:
            continue
        mask_u8 = _load_single_mask(objects_dir / str(mask_rel), target_hw)
        union = np.maximum(union, mask_u8)
    return union


def _compute_depth_scale(
    mask_u8: NDArray[np.uint8],
    entry_depth: float,
    moge2_depth_ref: NDArray[np.float32] | None,
) -> float:
    if moge2_depth_ref is None or entry_depth <= _MIN_DEPTH:
        return 1.0
    valid = (
        (mask_u8 >= 128)
        & np.isfinite(moge2_depth_ref)
        & (moge2_depth_ref > _MIN_DEPTH)
    )
    if int(np.count_nonzero(valid)) < 16:
        return 1.0
    z_moge2 = float(np.median(moge2_depth_ref[valid]))
    ratio = z_moge2 / entry_depth
    return float(np.clip(ratio, _MIN_DEPTH_SCALE, _MAX_DEPTH_SCALE))


def _slice_params(params: GaussianParams, mask: torch.Tensor) -> GaussianParams:
    return GaussianParams(
        means=params.means[mask],
        quats=params.quats[mask],
        log_scales=params.log_scales[mask],
        opacity_logits=params.opacity_logits[mask],
        sh0=params.sh0[mask],
        sh_n=params.sh_n[mask],
    )


def _convert_object_payload(
    payload: dict[str, torch.Tensor],
    depth_scale: float,
    ctx: _BundleLoadCtx,
) -> tuple[GaussianParams, GaussianParams]:
    means = payload["means"].to(ctx.device, torch.float32) * depth_scale
    quats = payload["quats_wxyz"].to(ctx.device, torch.float32)
    q_norms = torch.linalg.norm(quats, dim=-1, keepdim=True).clamp(min=1e-8)
    quats = quats / q_norms
    scales = (
        payload["scales"].to(ctx.device, torch.float32) * depth_scale
    ).clamp(min=_MIN_SCALE)
    log_scales = torch.log(scales)
    opac = (
        payload["opacities"]
        .to(ctx.device, torch.float32)
        .reshape(-1)
        .clamp(_MIN_OPACITY_EPS, 1.0 - _MIN_OPACITY_EPS)
    )
    opacity_logits = torch.logit(opac)
    colors_lin = payload["colors_linear"].to(ctx.device, torch.float32)
    sh0 = rgb_to_sh0(linear_to_srgb(colors_lin)).unsqueeze(1)
    n_pts = int(means.shape[0])
    sh_n = torch.zeros(
        (n_pts, ctx.k_rest, 3), dtype=torch.float32, device=ctx.device
    )
    full = GaussianParams(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacity_logits=opacity_logits,
        sh0=sh0,
        sh_n=sh_n,
    )
    front_mask = payload["front_mask"].to(ctx.device, torch.bool).reshape(-1)
    return _slice_params(full, front_mask), _slice_params(full, ~front_mask)


def load_objects_gaussians(
    objects_dir: Path,
    moge2_depth_ref: NDArray[np.float32] | None,
    target_hw: tuple[int, int],
    config: RefineConfig,
    device: torch.device,
) -> LoadedObjectsBundle:
    """Load, depth-reanchor, and split SAM 3D objects into front/back."""
    manifest = _read_manifest(objects_dir)
    k_rest = (config.sh_degree + 1) ** 2 - 1
    ctx = _BundleLoadCtx(
        objects_dir=objects_dir,
        target_hw=target_hw,
        moge2_depth_ref=moge2_depth_ref,
        k_rest=k_rest,
        device=device,
    )
    union = np.zeros(target_hw, dtype=np.uint8)
    fronts: list[GaussianParams] = []
    backs: list[GaussianParams] = []
    count = 0
    for entry in manifest.get("objects", []):
        mask_rel = entry.get("mask_file")
        splat_rel = entry.get("splat_file")
        if not mask_rel or not splat_rel:
            continue
        mask_u8 = _load_single_mask(objects_dir / str(mask_rel), target_hw)
        union = np.maximum(union, mask_u8)
        payload = cast(
            dict[str, torch.Tensor],
            torch.load(
                objects_dir / str(splat_rel),
                map_location="cpu",
                weights_only=True,
            ),
        )
        d_scale = _compute_depth_scale(
            mask_u8, float(entry.get("median_depth_m", 0.0)), moge2_depth_ref
        )
        front_p, back_p = _convert_object_payload(payload, d_scale, ctx)
        fronts.append(front_p)
        backs.append(back_p)
        count += 1
    return LoadedObjectsBundle(
        union_mask_inner=union,
        front_params=_cat_params(fronts, ctx),
        back_params=_cat_params(backs, ctx),
        object_count=count,
    )


def _resolve_root_python_cmd(repo_root: Path) -> list[str]:
    win_py = repo_root / ".venv" / "Scripts" / "python.exe"
    if win_py.is_file():
        return [str(win_py)]
    posix_py = repo_root / ".venv" / "bin" / "python"
    if posix_py.is_file():
        return [str(posix_py)]
    uv_bin = shutil.which("uv") or "uv"
    return [uv_bin, "run", "--project", str(repo_root), "--no-sync", "python"]


def _build_extractor_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    return env


def run_auto_objects_extractor(
    input_path: Path,
    out_bundle_dir: Path,
    config: RefineConfig,
) -> Path:
    """Spawn ``splat_studio.scene_objects`` in the root Python environment.

    Args:
        input_path: Source photograph path.
        out_bundle_dir: Output directory for the generated objects bundle.
        config: ``RefineConfig`` supplying object classes, cap, seed, focal.

    Returns:
        Path to the populated ``out_bundle_dir``.

    Raises:
        RuntimeError: If the extractor subprocess exits non-zero.
    """
    repo_root = Path(__file__).resolve().parents[3]
    cmd = _resolve_root_python_cmd(repo_root) + [
        "-m",
        "splat_studio.scene_objects",
        str(input_path),
        "-o",
        str(out_bundle_dir),
        "--max-objects",
        str(config.max_objects),
        "--classes",
        config.object_classes,
        "--seed",
        str(config.seed),
        "--moge-version",
        str(config.moge_version),
    ]
    if config.tiled:
        cmd.extend(
            [
                "--tiled",
                "--tile-size",
                str(config.tile_size),
                "--tile-overlap",
                str(config.tile_overlap),
                "--max-edge",
                str(config.max_edge),
            ]
        )
    if config.focal_mm is not None:
        cmd.extend(["--focal-mm", str(config.focal_mm)])
    completed = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=_build_extractor_env(),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Auto-objects extractor failed (exit {completed.returncode})."
        )
    return out_bundle_dir


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "LoadedObjectsBundle",
    "linear_to_srgb",
    "load_objects_gaussians",
    "load_objects_masks",
    "run_auto_objects_extractor",
]
