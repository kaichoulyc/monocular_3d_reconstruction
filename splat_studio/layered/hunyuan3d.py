"""Pure-PyTorch Hunyuan3D-2.1 (Shape) + Paint-v2-0 model facade."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.hunyuan3d_bust import (
    BustCropRegion,
    detect_bust_crop,
)
from splat_studio.layered.hunyuan3d_paint import (
    HunyuanPaintConfig,
    HunyuanPaintPaths,
    run_hunyuan3d_paint_batch,
)
from splat_studio.layered.hunyuan3d_raster import (
    CanonicalPaintMesh,
    PaintCamera,
    canonicalize_mesh_for_paint,
)
from splat_studio.layered.hunyuan3d_shape import (
    HunyuanShapeConfig,
    HunyuanShapeMesh,
    run_hunyuan3d_shape_batch,
)

HUNYUAN3D_SHAPE_REPO = "tencent/Hunyuan3D-2.1"
HUNYUAN3D_PAINT_REPO = "tencent/Hunyuan3D-2"

_SHAPE_FILES: tuple[str, ...] = (
    "hunyuan3d-dit-v2-1/config.yaml",
    "hunyuan3d-dit-v2-1/model.fp16.ckpt",
)
_PAINT_FILES: tuple[str, ...] = (
    "hunyuan3d-paint-v2-0/model_index.json",
    "hunyuan3d-paint-v2-0/scheduler/scheduler_config.json",
    "hunyuan3d-paint-v2-0/unet/config.json",
    "hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.safetensors",
    "hunyuan3d-paint-v2-0/vae/config.json",
    "hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",
)


@dataclass(frozen=True)
class Hunyuan3DCheckpoints:
    """Resolved local checkpoint paths for Hunyuan3D Shape and Paint."""

    root_dir: Path
    shape_ckpt: Path
    paint: HunyuanPaintPaths


@dataclass(frozen=True)
class Hunyuan3DPrediction:
    """Sculpted 3D mesh plus 6 canonical multi-view RGB paint predictions."""

    shape_mesh: HunyuanShapeMesh
    cano_mesh: CanonicalPaintMesh
    paint_views: tuple[npt.NDArray[np.uint8], ...]
    paint_cameras: tuple[PaintCamera, ...]
    bust_shape: HunyuanShapeMesh | None = None
    bust_cano: CanonicalPaintMesh | None = None
    bust_paint_views: tuple[npt.NDArray[np.uint8], ...] | None = None
    bust_paint_cameras: tuple[PaintCamera, ...] | None = None
    bust_region: BustCropRegion | None = None


def _default_hunyuan3d_dir() -> Path:
    env_dir = os.environ.get("SPLAT_HUNYUAN3D_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "splat-studio" / "hunyuan3d"
    return Path.home() / ".cache" / "splat-studio" / "hunyuan3d"


def _build_paths(root: Path) -> Hunyuan3DCheckpoints:
    p_dir = root / "hunyuan3d-paint-v2-0"
    return Hunyuan3DCheckpoints(
        root_dir=root,
        shape_ckpt=root / "hunyuan3d-dit-v2-1" / "model.fp16.ckpt",
        paint=HunyuanPaintPaths(
            unet_config=p_dir / "unet" / "config.json",
            unet_weights=p_dir / "unet" / "diffusion_pytorch_model.safetensors",
            vae_config=p_dir / "vae" / "config.json",
            vae_weights=p_dir / "vae" / "diffusion_pytorch_model.safetensors",
            scheduler_config=p_dir / "scheduler" / "scheduler_config.json",
        ),
    )


def _all_present(ckpts: Hunyuan3DCheckpoints) -> bool:
    required = (
        ckpts.shape_ckpt,
        ckpts.paint.unet_config,
        ckpts.paint.unet_weights,
        ckpts.paint.vae_config,
        ckpts.paint.vae_weights,
        ckpts.paint.scheduler_config,
    )
    return all(p.is_file() and p.stat().st_size > 0 for p in required)


def resolve_hunyuan3d_checkpoints(
    allow_download: bool = True,
) -> Hunyuan3DCheckpoints:
    """Locate or selectively download Hunyuan3D-2.1 Shape + Paint-v2-0."""
    root = _default_hunyuan3d_dir()
    ckpts = _build_paths(root)
    if _all_present(ckpts):
        return ckpts
    if not allow_download:
        raise FileNotFoundError(
            f"Hunyuan3D weights not found under {root}. "
            "Set SPLAT_HUNYUAN3D_DIR or allow download."
        )
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    for rel in _SHAPE_FILES:
        if not (root / rel).is_file():
            hf_hub_download(HUNYUAN3D_SHAPE_REPO, rel, local_dir=str(root))
    for rel in _PAINT_FILES:
        if not (root / rel).is_file():
            hf_hub_download(HUNYUAN3D_PAINT_REPO, rel, local_dir=str(root))
    return ckpts


def hunyuan3d_status() -> tuple[bool, str]:
    """Non-blocking availability probe for ``GET /api/status``."""
    if not torch.cuda.is_available():
        return False, "Hunyuan3D (Sculpted) requires a CUDA GPU."
    ckpts = _build_paths(_default_hunyuan3d_dir())
    if _all_present(ckpts):
        return True, f"Hunyuan3D weights ready ({ckpts.root_dir.name})."
    env_dir = os.environ.get("SPLAT_HUNYUAN3D_DIR", "").strip()
    if env_dir:
        return False, f"SPLAT_HUNYUAN3D_DIR missing required files: {env_dir}"
    return (
        True,
        "Hunyuan3D-2.1 Shape + Paint-v2-0 downloadable on demand (~11.3 GB).",
    )


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Hunyuan3DModel:
    """Sequential Hunyuan3D-2.1 Shape + Paint-v2-0 inference orchestrator."""

    def __init__(
        self,
        shape_config: HunyuanShapeConfig | None = None,
        paint_config: HunyuanPaintConfig | None = None,
    ) -> None:
        self._shape_config = shape_config
        self._paint_config = paint_config or HunyuanPaintConfig()

    def unload(self) -> None:
        """Clear any residual CUDA allocations."""
        _clear_cuda()

    def _predict_single(
        self,
        ckpts: Hunyuan3DCheckpoints,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> Hunyuan3DPrediction:
        single_cfg = self._shape_config or HunyuanShapeConfig(
            octree_resolution=320, num_inference_steps=40
        )
        shape_mesh = run_hunyuan3d_shape_batch(
            ckpts.shape_ckpt, [(rgb, mask)], device, single_cfg
        )[0]
        _clear_cuda()
        cano_mesh = canonicalize_mesh_for_paint(shape_mesh)
        paint_res = run_hunyuan3d_paint_batch(
            [(cano_mesh, (rgb, mask))],
            ckpts.paint,
            device,
            self._paint_config,
        )[0]
        _clear_cuda()
        return Hunyuan3DPrediction(
            shape_mesh=shape_mesh,
            cano_mesh=cano_mesh,
            paint_views=paint_res.views_rgb,
            paint_cameras=paint_res.cameras,
        )

    def _predict_with_bust(
        self,
        ckpts: Hunyuan3DCheckpoints,
        full_pair: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
        bust: BustCropRegion,
        device: torch.device,
    ) -> Hunyuan3DPrediction:
        dual_cfg = self._shape_config or HunyuanShapeConfig()
        full_shape, bust_shape = run_hunyuan3d_shape_batch(
            ckpts.shape_ckpt,
            [full_pair, (bust.crop_rgb, bust.crop_mask)],
            device,
            dual_cfg,
        )
        _clear_cuda()
        full_cano = canonicalize_mesh_for_paint(full_shape)
        bust_cano = canonicalize_mesh_for_paint(bust_shape)
        full_paint, bust_paint = run_hunyuan3d_paint_batch(
            [
                (full_cano, full_pair),
                (bust_cano, (bust.crop_rgb, bust.crop_mask)),
            ],
            ckpts.paint,
            device,
            self._paint_config,
        )
        _clear_cuda()
        return Hunyuan3DPrediction(
            shape_mesh=full_shape,
            cano_mesh=full_cano,
            paint_views=full_paint.views_rgb,
            paint_cameras=full_paint.cameras,
            bust_shape=bust_shape,
            bust_cano=bust_cano,
            bust_paint_views=bust_paint.views_rgb,
            bust_paint_cameras=bust_paint.cameras,
            bust_region=bust,
        )

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> Hunyuan3DPrediction:
        """Reconstruct a sculpted mesh and painted views (dual-pass bust)."""
        del focal_px
        ckpts = resolve_hunyuan3d_checkpoints(allow_download=True)
        bust = detect_bust_crop(rgb, mask)
        if bust is None:
            return self._predict_single(ckpts, rgb, mask, device)
        return self._predict_with_bust(ckpts, (rgb, mask), bust, device)
