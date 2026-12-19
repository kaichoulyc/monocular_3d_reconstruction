"""Pure-PyTorch SAM 3D Objects checkpoint resolver and 3DGS runner."""

from __future__ import annotations

import gc
import itertools
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import yaml  # type: ignore[import-untyped]
from huggingface_hub import get_token, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from torch import nn

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d_mesh import (
    Mesh3D,
    SLatMeshDecoder,
    build_slat_mesh_decoder_from_config,
)
from splat_studio.layered.sam3d_models import (
    MOTSparseStructureFlow,
    SLatFlowModel,
    SLatGaussianDecoder,
    SparseStructureDecoder,
    build_slat_decoder_from_config,
    build_slat_stage_from_config,
    build_ss_decoder_from_config,
    build_ss_stage_from_config,
    decode_scale_shift_invariant_pose,
    normalize_pointmap_object_centric,
)
from splat_studio.layered.sam3d_sparse import SparseTensor

SAM3D_REPO_ID = "facebook/sam-3d-objects"
_CHECKPOINT_FILES = (
    "checkpoints/pipeline.yaml",
    "checkpoints/ss_generator.ckpt",
    "checkpoints/ss_decoder.ckpt",
    "checkpoints/slat_generator.ckpt",
    "checkpoints/slat_decoder_gs.ckpt",
)
_AUTH_HINT = (
    "Missing Hugging Face access for facebook/sam-3d-objects. "
    "Set HF_TOKEN, run `hf auth login`, or set SPLAT_SAM3D_DIR."
)
_DEFAULT_SLAT_MEAN = (
    0.12211431,
    0.37204156,
    -1.26521907,
    -2.05276058,
    -3.10432536,
    -0.11294304,
    -0.85146744,
    0.45506954,
)
_DEFAULT_SLAT_STD = (
    2.37326008,
    2.13174402,
    2.2413953,
    2.30589401,
    2.1191894,
    1.8969511,
    2.41684989,
    2.08374642,
)


class Sam3DAuthError(ValueError):
    """Raised when gated SAM 3D checkpoints or local files are unavailable."""


@dataclass(frozen=True)
class Sam3DCheckpoints:
    """Resolved local paths for the 4 3DGS (+ optional mesh) SAM 3D ckpts."""

    pipeline_yaml: Path
    ss_generator_yaml: Path
    ss_generator_ckpt: Path
    ss_decoder_yaml: Path
    ss_decoder_ckpt: Path
    slat_generator_yaml: Path
    slat_generator_ckpt: Path
    slat_decoder_gs_yaml: Path
    slat_decoder_gs_ckpt: Path
    slat_decoder_mesh_yaml: Path | None = None
    slat_decoder_mesh_ckpt: Path | None = None


@dataclass(frozen=True)
class Sam3DObjectRequest:
    """Single masked object input for stage-batched SAM 3D 3DGS inference.

    Attributes:
        rgb: Full-frame ``(H, W, 3)`` uint8 RGB image.
        mask: Full-frame ``(H, W)`` uint8 object mask.
        pointmap: Metric OpenCV ``(H, W, 3)`` pointmap aligned to ``rgb``.
        focal_px: Camera focal length in pixels.
        object_id: Optional identifier for tracking/logging.
    """

    rgb: npt.NDArray[np.uint8]
    mask: npt.NDArray[np.uint8]
    pointmap: npt.NDArray[np.float32]
    focal_px: float
    object_id: str = ""


@dataclass(frozen=True)
class Sam3DPrediction:
    """Canonical local 3DGS (+ optional mesh) output and layout transform."""

    gaussians_local: Gaussians3D
    rotation: npt.NDArray[np.float32]
    translation: npt.NDArray[np.float32]
    scale: npt.NDArray[np.float32]
    mesh_local: Mesh3D | None = None


@dataclass(frozen=True)
class _Stage1Output:
    """CPU-cached Stage 1 voxel coords, metric layout pose, and grid size."""

    coords: torch.Tensor
    rotation: npt.NDArray[np.float32]
    translation: npt.NDArray[np.float32]
    scale: npt.NDArray[np.float32]
    spatial_res: int


@dataclass(frozen=True)
class _PipelineSettings:
    """Inference hyperparameters parsed from ``pipeline.yaml``."""

    downsample_ss_dist: int
    ss_steps: int
    ss_cfg_strength: float
    ss_rescale_t: float
    slat_steps: int
    slat_cfg_strength: float
    slat_rescale_t: float
    slat_mean: tuple[float, ...]
    slat_std: tuple[float, ...]


@dataclass(frozen=True)
class _PreprocessedInputs:
    """Cropped and full-frame conditioned tensors for Stages 1 and 2."""

    image: torch.Tensor
    rgb_image: torch.Tensor
    mask: torch.Tensor
    rgb_image_mask: torch.Tensor
    pointmap: torch.Tensor
    rgb_pointmap: torch.Tensor
    pointmap_scale: torch.Tensor
    pointmap_shift: torch.Tensor


@dataclass(frozen=True)
class _EulerConfig:
    """Euler ODE sampling schedule and CFG settings."""

    steps: int
    cfg_strength: float
    rescale_t: float
    cfg_interval: tuple[float, float] = (0.0, 500.0)
    cfg_modalities: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _StageContext:
    """Shared context passed across sequential execution stages."""

    ckpts: Sam3DCheckpoints
    settings: _PipelineSettings
    inputs: _PreprocessedInputs
    device: torch.device
    dtype: torch.dtype


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return cast(dict[str, Any], data)


def _find_local_pipeline(root: Path) -> Path | None:
    for candidate in (
        root / "pipeline.yaml",
        root / "checkpoints/pipeline.yaml",
    ):
        if candidate.is_file():
            return candidate
    return None


def _has_cached_sam3d() -> bool:
    for rel in _CHECKPOINT_FILES:
        if not isinstance(try_to_load_from_cache(SAM3D_REPO_ID, rel), str):
            return False
    return True


def sam3d_status() -> tuple[bool, str | None]:
    """Check whether SAM 3D weights or credentials are locally available."""
    env_dir = os.environ.get("SPLAT_SAM3D_DIR", "").strip()
    if env_dir and _find_local_pipeline(Path(env_dir)) is not None:
        return True, None
    if _has_cached_sam3d():
        return True, None
    has_env_token = bool(
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if has_env_token or bool(get_token()):
        return True, None
    return False, _AUTH_HINT


def _is_auth_failure(exc: BaseException) -> bool:
    if isinstance(
        exc, (GatedRepoError, RepositoryNotFoundError, PermissionError)
    ):
        return True
    msg = str(exc).lower()
    markers = ("401", "403", "gated", "unauthorized", "forbidden", "token")
    return any(tok in msg for tok in markers)


def _hf_fetch(rel_path: str) -> Path:
    try:
        resolved = hf_hub_download(SAM3D_REPO_ID, rel_path)
    except (
        GatedRepoError,
        RepositoryNotFoundError,
        HfHubHTTPError,
        PermissionError,
        OSError,
    ) as exc:
        if _is_auth_failure(exc):
            raise Sam3DAuthError(_AUTH_HINT) from exc
        raise
    return Path(resolved)


def _pick_gs_keys(pipe: dict[str, Any]) -> tuple[str, str]:
    if pipe.get("slat_decoder_gs_config_path"):
        return (
            str(pipe["slat_decoder_gs_config_path"]),
            str(pipe["slat_decoder_gs_ckpt_path"]),
        )
    return (
        str(pipe["slat_decoder_gs_4_config_path"]),
        str(pipe["slat_decoder_gs_4_ckpt_path"]),
    )


def _resolve_from_dir(
    root: Path, *, include_mesh: bool = False
) -> Sam3DCheckpoints:
    pipe_path = _find_local_pipeline(root)
    if pipe_path is None:
        raise Sam3DAuthError(f"pipeline.yaml not found in {root}. {_AUTH_HINT}")
    pipe = _read_yaml(pipe_path)
    gs_cfg, gs_ckpt = _pick_gs_keys(pipe)
    base = pipe_path.parent
    paths = {
        "ss_generator_yaml": base / str(pipe["ss_generator_config_path"]),
        "ss_generator_ckpt": base / str(pipe["ss_generator_ckpt_path"]),
        "ss_decoder_yaml": base / str(pipe["ss_decoder_config_path"]),
        "ss_decoder_ckpt": base / str(pipe["ss_decoder_ckpt_path"]),
        "slat_generator_yaml": base / str(pipe["slat_generator_config_path"]),
        "slat_generator_ckpt": base / str(pipe["slat_generator_ckpt_path"]),
        "slat_decoder_gs_yaml": base / gs_cfg,
        "slat_decoder_gs_ckpt": base / gs_ckpt,
    }
    if include_mesh and pipe.get("slat_decoder_mesh_config_path"):
        paths["slat_decoder_mesh_yaml"] = base / str(
            pipe["slat_decoder_mesh_config_path"]
        )
        paths["slat_decoder_mesh_ckpt"] = base / str(
            pipe["slat_decoder_mesh_ckpt_path"]
        )
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise Sam3DAuthError(f"Missing SAM 3D files: {', '.join(missing)}")
    return Sam3DCheckpoints(pipeline_yaml=pipe_path, **paths)


def _hf_rel(name: str) -> str:
    return name if name.startswith("checkpoints/") else f"checkpoints/{name}"


def resolve_sam3d_checkpoints(
    local_dir: Path | None = None,
    *,
    include_mesh: bool = False,
) -> Sam3DCheckpoints:
    """Resolve SAM 3D 3DGS (and optional mesh) config and checkpoint paths."""
    env_dir = os.environ.get("SPLAT_SAM3D_DIR", "").strip()
    target_dir = local_dir or (Path(env_dir) if env_dir else None)
    if target_dir is not None:
        return _resolve_from_dir(target_dir, include_mesh=include_mesh)
    pipe_path = _hf_fetch("checkpoints/pipeline.yaml")
    pipe = _read_yaml(pipe_path)
    gs_cfg, gs_ckpt = _pick_gs_keys(pipe)
    mesh_yaml: Path | None = None
    mesh_ckpt: Path | None = None
    if include_mesh and pipe.get("slat_decoder_mesh_config_path"):
        mesh_yaml = _hf_fetch(
            _hf_rel(str(pipe["slat_decoder_mesh_config_path"]))
        )
        mesh_ckpt = _hf_fetch(_hf_rel(str(pipe["slat_decoder_mesh_ckpt_path"])))
    return Sam3DCheckpoints(
        pipeline_yaml=pipe_path,
        ss_generator_yaml=_hf_fetch(
            _hf_rel(str(pipe["ss_generator_config_path"]))
        ),
        ss_generator_ckpt=_hf_fetch(
            _hf_rel(str(pipe["ss_generator_ckpt_path"]))
        ),
        ss_decoder_yaml=_hf_fetch(_hf_rel(str(pipe["ss_decoder_config_path"]))),
        ss_decoder_ckpt=_hf_fetch(_hf_rel(str(pipe["ss_decoder_ckpt_path"]))),
        slat_generator_yaml=_hf_fetch(
            _hf_rel(str(pipe["slat_generator_config_path"]))
        ),
        slat_generator_ckpt=_hf_fetch(
            _hf_rel(str(pipe["slat_generator_ckpt_path"]))
        ),
        slat_decoder_gs_yaml=_hf_fetch(_hf_rel(gs_cfg)),
        slat_decoder_gs_ckpt=_hf_fetch(_hf_rel(gs_ckpt)),
        slat_decoder_mesh_yaml=mesh_yaml,
        slat_decoder_mesh_ckpt=mesh_ckpt,
    )


def _parse_pipeline_settings(
    pipe: dict[str, Any],
    ss_steps: int | None,
    slat_steps: int | None,
) -> _PipelineSettings:
    mean = tuple(float(v) for v in pipe.get("slat_mean", _DEFAULT_SLAT_MEAN))
    std = tuple(float(v) for v in pipe.get("slat_std", _DEFAULT_SLAT_STD))
    return _PipelineSettings(
        downsample_ss_dist=int(pipe.get("downsample_ss_dist", 1)),
        ss_steps=ss_steps if ss_steps is not None else 25,
        ss_cfg_strength=float(pipe.get("ss_cfg_strength", 7.0)),
        ss_rescale_t=float(pipe.get("ss_rescale_t", 3.0)),
        slat_steps=slat_steps if slat_steps is not None else 25,
        slat_cfg_strength=float(pipe.get("slat_cfg_strength", 1.0)),
        slat_rescale_t=float(pipe.get("slat_rescale_t", 1.0)),
        slat_mean=mean,
        slat_std=std,
    )


def _pad_to_square_centered(
    tensor: torch.Tensor, fill_value: float = 0.0
) -> torch.Tensor:
    height, width = tensor.shape[-2:]
    if height == width:
        return tensor
    diff = abs(height - width)
    pad1 = diff // 2
    pad2 = diff - pad1
    padding = (pad1, pad2, 0, 0) if height > width else (0, 0, pad1, pad2)
    return F.pad(tensor, padding, mode="constant", value=fill_value)


def _crop_pad(
    tensor: torch.Tensor,
    top: int,
    left: int,
    size: int,
    *,
    fill_value: float = 0.0,
) -> torch.Tensor:
    _, height, width = tensor.shape
    y1, x1 = max(0, top), max(0, left)
    y2, x2 = min(height, top + size), min(width, left + size)
    sub = tensor[:, y1:y2, x1:x2]
    pad = (
        max(0, -left),
        max(0, left + size - width),
        max(0, -top),
        max(0, top + size - height),
    )
    return F.pad(sub, pad, mode="constant", value=fill_value)


def _crop_around_mask(
    rgb: torch.Tensor,
    mask: torch.Tensor,
    pointmap: torch.Tensor,
    box_factor: float = 1.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = torch.nonzero(mask[0] > 0.5)
    if nz.numel() == 0:
        raise ValueError("Subject mask contains no foreground pixels.")
    y0, x0 = nz.min(dim=0).values.tolist()
    y1, x1 = nz.max(dim=0).values.tolist()
    size = max(2, int(max(x1 - x0, y1 - y0, 2) * box_factor))
    left = int((x0 + x1) / 2.0 - size // 2)
    top = int((y0 + y1) / 2.0 - size // 2)
    return (
        _crop_pad(rgb, top, left, size, fill_value=0.0),
        _crop_pad(mask, top, left, size, fill_value=0.0),
        _crop_pad(pointmap, top, left, size, fill_value=float("nan")),
    )


def _resize_bilinear(tensor: torch.Tensor, size: int) -> torch.Tensor:
    out = F.interpolate(
        tensor.unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )
    return cast(torch.Tensor, out.squeeze(0))


def _resize_nearest(tensor: torch.Tensor, size: int) -> torch.Tensor:
    out = F.interpolate(tensor.unsqueeze(0), size=(size, size), mode="nearest")
    return cast(torch.Tensor, out.squeeze(0))


def _prepare_pointmap_p3d(
    pointmap: npt.NDArray[np.float32], target_hw: tuple[int, int]
) -> torch.Tensor:
    pm_cv = torch.from_numpy(np.asarray(pointmap, dtype=np.float32))
    pm_chw = pm_cv.permute(2, 0, 1).contiguous()
    pm_p3d = torch.stack((-pm_chw[0], -pm_chw[1], pm_chw[2]), dim=0)
    valid = pm_p3d.isfinite().all(dim=0) & (pm_p3d[2] > 0.0)
    pm_p3d = torch.where(
        valid.unsqueeze(0), pm_p3d, torch.full_like(pm_p3d, float("nan"))
    )
    if pm_p3d.shape[1:] == target_hw:
        return pm_p3d
    out = F.interpolate(pm_p3d.unsqueeze(0), size=target_hw, mode="nearest")
    return cast(torch.Tensor, out.squeeze(0))


def _to_batch_dev(
    tensor: torch.Tensor, device: torch.device, *, bilinear: bool, fill: float
) -> torch.Tensor:
    sq = _pad_to_square_centered(tensor, fill_value=fill)
    resized = (
        _resize_bilinear(sq, 518) if bilinear else _resize_nearest(sq, 518)
    )
    return resized.unsqueeze(0).to(device)


def _preprocess_inputs(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    pointmap: npt.NDArray[np.float32],
    device: torch.device,
) -> _PreprocessedInputs:
    rgb_f = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0)
    rgb_chw = rgb_f.permute(2, 0, 1).contiguous()
    mask_arr = np.asarray(mask, dtype=np.float32)
    thresh = 127.0 if mask_arr.max() > 1.0 else 0.5
    mask_chw = torch.from_numpy(
        (mask_arr > thresh).astype(np.float32)
    ).unsqueeze(0)
    pm_p3d = _prepare_pointmap_p3d(
        pointmap, (rgb_chw.shape[1], rgb_chw.shape[2])
    )
    pm_norm, pm_scale, pm_shift = normalize_pointmap_object_centric(
        pm_p3d, mask_chw
    )
    c_rgb, c_mask, c_pm = _crop_around_mask(rgb_chw, mask_chw, pm_norm)
    return _PreprocessedInputs(
        image=_to_batch_dev(c_rgb, device, bilinear=True, fill=0.0),
        rgb_image=_to_batch_dev(rgb_chw, device, bilinear=True, fill=0.0),
        mask=_to_batch_dev(c_mask, device, bilinear=False, fill=0.0),
        rgb_image_mask=_to_batch_dev(
            mask_chw, device, bilinear=False, fill=0.0
        ),
        pointmap=_to_batch_dev(c_pm, device, bilinear=False, fill=float("nan")),
        rgb_pointmap=_to_batch_dev(
            pm_norm, device, bilinear=False, fill=float("nan")
        ),
        pointmap_scale=pm_scale.to(device),
        pointmap_shift=pm_shift.to(device),
    )


def _stage_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_raw_state_dict(path: Path) -> dict[str, torch.Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = (
        raw["state_dict"]
        if isinstance(raw, dict) and "state_dict" in raw
        else raw
    )
    if not isinstance(sd, dict):
        raise TypeError(f"Invalid checkpoint dictionary in {path}")
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def _slice_state_dict(
    sd: dict[str, torch.Tensor], prefix: str | None = None
) -> dict[str, torch.Tensor]:
    if prefix is None:
        return sd
    n_pre = len(prefix)
    return {k[n_pre:]: v for k, v in sd.items() if k.startswith(prefix)}


def _extract_state_dict(
    path: Path, prefix: str | None = None
) -> dict[str, torch.Tensor]:
    return _slice_state_dict(_load_raw_state_dict(path), prefix)


def _load_strict(
    module: nn.Module,
    state: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    module.load_state_dict(state, strict=True)
    module.eval()
    module.to(device=device, dtype=dtype)


def _build_t_seq(cfg: _EulerConfig) -> list[float]:
    t_arr = np.linspace(0.0, 1.0, cfg.steps + 1, dtype=np.float64)
    if cfg.rescale_t != 1.0:
        t_arr = t_arr / (1.0 + (cfg.rescale_t - 1.0) * (1.0 - t_arr))
    return [float(v) for v in t_arr]


def _apply_mot_cfg(
    v_cond: dict[str, torch.Tensor],
    v_unc: dict[str, torch.Tensor],
    cfg: _EulerConfig,
) -> dict[str, torch.Tensor]:
    mods = cfg.cfg_modalities
    return {
        k: (
            (1.0 + cfg.cfg_strength) * v_cond[k] - cfg.cfg_strength * v_unc[k]
            if (mods is None or k in mods)
            else v_cond[k]
        )
        for k in v_cond
    }


def _sample_mot_euler(
    gen: MOTSparseStructureFlow,
    cond: torch.Tensor,
    cfg: _EulerConfig,
) -> dict[str, torch.Tensor]:
    bsz = cond.shape[0]
    latents = {
        name: torch.randn(
            (
                bsz,
                cast(torch.Tensor, mod.pos_emb).shape[0],
                cast(nn.Linear, mod.input_layer).in_features,
            ),
            device=cond.device,
            dtype=torch.float32,
        )
        for name, mod in gen.latent_mapping.items()
    }
    d_zero = torch.zeros((bsz,), device=cond.device, dtype=torch.float32)
    cond_zero = cond * 0.0
    for t0, t1 in itertools.pairwise(_build_t_seq(cfg)):
        t_scaled = t0 * 1000.0
        t_ten = torch.tensor(
            [t_scaled], device=cond.device, dtype=torch.float32
        )
        v = gen(latents, t_ten, cond, d=d_zero)
        in_cfg = cfg.cfg_interval[0] <= t_scaled <= cfg.cfg_interval[1]
        if in_cfg and cfg.cfg_strength > 0.0:
            v_unc = gen(latents, t_ten, cond_zero, d=d_zero)
            v = _apply_mot_cfg(v, v_unc, cfg)
        dt = t1 - t0
        latents = {k: latents[k] + v[k] * dt for k in latents}
    return latents


def _decode_stage1_occ(
    ss_dec: SparseStructureDecoder, shape_tok: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    shape_lat = shape_tok.permute(0, 2, 1).contiguous()
    side = round(shape_lat.shape[-1] ** (1.0 / 3.0))
    return cast(
        torch.Tensor,
        ss_dec(
            shape_lat.view(shape_lat.shape[0], -1, side, side, side).to(dtype)
        ),
    )


def _extract_occupied_coords(
    occ: torch.Tensor, prune_dist: int
) -> torch.Tensor:
    coords = torch.argwhere(occ > 0)[:, [0, 2, 3, 4]].to(torch.int32)
    if coords.shape[0] == 0:
        raise ValueError(
            "SAM 3D predicted no occupied voxels for the masked subject."
        )
    return _prune_sparse_structure(coords, prune_dist)


def _prune_sparse_structure(coords: torch.Tensor, dist: int) -> torch.Tensor:
    if dist <= 0 or coords.shape[0] == 0:
        return coords
    xyz = coords[:, 1:]
    c0 = xyz - xyz.min(dim=0).values
    dims = (c0.max(dim=0).values + 1).tolist()
    occ = torch.zeros(
        (1, 1, int(dims[0]), int(dims[1]), int(dims[2])),
        dtype=torch.float32,
        device=coords.device,
    )
    occ[0, 0, c0[:, 0], c0[:, 1], c0[:, 2]] = 1.0
    k_side = 2 * dist + 1
    kernel = torch.ones((1, 1, k_side, k_side, k_side), device=coords.device)
    counts = F.conv3d(occ, kernel, padding=dist)
    surface = counts[0, 0, c0[:, 0], c0[:, 1], c0[:, 2]] < float(k_side**3)
    kept = torch.nonzero(surface, as_tuple=False).squeeze(1)
    return coords[kept] if kept.numel() > 0 else coords


def _downsample_sparse_structure(
    coords: torch.Tensor, max_coords: int = 42000, factor: int = 2
) -> tuple[torch.Tensor, int]:
    if coords.shape[0] <= max_coords:
        return coords, 1
    c_f = coords[:, 1:].float()
    c_min = c_f.min(dim=0).values
    c_max = c_f.max(dim=0).values
    span = (c_max - c_min).clamp(min=1.0)
    target = (c_max - c_min + 1.0) / float(factor)
    t_min = c_min + ((c_max - c_min + 1.0) - target) / 2.0
    rescaled = torch.round((c_f - c_min) / span * (target - 1.0) + t_min)
    clamped = torch.clamp(
        rescaled.int(), t_min.int(), (t_min + target - 1).int()
    )
    combined = torch.unique(torch.cat((coords[:, :1], clamped), dim=1), dim=0)
    if combined.shape[0] > max_coords:
        perm = torch.randperm(combined.shape[0], device=coords.device)[
            :max_coords
        ]
        combined = combined[perm]
    return combined.to(torch.int32), factor


def _sample_slat_euler(
    gen: SLatFlowModel,
    cond: torch.Tensor,
    coords: torch.Tensor,
    cfg: _EulerConfig,
) -> torch.Tensor:
    n_vox = coords.shape[0]
    x = torch.randn(
        (n_vox, gen.cfg.in_channels), device=cond.device, dtype=torch.float32
    )
    cond_zero = cond * 0.0
    sp_shape = (gen.cfg.resolution,) * 3
    for t0, t1 in itertools.pairwise(_build_t_seq(cfg)):
        t_scaled = t0 * 1000.0
        t_ten = torch.tensor(
            [t_scaled], device=cond.device, dtype=torch.float32
        )
        sp_in = SparseTensor(x.to(cond.dtype), coords, sp_shape)
        v = gen(sp_in, t_ten, cond).feats.float()
        in_cfg = cfg.cfg_interval[0] <= t_scaled <= cfg.cfg_interval[1]
        if in_cfg and cfg.cfg_strength > 0.0:
            v_unc = gen(sp_in, t_ten, cond_zero).feats.float()
            v = (1.0 + cfg.cfg_strength) * v - cfg.cfg_strength * v_unc
        x = x + v * (t1 - t0)
    return x


def _decode_pose_arrays(
    out1: dict[str, torch.Tensor],
    inp: _PreprocessedInputs,
    ds_fac: int,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    rot_t, tr_t, sc_t = decode_scale_shift_invariant_pose(
        out1["6drotation_normalized"],
        out1["translation"],
        out1["scale"],
        inp.pointmap_scale,
        inp.pointmap_shift,
    )
    return (
        np.asarray(rot_t.detach().float().cpu().numpy(), dtype=np.float32),
        np.asarray(tr_t.detach().float().cpu().numpy(), dtype=np.float32),
        np.asarray(
            (sc_t * float(ds_fac)).detach().float().cpu().numpy(),
            dtype=np.float32,
        ),
    )


def _parse_cfg_modalities(ss_cfg: dict[str, Any]) -> tuple[str, ...] | None:
    mod = ss_cfg.get("module", {})
    gen = mod.get("generator", {}) if isinstance(mod, dict) else {}
    bb = gen.get("backbone", {}) if isinstance(gen, dict) else {}
    raw = bb.get("cfg_modalities") if isinstance(bb, dict) else None
    if not isinstance(raw, (list, tuple)):
        return None
    return tuple(str(item) for item in raw)


def _build_ss_euler_cfg(ctx: _StageContext) -> _EulerConfig:
    ss_cfg = _read_yaml(ctx.ckpts.ss_generator_yaml)
    return _EulerConfig(
        steps=ctx.settings.ss_steps,
        cfg_strength=ctx.settings.ss_cfg_strength,
        rescale_t=ctx.settings.ss_rescale_t,
        cfg_modalities=_parse_cfg_modalities(ss_cfg),
    )


def _inputs_to_device(
    inp: _PreprocessedInputs, device: torch.device
) -> _PreprocessedInputs:
    return _PreprocessedInputs(
        image=inp.image.to(device),
        rgb_image=inp.rgb_image.to(device),
        mask=inp.mask.to(device),
        rgb_image_mask=inp.rgb_image_mask.to(device),
        pointmap=inp.pointmap.to(device),
        rgb_pointmap=inp.rgb_pointmap.to(device),
        pointmap_scale=inp.pointmap_scale.to(device),
        pointmap_shift=inp.pointmap_shift.to(device),
    )


def _run_stage1_single(
    modules: tuple[nn.Module, MOTSparseStructureFlow, SparseStructureDecoder],
    inp: _PreprocessedInputs,
    ctx: _StageContext,
    euler_cfg: _EulerConfig,
) -> _Stage1Output:
    fuser1, ss_gen, ss_dec = modules
    dev_inp = _inputs_to_device(inp, ctx.device)
    cond1 = fuser1(
        image=dev_inp.image.to(ctx.dtype),
        rgb_image=dev_inp.rgb_image.to(ctx.dtype),
        mask=dev_inp.mask.to(ctx.dtype),
        rgb_image_mask=dev_inp.rgb_image_mask.to(ctx.dtype),
        pointmap=dev_inp.pointmap.to(ctx.dtype),
        rgb_pointmap=dev_inp.rgb_pointmap.to(ctx.dtype),
    )
    out1 = _sample_mot_euler(ss_gen, cond1, euler_cfg)
    occ = _decode_stage1_occ(ss_dec, out1["shape"], ctx.dtype)
    coords = _extract_occupied_coords(occ, ctx.settings.downsample_ss_dist)
    coords, ds_fac = _downsample_sparse_structure(coords)
    rot, trans, scale = _decode_pose_arrays(out1, dev_inp, ds_fac)
    return _Stage1Output(
        coords=coords.detach().cpu(),
        rotation=rot,
        translation=trans,
        scale=scale,
        spatial_res=int(occ.shape[-1]),
    )


def _run_stage2_single(
    modules: tuple[nn.Module, SLatFlowModel],
    inp: _PreprocessedInputs,
    coords_cpu: torch.Tensor,
    ctx: _StageContext,
    euler_cfg: _EulerConfig,
) -> torch.Tensor:
    fuser2, slat_gen = modules
    dev_inp = _inputs_to_device(inp, ctx.device)
    cond2 = fuser2(
        image=dev_inp.image.to(ctx.dtype),
        rgb_image=dev_inp.rgb_image.to(ctx.dtype),
        mask=dev_inp.mask.to(ctx.dtype),
        rgb_image_mask=dev_inp.rgb_image_mask.to(ctx.dtype),
    )
    slat_norm = _sample_slat_euler(
        slat_gen, cond2, coords_cpu.to(ctx.device), euler_cfg
    )
    mean_t = torch.tensor(
        ctx.settings.slat_mean, device=ctx.device, dtype=torch.float32
    )
    std_t = torch.tensor(
        ctx.settings.slat_std, device=ctx.device, dtype=torch.float32
    )
    return (slat_norm * std_t + mean_t).detach().cpu()


class Sam3DObjectsModel:
    """Sequential pure-PyTorch runner for SAM 3D Objects 3DGS inference."""

    def __init__(
        self,
        checkpoints: Sam3DCheckpoints | None = None,
        *,
        local_dir: Path | None = None,
        ss_steps: int | None = None,
        slat_steps: int | None = None,
        include_mesh: bool = False,
    ) -> None:
        """Configure lazy checkpoint paths and optional sampling overrides."""
        self._checkpoints = checkpoints
        self._local_dir = local_dir
        self._ss_steps = ss_steps
        self._slat_steps = slat_steps
        self._include_mesh = include_mesh
        self._active_modules: list[nn.Module] = []

    def _resolve(self, *, include_mesh: bool = False) -> Sam3DCheckpoints:
        want_mesh = self._include_mesh or include_mesh
        need_mesh = want_mesh and (
            self._checkpoints is None
            or self._checkpoints.slat_decoder_mesh_ckpt is None
        )
        if self._checkpoints is None or need_mesh:
            self._checkpoints = resolve_sam3d_checkpoints(
                self._local_dir, include_mesh=want_mesh
            )
        return self._checkpoints

    def _unload_stage(self, stage_name: str) -> None:
        del stage_name
        self._active_modules.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        """Release any held SAM 3D stage modules and clear CUDA cache."""
        self._unload_stage("manual")

    def _load_stage1_modules(
        self, ctx: _StageContext
    ) -> tuple[nn.Module, MOTSparseStructureFlow, SparseStructureDecoder]:
        fuser1, ss_gen = build_ss_stage_from_config(
            _read_yaml(ctx.ckpts.ss_generator_yaml)
        )
        ss_dec = build_ss_decoder_from_config(
            _read_yaml(ctx.ckpts.ss_decoder_yaml)
        )
        self._active_modules = [fuser1, ss_gen, ss_dec]
        ss_raw = _load_raw_state_dict(ctx.ckpts.ss_generator_ckpt)
        _load_strict(
            fuser1,
            _slice_state_dict(ss_raw, "_base_models.condition_embedder."),
            ctx.device,
            ctx.dtype,
        )
        _load_strict(
            ss_gen,
            _slice_state_dict(
                ss_raw, "_base_models.generator.reverse_fn.backbone."
            ),
            ctx.device,
            ctx.dtype,
        )
        del ss_raw
        _load_strict(
            ss_dec,
            _load_raw_state_dict(ctx.ckpts.ss_decoder_ckpt),
            ctx.device,
            ctx.dtype,
        )
        return fuser1, ss_gen, ss_dec

    @contextmanager
    def _stage_scope(self, stage_name: str) -> Iterator[None]:
        try:
            yield
        finally:
            self._unload_stage(stage_name)

    def _run_stage1(
        self, ctx: _StageContext
    ) -> tuple[
        torch.Tensor,
        tuple[
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
            npt.NDArray[np.float32],
        ],
        int,
    ]:
        fuser1, ss_gen, ss_dec = self._load_stage1_modules(ctx)
        inp = ctx.inputs
        cond1 = fuser1(
            image=inp.image.to(ctx.dtype),
            rgb_image=inp.rgb_image.to(ctx.dtype),
            mask=inp.mask.to(ctx.dtype),
            rgb_image_mask=inp.rgb_image_mask.to(ctx.dtype),
            pointmap=inp.pointmap.to(ctx.dtype),
            rgb_pointmap=inp.rgb_pointmap.to(ctx.dtype),
        )
        out1 = _sample_mot_euler(ss_gen, cond1, _build_ss_euler_cfg(ctx))
        occ = _decode_stage1_occ(ss_dec, out1["shape"], ctx.dtype)
        coords = _extract_occupied_coords(occ, ctx.settings.downsample_ss_dist)
        coords, ds_fac = _downsample_sparse_structure(coords)
        return (
            coords,
            _decode_pose_arrays(out1, inp, ds_fac),
            int(occ.shape[-1]),
        )

    def _load_stage2_modules(
        self, ctx: _StageContext
    ) -> tuple[nn.Module, SLatFlowModel]:
        fuser2, slat_gen = build_slat_stage_from_config(
            _read_yaml(ctx.ckpts.slat_generator_yaml)
        )
        self._active_modules = [fuser2, slat_gen]
        slat_raw = _load_raw_state_dict(ctx.ckpts.slat_generator_ckpt)
        _load_strict(
            fuser2,
            _slice_state_dict(slat_raw, "_base_models.condition_embedder."),
            ctx.device,
            ctx.dtype,
        )
        _load_strict(
            slat_gen,
            _slice_state_dict(
                slat_raw, "_base_models.generator.reverse_fn.backbone."
            ),
            ctx.device,
            ctx.dtype,
        )
        del slat_raw
        return fuser2, slat_gen

    def _run_stage2(
        self, ctx: _StageContext, coords: torch.Tensor
    ) -> torch.Tensor:
        fuser2, slat_gen = self._load_stage2_modules(ctx)
        inp = ctx.inputs
        cond2 = fuser2(
            image=inp.image.to(ctx.dtype),
            rgb_image=inp.rgb_image.to(ctx.dtype),
            mask=inp.mask.to(ctx.dtype),
            rgb_image_mask=inp.rgb_image_mask.to(ctx.dtype),
        )
        slat_norm = _sample_slat_euler(
            slat_gen,
            cond2,
            coords,
            _EulerConfig(
                ctx.settings.slat_steps,
                ctx.settings.slat_cfg_strength,
                ctx.settings.slat_rescale_t,
            ),
        )
        mean_t = torch.tensor(
            ctx.settings.slat_mean, device=ctx.device, dtype=torch.float32
        )
        std_t = torch.tensor(
            ctx.settings.slat_std, device=ctx.device, dtype=torch.float32
        )
        return slat_norm * std_t + mean_t

    def _load_stage3_module(self, ctx: _StageContext) -> SLatGaussianDecoder:
        dec_gs: SLatGaussianDecoder = build_slat_decoder_from_config(
            _read_yaml(ctx.ckpts.slat_decoder_gs_yaml)
        )
        self._active_modules = [dec_gs]
        _load_strict(
            dec_gs,
            _extract_state_dict(ctx.ckpts.slat_decoder_gs_ckpt),
            ctx.device,
            ctx.dtype,
        )
        return dec_gs

    def _run_stage3(
        self,
        ctx: _StageContext,
        coords: torch.Tensor,
        slat_feats: torch.Tensor,
        spatial_res: int,
    ) -> Gaussians3D:
        dec_gs = self._load_stage3_module(ctx)
        sp_lat = SparseTensor(
            feats=slat_feats.to(device=ctx.device, dtype=ctx.dtype),
            coords=coords.to(device=ctx.device),
            spatial_shape=(spatial_res, spatial_res, spatial_res),
        )
        gs = cast(Gaussians3D, dec_gs(sp_lat))
        return gs.to(torch.device("cpu"))

    def _run_stage1_batch(
        self,
        ctx: _StageContext,
        inputs_list: Sequence[_PreprocessedInputs],
    ) -> list[_Stage1Output]:
        modules = self._load_stage1_modules(ctx)
        euler_cfg = _build_ss_euler_cfg(ctx)
        results: list[_Stage1Output] = []
        for inp in inputs_list:
            results.append(_run_stage1_single(modules, inp, ctx, euler_cfg))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def _run_stage2_batch(
        self,
        ctx: _StageContext,
        inputs_list: Sequence[_PreprocessedInputs],
        stage1_outputs: Sequence[_Stage1Output],
    ) -> list[torch.Tensor]:
        modules = self._load_stage2_modules(ctx)
        euler_cfg = _EulerConfig(
            ctx.settings.slat_steps,
            ctx.settings.slat_cfg_strength,
            ctx.settings.slat_rescale_t,
        )
        results: list[torch.Tensor] = []
        for inp, st1 in zip(inputs_list, stage1_outputs, strict=True):
            results.append(
                _run_stage2_single(modules, inp, st1.coords, ctx, euler_cfg)
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def _run_stage3_batch(
        self,
        ctx: _StageContext,
        stage1_outputs: Sequence[_Stage1Output],
        slat_list: Sequence[torch.Tensor],
    ) -> list[Gaussians3D]:
        dec_gs = self._load_stage3_module(ctx)
        results: list[Gaussians3D] = []
        for st1, slat_feats in zip(stage1_outputs, slat_list, strict=True):
            sp_lat = SparseTensor(
                feats=slat_feats.to(device=ctx.device, dtype=ctx.dtype),
                coords=st1.coords.to(device=ctx.device),
                spatial_shape=(st1.spatial_res,) * 3,
            )
            gs = cast(Gaussians3D, dec_gs(sp_lat))
            results.append(gs.to(torch.device("cpu")))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def _load_stage3_mesh_module(self, ctx: _StageContext) -> SLatMeshDecoder:
        yaml_path = ctx.ckpts.slat_decoder_mesh_yaml
        ckpt_path = ctx.ckpts.slat_decoder_mesh_ckpt
        if yaml_path is None or ckpt_path is None:
            raise Sam3DAuthError(
                "slat_decoder_mesh checkpoint paths are missing."
            )
        dec_m = build_slat_mesh_decoder_from_config(_read_yaml(yaml_path))
        self._active_modules = [dec_m]
        _load_strict(
            dec_m,
            _extract_state_dict(ckpt_path),
            ctx.device,
            ctx.dtype,
        )
        return dec_m

    def _run_stage3_mesh_batch(
        self,
        ctx: _StageContext,
        stage1_outputs: Sequence[_Stage1Output],
        slat_list: Sequence[torch.Tensor],
    ) -> list[Mesh3D]:
        dec_m = self._load_stage3_mesh_module(ctx)
        results: list[Mesh3D] = []
        for st1, slat_feats in zip(stage1_outputs, slat_list, strict=True):
            sp_lat = SparseTensor(
                feats=slat_feats.to(device=ctx.device, dtype=ctx.dtype),
                coords=st1.coords.to(device=ctx.device),
                spatial_shape=(st1.spatial_res,) * 3,
            )
            results.append(cast(Mesh3D, dec_m(sp_lat)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    @torch.inference_mode()
    def predict_batch(
        self,
        requests: Sequence[Sam3DObjectRequest],
        device: torch.device,
        *,
        decode_meshes: bool = False,
    ) -> list[Sam3DPrediction]:
        """Run stage-batched 3-stage SAM 3D 3DGS (+ optional mesh) decoding.

        Each checkpoint stage is loaded exactly once for the full batch and
        unloaded before the next stage begins, keeping peak VRAM flat.

        Args:
            requests: Ordered sequence of masked object inputs.
            device: Target PyTorch device for inference.
            decode_meshes: When ``True``, also decode FlexiCubes ``Mesh3D``
                from the shared Stage 2 SLat features.

        Returns:
            List of ``Sam3DPrediction`` objects aligned with ``requests``.
        """
        if not requests:
            return []
        want_mesh = self._include_mesh or decode_meshes
        ckpts = self._resolve(include_mesh=want_mesh)
        pipe = _read_yaml(ckpts.pipeline_yaml)
        settings = _parse_pipeline_settings(
            pipe, self._ss_steps, self._slat_steps
        )
        cpu = torch.device("cpu")
        inputs_list = [
            _preprocess_inputs(req.rgb, req.mask, req.pointmap, cpu)
            for req in requests
        ]
        ctx = _StageContext(
            ckpts=ckpts,
            settings=settings,
            inputs=inputs_list[0],
            device=device,
            dtype=_stage_dtype(device),
        )
        with self._stage_scope("stage1"):
            stage1_outputs = self._run_stage1_batch(ctx, inputs_list)
        with self._stage_scope("stage2"):
            slat_list = self._run_stage2_batch(ctx, inputs_list, stage1_outputs)
        with self._stage_scope("stage3"):
            gs_list = self._run_stage3_batch(ctx, stage1_outputs, slat_list)
        mesh_list: list[Mesh3D | None] = [None] * len(gs_list)
        if want_mesh:
            with self._stage_scope("stage3_mesh"):
                mesh_list = list(
                    self._run_stage3_mesh_batch(ctx, stage1_outputs, slat_list)
                )
        return [
            Sam3DPrediction(
                gaussians_local=gs_local,
                rotation=st1.rotation,
                translation=st1.translation,
                scale=st1.scale,
                mesh_local=mesh_local,
            )
            for gs_local, st1, mesh_local in zip(
                gs_list, stage1_outputs, mesh_list, strict=True
            )
        ]

    @torch.inference_mode()
    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        pointmap: npt.NDArray[np.float32],
        focal_px: float,
        device: torch.device,
    ) -> Sam3DPrediction:
        """Run sequential 3-stage SAM 3D 3DGS completion on ``device``."""
        req = Sam3DObjectRequest(
            rgb=rgb, mask=mask, pointmap=pointmap, focal_px=focal_px
        )
        return self.predict_batch([req], device)[0]


__all__ = [
    "SAM3D_REPO_ID",
    "Sam3DAuthError",
    "Sam3DCheckpoints",
    "Sam3DObjectRequest",
    "Sam3DObjectsModel",
    "Sam3DPrediction",
    "resolve_sam3d_checkpoints",
    "sam3d_status",
]
