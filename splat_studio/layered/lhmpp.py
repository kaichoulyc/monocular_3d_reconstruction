"""Pure-PyTorch LHM++ (LHMPP-700M-PixelShuffle) model facade and downloads."""

from __future__ import annotations

import gc
import os
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch

from splat_studio.layered.lhmpp_models import LHMPPNet, load_lhmpp_checkpoint
from splat_studio.layered.lhmpp_pose import (
    MultiHMRNet,
    estimate_smplx_pose,
    load_multihmr,
)
from splat_studio.layered.lhmpp_skinning import (
    SMPLXDiffusedSkinning,
    SmplxPoseParams,
    SmplxSkinningPaths,
)

LHMPP_MODEL_ID = "Damo_XR_Lab/LHMPP-700M-PixelShuffle"
LHMPP_PRIOR_REPO_ID = "3DAIGC/LHMPP-Prior"
_MODELSCOPE_BASE = (
    f"https://www.modelscope.cn/models/{LHMPP_MODEL_ID}/resolve/master"
)
_PRIOR_FILES: tuple[str, ...] = (
    "dense_sample_points/1_160000.ply",
    "voxel_grid/cano_1_volume.npz",
    "voxel_grid/human_prior_constrain.npz",
    "human_model_files/smplx/SMPLX_NEUTRAL.npz",
    "human_model_files/smplx/SMPL-X__FLAME_vertex_ids.npy",
    "human_model_files/smplx/MANO_SMPLX_vertex_ids.pkl",
    "human_model_files/flame/2019/generic_model.pkl",
    "human_model_files/smpl_mean_params.npz",
    "human_model_files/pose_estimate/multiHMR_896_L.pt",
)


@dataclass(frozen=True)
class LhmppCheckpoints:
    """Resolved local paths for LHM++ model weights and prior assets."""

    root_dir: Path
    config_json: Path
    model_safetensors: Path
    multihmr_ckpt: Path
    skinning: SmplxSkinningPaths


@dataclass(frozen=True)
class LhmppPrediction:
    """Posed 160K LHM++ 3D Gaussian prediction in SMPL-X camera space."""

    xyz: npt.NDArray[np.float32]
    scaling: npt.NDArray[np.float32]
    rotation_wxyz: npt.NDArray[np.float32]
    opacity: npt.NDArray[np.float32]
    rgb_srgb: npt.NDArray[np.float32]
    pose_is_fallback: bool
    pred_betas: npt.NDArray[np.float32]


def _default_lhmpp_dir() -> Path:
    env_dir = os.environ.get("SPLAT_LHMPP_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "splat-studio" / "lhmpp"
    return Path.home() / ".cache" / "splat-studio" / "lhmpp"


def _build_checkpoint_paths(root: Path) -> LhmppCheckpoints:
    prior = root / "prior"
    hmf = prior / "human_model_files"
    return LhmppCheckpoints(
        root_dir=root,
        config_json=root / "config.json",
        model_safetensors=root / "model.safetensors",
        multihmr_ckpt=hmf / "pose_estimate" / "multiHMR_896_L.pt",
        skinning=SmplxSkinningPaths(
            smplx_npz=hmf / "smplx" / "SMPLX_NEUTRAL.npz",
            dense_ply=prior / "dense_sample_points" / "1_160000.ply",
            voxel_npz=prior / "voxel_grid" / "cano_1_volume.npz",
            constrain_npz=prior / "voxel_grid" / "human_prior_constrain.npz",
            face_ids_npy=hmf / "smplx" / "SMPL-X__FLAME_vertex_ids.npy",
            mano_ids_pkl=hmf / "smplx" / "MANO_SMPLX_vertex_ids.pkl",
        ),
    )


def _all_files_present(ckpts: LhmppCheckpoints) -> bool:
    required = (
        ckpts.config_json,
        ckpts.model_safetensors,
        ckpts.multihmr_ckpt,
        ckpts.skinning.smplx_npz,
        ckpts.skinning.dense_ply,
        ckpts.skinning.voxel_npz,
        ckpts.skinning.constrain_npz,
        ckpts.skinning.face_ids_npy,
        ckpts.skinning.mano_ids_pkl,
    )
    return all(p.is_file() and p.stat().st_size > 0 for p in required)


def _download_file(url: str, dest: Path) -> None:
    """Download ``url`` atomically via a resumable ``.part`` sibling file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if status == 206 and existing > 0 else "wb"
        with part.open(mode) as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    part.replace(dest)


def resolve_lhmpp_checkpoints(allow_download: bool = True) -> LhmppCheckpoints:
    """Locate or download LHM++ ModelScope + selective HF prior weights."""
    root = _default_lhmpp_dir()
    ckpts = _build_checkpoint_paths(root)
    if _all_files_present(ckpts):
        return ckpts
    if not allow_download:
        raise FileNotFoundError(
            f"LHM++ weights not found under {root}. "
            f"Set SPLAT_LHMPP_DIR or allow download."
        )
    if not ckpts.config_json.is_file():
        _download_file(f"{_MODELSCOPE_BASE}/config.json", ckpts.config_json)
    if not ckpts.model_safetensors.is_file():
        _download_file(
            f"{_MODELSCOPE_BASE}/model.safetensors", ckpts.model_safetensors
        )
    from huggingface_hub import hf_hub_download

    prior_dir = root / "prior"
    prior_dir.mkdir(parents=True, exist_ok=True)
    for rel in _PRIOR_FILES:
        if not (prior_dir / rel).is_file():
            hf_hub_download(LHMPP_PRIOR_REPO_ID, rel, local_dir=str(prior_dir))
    return ckpts


def lhmpp_status() -> tuple[bool, str]:
    """Non-blocking availability probe for ``GET /api/status``."""
    ckpts = _build_checkpoint_paths(_default_lhmpp_dir())
    if _all_files_present(ckpts):
        return True, f"LHM++ weights ready ({ckpts.root_dir.name})."
    env_dir = os.environ.get("SPLAT_LHMPP_DIR", "").strip()
    if env_dir:
        return False, f"SPLAT_LHMPP_DIR missing required files: {env_dir}"
    return (
        True,
        f"LHM++ ({LHMPP_MODEL_ID}) downloadable on demand (~7.3 GB).",
    )


def prepare_lhmpp_ref_image(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    target_h: int = 840,
    target_w: int = 504,
) -> torch.Tensor:
    """Composite masked subject onto white canvas at 5:3 (840x504)."""
    ys, xs = np.where(mask >= 128)
    if xs.size == 0 or ys.size == 0:
        crop_rgb = rgb
        crop_m = mask
    else:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop_rgb = rgb[y0:y1, x0:x1]
        crop_m = mask[y0:y1, x0:x1]
    alpha = (crop_m.astype(np.float32) / 255.0)[..., None]
    white = np.full_like(crop_rgb, 255, dtype=np.uint8)
    comp = np.clip(
        crop_rgb.astype(np.float32) * alpha
        + white.astype(np.float32) * (1.0 - alpha),
        0.0,
        255.0,
    ).astype(np.uint8)
    ch, cw = comp.shape[:2]
    scale = min(target_h / max(ch, 1), target_w / max(cw, 1))
    nh = max(1, round(ch * scale))
    nw = max(1, round(cw * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(comp, (nw, nh), interpolation=interp)
    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    oy = (target_h - nh) // 2
    ox = (target_w - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float()
    return tensor / 255.0


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LhmppModel:
    """Sequential MultiHMR + LHM++ 700M PixelShuffle inference wrapper."""

    def __init__(self) -> None:
        self._pose_model: MultiHMRNet | None = None
        self._lhmpp_model: LHMPPNet | None = None
        self._skinning: SMPLXDiffusedSkinning | None = None

    def unload(self) -> None:
        """Release all loaded GPU/CPU models and clear CUDA cache."""
        self._pose_model = None
        self._lhmpp_model = None
        self._skinning = None
        _clear_cuda()

    def _run_pose_stage(
        self,
        ckpts: LhmppCheckpoints,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> tuple[SmplxPoseParams, bool]:
        self._pose_model = load_multihmr(ckpts.multihmr_ckpt, device)
        try:
            est = estimate_smplx_pose(self._pose_model, rgb, mask, device)
        finally:
            self._pose_model = None
            _clear_cuda()
        return est.params, est.is_fallback

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> LhmppPrediction:
        """Reconstruct 160K posed 3D Gaussians from a single masked photo."""
        del focal_px
        ckpts = resolve_lhmpp_checkpoints(allow_download=True)
        pose_params, is_fallback = self._run_pose_stage(
            ckpts, rgb, mask, device
        )
        skinning = SMPLXDiffusedSkinning(ckpts.skinning).to(device)
        self._skinning = skinning
        net = load_lhmpp_checkpoint(ckpts.model_safetensors, device)
        self._lhmpp_model = net
        try:
            ref_t = prepare_lhmpp_ref_image(rgb, mask).to(device)
            n_coords, n_normals, t_null = skinning.get_neutral_query_points(
                device
            )
            is_hands = (skinning.is_lhand | skinning.is_rhand).to(device)
            is_upper = skinning.is_upper_body.to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                out = net.forward_canonical(
                    ref_t, n_coords, n_normals, (is_hands, is_upper)
                )
            posed_params = replace(
                pose_params, betas=out.pred_betas.to(device).float()
            )
            xyz, rot_wxyz = skinning.pose_gaussians(
                n_coords,
                out.offset_xyz.float(),
                out.rotation.float(),
                t_null,
                posed_params,
            )
            pred = LhmppPrediction(
                xyz=xyz.detach().cpu().numpy().astype(np.float32),
                scaling=out.scaling.detach().cpu().numpy().astype(np.float32),
                rotation_wxyz=(
                    rot_wxyz.detach().cpu().numpy().astype(np.float32)
                ),
                opacity=(
                    out.opacity.squeeze(-1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                ),
                rgb_srgb=(
                    out.rgb_srgb.detach().cpu().numpy().astype(np.float32)
                ),
                pose_is_fallback=is_fallback,
                pred_betas=(
                    out.pred_betas.detach().cpu().numpy().astype(np.float32)
                ),
            )
        finally:
            self.unload()
        return pred
