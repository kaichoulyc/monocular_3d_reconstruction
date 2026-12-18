"""Pure-PyTorch SAM 3D Body (MHR) checkpoint resolver and runner."""

from __future__ import annotations

import gc
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
from huggingface_hub import get_token, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)

from splat_studio.layered.sam3d_body_models import (
    SAM3DBodyNet,
    load_sam3d_body_checkpoint,
    prepare_crop_batch,
)

SAM3D_BODY_REPO_ID = "facebook/sam-3d-body-dinov3"
_CHECKPOINT_FILES = (
    "model_config.yaml",
    "model.ckpt",
    "assets/mhr_model.pt",
)
_AUTH_HINT = (
    "Missing Hugging Face access for facebook/sam-3d-body-dinov3. "
    "Set HF_TOKEN, run `hf auth login`, or set SPLAT_SAM3D_BODY_DIR."
)


class Sam3DBodyAuthError(ValueError):
    """Raised when gated SAM 3D Body checkpoints are unavailable."""


@dataclass(frozen=True)
class Sam3DBodyCheckpoints:
    """Resolved local paths for SAM 3D Body config, weights, and MHR."""

    model_config_yaml: Path
    model_ckpt: Path
    mhr_model_pt: Path


@dataclass(frozen=True)
class Sam3DBodyPrediction:
    """Metric OpenCV camera-space MHR mesh and anatomical keypoints.

    Attributes:
        vertices: Camera-space mesh vertices ``(18439, 3)`` in meters.
        faces: Triangle vertex indices ``(36874, 3)``.
        keypoints_3d: Camera-space MHR-70 keypoints ``(70, 3)`` in meters.
        joint_coords: Camera-space skeleton joints ``(127, 3)`` in meters.
        cam_t: Predicted camera translation ``(3,)`` in meters.
        focal_px: Camera focal length in pixels.
    """

    vertices: npt.NDArray[np.float32]
    faces: npt.NDArray[np.int32]
    keypoints_3d: npt.NDArray[np.float32]
    joint_coords: npt.NDArray[np.float32]
    cam_t: npt.NDArray[np.float32]
    focal_px: float


def _local_checkpoint_dir(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    env_dir = os.environ.get("SPLAT_SAM3D_BODY_DIR", "").strip()
    return Path(env_dir) if env_dir else None


def _all_local_present(root: Path) -> bool:
    return all((root / rel).is_file() for rel in _CHECKPOINT_FILES)


def resolve_sam3d_body_checkpoints(
    local_dir: Path | None = None,
) -> Sam3DBodyCheckpoints:
    """Resolve SAM 3D Body checkpoints from ``SPLAT_SAM3D_BODY_DIR`` or HF."""
    resolved = _local_checkpoint_dir(local_dir)
    if resolved is not None:
        if not _all_local_present(resolved):
            raise Sam3DBodyAuthError(
                f"Incomplete SPLAT_SAM3D_BODY_DIR at {resolved}."
            )
        return Sam3DBodyCheckpoints(
            model_config_yaml=resolved / "model_config.yaml",
            model_ckpt=resolved / "model.ckpt",
            mhr_model_pt=resolved / "assets/mhr_model.pt",
        )

    try:
        paths = [
            Path(hf_hub_download(SAM3D_BODY_REPO_ID, rel))
            for rel in _CHECKPOINT_FILES
        ]
    except (GatedRepoError, RepositoryNotFoundError, HfHubHTTPError) as exc:
        raise Sam3DBodyAuthError(_AUTH_HINT) from exc
    except OSError as exc:
        raise Sam3DBodyAuthError(
            f"Unable to access {SAM3D_BODY_REPO_ID}: {exc}"
        ) from exc

    return Sam3DBodyCheckpoints(
        model_config_yaml=paths[0],
        model_ckpt=paths[1],
        mhr_model_pt=paths[2],
    )


def sam3d_body_status(
    local_dir: Path | None = None,
) -> tuple[bool, str | None]:
    """Return ``(available, detail)`` without performing network downloads."""
    resolved = _local_checkpoint_dir(local_dir)
    if resolved is not None:
        if _all_local_present(resolved):
            return True, None
        return False, f"Incomplete SAM 3D Body directory at {resolved}."

    cached = all(
        isinstance(try_to_load_from_cache(SAM3D_BODY_REPO_ID, rel), str)
        for rel in _CHECKPOINT_FILES
    )
    if cached or bool(get_token()):
        return True, None
    return False, _AUTH_HINT


def _mask_bbox_xyxy(
    mask: npt.NDArray[np.uint8], height: int, width: int
) -> npt.NDArray[np.float32]:
    """Compute tight ``(x1, y1, x2, y2)`` box from subject foreground mask."""
    ys, xs = np.nonzero(mask >= 128)
    if len(xs) == 0 or len(ys) == 0:
        return np.array(
            [0.0, 0.0, float(width), float(height)], dtype=np.float32
        )
    return np.array(
        [
            float(xs.min()),
            float(ys.min()),
            float(xs.max() + 1),
            float(ys.max() + 1),
        ],
        dtype=np.float32,
    )


class Sam3DBodyModel:
    """Lazy-loading pure-PyTorch wrapper around ``facebook/sam-3d-body-dinov3``."""

    def __init__(self, checkpoint_dir: Path | None = None) -> None:
        self._checkpoint_dir = checkpoint_dir
        self._net: SAM3DBodyNet | None = None
        self._device: torch.device | None = None

    def _ensure_loaded(self, device: torch.device) -> SAM3DBodyNet:
        if self._net is not None and self._device == device:
            return self._net
        self.unload()
        ckpts = resolve_sam3d_body_checkpoints(self._checkpoint_dir)
        loaded_mhr = torch.jit.load(  # type: ignore[no-untyped-call]
            ckpts.mhr_model_pt, map_location=device
        )
        mhr = cast(torch.jit.ScriptModule, loaded_mhr)
        net = SAM3DBodyNet(mhr)
        load_sam3d_body_checkpoint(net, ckpts.model_ckpt)
        net = net.to(device).eval()
        self._net = net
        self._device = device
        return net

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        mask: npt.NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> Sam3DBodyPrediction:
        """Predict metric OpenCV MHR mesh, faces, keypoints, and joints."""
        net = self._ensure_loaded(device)
        height, width = rgb.shape[:2]
        box = _mask_bbox_xyxy(mask, height, width)
        cam_int = torch.tensor(
            [
                [
                    [float(focal_px), 0.0, width * 0.5],
                    [0.0, float(focal_px), height * 0.5],
                    [0.0, 0.0, 1.0],
                ]
            ],
            dtype=torch.float32,
            device=device,
        )
        binary_mask = ((mask >= 128).astype(np.uint8) * 255).astype(np.uint8)
        crop = prepare_crop_batch(rgb, binary_mask, box, cam_int, padding=1.25)
        ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        with torch.inference_mode(), ctx:
            out = net.forward_full(rgb, crop)
        cam_t = out["pred_cam_t"][0].detach().float().cpu().numpy()
        verts = (
            out["pred_vertices"][0].detach().float().cpu().numpy()
            + cam_t[None, :]
        )
        kps = (
            out["pred_keypoints_3d"][0].detach().float().cpu().numpy()
            + cam_t[None, :]
        )
        joints = (
            out["pred_joint_coords"][0].detach().float().cpu().numpy()
            + cam_t[None, :]
        )
        faces = net.head_pose.faces.detach().cpu().numpy().astype(np.int32)
        return Sam3DBodyPrediction(
            vertices=np.asarray(verts, dtype=np.float32),
            faces=faces,
            keypoints_3d=np.asarray(kps, dtype=np.float32),
            joint_coords=np.asarray(joints, dtype=np.float32),
            cam_t=np.asarray(cam_t, dtype=np.float32),
            focal_px=float(focal_px),
        )

    def unload(self) -> None:
        """Free the loaded model weights and clear GPU cache if needed."""
        had_cuda = self._device is not None and self._device.type == "cuda"
        self._net = None
        self._device = None
        gc.collect()
        if had_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
