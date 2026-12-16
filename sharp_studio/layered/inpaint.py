"""LaMa background inpainting for occluded regions behind the subject."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypeVar, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch

ROOT = Path(__file__).resolve().parents[2]
LAMA_CHECKPOINT = ROOT / "models/big-lama.pt"
MAX_INPAINT_DIM = 1536
VIEWER_MAX_TILT_RAD = math.pi / 20.0
VIEWER_TILT_COVERAGE = 0.2
_BORDER_PAD_SAFETY = 1.15
_MAX_PAD_RATIO = 0.28
_DTypeT = TypeVar("_DTypeT", np.uint8, np.float32)


def compute_tilt_border_pad(width: int, height: int, focal_px: float) -> int:
    """Compute symmetric pixel border padding matching max viewer tilt.

    Args:
        width: Original image width in pixels.
        height: Original image height in pixels.
        focal_px: Camera focal length in pixels.

    Returns:
        Symmetric border padding in pixels on each side.
    """
    short_edge = min(width, height)
    if short_edge <= 0 or focal_px <= 0.0:
        return 0
    coverage = math.atan(VIEWER_TILT_COVERAGE * short_edge / focal_px)
    max_tilt = min(VIEWER_MAX_TILT_RAD, coverage)
    raw_pad = math.ceil(focal_px * math.tan(max_tilt) * _BORDER_PAD_SAFETY)
    max_pad = max(1, round(short_edge * _MAX_PAD_RATIO))
    return max(0, min(raw_pad, max_pad))


def pad_for_outpaint(
    rgb: npt.NDArray[np.uint8],
    hole_mask: npt.NDArray[np.uint8],
    pad: int,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Pad image and mask symmetrically so LaMa outpaints all four borders.

    Args:
        rgb: Original ``(H, W, 3)`` uint8 RGB image.
        hole_mask: Interior ``(H, W)`` uint8 mask where ``> 0`` is inpainted.
        pad: Symmetric border padding width in pixels.

    Returns:
        Tuple of padded ``(rgb, hole_mask)`` ready for LaMa inpainting.
    """
    if pad <= 0:
        return rgb, hole_mask
    padded_rgb = cv2.copyMakeBorder(
        rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE
    )
    padded_mask = cv2.copyMakeBorder(
        hole_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
    )
    return (
        np.asarray(padded_rgb, dtype=np.uint8),
        np.asarray(padded_mask, dtype=np.uint8),
    )


def pad_to_multiple(  # noqa: UP047
    image: npt.NDArray[_DTypeT],
    multiple: int = 8,
) -> tuple[npt.NDArray[_DTypeT], tuple[int, int]]:
    """Pad an image on bottom/right so height and width are multiples.

    Args:
        image: 2D ``(H, W)`` or 3D ``(H, W, C)`` array.
        multiple: Target divisor for padded height and width.

    Returns:
        Tuple of ``(padded_image, (orig_height, orig_width))``.
    """
    height, width = image.shape[:2]
    pad_h = (multiple - (height % multiple)) % multiple
    pad_w = (multiple - (width % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (height, width)

    border = (
        cv2.BORDER_REFLECT_101
        if pad_h < height and pad_w < width
        else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, border)
    return cast(npt.NDArray[_DTypeT], padded), (height, width)


def unpad_image(  # noqa: UP047
    image: npt.NDArray[_DTypeT],
    original_hw: tuple[int, int],
) -> npt.NDArray[_DTypeT]:
    """Crop a padded image back to its original height and width.

    Args:
        image: Padded 2D or 3D array.
        original_hw: Original ``(height, width)`` tuple.

    Returns:
        Cropped array with spatial dimensions ``original_hw``.
    """
    orig_h, orig_w = original_hw
    return image[:orig_h, :orig_w]


def _resize_for_work(
    rgb: npt.NDArray[np.uint8],
    hole_mask: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    height, width = rgb.shape[:2]
    max_dim = max(height, width)
    if max_dim <= MAX_INPAINT_DIM:
        return rgb, hole_mask

    scale = MAX_INPAINT_DIM / float(max_dim)
    work_w = max(1, round(width * scale))
    work_h = max(1, round(height * scale))
    work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    work_mask = cv2.resize(
        hole_mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST
    )
    return (
        np.asarray(work_rgb, dtype=np.uint8),
        np.asarray(work_mask, dtype=np.uint8),
    )


def _to_lama_tensors(
    rgb: npt.NDArray[np.uint8],
    hole_mask: npt.NDArray[np.uint8],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rgb_f = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    mask_f = (hole_mask > 0).astype(np.float32)[None, :, :]
    img_t = torch.from_numpy(rgb_f).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask_f).unsqueeze(0).to(device)
    return img_t, mask_t


class BackgroundInpainter:
    """Lazy-loading TorchScript LaMa wrapper for background hole inpainting."""

    def __init__(self, checkpoint_path: Path = LAMA_CHECKPOINT) -> None:
        """Initialize the inpainter without loading weights."""
        self._checkpoint_path = checkpoint_path
        self._model: torch.jit.ScriptModule | None = None

    def _ensure_loaded(self, device: torch.device) -> torch.jit.ScriptModule:
        if self._model is None:
            if not self._checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"LaMa checkpoint not found: {self._checkpoint_path}"
                )
            loaded = torch.jit.load(  # type: ignore[no-untyped-call]
                str(self._checkpoint_path),
                map_location="cpu",
            )
            model = cast(torch.jit.ScriptModule, loaded)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def _run_model(
        self,
        work_rgb: npt.NDArray[np.uint8],
        work_mask: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> npt.NDArray[np.uint8]:
        padded_rgb, orig_hw = pad_to_multiple(work_rgb, multiple=8)
        padded_mask, _ = pad_to_multiple(work_mask, multiple=8)
        img_t, mask_t = _to_lama_tensors(padded_rgb, padded_mask, device)
        model = self._ensure_loaded(device)

        with torch.no_grad():
            pred = cast(torch.Tensor, model(img_t, mask_t))
            out_hwc = pred.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()

        unpadded = unpad_image(np.asarray(out_hwc, dtype=np.float32), orig_hw)
        scaled = np.clip(unpadded * 255.0, 0.0, 255.0).round()
        return np.asarray(scaled, dtype=np.uint8)

    def inpaint(
        self,
        rgb: npt.NDArray[np.uint8],
        hole_mask: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> npt.NDArray[np.uint8]:
        """Inpaint masked background holes while preserving unmasked pixels.

        Args:
            rgb: Input RGB uint8 image of shape ``(H, W, 3)``.
            hole_mask: Binary uint8 mask of shape ``(H, W)`` where ``> 0``
                indicates pixels to inpaint.
            device: Target torch device for inference.

        Returns:
            Inpainted RGB uint8 image of shape ``(H, W, 3)``.
        """
        if not np.any(hole_mask > 0):
            return rgb.copy()

        height, width = rgb.shape[:2]
        work_rgb, work_mask = _resize_for_work(rgb, hole_mask)
        inpainted_work = self._run_model(work_rgb, work_mask, device)
        if inpainted_work.shape[:2] != (height, width):
            inpainted_full = np.asarray(
                cv2.resize(
                    inpainted_work,
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.uint8,
            )
        else:
            inpainted_full = inpainted_work

        result = rgb.copy()
        mask_bool = hole_mask > 0
        result[mask_bool] = inpainted_full[mask_bool]
        return result

    def unload(self) -> None:
        """Offload model weights to CPU and clear CUDA cache."""
        if self._model is not None:
            self._model.to("cpu")
            self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
