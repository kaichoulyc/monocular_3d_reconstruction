"""Mask post-processing and BiRefNet subject matting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModelForImageSegmentation

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _to_float_mask(mask: npt.NDArray[np.generic]) -> npt.NDArray[np.float32]:
    arr = np.asarray(mask, dtype=np.float32)
    if np.issubdtype(mask.dtype, np.integer) or (
        arr.size > 0 and float(arr.max()) > 1.0
    ):
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


@dataclass(frozen=True)
class MaskSettings:
    """User-adjustable mask refinement and layering parameters.

    Attributes:
        edge_grow: Morphological dilation (>0) or erosion (<0) in pixels,
            clamped to [-10, 10].
        edge_feather: Gaussian blur radius in pixels, clamped to [0, 10].
        inpaint_bg: Whether to run LaMa inpainting on the subject hole.
        push_bg_behind: Whether to push close background splats behind the
            subject and serialize background before foreground.
        bg_model: Background 3D model (``"moge"`` or ``"sharp"``).
    """

    edge_grow: int = 0
    edge_feather: int = 1
    inpaint_bg: bool = True
    push_bg_behind: bool = True
    bg_model: str = "moge"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "edge_grow", _clamp_int(self.edge_grow, -10, 10)
        )
        object.__setattr__(
            self, "edge_feather", _clamp_int(self.edge_feather, 0, 10)
        )
        if self.bg_model not in {"moge", "sharp"}:
            raise ValueError("bg_model must be 'moge' or 'sharp'.")


def _apply_morph(
    arr: npt.NDArray[np.float32], edge_grow: int
) -> npt.NDArray[np.float32]:
    if edge_grow == 0:
        return arr
    ksize = 2 * abs(edge_grow) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if edge_grow > 0:
        return np.asarray(
            cv2.dilate(arr, kernel, iterations=1), dtype=np.float32
        )
    return np.asarray(cv2.erode(arr, kernel, iterations=1), dtype=np.float32)


def postprocess_mask(
    mask: npt.NDArray[np.generic],
    settings: MaskSettings,
) -> npt.NDArray[np.float32]:
    """Apply morphological grow/shrink and Gaussian feathering to a mask.

    Args:
        mask: 2D mask array (uint8 [0, 255] or float [0.0, 1.0]).
        settings: Clamped grow and feather settings.

    Returns:
        Float32 mask array of shape (H, W) with values in [0.0, 1.0].
    """
    result = _apply_morph(_to_float_mask(mask), settings.edge_grow)

    if settings.edge_feather > 0:
        ksize = 2 * settings.edge_feather + 1
        result = np.asarray(
            cv2.GaussianBlur(result, (ksize, ksize), sigmaX=0.0),
            dtype=np.float32,
        )

    return np.clip(result, 0.0, 1.0).astype(np.float32)


def dilate_inpaint_mask(
    alpha: npt.NDArray[np.generic],
) -> npt.NDArray[np.uint8]:
    """Build a dilated binary inpainting mask from a soft alpha matte.

    Dilates ``alpha > 0.05`` by ``clamp(round(max(H, W) * 0.01), 8, 32)`` px.

    Args:
        alpha: 2D alpha matte (float [0.0, 1.0] or uint8 [0, 255]).

    Returns:
        Uint8 binary mask of shape (H, W) with values in {0, 255}.
    """
    alpha_f = _to_float_mask(alpha)
    binary = (alpha_f > 0.05).astype(np.uint8) * 255
    height, width = binary.shape[:2]
    radius = _clamp_int(round(max(height, width) * 0.01), 8, 32)
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return dilated.astype(np.uint8)


def compute_coverage(mask: npt.NDArray[np.generic]) -> float:
    """Compute foreground coverage fraction in [0.0, 1.0].

    Args:
        mask: 2D mask array (uint8 or float).

    Returns:
        Fraction of pixels with normalized alpha > 0.5.
    """
    if mask.size == 0:
        return 0.0
    norm = _to_float_mask(mask)
    return float(np.mean(norm > 0.5))


def is_no_subject(mask: npt.NDArray[np.generic]) -> bool:
    """Return True if mask coverage indicates no distinct subject.

    Args:
        mask: 2D mask array (uint8 or float).

    Returns:
        True when coverage is below 1% or above 95%.
    """
    coverage = compute_coverage(mask)
    return coverage < 0.01 or coverage > 0.95


def _prepare_birefnet_input(
    rgb: npt.NDArray[np.uint8],
    size: int,
    device: torch.device,
) -> torch.Tensor:
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    norm = resized.astype(np.float32) / 255.0
    norm = (norm - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(norm, (2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


class SubjectMattingModel:
    """Lazy-loading BiRefNet wrapper for high-resolution subject matting."""

    MODEL_ID = "ZhengPeng7/BiRefNet"
    INPUT_SIZE = 1024

    def __init__(self, model_id: str = MODEL_ID) -> None:
        """Initialize the matting model wrapper without loading weights."""
        self._model_id = model_id
        self._model: torch.nn.Module | None = None

    def _ensure_loaded(self, device: torch.device) -> torch.nn.Module:
        if self._model is None:
            loaded = AutoModelForImageSegmentation.from_pretrained(
                self._model_id,
                trust_remote_code=True,
            )
            model = cast(torch.nn.Module, loaded)
            model.eval()
            self._model = model
        self._model.to(device)
        return self._model

    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        device: torch.device,
    ) -> npt.NDArray[np.uint8]:
        """Predict an alpha matte for an RGB image.

        Args:
            rgb: Input RGB uint8 array of shape (H, W, 3).
            device: Target torch device for inference.

        Returns:
            Uint8 alpha matte of shape (H, W) with values in [0, 255].
        """
        height, width = rgb.shape[:2]
        model = self._ensure_loaded(device)
        tensor = _prepare_birefnet_input(rgb, self.INPUT_SIZE, device)

        with torch.no_grad():
            outputs = model(tensor)
            logits_raw = (
                outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
            )
            logits = cast(torch.Tensor, logits_raw)
            prob_np = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
            prob = np.asarray(prob_np, dtype=np.float32)

        resized = np.asarray(
            cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
        scaled = np.clip(resized * 255.0, 0.0, 255.0).round()
        return np.asarray(scaled, dtype=np.uint8)

    def unload(self) -> None:
        """Offload model weights to CPU and clear CUDA cache."""
        if self._model is not None:
            self._model.to("cpu")
            self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
