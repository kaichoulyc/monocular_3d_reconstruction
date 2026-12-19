"""Instance segmentation, filtering, and depth ordering for scene objects."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

MASK2FORMER_MODEL_ID = "facebook/mask2former-swin-large-coco-instance"
DEFAULT_VEHICLE_CLASSES: tuple[str, ...] = (
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
)
_MIN_DEPTH = 1e-4
_MIN_DEPTH_PIXELS = 16


@dataclass(frozen=True)
class SegmentConfig:
    """Filtering and ranking configuration for instance selection.

    Attributes:
        classes: Allowed COCO label names (lowercased for matching).
        min_score: Minimum detector confidence threshold in ``[0, 1]``.
        min_bbox_px: Minimum long-side bounding box dimension in pixels.
        max_objects: Maximum number of foreground objects to keep.
        min_area_ratio: Minimum mask area fraction relative to full image.
    """

    classes: tuple[str, ...] = DEFAULT_VEHICLE_CLASSES
    min_score: float = 0.55
    min_bbox_px: int = 48
    max_objects: int = 8
    min_area_ratio: float = 0.0008


@dataclass(frozen=True)
class DetectedObject:
    """Single detected object mask and metric depth summary."""

    object_id: str
    label: str
    score: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: npt.NDArray[np.uint8]
    area_px: int
    median_depth_m: float


def _mask_bbox(
    binary: npt.NDArray[np.bool_],
) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _build_detected(
    object_id: str,
    label: str,
    score: float,
    mask_u8: npt.NDArray[np.uint8],
) -> DetectedObject | None:
    binary = mask_u8 >= 128
    bbox = _mask_bbox(binary)
    if bbox is None:
        return None
    clean_u8 = (binary.astype(np.uint8) * 255).copy()
    return DetectedObject(
        object_id=object_id,
        label=label,
        score=float(score),
        bbox_xyxy=bbox,
        mask=clean_u8,
        area_px=int(np.count_nonzero(binary)),
        median_depth_m=0.0,
    )


def _passes_size_filter(
    obj: DetectedObject, image_hw: tuple[int, int], config: SegmentConfig
) -> bool:
    height, width = image_hw
    x0, y0, x1, y1 = obj.bbox_xyxy
    bw, bh = x1 - x0, y1 - y0
    min_short = max(16, config.min_bbox_px // 2)
    min_area = max(64, int(height * width * config.min_area_ratio))
    return (
        max(bw, bh) >= config.min_bbox_px
        and min(bw, bh) >= min_short
        and obj.area_px >= min_area
    )


def _object_median_depth(
    mask_u8: npt.NDArray[np.uint8],
    points_3d: npt.NDArray[np.float32],
) -> float | None:
    z = points_3d[..., 2]
    valid = (mask_u8 >= 128) & np.isfinite(z) & (z > _MIN_DEPTH)
    if int(np.count_nonzero(valid)) < _MIN_DEPTH_PIXELS:
        return None
    return float(np.median(z[valid]))


def _resolve_overlaps_and_occluders(
    ordered: Sequence[DetectedObject],
    image_hw: tuple[int, int],
) -> tuple[list[DetectedObject], list[npt.NDArray[np.bool_]]]:
    claimed = np.zeros(image_hw, dtype=np.bool_)
    resolved: list[DetectedObject] = []
    occluders: list[npt.NDArray[np.bool_]] = []
    for idx, obj in enumerate(ordered):
        occluders.append(claimed.copy())
        own_bin = (obj.mask >= 128) & ~claimed
        bbox = _mask_bbox(own_bin)
        if bbox is None:
            continue
        area = int(np.count_nonzero(own_bin))
        if area < _MIN_DEPTH_PIXELS:
            continue
        clean_label = obj.label.replace(" ", "_").lower()
        new_id = f"obj_{idx:02d}_{clean_label}"
        resolved.append(
            replace(
                obj,
                object_id=new_id,
                mask=(own_bin.astype(np.uint8) * 255),
                bbox_xyxy=bbox,
                area_px=area,
            )
        )
        claimed |= own_bin
    return resolved, occluders[: len(resolved)]


def filter_and_order_objects(
    raw_objects: Sequence[DetectedObject],
    points_3d: npt.NDArray[np.float32],
    config: SegmentConfig,
) -> tuple[list[DetectedObject], list[npt.NDArray[np.bool_]]]:
    """Filter detections by size/depth, rank prominently, and sort near-to-far.

    Args:
        raw_objects: Candidate instance masks aligned to ``points_3d``.
        points_3d: Metric OpenCV ``(H, W, 3)`` pointmap.
        config: Size, count, and area ratio filtering settings.

    Returns:
        Tuple ``(ordered_objects, occluder_masks)`` sorted front-to-back where
        ``occluder_masks[i]`` marks pixels owned by closer objects ``j < i``.
    """
    height, width = points_3d.shape[:2]
    candidates: list[DetectedObject] = []
    for obj in raw_objects:
        if not _passes_size_filter(obj, (height, width), config):
            continue
        med_z = _object_median_depth(obj.mask, points_3d)
        if med_z is None:
            continue
        candidates.append(replace(obj, median_depth_m=med_z))
    candidates.sort(
        key=lambda item: item.area_px / max(item.median_depth_m, 0.5),
        reverse=True,
    )
    selected = candidates[: max(0, config.max_objects)]
    selected.sort(key=lambda item: item.median_depth_m)
    return _resolve_overlaps_and_occluders(selected, (height, width))


def load_custom_masks(
    masks_dir: Path, image_hw: tuple[int, int]
) -> list[DetectedObject]:
    """Load user-curated binary PNG masks from ``masks_dir``.

    Args:
        masks_dir: Directory containing single-object binary PNG masks.
        image_hw: Target ``(height, width)`` to resize masks onto.

    Returns:
        List of ``DetectedObject`` entries sorted by filename stem.
    """
    height, width = image_hw
    results: list[DetectedObject] = []
    for path in sorted(masks_dir.glob("*.png")):
        with Image.open(path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
        if gray.shape[:2] != (height, width):
            gray = np.asarray(
                cv2.resize(
                    gray, (width, height), interpolation=cv2.INTER_NEAREST
                ),
                dtype=np.uint8,
            )
        obj = _build_detected(path.stem, "custom", 1.0, gray)
        if obj is not None:
            results.append(obj)
    return results


def _decode_mask2former_outputs(
    result: dict[str, Any],  # Hugging Face post_process dict is untyped.
    id2label: dict[int, str],
    allowed: set[str],
) -> list[DetectedObject]:
    seg_map = result["segmentation"].detach().cpu().numpy()
    segments_info = result.get("segments_info", [])
    detections: list[DetectedObject] = []
    for info in segments_info:
        label_id = int(info["label_id"])
        label = id2label.get(label_id, str(label_id)).lower()
        if allowed and label not in allowed:
            continue
        seg_id = int(info["id"])
        mask_u8 = (seg_map == seg_id).astype(np.uint8) * 255
        det = _build_detected(
            f"raw_{seg_id:03d}_{label}",
            label,
            float(info.get("score", 1.0)),
            mask_u8,
        )
        if det is not None:
            detections.append(det)
    return detections


class Mask2FormerSegmenter:
    """Lazy-loading Mask2Former COCO instance segmentation wrapper."""

    def __init__(self, model_id: str = MASK2FORMER_MODEL_ID) -> None:
        """Initialize the segmenter without downloading or loading weights."""
        self._model_id = model_id
        self._processor: Any = None  # transformers lacks strict stubs.
        self._model: Any = None  # transformers lacks strict stubs.

    def _ensure_loaded(self, device: torch.device) -> tuple[Any, Any]:
        if self._model is None or self._processor is None:
            from transformers import (
                AutoImageProcessor,
                Mask2FormerForUniversalSegmentation,
            )

            proc_cls: Any = AutoImageProcessor  # untyped transformers API.
            self._processor = proc_cls.from_pretrained(self._model_id)
            self._model = Mask2FormerForUniversalSegmentation.from_pretrained(
                self._model_id
            )
            self._model.eval()
        self._model.to(device)
        return self._processor, self._model

    @torch.inference_mode()
    def predict(
        self,
        rgb: npt.NDArray[np.uint8],
        config: SegmentConfig,
        device: torch.device,
    ) -> list[DetectedObject]:
        """Run instance segmentation and filter by allowed class names."""
        processor, model = self._ensure_loaded(device)
        pil_img = Image.fromarray(rgb)
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in inputs.items()
        }
        outputs = model(**inputs)
        height, width = rgb.shape[:2]
        processed = processor.post_process_instance_segmentation(
            outputs,
            threshold=config.min_score,
            target_sizes=[(height, width)],
        )[0]
        raw_map = cast(dict[Any, str], model.config.id2label)
        id2label = {int(k): str(v) for k, v in raw_map.items()}
        allowed = {name.strip().lower() for name in config.classes if name}
        return _decode_mask2former_outputs(processed, id2label, allowed)

    def unload(self) -> None:
        """Release model weights from memory and clear CUDA cache."""
        self._model = None
        self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "DEFAULT_VEHICLE_CLASSES",
    "MASK2FORMER_MODEL_ID",
    "DetectedObject",
    "Mask2FormerSegmenter",
    "SegmentConfig",
    "filter_and_order_objects",
    "load_custom_masks",
]
