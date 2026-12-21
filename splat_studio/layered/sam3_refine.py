"""Interactive SAM 3 multi-point and concept/instance mask refinement."""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from scipy import ndimage

from splat_studio.model import read_image

SAM3_MODEL_ID: str = "facebook/sam3"
MAX_POINTS: int = 64
MAX_TEXT_LEN: int = 120
MAX_TEXT_INSTANCES: int = 20
DEFAULT_TEXT_THRESHOLD: float = 0.45
_MAX_HOLE_FRACTION: float = 0.005
_MIN_HOLE_PX: int = 64
_MIN_SPRINKLE_PX: int = 64

_AUTH_HINT = (
    "Missing Hugging Face access for facebook/sam3. "
    "Accept the SAM License on Hugging Face and set HF_TOKEN, "
    "run `hf auth login`, or set SPLAT_SAM3_DIR."
)


class Sam3AuthError(ValueError):
    """Raised when gated SAM 3 weights or local files are unavailable."""


@dataclass(frozen=True)
class SamPointPrompt:
    """Validated cumulative point prompt for SAM 3 tracker refinement.

    Attributes:
        points: Sequence of ``(x, y)`` coordinates in original image pixels.
        labels: Matching labels (``1`` = include/FG, ``0`` = exclude/BG).
    """

    points: tuple[tuple[float, float], ...]
    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("Provide at least one point prompt.")
        if len(self.points) > MAX_POINTS:
            raise ValueError(f"Too many points (max {MAX_POINTS}).")
        if len(self.points) != len(self.labels):
            raise ValueError("points and labels must have equal length.")
        for x, y in self.points:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Point coordinates must be finite numbers.")
        for label in self.labels:
            if label not in (0, 1):
                raise ValueError("Point labels must be 0 or 1.")


@dataclass(frozen=True)
class SamPointResult:
    """Encoded grayscale alpha mask and IoU score from point refinement."""

    mask_png: bytes
    iou_score: float


@dataclass(frozen=True)
class SamTextInstance:
    """Single detected instance from SAM 3 concept/text segmentation."""

    index: int
    score: float
    bbox: tuple[int, int, int, int]
    area_fraction: float
    mask_png: bytes


@dataclass
class _CachedEmbedding:
    """Cached Sam3TrackerModel image embeddings for a paused job photo."""

    job_id: str
    source_key: tuple[str, int, int]
    width: int
    height: int
    original_sizes: Any
    image_embeddings: Any


def resolve_sam3_model_ref() -> str:
    """Resolve the local SAM 3 directory or Hugging Face repo identifier.

    Returns:
        Path string from ``SPLAT_SAM3_DIR`` if configured, else
        ``SPLAT_SAM3_MODEL`` or ``"facebook/sam3"``.

    Raises:
        Sam3AuthError: If ``SPLAT_SAM3_DIR`` is set to a missing directory.
    """
    local_dir = os.environ.get("SPLAT_SAM3_DIR", "").strip()
    if local_dir:
        path = Path(local_dir)
        if not path.is_dir():
            raise Sam3AuthError(f"SPLAT_SAM3_DIR does not exist: {local_dir}")
        return str(path)
    override = os.environ.get("SPLAT_SAM3_MODEL", "").strip()
    return override or SAM3_MODEL_ID


def _is_cached_on_disk(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id, "config.json")
        return isinstance(cached, str) and Path(cached).is_file()
    except (ImportError, OSError, ValueError):
        return False


def _has_hf_token() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    try:
        from huggingface_hub import get_token

        return bool(get_token())
    except (ImportError, OSError):
        return False


def sam3_status() -> tuple[bool, str | None]:
    """Check whether SAM 3 refinement can run without downloading weights.

    Returns:
        Tuple ``(available, detail)``. ``detail`` is ``None`` when available.
    """
    try:
        from transformers import (
            Sam3Model,
            Sam3Processor,
            Sam3TrackerModel,
            Sam3TrackerProcessor,
        )

        _ = (Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor)
    except ImportError:
        return (
            False,
            "Installed transformers package does not include SAM 3 support.",
        )

    local_dir = os.environ.get("SPLAT_SAM3_DIR", "").strip()
    if local_dir:
        if Path(local_dir).is_dir():
            return True, None
        return False, f"SPLAT_SAM3_DIR does not exist: {local_dir}"

    repo_id = os.environ.get("SPLAT_SAM3_MODEL", "").strip() or SAM3_MODEL_ID
    if _is_cached_on_disk(repo_id) or _has_hf_token():
        return True, None
    return False, _AUTH_HINT


def _source_cache_key(source: Path) -> tuple[str, int, int]:
    stat = source.stat()
    return (str(source.resolve()), stat.st_mtime_ns, stat.st_size)


def _encode_alpha_png(alpha_u8: npt.NDArray[np.uint8]) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(alpha_u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _protected_hole_labels(
    labeled: npt.NDArray[np.int32],
    negative_points: tuple[tuple[float, float], ...],
) -> set[int]:
    height, width = labeled.shape[:2]
    protected: set[int] = set()
    for x, y in negative_points:
        ix = max(0, min(width - 1, round(x)))
        iy = max(0, min(height - 1, round(y)))
        label_id = int(labeled[iy, ix])
        if label_id > 0:
            protected.add(label_id)
    return protected


def _fill_small_holes(
    fg: npt.NDArray[np.bool_],
    fg_px: int,
    negative_points: tuple[tuple[float, float], ...],
) -> npt.NDArray[np.bool_]:
    filled = np.asarray(ndimage.binary_fill_holes(fg), dtype=bool)
    holes = filled & (~fg)
    labeled_raw, n_holes = ndimage.label(holes)
    if n_holes == 0:
        return fg
    labeled = np.asarray(labeled_raw, dtype=np.int32)
    max_hole_px = max(_MIN_HOLE_PX, round(fg_px * _MAX_HOLE_FRACTION))
    counts = np.bincount(labeled.ravel())
    small = counts <= max_hole_px
    small[0] = False
    for prot_id in _protected_hole_labels(labeled, negative_points):
        small[prot_id] = False
    return np.asarray(fg | small[labeled], dtype=bool)


def _drop_tiny_sprinkles(
    fg: npt.NDArray[np.bool_], fg_px: int
) -> npt.NDArray[np.bool_]:
    labeled_raw, n_comp = ndimage.label(fg)
    if n_comp <= 1:
        return fg
    labeled = np.asarray(labeled_raw, dtype=np.int32)
    counts = np.bincount(labeled.ravel())
    min_island = min(_MIN_SPRINKLE_PX, max(1, fg_px // 20))
    keep = counts >= min_island
    keep[0] = False
    if not bool(keep.any()):
        return fg
    return np.asarray(keep[labeled], dtype=bool)


def _clean_sam_binary_mask(
    binary: npt.NDArray[np.bool_],
    negative_points: tuple[tuple[float, float], ...] = (),
) -> npt.NDArray[np.uint8]:
    fg = np.asarray(binary, dtype=bool)
    fg_px = int(np.count_nonzero(fg))
    if fg_px == 0:
        return np.zeros(fg.shape, dtype=np.uint8)
    fg = _fill_small_holes(fg, fg_px, negative_points)
    fg = _drop_tiny_sprinkles(fg, int(np.count_nonzero(fg)))
    return np.where(fg, 255, 0).astype(np.uint8)


def _clamp_prompt_points(
    prompt: SamPointPrompt, width: int, height: int
) -> tuple[list[list[list[list[float]]]], list[list[list[int]]]]:
    max_x = max(0.0, float(width - 1))
    max_y = max(0.0, float(height - 1))
    pts = [
        [max(0.0, min(max_x, x)), max(0.0, min(max_y, y))]
        for x, y in prompt.points
    ]
    return [[pts]], [[list(prompt.labels)]]


def _select_best_mask_index(
    iou_scores: torch.Tensor, num_masks: int
) -> tuple[int, float]:
    scores = iou_scores.detach().float().reshape(-1)
    if scores.numel() == 0:
        return 0, 0.0
    limit = min(int(scores.numel()), num_masks)
    best_idx = int(torch.argmax(scores[:limit]).item())
    best_score = float(scores[best_idx].item())
    return best_idx, best_score


def _extract_instance_list(
    result: dict[str, Any], width: int, height: int
) -> list[SamTextInstance]:
    masks_raw = result.get("masks")
    scores_raw = result.get("scores")
    boxes_raw = result.get("boxes")
    if masks_raw is None or scores_raw is None:
        return []

    masks_t = torch.as_tensor(masks_raw)
    scores_t = torch.as_tensor(scores_raw).detach().float().reshape(-1)
    if masks_t.ndim == 2:
        masks_t = masks_t.unsqueeze(0)
    if masks_t.shape[0] == 0:
        return []

    order = torch.argsort(scores_t, descending=True).tolist()
    boxes_np = (
        torch.as_tensor(boxes_raw).detach().float().cpu().numpy()
        if boxes_raw is not None
        else np.zeros((masks_t.shape[0], 4), dtype=np.float32)
    )
    total_px = float(max(1, width * height))
    instances: list[SamTextInstance] = []
    for raw_idx in order:
        if len(instances) >= MAX_TEXT_INSTANCES:
            break
        mask_arr = (
            masks_t[raw_idx].detach().cpu().numpy() > 0.5
            if masks_t[raw_idx].dtype.is_floating_point
            else masks_t[raw_idx].detach().cpu().numpy().astype(bool)
        )
        fg_count = int(np.count_nonzero(mask_arr))
        if fg_count == 0:
            continue
        box = boxes_np[raw_idx]
        bbox = (
            round(float(box[0])),
            round(float(box[1])),
            round(float(box[2])),
            round(float(box[3])),
        )
        alpha_u8 = _clean_sam_binary_mask(mask_arr)
        instances.append(
            SamTextInstance(
                index=len(instances),
                score=float(scores_t[raw_idx].item()),
                bbox=bbox,
                area_fraction=fg_count / total_px,
                mask_png=_encode_alpha_png(alpha_u8),
            )
        )
    return instances


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Sam3Refiner:
    """Lazy-loading SAM 3 wrapper for point and text mask refinement.

    Holds at most one SAM 3 model (``Sam3TrackerModel`` or ``Sam3Model``) on
    the compute device at a time to bound VRAM usage.
    """

    def __init__(self) -> None:
        """Initialize the refiner without loading model weights."""
        self._tracker_model: Any = None  # transformers lacks strict stubs.
        self._tracker_processor: Any = None  # transformers lacks strict stubs.
        self._concept_model: Any = None  # transformers lacks strict stubs.
        self._concept_processor: Any = None  # transformers lacks strict stubs.
        self._embed_cache: _CachedEmbedding | None = None

    def _unload_tracker(self) -> None:
        self._embed_cache = None
        if self._tracker_model is not None:
            self._tracker_model.to("cpu")
            self._tracker_model = None
        self._tracker_processor = None
        _clear_cuda_cache()

    def _unload_concept(self) -> None:
        if self._concept_model is not None:
            self._concept_model.to("cpu")
            self._concept_model = None
        self._concept_processor = None
        _clear_cuda_cache()

    def _ensure_tracker(self, device: torch.device) -> tuple[Any, Any]:
        if self._tracker_model is not None:
            self._tracker_model.to(device)
            return self._tracker_processor, self._tracker_model

        self._unload_concept()
        model_ref = resolve_sam3_model_ref()
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        try:
            proc_cls: Any = Sam3TrackerProcessor  # untyped transformers API.
            model_cls: Any = Sam3TrackerModel  # untyped transformers API.
            self._tracker_processor = proc_cls.from_pretrained(model_ref)
            self._tracker_model = model_cls.from_pretrained(model_ref)
        except (OSError, ValueError) as exc:
            raise Sam3AuthError(_AUTH_HINT) from exc
        self._tracker_model.eval()
        self._tracker_model.to(device)
        return self._tracker_processor, self._tracker_model

    def _ensure_concept(self, device: torch.device) -> tuple[Any, Any]:
        if self._concept_model is not None:
            self._concept_model.to(device)
            return self._concept_processor, self._concept_model

        self._unload_tracker()
        model_ref = resolve_sam3_model_ref()
        from transformers import Sam3Model, Sam3Processor

        try:
            proc_cls: Any = Sam3Processor  # untyped transformers API.
            model_cls: Any = Sam3Model  # untyped transformers API.
            self._concept_processor = proc_cls.from_pretrained(model_ref)
            self._concept_model = model_cls.from_pretrained(model_ref)
        except (OSError, ValueError) as exc:
            raise Sam3AuthError(_AUTH_HINT) from exc
        self._concept_model.eval()
        self._concept_model.to(device)
        return self._concept_processor, self._concept_model

    def _get_or_encode_embedding(
        self,
        job_id: str,
        source: Path,
        device: torch.device,
    ) -> _CachedEmbedding:
        key = _source_cache_key(source)
        cache = self._embed_cache
        if (
            cache is not None
            and cache.job_id == job_id
            and cache.source_key == key
        ):
            return cache

        processor, model = self._ensure_tracker(device)
        rgb_raw, _ = read_image(source)
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
        height, width = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        img_inputs = processor(images=pil_img, return_tensors="pt")
        pixel_values = img_inputs["pixel_values"].to(device)
        with torch.inference_mode():
            embeddings = model.get_image_embeddings(pixel_values)
        cached = _CachedEmbedding(
            job_id=job_id,
            source_key=key,
            width=width,
            height=height,
            original_sizes=img_inputs["original_sizes"],
            image_embeddings=embeddings,
        )
        self._embed_cache = cached
        return cached

    def predict_points(
        self,
        job_id: str,
        source: Path,
        prompt: SamPointPrompt,
        device: torch.device,
    ) -> SamPointResult:
        """Predict a refined alpha mask from cumulative include/exclude points.

        Args:
            job_id: Job identifier used to cache image embeddings across clicks.
            source: Path to the original uploaded photograph.
            prompt: Validated cumulative ``(x, y)`` coordinates and labels.
            device: Target PyTorch compute device.

        Returns:
            ``SamPointResult`` with lossless grayscale PNG mask and IoU score.
        """
        processor, model = self._ensure_tracker(device)
        cached = self._get_or_encode_embedding(job_id, source, device)
        in_pts, in_lbls = _clamp_prompt_points(
            prompt, cached.width, cached.height
        )
        prompt_inputs = processor(
            images=None,
            input_points=in_pts,
            input_labels=in_lbls,
            original_sizes=cached.original_sizes,
            return_tensors="pt",
        )
        input_points = prompt_inputs["input_points"].to(device)
        input_labels = prompt_inputs["input_labels"].to(device)
        with torch.inference_mode():
            outputs = model(
                image_embeddings=cached.image_embeddings,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=True,
            )
            masks_list = processor.post_process_masks(
                outputs.pred_masks.detach().cpu(),
                cached.original_sizes,
                mask_threshold=0.0,
                binarize=True,
            )
        masks_tensor = cast(torch.Tensor, masks_list[0])
        if masks_tensor.ndim == 4:
            masks_tensor = masks_tensor[0]
        best_idx, best_iou = _select_best_mask_index(
            outputs.iou_scores, int(masks_tensor.shape[0])
        )
        raw_mask = masks_tensor[best_idx].detach().cpu().numpy()
        selected = (
            raw_mask > 0.0
            if np.issubdtype(raw_mask.dtype, np.floating)
            else raw_mask.astype(bool)
        )
        neg_pts = tuple(
            (pt[0], pt[1])
            for pt, lbl in zip(in_pts[0][0], in_lbls[0][0], strict=True)
            if lbl == 0
        )
        alpha_u8 = _clean_sam_binary_mask(selected, negative_points=neg_pts)
        return SamPointResult(
            mask_png=_encode_alpha_png(alpha_u8),
            iou_score=best_iou,
        )

    def predict_text(
        self,
        source: Path,
        text: str,
        threshold: float,
        device: torch.device,
    ) -> list[SamTextInstance]:
        """Detect and segment instances matching a short text concept prompt.

        Args:
            source: Path to the original uploaded photograph.
            text: Short noun phrase prompt (``1..120`` chars).
            threshold: Confidence score threshold in ``[0.05, 0.95]``.
            device: Target PyTorch compute device.

        Returns:
            List of up to ``MAX_TEXT_INSTANCES`` sorted by descending score.
        """
        prompt = text.strip()
        if not prompt or len(prompt) > MAX_TEXT_LEN:
            raise ValueError(
                f"Text prompt must be between 1 and {MAX_TEXT_LEN} characters."
            )
        if not (math.isfinite(threshold) and 0.05 <= threshold <= 0.95):
            raise ValueError("threshold must be between 0.05 and 0.95.")

        processor, model = self._ensure_concept(device)
        rgb_raw, _ = read_image(source)
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
        height, width = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)
        inputs = processor(images=pil_img, text=prompt, return_tensors="pt")
        inputs = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
        processed = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=0.5,
            target_sizes=[(height, width)],
        )[0]
        return _extract_instance_list(processed, width, height)

    def clear_job_cache(self, job_id: str) -> None:
        """Drop cached image embeddings belonging to ``job_id``."""
        if self._embed_cache is not None and self._embed_cache.job_id == job_id:
            self._embed_cache = None

    def unload(self) -> None:
        """Offload both SAM 3 models and clear cached embeddings and VRAM."""
        self._unload_tracker()
        self._unload_concept()
