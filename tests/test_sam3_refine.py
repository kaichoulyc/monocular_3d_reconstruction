"""Unit tests for SAM 3 point/concept mask refinement and BiRefNet load."""

from __future__ import annotations

import io
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from splat_studio.layered import matting
from splat_studio.layered.sam3_refine import (
    MAX_POINTS,
    MAX_TEXT_INSTANCES,
    Sam3AuthError,
    Sam3Refiner,
    SamPointPrompt,
    _clean_sam_binary_mask,
    resolve_sam3_model_ref,
    sam3_status,
)


def _write_rgb_png(path: Path, width: int = 32, height: int = 24) -> None:
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_sam_point_prompt_validation() -> None:
    """Verify SamPointPrompt rejects empty, mismatched, or invalid prompts."""
    ok = SamPointPrompt(points=((1.0, 2.0), (5.0, 6.0)), labels=(1, 0))
    assert len(ok.points) == 2

    with pytest.raises(ValueError, match="at least one"):
        SamPointPrompt(points=(), labels=())

    with pytest.raises(ValueError, match="Too many"):
        SamPointPrompt(
            points=tuple((float(i), 0.0) for i in range(MAX_POINTS + 1)),
            labels=tuple(1 for _ in range(MAX_POINTS + 1)),
        )

    with pytest.raises(ValueError, match="equal length"):
        SamPointPrompt(points=((1.0, 2.0),), labels=(1, 0))

    with pytest.raises(ValueError, match="finite"):
        SamPointPrompt(points=((float("nan"), 2.0),), labels=(1,))

    with pytest.raises(ValueError, match="0 or 1"):
        SamPointPrompt(points=((1.0, 2.0),), labels=(2,))


def test_sam3_status_and_resolve_env_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sam3_status respects SPLAT_SAM3_DIR, token, and cache."""
    missing = tmp_path / "does-not-exist"
    monkeypatch.setenv("SPLAT_SAM3_DIR", str(missing))
    avail, detail = sam3_status()
    assert avail is False
    assert detail is not None and "does not exist" in detail
    with pytest.raises(Sam3AuthError):
        resolve_sam3_model_ref()

    local_dir = tmp_path / "sam3_local"
    local_dir.mkdir()
    monkeypatch.setenv("SPLAT_SAM3_DIR", str(local_dir))
    avail, detail = sam3_status()
    assert avail is True
    assert detail is None
    assert resolve_sam3_model_ref() == str(local_dir)

    monkeypatch.delenv("SPLAT_SAM3_DIR")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    assert sam3_status() == (True, None)

    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(
        "splat_studio.layered.sam3_refine._is_cached_on_disk",
        lambda repo_id: False,
    )
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    avail, detail = sam3_status()
    assert avail is False
    assert detail is not None and "facebook/sam3" in detail


class _FakeTrackerProcessor:
    def __call__(
        self,
        images: Any = None,
        input_points: Any = None,
        input_labels: Any = None,
        original_sizes: Any = None,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        del return_tensors
        if images is not None:
            w, h = images.size
            return {
                "pixel_values": torch.zeros(1, 3, 16, 16),
                "original_sizes": torch.tensor([[h, w]], dtype=torch.int64),
            }
        pts = torch.tensor(input_points, dtype=torch.float32)
        lbls = torch.tensor(input_labels, dtype=torch.int64)
        return {
            "input_points": pts,
            "input_labels": lbls,
            "original_sizes": original_sizes,
        }

    def post_process_masks(
        self,
        masks: torch.Tensor,
        original_sizes: torch.Tensor,
        mask_threshold: float = 0.0,
        binarize: bool = True,
    ) -> list[torch.Tensor]:
        del mask_threshold, binarize
        h = int(original_sizes[0, 0].item())
        w = int(original_sizes[0, 1].item())
        resized = torch.nn.functional.interpolate(
            masks[0], size=(h, w), mode="bilinear", align_corners=False
        )
        return [resized]


class _FakeTrackerModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_calls = 0
        self.forward_calls = 0
        self.multimask_flags: list[bool] = []

    def get_image_embeddings(
        self, pixel_values: torch.Tensor
    ) -> list[torch.Tensor]:
        del pixel_values
        self.embed_calls += 1
        return [torch.zeros(1, 4, 4, 4)]

    def forward(
        self,
        image_embeddings: Any = None,
        input_points: torch.Tensor | None = None,
        input_labels: torch.Tensor | None = None,
        multimask_output: bool = True,
    ) -> types.SimpleNamespace:
        del image_embeddings, input_points, input_labels
        self.forward_calls += 1
        self.multimask_flags.append(multimask_output)
        n_masks = 3 if multimask_output else 1
        # Weak +/-0.4 logits verify binarization yields solid 255/0 masks.
        pred = torch.full((1, 1, n_masks, 8, 8), -0.4)
        pred[0, 0, -1, 2:6, 2:6] = 0.4
        scores = (
            torch.tensor([[[0.2, 0.4, 0.92]]])
            if multimask_output
            else torch.tensor([[[0.88]]])
        )
        return types.SimpleNamespace(pred_masks=pred, iou_scores=scores)


def test_refiner_caches_tracker_embeddings_and_invalidates(
    tmp_path: Path,
) -> None:
    """Verify point clicks reuse cached embeddings until cleared/unloaded."""
    src = tmp_path / "photo.png"
    _write_rgb_png(src, width=32, height=24)

    refiner = Sam3Refiner()
    fake_model = _FakeTrackerModel()
    refiner._tracker_model = fake_model
    refiner._tracker_processor = _FakeTrackerProcessor()

    dev = torch.device("cpu")
    res1 = refiner.predict_points(
        "job1", src, SamPointPrompt(((10.0, 10.0),), (1,)), dev
    )
    assert fake_model.embed_calls == 1
    assert abs(res1.iou_score - 0.92) < 1e-4

    with Image.open(io.BytesIO(res1.mask_png)) as img:
        assert img.mode == "L"
        assert img.size == (32, 24)
        arr = np.asarray(img, dtype=np.uint8)
        assert set(np.unique(arr).tolist()) == {0, 255}

    # Second click on same job hits embedding cache and keeps multimask=True.
    res2 = refiner.predict_points(
        "job1", src, SamPointPrompt(((10.0, 10.0), (15.0, 12.0)), (1, 0)), dev
    )
    assert fake_model.embed_calls == 1
    assert fake_model.forward_calls == 2
    assert fake_model.multimask_flags == [True, True]
    assert abs(res2.iou_score - 0.92) < 1e-4

    # Clearing job cache forces re-encoding on the next click.
    refiner.clear_job_cache("job1")
    refiner.predict_points(
        "job1", src, SamPointPrompt(((10.0, 10.0),), (1,)), dev
    )
    assert fake_model.embed_calls == 2

    refiner.unload()
    assert refiner._tracker_model is None
    assert refiner._embed_cache is None


class _FakeConceptProcessor:
    def __init__(self, count: int) -> None:
        self._count = count

    def __call__(
        self, images: Any, text: str, return_tensors: str = "pt"
    ) -> dict[str, Any]:
        del images, text, return_tensors
        return {"pixel_values": torch.zeros(1, 3, 16, 16)}

    def post_process_instance_segmentation(
        self,
        outputs: Any,
        threshold: float = 0.3,
        mask_threshold: float = 0.5,
        target_sizes: list[tuple[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        del outputs, threshold, mask_threshold
        assert target_sizes is not None
        h, w = target_sizes[0]
        masks = torch.zeros(self._count, h, w, dtype=torch.bool)
        scores = torch.zeros(self._count, dtype=torch.float32)
        boxes = torch.zeros(self._count, 4, dtype=torch.float32)
        for i in range(self._count):
            # Leave last mask empty to verify empty-mask filtering.
            if i != self._count - 1:
                masks[i, 2:6, 2:6] = True
            scores[i] = float(i) / float(max(1, self._count))
            boxes[i] = torch.tensor([2.0, 2.0, 6.0, 6.0])
        return [{"masks": masks, "scores": scores, "boxes": boxes}]


class _FakeConceptModel(torch.nn.Module):
    def forward(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {}


def test_refiner_predict_text_sorts_filters_and_caps(tmp_path: Path) -> None:
    """Verify concept segmentation sorts by score, skips empty, and caps."""
    src = tmp_path / "photo.png"
    _write_rgb_png(src, width=24, height=16)

    refiner = Sam3Refiner()
    refiner._concept_model = _FakeConceptModel()
    refiner._concept_processor = _FakeConceptProcessor(MAX_TEXT_INSTANCES + 5)

    dev = torch.device("cpu")
    instances = refiner.predict_text(src, "person", 0.45, dev)
    assert len(instances) == MAX_TEXT_INSTANCES
    scores = [inst.score for inst in instances]
    assert scores == sorted(scores, reverse=True)
    assert [inst.index for inst in instances] == list(range(len(instances)))
    assert all(inst.area_fraction > 0.0 for inst in instances)

    with pytest.raises(ValueError, match="between 1 and"):
        refiner.predict_text(src, "   ", 0.45, dev)
    with pytest.raises(ValueError, match="threshold"):
        refiner.predict_text(src, "person", 0.99, dev)


def test_birefnet_loader_passes_low_cpu_mem_usage_false_and_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BiRefNet loader avoids v5 meta-tensor and fp16 mismatch issues."""
    seen_kwargs: dict[str, Any] = {}

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 1, 1).half()

    def fake_from_pretrained(model_id: str, **kwargs: Any) -> _DummyModel:
        seen_kwargs["model_id"] = model_id
        seen_kwargs.update(kwargs)
        return _DummyModel()

    monkeypatch.setattr(
        "splat_studio.layered.matting.AutoModelForImageSegmentation.from_pretrained",
        fake_from_pretrained,
    )
    wrapper = matting.SubjectMattingModel()
    loaded = wrapper._ensure_loaded(torch.device("cpu"))
    assert seen_kwargs["trust_remote_code"] is True
    assert seen_kwargs["low_cpu_mem_usage"] is False
    assert next(loaded.parameters()).dtype == torch.float32


def test_clean_sam_mask_fills_pinholes_and_respects_negative_points() -> None:
    """Verify small pinholes fill, sprinkles drop, and neg/large holes stay."""
    binary = np.zeros((200, 200), dtype=bool)
    binary[10:190, 10:190] = True  # 32,400 px foreground
    # Tiny 3x3 pinhole (9 px) -> must fill.
    binary[30:33, 30:33] = False
    # Tiny 2x2 isolated background sprinkle (4 px) -> must remove.
    binary[2:4, 2:4] = True
    # Small 4x4 interior hole with a negative Trim point -> must stay 0.
    binary[50:54, 50:54] = False
    # Large 30x30 interior gap (900 px > 0.5% of 32k) -> must stay 0.
    binary[100:130, 100:130] = False

    cleaned = _clean_sam_binary_mask(binary, negative_points=((52.0, 52.0),))
    assert set(np.unique(cleaned).tolist()) == {0, 255}
    assert int(cleaned[31, 31]) == 255
    assert int(cleaned[2, 2]) == 0
    assert int(cleaned[52, 52]) == 0
    assert int(cleaned[115, 115]) == 0
