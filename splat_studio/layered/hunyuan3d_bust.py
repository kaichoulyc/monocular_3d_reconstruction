"""Automatic head/neck/shoulders bust crop detection for dual-pass Hunyuan3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

_MAX_DET_EDGE = 1024.0
_MAX_FACE_FRAC = 0.28
_MIN_STANDING_ASPECT = 1.55
_CROP_PAD_FRAC = 0.08


@dataclass(frozen=True)
class BustCropRegion:
    """Cropped head/neck/shoulders region and seam markers in photo pixels."""

    crop_rgb: npt.NDArray[np.uint8]
    crop_mask: npt.NDArray[np.uint8]
    full_bust_mask: npt.NDArray[np.bool_]
    box_xyxy: tuple[int, int, int, int]
    face_box_xyxy: tuple[int, int, int, int]
    y_neck_px: int
    y_seam_px: int
    y_cut_px: int


def _haar_boxes(
    gray_s: npt.NDArray[np.uint8], xml_name: str, scale: float
) -> list[tuple[int, int, int, int]]:
    data_obj: Any = getattr(cv2, "data", None)
    base_dir = getattr(data_obj, "haarcascades", "") if data_obj else ""
    xml_path = Path(str(base_dir)) / xml_name
    if not xml_path.is_file():
        return []
    det = cv2.CascadeClassifier(str(xml_path))
    raw = det.detectMultiScale(
        gray_s, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24)
    )
    if len(raw) == 0:
        return []
    inv = 1.0 / max(scale, 1e-6)
    return [
        (int(x * inv), int(y * inv), int(w * inv), int(h * inv))
        for x, y, w, h in raw
    ]


def _pick_valid_face(
    boxes: list[tuple[int, int, int, int]],
    fg: npt.NDArray[np.bool_],
    subj_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    _, y0, _, y1 = subj_box
    subj_h = y1 - y0
    img_h, img_w = fg.shape
    candidates: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for fx, fy, fw, fh in boxes:
        cx = min(max(fx + fw // 2, 0), img_w - 1)
        cy = min(max(fy + fh // 2, 0), img_h - 1)
        valid_pos = bool(fg[cy, cx]) and cy <= y0 + 0.22 * subj_h
        valid_sz = fw >= 0.04 * subj_h and fh <= 0.28 * subj_h
        if valid_pos and valid_sz:
            candidates.append((cy, -(fw * fh), (fx, fy, fw, fh)))
    if not candidates:
        return None
    # Prefer the topmost valid face to reject chest badges/jackets.
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _detect_haar_face(
    rgb: npt.NDArray[np.uint8],
    fg: npt.NDArray[np.bool_],
    subj_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    h, w = rgb.shape[:2]
    scale = min(1.0, _MAX_DET_EDGE / float(max(h, w)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gw, gh = max(8, round(w * scale)), max(8, round(h * scale))
    gray_s = np.asarray(
        cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    boxes = _haar_boxes(gray_s, "haarcascade_frontalface_default.xml", scale)
    boxes.extend(_haar_boxes(gray_s, "haarcascade_profileface.xml", scale))
    return _pick_valid_face(boxes, fg, subj_box)


def _detect_neck_pinch_fallback(
    fg: npt.NDArray[np.bool_], subj_box: tuple[int, int, int, int]
) -> tuple[tuple[int, int, int, int], int, int] | None:
    x0, y0, x1, y1 = subj_box
    subj_h, subj_w = y1 - y0, max(x1 - x0, 1)
    if float(subj_h) / float(subj_w) < _MIN_STANDING_ASPECT:
        return None
    top_end = min(y1, y0 + int(0.28 * subj_h))
    widths = fg[y0:top_end].sum(axis=1).astype(np.float32)
    r_lo = max(1, int(0.06 * subj_h))
    r_hi = min(len(widths) - 2, int(0.22 * subj_h))
    if r_hi <= r_lo + 4:
        return None
    neck_off = r_lo + int(np.argmin(widths[r_lo:r_hi]))
    w_neck = float(widths[neck_off])
    w_head = float(widths[:neck_off].max()) if neck_off > 0 else 0.0
    w_sh = float(widths[neck_off:].max()) if neck_off < len(widths) else 0.0
    has_pinch = w_neck > 2.0 and w_neck < 0.72 * w_sh and w_neck < 0.90 * w_head
    if not has_pinch:
        return None
    y_neck = y0 + neck_off
    y_cut = min(y1, y0 + int(0.28 * subj_h))
    head_ys, head_xs = np.nonzero(fg[y0:y_neck])
    if head_xs.size == 0:
        return None
    fbox = (
        int(head_xs.min()),
        y0 + int(head_ys.min()),
        int(head_xs.max() - head_xs.min()) + 1,
        max(1, y_neck - (y0 + int(head_ys.min()))),
    )
    return fbox, y_neck, y_cut


def _build_bust_region(
    rgb: npt.NDArray[np.uint8],
    fg: npt.NDArray[np.bool_],
    fbox: tuple[int, int, int, int],
    markers: tuple[int, int, int],
) -> BustCropRegion | None:
    y_neck, y_seam, y_cut = markers
    h, w = rgb.shape[:2]
    full_bust = fg.copy()
    full_bust[y_cut:, :] = False
    bys, bxs = np.nonzero(full_bust)
    if bys.size < 64 or bxs.size < 64:
        return None
    bh = int(bys.max() - bys.min()) + 1
    bw = int(bxs.max() - bxs.min()) + 1
    pad = int(_CROP_PAD_FRAC * max(bh, bw))
    cy0, cy1 = max(0, int(bys.min()) - pad), min(h, int(bys.max()) + 1 + pad)
    cx0, cx1 = max(0, int(bxs.min()) - pad), min(w, int(bxs.max()) + 1 + pad)
    crop_mask = (full_bust[cy0:cy1, cx0:cx1].astype(np.uint8) * 255).copy()
    fx, fy, fw, fh = fbox
    return BustCropRegion(
        crop_rgb=np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1]),
        crop_mask=np.ascontiguousarray(crop_mask),
        full_bust_mask=full_bust,
        box_xyxy=(cx0, cy0, cx1, cy1),
        face_box_xyxy=(fx, fy, fx + fw, fy + fh),
        y_neck_px=y_neck,
        y_seam_px=y_seam,
        y_cut_px=y_cut,
    )


def detect_bust_crop(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
) -> BustCropRegion | None:
    """Detect a small full-body head/neck/shoulders region for bust refinement.

    Returns ``None`` on close-up portraits (``face_h / subj_h >= 0.28``) or
    non-human subjects lacking a standing head-neck-shoulder silhouette.
    """
    fg = mask >= 128
    ys, xs = np.nonzero(fg)
    if ys.size == 0 or xs.size == 0:
        return None
    subj_box = (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )
    _, y0, _, y1 = subj_box
    subj_h = y1 - y0
    if subj_h < 64:
        return None
    fbox = _detect_haar_face(rgb, fg, subj_box)
    if fbox is not None:
        _, fy, _, fh = fbox
        if float(fh) / float(subj_h) >= _MAX_FACE_FRAC:
            return None
        y_neck = min(y1 - 2, max(y0 + 1, int(fy + 1.15 * fh)))
        y_cut = min(y1, max(y_neck + 8, int(fy + 2.35 * fh)))
    else:
        pinch = _detect_neck_pinch_fallback(fg, subj_box)
        if pinch is None:
            return None
        fbox, y_neck, y_cut = pinch
    y_seam = int(y_neck + 0.24 * (y_cut - y_neck))
    return _build_bust_region(rgb, fg, fbox, (y_neck, y_seam, y_cut))
