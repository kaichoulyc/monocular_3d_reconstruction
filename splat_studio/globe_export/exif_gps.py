"""EXIF GPS coordinate and focal-length extraction helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from PIL import Image, ImageOps

_GPS_IFD_TAG = 0x8825
_EXIF_IFD_TAG = 0x8769
_TAG_LAT_REF = 1
_TAG_LAT = 2
_TAG_LON_REF = 3
_TAG_LON = 4
_TAG_FOCAL_35MM = 41989
_FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)


def _rational_to_float(value: object) -> float | None:
    """Convert an EXIF rational tuple, IFDRational, or number to float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            return None
        return _pair_to_float(value[0], value[1])
    return _ifd_rational_to_float(value)


def _pair_to_float(raw_num: object, raw_den: object) -> float | None:
    """Safely divide a numerator/denominator EXIF rational pair."""
    try:
        num = float(cast(int | float | str, raw_num))
        den = float(cast(int | float | str, raw_den))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(num) and math.isfinite(den)) or den == 0.0:
        return None
    result = num / den
    return result if math.isfinite(result) else None


def _ifd_rational_to_float(value: object) -> float | None:
    """Safely coerce a Pillow IFDRational-like object to float."""
    den = getattr(value, "denominator", None)
    if den is not None:
        return _pair_to_float(getattr(value, "numerator", None), den)
    try:
        result = float(cast(int | float | str, value))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) else None


def _normalize_ref(ref: object) -> str | None:
    """Normalize an EXIF hemisphere reference to one uppercase letter."""
    if isinstance(ref, bytes):
        text = ref.decode("ascii", errors="ignore")
    elif isinstance(ref, str):
        text = ref
    else:
        return None
    letter = text.strip().upper().rstrip("\x00")
    return letter if letter in {"N", "S", "E", "W"} else None


def dms_to_decimal(dms: object, ref: object) -> float | None:
    """Convert EXIF DMS rationals and N/S/E/W ref to signed decimal degrees.

    Returns ``None`` on malformed tuples, unknown hemisphere refs, or zero
    denominators instead of raising.
    """
    hemi = _normalize_ref(ref)
    if hemi is None:
        return None
    if not isinstance(dms, Sequence) or isinstance(dms, (str, bytes)):
        return None
    if len(dms) != 3:
        return None
    parts = [_rational_to_float(item) for item in dms]
    if any(part is None for part in parts):
        return None
    deg, mins, secs = (cast(float, p) for p in parts)
    decimal = deg + mins / 60.0 + secs / 3600.0
    if not math.isfinite(decimal):
        return None
    return -decimal if hemi in {"S", "W"} else decimal


def extract_exif_gps(path: Path) -> tuple[float, float] | None:
    """Extract signed ``(lat, lon)`` decimal degrees from EXIF GPSInfo.

    Args:
        path: Path to a JPEG, PNG, or WebP image file.

    Returns:
        Signed ``(latitude, longitude)`` tuple in degrees, or ``None`` if
        GPS metadata is missing or invalid.
    """
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            gps_ifd = exif.get_ifd(_GPS_IFD_TAG)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if not gps_ifd:
        return None
    lat = dms_to_decimal(gps_ifd.get(_TAG_LAT), gps_ifd.get(_TAG_LAT_REF))
    lon = dms_to_decimal(gps_ifd.get(_TAG_LON), gps_ifd.get(_TAG_LON_REF))
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return (lat, lon)


def _read_focal_35mm(path: Path) -> float | None:
    """Read EXIF 35mm-equivalent focal length if present and valid."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            photo_ifd = exif.get_ifd(_EXIF_IFD_TAG)
            raw = photo_ifd.get(_TAG_FOCAL_35MM, exif.get(_TAG_FOCAL_35MM))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if raw is None:
        return None
    focal = _rational_to_float(raw)
    if focal is None or focal < 1.0:
        return None
    return focal


def extract_exif_fov_x(path: Path, width: int, height: int) -> float | None:
    """Return horizontal FoV in degrees from EXIF 35mm-equivalent focal length.

    Returns ``None`` when the EXIF tag is absent or invalid so
    ``MoGe3Model.infer`` can auto-recover camera intrinsics.
    """
    if width <= 0 or height <= 0:
        return None
    focal_35 = _read_focal_35mm(path)
    if focal_35 is None:
        return None
    diag_px = math.hypot(float(width), float(height))
    focal_px = focal_35 * diag_px / _FULL_FRAME_DIAG_MM
    if not math.isfinite(focal_px) or focal_px <= 1e-3:
        return None
    fov_x = 2.0 * math.degrees(math.atan(float(width) / (2.0 * focal_px)))
    return fov_x if 1.0 < fov_x < 179.0 else None


def load_oriented_rgb(path: Path) -> Image.Image:
    """Open an image, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")
