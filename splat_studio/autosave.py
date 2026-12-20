"""Automatic persistence of generated scene assets to disk."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

LOG = logging.getLogger("splat_studio.autosave")

DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
SAFE_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
FORMAT_TO_EXT: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}
MAX_STEM_LENGTH = 64
MAX_DIR_ATTEMPTS = 5
_INVALID_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class AutosaveRequest:
    """Inputs required to autosave one completed generation job."""

    job_id: str
    mode: str
    storage_base: Path
    source_path: Path | None
    mask_path: Path | None
    filename: str | None
    scene: dict[str, object]
    autosave_root: Path


def resolve_autosave_dir(default_root: Path) -> Path | None:
    """Return the configured autosave directory, or ``None`` if disabled.

    Honors ``SPLAT_AUTOSAVE`` (``0``, ``false``, ``no``, ``off`` disable
    autosaving) and ``SPLAT_AUTOSAVE_DIR`` (empty string disables; otherwise
    overrides ``<default_root>/autosave``).
    """
    enabled_raw = os.environ.get("SPLAT_AUTOSAVE", "1").strip().lower()
    if enabled_raw in DISABLED_VALUES:
        return None
    override = os.environ.get("SPLAT_AUTOSAVE_DIR")
    if override is not None:
        cleaned = override.strip()
        return Path(cleaned).expanduser() if cleaned else None
    return default_root / "autosave"


def _basename(filename: str) -> str:
    """Strip both POSIX and Windows directory prefixes from a filename."""
    return filename.replace("\\", "/").rsplit("/", 1)[-1]


def sanitize_filename_stem(filename: str | None) -> str:
    """Convert an uploaded filename into a safe Windows/POSIX folder stem."""
    if not filename:
        return "scene"
    raw_stem = Path(_basename(filename)).stem
    collapsed = _INVALID_CHARS.sub("_", raw_stem)
    trimmed = collapsed.strip("._-")[:MAX_STEM_LENGTH].rstrip("._-")
    if not trimmed:
        return "scene"
    if trimmed.lower() in WINDOWS_RESERVED_NAMES:
        return f"{trimmed}_asset"
    return trimmed


def build_autosave_folder_name(filename: str | None) -> str:
    """Build a unique ``<stem>-<8-hex>`` folder name for a generation."""
    return f"{sanitize_filename_stem(filename)}-{uuid.uuid4().hex[:8]}"


def _probe_image_extension(source_path: Path) -> str:
    """Infer an image file extension from file contents via Pillow."""
    try:
        with Image.open(source_path) as image:
            fmt = (image.format or "").upper()
    except (OSError, ValueError):
        return ".img"
    return FORMAT_TO_EXT.get(fmt, ".img")


def _resolve_source_extension(filename: str | None, source_path: Path) -> str:
    """Return a safe extension from the uploaded name or image header."""
    if filename:
        suffix = Path(_basename(filename)).suffix.lower()
        if suffix in SAFE_IMAGE_EXTS:
            return suffix
    return _probe_image_extension(source_path)


def _scene_ply_params(
    scene: dict[str, object],
) -> tuple[float, int, int] | None:
    """Extract numeric ``(focal, height, width)`` metadata from a scene."""
    focal = scene.get("focal")
    height = scene.get("height")
    width = scene.get("width")
    if not isinstance(focal, (int, float)) or isinstance(focal, bool):
        return None
    if not isinstance(height, (int, float)) or isinstance(height, bool):
        return None
    if not isinstance(width, (int, float)) or isinstance(width, bool):
        return None
    return float(focal), int(height), int(width)


def _ensure_ply_available(
    storage_base: Path, scene: dict[str, object]
) -> Path | None:
    """Return an existing ``.ply`` path, exporting from ``.pt`` if possible."""
    ply_path = storage_base.with_suffix(".ply")
    if ply_path.is_file():
        return ply_path
    pt_path = storage_base.with_suffix(".pt")
    params = _scene_ply_params(scene) if pt_path.is_file() else None
    if params is None:
        return None
    focal, height, width = params
    from splat_studio.model import export_retained_ply

    try:
        export_retained_ply(pt_path, ply_path, focal, height, width)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        LOG.warning("Could not export PLY during autosave: %s", exc)
        return None
    return ply_path if ply_path.is_file() else None


def _create_unique_dir(autosave_root: Path, filename: str | None) -> Path:
    """Create a fresh ``<stem>-<8-hex>`` directory under ``autosave_root``."""
    autosave_root.mkdir(parents=True, exist_ok=True)
    for _ in range(MAX_DIR_ATTEMPTS):
        candidate = autosave_root / build_autosave_folder_name(filename)
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("Could not allocate a unique autosave directory.")


def _copy_file_if_present(src: Path | None, dst: Path) -> str | None:
    """Copy ``src`` to ``dst`` when present and return the destination name."""
    if src is None or not src.is_file():
        return None
    shutil.copy2(src, dst)
    return dst.name


def _copy_hybrid_dir(storage_base: Path, dest_dir: Path) -> bool:
    """Copy the ``<id>_hybrid`` bundle directory into ``dest_dir/hybrid``."""
    hybrid_src = storage_base.parent / f"{storage_base.stem}_hybrid"
    if not hybrid_src.is_dir():
        return False
    shutil.copytree(hybrid_src, dest_dir / "hybrid")
    return True


def _write_metadata(
    dest_dir: Path, req: AutosaveRequest, saved_files: list[str]
) -> None:
    """Atomically write ``metadata.json`` describing the saved assets."""
    payload: dict[str, object] = {
        "job_id": req.job_id,
        "mode": req.mode,
        "source_filename": req.filename,
        "saved_at": datetime.now(UTC).isoformat(),
        "files": saved_files,
        "scene": req.scene,
    }
    target = dest_dir / "metadata.json"
    partial = dest_dir / "metadata.json.tmp"
    encoded = json.dumps(payload, indent=2, sort_keys=False)
    try:
        with partial.open("w", encoding="utf-8") as handle:
            handle.write(encoded)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _copy_generation_files(dest_dir: Path, req: AutosaveRequest) -> list[str]:
    """Copy all available source and generated artifacts into ``dest_dir``."""
    saved: list[str] = []
    if req.source_path is not None and req.source_path.is_file():
        ext = _resolve_source_extension(req.filename, req.source_path)
        name = _copy_file_if_present(req.source_path, dest_dir / f"source{ext}")
        if name is not None:
            saved.append(name)

    ply_src = _ensure_ply_available(req.storage_base, req.scene)
    candidates: tuple[tuple[Path | None, str], ...] = (
        (req.mask_path, "mask.png"),
        (req.storage_base, "scene.splat"),
        (req.storage_base.with_suffix(".spv1"), "scene.spv1"),
        (ply_src, "scene.ply"),
    )
    for src, target_name in candidates:
        copied = _copy_file_if_present(src, dest_dir / target_name)
        if copied is not None:
            saved.append(copied)

    if _copy_hybrid_dir(req.storage_base, dest_dir):
        saved.append("hybrid/")
    return saved


def autosave_generation_assets(req: AutosaveRequest) -> Path:
    """Persist all assets from a completed generation job to disk.

    Args:
        req: Paths and metadata describing the finished generation job.

    Returns:
        Path to the newly created per-generation autosave directory.
    """
    dest_dir = _create_unique_dir(req.autosave_root, req.filename)
    saved_files = _copy_generation_files(dest_dir, req)
    saved_files.append("metadata.json")
    _write_metadata(dest_dir, req, saved_files)
    return dest_dir
