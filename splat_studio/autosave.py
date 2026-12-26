"""Automatic persistence of generated scene assets to disk."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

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
    "MPO": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}
MAX_STEM_LENGTH = 64
MAX_DIR_ATTEMPTS = 5
_INVALID_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
SOURCE_CANDIDATE_NAMES: tuple[str, ...] = (
    "source.jpg",
    "source.jpeg",
    "source.png",
    "source.webp",
    "source.img",
)
SOURCE_MIME_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
ALLOWED_TOP_LEVEL_FILES = frozenset(
    {
        "metadata.json",
        "mask.png",
        "scene.splat",
        "scene.spv1",
        "scene.ply",
        *SOURCE_CANDIDATE_NAMES,
    }
)
ALLOWED_HYBRID_EXTS = frozenset(
    {".json", ".ply", ".glb", ".gltf", ".png", ".jpg", ".jpeg", ".webp", ".bin"}
)
_STALE_SCENE_KEYS = (
    "url",
    "viewer_url",
    "ply_url",
    "prepare_ply_url",
    "hybrid_url",
    "hybrid_scene_url",
)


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
    workflow: dict[str, object] | None = None


@dataclass(frozen=True)
class AutosavePaths:
    """Resolved file locations and URL prefix for loading an autosaved scene."""

    folder_name: str
    metadata_path: Path
    source_path: Path | None
    mask_path: Path | None
    splat_path: Path
    spv1_path: Path
    ply_path: Path
    hybrid_dir: Path
    spv1_cache_path: Path
    url_prefix: str
    autosave_dir: Path | None = None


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
    if req.workflow is not None:
        payload["workflow"] = req.workflow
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


def validate_autosave_folder_name(folder: str) -> str:
    """Validate a single-segment autosave directory name."""
    has_sep = "/" in folder or "\\" in folder
    has_ctrl = any(ord(ch) < 32 for ch in folder)
    if (
        not folder
        or folder in {".", ".."}
        or has_sep
        or has_ctrl
        or Path(folder).name != folder
    ):
        raise ValueError("Invalid autosave folder name.")
    return folder


def resolve_autosave_folder(autosave_root: Path, folder: str) -> Path:
    """Resolve and confine ``folder`` strictly under ``autosave_root``."""
    safe_name = validate_autosave_folder_name(folder)
    root_resolved = autosave_root.resolve()
    candidate = (root_resolved / safe_name).resolve()
    if candidate.parent != root_resolved:
        raise ValueError("Invalid autosave folder name.")
    if not candidate.is_dir():
        raise FileNotFoundError(f"Autosave folder not found: {safe_name}")
    return candidate


def find_autosave_source(folder_path: Path) -> Path | None:
    """Return the saved source image path inside ``folder_path``, if any."""
    for name in SOURCE_CANDIDATE_NAMES:
        candidate = folder_path / name
        if candidate.is_file():
            return candidate
    return None


def source_media_type(path: Path) -> str:
    """Return the HTTP media type for a saved source image path."""
    return SOURCE_MIME_TYPES.get(
        path.suffix.lower(), "application/octet-stream"
    )


def autosave_spv1_cache_path(storage_dir: Path, folder: str) -> Path:
    """Return the deterministic cached ``.spv1`` path for a ``.ply`` folder."""
    digest = hashlib.sha256(folder.encode("utf-8")).hexdigest()[:16]
    return storage_dir / f"autosave_{digest}.spv1"


def autosave_paths_from_folder(
    folder_path: Path, folder: str, storage_dir: Path
) -> AutosavePaths:
    """Build ``AutosavePaths`` for a folder under the server autosave root."""
    encoded = quote(folder, safe="")
    mask = folder_path / "mask.png"
    return AutosavePaths(
        folder_name=folder,
        metadata_path=folder_path / "metadata.json",
        source_path=find_autosave_source(folder_path),
        mask_path=mask if mask.is_file() else None,
        splat_path=folder_path / "scene.splat",
        spv1_path=folder_path / "scene.spv1",
        ply_path=folder_path / "scene.ply",
        hybrid_dir=folder_path / "hybrid",
        spv1_cache_path=autosave_spv1_cache_path(storage_dir, folder),
        url_prefix=f"/api/autosaves/{encoded}",
        autosave_dir=folder_path,
    )


def autosave_paths_from_job(
    storage_dir: Path, identifier: str, folder: str
) -> AutosavePaths:
    """Build ``AutosavePaths`` for an imported external autosave job."""
    matches = sorted(storage_dir.glob(f"{identifier}.source.*"))
    source = next((p for p in matches if p.is_file()), None)
    mask = storage_dir / f"{identifier}.mask.png"
    return AutosavePaths(
        folder_name=folder,
        metadata_path=storage_dir / f"{identifier}.metadata.json",
        source_path=source,
        mask_path=mask if mask.is_file() else None,
        splat_path=storage_dir / f"{identifier}.splat",
        spv1_path=storage_dir / f"{identifier}.spv1",
        ply_path=storage_dir / f"{identifier}.ply",
        hybrid_dir=storage_dir / f"{identifier}_hybrid",
        spv1_cache_path=storage_dir / f"{identifier}.spv1",
        url_prefix=f"/api/jobs/{identifier}",
        autosave_dir=None,
    )


def normalize_autosave_relpath(raw_path: str) -> str | None:
    """Validate and normalize an uploaded relative path within an autosave."""
    cleaned = raw_path.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned or ":" in cleaned or any(ord(ch) < 32 for ch in cleaned):
        return None
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    if len(parts) == 1:
        lower = parts[0].lower()
        return lower if lower in ALLOWED_TOP_LEVEL_FILES else None
    if parts[0].lower() != "hybrid":
        return None
    norm = "/".join(["hybrid", *parts[1:]])
    return norm if Path(norm).suffix.lower() in ALLOWED_HYBRID_EXTS else None


def map_import_relpath_to_job_path(
    rel_path: str, storage_dir: Path, identifier: str
) -> Path:
    """Map a canonical autosave relative path to a job storage path."""
    direct_map = {
        "metadata.json": storage_dir / f"{identifier}.metadata.json",
        "mask.png": storage_dir / f"{identifier}.mask.png",
        "scene.splat": storage_dir / f"{identifier}.splat",
        "scene.spv1": storage_dir / f"{identifier}.spv1",
        "scene.ply": storage_dir / f"{identifier}.ply",
    }
    if rel_path in direct_map:
        return direct_map[rel_path]
    if rel_path.startswith("source."):
        ext = rel_path.split(".", 1)[1]
        return storage_dir / f"{identifier}.source.{ext}"
    if rel_path.startswith("hybrid/"):
        hybrid_root = (storage_dir / f"{identifier}_hybrid").resolve()
        sub = rel_path.removeprefix("hybrid/")
        resolved = (hybrid_root / sub).resolve()
        if not resolved.is_relative_to(hybrid_root):
            raise ValueError("Invalid hybrid asset path.")
        return resolved
    raise ValueError(f"Unsupported autosave file: {rel_path}")


def read_autosave_metadata(metadata_path: Path) -> dict[str, object]:
    """Read and parse ``metadata.json``, returning ``{}`` if absent/invalid."""
    if not metadata_path.is_file():
        return {}
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            parsed: object = json.load(handle)
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_int_or_none(value: object) -> int | None:
    """Convert numeric metadata values to ``int``, ignoring booleans."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _summarize_autosave_dir(child: Path) -> dict[str, object] | None:
    """Build a list summary entry for one autosave folder, or ``None``."""
    has_spv1 = (child / "scene.spv1").is_file()
    has_splat = (child / "scene.splat").is_file()
    has_ply = (child / "scene.ply").is_file()
    if not (has_spv1 or has_splat or has_ply):
        return None
    meta = read_autosave_metadata(child / "metadata.json")
    raw_scene = meta.get("scene")
    scene = raw_scene if isinstance(raw_scene, dict) else {}
    raw_name = meta.get("source_filename")
    name = raw_name if isinstance(raw_name, str) and raw_name else child.name
    raw_mode = meta.get("mode") or scene.get("mode") or "full"
    saved_at = meta.get("saved_at")
    if not isinstance(saved_at, str) or not saved_at:
        mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=UTC)
        saved_at = mtime.isoformat()
    has_source = find_autosave_source(child) is not None
    encoded = quote(child.name, safe="")
    return {
        "folder": child.name,
        "name": name,
        "mode": str(raw_mode),
        "saved_at": saved_at,
        "splats": _as_int_or_none(scene.get("splats")),
        "width": _as_int_or_none(scene.get("width")),
        "height": _as_int_or_none(scene.get("height")),
        "has_source": has_source,
        "source_url": f"/api/autosaves/{encoded}/source"
        if has_source
        else None,
        "has_mask": (child / "mask.png").is_file(),
        "has_splat": has_splat,
        "has_spv1": has_spv1,
        "has_ply": has_ply,
        "has_hybrid": (child / "hybrid" / "scene.json").is_file(),
    }


def list_autosaves(autosave_root: Path) -> list[dict[str, object]]:
    """List valid autosaved scenes sorted newest-first."""
    if not autosave_root.is_dir():
        return []
    items: list[dict[str, object]] = []
    for child in autosave_root.iterdir():
        if not child.is_dir():
            continue
        summary = _summarize_autosave_dir(child)
        if summary is not None:
            items.append(summary)
    items.sort(
        key=lambda item: (str(item["saved_at"]), str(item["folder"])),
        reverse=True,
    )
    return items


def _merge_missing(scene: dict[str, object], extra: dict[str, object]) -> None:
    """Populate missing keys in ``scene`` without overwriting saved values."""
    for key, value in extra.items():
        if scene.get(key) is None and value is not None:
            scene[key] = value


def _populate_scene_geometry(
    paths: AutosavePaths, scene: dict[str, object], limit: int
) -> None:
    """Inspect/convert primary splat geometry and attach viewer URLs."""
    from splat_studio.viewer_pack import (
        import_ply_to_spv1,
        inspect_splat_file,
        inspect_spv1_file,
    )

    if paths.spv1_path.is_file():
        if scene.get("splats") is None:
            _merge_missing(scene, inspect_spv1_file(paths.spv1_path))
        scene["viewer_url"] = f"{paths.url_prefix}/viewer"
        return
    if paths.splat_path.is_file():
        if scene.get("splats") is None:
            _merge_missing(scene, inspect_splat_file(paths.splat_path))
        return
    cache = paths.spv1_cache_path
    cache_fresh = (
        cache.is_file()
        and cache.stat().st_mtime >= paths.ply_path.stat().st_mtime
    )
    if cache_fresh:
        _merge_missing(scene, inspect_spv1_file(cache))
    else:
        meta = import_ply_to_spv1(paths.ply_path, cache, limit=limit)
        _merge_missing(scene, meta)
    scene["viewer_url"] = f"{paths.url_prefix}/viewer"


def _fill_source_dimensions(
    source_path: Path | None, scene: dict[str, object]
) -> None:
    """Fill missing ``width``/``height`` from the saved source image."""
    if source_path is None:
        return
    if scene.get("width") is not None and scene.get("height") is not None:
        return
    try:
        with Image.open(source_path) as image:
            width, height = image.size
    except (OSError, ValueError):
        return
    scene.setdefault("width", width)
    scene.setdefault("height", height)


def _extract_workflow(meta: dict[str, object]) -> dict[str, object]:
    """Extract saved workflow timings or return an empty workflow payload."""
    raw = meta.get("workflow")
    if isinstance(raw, dict) and isinstance(raw.get("seconds"), dict):
        return {"current": None, "seconds": dict(raw["seconds"])}
    return {"current": None, "seconds": {}}


def _attach_bundle_urls(paths: AutosavePaths, scene: dict[str, object]) -> None:
    """Attach live asset URLs for ``.splat``, ``.ply``, and ``hybrid/``."""
    if paths.splat_path.is_file():
        scene["url"] = f"{paths.url_prefix}/scene"
    if paths.ply_path.is_file():
        scene["ply_url"] = f"{paths.url_prefix}/scene.ply"
    if (paths.hybrid_dir / "scene.json").is_file():
        scene["has_hybrid"] = True
        scene["hybrid_scene_url"] = f"{paths.url_prefix}/hybrid/scene.json"
        scene["hybrid_url"] = f"/?hybrid={paths.url_prefix}/hybrid/scene.json"
    else:
        scene["has_hybrid"] = False
    scene["autosave_folder"] = paths.folder_name
    if paths.autosave_dir is not None:
        scene["autosave_dir"] = str(paths.autosave_dir)


def build_loaded_scene_descriptor(
    paths: AutosavePaths, limit: int
) -> dict[str, object]:
    """Build a complete ready-job descriptor from an autosaved scene.

    Args:
        paths: Resolved paths and URL prefix for the autosaved scene.
        limit: Maximum splat count when converting ``.ply``-only folders.

    Returns:
        Dictionary suitable for returning directly from load/import endpoints.

    Raises:
        ValueError: If no loadable splat geometry file exists.
    """
    has_geom = (
        paths.spv1_path.is_file()
        or paths.splat_path.is_file()
        or paths.ply_path.is_file()
    )
    if not has_geom:
        raise ValueError(
            "Autosave folder does not contain "
            "scene.spv1, scene.splat, or scene.ply."
        )
    meta = read_autosave_metadata(paths.metadata_path)
    raw_scene = meta.get("scene")
    scene: dict[str, object] = (
        dict(raw_scene) if isinstance(raw_scene, dict) else {}
    )
    for stale_key in _STALE_SCENE_KEYS:
        scene.pop(stale_key, None)

    _populate_scene_geometry(paths, scene, limit)
    _attach_bundle_urls(paths, scene)
    _fill_source_dimensions(paths.source_path, scene)
    scene.setdefault("backend", "autosave")

    raw_name = meta.get("source_filename")
    name = (
        raw_name
        if isinstance(raw_name, str) and raw_name
        else paths.folder_name
    )
    mode = str(meta.get("mode") or scene.get("mode") or "full")
    raw_saved = meta.get("saved_at")
    saved_at = raw_saved if isinstance(raw_saved, str) else None
    source_url = (
        f"{paths.url_prefix}/source" if paths.source_path is not None else None
    )
    mask_url = (
        f"{paths.url_prefix}/mask" if paths.mask_path is not None else None
    )
    return {
        "id": paths.folder_name,
        "folder": paths.folder_name,
        "name": name,
        "source_filename": name,
        "phase": "ready",
        "mode": mode,
        "saved_at": saved_at,
        "source_url": source_url,
        "mask_url": mask_url,
        "workflow": _extract_workflow(meta),
        "scene": scene,
    }
