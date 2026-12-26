"""Export and launch Splat Studio hybrid scenes in Blender."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

VALID_BLENDER_SHADING: tuple[str, ...] = ("unlit", "lit")
VALID_SPLAT_MODES: tuple[str, ...] = ("auto", "points", "kiri", "none")
DEFAULT_MAX_SPLATS = 400_000
_TEMPLATE_PATH = Path(__file__).parent / "templates" / "open_in_blender.py.tmpl"
_BLENDER_INSTALL_HINT = (
    "Install Blender 3.6+ or set SPLAT_BLENDER_BIN to your blender executable."
)


@dataclass(frozen=True)
class BlenderExportOptions:
    """Options embedded into the generated ``open_in_blender.py`` script."""

    shading: str = "unlit"
    include_splats: bool = True
    include_fused: bool = False
    max_splats: int = DEFAULT_MAX_SPLATS
    splat_mode: str = "auto"
    clear_scene: bool = True


@dataclass(frozen=True)
class BlenderStatus:
    """Detection status for a local Blender executable."""

    available: bool
    executable: str | None
    detail: str | None


@dataclass(frozen=True)
class BlenderExportResult:
    """Outputs produced by a Blender export operation."""

    script_path: Path
    blend_path: Path | None = None
    glb_path: Path | None = None
    launched: bool = False
    blender_executable: str | None = None


def _is_valid_blender_binary(path: Path) -> bool:
    return path.is_file() and path.stem.lower().startswith("blender")


def _win_blender_candidates() -> list[Path]:
    candidates: list[Path] = []
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    base = pf / "Blender Foundation"
    if base.is_dir():
        candidates.extend(
            child / "blender.exe"
            for child in sorted(base.glob("Blender*"), reverse=True)
        )
    local_app = os.environ.get("LOCALAPPDATA")
    la_base = (
        Path(local_app) / "Programs" / "Blender Foundation"
        if local_app
        else None
    )
    if la_base is not None and la_base.is_dir():
        candidates.extend(
            child / "blender.exe"
            for child in sorted(la_base.glob("Blender*"), reverse=True)
        )
    steam_exe = (
        Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender")
        / "blender.exe"
    )
    candidates.append(steam_exe)
    return candidates


def _candidate_platform_paths() -> list[Path]:
    if sys.platform == "win32":
        return _win_blender_candidates()
    if sys.platform == "darwin":
        return [Path("/Applications/Blender.app/Contents/MacOS/Blender")]
    return [
        Path("/usr/bin/blender"),
        Path("/usr/local/bin/blender"),
        Path("/snap/bin/blender"),
    ]


def _env_blender_path() -> Path | None:
    for env_key in ("SPLAT_BLENDER_BIN", "BLENDER_PATH"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        env_path = Path(raw).expanduser()
        if _is_valid_blender_binary(env_path):
            return env_path.resolve()
    return None


def find_blender_executable(override: str | Path | None = None) -> Path | None:
    """Locate a valid local Blender binary, validating explicit overrides.

    Raises:
        ValueError: If ``override`` is given but is not a valid Blender binary.
    """
    if override is not None and str(override).strip():
        explicit = Path(override).expanduser()
        if not _is_valid_blender_binary(explicit):
            raise ValueError(
                f"Invalid Blender executable path: {explicit}. "
                "Filename must start with 'blender' and exist on disk."
            )
        return explicit.resolve()

    env_exe = _env_blender_path()
    if env_exe is not None:
        return env_exe

    which_bin = shutil.which("blender")
    if which_bin and _is_valid_blender_binary(Path(which_bin)):
        return Path(which_bin).resolve()

    return next(
        (
            p.resolve()
            for p in _candidate_platform_paths()
            if _is_valid_blender_binary(p)
        ),
        None,
    )


def blender_status(override: str | Path | None = None) -> BlenderStatus:
    """Report whether Blender is installed and ready to launch."""
    try:
        exe = find_blender_executable(override)
    except ValueError as exc:
        return BlenderStatus(available=False, executable=None, detail=str(exc))
    if exe is None:
        return BlenderStatus(
            available=False, executable=None, detail=_BLENDER_INSTALL_HINT
        )
    return BlenderStatus(available=True, executable=str(exe), detail=None)


def render_blender_script(
    hybrid_dir: Path, options: BlenderExportOptions | None = None
) -> str:
    """Render the self-contained ``open_in_blender.py`` script string."""
    opts = options or BlenderExportOptions()
    shading = opts.shading if opts.shading in VALID_BLENDER_SHADING else "unlit"
    splat_mode = (
        opts.splat_mode if opts.splat_mode in VALID_SPLAT_MODES else "auto"
    )
    max_splats = max(0, int(opts.max_splats))
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    replacements = {
        "__DEFAULT_HYBRID_DIR__": json.dumps(str(hybrid_dir.resolve())),
        "__DEFAULT_SHADING__": json.dumps(shading),
        "__DEFAULT_INCLUDE_SPLATS__": "True"
        if opts.include_splats
        else "False",
        "__DEFAULT_INCLUDE_FUSED__": "True" if opts.include_fused else "False",
        "__DEFAULT_MAX_SPLATS__": str(max_splats),
        "__DEFAULT_SPLAT_MODE__": json.dumps(splat_mode),
        "__DEFAULT_CLEAR_SCENE__": "True" if opts.clear_scene else "False",
    }
    rendered = template
    for key, value in replacements.items():
        rendered = rendered.replace(key, value)
    return rendered


def write_blender_script(
    hybrid_dir: Path,
    output_path: Path | None = None,
    options: BlenderExportOptions | None = None,
) -> Path:
    """Validate ``hybrid_dir/scene.json`` and atomically write importer script."""
    scene_json = hybrid_dir / "scene.json"
    if not scene_json.is_file():
        raise FileNotFoundError(f"Hybrid manifest not found: {scene_json}")
    target = output_path or (hybrid_dir / "open_in_blender.py")
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_blender_script(hybrid_dir, options)
    tmp = target.with_suffix(".py.tmp")
    try:
        tmp.write_text(rendered, encoding="utf-8")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def build_blend_file(
    hybrid_dir: Path,
    out_blend: Path | None = None,
    options: BlenderExportOptions | None = None,
    blender_bin: Path | None = None,
) -> Path:
    """Build a standalone ``.blend`` file by running Blender headlessly."""
    exe = blender_bin or find_blender_executable()
    if exe is None:
        raise FileNotFoundError(_BLENDER_INSTALL_HINT)
    if not _is_valid_blender_binary(exe):
        raise ValueError(f"Invalid Blender executable: {exe}")
    script_path = write_blender_script(hybrid_dir, options=options)
    target_blend = (out_blend or (hybrid_dir / "hybrid_scene.blend")).resolve()
    target_blend.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
        "--background",
        "--factory-startup",
        "--python",
        str(script_path),
        "--",
        "--scene-dir",
        str(hybrid_dir.resolve()),
        "--save-blend",
        str(target_blend),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(
            f"Blender failed (exit {proc.returncode}): {tail or 'no output'}"
        )
    if not target_blend.is_file():
        raise RuntimeError(f"Blender exited 0 but did not write {target_blend}")
    return target_blend


def launch_in_blender(
    hybrid_dir: Path,
    options: BlenderExportOptions | None = None,
    blender_bin: Path | None = None,
) -> Path:
    """Write ``open_in_blender.py`` and launch Blender GUI detached."""
    exe = blender_bin or find_blender_executable()
    if exe is None:
        raise FileNotFoundError(_BLENDER_INSTALL_HINT)
    if not _is_valid_blender_binary(exe):
        raise ValueError(f"Invalid Blender executable: {exe}")
    script_path = write_blender_script(hybrid_dir, options=options)
    cmd = [
        str(exe),
        "--python",
        str(script_path),
        "--",
        "--scene-dir",
        str(hybrid_dir.resolve()),
    ]
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        popen_kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **popen_kwargs)
    return script_path


def _is_entry_mesh_visible(entry: dict[str, Any]) -> bool:
    raw = entry.get("display")
    if isinstance(raw, str):
        return raw.strip().lower() == "mesh"
    return entry.get("visible", True) is not False


def _gltf_instance_matrix(entry: dict[str, Any]) -> np.ndarray:
    pos = entry.get("position_gltf", [0.0, 0.0, -20.0])
    sc = entry.get("scale", [1.0, 1.0, 1.0])
    rot_y = float(entry.get("rotation_y", 0.0) or 0.0)
    c, s = math.cos(rot_y), math.sin(rot_y)
    mat = np.eye(4, dtype=np.float64)
    sx, sy, sz = float(sc[0]), float(sc[1]), float(sc[2])
    mat[0, 0], mat[0, 2] = c * sx, s * sz
    mat[1, 1] = sy
    mat[2, 0], mat[2, 2] = -s * sx, c * sz
    mat[0, 3], mat[1, 3], mat[2, 3] = (
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
    )
    return mat


def _append_glb_to_scene(
    scene: trimesh.Scene,
    glb_path: Path,
    prefix: str,
    transform: np.ndarray | None = None,
) -> int:
    loaded = trimesh.load(str(glb_path), force="scene")
    if not isinstance(loaded, trimesh.Scene):
        geom_name = f"{prefix}_geom"
        geom_any: Any = loaded  # untyped trimesh Geometry.copy helper.
        scene.add_geometry(
            geom_any.copy(),
            node_name=prefix,
            geom_name=geom_name,
            transform=transform,
        )
        return 1
    added = 0
    for idx, node_name in enumerate(loaded.graph.nodes_geometry):
        node_tf, geom_key = loaded.graph[node_name]
        geom = loaded.geometry.get(geom_key)
        if geom is None:
            continue
        combined_tf = node_tf if transform is None else transform @ node_tf
        unique_name = f"{prefix}_{idx}"
        scene.add_geometry(
            geom.copy(),
            node_name=unique_name,
            geom_name=unique_name,
            transform=combined_tf,
        )
        added += 1
    return added


def _collect_manifest_meshes(
    manifest: dict[str, Any], hybrid_dir: Path, combined: trimesh.Scene
) -> int:
    count = 0
    for entry in manifest.get("objects", []):
        if not isinstance(entry, dict) or not _is_entry_mesh_visible(entry):
            continue
        rel = entry.get("glb_file")
        if not rel or not (hybrid_dir / str(rel)).is_file():
            continue
        count += _append_glb_to_scene(
            combined, hybrid_dir / str(rel), str(entry.get("id", "obj"))
        )
    for entry in manifest.get("instances", []):
        if not isinstance(entry, dict) or not _is_entry_mesh_visible(entry):
            continue
        rel = entry.get("hero_glb")
        if not rel or not (hybrid_dir / str(rel)).is_file():
            continue
        tf = _gltf_instance_matrix(entry)
        count += _append_glb_to_scene(
            combined,
            hybrid_dir / str(rel),
            str(entry.get("id", "inst")),
            transform=tf,
        )
    return count


def export_combined_glb(hybrid_dir: Path, out_glb: Path | None = None) -> Path:
    """Combine all visible mesh objects and instances into a single ``.glb``."""
    scene_json = hybrid_dir / "scene.json"
    if not scene_json.is_file():
        raise FileNotFoundError(f"Hybrid manifest not found: {scene_json}")
    manifest = json.loads(scene_json.read_text(encoding="utf-8"))
    combined = trimesh.Scene()
    if _collect_manifest_meshes(manifest, hybrid_dir, combined) == 0:
        raise ValueError("No visible GLB meshes found to combine.")
    target = out_glb or (hybrid_dir / "hybrid_meshes.glb")
    target.parent.mkdir(parents=True, exist_ok=True)
    scene_any: Any = combined  # untyped trimesh Scene.export helper.
    raw = scene_any.export(file_type="glb")
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"Unexpected GLB export type: {type(raw).__name__}")
    tmp = target.with_suffix(".glb.tmp")
    try:
        tmp.write_bytes(bytes(raw))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splat_studio.scene_objects.blender_export",
        description="Export or open a Splat Studio hybrid scene in Blender.",
    )
    parser.add_argument("hybrid_dir", type=Path, help="Hybrid bundle folder.")
    parser.add_argument("--output-script", type=Path, default=None)
    parser.add_argument(
        "--build-blend", nargs="?", const="", default=None, type=str
    )
    parser.add_argument("--launch", action="store_true")
    parser.add_argument(
        "--export-glb", nargs="?", const="", default=None, type=str
    )
    parser.add_argument(
        "--shading", choices=VALID_BLENDER_SHADING, default="unlit"
    )
    parser.add_argument("--max-splats", type=int, default=DEFAULT_MAX_SPLATS)
    parser.add_argument("--no-splats", action="store_true")
    parser.add_argument("--include-fused", action="store_true")
    parser.add_argument(
        "--splat-mode", choices=VALID_SPLAT_MODES, default="auto"
    )
    parser.add_argument("--blender-bin", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating Blender scripts, `.blend`, or `.glb`."""
    ns = _build_arg_parser().parse_args(argv)
    hybrid_dir: Path = ns.hybrid_dir.resolve()
    opts = BlenderExportOptions(
        shading=ns.shading,
        include_splats=not ns.no_splats,
        include_fused=ns.include_fused,
        max_splats=ns.max_splats,
        splat_mode=ns.splat_mode,
    )
    script_path = write_blender_script(hybrid_dir, ns.output_script, opts)
    print(f"[blender-export] Script: {script_path}", flush=True)
    if ns.export_glb is not None:
        out_glb = Path(ns.export_glb) if ns.export_glb else None
        glb_path = export_combined_glb(hybrid_dir, out_glb)
        print(f"[blender-export] Combined GLB: {glb_path}", flush=True)
    blender_bin = (
        find_blender_executable(ns.blender_bin) if ns.blender_bin else None
    )
    if ns.build_blend is not None:
        out_blend = Path(ns.build_blend) if ns.build_blend else None
        blend_path = build_blend_file(
            hybrid_dir, out_blend, opts, blender_bin=blender_bin
        )
        print(f"[blender-export] Blend: {blend_path}", flush=True)
    if ns.launch:
        launch_in_blender(hybrid_dir, opts, blender_bin=blender_bin)
        print("[blender-export] Launched Blender.", flush=True)
    return 0


__all__ = [
    "DEFAULT_MAX_SPLATS",
    "VALID_BLENDER_SHADING",
    "VALID_SPLAT_MODES",
    "BlenderExportOptions",
    "BlenderExportResult",
    "BlenderStatus",
    "blender_status",
    "build_blend_file",
    "export_combined_glb",
    "find_blender_executable",
    "launch_in_blender",
    "main",
    "render_blender_script",
    "write_blender_script",
]

if __name__ == "__main__":
    raise SystemExit(main())
