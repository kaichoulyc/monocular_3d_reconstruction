"""Objects-bundle loader, color/depth conversion, and extractor runner."""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from gs_refine.config import GaussianParams, GeometryData, RefineConfig
from gs_refine.export import save_full_sh_ply
from gs_refine.init import rgb_to_sh0

BUNDLE_SCHEMA_VERSION = 1
_MIN_DEPTH = 1e-4
_MIN_DEPTH_SCALE = 0.5
_MAX_DEPTH_SCALE = 2.0
_MIN_OPACITY_EPS = 1e-5
_MIN_SCALE = 1e-6


@dataclass(frozen=True)
class ObjectMeshEntry:
    """Metadata for a single exported ``.glb`` vehicle mesh in the bundle."""

    id: str
    label: str
    score: float
    src_glb_path: Path
    depth_scale: float
    median_depth_m: float
    src_png_path: Path | None = None
    texture_size: int = 0
    bundle_idx: int = 0


@dataclass(frozen=True)
class LoadedObjectsBundle:
    """Loaded SAM 3D object Gaussians split into front and protected back."""

    union_mask_inner: NDArray[np.uint8]
    front_params: GaussianParams
    back_params: GaussianParams
    object_count: int
    object_mesh_entries: tuple[ObjectMeshEntry, ...] = ()
    front_obj_ids: torch.Tensor | None = None
    back_obj_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class _BundleLoadCtx:
    """Shared target grid, MoGe-2 depth ref, and tensor settings."""

    objects_dir: Path
    target_hw: tuple[int, int]
    moge2_depth_ref: NDArray[np.float32] | None
    k_rest: int
    device: torch.device


def linear_to_srgb(linear_rgb: torch.Tensor) -> torch.Tensor:
    """Convert linear RGB values in ``[0, 1]`` to IEC 61966-2-1 sRGB."""
    clamped = linear_rgb.clamp(0.0, 1.0)
    low = clamped * 12.92
    high = 1.055 * torch.pow(clamped.clamp(min=1e-8), 1.0 / 2.4) - 0.055
    return torch.where(clamped <= 0.0031308, low, high).clamp(0.0, 1.0)


def _empty_params(k_rest: int, device: torch.device) -> GaussianParams:
    return GaussianParams(
        means=torch.zeros((0, 3), dtype=torch.float32, device=device),
        quats=torch.zeros((0, 4), dtype=torch.float32, device=device),
        log_scales=torch.zeros((0, 3), dtype=torch.float32, device=device),
        opacity_logits=torch.zeros((0,), dtype=torch.float32, device=device),
        sh0=torch.zeros((0, 1, 3), dtype=torch.float32, device=device),
        sh_n=torch.zeros((0, k_rest, 3), dtype=torch.float32, device=device),
    )


def _cat_params(
    items: list[GaussianParams], ctx: _BundleLoadCtx
) -> GaussianParams:
    if not items:
        return _empty_params(ctx.k_rest, ctx.device)
    if len(items) == 1:
        return items[0]
    return GaussianParams(
        means=torch.cat([p.means for p in items], dim=0),
        quats=torch.cat([p.quats for p in items], dim=0),
        log_scales=torch.cat([p.log_scales for p in items], dim=0),
        opacity_logits=torch.cat([p.opacity_logits for p in items], dim=0),
        sh0=torch.cat([p.sh0 for p in items], dim=0),
        sh_n=torch.cat([p.sh_n for p in items], dim=0),
    )


def _read_manifest(objects_dir: Path) -> dict[str, Any]:
    # JSON manifest contains nested heterogeneous lists/dicts.
    manifest_path = objects_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Objects bundle manifest not found: {manifest_path}"
        )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest JSON in {manifest_path}")
    version = int(data.get("schema_version", -1))
    if version != BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported objects bundle schema_version={version} "
            f"(expected {BUNDLE_SCHEMA_VERSION})."
        )
    return cast(dict[str, Any], data)


def _load_single_mask(
    mask_path: Path, target_hw: tuple[int, int]
) -> NDArray[np.uint8]:
    height, width = target_hw
    with Image.open(mask_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    if gray.shape[:2] != (height, width):
        gray = np.asarray(
            cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    return np.asarray((gray >= 128).astype(np.uint8) * 255, dtype=np.uint8)


def load_objects_masks(
    objects_dir: Path, target_hw: tuple[int, int]
) -> NDArray[np.uint8]:
    """Load and union all object masks resized to ``target_hw``."""
    manifest = _read_manifest(objects_dir)
    height, width = target_hw
    union = np.zeros((height, width), dtype=np.uint8)
    for entry in manifest.get("objects", []):
        mask_rel = entry.get("mask_file")
        if not mask_rel:
            continue
        mask_u8 = _load_single_mask(objects_dir / str(mask_rel), target_hw)
        union = np.maximum(union, mask_u8)
    return union


def _compute_depth_scale(
    mask_u8: NDArray[np.uint8],
    entry_depth: float,
    moge2_depth_ref: NDArray[np.float32] | None,
) -> float:
    if moge2_depth_ref is None or entry_depth <= _MIN_DEPTH:
        return 1.0
    valid = (
        (mask_u8 >= 128)
        & np.isfinite(moge2_depth_ref)
        & (moge2_depth_ref > _MIN_DEPTH)
    )
    if int(np.count_nonzero(valid)) < 16:
        return 1.0
    z_moge2 = float(np.median(moge2_depth_ref[valid]))
    ratio = z_moge2 / entry_depth
    return float(np.clip(ratio, _MIN_DEPTH_SCALE, _MAX_DEPTH_SCALE))


def _slice_params(params: GaussianParams, mask: torch.Tensor) -> GaussianParams:
    return GaussianParams(
        means=params.means[mask],
        quats=params.quats[mask],
        log_scales=params.log_scales[mask],
        opacity_logits=params.opacity_logits[mask],
        sh0=params.sh0[mask],
        sh_n=params.sh_n[mask],
    )


def _convert_object_payload(
    payload: dict[str, torch.Tensor],
    depth_scale: float,
    ctx: _BundleLoadCtx,
) -> tuple[GaussianParams, GaussianParams]:
    means = payload["means"].to(ctx.device, torch.float32) * depth_scale
    quats = payload["quats_wxyz"].to(ctx.device, torch.float32)
    q_norms = torch.linalg.norm(quats, dim=-1, keepdim=True).clamp(min=1e-8)
    quats = quats / q_norms
    scales = (
        payload["scales"].to(ctx.device, torch.float32) * depth_scale
    ).clamp(min=_MIN_SCALE)
    log_scales = torch.log(scales)
    opac = (
        payload["opacities"]
        .to(ctx.device, torch.float32)
        .reshape(-1)
        .clamp(_MIN_OPACITY_EPS, 1.0 - _MIN_OPACITY_EPS)
    )
    opacity_logits = torch.logit(opac)
    colors_lin = payload["colors_linear"].to(ctx.device, torch.float32)
    sh0 = rgb_to_sh0(linear_to_srgb(colors_lin)).unsqueeze(1)
    n_pts = int(means.shape[0])
    sh_n = torch.zeros(
        (n_pts, ctx.k_rest, 3), dtype=torch.float32, device=ctx.device
    )
    full = GaussianParams(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacity_logits=opacity_logits,
        sh0=sh0,
        sh_n=sh_n,
    )
    front_mask = payload["front_mask"].to(ctx.device, torch.bool).reshape(-1)
    return _slice_params(full, front_mask), _slice_params(full, ~front_mask)


def load_objects_gaussians(
    objects_dir: Path,
    moge2_depth_ref: NDArray[np.float32] | None,
    target_hw: tuple[int, int],
    config: RefineConfig,
    device: torch.device,
) -> LoadedObjectsBundle:
    """Load, depth-reanchor, and split SAM 3D objects into front/back."""
    manifest = _read_manifest(objects_dir)
    k_rest = (config.sh_degree + 1) ** 2 - 1
    ctx = _BundleLoadCtx(
        objects_dir=objects_dir,
        target_hw=target_hw,
        moge2_depth_ref=moge2_depth_ref,
        k_rest=k_rest,
        device=device,
    )
    union = np.zeros(target_hw, dtype=np.uint8)
    fronts: list[GaussianParams] = []
    backs: list[GaussianParams] = []
    front_ids: list[torch.Tensor] = []
    back_ids: list[torch.Tensor] = []
    mesh_entries: list[ObjectMeshEntry] = []
    count = 0
    for entry in manifest.get("objects", []):
        mask_rel = entry.get("mask_file")
        splat_rel = entry.get("splat_file")
        if not mask_rel or not splat_rel:
            continue
        mask_u8 = _load_single_mask(objects_dir / str(mask_rel), target_hw)
        union = np.maximum(union, mask_u8)
        payload = cast(
            dict[str, torch.Tensor],
            torch.load(
                objects_dir / str(splat_rel),
                map_location="cpu",
                weights_only=True,
            ),
        )
        entry_depth = float(entry.get("median_depth_m", 0.0))
        d_scale = _compute_depth_scale(mask_u8, entry_depth, moge2_depth_ref)
        front_p, back_p = _convert_object_payload(payload, d_scale, ctx)
        fronts.append(front_p)
        backs.append(back_p)
        front_ids.append(
            torch.full(
                (int(front_p.means.shape[0]),),
                count,
                dtype=torch.int16,
                device=device,
            )
        )
        back_ids.append(
            torch.full(
                (int(back_p.means.shape[0]),),
                count,
                dtype=torch.int16,
                device=device,
            )
        )
        mesh_rel = entry.get("mesh_file")
        if mesh_rel and (objects_dir / str(mesh_rel)).is_file():
            tex_rel = entry.get("texture_file")
            png_path = (
                objects_dir / str(tex_rel)
                if tex_rel and (objects_dir / str(tex_rel)).is_file()
                else None
            )
            mesh_entries.append(
                ObjectMeshEntry(
                    id=str(entry.get("id", f"obj_{count:02d}")),
                    label=str(entry.get("label", "object")),
                    score=float(entry.get("score", 0.0)),
                    src_glb_path=objects_dir / str(mesh_rel),
                    depth_scale=d_scale,
                    median_depth_m=entry_depth * d_scale,
                    src_png_path=png_path,
                    texture_size=int(entry.get("texture_size", 0)),
                    bundle_idx=count,
                )
            )
        count += 1
    empty_ids = torch.zeros((0,), dtype=torch.int16, device=device)
    return LoadedObjectsBundle(
        union_mask_inner=union,
        front_params=_cat_params(fronts, ctx),
        back_params=_cat_params(backs, ctx),
        object_count=count,
        object_mesh_entries=tuple(mesh_entries),
        front_obj_ids=torch.cat(front_ids, dim=0) if front_ids else empty_ids,
        back_obj_ids=torch.cat(back_ids, dim=0) if back_ids else empty_ids,
    )


def _resolve_root_python_cmd(repo_root: Path) -> list[str]:
    win_py = repo_root / ".venv" / "Scripts" / "python.exe"
    if win_py.is_file():
        return [str(win_py)]
    posix_py = repo_root / ".venv" / "bin" / "python"
    if posix_py.is_file():
        return [str(posix_py)]
    uv_bin = shutil.which("uv") or "uv"
    return [uv_bin, "run", "--project", str(repo_root), "--no-sync", "python"]


def _build_extractor_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    return env


def run_auto_objects_extractor(
    input_path: Path,
    out_bundle_dir: Path,
    config: RefineConfig,
) -> Path:
    """Spawn ``splat_studio.scene_objects`` in the root Python environment.

    Args:
        input_path: Source photograph path.
        out_bundle_dir: Output directory for the generated objects bundle.
        config: ``RefineConfig`` supplying object classes, cap, seed, focal.

    Returns:
        Path to the populated ``out_bundle_dir``.

    Raises:
        RuntimeError: If the extractor subprocess exits non-zero.
    """
    repo_root = Path(__file__).resolve().parents[3]
    cmd = _resolve_root_python_cmd(repo_root) + [
        "-m",
        "splat_studio.scene_objects",
        str(input_path),
        "-o",
        str(out_bundle_dir),
        "--max-objects",
        str(config.max_objects),
        "--seed",
        str(config.seed),
        "--moge-version",
        str(config.moge_version),
    ]
    if config.object_preset:
        cmd.extend(["--class-preset", config.object_preset])
    else:
        cmd.extend(["--classes", config.object_classes])
    if config.tiled:
        cmd.extend(
            [
                "--tiled",
                "--tile-size",
                str(config.tile_size),
                "--tile-overlap",
                str(config.tile_overlap),
                "--max-edge",
                str(config.max_edge),
            ]
        )
    if config.focal_mm is not None:
        cmd.extend(["--focal-mm", str(config.focal_mm)])
    if config.hybrid_dir is not None:
        cmd.extend(
            [
                "--export-meshes",
                "--mesh-tex-size",
                str(config.mesh_tex_size),
                "--max-mesh-faces",
                str(config.max_mesh_faces),
            ]
        )
    completed = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=_build_extractor_env(),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Auto-objects extractor failed (exit {completed.returncode})."
        )
    return out_bundle_dir


def _pad4(data: bytes, fill: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def _scale_glb_positions_lossless(raw: bytes, scale: float) -> bytes:
    """Scale GLB POSITION float32 vertices in-place, preserving attributes."""
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError("Invalid GLB header magic.")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("Missing GLB JSON chunk.")
    json_start = 20
    gltf = json.loads(raw[json_start : json_start + json_len].decode("utf-8"))
    bin_off = json_start + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != 0x004E4942:
        raise ValueError("Missing GLB BIN chunk.")
    bin_data = bytearray(raw[bin_off + 8 : bin_off + 8 + bin_len])
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_idx = prim.get("attributes", {}).get("POSITION")
            if acc_idx is None:
                continue
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            count = int(acc["count"])
            arr = np.frombuffer(
                bin_data, dtype="<f4", count=count * 3, offset=start
            ).reshape(count, 3)
            arr *= float(scale)
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" "
    )
    bin_bytes = _pad4(bytes(bin_data), b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", magic, version, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_bytes), 0x004E4942)
    return header + j_hdr + json_bytes + b_hdr + bin_bytes


def _write_scaled_glb(src_glb: Path, dst_glb: Path, scale: float) -> None:
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    if abs(scale - 1.0) <= 1e-4:
        shutil.copy2(src_glb, dst_glb)
        return
    scaled = _scale_glb_positions_lossless(src_glb.read_bytes(), scale)
    tmp = dst_glb.with_suffix(".glb.tmp")
    tmp.write_bytes(scaled)
    tmp.replace(dst_glb)


@dataclass(frozen=True)
class HybridExportRequest:
    """Bundled inputs for exporting ``street_3dgs.ply + *.glb + scene.json``."""

    hybrid_dir: Path
    street_params: GaussianParams
    fused_ply: Path
    bundle: LoadedObjectsBundle | None
    geom: GeometryData
    config: RefineConfig
    pivot_depth_m: float
    obj_params_by_id: dict[str, GaussianParams] | None = None


def _export_single_hybrid_obj(
    entry: ObjectMeshEntry,
    out: Path,
    obj_params_by_id: dict[str, GaussianParams] | None,
    sh_degree: int,
) -> dict[str, object]:
    rel_glb = f"objects/{entry.id}.glb"
    _write_scaled_glb(entry.src_glb_path, out / rel_glb, entry.depth_scale)
    rel_png: str | None = None
    if entry.src_png_path is not None and entry.src_png_path.is_file():
        rel_png = f"objects/{entry.id}_albedo.png"
        dst_png = out / rel_png
        dst_png.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(entry.src_png_path, dst_png)
    rel_splat: str | None = None
    splat_count = 0
    if obj_params_by_id is not None and entry.id in obj_params_by_id:
        op = obj_params_by_id[entry.id]
        if int(op.means.shape[0]) > 0:
            rel_splat = f"objects/{entry.id}_splat.ply"
            splat_count = save_full_sh_ply(op, out / rel_splat, sh_degree)
    return {
        "id": entry.id,
        "label": entry.label,
        "score": round(entry.score, 4),
        "glb_file": rel_glb,
        "splat_file": rel_splat,
        "splat_count": splat_count,
        "texture_file": rel_png,
        "texture_size": entry.texture_size,
        "depth_m": round(entry.median_depth_m, 3),
        "visible": True,
    }


def export_hybrid_scene_bundle(req: HybridExportRequest) -> Path:
    """Export car-free Full-SH street PLY, scaled GLB meshes, and scene.json."""
    out = req.hybrid_dir
    out.mkdir(parents=True, exist_ok=True)
    street_ply = out / "street_3dgs.ply"
    street_splats = save_full_sh_ply(
        req.street_params, street_ply, req.config.sh_degree
    )
    fused_copy = out / "fused_3dgs.ply"
    if (
        req.fused_ply.is_file()
        and req.fused_ply.resolve() != fused_copy.resolve()
    ):
        shutil.copy2(req.fused_ply, fused_copy)
    mesh_entries = (
        () if req.bundle is None else req.bundle.object_mesh_entries
    )
    obj_records = [
        _export_single_hybrid_obj(
            entry, out, req.obj_params_by_id, req.config.sh_degree
        )
        for entry in mesh_entries
    ]
    ext_h, ext_w = req.geom.rgb.shape[:2]
    inner_h = ext_h - 2 * req.geom.pad
    inner_w = ext_w - 2 * req.geom.pad
    fov_y = 2.0 * math.degrees(
        math.atan(inner_h / (2.0 * max(req.geom.focal_px, 1e-3)))
    )
    manifest: dict[str, object] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "camera": {
            "fov_y_deg": round(fov_y, 3),
            "focal_px": round(float(req.geom.focal_px), 3),
            "image_hw": [inner_h, inner_w],
            "pivot_depth_m": round(float(req.pivot_depth_m), 4),
        },
        "street_ply": "street_3dgs.ply",
        "fused_ply": "fused_3dgs.ply" if fused_copy.is_file() else None,
        "street_splats": street_splats,
        "objects": obj_records,
    }
    scene_path = out / "scene.json"
    tmp = out / "scene.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(scene_path)
    return scene_path


__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "HybridExportRequest",
    "LoadedObjectsBundle",
    "ObjectMeshEntry",
    "export_hybrid_scene_bundle",
    "linear_to_srgb",
    "load_objects_gaussians",
    "load_objects_masks",
    "run_auto_objects_extractor",
]
