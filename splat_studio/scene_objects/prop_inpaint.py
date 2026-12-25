"""Non-destructive 3D splat cutout and LaMa/MoGe-3 background inpainting."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from splat_studio.gaussians import Gaussians3D, linear_to_srgb, rgb_to_sh0
from splat_studio.layered.bg_align import (
    MogeBgAlignInput,
    align_moge_background,
)
from splat_studio.layered.foreground import ForegroundGeometryModel
from splat_studio.layered.inpaint import BackgroundInpainter
from splat_studio.model import read_image

STREET_PLY_NAME = "street_3dgs.ply"
STREET_BASE_PLY_NAME = "street_3dgs_base.ply"

_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_INIT_OPACITY = 0.95
_INIT_OPACITY_LOGIT = math.log(_INIT_OPACITY / (1.0 - _INIT_OPACITY))
_FOOTPRINT_FACTOR = 1.25
_NORMAL_THICKNESS_RATIO = 0.15
_MAX_GRAZING_STRETCH = 4.0
_MIN_RADIUS = 1e-6
_MAX_RADIUS = 10.0
_MIN_DEPTH = 0.05
_MAX_CUT_DEPTH = 400.0
_DEPTH_SCALE_MIN = 0.5
_DEPTH_SCALE_MAX = 2.0
_SEAM_COLLAR_PX = 2
_DEFAULT_NORMAL = np.array([0.0, 0.0, -1.0], dtype=np.float32)
_DEFAULT_VIEW = np.array([0.0, 0.0, 1.0], dtype=np.float32)


@dataclass(frozen=True)
class CutoutInpaintRequest:
    """Bundled inputs for ``apply_prop_cutout_inpaint``."""

    source_path: Path
    hybrid_dir: Path
    device: torch.device
    focal_px: float | None = None
    item_ids: tuple[str, ...] | None = None
    max_edge: int = 1536
    dilate_px: int = 6
    precomputed_fg: (
        tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None
    ) = None


@dataclass(frozen=True)
class CutoutInpaintResult:
    """Summary returned after cutting out props or restoring the street PLY."""

    cutout_ids: tuple[str, ...]
    removed_splats: int
    added_splats: int
    total_street_splats: int
    street_rev: int
    street_has_backup: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize result fields into a JSON-compatible dictionary."""
        return {
            "cutout_ids": list(self.cutout_ids),
            "removed_splats": self.removed_splats,
            "added_splats": self.added_splats,
            "total_street_splats": self.total_street_splats,
            "street_rev": self.street_rev,
            "street_has_backup": self.street_has_backup,
        }


@dataclass(frozen=True)
class _ActivePropEntry:
    entry: dict[str, Any]
    item_id: str
    raw_mask: npt.NDArray[np.bool_]
    dil_mask: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class _CameraProj:
    focal_px: float
    img_h: int
    img_w: int


@dataclass(frozen=True)
class _PlyLiftInput:
    dtype: np.dtype[Any]
    points_3d: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    rgb_srgb: npt.NDArray[np.uint8]
    mask: npt.NDArray[np.bool_]
    focal_px: float


@dataclass(frozen=True)
class _CutoutStats:
    kept_verts: npt.NDArray[np.void]
    removed_count: int
    fallback_splats: dict[str, str]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(path)


def _read_manifest(hybrid_dir: Path) -> dict[str, Any]:
    scene_path = hybrid_dir / "scene.json"
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing hybrid manifest: {scene_path}")
    with scene_path.open("r", encoding="utf-8") as handle:
        raw: object = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid manifest JSON: {scene_path}")
    return raw


def _write_ply_verts_atomic(verts: npt.NDArray[np.void], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".ply.tmp")
    el = PlyElement.describe(verts, "vertex")
    try:
        with tmp.open("wb") as handle:
            PlyData([el], text=False, byte_order="<").write(handle)
        tmp.replace(dst)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _read_ply_verts(ply_path: Path) -> npt.NDArray[np.void]:
    with ply_path.open("rb") as handle:
        ply = PlyData.read(handle)
    arr: npt.NDArray[np.void] = np.asarray(ply["vertex"].data)
    return arr


def ensure_street_backup(hybrid_dir: Path) -> Path:
    """Create a true file copy ``street_3dgs_base.ply`` if not yet present.

    Copies via ``shutil.copy2`` into a temporary file before atomic replace so
    any hardlink between ``street_3dgs.ply`` and ``../scene.ply`` is preserved
    safely without ever mutating the original source file.
    """
    base_path = hybrid_dir / STREET_BASE_PLY_NAME
    if base_path.is_file():
        return base_path
    street_path = hybrid_dir / STREET_PLY_NAME
    if not street_path.is_file():
        raise FileNotFoundError(f"Missing street PLY: {street_path}")
    tmp = base_path.with_suffix(".ply.tmp")
    shutil.copy2(street_path, tmp)
    tmp.replace(base_path)
    return base_path


def _set_cutout_flags(
    manifest: dict[str, Any], active_ids: set[str] | None
) -> None:
    for key in ("objects", "instances"):
        items = manifest.get(key)
        if not isinstance(items, list):
            continue
        for entry in items:
            if not isinstance(entry, dict):
                continue
            item_id = str(entry.get("id", ""))
            is_prompt = entry.get("source") == "prompt" or bool(
                entry.get("mask_file")
            )
            if not is_prompt:
                continue
            if active_ids is None:
                entry["cutout_applied"] = False
            else:
                entry["cutout_applied"] = item_id in active_ids


def restore_street_from_backup(hybrid_dir: Path) -> CutoutInpaintResult:
    """Restore ``street_3dgs.ply`` losslessly from ``street_3dgs_base.ply``."""
    base_path = hybrid_dir / STREET_BASE_PLY_NAME
    if not base_path.is_file():
        raise FileNotFoundError(f"No street backup found: {base_path}")
    street_path = hybrid_dir / STREET_PLY_NAME
    tmp = street_path.with_suffix(".ply.tmp")
    shutil.copy2(base_path, tmp)
    tmp.replace(street_path)
    total = int(_read_ply_verts(street_path).shape[0])
    manifest = _read_manifest(hybrid_dir)
    rev = int(manifest.get("street_rev", 0)) + 1
    manifest["street_splats"] = total
    manifest["street_rev"] = rev
    manifest["street_has_backup"] = True
    _set_cutout_flags(manifest, None)
    _write_json_atomic(hybrid_dir / "scene.json", manifest)
    return CutoutInpaintResult(
        cutout_ids=(),
        removed_splats=0,
        added_splats=0,
        total_street_splats=total,
        street_rev=rev,
        street_has_backup=True,
    )


def _resize_work(
    rgb: npt.NDArray[np.uint8], max_edge: int
) -> tuple[npt.NDArray[np.uint8], float]:
    height, width = rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_edge:
        return rgb, 1.0
    scale = max_edge / float(long_edge)
    nw = max(8, (round(width * scale) // 8) * 8)
    nh = max(8, (round(height * scale) // 8) * 8)
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8), nw / float(width)


def _load_mask_resized(
    mask_path: Path, target_hw: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    th, tw = target_hw
    with Image.open(mask_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    if gray.shape[:2] != (th, tw):
        gray = np.asarray(
            cv2.resize(gray, (tw, th), interpolation=cv2.INTER_NEAREST),
            dtype=np.uint8,
        )
    return np.asarray(gray >= 128, dtype=bool)


def _dilate_bool(
    mask: npt.NDArray[np.bool_], radius_px: int
) -> npt.NDArray[np.bool_]:
    if radius_px <= 0 or not np.any(mask):
        return mask.copy()
    ksize = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    return np.asarray(out, dtype=bool)


def _entry_is_active(entry: dict[str, Any], item_ids: set[str] | None) -> bool:
    item_id = str(entry.get("id", ""))
    if item_ids is not None:
        return item_id in item_ids
    if entry.get("visible", True) is False:
        return False
    return str(entry.get("display", "mesh")) != "off"


def _collect_active_prop_entries(
    manifest: dict[str, Any],
    hybrid_dir: Path,
    target_hw: tuple[int, int],
    item_ids: tuple[str, ...] | None,
    dilate_px: int,
) -> list[_ActivePropEntry]:
    id_set = set(item_ids) if item_ids is not None else None
    active: list[_ActivePropEntry] = []
    for key in ("objects", "instances"):
        items = manifest.get(key)
        if not isinstance(items, list):
            continue
        for entry in items:
            if not isinstance(entry, dict):
                continue
            mask_rel = entry.get("mask_file")
            if not mask_rel or not _entry_is_active(entry, id_set):
                continue
            mask_path = hybrid_dir / str(mask_rel)
            if not mask_path.is_file():
                continue
            raw_m = _load_mask_resized(mask_path, target_hw)
            if not np.any(raw_m):
                continue
            active.append(
                _ActivePropEntry(
                    entry=entry,
                    item_id=str(entry.get("id", "")),
                    raw_mask=raw_m,
                    dil_mask=_dilate_bool(raw_m, dilate_px),
                )
            )
    return active


def _project_verts_to_grid(
    verts: npt.NDArray[np.void],
    proj: _CameraProj,
    grid_hw: tuple[int, int],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    x = np.asarray(verts["x"], dtype=np.float32)
    y = np.asarray(verts["y"], dtype=np.float32)
    z = np.asarray(verts["z"], dtype=np.float32)
    safe_z = np.maximum(z, 1e-4)
    u = (x / safe_z) * (proj.focal_px / max(float(proj.img_w), 1.0)) + 0.5
    v = (y / safe_z) * (proj.focal_px / max(float(proj.img_h), 1.0)) + 0.5
    in_b = (
        np.isfinite(z)
        & (z > _MIN_DEPTH)
        & (u >= 0.0)
        & (u <= 1.0)
        & (v >= 0.0)
        & (v <= 1.0)
    )
    gh, gw = grid_hw
    ux = np.clip((u * (gw - 1)).round().astype(np.int32), 0, gw - 1)
    vy = np.clip((v * (gh - 1)).round().astype(np.int32), 0, gh - 1)
    return np.asarray(in_b, dtype=bool), vy, ux


def _estimate_ply_depth_scale(
    verts: npt.NDArray[np.void],
    proj: _CameraProj,
    fg_z: npt.NDArray[np.float32],
    union_dil: npt.NDArray[np.bool_],
) -> float:
    in_b, vy, ux = _project_verts_to_grid(verts, proj, fg_z.shape[:2])
    z_ply = np.asarray(verts["z"], dtype=np.float32)
    z_ref = fg_z[vy, ux]
    valid = (
        in_b
        & (~union_dil[vy, ux])
        & (z_ply > 0.1)
        & np.isfinite(z_ref)
        & (z_ref > 0.1)
    )
    if int(np.count_nonzero(valid)) < 32:
        return 1.0
    ratio = float(np.median(z_ply[valid] / z_ref[valid]))
    return float(np.clip(ratio, _DEPTH_SCALE_MIN, _DEPTH_SCALE_MAX))


def _build_z_cutoff_map(
    active: list[_ActivePropEntry],
    fg_z: npt.NDArray[np.float32],
    ply_depth_scale: float,
) -> npt.NDArray[np.float32]:
    z_cut = np.zeros(fg_z.shape[:2], dtype=np.float32)
    for item in active:
        vals = fg_z[item.raw_mask]
        finite = vals[np.isfinite(vals) & (vals > _MIN_DEPTH)]
        z_obj_90 = float(np.percentile(finite, 90)) if finite.size else 20.0
        base_z = np.where(
            np.isfinite(fg_z) & (fg_z > _MIN_DEPTH), fg_z, z_obj_90
        )
        local_cut = (
            np.minimum(_MAX_CUT_DEPTH, np.maximum(base_z, z_obj_90) * 1.2 + 0.5)
            * ply_depth_scale
        ).astype(np.float32)
        z_cut = np.where(item.dil_mask, np.maximum(z_cut, local_cut), z_cut)
    return z_cut


def cutout_street_splats(
    verts: npt.NDArray[np.void],
    proj: _CameraProj,
    fg_z: npt.NDArray[np.float32],
    active: list[_ActivePropEntry],
    hybrid_dir: Path,
) -> _CutoutStats:
    """Remove depth-gated foreground splats for active items and save fallbacks.

    Preserves deeper background/sky splats behind each object mask. For active
    items without an exported ``splat_file``, writes their removed street
    splats to ``objects/<id>_splat.ply`` for live Splat fallback toggling.
    """
    union_dil = np.zeros(fg_z.shape[:2], dtype=bool)
    for item in active:
        union_dil |= item.dil_mask
    d_scale = _estimate_ply_depth_scale(verts, proj, fg_z, union_dil)
    z_cut = _build_z_cutoff_map(active, fg_z, d_scale)
    in_b, vy, ux = _project_verts_to_grid(verts, proj, fg_z.shape[:2])
    z_ply = np.asarray(verts["z"], dtype=np.float32)
    cut_mask = in_b & union_dil[vy, ux] & (z_ply <= z_cut[vy, ux])
    fallback_splats: dict[str, str] = {}
    for item in active:
        rel = item.entry.get("splat_file")
        if rel and (hybrid_dir / str(rel)).is_file():
            continue
        item_sel = cut_mask & item.dil_mask[vy, ux]
        if int(np.count_nonzero(item_sel)) == 0:
            continue
        out_rel = f"objects/{item.item_id}_splat.ply"
        _write_ply_verts_atomic(verts[item_sel], hybrid_dir / out_rel)
        fallback_splats[item.item_id] = out_rel
    kept = verts[~cut_mask]
    return _CutoutStats(
        kept_verts=kept,
        removed_count=int(np.count_nonzero(cut_mask)),
        fallback_splats=fallback_splats,
    )


def _normalize_rows(
    vectors: npt.NDArray[np.float32],
    fallback: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    finite = np.isfinite(vectors).all(axis=-1, keepdims=True)
    safe = np.where(finite, vectors, fallback)
    norms = np.linalg.norm(safe, axis=-1, keepdims=True)
    valid = finite & (norms > 1e-6)
    unit = np.where(valid, safe / np.maximum(norms, 1e-6), fallback)
    return np.asarray(unit, dtype=np.float32)


def _normals_to_quats_wxyz(
    normals: npt.NDArray[np.float32],
    view_dirs: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    unit_v = _normalize_rows(view_dirs, _DEFAULT_VIEW)
    unit_n = _normalize_rows(normals, _DEFAULT_NORMAL)
    dots = np.sum(unit_n * unit_v, axis=-1, keepdims=True)
    unit_n = np.where(dots > 0.0, -unit_n, unit_n)
    v_tan = unit_v - np.sum(unit_n * unit_v, axis=-1, keepdims=True) * unit_n
    tan_n = np.linalg.norm(v_tan, axis=-1, keepdims=True)
    use_x = np.abs(unit_n[:, :1]) < 0.9
    x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ref = np.where(use_x, x_ax, y_ax)
    fb = _normalize_rows(
        ref - np.sum(ref * unit_n, axis=-1, keepdims=True) * unit_n, x_ax
    )
    t1_raw = np.where(tan_n > 1e-5, v_tan / np.maximum(tan_n, 1e-6), fb)
    t2 = _normalize_rows(np.cross(unit_n, t1_raw).astype(np.float32), y_ax)
    t1 = _normalize_rows(np.cross(t2, unit_n).astype(np.float32), x_ax)
    rot_mats = np.stack([t1, t2, unit_n], axis=-1).astype(np.float32)
    quats_xyzw = Rotation.from_matrix(rot_mats).as_quat().astype(np.float32)
    quats_wxyz = np.asarray(quats_xyzw[:, [3, 0, 1, 2]], dtype=np.float32)
    qn = np.maximum(np.linalg.norm(quats_wxyz, axis=-1, keepdims=True), 1e-8)
    return np.asarray(quats_wxyz / qn, dtype=np.float32)


def _compute_log_scales(
    points: npt.NDArray[np.float32],
    normals: npt.NDArray[np.float32],
    focal_px: float,
) -> npt.NDArray[np.float32]:
    unit_v = _normalize_rows(points, _DEFAULT_VIEW)
    unit_n = _normalize_rows(normals, _DEFAULT_NORMAL)
    cos_t = np.abs(np.sum(unit_n * unit_v, axis=-1))
    stretch = 1.0 / np.clip(cos_t, 1.0 / _MAX_GRAZING_STRETCH, 1.0)
    z = np.maximum(points[:, 2], _MIN_DEPTH)
    r_xy = (z / (2.0 * max(focal_px, 1e-3))) * _FOOTPRINT_FACTOR
    radii = np.stack(
        [r_xy * stretch, r_xy, _NORMAL_THICKNESS_RATIO * r_xy], axis=-1
    )
    return np.asarray(
        np.log(np.clip(radii, _MIN_RADIUS, _MAX_RADIUS)), dtype=np.float32
    )


def lift_inpainted_hole_vertices(
    spec: _PlyLiftInput,
) -> npt.NDArray[np.void]:
    """Lift aligned inpainted hole pixels matching an existing PLY dtype."""
    valid = (
        spec.mask
        & np.isfinite(spec.points_3d).all(axis=-1)
        & (spec.points_3d[..., 2] > _MIN_DEPTH)
        & np.isfinite(spec.normals).all(axis=-1)
    )
    n_pts = int(np.count_nonzero(valid))
    out: npt.NDArray[np.void] = np.zeros(n_pts, dtype=spec.dtype)
    if n_pts == 0:
        return out
    pts = spec.points_3d[valid].astype(np.float32)
    nrm = spec.normals[valid].astype(np.float32)
    srgb = spec.rgb_srgb[valid].astype(np.float32) / 255.0
    f_dc = (srgb - 0.5) / _SH_C0
    log_s = _compute_log_scales(pts, nrm, spec.focal_px)
    quats = _normals_to_quats_wxyz(nrm, pts)
    out["x"] = pts[:, 0]
    out["y"] = pts[:, 1]
    out["z"] = pts[:, 2]
    for idx in range(3):
        out[f"f_dc_{idx}"] = f_dc[:, idx]
        out[f"scale_{idx}"] = log_s[:, idx]
    out["opacity"] = np.full(n_pts, _INIT_OPACITY_LOGIT, dtype=np.float32)
    for idx in range(4):
        out[f"rot_{idx}"] = quats[:, idx]
    return out


def save_metric_gaussians_ply(gaussians: Gaussians3D, output_path: Path) -> int:
    """Export metric OpenCV ``Gaussians3D`` (linear RGB) to degree-0 PLY."""
    pos = gaussians.mean_vectors.reshape(-1, 3).detach().float().cpu().numpy()
    scales = (
        gaussians.singular_values.reshape(-1, 3)
        .clamp(min=_MIN_RADIUS, max=_MAX_RADIUS)
        .detach()
        .float()
        .cpu()
    )
    log_s = torch.log(scales).numpy()
    quats_t = gaussians.quaternions.reshape(-1, 4).detach().float().cpu()
    q_norm = torch.linalg.norm(quats_t, dim=-1, keepdim=True).clamp(min=1e-8)
    quats = (quats_t / q_norm).numpy()
    lin_rgb = gaussians.colors.reshape(-1, 3).detach().float().cpu()
    f_dc = rgb_to_sh0(linear_to_srgb(lin_rgb)).numpy()
    opac = (
        gaussians.opacities.reshape(-1)
        .clamp(1e-5, 1.0 - 1e-5)
        .detach()
        .float()
        .cpu()
    )
    opac_logit = torch.logit(opac).numpy()
    valid = (
        np.isfinite(pos).all(axis=-1)
        & np.isfinite(log_s).all(axis=-1)
        & np.isfinite(quats).all(axis=-1)
        & np.isfinite(f_dc).all(axis=-1)
        & np.isfinite(opac_logit)
        & (pos[:, 2] > _MIN_DEPTH)
    )
    n_pts = int(np.count_nonzero(valid))
    fields = (
        ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    arr: npt.NDArray[np.void] = np.zeros(
        n_pts, dtype=[(name, "<f4") for name in fields]
    )
    if n_pts == 0:
        _write_ply_verts_atomic(arr, output_path)
        return 0
    arr["x"] = pos[valid, 0]
    arr["y"] = pos[valid, 1]
    arr["z"] = pos[valid, 2]
    for idx in range(3):
        arr[f"f_dc_{idx}"] = f_dc[valid, idx]
        arr[f"scale_{idx}"] = log_s[valid, idx]
    arr["opacity"] = opac_logit[valid]
    for idx in range(4):
        arr[f"rot_{idx}"] = quats[valid, idx]
    _write_ply_verts_atomic(arr, output_path)
    return n_pts


def _resize_fg_geometry(
    fg_pair: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]],
    target_hw: tuple[int, int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    pts, nrm = fg_pair
    th, tw = target_hw
    if pts.shape[:2] == (th, tw):
        return pts, nrm
    pts_r = np.asarray(
        cv2.resize(pts, (tw, th), interpolation=cv2.INTER_NEAREST),
        dtype=np.float32,
    )
    nrm_r = np.asarray(
        cv2.resize(nrm, (tw, th), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )
    return pts_r, _normalize_rows(
        nrm_r.reshape(-1, 3), _DEFAULT_NORMAL
    ).reshape(th, tw, 3)


def _predict_moge_pair(
    rgb: npt.NDArray[np.uint8], focal_px: float, device: torch.device
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    model = ForegroundGeometryModel(moge_version=3)
    try:
        return model.predict(rgb, focal_px, device)
    finally:
        model.unload()


def _inpaint_with_lama(
    rgb: npt.NDArray[np.uint8],
    hole_u8: npt.NDArray[np.uint8],
    device: torch.device,
) -> npt.NDArray[np.uint8]:
    inpainter = BackgroundInpainter()
    try:
        return inpainter.inpaint(rgb, hole_u8, device)
    finally:
        inpainter.unload()


def _resolve_cam_proj(
    manifest: dict[str, Any],
    fallback_focal: float,
    fallback_hw: tuple[int, int],
) -> _CameraProj:
    cam = manifest.get("camera")
    if isinstance(cam, dict):
        f_raw = cam.get("focal_px")
        hw_raw = cam.get("image_hw")
        focal = (
            float(f_raw) if isinstance(f_raw, (int, float)) else fallback_focal
        )
        if isinstance(hw_raw, list) and len(hw_raw) == 2:
            return _CameraProj(focal, int(hw_raw[0]), int(hw_raw[1]))
    return _CameraProj(fallback_focal, fallback_hw[0], fallback_hw[1])


def apply_prop_cutout_inpaint(req: CutoutInpaintRequest) -> CutoutInpaintResult:
    """Cut out active prompt items and fill holes via LaMa + MoGe-3.

    Preserves ``street_3dgs_base.ply`` non-destructively so users can restore
    the original street splat cloud or re-run after toggling items off.
    """
    manifest = _read_manifest(req.hybrid_dir)
    rgb_full, exif_focal = read_image(req.source_path)
    full_h, full_w = rgb_full.shape[:2]
    proj = _resolve_cam_proj(
        manifest, float(req.focal_px or exif_focal), (full_h, full_w)
    )
    rgb_work, scale = _resize_work(rgb_full, req.max_edge)
    work_hw = (int(rgb_work.shape[0]), int(rgb_work.shape[1]))
    focal_work = float(req.focal_px or exif_focal) * scale

    active = _collect_active_prop_entries(
        manifest, req.hybrid_dir, work_hw, req.item_ids, req.dilate_px
    )
    if not active:
        base_path = req.hybrid_dir / STREET_BASE_PLY_NAME
        if base_path.is_file():
            return restore_street_from_backup(req.hybrid_dir)
        cur_splats = int(manifest.get("street_splats") or 0)
        return CutoutInpaintResult(
            cutout_ids=(),
            removed_splats=0,
            added_splats=0,
            total_street_splats=cur_splats,
            street_rev=int(manifest.get("street_rev", 0)),
            street_has_backup=False,
        )

    base_path = ensure_street_backup(req.hybrid_dir)
    street_verts = _read_ply_verts(base_path)
    union_dil = np.zeros(work_hw, dtype=bool)
    for item in active:
        union_dil |= item.dil_mask
    hole_u8 = union_dil.astype(np.uint8) * 255

    fg_pts, fg_nrm = (
        _resize_fg_geometry(req.precomputed_fg, work_hw)
        if req.precomputed_fg is not None
        else _predict_moge_pair(rgb_work, focal_work, req.device)
    )
    ply_scale = _estimate_ply_depth_scale(
        street_verts, proj, fg_pts[..., 2], union_dil
    )
    cut_stats = cutout_street_splats(
        street_verts, proj, fg_pts[..., 2], active, req.hybrid_dir
    )
    inpainted_rgb = _inpaint_with_lama(rgb_work, hole_u8, req.device)
    bg_pts, _ = _predict_moge_pair(inpainted_rgb, focal_work, req.device)
    aligned_pts, aligned_nrm = align_moge_background(
        MogeBgAlignInput(
            bg_pts=bg_pts,
            fg_pts=fg_pts,
            fg_nrm=fg_nrm,
            hole_mask=hole_u8,
            focal_px=focal_work,
            pad=0,
        )
    )
    lift_mask = _dilate_bool(union_dil, _SEAM_COLLAR_PX)
    hole_verts = lift_inpainted_hole_vertices(
        _PlyLiftInput(
            dtype=street_verts.dtype,
            points_3d=aligned_pts * ply_scale,
            normals=aligned_nrm,
            rgb_srgb=inpainted_rgb,
            mask=lift_mask,
            focal_px=focal_work,
        )
    )
    merged = np.concatenate([cut_stats.kept_verts, hole_verts], axis=0)
    _write_ply_verts_atomic(merged, req.hybrid_dir / STREET_PLY_NAME)

    active_ids = [item.item_id for item in active]
    active_set = set(active_ids)
    for item in active:
        if item.item_id in cut_stats.fallback_splats:
            item.entry["splat_file"] = cut_stats.fallback_splats[item.item_id]
    _set_cutout_flags(manifest, active_set)
    rev = int(manifest.get("street_rev", 0)) + 1
    manifest["street_splats"] = int(merged.shape[0])
    manifest["street_rev"] = rev
    manifest["street_has_backup"] = True
    _write_json_atomic(req.hybrid_dir / "scene.json", manifest)
    return CutoutInpaintResult(
        cutout_ids=tuple(active_ids),
        removed_splats=cut_stats.removed_count,
        added_splats=int(hole_verts.shape[0]),
        total_street_splats=int(merged.shape[0]),
        street_rev=rev,
        street_has_backup=True,
    )
