"""Bridge invoking isolated ``tools/gs_refine`` for Full Scene Web UI jobs."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from plyfile import PlyData

from splat_studio.model import read_image

__all__ = [
    "FULL_QUALITY_CHOICES",
    "FullPreset",
    "auto_max_tilt_deg",
    "build_gs_refine_cmd",
    "gs_refine_status",
    "pack_full_sh_ply_to_splat",
    "preset_for_quality",
    "resolve_gs_refine_python",
    "run_gs_refine_full_scene",
]

FULL_QUALITY_CHOICES: tuple[str, ...] = ("fast", "high", "full")
_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_STAGE_RE = re.compile(r"\[gs-refine\]\s+([a-z0-9_]+):\s+([0-9.]+)s")
_CHUNK_SIZE = 250_000


@dataclass(frozen=True)
class FullPreset:
    """Resolution, tiling, optimization, and splat budget preset."""

    max_edge: int
    tiled: bool
    tile_size: int
    rounds: int
    views_per_round: int
    warm_steps: int
    round_steps: int
    init_splats: int
    max_splats: int


_PRESETS: dict[str, FullPreset] = {
    "fast": FullPreset(
        max_edge=1024,
        tiled=False,
        tile_size=1024,
        rounds=1,
        views_per_round=8,
        warm_steps=400,
        round_steps=500,
        init_splats=300_000,
        max_splats=600_000,
    ),
    "high": FullPreset(
        max_edge=2560,
        tiled=True,
        tile_size=1024,
        rounds=2,
        views_per_round=8,
        warm_steps=900,
        round_steps=1200,
        init_splats=800_000,
        max_splats=1_500_000,
    ),
    "full": FullPreset(
        max_edge=4580,
        tiled=True,
        tile_size=1280,
        rounds=2,
        views_per_round=8,
        warm_steps=1200,
        round_steps=1600,
        init_splats=1_200_000,
        max_splats=2_000_000,
    ),
}

_STAGE_MAP: dict[str, tuple[str, str, int]] = {
    "stage0_objects": ("objects", "reconstructing", 25),
    "stage1_geometry": ("geometry", "predicting", 40),
    "stage2_init": ("geometry", "predicting", 48),
    "stage3_warm_fit": ("warm_fit", "optimizing", 60),
    "stage4_round1": ("refine", "refining", 76),
    "stage4_round2": ("refine", "refining", 88),
    "stage5_export": ("pack", "packing", 94),
}


@dataclass(frozen=True)
class CmdSpec:
    """Bundled arguments for ``build_gs_refine_cmd``."""

    source: Path
    ply_out: Path
    quality: str
    auto_objects: bool
    max_tilt_deg: float
    objects_bundle_dir: Path | None = None
    export_meshes: bool = False
    object_preset: str = "vehicles"
    hybrid_dir: Path | None = None


def preset_for_quality(quality: str) -> FullPreset:
    """Return the ``FullPreset`` for ``'fast'``, ``'high'``, or ``'full'``."""
    key = quality.strip().lower()
    if key not in _PRESETS:
        raise ValueError(
            f"Quality must be one of {FULL_QUALITY_CHOICES}, got {quality!r}."
        )
    return _PRESETS[key]


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_gs_refine_python(repo_root: Path | None = None) -> Path | None:
    """Locate the isolated ``tools/gs_refine/.venv`` Python executable."""
    root = repo_root or _default_repo_root()
    candidates = (
        root / "tools" / "gs_refine" / ".venv" / "Scripts" / "python.exe",
        root / "tools" / "gs_refine" / ".venv" / "bin" / "python",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def gs_refine_status(repo_root: Path | None = None) -> tuple[bool, str | None]:
    """Return whether CUDA ``gs-refine`` subprocess execution is available."""
    if not torch.cuda.is_available():
        return False, "CUDA GPU unavailable; using quick MoGe-3 fallback."
    py = resolve_gs_refine_python(repo_root)
    if py is None:
        return (
            False,
            (
                "tools/gs_refine/.venv missing; run "
                "'uv --directory tools/gs_refine sync --python 3.10'."
            ),
        )
    return True, None


def auto_max_tilt_deg(width: int, height: int, focal_px: float) -> float:
    """Scale orbit tilt angle conservatively from horizontal camera FOV."""
    del height
    fov_x_deg = 2.0 * math.degrees(
        math.atan(width / (2.0 * max(float(focal_px), 1e-3)))
    )
    return round(min(18.0, max(6.0, 0.45 * fov_x_deg)), 2)


def build_gs_refine_cmd(py_exe: Path, spec: CmdSpec) -> list[str]:
    """Construct the ``python -m gs_refine`` CLI command line."""
    preset = preset_for_quality(spec.quality)
    max_splats = (
        max(preset.max_splats, 2_000_000)
        if (spec.auto_objects and preset.tiled)
        else (
            max(preset.max_splats, 1_000_000)
            if spec.auto_objects
            else preset.max_splats
        )
    )
    cmd = [
        str(py_exe),
        "-m",
        "gs_refine",
        str(spec.source),
        "-o",
        str(spec.ply_out),
        "--max-edge",
        str(preset.max_edge),
        "--max-tilt",
        f"{spec.max_tilt_deg:.2f}",
        "--rounds",
        str(preset.rounds),
        "--views-per-round",
        str(preset.views_per_round),
        "--warm-steps",
        str(preset.warm_steps),
        "--round-steps",
        str(preset.round_steps),
        "--init-splats",
        str(min(preset.init_splats, max_splats)),
        "--max-splats",
        str(max_splats),
        "--moge-version",
        "3",
    ]
    if preset.tiled:
        cmd.extend(["--tiled", "--tile-size", str(preset.tile_size)])
    if spec.hybrid_dir is not None:
        cmd.extend(["--hybrid-dir", str(spec.hybrid_dir)])
    if spec.auto_objects:
        cmd.append("--auto-objects")
        if spec.object_preset:
            cmd.extend(["--class-preset", spec.object_preset])
        if spec.objects_bundle_dir is not None:
            cmd.extend(["--preview-dir", str(spec.objects_bundle_dir)])
        if spec.export_meshes and spec.hybrid_dir is not None:
            cmd.extend(
                [
                    "--mesh-tex-size",
                    "2048",
                    "--max-mesh-faces",
                    "50000",
                ]
            )
            if preset.tiled:
                cmd.extend(["--max-objects", "12"])
    return cmd


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    return env


def _sigmoid_np(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    clipped = np.clip(x, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float32)


def _quat_scale_to_cov_np(
    quats: npt.NDArray[np.float32],
    scales: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    rot = np.stack(
        [
            np.stack(
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - w * z),
                    2 * (x * z + w * y),
                ],
                axis=-1,
            ),
            np.stack(
                [
                    2 * (x * y + w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - w * x),
                ],
                axis=-1,
            ),
            np.stack(
                [
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )
    rs = rot * scales[:, None, :]
    return np.asarray(np.matmul(rs, np.swapaxes(rs, -1, -2)), dtype=np.float32)


def _transform_ndc_chunk(
    quats: npt.NDArray[np.float32],
    scales: npt.NDArray[np.float32],
    sx: float,
    sy: float,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    cov = _quat_scale_to_cov_np(quats, scales)
    diag = np.array([sx, sy, 1.0], dtype=np.float32)
    cov_ndc = cov * (diag[None, :, None] * diag[None, None, :])
    cov_t = torch.from_numpy(cov_ndc)
    evals, evecs = torch.linalg.eigh(cov_t)
    det = torch.det(evecs)
    evecs = torch.where(
        det.unsqueeze(-1).unsqueeze(-1) < 0,
        torch.cat([-evecs[..., :1], evecs[..., 1:]], dim=-1),
        evecs,
    )
    new_scales = torch.sqrt(evals.clamp(min=1e-16))
    # Convert 3x3 rotation matrix to (w, x, y, z) quaternion via Shepperd.
    m = evecs
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    qw = torch.sqrt((1.0 + tr).clamp(min=1e-12)) * 0.5
    qx = (m[:, 2, 1] - m[:, 1, 2]) / (4.0 * qw).clamp(min=1e-12)
    qy = (m[:, 0, 2] - m[:, 2, 0]) / (4.0 * qw).clamp(min=1e-12)
    qz = (m[:, 1, 0] - m[:, 0, 1]) / (4.0 * qw).clamp(min=1e-12)
    q = torch.stack([qw, qx, qy, qz], dim=-1)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    # Use scipy-free exact eigvec-to-quat for tr<=0 rows via numpy fallback.
    bad = (tr <= -0.5).cpu().numpy()
    q_np = np.asarray(q.numpy(), dtype=np.float32)
    if np.any(bad):
        from scipy.spatial.transform import Rotation

        xyzw = Rotation.from_matrix(evecs[bad].numpy()).as_quat()
        q_np[bad] = np.asarray(xyzw[:, [3, 0, 1, 2]], dtype=np.float32)
    return q_np, np.asarray(new_scales.numpy(), dtype=np.float32)


def _read_ply_arrays(
    ply_path: Path,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(
        np.float32
    )
    scales = np.exp(
        np.clip(
            np.stack(
                [v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1
            ).astype(np.float32),
            -15.0,
            10.0,
        )
    )
    quats = np.stack(
        [v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1
    ).astype(np.float32)
    opac = _sigmoid_np(np.asarray(v["opacity"], dtype=np.float32))
    return xyz, f_dc, scales, quats, opac


def pack_full_sh_ply_to_splat(
    ply_path: Path,
    splat_out: Path,
    cam_spec: tuple[float, tuple[int, int]],
    limit: int,
) -> dict[str, int | float]:
    """Convert a metric Full-SH ``gs-refine`` ``.ply`` to viewer ``.splat``.

    Applies the exact ``diag(2*f/W, 2*f/H, 1)`` NDC scaling expected by
    ``web/viewer.js`` and preserves sRGB directly without double gamma.

    Args:
        ply_path: Path to the metric binary Full-SH ``.ply`` file.
        splat_out: Destination path for the packed 32-byte ``.splat`` file.
        cam_spec: Tuple ``(focal_px, (height, width))``.
        limit: Maximum number of splats retained in ``splat_out``.

    Returns:
        Summary dictionary with ``splats``, ``predicted``, and ``depth``.
    """
    focal_px, (height, width) = cam_spec
    xyz, f_dc, scales, quats, opac = _read_ply_arrays(ply_path)
    total = len(xyz)
    q_norm = np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = np.where(
        q_norm > 1e-8, quats / np.maximum(q_norm, 1e-8), [1.0, 0.0, 0.0, 0.0]
    ).astype(np.float32)
    valid = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & np.isfinite(f_dc).all(axis=1)
        & np.isfinite(opac)
        & (xyz[:, 2] > 0.0)
        & (scales > 0.0).all(axis=1)
        & (opac >= 1.0 / 255.0)
    )
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise ValueError("gs-refine exported an empty scene.")
    if len(indices) > limit:
        alpha = opac[indices]
        indices = indices[np.argpartition(alpha, -limit)[-limit:]]
    sx = 2.0 * float(focal_px) / max(float(width), 1.0)
    sy = 2.0 * float(focal_px) / max(float(height), 1.0)
    pos_ndc = xyz[indices].copy()
    pos_ndc[:, 0] *= sx
    pos_ndc[:, 1] *= sy
    cam_xy = (
        width / (2.0 * max(focal_px, 1e-3)),
        height / (2.0 * max(focal_px, 1e-3)),
    )
    dist_sq = (
        (pos_ndc[:, 0] * cam_xy[0]) ** 2
        + (pos_ndc[:, 1] * cam_xy[1]) ** 2
        + pos_ndc[:, 2] ** 2
    )
    order = np.argsort(-dist_sq, kind="stable")
    sel_idx = indices[order]
    sel_pos = pos_ndc[order]
    n_sel = len(sel_idx)
    out_q = np.empty((n_sel, 4), dtype=np.float32)
    out_s = np.empty((n_sel, 3), dtype=np.float32)
    for start in range(0, n_sel, _CHUNK_SIZE):
        end = min(n_sel, start + _CHUNK_SIZE)
        sl = sel_idx[start:end]
        out_q[start:end], out_s[start:end] = _transform_ndc_chunk(
            quats[sl], scales[sl], sx, sy
        )
    srgb = np.clip(f_dc[sel_idx] * _SH_C0 + 0.5, 0.0, 1.0)
    rgba = np.column_stack((srgb, opac[sel_idx].clip(0.0, 1.0)))
    packed = np.empty((n_sel, 32), dtype=np.uint8)
    packed[:, :24].view("<f4").reshape(-1, 6)[:] = np.column_stack(
        (sel_pos, out_s)
    )
    packed[:, 24:28] = np.rint(rgba * 255.0).astype(np.uint8)
    packed[:, 28:32] = (
        np.rint(out_q * 127.0 + 128.0).clip(1, 255).astype(np.uint8)
    )
    packed.tofile(splat_out)
    return {
        "splats": n_sel,
        "predicted": total,
        "depth": float(np.median(sel_pos[:, 2])),
    }


def _stream_gs_refine_stderr(
    proc: subprocess.Popen[str],
    publish: Callable[[str, int], None],
    step: Callable[[str], None],
) -> tuple[dict[str, float], list[str]]:
    timings: dict[str, float] = {}
    tail: deque[str] = deque(maxlen=25)
    assert proc.stderr is not None
    for raw_line in proc.stderr:
        line = raw_line.strip()
        if not line:
            continue
        tail.append(line)
        match = _STAGE_RE.search(line)
        if not match:
            continue
        stage_key, elapsed_s = match.group(1), float(match.group(2))
        mapped = _STAGE_MAP.get(stage_key)
        if mapped is None:
            continue
        ui_step, ui_phase, pct = mapped
        timings[ui_step] = round(timings.get(ui_step, 0.0) + elapsed_s, 3)
        step(ui_step)
        publish(ui_phase, pct)
    return timings, list(tail)


def run_gs_refine_full_scene(
    request: Any,  # FullSceneRequest avoids circular import with pipeline.py.
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run isolated ``gs-refine`` for Full Scene and pack viewer ``.splat``.

    Retains the lossless Full-SH ``.ply`` at ``splat_out.with_suffix('.ply')``.
    """
    root = repo_root or _default_repo_root()
    py_exe = resolve_gs_refine_python(root)
    if py_exe is None:
        raise RuntimeError("tools/gs_refine/.venv Python executable not found.")
    rgb_raw, focal = read_image(request.source)
    height, width = rgb_raw.shape[:2]
    quality = str(getattr(request, "quality", "high"))
    auto_objects = bool(getattr(request, "auto_objects", False))
    export_meshes = bool(getattr(request, "export_meshes", False))
    object_preset = str(getattr(request, "object_preset", "vehicles"))
    hybrid_dir_raw = getattr(request, "hybrid_dir", None)
    hybrid_dir = Path(hybrid_dir_raw) if hybrid_dir_raw is not None else None
    max_tilt = auto_max_tilt_deg(width, height, focal)
    ply_out = request.splat_out.with_suffix(".ply")
    request.step("objects" if auto_objects else "geometry")
    request.publish("reconstructing" if auto_objects else "predicting", 22)
    with tempfile.TemporaryDirectory(prefix="gs-refine-obj-") as tmp_dir:
        cmd = build_gs_refine_cmd(
            py_exe,
            CmdSpec(
                source=request.source,
                ply_out=ply_out,
                quality=quality,
                auto_objects=auto_objects,
                max_tilt_deg=max_tilt,
                objects_bundle_dir=Path(tmp_dir) if auto_objects else None,
                export_meshes=export_meshes,
                object_preset=object_preset,
                hybrid_dir=hybrid_dir,
            ),
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(root / "tools" / "gs_refine"),
            env=_clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        timings, tail = _stream_gs_refine_stderr(
            proc, request.publish, request.step
        )
        rc = proc.wait()
    if rc != 0:
        detail = tail[-1] if tail else f"exit code {rc}"
        raise RuntimeError(f"gs-refine failed: {detail}")
    request.step("pack")
    request.publish("packing", 95)
    t_pack = time.perf_counter()
    from splat_studio.viewer_pack import pack_full_sh_ply_to_spv1

    spv1_out = request.splat_out.with_suffix(".spv1")
    spv1_meta = pack_full_sh_ply_to_spv1(ply_out, spv1_out, limit=request.limit)
    pack_full_sh_ply_to_splat(
        ply_out,
        request.splat_out,
        (focal, (height, width)),
        min(request.limit, 1_000_000),
    )
    timings["pack"] = round(time.perf_counter() - t_pack, 3)
    has_hybrid = (
        hybrid_dir is not None and (hybrid_dir / "scene.json").is_file()
    )
    return {
        "splats": spv1_meta["splats"],
        "predicted": spv1_meta["predicted"],
        "depth": spv1_meta["depth"],
        "sh_degree": spv1_meta["sh_degree"],
        "antialiased": bool(spv1_meta["antialiased"]),
        "ewa_filter": float(spv1_meta["ewa_filter"]),
        "max_tilt_deg": max_tilt,
        "width": int(width),
        "height": int(height),
        "focal": float(focal),
        "backend": "gs_refine",
        "mode": "full",
        "quality": quality,
        "auto_objects": auto_objects,
        "export_meshes": export_meshes,
        "object_preset": object_preset,
        "has_hybrid": has_hybrid,
        "timings": timings,
    }
