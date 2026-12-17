"""Stage 5 corrupt-splat filtering, PLY export, and preview diagnostics."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from plyfile import PlyData, PlyElement

from gs_refine.config import GaussianParams, NovelRender

logger = logging.getLogger(__name__)

_MIN_LOG_SCALE = -14.0
_MAX_LOG_SCALE = 4.0
_MIN_OPACITY = 1.0 / 255.0
_OPACITY_LOGIT_CLAMP = 12.0
_MIN_QUAT_NORM = 1e-8
_MAX_SH_DEGREE = 3
_FFMPEG_TIMEOUT_S = 120
_TURNTABLE_FPS = 30
_TURNTABLE_CRF = "16"
_TURNTABLE_PRESET = "medium"
_TURNTABLE_PROFILE = "high"
_H264_OUTPUT_ARGS = (
    "-vf",
    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
    "-c:v",
    "libx264",
    "-preset",
    _TURNTABLE_PRESET,
    "-crf",
    _TURNTABLE_CRF,
    "-profile:v",
    _TURNTABLE_PROFILE,
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    "-an",
)


def _validate_export_inputs(params: GaussianParams, sh_degree: int) -> int:
    if sh_degree < 0 or sh_degree > _MAX_SH_DEGREE:
        raise ValueError(f"sh_degree must be in 0..3, got {sh_degree}.")
    k_rest = (sh_degree + 1) ** 2 - 1
    n_pts = params.means.shape[0]
    expected_shapes = (
        params.means.shape == (n_pts, 3),
        params.quats.shape == (n_pts, 4),
        params.log_scales.shape == (n_pts, 3),
        params.opacity_logits.shape == (n_pts,),
        params.sh0.shape == (n_pts, 1, 3),
        params.sh_n.ndim == 3
        and params.sh_n.shape[0] == n_pts
        and params.sh_n.shape[1] >= k_rest
        and params.sh_n.shape[2] == 3,
    )
    if not all(expected_shapes):
        raise ValueError("GaussianParams tensor shapes are inconsistent.")
    return k_rest


def _to_cpu_float32(params: GaussianParams) -> GaussianParams:
    return GaussianParams(
        means=params.means.detach().cpu().to(torch.float32),
        quats=params.quats.detach().cpu().to(torch.float32),
        log_scales=params.log_scales.detach().cpu().to(torch.float32),
        opacity_logits=params.opacity_logits.detach().cpu().to(torch.float32),
        sh0=params.sh0.detach().cpu().to(torch.float32),
        sh_n=params.sh_n.detach().cpu().to(torch.float32),
    )


def _valid_gaussian_mask(params: GaussianParams, k_rest: int) -> torch.Tensor:
    n_pts = params.means.shape[0]
    finite_means = torch.isfinite(params.means).all(dim=-1)
    quat_norms = torch.linalg.norm(params.quats, dim=-1)
    valid_quats = torch.isfinite(params.quats).all(dim=-1) & (
        quat_norms > _MIN_QUAT_NORM
    )
    valid_scales = (
        torch.isfinite(params.log_scales).all(dim=-1)
        & (params.log_scales >= _MIN_LOG_SCALE).all(dim=-1)
        & (params.log_scales <= _MAX_LOG_SCALE).all(dim=-1)
    )
    valid_opacity = torch.isfinite(params.opacity_logits) & (
        torch.sigmoid(params.opacity_logits) >= _MIN_OPACITY
    )
    valid_sh0 = torch.isfinite(params.sh0).reshape(n_pts, 3).all(dim=-1)
    mask: torch.Tensor = (
        finite_means & valid_quats & valid_scales & valid_opacity & valid_sh0
    )
    if k_rest > 0:
        sh_slice = params.sh_n[:, :k_rest, :]
        valid_sh_n = torch.isfinite(sh_slice).reshape(n_pts, -1).all(dim=-1)
        mask = torch.logical_and(mask, valid_sh_n)
    return mask


def _filter_params(
    params: GaussianParams, mask: torch.Tensor
) -> GaussianParams:
    return GaussianParams(
        means=params.means[mask],
        quats=params.quats[mask],
        log_scales=params.log_scales[mask],
        opacity_logits=params.opacity_logits[mask],
        sh0=params.sh0[mask],
        sh_n=params.sh_n[mask],
    )


def _ply_field_names(k_rest: int) -> list[str]:
    return (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(3 * k_rest)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )


def _build_vertex_array(
    filtered: GaussianParams,
    k_rest: int,
) -> NDArray[np.void]:
    n_kept = filtered.means.shape[0]
    xyz = filtered.means.numpy()
    zeros_nrm = np.zeros_like(xyz)
    f_dc = filtered.sh0.reshape(n_kept, 3).numpy()
    opacity = (
        filtered.opacity_logits.clamp(
            -_OPACITY_LOGIT_CLAMP, _OPACITY_LOGIT_CLAMP
        )
        .unsqueeze(-1)
        .numpy()
    )
    scales = filtered.log_scales.numpy()
    quat_norms = torch.linalg.norm(filtered.quats, dim=-1, keepdim=True)
    quats = (filtered.quats / quat_norms).numpy()
    parts: list[NDArray[np.float32]] = [xyz, zeros_nrm, f_dc]
    if k_rest > 0:
        f_rest = (
            filtered.sh_n[:, :k_rest, :]
            .transpose(1, 2)
            .reshape(n_kept, 3 * k_rest)
            .numpy()
        )
        parts.append(f_rest)
    parts.extend([opacity, scales, quats])
    table = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    fields = _ply_field_names(k_rest)
    arr: NDArray[np.void] = np.empty(
        n_kept, dtype=[(name, "f4") for name in fields]
    )
    for idx, name in enumerate(fields):
        arr[name] = table[:, idx]
    return arr


def save_full_sh_ply(
    params: GaussianParams,
    output_path: Path,
    sh_degree: int,
) -> int:
    """Filter corrupt splats and write a standard binary full-SH ``.ply`` file.

    Filters non-finite attributes, ``log_scales`` outside ``[-14, 4]``,
    zero-norm quaternions, and opacities below ``1/255``. Serializes
    ``f_rest_*`` in Inria/SuperSplat channel-major ``[R, G, B]`` order and
    omits ``f_rest_*`` when ``sh_degree == 0``.

    Args:
        params: Differentiable 3D Gaussian parameters to export.
        output_path: Destination ``.ply`` file path.
        sh_degree: Spherical harmonics degree in ``0..3`` to serialize.

    Returns:
        Number of valid Gaussian vertices written to ``output_path``.

    Raises:
        ValueError: If ``sh_degree`` is outside ``0..3`` or tensor shapes are
            inconsistent.
    """
    k_rest = _validate_export_inputs(params, sh_degree)
    cpu_params = _to_cpu_float32(params)
    mask = _valid_gaussian_mask(cpu_params, k_rest)
    filtered = _filter_params(cpu_params, mask)
    vertex_arr = _build_vertex_array(filtered, k_rest)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    ply_data = PlyData([PlyElement.describe(vertex_arr, "vertex")], text=False)
    try:
        with open(tmp_path, "wb") as handle:
            ply_data.write(handle)
        tmp_path.replace(output_path)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return int(vertex_arr.shape[0])


def _save_rgb_png(rgb: NDArray[np.uint8], dest: Path) -> None:
    image = Image.fromarray(rgb)
    with open(dest, "wb") as handle:
        image.save(handle, format="PNG")


def _write_metrics_json(metrics: dict[str, object], dest: Path) -> None:
    tmp_path = dest.with_name(f".{dest.name}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
        tmp_path.replace(dest)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _clear_stale_preview_pngs(preview_dir: Path) -> None:
    stale_files = [
        *preview_dir.glob("novel_*.png"),
        *preview_dir.glob("compare_*.png"),
    ]
    for stale in stale_files:
        if stale.is_file():
            stale.unlink()


def _ffmpeg_turntable_cmd(
    ffmpeg_bin: str,
    preview_dir: Path,
    num_frames: int,
    out_path: Path,
) -> list[str]:
    return [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(_TURNTABLE_FPS),
        "-i",
        str(preview_dir / "novel_%03d.png"),
        "-frames:v",
        str(num_frames),
        *_H264_OUTPUT_ARGS,
        str(out_path),
    ]


def _ffmpeg_stream_cmd(
    ffmpeg_bin: str,
    size_wh: tuple[int, int],
    fps: int,
    out_path: Path,
) -> list[str]:
    width, height = size_wh
    return [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        *_H264_OUTPUT_ARGS,
        str(out_path),
    ]


def _cleanup_tmp_mp4(tmp_mp4: Path) -> None:
    if tmp_mp4.exists():
        tmp_mp4.unlink()


def _write_raw_frames(
    proc: subprocess.Popen[bytes],
    frames: Iterable[NDArray[np.uint8]],
) -> int:
    written = 0
    stdin = proc.stdin
    if stdin is None:
        return 0
    try:
        for frame in frames:
            stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            written += 1
    finally:
        stdin.close()
    return written


def _run_ffmpeg_stream(
    cmd: list[str],
    frames: Iterable[NDArray[np.uint8]],
    tmp_mp4: Path,
    out_mp4: Path,
) -> bool:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    written = _write_raw_frames(proc, frames)
    _, _ = proc.communicate(timeout=_FFMPEG_TIMEOUT_S)
    ok = (
        written > 0
        and proc.returncode == 0
        and tmp_mp4.is_file()
        and tmp_mp4.stat().st_size > 0
    )
    if ok:
        tmp_mp4.replace(out_mp4)
        return True
    return False


def encode_turntable_stream(
    preview_dir: Path,
    frames: Iterable[NDArray[np.uint8]],
    size_wh: tuple[int, int],
    fps: int = _TURNTABLE_FPS,
) -> bool:
    """Encode an RGB24 frame stream directly to H.264 ``turntable.mp4``.

    Args:
        preview_dir: Directory where ``turntable.mp4`` is written.
        frames: Iterable yielding contiguous ``(H, W, 3)`` uint8 RGB frames.
        size_wh: Frame ``(width, height)`` in pixels.
        fps: Target output frame rate.

    Returns:
        ``True`` if ``turntable.mp4`` was written successfully, else ``False``.
    """
    width, height = size_wh
    if width <= 0 or height <= 0 or fps < 1:
        return False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    preview_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = preview_dir / "turntable.mp4"
    tmp_mp4 = preview_dir / ".turntable.tmp.mp4"
    cmd = _ffmpeg_stream_cmd(ffmpeg_bin, size_wh, fps, tmp_mp4)
    try:
        if _run_ffmpeg_stream(cmd, frames, tmp_mp4, out_mp4):
            return True
        logger.warning("ffmpeg stream failed to encode turntable.mp4.")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ffmpeg stream failed (%s); skipping MP4.", exc)
    _cleanup_tmp_mp4(tmp_mp4)
    return False


def _encode_turntable_mp4(preview_dir: Path, num_frames: int) -> None:
    if num_frames <= 0:
        return
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return
    out_mp4 = preview_dir / "turntable.mp4"
    tmp_mp4 = preview_dir / ".turntable.tmp.mp4"
    cmd = _ffmpeg_turntable_cmd(ffmpeg_bin, preview_dir, num_frames, tmp_mp4)
    try:
        res = subprocess.run(
            cmd, capture_output=True, timeout=_FFMPEG_TIMEOUT_S, check=False
        )
        if res.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size:
            tmp_mp4.replace(out_mp4)
            return
        logger.warning("ffmpeg failed to encode turntable.mp4; skipping.")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("ffmpeg unavailable or failed (%s); skipping MP4.", exc)
    _cleanup_tmp_mp4(tmp_mp4)


def export_preview_artifacts(
    preview_dir: Path,
    renders: list[NovelRender],
    metrics: dict[str, object],
    compare_renders: list[NovelRender] | None = None,
    encode_mp4: bool = True,
) -> None:
    """Write novel view PNGs, raw-vs-Difix strips, metrics JSON, and MP4.

    Args:
        preview_dir: Destination directory for diagnostic preview artifacts.
        renders: Final rendered novel views saved as ``novel_XXX.png`` and
            optionally encoded to ``turntable.mp4``.
        metrics: Run metrics dictionary written to ``metrics.json``.
        compare_renders: Optional renders containing ``fixed_rgb`` used for
            ``compare_XXX.png`` strips (defaults to ``renders``).
        encode_mp4: When ``True``, encode ``novel_XXX.png`` into
            ``turntable.mp4`` via ``ffmpeg``.
    """
    preview_dir.mkdir(parents=True, exist_ok=True)
    _clear_stale_preview_pngs(preview_dir)
    for idx, render in enumerate(renders):
        _save_rgb_png(render.rgb, preview_dir / f"novel_{idx:03d}.png")
    strip_source = renders if compare_renders is None else compare_renders
    for idx, render in enumerate(strip_source):
        if render.fixed_rgb is None:
            continue
        strip = np.concatenate([render.rgb, render.fixed_rgb], axis=1)
        _save_rgb_png(strip, preview_dir / f"compare_{idx:03d}.png")
    _write_metrics_json(metrics, preview_dir / "metrics.json")
    if encode_mp4:
        _encode_turntable_mp4(preview_dir, len(renders))
