"""Sequential layered reconstruction pipeline orchestrator."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

from sharp_studio.layered.foreground import (
    ForegroundConfig,
    ForegroundGeometryModel,
    ForegroundLiftInput,
    align_foreground_depth,
    clean_foreground_edge_depth,
    decontaminate_edge_colors,
    lift_foreground_gaussians,
)
from sharp_studio.layered.inpaint import (
    BackgroundInpainter,
    compute_tilt_border_pad,
    pad_for_outpaint,
)
from sharp_studio.layered.matting import (
    MaskSettings,
    SubjectMattingModel,
    compute_coverage,
    dilate_inpaint_mask,
    is_no_subject,
    postprocess_mask,
)
from sharp_studio.layered.merge import (
    FG_BUDGET_FRACTION,
    fg_far_bounds,
    filter_bg_outside_mask,
    merge_gaussians,
    pack_budgeted_scene,
    pack_layered_scene,
    push_bg_behind_depth,
    push_in_hole_bg_behind_fg,
    rescale_ndc_gaussians,
    retain_layered_state,
)
from sharp_studio.model import input_tensor, read_image, retain_gaussians

if TYPE_CHECKING:
    from sharp.utils.gaussians import Gaussians3D

_DEFAULT_DEPTH_M = 2.0
_MIN_DEPTH = 1e-4


@dataclass(frozen=True)
class ReconstructRequest:
    """Parameter object for ``LayeredRunner.reconstruct``.

    Attributes:
        source: Path to the original uploaded image.
        mask_path: Path to the 8-bit grayscale subject mask PNG.
        splat_out: Destination path for the packed ``.splat`` file.
        settings: Morphological grow and feather settings.
        predictor_loader: Deferred loader returning ``(predictor, device)``.
        device: Target PyTorch device for inference.
        limit: Maximum splat count in the packed ``.splat`` preview.
        publish: Callback receiving ``(phase, percent)`` status updates.
        step: Callback receiving the current stage name.
    """

    source: Path
    mask_path: Path
    splat_out: Path
    settings: MaskSettings
    predictor_loader: Callable[[], tuple[Any, torch.device]]
    device: torch.device
    limit: int
    publish: Callable[[str, int], None]
    step: Callable[[str], None]


@dataclass(frozen=True)
class _SceneInputs:
    """Internal bundle of image, alpha matte, and focal length."""

    rgb: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.float32]
    focal: float


def _blackout_subject(
    rgb: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Replace the subject cutout with black when skipping inpainting."""
    cutout_mask = ((alpha > 0.5).astype(np.uint8) * 255).astype(np.uint8)
    bg_rgb = rgb.copy()
    bg_rgb[cutout_mask > 0] = 0
    return bg_rgb, cutout_mask


def _load_mask(
    mask_path: Path, target_hw: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """Load an 8-bit grayscale mask image from disk, resizing if needed."""
    with Image.open(mask_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.uint8)
    height, width = target_hw
    if arr.shape[:2] != (height, width):
        arr = np.asarray(
            cv2.resize(arr, (width, height), interpolation=cv2.INTER_LINEAR),
            dtype=np.uint8,
        )
    return arr


_MAX_BG_DEPTH_EDGE = 384


def _estimate_bg_depth_map(
    bg_gaussians: Gaussians3D,
    height: int,
    width: int,
) -> npt.NDArray[np.float32]:
    """Project background NDC Gaussians into an (H, W) metric depth map."""
    pos = bg_gaussians.mean_vectors[0].detach().float().cpu().numpy()
    valid = np.isfinite(pos).all(axis=1) & (pos[:, 2] > _MIN_DEPTH)
    if not np.any(valid):
        return np.full((height, width), _DEFAULT_DEPTH_M, dtype=np.float32)

    pts = pos[valid]
    x_ndc = pts[:, 0] / pts[:, 2]
    y_ndc = pts[:, 1] / pts[:, 2]
    in_frame = (
        (x_ndc >= -1.0) & (x_ndc <= 1.0) & (y_ndc >= -1.0) & (y_ndc <= 1.0)
    )
    if not np.any(in_frame):
        return np.full((height, width), _DEFAULT_DEPTH_M, dtype=np.float32)

    scale = min(1.0, _MAX_BG_DEPTH_EDGE / max(height, width, 1))
    gh = max(1, round(height * scale))
    gw = max(1, round(width * scale))
    pts = pts[in_frame]
    x_ndc = x_ndc[in_frame]
    y_ndc = y_ndc[in_frame]
    px = np.clip(
        np.rint((x_ndc + 1.0) * 0.5 * max(gw - 1, 1)), 0, gw - 1
    ).astype(np.intp)
    py = np.clip(
        np.rint((y_ndc + 1.0) * 0.5 * max(gh - 1, 1)), 0, gh - 1
    ).astype(np.intp)

    depth_grid = np.full((gh, gw), np.inf, dtype=np.float32)
    np.minimum.at(depth_grid, (py, px), pts[:, 2])
    finite = np.isfinite(depth_grid)
    fill = float(np.median(depth_grid[finite])) if np.any(finite) else 2.0
    depth_grid[~finite] = fill
    if (gh, gw) == (height, width):
        return depth_grid
    return np.asarray(
        cv2.resize(depth_grid, (width, height), interpolation=cv2.INTER_LINEAR),
        dtype=np.float32,
    )


def _lift_moge_background(
    bg_inputs: ForegroundLiftInput,
    bg_budget: int,
) -> Gaussians3D:
    """Lift background image + MoGe-2 points into budget-sized Gaussians3D."""
    height, width = bg_inputs.rgb.shape[:2]
    target_px = max(4096, min(bg_budget, 200_000))
    scale = min(1.0, math.sqrt(target_px / max(height * width, 1)))
    max_edge = max(64, round(max(height, width) * scale))
    cfg = ForegroundConfig(
        max_long_edge=max_edge,
        alpha_threshold=0.5,
        radius_factor=1.3,
        normal_thickness=0.15,
    )
    return lift_foreground_gaussians(
        ForegroundLiftInput(
            rgb=bg_inputs.rgb,
            alpha=bg_inputs.alpha,
            points_3d=bg_inputs.points_3d,
            normals=bg_inputs.normals,
            focal_px=bg_inputs.focal_px,
            config=cfg,
            ndc_size=bg_inputs.ndc_size,
        )
    )


def _infer_border_pad(
    bg_hw: tuple[int, int],
    orig_hw: tuple[int, int],
) -> int:
    """Infer symmetric border padding from extended vs original shape."""
    dh = bg_hw[0] - orig_hw[0]
    dw = bg_hw[1] - orig_hw[1]
    if dh > 0 and dh == dw and dh % 2 == 0:
        return dh // 2
    return 0


def _smooth_border_scale_map(
    inner_bg_z: npt.NDArray[np.float32],
    fg_z: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
    pad: int,
) -> npt.NDArray[np.float32] | None:
    """Build smooth per-pixel FG/BG scale map for padded outpaint grids."""
    height, width = hole_mask.shape[:2]
    valid_inner = (
        (hole_mask == 0)
        & np.isfinite(inner_bg_z)
        & (inner_bg_z > _MIN_DEPTH)
        & np.isfinite(fg_z)
        & (fg_z > _MIN_DEPTH)
    )
    if not np.any(valid_inner):
        return None

    ext_h = height + 2 * pad
    ext_w = width + 2 * pad
    ref_ext = np.zeros((ext_h, ext_w), dtype=bool)
    ref_ext[pad : pad + height, pad : pad + width] = valid_inner

    ratio_ext = np.ones((ext_h, ext_w), dtype=np.float32)
    ratios = np.clip(fg_z[valid_inner] / inner_bg_z[valid_inner], 0.25, 4.0)
    ratio_ext[pad : pad + height, pad : pad + width][valid_inner] = ratios

    _, idx = distance_transform_edt(~ref_ext, return_indices=True)
    propagated = np.asarray(ratio_ext[idx[0], idx[1]], dtype=np.float32)
    sigma = max(4.0, pad * 0.25)
    smoothed = cv2.GaussianBlur(propagated, (0, 0), sigmaX=sigma)
    return np.asarray(
        np.clip(np.asarray(smoothed, dtype=np.float32), 0.25, 4.0),
        dtype=np.float32,
    )


def _ring_bg_scale(
    bg_z: npt.NDArray[np.float32],
    fg_z: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
) -> float | None:
    """Compute scalar FG/BG depth ratio on an unmasked boundary ring."""
    height, width = hole_mask.shape[:2]
    radius = max(4, round(max(height, width) * 0.03))
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    ring = (cv2.dilate(hole_mask, kernel, iterations=1) > 0) & (hole_mask == 0)
    valid = (
        np.isfinite(bg_z)
        & (bg_z > _MIN_DEPTH)
        & np.isfinite(fg_z)
        & (fg_z > _MIN_DEPTH)
    )
    ref = ring & valid
    if int(np.count_nonzero(ref)) < 16:
        ref = (hole_mask == 0) & valid
    if not np.any(ref):
        return None
    return max(0.25, min(4.0, float(np.median(fg_z[ref] / bg_z[ref]))))


def _align_moge_bg_to_fg(
    bg_pts: npt.NDArray[np.float32],
    fg_pts: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
    pad: int = 0,
) -> npt.NDArray[np.float32]:
    """Align MoGe-2 BG scale to FG and composite Pass 2 outside hole."""
    height, width = hole_mask.shape[:2]
    fg_z = fg_pts[..., 2]
    if pad > 0:
        inner_bg_z = bg_pts[pad : pad + height, pad : pad + width, 2]
        scale_map = _smooth_border_scale_map(inner_bg_z, fg_z, hole_mask, pad)
        if scale_map is None:
            return bg_pts
        aligned = (
            np.asarray(bg_pts, dtype=np.float32) * scale_map[..., None]
        ).astype(np.float32)
    else:
        scale = _ring_bg_scale(bg_pts[..., 2], fg_z, hole_mask)
        if scale is None:
            return bg_pts
        aligned = (np.asarray(bg_pts, dtype=np.float32) * scale).astype(
            np.float32
        )

    use_fg = (
        (hole_mask == 0)
        & np.isfinite(fg_pts).all(axis=-1)
        & (fg_z > _MIN_DEPTH)
    )
    out = aligned.copy()
    sub = out[pad : pad + height, pad : pad + width]
    out[pad : pad + height, pad : pad + width] = np.where(
        use_fg[..., None], fg_pts, sub
    )
    return out


def _merge_moge_outside_normals(
    bg_nrm: npt.NDArray[np.float32],
    fg_nrm: npt.NDArray[np.float32],
    hole_mask: npt.NDArray[np.uint8],
    pad: int = 0,
) -> npt.NDArray[np.float32]:
    """Use single-pass FG normals outside the inpainted hole mask."""
    height, width = hole_mask.shape[:2]
    use_fg = (hole_mask == 0) & np.isfinite(fg_nrm).all(axis=-1)
    out = np.asarray(bg_nrm, dtype=np.float32).copy()
    sub = out[pad : pad + height, pad : pad + width]
    out[pad : pad + height, pad : pad + width] = np.where(
        use_fg[..., None], fg_nrm, sub
    )
    return out


def _finalize_bg_layer(
    raw_bg: Gaussians3D,
    fg: Gaussians3D,
    hole_mask: npt.NDArray[np.uint8] | None,
    camera_xy: tuple[float, float],
    push_bg_behind: bool,
) -> tuple[Gaussians3D, Gaussians3D, float | None]:
    """Sanitize in-hole BG splats and apply push-behind depth policy."""
    bounds = fg_far_bounds(fg, camera_xy)
    far_z = bounds[0] if bounds is not None else None
    safe_raw_bg = (
        push_in_hole_bg_behind_fg(raw_bg, fg, hole_mask, camera_xy)
        if hole_mask is not None
        else raw_bg
    )
    bg = (
        push_bg_behind_depth(safe_raw_bg, far_z)
        if push_bg_behind
        else safe_raw_bg
    )
    return safe_raw_bg, bg, far_z


def _sync_device(device: torch.device) -> None:
    """Synchronize accelerator stream when applicable."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _offload_sharp(predictor: Any, device: torch.device) -> None:
    """Offload ML-SHARP predictor to CPU and clear CUDA cache."""
    if device.type != "cuda":
        return
    if hasattr(predictor, "to"):
        predictor.to("cpu")
    torch.cuda.empty_cache()


class LayeredRunner:
    """Sequential orchestrator for layered subject reconstruction."""

    def __init__(
        self,
        matting: SubjectMattingModel | None = None,
        inpainter: BackgroundInpainter | None = None,
        foreground: ForegroundGeometryModel | None = None,
        fg_config: ForegroundConfig | None = None,
    ) -> None:
        """Initialize the layered runner with lazy-loading stage models."""
        self._matting = matting or SubjectMattingModel()
        self._inpainter = inpainter or BackgroundInpainter()
        self._foreground = foreground or ForegroundGeometryModel()
        self._fg_config = fg_config or ForegroundConfig()

    def segment(
        self,
        source: Path,
        mask_out: Path,
        device: torch.device,
    ) -> dict[str, Any]:
        """Run Phase 1 subject matting and write the initial mask PNG.

        Args:
            source: Path to the uploaded RGB image.
            mask_out: Destination path for the 8-bit grayscale mask PNG.
            device: Target PyTorch device for BiRefNet inference.

        Returns:
            Dictionary with ``width``, ``height``, ``focal``, ``coverage``,
            and ``no_subject_detected``.
        """
        rgb_raw, focal = read_image(source)
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
        height, width = rgb.shape[:2]

        try:
            mask = self._matting.predict(rgb, device)
        finally:
            self._matting.unload()

        Image.fromarray(mask, mode="L").save(mask_out)
        return {
            "width": width,
            "height": height,
            "focal": focal,
            "coverage": compute_coverage(mask),
            "no_subject_detected": is_no_subject(mask),
        }

    def _run_inpaint(
        self,
        scene: _SceneInputs,
        request: ReconstructRequest,
    ) -> tuple[npt.NDArray[np.uint8], float]:
        """Inpaint occluded hole and outpaint borders for tilt coverage."""
        request.step("inpaint")
        request.publish("inpainting", 15)
        start = time.perf_counter()
        height, width = scene.rgb.shape[:2]
        pad = compute_tilt_border_pad(width, height, scene.focal)
        hole_mask = dilate_inpaint_mask(scene.alpha)
        work_rgb, work_mask = pad_for_outpaint(scene.rgb, hole_mask, pad)
        try:
            bg_rgb = self._inpainter.inpaint(
                work_rgb, work_mask, request.device
            )
        finally:
            self._inpainter.unload()
        return bg_rgb, round(time.perf_counter() - start, 3)

    def _run_bg(
        self,
        bg_rgb: npt.NDArray[np.uint8],
        focal: float,
        request: ReconstructRequest,
    ) -> tuple[Gaussians3D, float]:
        """Reconstruct the inpainted background with ML-SHARP."""
        request.step("predict_bg")
        request.publish("predicting_bg", 35)
        start = time.perf_counter()
        width = bg_rgb.shape[1]
        predictor, dev = request.predictor_loader()
        if hasattr(predictor, "to"):
            predictor.to(dev)

        try:
            with torch.inference_mode():
                tensor = input_tensor(bg_rgb, dev)
                factor = torch.tensor(
                    [focal / width], dtype=torch.float32, device=dev
                )
                bg_gaussians = cast("Gaussians3D", predictor(tensor, factor))
                _sync_device(dev)
            bg_cpu = bg_gaussians.to(torch.device("cpu"))
        finally:
            _offload_sharp(predictor, dev)

        return bg_cpu, round(time.perf_counter() - start, 3)

    def _run_fg(
        self,
        scene: _SceneInputs,
        bg_gaussians: Gaussians3D,
        request: ReconstructRequest,
    ) -> tuple[Gaussians3D, Gaussians3D, float]:
        """Estimate MoGe-2 foreground geometry, align depth, and lift 3DGS."""
        request.step("predict_fg")
        request.publish("predicting_fg", 60)
        start = time.perf_counter()
        height, width = scene.rgb.shape[:2]

        try:
            points_3d, normals = self._foreground.predict(
                scene.rgb, scene.focal, request.device
            )
        finally:
            self._foreground.unload()

        bg_depth = _estimate_bg_depth_map(bg_gaussians, height, width)
        clean_pts, clean_nrm = clean_foreground_edge_depth(
            points_3d, normals, scene.alpha
        )
        aligned = align_foreground_depth(clean_pts, scene.alpha, bg_depth)
        fg_rgb = decontaminate_edge_colors(scene.rgb, scene.alpha)
        fg_gaussians = lift_foreground_gaussians(
            ForegroundLiftInput(
                rgb=fg_rgb,
                alpha=scene.alpha,
                points_3d=aligned,
                normals=clean_nrm,
                focal_px=scene.focal,
                config=self._fg_config,
            )
        )
        hole_mask = (
            dilate_inpaint_mask(scene.alpha)
            if request.settings.inpaint_bg
            else None
        )
        camera_xy = (width / (2.0 * scene.focal), height / (2.0 * scene.focal))
        raw_bg, pushed_bg, far_z = _finalize_bg_layer(
            bg_gaussians,
            fg_gaussians,
            hole_mask,
            camera_xy,
            request.settings.push_bg_behind,
        )
        retain_layered_state(
            fg_gaussians,
            raw_bg,
            far_z,
            request.splat_out.with_suffix(".layers.pt"),
        )
        return fg_gaussians, pushed_bg, round(time.perf_counter() - start, 3)

    def _run_moge_bg_and_fg(
        self,
        scene: _SceneInputs,
        bg_rgb: npt.NDArray[np.uint8],
        cutout_mask: npt.NDArray[np.uint8] | None,
        request: ReconstructRequest,
    ) -> tuple[Gaussians3D, Gaussians3D, float, float]:
        """Run MoGe-2 for background and foreground in a unified frame."""
        height, width = scene.rgb.shape[:2]
        bg_budget = max(
            1, request.limit - round(request.limit * FG_BUDGET_FRACTION)
        )
        hole_mask = dilate_inpaint_mask(scene.alpha)
        pad = _infer_border_pad(bg_rgb.shape[:2], (height, width))
        try:
            if cutout_mask is None:
                request.step("predict_bg")
                request.publish("predicting_bg", 40)
                t0 = time.perf_counter()
                bg_pts, bg_nrm = self._foreground.predict(
                    bg_rgb, scene.focal, request.device
                )
                t_bg = round(time.perf_counter() - t0, 3)
                request.step("predict_fg")
                request.publish("predicting_fg", 65)
                t1 = time.perf_counter()
                fg_pts, fg_nrm = self._foreground.predict(
                    scene.rgb, scene.focal, request.device
                )
                bg_pts = _align_moge_bg_to_fg(bg_pts, fg_pts, hole_mask, pad)
                bg_nrm = _merge_moge_outside_normals(
                    bg_nrm, fg_nrm, hole_mask, pad
                )
                bg_alpha = np.ones(bg_rgb.shape[:2], dtype=np.float32)
            else:
                request.step("predict_bg")
                request.publish("predicting_bg", 40)
                t0 = time.perf_counter()
                fg_pts, fg_nrm = self._foreground.predict(
                    scene.rgb, scene.focal, request.device
                )
                bg_pts, bg_nrm = fg_pts, fg_nrm
                bg_alpha = (cutout_mask == 0).astype(np.float32)
                t_bg = round(time.perf_counter() - t0, 3)
                request.step("predict_fg")
                request.publish("predicting_fg", 65)
                t1 = time.perf_counter()
        finally:
            self._foreground.unload()

        raw_bg_g = _lift_moge_background(
            ForegroundLiftInput(
                bg_rgb,
                bg_alpha,
                bg_pts,
                bg_nrm,
                scene.focal,
                self._fg_config,
                ndc_size=(float(width), float(height)),
            ),
            bg_budget,
        )
        clean_pts, clean_nrm = clean_foreground_edge_depth(
            fg_pts, fg_nrm, scene.alpha
        )
        fg_rgb = decontaminate_edge_colors(scene.rgb, scene.alpha)
        fg_g = lift_foreground_gaussians(
            ForegroundLiftInput(
                fg_rgb,
                scene.alpha,
                clean_pts,
                clean_nrm,
                scene.focal,
                self._fg_config,
            )
        )
        camera_xy = (width / (2.0 * scene.focal), height / (2.0 * scene.focal))
        raw_bg_g, bg_g, far_z = _finalize_bg_layer(
            raw_bg_g,
            fg_g,
            hole_mask if cutout_mask is None else None,
            camera_xy,
            request.settings.push_bg_behind,
        )
        retain_layered_state(
            fg_g, raw_bg_g, far_z, request.splat_out.with_suffix(".layers.pt")
        )
        return fg_g, bg_g, t_bg, round(time.perf_counter() - t1, 3)

    def _run_merge_and_pack(
        self,
        fg: Gaussians3D,
        bg: Gaussians3D,
        dims: tuple[int, int, float],
        request: ReconstructRequest,
    ) -> tuple[dict[str, Any], float, float]:
        """Merge Gaussians for .pt/.ply export and pack budgeted .splat."""
        width, height, focal = dims
        request.step("merge")
        request.publish("merging", 80)
        merge_start = time.perf_counter()
        merged = merge_gaussians(fg, bg)
        retain_gaussians(merged, request.splat_out.with_suffix(".pt"))
        merge_elapsed = round(time.perf_counter() - merge_start, 3)

        request.step("pack")
        request.publish("packing", 90)
        pack_start = time.perf_counter()
        camera_xy = (width / (2.0 * focal), height / (2.0 * focal))
        packer = (
            pack_layered_scene
            if request.settings.push_bg_behind
            else pack_budgeted_scene
        )
        pack_meta = packer(fg, bg, request.splat_out, request.limit, camera_xy)
        pack_elapsed = round(time.perf_counter() - pack_start, 3)
        return pack_meta, merge_elapsed, pack_elapsed

    def reconstruct(self, request: ReconstructRequest) -> dict[str, Any]:
        """Run Phase 2 sequential layered reconstruction.

        Executes ``inpaint -> predict_bg -> predict_fg -> merge -> pack``,
        offloading each model between stages to stay within the VRAM budget.

        Args:
            request: Parameter object containing paths, mask settings,
                predictor loader, device, splat budget, and callbacks.

        Returns:
            Reconstruction metadata including splat counts, dimensions,
            focal length, backend, and per-stage timings.
        """
        rgb_raw, focal = read_image(request.source)
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
        height, width = rgb.shape[:2]
        alpha = postprocess_mask(
            _load_mask(request.mask_path, (height, width)), request.settings
        )
        scene = _SceneInputs(rgb=rgb, alpha=alpha, focal=focal)
        cutout_mask: npt.NDArray[np.uint8] | None = None
        if request.settings.inpaint_bg:
            bg_rgb, t_inpaint = self._run_inpaint(scene, request)
        else:
            bg_rgb, cutout_mask = _blackout_subject(scene.rgb, scene.alpha)
            t_inpaint = 0.0
        if request.settings.bg_model == "moge":
            fg_g, bg_g, t_bg, t_fg = self._run_moge_bg_and_fg(
                scene, bg_rgb, cutout_mask, request
            )
        else:
            bg_g, t_bg = self._run_bg(bg_rgb, focal, request)
            if bg_rgb.shape[:2] != (height, width):
                bg_g = rescale_ndc_gaussians(
                    bg_g, bg_rgb.shape[1] / width, bg_rgb.shape[0] / height
                )
            if cutout_mask is not None:
                bg_g = filter_bg_outside_mask(bg_g, cutout_mask)
            fg_g, bg_g, t_fg = self._run_fg(scene, bg_g, request)
        pack_meta, t_merge, t_pack = self._run_merge_and_pack(
            fg_g, bg_g, (width, height, focal), request
        )
        timings = {
            "inpaint": t_inpaint,
            "predict_bg": t_bg,
            "predict_fg": t_fg,
            "predict": round(t_inpaint + t_bg + t_fg, 3),
            "merge": t_merge,
            "pack": t_pack,
        }
        return {
            **pack_meta,
            "width": width,
            "height": height,
            "focal": focal,
            "backend": request.device.type,
            "mode": "layered",
            "push_bg_behind": request.settings.push_bg_behind,
            "timings": timings,
        }
