"""Sequential layered and full-scene MoGe-2 reconstruction orchestrator."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.bg_align import (
    MogeBgAlignInput,
    align_moge_background,
)
from splat_studio.layered.foreground import (
    ForegroundConfig,
    ForegroundGeometryModel,
    ForegroundLiftInput,
    clean_foreground_edge_depth,
    decontaminate_edge_colors,
    lift_foreground_gaussians,
)
from splat_studio.layered.hunyuan3d import Hunyuan3DModel
from splat_studio.layered.inpaint import (
    LAMA_CHECKPOINT,
    BackgroundInpainter,
    compute_tilt_border_pad,
    pad_for_outpaint,
)
from splat_studio.layered.lhmpp import LhmppModel
from splat_studio.layered.matting import (
    MaskSettings,
    SubjectMattingModel,
    compute_coverage,
    dilate_inpaint_mask,
    is_no_subject,
    postprocess_mask,
)
from splat_studio.layered.merge import (
    FG_BUDGET_FRACTION,
    merge_gaussians,
    pack_budgeted_scene,
    push_in_hole_bg_behind_fg,
)
from splat_studio.layered.sam3d import Sam3DObjectsModel
from splat_studio.layered.sam3d_body import Sam3DBodyModel
from splat_studio.model import pack_scene, read_image, retain_gaussians
from splat_studio.viewer_pack import Spv1PackOptions, pack_gaussians_to_spv1

_DEFAULT_FG_CONFIG = ForegroundConfig(
    max_long_edge=4096,
    alpha_threshold=0.08,
    radius_factor=1.25,
    normal_thickness=0.15,
    max_grazing_stretch=3.0,
    opacity_overlap=2.5,
)


@dataclass(frozen=True)
class ReconstructRequest:
    """Parameter object for ``LayeredRunner.reconstruct``.

    Attributes:
        source: Path to the original uploaded image.
        mask_path: Path to the 8-bit grayscale subject mask PNG.
        splat_out: Destination path for the packed ``.splat`` file.
        settings: Morphological grow, feather, and inpainting settings.
        device: Target PyTorch device for inference.
        limit: Maximum splat count in the packed ``.splat`` preview.
        publish: Callback receiving ``(phase, percent)`` status updates.
        step: Callback receiving the current stage name.
        subject360_engine: Subject 360° engine (``"hunyuan3d"``, ``"lhmpp"``,
            ``"body"``, or ``"objects"``).
    """

    source: Path
    mask_path: Path
    splat_out: Path
    settings: MaskSettings
    device: torch.device
    limit: int
    publish: Callable[[str, int], None]
    step: Callable[[str], None]
    subject360_engine: str = "objects"


@dataclass(frozen=True)
class FullSceneRequest:
    """Parameter object for ``LayeredRunner.reconstruct_full``.

    Attributes:
        source: Path to the original uploaded image.
        splat_out: Destination path for the packed ``.splat`` file.
        device: Target PyTorch device for inference.
        limit: Maximum splat count in the packed ``.splat`` preview.
        publish: Callback receiving ``(phase, percent)`` status updates.
        step: Callback receiving the current stage name.
    """

    source: Path
    splat_out: Path
    device: torch.device
    limit: int
    publish: Callable[[str, int], None]
    step: Callable[[str], None]
    quality: str = "high"
    auto_objects: bool = False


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
            Image.fromarray(arr, mode="L").resize(
                (width, height), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
    return arr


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
        max_grazing_stretch=12.0,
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


def _budget_fg_config(
    cfg: ForegroundConfig,
    alpha: npt.NDArray[np.float32],
    fg_budget: int,
) -> ForegroundConfig:
    """Size foreground lifting resolution to use available FG splat budget."""
    height, width = alpha.shape[:2]
    native_long = max(height, width)
    fg_px = int(np.count_nonzero(alpha >= cfg.alpha_threshold))
    if fg_px <= fg_budget or fg_budget <= 0:
        return replace(
            cfg, max_long_edge=max(1, min(native_long, cfg.max_long_edge))
        )
    target_px = max(1, int(fg_budget * 0.97))
    scale = math.sqrt(target_px / fg_px)
    scaled_edge = min(native_long, max(64, math.floor(native_long * scale)))
    return replace(cfg, max_long_edge=min(cfg.max_long_edge, scaled_edge))


def _full_scene_config(
    work_hw: tuple[int, int], limit: int
) -> ForegroundConfig:
    """Build full-scene MoGe-2 lifting config sized to ``limit``."""
    height, width = work_hw
    target_px = max(4096, int(limit * 0.97))
    scale = min(1.0, math.sqrt(target_px / max(height * width, 1)))
    max_edge = min(4096, max(64, math.floor(max(height, width) * scale)))
    return ForegroundConfig(
        max_long_edge=max_edge,
        alpha_threshold=0.5,
        radius_factor=1.25,
        normal_thickness=0.15,
        max_grazing_stretch=12.0,
    )


class LayeredRunner:
    """Sequential orchestrator for layered and full-scene MoGe-2 pipelines."""

    def __init__(
        self,
        matting: SubjectMattingModel | None = None,
        inpainter: BackgroundInpainter | None = None,
        foreground: ForegroundGeometryModel | None = None,
        fg_config: ForegroundConfig | None = None,
        sam3d: Sam3DObjectsModel | None = None,
        sam3d_body: Sam3DBodyModel | None = None,
        lhmpp: LhmppModel | None = None,
        hunyuan3d: Hunyuan3DModel | None = None,
    ) -> None:
        """Initialize the runner with lazy-loading stage models."""
        self._matting = matting or SubjectMattingModel()
        self._inpainter = inpainter or BackgroundInpainter()
        self._foreground = foreground or ForegroundGeometryModel()
        self._fg_config = fg_config or _DEFAULT_FG_CONFIG
        self._sam3d = sam3d or Sam3DObjectsModel()
        self._sam3d_body = sam3d_body or Sam3DBodyModel()
        self._lhmpp = lhmpp or LhmppModel()
        self._hunyuan3d = hunyuan3d or Hunyuan3DModel()

    @property
    def inpainter(self) -> BackgroundInpainter:
        """Return the configured background inpainter model."""
        return self._inpainter

    @property
    def foreground(self) -> ForegroundGeometryModel:
        """Return the configured MoGe geometry model."""
        return self._foreground

    @property
    def fg_config(self) -> ForegroundConfig:
        """Return the foreground Gaussian lifting configuration."""
        return self._fg_config

    @property
    def sam3d(self) -> Sam3DObjectsModel:
        """Return the configured SAM 3D Objects runner."""
        return self._sam3d

    @property
    def sam3d_body(self) -> Sam3DBodyModel:
        """Return the configured SAM 3D Body (MHR) runner."""
        return self._sam3d_body

    @property
    def lhmpp(self) -> LhmppModel:
        """Return the configured pure-PyTorch LHM++ runner."""
        return self._lhmpp

    @property
    def hunyuan3d(self) -> Hunyuan3DModel:
        """Return the configured pure-PyTorch Hunyuan3D runner."""
        return self._hunyuan3d

    def segment(
        self,
        source: Path,
        mask_out: Path,
        device: torch.device,
    ) -> dict[str, Any]:
        """Run Phase 1 BiRefNet subject matting and write the mask PNG."""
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

    def _predict_moge_inpainted(
        self,
        scene: _SceneInputs,
        bg_rgb: npt.NDArray[np.uint8],
        hole_mask: npt.NDArray[np.uint8],
        request: ReconstructRequest,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]:
        """Run two-pass MoGe-2 on inpainted BG and original FG."""
        height, width = scene.rgb.shape[:2]
        pad = _infer_border_pad(bg_rgb.shape[:2], (height, width))
        request.step("predict_bg")
        request.publish("predicting_bg", 40)
        t0 = time.perf_counter()
        bg_inner = (
            bg_rgb[pad : pad + height, pad : pad + width] if pad > 0 else bg_rgb
        )
        bg_pts_inner, _ = self._foreground.predict(
            bg_inner, scene.focal, request.device
        )
        t_bg = round(time.perf_counter() - t0, 3)

        request.step("predict_fg")
        request.publish("predicting_fg", 65)
        fg_pts, fg_nrm = self._foreground.predict(
            scene.rgb, scene.focal, request.device
        )
        bg_pts, bg_nrm = align_moge_background(
            MogeBgAlignInput(
                bg_pts=bg_pts_inner,
                fg_pts=fg_pts,
                fg_nrm=fg_nrm,
                hole_mask=hole_mask,
                focal_px=scene.focal,
                pad=pad,
            )
        )
        return bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg

    def _predict_moge_cutout(
        self,
        scene: _SceneInputs,
        request: ReconstructRequest,
    ) -> tuple[
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]:
        """Run single-pass MoGe-2 when inpainting is disabled."""
        request.step("predict_bg")
        request.publish("predicting_bg", 40)
        t0 = time.perf_counter()
        fg_pts, fg_nrm = self._foreground.predict(
            scene.rgb, scene.focal, request.device
        )
        t_bg = round(time.perf_counter() - t0, 3)
        request.step("predict_fg")
        request.publish("predicting_fg", 65)
        return fg_pts, fg_nrm, fg_pts, fg_nrm, t_bg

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
        t_fg_start = time.perf_counter()
        try:
            if cutout_mask is None:
                bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg = (
                    self._predict_moge_inpainted(
                        scene, bg_rgb, hole_mask, request
                    )
                )
                bg_alpha = np.ones(bg_rgb.shape[:2], dtype=np.float32)
                t_fg_start = time.perf_counter()
            else:
                bg_pts, bg_nrm, fg_pts, fg_nrm, t_bg = (
                    self._predict_moge_cutout(scene, request)
                )
                bg_alpha = (cutout_mask == 0).astype(np.float32)
                t_fg_start = time.perf_counter()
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
        bg_count = int(raw_bg_g.mean_vectors.shape[1])
        fg_budget = min(
            request.limit,
            max(
                round(request.limit * FG_BUDGET_FRACTION),
                request.limit - bg_count,
            ),
        )
        fg_cfg = _budget_fg_config(
            self._fg_config, scene.alpha, max(1, fg_budget)
        )
        fg_g = lift_foreground_gaussians(
            ForegroundLiftInput(
                fg_rgb, scene.alpha, clean_pts, clean_nrm, scene.focal, fg_cfg
            )
        )
        camera_xy = (width / (2.0 * scene.focal), height / (2.0 * scene.focal))
        bg_g = (
            push_in_hole_bg_behind_fg(raw_bg_g, fg_g, hole_mask, camera_xy)
            if cutout_mask is None
            else raw_bg_g
        )
        return fg_g, bg_g, t_bg, round(time.perf_counter() - t_fg_start, 3)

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
        pack_meta = pack_budgeted_scene(
            fg, bg, request.splat_out, min(request.limit, 1_000_000), camera_xy
        )
        spv1_meta = pack_gaussians_to_spv1(
            merged,
            request.splat_out.with_suffix(".spv1"),
            (focal, (height, width)),
            options=Spv1PackOptions(
                limit=request.limit, ewa_filter=0.15, antialiased=True
            ),
        )
        pack_meta["splats"] = spv1_meta["splats"]
        pack_meta["sh_degree"] = 0
        pack_meta["antialiased"] = True
        pack_meta["ewa_filter"] = 0.15
        pack_elapsed = round(time.perf_counter() - pack_start, 3)
        return pack_meta, merge_elapsed, pack_elapsed

    def reconstruct(self, request: ReconstructRequest) -> dict[str, Any]:
        """Run Phase 2 layered reconstruction with BiRefNet, LaMa, and MoGe-2.

        Args:
            request: Parameter object containing paths, mask settings,
                device, splat budget, and callbacks.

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
        fg_g, bg_g, t_bg, t_fg = self._run_moge_bg_and_fg(
            scene, bg_rgb, cutout_mask, request
        )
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
            "timings": timings,
        }

    def reconstruct_subject360(
        self, request: ReconstructRequest
    ) -> dict[str, Any]:
        """Run Phase 2 Subject 360° reconstruction with SAM 3D + MoGe-3.

        Args:
            request: Parameter object containing paths, mask settings,
                device, splat budget, and callbacks.

        Returns:
            Subject 360° scene metadata with ``orbit_mode="360"``,
            ``focus_center``, ``subject_splats``, ``retained_subject_splats``,
            and per-stage timings.
        """
        from splat_studio.layered.subject360 import (
            reconstruct_subject360 as _run_subject360,
        )

        return _run_subject360(self, request)

    def _outpaint_and_align_full(
        self,
        rgb: npt.NDArray[np.uint8],
        pts: npt.NDArray[np.float32],
        nrm: npt.NDArray[np.float32],
        focal: float,
        request: FullSceneRequest,
    ) -> tuple[
        npt.NDArray[np.uint8],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        float,
    ]:
        """Outpaint full-scene border for tilt coverage and extend geometry."""
        height, width = rgb.shape[:2]
        pad = compute_tilt_border_pad(width, height, focal)
        if pad <= 0 or not LAMA_CHECKPOINT.is_file():
            return rgb, pts, nrm, 0.0

        request.step("inpaint")
        request.publish("inpainting", 60)
        t0 = time.perf_counter()
        zero_mask = np.zeros((height, width), dtype=np.uint8)
        work_rgb, work_mask = pad_for_outpaint(rgb, zero_mask, pad)
        try:
            ext_rgb = self._inpainter.inpaint(
                work_rgb, work_mask, request.device
            )
        finally:
            self._inpainter.unload()

        ext_pts, ext_nrm = align_moge_background(
            MogeBgAlignInput(
                bg_pts=pts,
                fg_pts=pts,
                fg_nrm=nrm,
                hole_mask=zero_mask,
                focal_px=focal,
                pad=pad,
            )
        )
        return ext_rgb, ext_pts, ext_nrm, round(time.perf_counter() - t0, 3)

    def reconstruct_full(self, request: FullSceneRequest) -> dict[str, Any]:
        """Run ``gs-refine`` full-SH 3DGS on CUDA, else quick MoGe-3 fallback.

        Args:
            request: Parameter object containing source path, output path,
                device, splat budget, quality preset, and status callbacks.

        Returns:
            Scene metadata dictionary with splat counts, camera dimensions,
            backend, and per-stage timings.
        """
        from splat_studio.layered.gs_refine_bridge import (
            gs_refine_status,
            run_gs_refine_full_scene,
        )

        backend_pref = (
            os.environ.get("SPLAT_FULL_BACKEND", "auto").strip().lower()
        )
        if (
            backend_pref != "legacy"
            and request.device.type == "cuda"
            and gs_refine_status()[0]
        ):
            return run_gs_refine_full_scene(request)
        return self._reconstruct_full_legacy(request)

    def _reconstruct_full_legacy(
        self, request: FullSceneRequest
    ) -> dict[str, Any]:
        request.step("prepare")
        request.publish("preparing", 20)
        rgb_raw, focal = read_image(request.source)
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
        height, width = rgb.shape[:2]

        request.step("predict")
        request.publish("predicting", 35)
        t_pred_start = time.perf_counter()
        try:
            pts, nrm = self._foreground.predict(rgb, focal, request.device)
        finally:
            self._foreground.unload()
        t_predict = round(time.perf_counter() - t_pred_start, 3)

        work_rgb, work_pts, work_nrm, t_inpaint = self._outpaint_and_align_full(
            rgb, pts, nrm, focal, request
        )

        request.step("pack")
        request.publish("packing", 82)
        t_pack_start = time.perf_counter()
        work_alpha = np.ones(work_rgb.shape[:2], dtype=np.float32)
        cfg = _full_scene_config(work_rgb.shape[:2], request.limit)
        gaussians = lift_foreground_gaussians(
            ForegroundLiftInput(
                rgb=work_rgb,
                alpha=work_alpha,
                points_3d=work_pts,
                normals=work_nrm,
                focal_px=focal,
                config=cfg,
                ndc_size=(float(width), float(height)),
            )
        )
        camera_xy = (width / (2.0 * focal), height / (2.0 * focal))
        meta = dict(
            pack_scene(
                gaussians,
                request.splat_out,
                min(request.limit, 1_000_000),
                camera_xy,
            )
        )
        spv1_meta = pack_gaussians_to_spv1(
            gaussians,
            request.splat_out.with_suffix(".spv1"),
            (focal, (height, width)),
            options=Spv1PackOptions(
                limit=request.limit, ewa_filter=0.15, antialiased=True
            ),
        )
        meta["splats"] = spv1_meta["splats"]
        meta["sh_degree"] = 0
        meta["antialiased"] = True
        meta["ewa_filter"] = 0.15
        retain_gaussians(gaussians, request.splat_out.with_suffix(".pt"))
        t_pack = round(time.perf_counter() - t_pack_start, 3)
        return {
            **meta,
            "width": width,
            "height": height,
            "focal": focal,
            "backend": request.device.type,
            "mode": "full",
            "timings": {
                "predict": t_predict,
                "inpaint": t_inpaint,
                "pack": t_pack,
            },
        }
