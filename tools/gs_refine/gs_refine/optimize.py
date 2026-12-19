"""Stage 3/4 gsplat anti-aliased 3DGS optimizer and progressive distillation."""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Protocol

import gsplat
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.strategy.ops import remove as gsplat_remove
from numpy.typing import NDArray
from torch.optim.adam import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.optim.optimizer import Optimizer

from gs_refine.cameras import compute_pivot_depth
from gs_refine.config import (
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    RefineConfig,
)
from gs_refine.losses import (
    depth_anchor_loss,
    photometric_loss,
    scale_anisotropy_loss,
    sh_regularization_loss,
)
from gs_refine.tiling import (
    TileWindow,
    compute_tile_grid,
    select_border_tile_windows,
    tile_intrinsics,
)

__all__ = [
    "DistillRoundRequest",
    "RasterizeRequest",
    "RasterizerFn",
    "RenderViewsRequest",
    "TiledRenderRequest",
    "gsplat_rasterize",
    "render_novel_views",
    "render_tiled_frame",
    "run_distillation_round",
    "run_warm_fit",
]

_MAX_SH_DEGREE = 3
_MIN_LOG_SCALE = -15.0
_MAX_LOG_SCALE = 10.0
_LAMBDA_SSIM = 0.2
_DEPTH_WEIGHT = 0.1
_ANISO_WEIGHT = 0.01
_SH_REG_WEIGHT = 0.005
_BORDER_LOSS_WEIGHT = 0.25
_NOVEL_LOSS_WEIGHT = 0.5
_BORDER_INTERVAL = 4
_LR_MEANS_BASE = 1.6e-4
_LR_MEANS_DECAY_RATIO = 0.01
_LR_SH0 = 2.5e-3
_LR_SH_N = 1.25e-4
_LR_OPACITY = 5e-2
_LR_LOG_SCALES = 5e-3
_LR_QUATS = 1e-3
_GROW_GRAD2D_ABSGRAD = 0.0008
_BACK_GEOM_GRAD_SCALE = 0.15


class _BackendShim(ModuleType):
    """Typed module shim exposing prebuilt ``gsplat.csrc`` as ``_C``."""

    _C: object


@dataclass(frozen=True)
class RasterizeRequest:
    """Inputs for single-camera differentiable Gaussian rasterization.

    Attributes:
        params: World-space Gaussian parameters.
        world_to_cam: Extrinsic matrix ``(4, 4)`` float32 tensor.
        intrinsics: Pinhole matrix ``(3, 3)`` float32 tensor.
        width: Output image width in pixels.
        height: Output image height in pixels.
        sh_degree: Active spherical harmonics degree in ``0..3``.
    """

    params: GaussianParams
    world_to_cam: torch.Tensor
    intrinsics: torch.Tensor
    width: int
    height: int
    sh_degree: int


@dataclass(frozen=True)
class RenderViewsRequest:
    """Inputs for rendering a batch of novel camera poses.

    Attributes:
        params: World-space Gaussian parameters.
        poses: List of OpenCV ``CameraPose`` objects to render.
        focal_px: Isotropic pinhole focal length in pixels.
        image_hw: Target ``(height, width)`` in pixels.
        sh_degree: Active spherical harmonics degree in ``0..3``.
        tile_size: Optional tile edge for exact stitched tiled rendering.
    """

    params: GaussianParams
    poses: list[CameraPose]
    focal_px: float
    image_hw: tuple[int, int]
    sh_degree: int
    tile_size: int | None = None


@dataclass(frozen=True)
class TiledRenderRequest:
    """Inputs for exact non-overlapping tiled frame rasterization."""

    params: GaussianParams
    world_to_cam: torch.Tensor
    focal_px: float
    image_hw: tuple[int, int]
    spec: tuple[int, int]


@dataclass(frozen=True)
class DistillRoundRequest:
    """Inputs for one progressive multi-view SH distillation round.

    Attributes:
        params: Current world-space Gaussian parameters.
        geom: Stage 1 metric OpenCV scene geometry (source truth).
        novel_views: Novel renders with optional Difix ``fixed_rgb`` targets.
        config: Pipeline and optimization hyperparameters.
        round_idx: 1-based progressive refinement round index.
    """

    params: GaussianParams
    geom: GeometryData
    novel_views: list[NovelRender]
    config: RefineConfig
    round_idx: int
    protected_mask: torch.Tensor | None = None


class RasterizerFn(Protocol):
    """Callable protocol for single-camera differentiable rasterization."""

    def __call__(
        self, request: RasterizeRequest
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render ``(rgb_hw3, depth_hw, alpha_hw)`` for one camera."""


@dataclass(frozen=True)
class _BorderBundle:
    """Prepared outpainted border tensors when ``geom.pad > 0``."""

    ext_bchw: torch.Tensor
    ext_depth_hw: torch.Tensor
    ext_valid_hw: torch.Tensor
    border_mask_hw: torch.Tensor
    ext_intrinsics: torch.Tensor
    ext_hw: tuple[int, int]


@dataclass(frozen=True)
class _SupervisionViews:
    """Prepared source crop and optional outpainted border supervision."""

    src_rgb_hw3: torch.Tensor
    src_bchw: torch.Tensor
    src_depth_hw: torch.Tensor
    src_valid_hw: torch.Tensor
    src_intrinsics: torch.Tensor
    src_hw: tuple[int, int]
    border: _BorderBundle | None
    eye_w2c: torch.Tensor
    scene_scale: float
    focal_px: float


@dataclass(frozen=True)
class _RenderTarget:
    """Unified single-step target frame and loss weights."""

    world_to_cam: torch.Tensor
    intrinsics: torch.Tensor
    width: int
    height: int
    target_bchw: torch.Tensor
    mask_hw: torch.Tensor | None
    target_depth_hw: torch.Tensor | None
    depth_valid_hw: torch.Tensor | None
    photo_weight: float
    depth_weight: float


@dataclass(frozen=True)
class _StepConfig:
    """Per-iteration rendering and regularization controls."""

    step: int
    active_sh: int
    max_scale: float
    sh_reg_weight: float


@dataclass(frozen=True)
class _TrainState:
    """Mutable optimization bundle for warm-fit and distillation loops."""

    param_dict: dict[str, torch.nn.Parameter]
    optimizers: dict[str, Optimizer]
    means_scheduler: ExponentialLR
    density: _DensityController | None
    rasterizer: RasterizerFn
    protected_mask: torch.Tensor | None = None


def _ensure_gsplat_cuda_backend() -> None:
    if "gsplat.cuda._backend" in sys.modules:
        return
    try:
        importlib.import_module("gsplat.cuda._backend")
    except ModuleNotFoundError as exc:
        if exc.name != "setuptools":
            raise
        from gsplat import csrc

        backend = _BackendShim("gsplat.cuda._backend")
        backend._C = csrc
        sys.modules["gsplat.cuda._backend"] = backend


def _validate_sh_degree(sh_degree: int) -> int:
    if sh_degree < 0 or sh_degree > _MAX_SH_DEGREE:
        raise ValueError(f"sh_degree must be in 0..3, got {sh_degree}.")
    return (sh_degree + 1) ** 2 - 1


def _validate_params(
    params: GaussianParams, sh_degree: int | None = None
) -> None:
    n_pts = params.means.shape[0]
    valid_shapes = (
        params.means.shape == (n_pts, 3),
        params.quats.shape == (n_pts, 4),
        params.log_scales.shape == (n_pts, 3),
        params.opacity_logits.shape == (n_pts,),
        params.sh0.shape == (n_pts, 1, 3),
        params.sh_n.ndim == 3
        and params.sh_n.shape[0] == n_pts
        and params.sh_n.shape[2] == 3,
    )
    if not all(valid_shapes):
        raise ValueError("GaussianParams tensor shapes are inconsistent.")
    if sh_degree is not None:
        _validate_sh_degree(sh_degree)
        k_req = (sh_degree + 1) ** 2
        if 1 + params.sh_n.shape[1] < k_req:
            raise ValueError("GaussianParams.sh_n has too few SH bands.")


def _validate_raster_request(request: RasterizeRequest) -> None:
    if request.width <= 0 or request.height <= 0:
        raise ValueError("width and height must be positive.")
    if request.world_to_cam.shape != (4, 4):
        raise ValueError("world_to_cam must have shape (4, 4).")
    if request.intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3).")
    _validate_params(request.params, request.sh_degree)


def _empty_raster_outputs(
    height: int, width: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    # gsplat meta dictionary holds heterogeneous tensor/scalar entries.
    return (
        torch.zeros((height, width, 3), dtype=torch.float32, device=device),
        torch.zeros((height, width), dtype=torch.float32, device=device),
        torch.zeros((height, width), dtype=torch.float32, device=device),
        {},
    )


def _gsplat_rasterize_with_info(
    request: RasterizeRequest,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    # gsplat meta dictionary holds heterogeneous tensor/scalar entries.
    _validate_raster_request(request)
    params = request.params
    if params.means.shape[0] == 0:
        return _empty_raster_outputs(
            request.height, request.width, params.means.device
        )
    _ensure_gsplat_cuda_backend()
    scales = torch.exp(
        params.log_scales.clamp(min=_MIN_LOG_SCALE, max=_MAX_LOG_SCALE)
    )
    opacities = torch.sigmoid(params.opacity_logits)
    colors = torch.cat([params.sh0, params.sh_n], dim=1)
    render_colors, render_alphas, info = gsplat.rasterization(
        means=params.means,
        quats=params.quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=request.world_to_cam.unsqueeze(0),
        Ks=request.intrinsics.unsqueeze(0),
        width=request.width,
        height=request.height,
        sh_degree=request.sh_degree,
        packed=False,
        absgrad=True,
        rasterize_mode="antialiased",
        render_mode="RGB+ED",
    )
    return (
        render_colors[0, ..., :3],
        render_colors[0, ..., 3],
        render_alphas[0, ..., 0],
        info,
    )


def gsplat_rasterize(
    request: RasterizeRequest,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize Gaussians with gsplat Mip-Splatting anti-aliasing (RGB+ED).

    Args:
        request: Single-camera rasterization parameters and Gaussian state.

    Returns:
        Tuple ``(rgb_hw3, depth_hw, alpha_hw)`` on the Gaussian device.

    Raises:
        ValueError: If image dimensions, matrices, or SH shapes are invalid.
    """
    rgb_hw3, depth_hw, alpha_hw, _ = _gsplat_rasterize_with_info(request)
    return rgb_hw3, depth_hw, alpha_hw


def _build_intrinsics(
    width: int, height: int, focal_px: float, device: torch.device
) -> torch.Tensor:
    return torch.tensor(
        [
            [focal_px, 0.0, width * 0.5],
            [0.0, focal_px, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )


def _validate_render_request(request: RenderViewsRequest) -> tuple[int, int]:
    height, width = request.image_hw
    if height <= 0 or width <= 0:
        raise ValueError("image_hw height and width must be positive.")
    if not math.isfinite(request.focal_px) or request.focal_px <= 0.0:
        raise ValueError("focal_px must be finite and positive.")
    _validate_params(request.params, request.sh_degree)
    return height, width


def _to_uint8_hwc(rgb_hw3: torch.Tensor) -> NDArray[np.uint8]:
    arr = (rgb_hw3.detach().clamp(0.0, 1.0) * 255.0).round()
    return np.asarray(arr.to(torch.uint8).cpu().numpy(), dtype=np.uint8)


def _to_f32_hw(tensor: torch.Tensor) -> NDArray[np.float32]:
    return np.asarray(
        tensor.detach().to(torch.float32).cpu().numpy(), dtype=np.float32
    )


def render_tiled_frame(
    request: TiledRenderRequest,
    rasterizer: RasterizerFn = gsplat_rasterize,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize a high-res frame in exact non-overlapping shifted tiles.

    Args:
        request: Params, pose, focal length, ``image_hw``, and
            ``spec=(sh_degree, tile_size)``.
        rasterizer: Differentiable rasterizer callable.

    Returns:
        Stitched ``(rgb_hw3, depth_hw, alpha_hw)`` on the Gaussian device.
    """
    sh_degree, tile_size = request.spec
    height, width = request.image_hw
    device = request.params.means.device
    if max(height, width) <= tile_size:
        k_full = _build_intrinsics(width, height, request.focal_px, device)
        return rasterizer(
            RasterizeRequest(
                params=request.params,
                world_to_cam=request.world_to_cam,
                intrinsics=k_full,
                width=width,
                height=height,
                sh_degree=sh_degree,
            )
        )
    rgb_out = torch.empty(
        (height, width, 3), dtype=torch.float32, device=device
    )
    depth_out = torch.empty((height, width), dtype=torch.float32, device=device)
    alpha_out = torch.empty((height, width), dtype=torch.float32, device=device)
    with torch.no_grad():
        for win in compute_tile_grid(height, width, tile_size, 0.0):
            k_tile = tile_intrinsics(
                width, height, request.focal_px, win, device
            )
            rgb_t, dep_t, alp_t = rasterizer(
                RasterizeRequest(
                    params=request.params,
                    world_to_cam=request.world_to_cam,
                    intrinsics=k_tile,
                    width=win.width,
                    height=win.height,
                    sh_degree=sh_degree,
                )
            )
            rgb_out[win.y0 : win.y1, win.x0 : win.x1] = rgb_t
            depth_out[win.y0 : win.y1, win.x0 : win.x1] = dep_t
            alpha_out[win.y0 : win.y1, win.x0 : win.x1] = alp_t
    return rgb_out, depth_out, alpha_out


def _render_single_novel(
    request: RenderViewsRequest,
    pose: CameraPose,
    intrinsics: torch.Tensor,
    rasterizer: RasterizerFn,
) -> NovelRender:
    if pose.world_to_cam.shape != (4, 4):
        raise ValueError("pose.world_to_cam must have shape (4, 4).")
    height, width = request.image_hw
    w2c = torch.from_numpy(pose.world_to_cam).to(
        device=request.params.means.device, dtype=torch.float32
    )
    use_tiled = (
        request.tile_size is not None and max(height, width) > request.tile_size
    )
    if use_tiled:
        assert request.tile_size is not None
        rgb_hw3, depth_hw, alpha_hw = render_tiled_frame(
            TiledRenderRequest(
                params=request.params,
                world_to_cam=w2c,
                focal_px=request.focal_px,
                image_hw=(height, width),
                spec=(request.sh_degree, request.tile_size),
            ),
            rasterizer=rasterizer,
        )
    else:
        rgb_hw3, depth_hw, alpha_hw = rasterizer(
            RasterizeRequest(
                params=request.params,
                world_to_cam=w2c,
                intrinsics=intrinsics,
                width=width,
                height=height,
                sh_degree=request.sh_degree,
            )
        )
    return NovelRender(
        pose=pose,
        rgb=_to_uint8_hwc(rgb_hw3),
        depth=_to_f32_hw(depth_hw),
        alpha=_to_f32_hw(alpha_hw),
        fixed_rgb=None,
    )


def iter_novel_renders(
    request: RenderViewsRequest,
    rasterizer: RasterizerFn = gsplat_rasterize,
) -> Iterator[NovelRender]:
    """Stream ``RGB+ED`` novel views one pose at a time.

    Args:
        request: Batch novel-view rendering parameters and target poses.
        rasterizer: Differentiable rasterizer callable (defaults to
            ``gsplat_rasterize``).

    Yields:
        ``NovelRender`` objects matching ``request.poses`` order.

    Raises:
        ValueError: If dimensions, ``focal_px``, ``sh_degree``, or poses are
            invalid.
    """
    height, width = _validate_render_request(request)
    intrinsics = _build_intrinsics(
        width, height, request.focal_px, request.params.means.device
    )
    with torch.no_grad():
        for pose in request.poses:
            yield _render_single_novel(request, pose, intrinsics, rasterizer)


def render_novel_views(
    request: RenderViewsRequest,
    rasterizer: RasterizerFn = gsplat_rasterize,
) -> list[NovelRender]:
    """Render ``RGB+ED`` novel views for a batch of OpenCV camera poses.

    Args:
        request: Batch novel-view rendering parameters and target poses.
        rasterizer: Differentiable rasterizer callable (defaults to
            ``gsplat_rasterize``).

    Returns:
        List of ``NovelRender`` objects matching ``request.poses`` order.

    Raises:
        ValueError: If dimensions, ``focal_px``, ``sh_degree``, or poses are
            invalid.
    """
    return list(iter_novel_renders(request, rasterizer))


def _trim_excess_splats(
    param_dict: dict[str, torch.nn.Parameter],
    optimizers: dict[str, Optimizer],
    state: dict[str, Any],  # gsplat state dict holds heterogeneous values.
    overflow: int,
) -> None:
    n_curr = int(param_dict["means"].shape[0])
    if overflow <= 0 or n_curr == 0:
        return
    drop_k = min(overflow, n_curr)
    opacities = torch.sigmoid(param_dict["opacities"].detach().flatten())
    drop_idx = torch.topk(opacities, drop_k, largest=False).indices
    drop_mask = torch.zeros(n_curr, dtype=torch.bool, device=opacities.device)
    drop_mask[drop_idx] = True
    gsplat_remove(
        params=param_dict, optimizers=optimizers, state=state, mask=drop_mask
    )


class _DensityController:
    """Wraps ``gsplat.DefaultStrategy`` with a strict ``max_splats`` cap."""

    def __init__(
        self,
        strategy: gsplat.DefaultStrategy,
        state: dict[str, Any],  # gsplat state dict holds heterogeneous values.
        max_splats: int,
    ) -> None:
        self._strategy = strategy
        self._state = state
        self._max_splats = max_splats

    def pre_backward(
        self,
        param_dict: dict[str, torch.nn.Parameter],
        optimizers: dict[str, Optimizer],
        step: int,
        info: dict[str, Any],  # gsplat meta dict holds heterogeneous values.
    ) -> None:
        """Retain 2D means gradients before backward if available."""
        means2d = info.get("means2d")
        if isinstance(means2d, torch.Tensor) and means2d.requires_grad:
            self._strategy.step_pre_backward(
                param_dict, optimizers, self._state, step, info
            )

    def post_backward(
        self,
        param_dict: dict[str, torch.nn.Parameter],
        optimizers: dict[str, Optimizer],
        step: int,
        info: dict[str, Any],  # gsplat meta dict holds heterogeneous values.
    ) -> None:
        """Apply DefaultStrategy densification paused at ``max_splats``."""
        if int(param_dict["means"].shape[0]) >= self._max_splats:
            return
        means2d = info.get("means2d")
        if not isinstance(means2d, torch.Tensor):
            return
        grad_attr = "absgrad" if self._strategy.absgrad else "grad"
        if getattr(means2d, grad_attr, None) is None:
            return
        self._strategy.step_post_backward(
            param_dict, optimizers, self._state, step, info, packed=False
        )
        overflow = int(param_dict["means"].shape[0]) - self._max_splats
        if overflow > 0:
            _trim_excess_splats(param_dict, optimizers, self._state, overflow)


def _validate_geom(geom: GeometryData) -> tuple[int, int]:
    if geom.rgb.ndim != 3 or geom.rgb.shape[2] != 3:
        raise ValueError("geom.rgb must have shape (H, W, 3).")
    ext_h, ext_w = geom.rgb.shape[:2]
    if geom.points_3d.shape != (ext_h, ext_w, 3):
        raise ValueError("geom.points_3d shape must match geom.rgb.")
    if geom.valid_mask.shape != (ext_h, ext_w):
        raise ValueError("geom.valid_mask shape must match geom.rgb[:2].")
    if geom.source_mask.shape != (ext_h, ext_w):
        raise ValueError("geom.source_mask shape must match geom.rgb[:2].")
    if geom.pad < 0 or ext_h <= 2 * geom.pad or ext_w <= 2 * geom.pad:
        raise ValueError("geom.pad is inconsistent with geom.rgb shape.")
    if not math.isfinite(geom.focal_px) or geom.focal_px <= 0.0:
        raise ValueError("geom.focal_px must be finite and positive.")
    return ext_h - 2 * geom.pad, ext_w - 2 * geom.pad


def _validate_stage_config(
    config: RefineConfig, steps: int, step_label: str
) -> None:
    if steps < 0:
        raise ValueError(f"{step_label} must be non-negative.")
    if config.max_splats <= 0:
        raise ValueError("max_splats must be positive.")
    _validate_sh_degree(config.sh_degree)


def _rgb_to_bchw_tensor(
    rgb: NDArray[np.uint8],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    hw3 = torch.from_numpy(rgb.astype(np.float32) / 255.0).to(device)
    return hw3, hw3.permute(2, 0, 1).unsqueeze(0)


def _build_border_bundle(
    geom: GeometryData, device: torch.device
) -> _BorderBundle | None:
    border_np = ~geom.source_mask
    if geom.pad <= 0 or not bool(np.any(border_np)):
        return None
    ext_h, ext_w = geom.rgb.shape[:2]
    _, ext_bchw = _rgb_to_bchw_tensor(geom.rgb, device)
    ext_depth = torch.from_numpy(geom.points_3d[..., 2].astype(np.float32)).to(
        device
    )
    border_mask = torch.from_numpy(border_np).to(device)
    ext_valid = (
        torch.from_numpy(geom.valid_mask.astype(bool)).to(device) & border_mask
    )
    return _BorderBundle(
        ext_bchw=ext_bchw,
        ext_depth_hw=ext_depth,
        ext_valid_hw=ext_valid,
        border_mask_hw=border_mask,
        ext_intrinsics=_build_intrinsics(ext_w, ext_h, geom.focal_px, device),
        ext_hw=(ext_h, ext_w),
    )


def _build_supervision_views(
    geom: GeometryData, device: torch.device
) -> _SupervisionViews:
    inner_h, inner_w = _validate_geom(geom)
    pad = geom.pad
    src_rgb = geom.rgb[pad : pad + inner_h, pad : pad + inner_w]
    src_hw3, src_bchw = _rgb_to_bchw_tensor(src_rgb, device)
    src_depth = torch.from_numpy(
        geom.points_3d[pad : pad + inner_h, pad : pad + inner_w, 2].astype(
            np.float32
        )
    ).to(device)
    src_valid = torch.from_numpy(
        geom.valid_mask[pad : pad + inner_h, pad : pad + inner_w].astype(bool)
    ).to(device)
    if geom.object_union_mask is not None:
        obj_inner = torch.from_numpy(
            geom.object_union_mask[
                pad : pad + inner_h, pad : pad + inner_w
            ].astype(bool)
        ).to(device)
        src_valid = src_valid & ~obj_inner
    scene_scale = max(0.1, compute_pivot_depth(geom.points_3d, geom.valid_mask))
    return _SupervisionViews(
        src_rgb_hw3=src_hw3,
        src_bchw=src_bchw,
        src_depth_hw=src_depth,
        src_valid_hw=src_valid,
        src_intrinsics=_build_intrinsics(
            inner_w, inner_h, geom.focal_px, device
        ),
        src_hw=(inner_h, inner_w),
        border=_build_border_bundle(geom, device),
        eye_w2c=torch.eye(4, dtype=torch.float32, device=device),
        scene_scale=scene_scale,
        focal_px=geom.focal_px,
    )


def _to_trainable_dict(
    params: GaussianParams, train_sh_n: bool
) -> dict[str, torch.nn.Parameter]:
    return {
        "means": torch.nn.Parameter(params.means.detach().clone()),
        "quats": torch.nn.Parameter(params.quats.detach().clone()),
        "scales": torch.nn.Parameter(params.log_scales.detach().clone()),
        "opacities": torch.nn.Parameter(params.opacity_logits.detach().clone()),
        "sh0": torch.nn.Parameter(params.sh0.detach().clone()),
        "sh_n": torch.nn.Parameter(
            params.sh_n.detach().clone(),
            requires_grad=train_sh_n and params.sh_n.shape[1] > 0,
        ),
    }


def _build_optimizers(
    param_dict: dict[str, torch.nn.Parameter],
    scene_scale: float,
    total_steps: int,
) -> tuple[dict[str, Optimizer], ExponentialLR]:
    lrs = {
        "means": _LR_MEANS_BASE * scene_scale,
        "quats": _LR_QUATS,
        "scales": _LR_LOG_SCALES,
        "opacities": _LR_OPACITY,
        "sh0": _LR_SH0,
        "sh_n": _LR_SH_N,
    }
    optimizers: dict[str, Optimizer] = {
        name: Adam([param], lr=lrs[name], eps=1e-15)
        for name, param in param_dict.items()
        if param.requires_grad
    }
    gamma = _LR_MEANS_DECAY_RATIO ** (1.0 / max(1, total_steps))
    scheduler = ExponentialLR(optimizers["means"], gamma=gamma)
    return optimizers, scheduler


def _make_train_state(
    params: GaussianParams,
    views: _SupervisionViews,
    config: RefineConfig,
    rasterizer: RasterizerFn,
    stage_spec: tuple[int, bool],
) -> _TrainState:
    total_steps, train_sh_n = stage_spec
    param_dict = _to_trainable_dict(params, train_sh_n=train_sh_n)
    optimizers, scheduler = _build_optimizers(
        param_dict, views.scene_scale, total_steps
    )
    density: _DensityController | None = None
    if param_dict["means"].is_cuda and rasterizer is gsplat_rasterize:
        refine_start = min(100, max(10, total_steps // 5))
        refine_every = min(100, max(10, total_steps // 5))
        refine_stop = max(
            refine_start + 1, total_steps - max(10, total_steps // 10)
        )
        strategy = gsplat.DefaultStrategy(
            refine_start_iter=refine_start,
            refine_stop_iter=refine_stop,
            refine_every=refine_every,
            reset_every=max(total_steps + 1, 3000),
            absgrad=True,
            grow_grad2d=_GROW_GRAD2D_ABSGRAD,
        )
        strategy.check_sanity(param_dict, optimizers)
        density = _DensityController(
            strategy=strategy,
            state=strategy.initialize_state(scene_scale=views.scene_scale),
            max_splats=config.max_splats,
        )
    return _TrainState(
        param_dict=param_dict,
        optimizers=optimizers,
        means_scheduler=scheduler,
        density=density,
        rasterizer=rasterizer,
    )


def _params_from_dict(
    param_dict: dict[str, torch.nn.Parameter],
) -> GaussianParams:
    return GaussianParams(
        means=param_dict["means"],
        quats=param_dict["quats"],
        log_scales=param_dict["scales"],
        opacity_logits=param_dict["opacities"],
        sh0=param_dict["sh0"],
        sh_n=param_dict["sh_n"],
    )


def _detached_params(
    param_dict: dict[str, torch.nn.Parameter],
) -> GaussianParams:
    with torch.no_grad():
        quats = F.normalize(param_dict["quats"].detach(), dim=-1)
    return GaussianParams(
        means=param_dict["means"].detach().clone(),
        quats=quats.clone(),
        log_scales=param_dict["scales"].detach().clone(),
        opacity_logits=param_dict["opacities"].detach().clone(),
        sh0=param_dict["sh0"].detach().clone(),
        sh_n=param_dict["sh_n"].detach().clone(),
    )


def _compute_step_loss(
    state: _TrainState,
    target: _RenderTarget,
    step_cfg: _StepConfig,
    rendered: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    rgb_hw3, depth_hw = rendered
    pred_bchw = rgb_hw3.permute(2, 0, 1).unsqueeze(0)
    loss = target.photo_weight * photometric_loss(
        pred_bchw, target.target_bchw, _LAMBDA_SSIM, mask=target.mask_hw
    )
    if target.target_depth_hw is not None and target.depth_valid_hw is not None:
        loss = loss + target.depth_weight * depth_anchor_loss(
            depth_hw, target.target_depth_hw, target.depth_valid_hw
        )
    loss = loss + _ANISO_WEIGHT * scale_anisotropy_loss(
        state.param_dict["scales"], max_scale=step_cfg.max_scale
    )
    if step_cfg.sh_reg_weight > 0.0 and state.param_dict["sh_n"].requires_grad:
        loss = loss + step_cfg.sh_reg_weight * sh_regularization_loss(
            state.param_dict["sh_n"]
        )
    return loss


def _damp_protected_gradients(
    param_dict: dict[str, torch.nn.Parameter],
    protected_mask: torch.Tensor | None,
) -> None:
    if protected_mask is None or not bool(protected_mask.any().item()):
        return
    mask = protected_mask
    for name in ("means", "quats", "scales", "opacities"):
        grad = param_dict[name].grad
        if grad is None or grad.shape[0] != mask.shape[0]:
            continue
        grad[mask] = grad[mask] * _BACK_GEOM_GRAD_SCALE


def _attach_protected_mask(
    state: _TrainState,
    protected_mask: torch.Tensor | None,
) -> _TrainState:
    if protected_mask is None or not bool(protected_mask.any().item()):
        return state
    return _TrainState(
        param_dict=state.param_dict,
        optimizers=state.optimizers,
        means_scheduler=state.means_scheduler,
        density=None,
        rasterizer=state.rasterizer,
        protected_mask=protected_mask.to(
            device=state.param_dict["means"].device, dtype=torch.bool
        ),
    )


def _run_opt_step(
    state: _TrainState,
    target: _RenderTarget,
    step_cfg: _StepConfig,
) -> None:
    for opt in state.optimizers.values():
        opt.zero_grad(set_to_none=True)
    req = RasterizeRequest(
        params=_params_from_dict(state.param_dict),
        world_to_cam=target.world_to_cam,
        intrinsics=target.intrinsics,
        width=target.width,
        height=target.height,
        sh_degree=step_cfg.active_sh,
    )
    info: dict[str, Any] = {}  # gsplat meta dict holds heterogeneous values.
    if state.density is not None:
        rgb_hw3, depth_hw, _, info = _gsplat_rasterize_with_info(req)
        state.density.pre_backward(
            state.param_dict, state.optimizers, step_cfg.step, info
        )
    else:
        rgb_hw3, depth_hw, _ = state.rasterizer(req)
    loss = _compute_step_loss(state, target, step_cfg, (rgb_hw3, depth_hw))
    torch.autograd.backward(loss)
    _damp_protected_gradients(state.param_dict, state.protected_mask)
    for opt in state.optimizers.values():
        opt.step()
    state.means_scheduler.step()
    if state.density is not None:
        state.density.post_backward(
            state.param_dict, state.optimizers, step_cfg.step, info
        )


def _source_render_target(
    views: _SupervisionViews, use_border: bool
) -> _RenderTarget:
    if use_border and views.border is not None:
        border = views.border
        ext_h, ext_w = border.ext_hw
        return _RenderTarget(
            world_to_cam=views.eye_w2c,
            intrinsics=border.ext_intrinsics,
            width=ext_w,
            height=ext_h,
            target_bchw=border.ext_bchw,
            mask_hw=border.border_mask_hw,
            target_depth_hw=border.ext_depth_hw,
            depth_valid_hw=border.ext_valid_hw,
            photo_weight=_BORDER_LOSS_WEIGHT,
            depth_weight=_BORDER_LOSS_WEIGHT * _DEPTH_WEIGHT,
        )
    src_h, src_w = views.src_hw
    return _RenderTarget(
        world_to_cam=views.eye_w2c,
        intrinsics=views.src_intrinsics,
        width=src_w,
        height=src_h,
        target_bchw=views.src_bchw,
        mask_hw=None,
        target_depth_hw=views.src_depth_hw,
        depth_valid_hw=views.src_valid_hw,
        photo_weight=1.0,
        depth_weight=_DEPTH_WEIGHT,
    )


def _novel_render_target(
    view: NovelRender, focal_px: float, device: torch.device
) -> _RenderTarget:
    assert view.fixed_rgb is not None
    height, width = view.fixed_rgb.shape[:2]
    _, target_bchw = _rgb_to_bchw_tensor(view.fixed_rgb, device)
    return _RenderTarget(
        world_to_cam=torch.from_numpy(view.pose.world_to_cam).to(
            device=device, dtype=torch.float32
        ),
        intrinsics=_build_intrinsics(width, height, focal_px, device),
        width=width,
        height=height,
        target_bchw=target_bchw,
        mask_hw=None,
        target_depth_hw=None,
        depth_valid_hw=None,
        photo_weight=_NOVEL_LOSS_WEIGHT,
        depth_weight=0.0,
    )


@dataclass(frozen=True)
class _NovelCpuTarget:
    """CPU-resident uint8 novel target sliced per tile during tiled distill."""

    world_to_cam: torch.Tensor
    fixed_rgb_u8: NDArray[np.uint8]
    height: int
    width: int


def _should_tile(hw: tuple[int, int], config: RefineConfig) -> bool:
    return config.tiled and max(hw) > config.tile_size


def _slice_source_tile(
    views: _SupervisionViews, win: TileWindow
) -> _RenderTarget:
    src_h, src_w = views.src_hw
    device = views.src_intrinsics.device
    return _RenderTarget(
        world_to_cam=views.eye_w2c,
        intrinsics=tile_intrinsics(src_w, src_h, views.focal_px, win, device),
        width=win.width,
        height=win.height,
        target_bchw=views.src_bchw[:, :, win.y0 : win.y1, win.x0 : win.x1],
        mask_hw=None,
        target_depth_hw=views.src_depth_hw[win.y0 : win.y1, win.x0 : win.x1],
        depth_valid_hw=views.src_valid_hw[win.y0 : win.y1, win.x0 : win.x1],
        photo_weight=1.0,
        depth_weight=_DEPTH_WEIGHT,
    )


def _slice_border_tile(
    views: _SupervisionViews, win: TileWindow
) -> _RenderTarget:
    assert views.border is not None
    border = views.border
    ext_h, ext_w = border.ext_hw
    device = border.ext_intrinsics.device
    return _RenderTarget(
        world_to_cam=views.eye_w2c,
        intrinsics=tile_intrinsics(ext_w, ext_h, views.focal_px, win, device),
        width=win.width,
        height=win.height,
        target_bchw=border.ext_bchw[:, :, win.y0 : win.y1, win.x0 : win.x1],
        mask_hw=border.border_mask_hw[win.y0 : win.y1, win.x0 : win.x1],
        target_depth_hw=border.ext_depth_hw[win.y0 : win.y1, win.x0 : win.x1],
        depth_valid_hw=border.ext_valid_hw[win.y0 : win.y1, win.x0 : win.x1],
        photo_weight=_BORDER_LOSS_WEIGHT,
        depth_weight=_BORDER_LOSS_WEIGHT * _DEPTH_WEIGHT,
    )


def _slice_novel_tile(
    target: _NovelCpuTarget,
    focal_px: float,
    win: TileWindow,
    device: torch.device,
) -> _RenderTarget:
    crop_u8 = target.fixed_rgb_u8[win.y0 : win.y1, win.x0 : win.x1]
    _, crop_bchw = _rgb_to_bchw_tensor(crop_u8, device)
    return _RenderTarget(
        world_to_cam=target.world_to_cam,
        intrinsics=tile_intrinsics(
            target.width, target.height, focal_px, win, device
        ),
        width=win.width,
        height=win.height,
        target_bchw=crop_bchw,
        mask_hw=None,
        target_depth_hw=None,
        depth_valid_hw=None,
        photo_weight=_NOVEL_LOSS_WEIGHT,
        depth_weight=0.0,
    )


def _evaluate_source_psnr(
    params: GaussianParams,
    views: _SupervisionViews,
    eval_cfg: tuple[int, int | None],
    rasterizer: RasterizerFn,
) -> float:
    sh_degree, tile_size = eval_cfg
    src_h, src_w = views.src_hw
    with torch.no_grad():
        if tile_size is not None and max(src_h, src_w) > tile_size:
            rgb_hw3, _, _ = render_tiled_frame(
                TiledRenderRequest(
                    params=params,
                    world_to_cam=views.eye_w2c,
                    focal_px=views.focal_px,
                    image_hw=(src_h, src_w),
                    spec=(sh_degree, tile_size),
                ),
                rasterizer=rasterizer,
            )
        else:
            rgb_hw3, _, _ = rasterizer(
                RasterizeRequest(
                    params=params,
                    world_to_cam=views.eye_w2c,
                    intrinsics=views.src_intrinsics,
                    width=src_w,
                    height=src_h,
                    sh_degree=sh_degree,
                )
            )
        mse = float(
            torch.mean(
                (rgb_hw3.clamp(0.0, 1.0) - views.src_rgb_hw3) ** 2
            ).item()
        )
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def _tile_lists_for_views(
    views: _SupervisionViews, config: RefineConfig
) -> tuple[list[TileWindow], list[TileWindow]]:
    src_h, src_w = views.src_hw
    src_tiles = compute_tile_grid(
        src_h, src_w, config.tile_size, config.tile_overlap
    )
    if views.border is None:
        return src_tiles, []
    ext_h, ext_w = views.border.ext_hw
    pad = max(0, (ext_h - src_h) // 2)
    b_tiles = select_border_tile_windows((ext_h, ext_w), pad, config.tile_size)
    return src_tiles, b_tiles


def _run_warm_steps(
    state: _TrainState, views: _SupervisionViews, config: RefineConfig
) -> None:
    max_scale = max(0.5, 0.25 * views.scene_scale)
    has_border = views.border is not None
    use_tiled = _should_tile(views.src_hw, config)
    src_tiles, border_tiles = (
        _tile_lists_for_views(views, config) if use_tiled else ([], [])
    )
    s_idx = 0
    b_idx = 0
    for step in range(config.warm_steps):
        use_border = (
            has_border
            and config.warm_steps >= 2
            and step % _BORDER_INTERVAL == 1
        )
        if use_tiled and use_border:
            target = _slice_border_tile(
                views, border_tiles[b_idx % len(border_tiles)]
            )
            b_idx += 1
        elif use_tiled:
            target = _slice_source_tile(
                views, src_tiles[s_idx % len(src_tiles)]
            )
            s_idx += 1
        else:
            target = _source_render_target(views, use_border=use_border)
        step_cfg = _StepConfig(
            step=step, active_sh=0, max_scale=max_scale, sh_reg_weight=0.0
        )
        _run_opt_step(state, target, step_cfg)


def run_warm_fit(
    params: GaussianParams,
    geom: GeometryData,
    config: RefineConfig,
    rasterizer: RasterizerFn = gsplat_rasterize,
    *,
    preserve_indices: bool = False,
) -> tuple[GaussianParams, float]:
    """Run Stage 3 degree-0 photometric warm fit on source & border crops.

    Args:
        params: Initialized world-space Gaussian parameters from Stage 2.
        geom: Stage 1 geometry (source RGB, metric depth, border mask).
        config: Pipeline configuration (``warm_steps``, ``max_splats``, etc.).
        rasterizer: Differentiable rasterizer callable.
        preserve_indices: When ``True``, bypasses ``DefaultStrategy`` pruning
            and splitting so splat indices remain 1:1 with the input order.

    Returns:
        Tuple ``(updated_params, source_psnr_db)`` with final inner-crop PSNR.

    Raises:
        ValueError: If inputs, geometry shapes, or configuration are invalid.
    """
    _validate_params(params, config.sh_degree)
    _validate_stage_config(config, config.warm_steps, "warm_steps")
    views = _build_supervision_views(geom, params.means.device)
    state = _make_train_state(
        params, views, config, rasterizer, (config.warm_steps, False)
    )
    if preserve_indices:
        state = _TrainState(
            param_dict=state.param_dict,
            optimizers=state.optimizers,
            means_scheduler=state.means_scheduler,
            density=None,
            rasterizer=state.rasterizer,
            protected_mask=state.protected_mask,
        )
    _run_warm_steps(state, views, config)
    updated = _detached_params(state.param_dict)
    eval_tile = config.tile_size if _should_tile(views.src_hw, config) else None
    psnr = _evaluate_source_psnr(
        updated, views, (0, eval_tile), rasterizer=rasterizer
    )
    return updated, psnr


def _prepare_novel_targets(
    novel_views: list[NovelRender],
    focal_px: float,
    device: torch.device,
) -> list[_RenderTarget]:
    targets: list[_RenderTarget] = []
    for view in novel_views:
        if view.pose.world_to_cam.shape != (4, 4):
            raise ValueError("pose.world_to_cam must have shape (4, 4).")
        if view.fixed_rgb is None:
            continue
        if view.fixed_rgb.ndim != 3 or view.fixed_rgb.shape[2] != 3:
            raise ValueError("view.fixed_rgb must have shape (H, W, 3).")
        targets.append(_novel_render_target(view, focal_px, device))
    return targets


def _prepare_novel_cpu_targets(
    novel_views: list[NovelRender], device: torch.device
) -> list[_NovelCpuTarget]:
    targets: list[_NovelCpuTarget] = []
    for view in novel_views:
        if view.pose.world_to_cam.shape != (4, 4):
            raise ValueError("pose.world_to_cam must have shape (4, 4).")
        if view.fixed_rgb is None:
            continue
        if view.fixed_rgb.ndim != 3 or view.fixed_rgb.shape[2] != 3:
            raise ValueError("view.fixed_rgb must have shape (H, W, 3).")
        h, w = view.fixed_rgb.shape[:2]
        w2c = torch.from_numpy(view.pose.world_to_cam).to(
            device=device, dtype=torch.float32
        )
        targets.append(_NovelCpuTarget(w2c, view.fixed_rgb, int(h), int(w)))
    return targets


def _active_sh_degree(
    step: int, total_steps: int, max_degree: int, round_idx: int
) -> int:
    if max_degree <= 0:
        return 0
    start_degree = min(max_degree, max(1, round_idx))
    span = max_degree - start_degree + 1
    return min(max_degree, start_degree + (step * span) // max(1, total_steps))


def _shuffled_novel_indices(
    num_targets: int, total_steps: int, seed: int
) -> list[int]:
    if num_targets <= 0 or total_steps <= 0:
        return []
    rng = np.random.default_rng(seed)
    order: list[int] = []
    while len(order) < total_steps:
        perm = rng.permutation(num_targets).tolist()
        order.extend(int(idx) for idx in perm)
    return order


def _build_distill_schedule(
    views: _SupervisionViews,
    novel_targets: list[_RenderTarget],
    config: RefineConfig,
    round_idx: int,
) -> list[_RenderTarget]:
    novel_order = _shuffled_novel_indices(
        len(novel_targets), config.round_steps, config.seed + round_idx
    )
    schedule: list[_RenderTarget] = []
    source_count = 0
    novel_cursor = 0
    for step in range(config.round_steps):
        if not novel_targets or step % 2 == 0:
            use_border = (
                views.border is not None
                and source_count % _BORDER_INTERVAL == 1
            )
            schedule.append(_source_render_target(views, use_border=use_border))
            source_count += 1
        else:
            schedule.append(novel_targets[novel_order[novel_cursor]])
            novel_cursor += 1
    return schedule


def _run_distill_steps(
    state: _TrainState,
    views: _SupervisionViews,
    novel_targets: list[_RenderTarget],
    request: DistillRoundRequest,
) -> None:
    config = request.config
    schedule = _build_distill_schedule(
        views, novel_targets, config, request.round_idx
    )
    max_scale = max(0.5, 0.25 * views.scene_scale)
    for step, target in enumerate(schedule):
        active_sh = _active_sh_degree(
            step, config.round_steps, config.sh_degree, request.round_idx
        )
        step_cfg = _StepConfig(
            step=step,
            active_sh=active_sh,
            max_scale=max_scale,
            sh_reg_weight=_SH_REG_WEIGHT,
        )
        _run_opt_step(state, target, step_cfg)


def _run_tiled_distill_steps(
    state: _TrainState,
    views: _SupervisionViews,
    novel_cpu: list[_NovelCpuTarget],
    request: DistillRoundRequest,
) -> None:
    config = request.config
    device = state.param_dict["means"].device
    src_tiles, border_tiles = _tile_lists_for_views(views, config)
    novel_order = _shuffled_novel_indices(
        len(novel_cpu), config.round_steps, config.seed + request.round_idx
    )
    max_scale = max(0.5, 0.25 * views.scene_scale)
    s_idx, b_idx, n_idx = 0, 0, 0
    for step in range(config.round_steps):
        if not novel_cpu or step % 2 == 0:
            use_border = (
                bool(border_tiles) and (s_idx + b_idx) % _BORDER_INTERVAL == 1
            )
            if use_border:
                target = _slice_border_tile(
                    views, border_tiles[b_idx % len(border_tiles)]
                )
                b_idx += 1
            else:
                target = _slice_source_tile(
                    views, src_tiles[s_idx % len(src_tiles)]
                )
                s_idx += 1
        else:
            nt = novel_cpu[novel_order[n_idx]]
            n_tiles = compute_tile_grid(
                nt.height, nt.width, config.tile_size, config.tile_overlap
            )
            win = n_tiles[(n_idx // max(1, len(novel_cpu))) % len(n_tiles)]
            target = _slice_novel_tile(nt, views.focal_px, win, device)
            n_idx += 1
        active_sh = _active_sh_degree(
            step, config.round_steps, config.sh_degree, request.round_idx
        )
        step_cfg = _StepConfig(
            step=step,
            active_sh=active_sh,
            max_scale=max_scale,
            sh_reg_weight=_SH_REG_WEIGHT,
        )
        _run_opt_step(state, target, step_cfg)


def run_distillation_round(
    request: DistillRoundRequest,
    rasterizer: RasterizerFn = gsplat_rasterize,
) -> tuple[GaussianParams, float]:
    """Run one Stage 4 progressive multi-view full-SH distillation round.

    Args:
        request: Distillation round inputs, geometry, Difix views, and config.
        rasterizer: Differentiable rasterizer callable.

    Returns:
        Tuple ``(updated_params, source_psnr_db)`` with final inner-crop PSNR.

    Raises:
        ValueError: If inputs, geometry, novel views, or config are invalid.
    """
    config = request.config
    _validate_params(request.params, config.sh_degree)
    _validate_stage_config(config, config.round_steps, "round_steps")
    if request.round_idx < 0:
        raise ValueError("round_idx must be non-negative.")
    device = request.params.means.device
    views = _build_supervision_views(request.geom, device)
    state = _attach_protected_mask(
        _make_train_state(
            request.params,
            views,
            config,
            rasterizer,
            (config.round_steps, config.sh_degree > 0),
        ),
        request.protected_mask,
    )
    use_tiled = _should_tile(views.src_hw, config)
    if use_tiled:
        novel_cpu = _prepare_novel_cpu_targets(request.novel_views, device)
        _run_tiled_distill_steps(state, views, novel_cpu, request)
    else:
        novel_targets = _prepare_novel_targets(
            request.novel_views, views.focal_px, device
        )
        _run_distill_steps(state, views, novel_targets, request)
    updated = _detached_params(state.param_dict)
    eval_tile = config.tile_size if use_tiled else None
    psnr = _evaluate_source_psnr(
        updated, views, (config.sh_degree, eval_tile), rasterizer=rasterizer
    )
    return updated, psnr
