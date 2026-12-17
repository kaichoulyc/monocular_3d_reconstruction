"""Unit tests for Stage 3/4 gsplat anti-aliased optimizer and distillation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import gsplat
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim.adam import Adam
from torch.optim.optimizer import Optimizer

from gs_refine.cameras import generate_orbit_poses
from gs_refine.config import (
    GaussianParams,
    GeometryData,
    NovelRender,
    RefineConfig,
)
from gs_refine.init import initialize_gaussians
from gs_refine.optimize import (
    DistillRoundRequest,
    RasterizeRequest,
    RenderViewsRequest,
    _DensityController,
    gsplat_rasterize,
    render_novel_views,
    run_distillation_round,
    run_warm_fit,
)

_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_SH_C1 = math.sqrt(3.0 / (4.0 * math.pi))


@dataclass(frozen=True)
class _RasterCall:
    """Recorded call metadata for verifying rasterizer supervision."""

    width: int
    height: int
    cx: float
    cy: float
    sh_degree: int
    is_source_pose: bool


class _DifferentiableMockRasterizer:
    """Fast pure-PyTorch differentiable splat rasterizer for CPU unit tests."""

    def __init__(self) -> None:
        self.calls: list[_RasterCall] = []

    def __call__(
        self, request: RasterizeRequest
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._record_call(request)
        params = request.params
        height, width = request.height, request.width
        device = params.means.device
        if params.means.shape[0] == 0:
            return (
                torch.zeros((height, width, 3), device=device),
                torch.zeros((height, width), device=device),
                torch.zeros((height, width), device=device),
            )
        z_cam, u_px, v_px = _project_points(
            params.means, request.world_to_cam, request.intrinsics
        )
        order = torch.argsort(z_cam.detach())
        contrib = _alpha_weights(
            params, (u_px[order], v_px[order]), z_cam[order], request
        )
        sh_rgb = _eval_mock_sh(params, request)[order]
        rgb_hw3 = (contrib.unsqueeze(-1) * sh_rgb[:, None, None, :]).sum(dim=0)
        alpha_hw = contrib.sum(dim=0)
        depth_hw = (contrib * z_cam[order, None, None]).sum(
            dim=0
        ) / alpha_hw.clamp_min(1e-4)
        return rgb_hw3, depth_hw, alpha_hw

    def _record_call(self, request: RasterizeRequest) -> None:
        eye = torch.eye(
            4, device=request.world_to_cam.device, dtype=torch.float32
        )
        is_src = bool(torch.allclose(request.world_to_cam, eye, atol=1e-5))
        self.calls.append(
            _RasterCall(
                width=request.width,
                height=request.height,
                cx=float(request.intrinsics[0, 2].item()),
                cy=float(request.intrinsics[1, 2].item()),
                sh_degree=request.sh_degree,
                is_source_pose=is_src,
            )
        )


def _project_points(
    means: torch.Tensor,
    world_to_cam: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rot = world_to_cam[:3, :3]
    trans = world_to_cam[:3, 3]
    cam_pts = means @ rot.T + trans
    z_cam = cam_pts[:, 2].clamp_min(0.05)
    u_px = intrinsics[0, 0] * (cam_pts[:, 0] / z_cam) + intrinsics[0, 2]
    v_px = intrinsics[1, 1] * (cam_pts[:, 1] / z_cam) + intrinsics[1, 2]
    return z_cam, u_px, v_px


def _alpha_weights(
    params: GaussianParams,
    uv_sorted: tuple[torch.Tensor, torch.Tensor],
    z_sorted: torch.Tensor,
    request: RasterizeRequest,
) -> torch.Tensor:
    device = params.means.device
    order = torch.argsort(
        (params.means @ request.world_to_cam[:3, :3].T)[:, 2]
        + request.world_to_cam[2, 3]
    )
    scales_xy = torch.exp(params.log_scales[order, :2]).mean(dim=-1)
    sigma_px = (scales_xy * request.intrinsics[0, 0] / z_sorted).clamp(
        0.75, 6.0
    )
    px = torch.arange(request.width, device=device, dtype=torch.float32) + 0.5
    py = torch.arange(request.height, device=device, dtype=torch.float32) + 0.5
    dx = px[None, None, :] - uv_sorted[0][:, None, None]
    dy = py[None, :, None] - uv_sorted[1][:, None, None]
    dist_sq = dx * dx + dy * dy
    gauss = torch.exp(-0.5 * dist_sq / (sigma_px[:, None, None] ** 2))
    opac = torch.sigmoid(params.opacity_logits[order])[:, None, None]
    alpha = (opac * gauss).clamp(max=0.99)
    ones = torch.ones(
        (1, request.height, request.width),
        device=device,
        dtype=torch.float32,
    )
    one_minus = torch.cat([ones, (1.0 - alpha[:-1]).clamp_min(1e-4)], dim=0)
    transmittance = torch.cumprod(one_minus, dim=0)
    return alpha * transmittance


def _eval_mock_sh(
    params: GaussianParams, request: RasterizeRequest
) -> torch.Tensor:
    rgb = 0.5 + _SH_C0 * params.sh0[:, 0, :]
    if request.sh_degree <= 0 or params.sh_n.shape[1] == 0:
        return rgb
    rot = request.world_to_cam[:3, :3]
    trans = request.world_to_cam[:3, 3]
    cam_pos = -(rot.T @ trans)
    dirs = F.normalize(params.means - cam_pos.unsqueeze(0), dim=-1)
    dx, dy, dz = dirs.unbind(dim=-1)
    sh1 = (
        -_SH_C1 * dy[:, None] * params.sh_n[:, 0, :]
        + _SH_C1 * dz[:, None] * params.sh_n[:, 1, :]
        - _SH_C1 * dx[:, None] * params.sh_n[:, 2, :]
    )
    rgb = rgb + sh1
    if request.sh_degree >= 2 and params.sh_n.shape[1] >= 8:
        basis2 = (3.0 * dz * dz - 1.0)[:, None]
        rgb = rgb + 0.1 * basis2 * params.sh_n[:, 3:8, :].mean(dim=1)
    if request.sh_degree >= 3 and params.sh_n.shape[1] >= 15:
        basis3 = (dx * dy * dz)[:, None]
        rgb = rgb + 0.1 * basis3 * params.sh_n[:, 8:15, :].mean(dim=1)
    return rgb


def _synthetic_geom(
    height: int = 16,
    width: int = 16,
    pad: int = 0,
    inner_color: tuple[int, int, int] = (60, 140, 210),
    border_color: tuple[int, int, int] = (230, 50, 40),
) -> GeometryData:
    ext_h = height + 2 * pad
    ext_w = width + 2 * pad
    focal = float(max(height, width))
    u = (np.arange(ext_w, dtype=np.float32) + 0.5 - ext_w * 0.5) / focal
    v = (np.arange(ext_h, dtype=np.float32) + 0.5 - ext_h * 0.5) / focal
    gx, gy = np.meshgrid(u, v)
    z_map = np.full((ext_h, ext_w), 2.0, dtype=np.float32)
    pts = np.stack([gx * z_map, gy * z_map, z_map], axis=-1).astype(np.float32)
    nrm = np.broadcast_to(
        np.array([0.0, 0.0, -1.0], dtype=np.float32), (ext_h, ext_w, 3)
    ).copy()
    rgb = np.full((ext_h, ext_w, 3), border_color, dtype=np.uint8)
    rgb[pad : pad + height, pad : pad + width] = np.array(
        inner_color, dtype=np.uint8
    )
    source_mask = np.zeros((ext_h, ext_w), dtype=bool)
    source_mask[pad : pad + height, pad : pad + width] = True
    valid_mask = np.ones((ext_h, ext_w), dtype=bool)
    return GeometryData(
        rgb=rgb,
        points_3d=pts,
        normals=nrm,
        valid_mask=valid_mask,
        source_mask=source_mask,
        focal_px=focal,
        pad=pad,
    )


def _dummy_fixed_novel_render(
    height: int = 16,
    width: int = 16,
    fixed_color: tuple[int, int, int] = (220, 90, 60),
) -> NovelRender:
    poses = generate_orbit_poses(
        pivot_depth=2.0, angle_deg=18.0, num_views=1, round_idx=1
    )
    rgb = np.full((height, width, 3), 110, dtype=np.uint8)
    depth = np.full((height, width), 2.0, dtype=np.float32)
    alpha = np.full((height, width), 0.95, dtype=np.float32)
    fixed = np.full((height, width, 3), fixed_color, dtype=np.uint8)
    return NovelRender(
        pose=poses[0],
        rgb=rgb,
        depth=depth,
        alpha=alpha,
        fixed_rgb=fixed,
    )


def _measure_source_psnr(
    params: GaussianParams,
    geom: GeometryData,
    rasterizer: _DifferentiableMockRasterizer,
) -> float:
    h_ext, w_ext = geom.rgb.shape[:2]
    pad = geom.pad
    h, w = h_ext - 2 * pad, w_ext - 2 * pad
    k_mat = torch.tensor(
        [
            [geom.focal_px, 0.0, w * 0.5],
            [0.0, geom.focal_px, h * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    rgb_hw3, _, _ = rasterizer(
        RasterizeRequest(
            params=params,
            world_to_cam=torch.eye(4, dtype=torch.float32),
            intrinsics=k_mat,
            width=w,
            height=h,
            sh_degree=0,
        )
    )
    src = torch.from_numpy(
        geom.rgb[pad : pad + h, pad : pad + w].astype(np.float32) / 255.0
    )
    mse = float(torch.mean((rgb_hw3.clamp(0.0, 1.0) - src) ** 2).item())
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def test_warm_fit_reduces_loss_with_mock_rasterizer() -> None:
    geom = _synthetic_geom(16, 16)
    init_cfg = RefineConfig(init_splats=64, sh_degree=1)
    params = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    perturbed = GaussianParams(
        means=params.means.clone(),
        quats=params.quats.clone(),
        log_scales=params.log_scales.clone(),
        opacity_logits=params.opacity_logits.clone(),
        sh0=params.sh0 + 0.15,
        sh_n=params.sh_n.clone(),
    )
    rasterizer = _DifferentiableMockRasterizer()
    init_psnr = _measure_source_psnr(perturbed, geom, rasterizer)
    cfg = RefineConfig(warm_steps=15, sh_degree=1, max_splats=128)
    updated, psnr = run_warm_fit(perturbed, geom, cfg, rasterizer=rasterizer)
    assert psnr > 15.0
    assert psnr > init_psnr
    assert updated.means.shape[0] <= 128
    assert torch.allclose(updated.sh_n, torch.zeros_like(updated.sh_n))


def test_warm_fit_with_pad_supervises_inner_crop_and_border() -> None:
    geom = _synthetic_geom(16, 16, pad=4)
    init_cfg = RefineConfig(init_splats=256, sh_degree=1)
    params = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    cfg = RefineConfig(warm_steps=8, sh_degree=1, max_splats=512)
    rasterizer = _DifferentiableMockRasterizer()
    _, psnr = run_warm_fit(params, geom, cfg, rasterizer=rasterizer)
    inner_calls = [c for c in rasterizer.calls if c.width == 16]
    border_calls = [c for c in rasterizer.calls if c.width == 24]
    assert len(inner_calls) >= 5
    assert len(border_calls) >= 1
    assert all(c.cx == 8.0 and c.cy == 8.0 for c in inner_calls)
    assert all(c.cx == 12.0 and c.cy == 12.0 for c in border_calls)
    assert rasterizer.calls[-1].width == 16
    assert rasterizer.calls[-1].height == 16
    assert psnr > 15.0


def test_distillation_round_updates_higher_order_sh() -> None:
    geom = _synthetic_geom(16, 16)
    init_cfg = RefineConfig(init_splats=64, sh_degree=3)
    params = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    novel = [_dummy_fixed_novel_render(16, 16)]
    cfg = RefineConfig(round_steps=12, sh_degree=3, max_splats=128)
    rasterizer = _DifferentiableMockRasterizer()
    req = DistillRoundRequest(
        params=params,
        geom=geom,
        novel_views=novel,
        config=cfg,
        round_idx=1,
    )
    updated, psnr = run_distillation_round(req, rasterizer=rasterizer)
    assert float(updated.sh_n.abs().max()) > 0.0
    assert math.isfinite(psnr)
    train_calls = rasterizer.calls[:-1]
    source_calls = [c for c in train_calls if c.is_source_pose]
    novel_calls = [c for c in train_calls if not c.is_source_pose]
    assert len(source_calls) == 6
    assert len(novel_calls) == 6
    sh_degrees = [c.sh_degree for c in train_calls]
    assert sh_degrees[0] == 1
    assert max(sh_degrees) == 3


def test_distillation_round_inner_psnr_and_sh_regularization() -> None:
    geom = _synthetic_geom(16, 16, pad=4)
    init_cfg = RefineConfig(init_splats=256, sh_degree=2)
    base = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    large_sh = GaussianParams(
        means=base.means,
        quats=base.quats,
        log_scales=base.log_scales,
        opacity_logits=base.opacity_logits,
        sh0=base.sh0,
        sh_n=torch.full_like(base.sh_n, 2.0),
    )
    cfg = RefineConfig(round_steps=8, sh_degree=2, max_splats=512)
    rasterizer = _DifferentiableMockRasterizer()
    req = DistillRoundRequest(
        params=large_sh,
        geom=geom,
        novel_views=[],
        config=cfg,
        round_idx=1,
    )
    updated, _ = run_distillation_round(req, rasterizer=rasterizer)
    new_energy = float(updated.sh_n.pow(2).mean())
    old_energy = float(large_sh.sh_n.pow(2).mean())
    assert new_energy < old_energy
    assert rasterizer.calls[-1].width == 16
    assert rasterizer.calls[-1].height == 16
    assert any(c.width == 24 for c in rasterizer.calls[:-1])


def test_render_novel_views_outputs_expected_shapes_and_dtypes() -> None:
    geom = _synthetic_geom(16, 16)
    init_cfg = RefineConfig(init_splats=64, sh_degree=1)
    params = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    poses = generate_orbit_poses(
        pivot_depth=2.0, angle_deg=15.0, num_views=3, round_idx=1
    )
    req = RenderViewsRequest(
        params=params,
        poses=poses,
        focal_px=20.0,
        image_hw=(16, 20),
        sh_degree=1,
    )
    mock = _DifferentiableMockRasterizer()
    renders = render_novel_views(req, rasterizer=mock)
    assert len(renders) == 3
    for idx, item in enumerate(renders):
        assert item.pose is poses[idx]
        assert item.rgb.shape == (16, 20, 3)
        assert item.rgb.dtype == np.uint8
        assert item.depth.shape == (16, 20)
        assert item.depth.dtype == np.float32
        assert item.alpha.shape == (16, 20)
        assert item.alpha.dtype == np.float32
        assert item.fixed_rgb is None


def _make_controller_state(
    n_init: int, max_splats: int
) -> tuple[
    dict[str, torch.nn.Parameter], dict[str, Optimizer], _DensityController
]:
    param_dict: dict[str, torch.nn.Parameter] = {
        "means": torch.nn.Parameter(torch.zeros((n_init, 3))),
        "quats": torch.nn.Parameter(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_init)
        ),
        "scales": torch.nn.Parameter(torch.full((n_init, 3), -6.0)),
        "opacities": torch.nn.Parameter(
            torch.linspace(0.5, 3.0, n_init, dtype=torch.float32)
        ),
        "sh0": torch.nn.Parameter(torch.zeros((n_init, 1, 3))),
        "sh_n": torch.nn.Parameter(
            torch.zeros((n_init, 3, 3)), requires_grad=False
        ),
    }
    optimizers: dict[str, Optimizer] = {
        name: Adam([tensor], lr=1e-2)
        for name, tensor in param_dict.items()
        if tensor.requires_grad
    }
    strategy = gsplat.DefaultStrategy(
        refine_start_iter=0,
        refine_every=1,
        grow_grad2d=0.0001,
        reset_every=100,
    )
    controller = _DensityController(
        strategy=strategy,
        state=strategy.initialize_state(scene_scale=1.0),
        max_splats=max_splats,
    )
    strategy.check_sanity(param_dict, optimizers)
    return param_dict, optimizers, controller


def _synthetic_gsplat_info(n_pts: int) -> dict[str, object]:
    means2d = torch.zeros((1, n_pts, 2), requires_grad=True)
    means2d.grad = torch.ones((1, n_pts, 2))
    return {
        "width": 16,
        "height": 16,
        "n_cameras": 1,
        "radii": torch.full((1, n_pts, 2), 2.0),
        "gaussian_ids": torch.arange(n_pts),
        "means2d": means2d,
    }


def test_density_controller_respects_max_splats_cap_and_pauses() -> None:
    param_dict, optimizers, controller = _make_controller_state(8, 10)
    controller.post_backward(
        param_dict, optimizers, step=1, info=_synthetic_gsplat_info(8)
    )
    n_after = param_dict["means"].shape[0]
    assert n_after <= 10
    assert all(p.shape[0] == n_after for p in param_dict.values())
    controller.post_backward(
        param_dict, optimizers, step=2, info=_synthetic_gsplat_info(n_after)
    )
    assert param_dict["means"].shape[0] <= 10


def test_optimize_validates_invalid_inputs() -> None:
    geom = _synthetic_geom(16, 16)
    params = initialize_gaussians(
        geom, RefineConfig(init_splats=16, sh_degree=1), torch.device("cpu")
    )
    with pytest.raises(ValueError, match="sh_degree"):
        render_novel_views(
            RenderViewsRequest(
                params=params,
                poses=[],
                focal_px=16.0,
                image_hw=(16, 16),
                sh_degree=4,
            ),
            rasterizer=_DifferentiableMockRasterizer(),
        )
    with pytest.raises(ValueError, match="image_hw"):
        render_novel_views(
            RenderViewsRequest(
                params=params,
                poses=[],
                focal_px=16.0,
                image_hw=(0, 16),
                sh_degree=1,
            ),
            rasterizer=_DifferentiableMockRasterizer(),
        )
    with pytest.raises(ValueError, match="warm_steps"):
        run_warm_fit(
            params,
            geom,
            RefineConfig(warm_steps=-1, sh_degree=1),
            rasterizer=_DifferentiableMockRasterizer(),
        )


def test_zero_steps_and_empty_gaussians_safe() -> None:
    geom = _synthetic_geom(16, 16)
    empty = GaussianParams(
        means=torch.zeros((0, 3), dtype=torch.float32),
        quats=torch.zeros((0, 4), dtype=torch.float32),
        log_scales=torch.zeros((0, 3), dtype=torch.float32),
        opacity_logits=torch.zeros((0,), dtype=torch.float32),
        sh0=torch.zeros((0, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((0, 3, 3), dtype=torch.float32),
    )
    mock = _DifferentiableMockRasterizer()
    updated_w, psnr_w = run_warm_fit(
        empty, geom, RefineConfig(warm_steps=0, sh_degree=1), rasterizer=mock
    )
    assert updated_w.means.shape == (0, 3)
    assert math.isfinite(psnr_w)
    rgb, depth, alpha = gsplat_rasterize(
        RasterizeRequest(
            params=empty,
            world_to_cam=torch.eye(4, dtype=torch.float32),
            intrinsics=torch.eye(3, dtype=torch.float32),
            width=8,
            height=8,
            sh_degree=1,
        )
    )
    assert rgb.shape == (8, 8, 3)
    assert depth.shape == (8, 8)
    assert alpha.shape == (8, 8)


def test_padded_inner_psnr_ignores_mismatched_border() -> None:
    geom = _synthetic_geom(
        16, 16, pad=4, inner_color=(80, 160, 220), border_color=(250, 10, 10)
    )
    init_cfg = RefineConfig(init_splats=256, sh_degree=1)
    params = initialize_gaussians(geom, init_cfg, torch.device("cpu"))
    cfg = RefineConfig(warm_steps=6, sh_degree=1, max_splats=512)
    mock = _DifferentiableMockRasterizer()
    updated, returned_psnr = run_warm_fit(params, geom, cfg, rasterizer=mock)
    expected_inner_psnr = _measure_source_psnr(updated, geom, mock)
    assert returned_psnr == pytest.approx(expected_inner_psnr, rel=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for gsplat smoke test"
)
def test_cuda_gsplat_warm_fit_render_and_distill_smoke() -> None:
    geom = _synthetic_geom(32, 32, pad=4)
    params = initialize_gaussians(
        geom, RefineConfig(init_splats=256, sh_degree=1), torch.device("cuda")
    )
    warm_cfg = RefineConfig(warm_steps=6, sh_degree=1, max_splats=300)
    warmed, warm_psnr = run_warm_fit(
        params, geom, warm_cfg, rasterizer=gsplat_rasterize
    )
    assert math.isfinite(warm_psnr) and warmed.means.shape[0] <= 300
    poses = generate_orbit_poses(2.0, 10.0, num_views=2, round_idx=1)
    renders = render_novel_views(
        RenderViewsRequest(warmed, poses, geom.focal_px, (32, 32), sh_degree=1),
        rasterizer=gsplat_rasterize,
    )
    fixed_views = [
        NovelRender(r.pose, r.rgb, r.depth, r.alpha, fixed_rgb=r.rgb)
        for r in renders
    ]
    dist_cfg = RefineConfig(round_steps=6, sh_degree=1, max_splats=300)
    distilled, dist_psnr = run_distillation_round(
        DistillRoundRequest(warmed, geom, fixed_views, dist_cfg, round_idx=1),
        rasterizer=gsplat_rasterize,
    )
    assert math.isfinite(dist_psnr) and distilled.means.shape[0] <= 300
