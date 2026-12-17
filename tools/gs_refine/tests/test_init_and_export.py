"""Unit tests for Stage 2 metric Gaussian warm-start and Stage 5 PLY export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from plyfile import PlyData
from scipy.spatial.transform import Rotation

import gs_refine.geom as geom_mod
from gs_refine.config import (
    GaussianParams,
    GeometryData,
    PreparedImage,
    RefineConfig,
)
from gs_refine.export import save_full_sh_ply
from gs_refine.geom import (
    LamaOutpainter,
    MogeGeometryModel,
    prepare_scene_geometry,
)
from gs_refine.init import (
    PointLiftInput,
    build_gaussians_from_points,
    initialize_gaussians,
    normals_to_quaternions,
    rgb_to_sh0,
)


def _synthetic_geom(
    height: int = 64,
    width: int = 64,
    focal_px: float = 80.0,
    z: float = 2.0,
) -> GeometryData:
    u = (np.arange(width, dtype=np.float32) + 0.5 - width * 0.5) / focal_px
    v = (np.arange(height, dtype=np.float32) + 0.5 - height * 0.5) / focal_px
    gx, gy = np.meshgrid(u, v)
    z_map = np.full((height, width), z, dtype=np.float32)
    pts = np.stack([gx * z_map, gy * z_map, z_map], axis=-1).astype(np.float32)
    nrm = np.broadcast_to(
        np.array([0.0, 0.0, -1.0], dtype=np.float32), (height, width, 3)
    ).copy()
    rgb = np.full((height, width, 3), 128, dtype=np.uint8)
    rgb[: height // 2, :, 0] = 220
    valid = np.ones((height, width), dtype=bool)
    return GeometryData(
        rgb=rgb,
        points_3d=pts,
        normals=nrm,
        valid_mask=valid,
        source_mask=valid.copy(),
        focal_px=focal_px,
        pad=0,
    )


def _make_corrupt_and_valid_params() -> GaussianParams:
    # 0: valid (unnormalized quat, clamped opacity, channel-major SH)
    # 1: NaN mean, 2: opacity < 1/255, 3: extreme log_scale, 4: zero quat
    means = torch.tensor([[0.0, 0.0, 1.0]] * 5, dtype=torch.float32)
    means[0] = torch.tensor([1.0, -2.0, 3.0])
    means[1, 0] = float("nan")
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 5, dtype=torch.float32)
    quats[0, 0] = 2.0
    quats[4, 0] = 0.0
    log_scales = torch.tensor([[-3.0, -3.0, -5.0]] * 5, dtype=torch.float32)
    log_scales[3, 0] = -15.0
    opacity_logits = torch.tensor(
        [20.0, 0.0, -6.0, 0.0, 0.0], dtype=torch.float32
    )
    sh0 = torch.zeros((5, 1, 3), dtype=torch.float32)
    sh_n = torch.zeros((5, 15, 3), dtype=torch.float32)
    k_vals = torch.arange(15, dtype=torch.float32)[:, None]
    c_vals = torch.arange(3, dtype=torch.float32)[None, :] * 100.0
    sh_n[0] = k_vals + c_vals
    return GaussianParams(
        means=means,
        quats=quats,
        log_scales=log_scales,
        opacity_logits=opacity_logits,
        sh0=sh0,
        sh_n=sh_n,
    )


def test_rgb_to_sh0_roundtrip() -> None:
    srgb = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    sh0 = rgb_to_sh0(srgb)
    c0 = math.sqrt(1.0 / (4.0 * math.pi))
    assert float(sh0[1]) == pytest.approx(0.0, abs=1e-6)
    reconstructed = 0.5 + c0 * sh0
    assert torch.allclose(reconstructed, srgb, atol=1e-6)


def test_normals_to_quaternions_orients_and_handles_degenerate() -> None:
    normals = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.6, 0.0, -0.8],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    view_dirs = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.1, 0.2, 0.97],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    quats = normals_to_quaternions(normals, view_dirs)
    assert quats.shape == (4, 4)
    assert quats.dtype == np.float32
    assert np.allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-5)
    mats = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
    assert np.allclose(np.linalg.det(mats), 1.0, atol=1e-5)
    z_axes: NDArray[np.float32] = mats[:, :, 2].astype(np.float32)
    dots = np.sum(z_axes * view_dirs, axis=-1)
    assert np.all(dots < 0.0)


def test_initialize_gaussians_respects_init_splats_and_sh_dims() -> None:
    geom = _synthetic_geom(64, 64)
    cfg = RefineConfig(init_splats=500, sh_degree=3)
    params = initialize_gaussians(geom, cfg, torch.device("cpu"))
    assert params.means.shape == (500, 3)
    assert params.quats.shape == (500, 4)
    assert params.log_scales.shape == (500, 3)
    assert params.opacity_logits.shape == (500,)
    assert params.sh0.shape == (500, 1, 3)
    assert params.sh_n.shape == (500, 15, 3)
    assert torch.allclose(params.sh_n, torch.zeros_like(params.sh_n))
    norms = torch.linalg.norm(params.quats, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    expected_logit = math.log(0.9 / 0.1)
    assert torch.allclose(
        params.opacity_logits,
        torch.full((500,), expected_logit),
        atol=1e-5,
    )


def test_initialize_gaussians_subsample_scale_and_degrees() -> None:
    geom = _synthetic_geom(32, 32)
    full = initialize_gaussians(
        geom, RefineConfig(init_splats=2000, sh_degree=0), torch.device("cpu")
    )
    sub = initialize_gaussians(
        geom, RefineConfig(init_splats=256, sh_degree=2), torch.device("cpu")
    )
    assert full.sh_n.shape == (1024, 0, 3)
    assert sub.sh_n.shape == (256, 8, 3)
    ratio = float(torch.exp(sub.log_scales[:, 1]).mean()) / float(
        torch.exp(full.log_scales[:, 1]).mean()
    )
    assert ratio == pytest.approx(math.sqrt(1024 / 256), rel=1e-2)


def test_build_gaussians_grazing_stretch_capped_and_empty() -> None:
    pts = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, -1.0], [0.999, 0.0, -0.04]], dtype=np.float32)
    rgb = np.full((2, 3), 200, dtype=np.uint8)
    params = build_gaussians_from_points(
        PointLiftInput(pts, nrm, rgb, focal_px=100.0, sh_degree=1),
        torch.device("cpu"),
    )
    scales = torch.exp(params.log_scales)
    assert float(scales[0, 0] / scales[0, 1]) == pytest.approx(1.0, rel=1e-4)
    assert float(scales[1, 0] / scales[1, 1]) == pytest.approx(4.0, rel=1e-4)
    assert float(scales[0, 2] / scales[0, 1]) == pytest.approx(0.15, rel=1e-4)

    empty = build_gaussians_from_points(
        PointLiftInput(
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            focal_px=100.0,
            sh_degree=1,
        ),
        torch.device("cpu"),
    )
    assert empty.means.shape == (0, 3)
    assert empty.sh_n.shape == (0, 3, 3)


def test_save_full_sh_ply_channel_major_and_filters_corrupt(
    tmp_path: Path,
) -> None:
    params = _make_corrupt_and_valid_params()
    out = tmp_path / "scene.ply"
    kept = save_full_sh_ply(params, out, sh_degree=3)
    assert kept == 1
    ply_data = PlyData.read(out)
    assert not ply_data.text
    vertex = ply_data["vertex"]
    names = [p.name for p in vertex.properties]
    assert "f_rest_0" in names and "f_rest_44" in names
    assert "f_rest_45" not in names
    assert float(vertex["f_rest_0"][0]) == pytest.approx(0.0)
    assert float(vertex["f_rest_14"][0]) == pytest.approx(14.0)
    assert float(vertex["f_rest_15"][0]) == pytest.approx(100.0)
    assert float(vertex["f_rest_29"][0]) == pytest.approx(114.0)
    assert float(vertex["f_rest_30"][0]) == pytest.approx(200.0)
    assert float(vertex["f_rest_44"][0]) == pytest.approx(214.0)
    assert float(vertex["opacity"][0]) == pytest.approx(12.0)
    assert float(vertex["rot_0"][0]) == pytest.approx(1.0)


def test_save_full_sh_ply_degree_zero_and_all_filtered(
    tmp_path: Path,
) -> None:
    geom = _synthetic_geom(16, 16)
    params_deg0 = initialize_gaussians(
        geom, RefineConfig(init_splats=64, sh_degree=0), torch.device("cpu")
    )
    dc_path = tmp_path / "dc.ply"
    kept = save_full_sh_ply(params_deg0, dc_path, sh_degree=0)
    assert kept == 64
    names = [p.name for p in PlyData.read(dc_path)["vertex"].properties]
    assert not any(n.startswith("f_rest_") for n in names)

    all_bad = GaussianParams(
        means=torch.tensor([[float("nan"), 0.0, 1.0]], dtype=torch.float32),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        log_scales=torch.tensor([[-3.0, -3.0, -3.0]], dtype=torch.float32),
        opacity_logits=torch.tensor([0.0], dtype=torch.float32),
        sh0=torch.zeros((1, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((1, 0, 3), dtype=torch.float32),
    )
    empty_path = tmp_path / "empty.ply"
    assert save_full_sh_ply(all_bad, empty_path, sh_degree=0) == 0
    assert len(PlyData.read(empty_path)["vertex"]) == 0


def test_invalid_sh_degree_raises(tmp_path: Path) -> None:
    geom = _synthetic_geom(8, 8)
    with pytest.raises(ValueError, match="sh_degree"):
        initialize_gaussians(
            geom, RefineConfig(sh_degree=4), torch.device("cpu")
        )
    params = initialize_gaussians(
        geom, RefineConfig(sh_degree=0), torch.device("cpu")
    )
    with pytest.raises(ValueError, match="sh_degree"):
        save_full_sh_ply(params, tmp_path / "bad.ply", sh_degree=4)


def _extra_layer_geom(extra_count: int = 3) -> GeometryData:
    geom = _synthetic_geom(16, 16, z=1.5)
    extra_pts = np.zeros((extra_count, 3), dtype=np.float32)
    extra_pts[:, 2] = 3.0
    extra_pts[-1, 2] = float("nan")
    extra_nrm = np.broadcast_to(
        np.array([0.0, 0.0, -1.0], dtype=np.float32), (extra_count, 3)
    ).copy()
    extra_rgb = np.broadcast_to(
        np.array([25, 180, 90], dtype=np.uint8), (extra_count, 3)
    ).copy()
    return GeometryData(
        rgb=geom.rgb,
        points_3d=geom.points_3d,
        normals=geom.normals,
        valid_mask=geom.valid_mask,
        source_mask=geom.source_mask,
        focal_px=geom.focal_px,
        pad=geom.pad,
        extra_points=extra_pts,
        extra_normals=extra_nrm,
        extra_rgb=extra_rgb,
    )


def test_initialize_gaussians_includes_extra_layer_and_subsamples() -> None:
    layered_geom = _extra_layer_geom(extra_count=65)
    params = initialize_gaussians(
        layered_geom,
        RefineConfig(init_splats=500, sh_degree=0),
        torch.device("cpu"),
    )
    assert params.means.shape == (256 + 64, 3)
    deep_mask = params.means[:, 2] > 2.5
    assert int(deep_mask.sum()) == 64
    c0 = math.sqrt(1.0 / (4.0 * math.pi))
    deep_srgb = torch.round(
        (0.5 + c0 * params.sh0[deep_mask, 0, :]) * 255.0
    ).to(torch.int64)
    expected = torch.tensor([[25, 180, 90]], dtype=torch.int64).expand(64, 3)
    assert torch.equal(deep_srgb, expected)

    sub = initialize_gaussians(
        layered_geom,
        RefineConfig(init_splats=128, sh_degree=0, seed=7),
        torch.device("cpu"),
    )
    assert sub.means.shape == (128, 3)
    assert int((sub.means[:, 2] > 2.5).sum()) > 0
    assert int((sub.means[:, 2] < 2.0).sum()) > 0


def test_initialize_gaussians_rejects_mismatched_extra_layer() -> None:
    geom = _synthetic_geom(8, 8)
    bad_extra = GeometryData(
        rgb=geom.rgb,
        points_3d=geom.points_3d,
        normals=geom.normals,
        valid_mask=geom.valid_mask,
        source_mask=geom.source_mask,
        focal_px=geom.focal_px,
        pad=geom.pad,
        extra_points=np.zeros((4, 3), dtype=np.float32),
        extra_normals=np.zeros((2, 3), dtype=np.float32),
        extra_rgb=np.zeros((4, 3), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="inconsistent"):
        initialize_gaussians(bad_extra, RefineConfig(), torch.device("cpu"))


class _StubMatting:
    def predict(
        self, rgb: NDArray[np.uint8], device: torch.device
    ) -> NDArray[np.uint8]:
        del device
        h, w = rgb.shape[:2]
        matte = np.zeros((h, w), dtype=np.uint8)
        matte[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        return matte

    def unload(self) -> None:
        pass


class _StubLayeredMoge(MogeGeometryModel):
    def __init__(self) -> None:
        super().__init__()
        self._call = 0

    def predict(
        self, rgb: NDArray[np.uint8], focal_px: float, device: torch.device
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        del device
        self._call += 1
        h, w = rgb.shape[:2]
        base = _synthetic_geom(h, w, focal_px=focal_px, z=3.5)
        pts = base.points_3d.copy()
        if self._call == 2:
            pts[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 2] = 1.2
        return pts, base.normals

    def unload(self) -> None:
        pass


class _StubLayeredLama(LamaOutpainter):
    def inpaint(
        self,
        rgb: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        del device
        out = rgb.copy()
        out[mask > 0] = np.array([25, 180, 90], dtype=np.uint8)
        return out

    def unload(self) -> None:
        pass


def test_layered_stage1_to_stage2_preserves_occluded_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"stub")
    monkeypatch.setattr(geom_mod, "SubjectMattingModel", _StubMatting)
    rgb = np.full((32, 32, 3), 210, dtype=np.uint8)
    prepared = PreparedImage(rgb=rgb, focal_px=40.0, orig_hw=(32, 32))
    cfg = RefineConfig(
        border_outpaint=False,
        layered=True,
        lama_checkpoint=ckpt,
        init_splats=10_000,
        sh_degree=0,
    )
    geom = prepare_scene_geometry(
        prepared,
        cfg,
        torch.device("cpu"),
        moge=_StubLayeredMoge(),
        lama=_StubLayeredLama(ckpt),
    )
    params = initialize_gaussians(geom, cfg, torch.device("cpu"))
    assert params.means.shape[0] == (32 * 32) + (16 * 16)
    c0 = math.sqrt(1.0 / (4.0 * math.pi))
    srgb = torch.round((0.5 + c0 * params.sh0[:, 0, :]) * 255.0).to(torch.int64)
    behind_bg = (params.means[:, 2] > 3.0) & (srgb[:, 1] == 180)
    assert int(behind_bg.sum()) >= 16 * 16
