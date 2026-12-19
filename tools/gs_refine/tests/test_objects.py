"""Unit tests for multi-object bundle integration in gs_refine."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from gs_refine.cli import parse_args
from gs_refine.config import (
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    PreparedImage,
    RefineConfig,
)
from gs_refine.geom import prepare_objects_bg_geometry
from gs_refine.init import concatenate_gaussians, initialize_gaussians
from gs_refine.objects import (
    BUNDLE_SCHEMA_VERSION,
    _build_extractor_env,
    linear_to_srgb,
    load_objects_gaussians,
    load_objects_masks,
)
from gs_refine.optimize import (
    DistillRoundRequest,
    RasterizeRequest,
    run_distillation_round,
    run_warm_fit,
)


def _write_mock_bundle(bundle_dir: Path, size: int = 32) -> None:
    (bundle_dir / "masks").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "objects").mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    Image.fromarray(mask, mode="L").save(
        bundle_dir / "masks" / "obj_00_car.png"
    )
    n_pts = 10
    payload = {
        "means": torch.tensor([[0.0, 0.0, 5.0]] * n_pts, dtype=torch.float32),
        "quats_wxyz": torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * n_pts, dtype=torch.float32
        ),
        "scales": torch.full((n_pts, 3), 0.1, dtype=torch.float32),
        "opacities": torch.full((n_pts,), 0.9, dtype=torch.float32),
        "colors_linear": torch.full((n_pts, 3), 0.21404, dtype=torch.float32),
        "front_mask": torch.tensor([True] * 4 + [False] * 6, dtype=torch.bool),
    }
    torch.save(payload, bundle_dir / "objects" / "obj_00_car.pt")
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "image_hw": [size, size],
        "focal_px": float(size),
        "moge_version": 3,
        "objects": [
            {
                "id": "obj_00_car",
                "label": "car",
                "score": 0.92,
                "mask_file": "masks/obj_00_car.png",
                "splat_file": "objects/obj_00_car.pt",
                "median_depth_m": 5.0,
                "bbox_xyxy": [8, 8, 24, 24],
                "splat_count": n_pts,
                "front_splat_count": 4,
                "occluder_ids": [],
            }
        ],
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_linear_to_srgb_mid_gray() -> None:
    """Verify linear 0.21404 maps to ~0.5 sRGB."""
    val = linear_to_srgb(torch.tensor([0.0, 0.21404114, 1.0]))
    assert torch.allclose(val, torch.tensor([0.0, 0.5, 1.0]), atol=1e-3)


def test_load_objects_masks_and_depth_reanchoring(tmp_path: Path) -> None:
    """Verify mask union, linear->sRGB->sh0 conversion, and depth scaling."""
    _write_mock_bundle(tmp_path, size=32)
    union = load_objects_masks(tmp_path, (16, 16))
    assert union.shape == (16, 16)
    assert int(np.count_nonzero(union >= 128)) == 64

    moge2_depth = np.full((16, 16), 10.0, dtype=np.float32)
    cfg = RefineConfig(sh_degree=3)
    loaded = load_objects_gaussians(
        tmp_path, moge2_depth, (16, 16), cfg, torch.device("cpu")
    )
    assert loaded.object_count == 1
    assert loaded.front_params.means.shape == (4, 3)
    assert loaded.back_params.means.shape == (6, 3)
    assert torch.allclose(
        loaded.front_params.means[:, 2], torch.full((4,), 10.0), atol=1e-4
    )
    # linear 0.21404 -> sRGB ~0.5 -> sh0 ~0.0
    assert torch.allclose(
        loaded.front_params.sh0, torch.zeros((4, 1, 3)), atol=1e-2
    )
    expected_log_scale = float(np.log(0.2))
    assert torch.allclose(
        loaded.back_params.log_scales,
        torch.full((6, 3), expected_log_scale),
        atol=1e-4,
    )


def test_prepare_scene_geometry_external_object_mask(tmp_path: Path) -> None:
    """Verify external mask builds car-free bg_init_rgb & preserves src rgb."""
    fake_ckpt = tmp_path / "big-lama.pt"
    fake_ckpt.write_bytes(b"ok")
    rgb = np.full((32, 32, 3), 200, dtype=np.uint8)
    ext_mask = np.zeros((32, 32), dtype=np.uint8)
    ext_mask[8:24, 8:24] = 255
    prepared = PreparedImage(rgb=rgb, focal_px=32.0, orig_hw=(32, 32))
    cfg = RefineConfig(
        border_outpaint=False, lama_checkpoint=fake_ckpt, sh_degree=0
    )

    class _FakeLama:
        def inpaint(
            self,
            img: NDArray[np.uint8],
            mask: NDArray[np.uint8],
            device: torch.device,
        ) -> NDArray[np.uint8]:
            del device
            out = img.copy()
            out[mask > 0] = 40
            return out

        def unload(self) -> None:
            return None

    class _FakeMoge:
        def predict(
            self, img: NDArray[np.uint8], focal_px: float, device: torch.device
        ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            del focal_px, device
            h, w = img.shape[:2]
            pts = np.zeros((h, w, 3), dtype=np.float32)
            pts[..., 2] = 6.0
            nrm = np.zeros((h, w, 3), dtype=np.float32)
            nrm[..., 2] = -1.0
            return pts, nrm

        def unload(self) -> None:
            return None

    geom = prepare_objects_bg_geometry(
        prepared,
        cfg,
        torch.device("cpu"),
        ext_mask,
        models=(_FakeMoge(), _FakeLama()),  # type: ignore[arg-type]
    )
    assert geom.object_union_mask is not None
    assert geom.bg_init_rgb is not None
    assert geom.object_depth_ref is not None
    assert int(geom.rgb[16, 16, 0]) == 200
    assert int(geom.bg_init_rgb[16, 16, 0]) == 40
    assert bool(geom.object_union_mask[16, 16]) is True

    bg_params = initialize_gaussians(geom, cfg, torch.device("cpu"))
    assert bg_params.means.shape[0] == 32 * 32
    assert float(bg_params.sh0.min().item()) < -1.0
    assert float(bg_params.sh0.mean().item()) < float(
        bg_params.sh0.max().item()
    )


def test_distillation_protects_back_geometry_gradients() -> None:
    """Verify protected_mask damps geom grads while updating SH freely."""
    device = torch.device("cpu")
    params = GaussianParams(
        means=torch.tensor(
            [[0.0, 0.0, 5.0], [0.0, 0.0, 6.0]], dtype=torch.float32
        ),
        quats=torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        ),
        log_scales=torch.full((2, 3), -2.0, dtype=torch.float32),
        opacity_logits=torch.zeros((2,), dtype=torch.float32),
        sh0=torch.zeros((2, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((2, 15, 3), dtype=torch.float32),
    )
    concat = concatenate_gaussians(params, params)
    assert concat.means.shape == (4, 3)

    pts = np.zeros((16, 16, 3), dtype=np.float32)
    pts[..., 2] = 5.0
    nrm = np.zeros((16, 16, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    geom = GeometryData(
        rgb=np.full((16, 16, 3), 255, dtype=np.uint8),
        points_3d=pts,
        normals=nrm,
        valid_mask=np.ones((16, 16), dtype=bool),
        source_mask=np.ones((16, 16), dtype=bool),
        focal_px=16.0,
        pad=0,
        object_union_mask=np.ones((16, 16), dtype=bool),
    )
    cfg = RefineConfig(sh_degree=3, warm_steps=1, round_steps=2)

    def _toy_raster(
        request: RasterizeRequest,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = request.params
        val = (p.means.sum() + p.sh0.sum() + p.sh_n.sum()) * 0.01
        rgb_hw3 = val.expand(request.height, request.width, 3)
        depth_hw = torch.full(
            (request.height, request.width),
            5.0,
            device=device,
            dtype=torch.float32,
        )
        alpha_hw = torch.ones(
            (request.height, request.width),
            device=device,
            dtype=torch.float32,
        )
        return rgb_hw3, depth_hw, alpha_hw

    warmed, _ = run_warm_fit(params, geom, cfg, rasterizer=_toy_raster)
    assert torch.isfinite(warmed.means).all()

    pose = CameraPose(np.eye(4, dtype=np.float32), 0.0, "v0")
    novel = NovelRender(
        pose=pose,
        rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        depth=np.full((16, 16), 5.0, dtype=np.float32),
        alpha=np.ones((16, 16), dtype=np.float32),
        fixed_rgb=np.full((16, 16, 3), 255, dtype=np.uint8),
    )
    prot = torch.tensor([False, True], dtype=torch.bool)
    distilled, _ = run_distillation_round(
        DistillRoundRequest(
            params=params,
            geom=geom,
            novel_views=[novel],
            config=cfg,
            round_idx=1,
            protected_mask=prot,
        ),
        rasterizer=_toy_raster,
    )
    assert distilled.means.shape == (2, 3)
    d_unprot = float((distilled.means[0] - params.means[0]).abs().sum().item())
    d_prot = float((distilled.means[1] - params.means[1]).abs().sum().item())
    assert d_prot <= d_unprot + 1e-6
    assert torch.any(distilled.sh_n.abs() > 0.0)


def test_cli_auto_objects_and_splat_budget() -> None:
    """Verify auto-raised max_splats=1_000_000 when objects are enabled."""
    _, _, cfg_plain = parse_args(["photo.jpg"])
    assert cfg_plain.max_splats == 600_000
    assert cfg_plain.auto_objects is False

    _, _, cfg_auto = parse_args(["photo.jpg", "--auto-objects"])
    assert cfg_auto.max_splats == 1_000_000
    assert cfg_auto.auto_objects is True
    assert cfg_auto.object_classes == "car,bus,truck,motorcycle,bicycle"

    _, _, cfg_dir = parse_args(
        ["photo.jpg", "--objects-dir", "bundle", "--max-splats", "750000"]
    )
    assert cfg_dir.max_splats == 750_000
    assert cfg_dir.objects_dir == Path("bundle")

    with patch.dict("os.environ", {"VIRTUAL_ENV": "/some/venv"}):
        child_env = _build_extractor_env()
    assert "VIRTUAL_ENV" not in child_env

    _, _, cfg_tiled_auto = parse_args(
        ["photo.jpg", "--tiled", "--auto-objects"]
    )
    assert cfg_tiled_auto.max_splats == 2_000_000
    from gs_refine.objects import run_auto_objects_extractor

    with patch("gs_refine.objects.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        run_auto_objects_extractor(
            Path("photo.jpg"), Path("bundle"), cfg_tiled_auto
        )
    cmd = mock_run.call_args.args[0]
    assert "--tiled" in cmd
    assert "--tile-size" in cmd
    assert "--tile-overlap" in cmd
    assert "--max-edge" in cmd
    assert "--moge-version" in cmd
