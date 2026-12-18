"""Unit tests for pure-PyTorch MoGe-3 sparse 3D refiner and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.layered import foreground, moge3
from splat_studio.layered.foreground import (
    MOGE3_MODEL_ID,
    MOGE_MODEL_ID,
    ForegroundGeometryModel,
    resolve_moge_refine_steps,
    resolve_moge_version,
)
from splat_studio.layered.moge3 import (
    MoGe3InferOptions,
    MoGe3Model,
    NearestUp,
    PoolDown,
    Sparse3DUNet,
    SparseUNetConfig,
    SubmanifoldConv3d,
    build_neighbor_cache,
)


def _coords_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """Return ``(M, 4)`` int32 ``(b, i, j, z)`` coordinates for active mask."""
    return torch.nonzero(mask, as_tuple=False).to(torch.int32)


def test_submanifold_conv3d_matches_dense_conv3d_and_boundary_safety() -> None:
    """Verify sparse 3x3x3 submanifold conv matches dense F.conv3d."""
    torch.manual_seed(0)
    shape = torch.Size([1, 4, 4, 4, 3])
    mask = torch.zeros((1, 4, 4, 4), dtype=torch.bool)
    for b_idx, i_idx, j_idx, z_idx in [
        (0, 0, 0, 0),
        (0, 0, 0, 3),
        (0, 0, 3, 0),
        (0, 0, 3, 3),
        (0, 3, 3, 3),
        (0, 1, 1, 1),
        (0, 1, 2, 1),
        (0, 2, 2, 2),
    ]:
        mask[b_idx, i_idx, j_idx, z_idx] = True

    coords = _coords_from_mask(mask)
    m_count = coords.shape[0]
    dense = torch.zeros((1, 3, 4, 4, 4), dtype=torch.float32)
    feats = torch.randn((m_count, 3), dtype=torch.float32)
    for idx in range(m_count):
        b, i, j, z = [int(v) for v in coords[idx]]
        dense[b, :, i, j, z] = feats[idx]

    conv = SubmanifoldConv3d(3, 5)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()

    cache = build_neighbor_cache(coords, shape)
    assert cache.num_voxels == m_count
    assert torch.equal(cache.neighbors[:, 13], torch.arange(m_count))
    # (0, 0, 0, 0) must have sentinel m_count for negative offsets (e.g. tap 0)
    assert int(cache.neighbors[0, 0].item()) == m_count
    # (0, 0, 0, 3) has neighbor (0, 0, 0, 2) absent -> sentinel, no wrap to (0, 0, 1, 0)
    assert int(cache.neighbors[1, 14].item()) == m_count

    out_sparse, out_cache = conv(feats, coords, shape, cache)
    assert out_cache is cache
    dense_w = conv.weight.permute(0, 4, 1, 2, 3).contiguous()
    dense_out = F.conv3d(dense, dense_w, bias=conv.bias, padding=1)
    expected = torch.stack(
        [dense_out[int(b), :, int(i), int(j), int(z)] for b, i, j, z in coords],
        dim=0,
    )
    assert torch.allclose(out_sparse, expected, atol=1e-5)


def test_pool_down_and_nearest_up_match_dense() -> None:
    """Verify 2x2x2 mean pooling and cached-index nearest upsampling."""
    torch.manual_seed(1)
    shape = torch.Size([1, 4, 4, 4, 2])
    mask = torch.zeros((1, 4, 4, 4), dtype=torch.bool)
    mask[0, 0:2, 0:2, 0:2] = True
    mask[0, 2, 3, 2] = True
    coords = _coords_from_mask(mask)
    feats = torch.randn((coords.shape[0], 2), dtype=torch.float32)

    pool = PoolDown(2, 4, factor=2)
    up = NearestUp(4, 2, factor=2)
    with torch.no_grad():
        pool.linear.weight.normal_()
        pool.linear.bias.normal_()
        up.linear.weight.normal_()
        up.linear.bias.normal_()

    down_feats, down_coords, down_shape, pool_cache = pool(feats, coords, shape)
    assert down_coords.shape == (2, 4)
    assert down_shape == torch.Size([1, 2, 2, 2, 4])

    group0_mean = feats[:8].mean(dim=0, keepdim=True)
    group1_mean = feats[8:9].mean(dim=0, keepdim=True)
    expected_down = pool.linear(torch.cat([group0_mean, group1_mean], dim=0))
    assert torch.allclose(down_feats, expected_down, atol=1e-5)

    up_feats, up_coords, up_shape = up(down_feats, coords, shape, pool_cache)
    assert torch.equal(up_coords, coords)
    assert up_shape == torch.Size([1, 4, 4, 4, 2])
    expected_up = up.linear(down_feats)[pool_cache.inverse]
    assert torch.allclose(up_feats, expected_up, atol=1e-5)


def test_sparse_unet_strict_state_dict_and_zero_init() -> None:
    """Verify Sparse3DUNet upstream key names, strict loading, and zero init."""
    cfg = SparseUNetConfig(
        in_channels=3,
        out_channels=1,
        encoder_channels=8,
        model_channels=[4, 8],
        encoder_blocks_per_level=1,
        decoder_blocks_per_level=1,
        bottleneck_blocks=1,
        downsample_factors=[2],
        encoder_downsample=2,
    )
    net = Sparse3DUNet(cfg)
    net.init_weights()

    keys = set(net.state_dict().keys())
    expected_keys = {
        "input_proj.weight",
        "down_stages.0.0.conv1.weight",
        "downsample_blocks.0.linear.weight",
        "encoder_fuse.weight",
        "fuse_proj.0.weight",
        "fuse_proj.2.weight",
        "bottleneck_stage.0.norm1.weight",
        "upsample_blocks.0.linear.weight",
        "up_stages.0.0.conv2.bias",
        "out_proj.weight",
    }
    assert expected_keys.issubset(keys)

    reloaded = Sparse3DUNet(cfg)
    reloaded.load_state_dict(net.state_dict(), strict=True)

    mask = torch.ones((1, 4, 4, 1), dtype=torch.bool)
    coords = _coords_from_mask(mask)
    feats = torch.randn((coords.shape[0], 3), dtype=torch.float32)
    encoder_feat = torch.randn((1, 8, 2, 2), dtype=torch.float32)
    out = reloaded(feats, coords, torch.Size([1, 4, 4, 1, 3]), encoder_feat)
    assert out.shape == (16, 1)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


class _StubConvStack(nn.Module):
    """Minimal ConvStack-like stub returning a list of feature tensors."""

    def __init__(self, out_ch: int, scale_h: int = 2) -> None:
        super().__init__()
        self.out_ch = out_ch
        self.scale_h = scale_h
        self.proj = nn.Conv2d(8, out_ch, kernel_size=1)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        base = features[0][:, :8]
        up = F.interpolate(
            base,
            scale_factor=self.scale_h,
            mode="bilinear",
            align_corners=False,
        )
        return [self.proj(up)]


class _StubBaseMoGe(nn.Module):
    """Minimal base model matching attributes accessed by ``MoGe3Model``."""

    def __init__(self, **_kwargs: Any) -> None:
        super().__init__()
        self.num_tokens_range = [16, 32]
        self.remap_output = "exp"
        self.dummy = nn.Parameter(torch.zeros(1))
        self.neck = nn.Identity()
        self.points_head = _StubConvStack(3)
        self.normal_head = _StubConvStack(3)
        self.mask_head = _StubConvStack(1)
        self.scale_head = nn.Linear(8, 1)

    def encoder(
        self,
        image: torch.Tensor,
        base_h: int,
        base_w: int,
        return_class_token: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(image.shape[0])
        feat = torch.ones(
            (bsz, 6, base_h, base_w), device=image.device, dtype=image.dtype
        )
        cls_tok = torch.ones((bsz, 8), device=image.device, dtype=image.dtype)
        return feat, cls_tok

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        xy, z = torch.split(points, [2, 1], dim=-1)
        z_exp = torch.exp(z)
        return torch.cat([xy * z_exp, z_exp], dim=-1)


def _tiny_refiner() -> Sparse3DUNet:
    cfg = SparseUNetConfig(
        in_channels=3,
        out_channels=1,
        encoder_channels=8,
        model_channels=[4, 8],
        encoder_blocks_per_level=1,
        decoder_blocks_per_level=1,
        bottleneck_blocks=1,
        downsample_factors=[2],
        encoder_downsample=2,
    )
    net = Sparse3DUNet(cfg)
    net.init_weights()
    return net


def test_voxelize_forces_fp32_and_handles_negative_logz() -> None:
    """Verify voxelize bins negative logz in FP32 with non-negative coords."""
    model = MoGe3Model(_StubBaseMoGe(), _tiny_refiner())
    coord = torch.zeros((1, 4, 4, 3), dtype=torch.float16)
    coord[0, 0, 0, 2] = -3.2
    coord[0, 0, 1, 2] = -3.2 + (1.0 / 256.0)
    coord[0, 1, 0, 2] = 4.5

    feats, coords, shape, logz = model.voxelize(coord)
    assert feats.dtype == torch.float32
    assert logz.dtype == torch.float32
    assert coords.dtype == torch.int32
    assert int(coords[:, 3].min().item()) == 0
    assert int(coords[0, 3].item()) != int(coords[1, 3].item())
    assert shape[:4] == torch.Size(
        [1, 4, 4, int(coords[:, 3].max().item()) + 1]
    )


def test_moge3_forward_zero_steps_skips_refiner_and_multistep_updates_logz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify refine_steps=0 bypasses refiner and >0 accumulates updates."""
    base = _StubBaseMoGe()
    with torch.no_grad():
        assert base.points_head.proj.bias is not None
        assert base.normal_head.proj.bias is not None
        assert base.mask_head.proj.bias is not None
        base.points_head.proj.bias.copy_(torch.tensor([0.0, 0.0, 0.2]))
        base.normal_head.proj.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        base.mask_head.proj.bias.fill_(3.0)
    refiner = _tiny_refiner()
    with torch.no_grad():
        assert refiner.out_proj.bias is not None
        refiner.out_proj.bias.fill_(0.1)

    calls = 0
    orig_forward = refiner.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(refiner, "forward", _spy_forward)
    model = MoGe3Model(base, refiner).eval()
    img = torch.zeros((1, 3, 64, 64), dtype=torch.float32)

    out0 = model.forward(img, num_tokens=16, refine_steps=0)
    assert calls == 0
    out2 = model.forward(img, num_tokens=16, refine_steps=2)
    assert calls == 2
    assert torch.all(out2["points"][..., 2] > out0["points"][..., 2])

    inferred = model.infer(
        img.squeeze(0),
        MoGe3InferOptions(
            num_tokens=16, fov_x=60.0, apply_mask=False, refine_steps=0
        ),
    )
    assert inferred["points"].shape == (64, 64, 3)
    assert inferred["normal"].shape == (64, 64, 3)
    assert torch.isfinite(inferred["points"]).all()
    assert torch.isfinite(inferred["normal"]).all()


def test_moge3_from_pretrained_loads_local_checkpoint_strictly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify from_pretrained splits base and refiner weights strictly."""
    base = _StubBaseMoGe()
    refiner = _tiny_refiner()
    with torch.no_grad():
        refiner.out_proj.bias.fill_(0.42)
    state: dict[str, torch.Tensor] = dict(base.state_dict())
    for key, val in refiner.state_dict().items():
        state[f"refiner.{key}"] = val

    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_config": {
                "encoder": {},
                "neck": {},
                "refiner": {
                    "in_channels": 3,
                    "out_channels": 1,
                    "encoder_channels": 8,
                    "model_channels": [4, 8],
                    "encoder_blocks_per_level": 1,
                    "decoder_blocks_per_level": 1,
                    "bottleneck_blocks": 1,
                    "downsample_factors": [2],
                    "encoder_downsample": 2,
                },
                "refiner_depth_resolution": 128.0,
            },
            "model": state,
        },
        ckpt_path,
    )
    monkeypatch.setattr(moge3, "MoGeModelV2", _StubBaseMoGe)
    loaded = MoGe3Model.from_pretrained(ckpt_path)
    assert not loaded.training
    assert loaded.refiner is not None
    assert torch.isclose(loaded.refiner.out_proj.bias[0], torch.tensor(0.42))
    assert loaded.refiner_depth_resolution == 128.0


def test_resolve_moge_env_vars_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SPLAT_MOGE_VERSION and SPLAT_MOGE_REFINE_STEPS parsing."""
    monkeypatch.delenv("SPLAT_MOGE_VERSION", raising=False)
    monkeypatch.delenv("SPLAT_MOGE_REFINE_STEPS", raising=False)
    assert resolve_moge_version() == 3
    assert resolve_moge_refine_steps() == 3

    monkeypatch.setenv("SPLAT_MOGE_VERSION", "2")
    monkeypatch.setenv("SPLAT_MOGE_REFINE_STEPS", "0")
    assert resolve_moge_version() == 2
    assert resolve_moge_refine_steps() == 0

    monkeypatch.setenv("SPLAT_MOGE_REFINE_STEPS", "3")
    assert resolve_moge_refine_steps() == 3

    for bad_ver in ("4", "abc", ""):
        monkeypatch.setenv("SPLAT_MOGE_VERSION", bad_ver)
        with pytest.raises(ValueError):
            resolve_moge_version()

    monkeypatch.setenv("SPLAT_MOGE_VERSION", "3")
    for bad_steps in ("-1", "4", "foo", ""):
        monkeypatch.setenv("SPLAT_MOGE_REFINE_STEPS", bad_steps)
        with pytest.raises(ValueError):
            resolve_moge_refine_steps()


def test_foreground_geometry_model_defaults_to_moge3_and_forwards_refine_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ForegroundGeometryModel defaults to MoGe-3 and supports MoGe-2."""
    import moge.model.v2 as moge_v2

    calls: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def eval(self) -> _FakeModel:
            return self

        def to(self, _device: torch.device) -> _FakeModel:
            return self

        def infer(
            self,
            _tensor: torch.Tensor,
            options: MoGe3InferOptions | None = None,
            **kwargs: Any,
        ) -> dict[str, torch.Tensor]:
            recorded = (
                {
                    "fov_x": options.fov_x,
                    "apply_mask": options.apply_mask,
                    "refine_steps": options.refine_steps,
                    "use_fp16": options.use_fp16,
                }
                if options is not None
                else dict(kwargs)
            )
            calls.append((self.tag, "infer", recorded))
            return {
                "points": torch.ones((4, 4, 3), dtype=torch.float32),
                "normal": torch.ones((4, 4, 3), dtype=torch.float32),
            }

    def _load_fake(tag: str, model_id: str) -> _FakeModel:
        calls.append((tag, model_id, {}))
        return _FakeModel(tag)

    monkeypatch.setattr(
        MoGe3Model,
        "from_pretrained",
        classmethod(lambda _cls, model_id: _load_fake("v3", model_id)),
    )
    monkeypatch.setattr(
        moge_v2.MoGeModel,
        "from_pretrained",
        classmethod(lambda _cls, model_id: _load_fake("v2", model_id)),
    )

    assert MOGE_MODEL_ID == "microsoft/moge-2-vitl-normal"
    assert MOGE3_MODEL_ID == "microsoft/moge-3-vitl"

    monkeypatch.delenv("SPLAT_MOGE_VERSION", raising=False)
    monkeypatch.delenv("SPLAT_MOGE_REFINE_STEPS", raising=False)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    pts, nrm = ForegroundGeometryModel().predict(
        rgb, 100.0, torch.device("cpu")
    )
    assert pts.shape == (4, 4, 3) and nrm.shape == (4, 4, 3)
    assert calls[0] == ("v3", MOGE3_MODEL_ID, {})
    assert calls[1][0] == "v3"
    assert calls[1][2]["refine_steps"] == 3
    assert calls[1][2]["use_fp16"] is False

    calls.clear()
    monkeypatch.setenv("SPLAT_MOGE_REFINE_STEPS", "1")
    ForegroundGeometryModel().predict(rgb, 100.0, torch.device("cpu"))
    assert calls[1][2]["refine_steps"] == 1

    calls.clear()
    monkeypatch.setenv("SPLAT_MOGE_VERSION", "2")
    ForegroundGeometryModel().predict(rgb, 100.0, torch.device("cpu"))
    assert calls[0] == ("v2", MOGE_MODEL_ID, {})
    assert "refine_steps" not in calls[1][2]

    calls.clear()
    monkeypatch.delenv("SPLAT_MOGE_VERSION", raising=False)
    ForegroundGeometryModel(MOGE_MODEL_ID).predict(
        rgb, 100.0, torch.device("cpu")
    )
    assert calls[0] == ("v2", MOGE_MODEL_ID, {})
    assert foreground.MOGE_MODEL_ID == "microsoft/moge-2-vitl-normal"


def test_run_conv_stack_fp32_out_matches_conv_stack_and_restores_fp32() -> None:
    """Verify _run_conv_stack_fp32_out matches ConvStack and outputs FP32."""
    from moge.model.modules import ConvStack

    torch.manual_seed(7)
    stack = ConvStack(
        dim_in=[32, 2],
        dim_res_blocks=[32, 32],
        dim_out=[None, 3],
        resamplers=["bilinear"],
        num_res_blocks=1,
    ).eval()
    feats = [torch.randn(1, 32, 4, 4), torch.randn(1, 2, 8, 8)]
    with torch.no_grad():
        ref_out = stack(feats)
        fp32_out = moge3._run_conv_stack_fp32_out(stack, feats)
    assert torch.allclose(fp32_out[-1], ref_out[-1], atol=1e-5)

    with (
        torch.no_grad(),
        torch.autocast(device_type="cpu", dtype=torch.bfloat16),
    ):
        amp_out = moge3._run_conv_stack_fp32_out(stack, feats)
    assert amp_out[-1].dtype == torch.float32
