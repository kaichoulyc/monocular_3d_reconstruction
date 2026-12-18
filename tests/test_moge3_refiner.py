"""Unit tests for pure-PyTorch MoGe-3 sparse 3D refiner and loader."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from splat_studio.layered.moge3 import (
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
