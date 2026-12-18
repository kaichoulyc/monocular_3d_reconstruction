"""Unit tests for pure-PyTorch sparse 3D primitives and SE(3) math."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from splat_studio.gaussians import Gaussians3D, compose_covariance_matrices
from splat_studio.layered.sam3d_sparse import (
    SparseConv3d,
    SparseResBlock,
    SparseSubmanifoldConv3d,
    SparseTensor,
    SparseUpsample3d,
    compose_se3,
    rotation_6d_to_matrix,
    transform_gaussians_se3,
)


def test_submanifold_conv3d_matches_dense_at_active_voxels() -> None:
    """Verify sparse submanifold conv matches dense nn.Conv3d at voxels."""
    torch.manual_seed(0)
    dense = torch.zeros(1, 4, 6, 6, 6)
    coords = torch.tensor(
        [[0, 1, 2, 3], [0, 2, 2, 3], [0, 2, 3, 3], [0, 4, 4, 4]],
        dtype=torch.int32,
    )
    feats = torch.randn(4, 4)
    dense[0, :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats.T

    conv_d = nn.Conv3d(4, 6, kernel_size=3, padding=1)
    conv_s = SparseSubmanifoldConv3d(4, 6, kernel_size=3)
    with torch.no_grad():
        conv_s.weight.copy_(conv_d.weight)
        assert conv_s.bias is not None and conv_d.bias is not None
        conv_s.bias.copy_(conv_d.bias)

    out_s = conv_s(SparseTensor(feats, coords, (6, 6, 6)))
    out_d = conv_d(dense)[0, :, coords[:, 1], coords[:, 2], coords[:, 3]].T
    torch.testing.assert_close(out_s.feats, out_d, atol=1e-5, rtol=1e-5)


def test_submanifold_conv3d_kernel1_and_no_bias() -> None:
    """Verify 1x1x1 submanifold conv without bias matches dense Conv3d."""
    torch.manual_seed(1)
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 2, 1]], dtype=torch.int32)
    feats = torch.randn(2, 4)
    dense = torch.zeros(1, 4, 3, 3, 3)
    dense[0, :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats.T

    conv_d = nn.Conv3d(4, 5, kernel_size=1, bias=False)
    conv_s = SparseSubmanifoldConv3d(4, 5, kernel_size=1, bias=False)
    assert conv_s.bias is None
    with torch.no_grad():
        conv_s.weight.copy_(conv_d.weight)

    out_s = conv_s(SparseTensor(feats, coords, (3, 3, 3)))
    out_d = conv_d(dense)[0, :, coords[:, 1], coords[:, 2], coords[:, 3]].T
    torch.testing.assert_close(out_s.feats, out_d, atol=1e-5, rtol=1e-5)


def test_sparse_conv3d_stride2_and_upsample_shapes() -> None:
    """Verify strided SparseConv3d downsamples and SparseUpsample3d expands."""
    coords = torch.tensor(
        [[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2]], dtype=torch.int32
    )
    st = SparseTensor(torch.randn(3, 4), coords, (4, 4, 4))
    down = SparseConv3d(4, 8, kernel_size=3, stride=2)(st)
    assert down.spatial_shape == (2, 2, 2)
    assert down.feats.shape == (down.coords.shape[0], 8)
    up = SparseUpsample3d(factor=2)(down)
    assert up.spatial_shape == (4, 4, 4)
    assert up.coords.shape[0] == down.coords.shape[0] * 8


def test_sparse_conv3d_stride2_matches_dense_conv3d() -> None:
    """Verify strided SparseConv3d matches dense nn.Conv3d at active outputs."""
    torch.manual_seed(2)
    coords = torch.tensor(
        [[0, 0, 0, 0], [0, 1, 2, 3], [0, 3, 3, 3]], dtype=torch.int32
    )
    feats = torch.randn(3, 4)
    dense = torch.zeros(1, 4, 4, 4, 4)
    dense[0, :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats.T

    conv_d = nn.Conv3d(4, 6, kernel_size=3, stride=2, padding=1)
    conv_s = SparseConv3d(4, 6, kernel_size=3, stride=2)
    with torch.no_grad():
        conv_s.weight.copy_(conv_d.weight)
        assert conv_s.bias is not None and conv_d.bias is not None
        conv_s.bias.copy_(conv_d.bias)

    out_s = conv_s(SparseTensor(feats, coords, (4, 4, 4)))
    c = out_s.coords
    out_d = conv_d(dense)[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]]
    torch.testing.assert_close(out_s.feats, out_d, atol=1e-5, rtol=1e-5)


def test_sparse_resblock_channel_projection_and_cache() -> None:
    """Verify SparseResBlock handles channel change and caches neighbors."""
    torch.manual_seed(3)
    coords = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2]], dtype=torch.int32)
    st = SparseTensor(torch.randn(2, 4), coords, (4, 4, 4))
    block = SparseResBlock(4, 8)
    out = block(st)
    assert out.feats.shape == (2, 8)
    assert out.spatial_shape == (4, 4, 4)
    assert out.neighbor_cache is not None
    assert torch.isfinite(out.feats).all()


def test_sparse_tensor_rejects_empty_voxels_cleanly() -> None:
    """Verify empty SparseTensor raises ValueError across all primitives."""
    empty = SparseTensor(
        torch.empty((0, 4)),
        torch.empty((0, 4), dtype=torch.int32),
        (4, 4, 4),
    )
    with pytest.raises(ValueError, match="empty"):
        SparseSubmanifoldConv3d(4, 4)(empty)
    with pytest.raises(ValueError, match="empty"):
        SparseConv3d(4, 4, stride=2)(empty)
    with pytest.raises(ValueError, match="empty"):
        SparseUpsample3d(factor=2)(empty)
    with pytest.raises(ValueError, match="empty"):
        SparseResBlock(4)(empty)


def test_rotation_6d_and_transform_gaussians_se3() -> None:
    """Verify 6D rotation orthogonality, SE(3), and isotropic Gaussian xform."""
    d6 = torch.tensor([[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]])  # 90 deg around Z
    rot = rotation_6d_to_matrix(d6)
    torch.testing.assert_close(
        rot @ rot.transpose(-1, -2),
        torch.eye(3).unsqueeze(0),
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.det(rot[0]).item() == pytest.approx(1.0, abs=1e-5)

    g = Gaussians3D(
        mean_vectors=torch.tensor([[[1.0, 0.0, 2.0]]]),
        singular_values=torch.tensor([[[0.1, 0.2, 0.3]]]),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        colors=torch.tensor([[[0.5, 0.5, 0.5]]]),
        opacities=torch.tensor([[0.9]]),
    )
    t = torch.tensor([0.5, -0.5, 1.0])
    s = torch.tensor([2.0, 2.0, 2.0])
    out = transform_gaussians_se3(g, rot[0], t, s)
    expected_pos = (rot[0] @ (g.mean_vectors[0, 0] * s)) + t
    torch.testing.assert_close(
        out.mean_vectors[0, 0], expected_pos, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out.singular_values[0, 0],
        torch.tensor([0.2, 0.4, 0.6]),
        atol=1e-4,
        rtol=1e-4,
    )
    mat = compose_se3(rot[0], t, s)
    assert mat.shape == (4, 4)


def test_transform_gaussians_se3_anisotropic_covariance() -> None:
    """Verify non-uniform scaling preserves exact transformed covariance."""
    rot = rotation_6d_to_matrix(torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]))
    g = Gaussians3D(
        mean_vectors=torch.tensor([[[1.0, 2.0, 3.0]]]),
        singular_values=torch.tensor([[[0.1, 0.2, 0.4]]]),
        quaternions=torch.tensor([[[0.8, 0.2, -0.4, 0.4]]]),
        colors=torch.tensor([[[0.2, 0.4, 0.6]]]),
        opacities=torch.tensor([[0.8]]),
    )
    t = torch.tensor([1.0, -2.0, 0.5])
    s = torch.tensor([1.5, 0.5, 2.0])
    out = transform_gaussians_se3(g, rot, t, s)

    linear = rot * s.unsqueeze(0)
    cov_in = compose_covariance_matrices(g.quaternions, g.singular_values)
    expected_cov = linear @ cov_in @ linear.transpose(-1, -2)
    actual_cov = compose_covariance_matrices(
        out.quaternions, out.singular_values
    )
    torch.testing.assert_close(actual_cov, expected_cov, atol=1e-5, rtol=1e-5)


def test_sparse_convs_under_cpu_bf16_autocast() -> None:
    """Verify sparse convs handle float32 inputs under bf16 autocast."""
    torch.manual_seed(4)
    coords = torch.tensor(
        [[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2]], dtype=torch.int32
    )
    feats = torch.randn(3, 4, dtype=torch.float32)
    st = SparseTensor(feats, coords, (4, 4, 4))
    sub = SparseSubmanifoldConv3d(4, 6, kernel_size=3)
    strided = SparseConv3d(4, 6, kernel_size=3, stride=2)
    block = SparseResBlock(4, 6)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_sub = sub(st)
        out_strided = strided(st)
        out_block = block(st)

    assert torch.isfinite(out_sub.feats).all()
    assert torch.isfinite(out_strided.feats).all()
    assert torch.isfinite(out_block.feats).all()
    assert out_strided.spatial_shape == (2, 2, 2)


def test_transform_gaussians_se3_batched_b2_n5() -> None:
    """Verify batched (B=2, N=5) SE(3) transforms broadcast over N axis."""
    torch.manual_seed(5)
    b_size, n_pts = 2, 5
    d6 = torch.tensor(
        [
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    rots = rotation_6d_to_matrix(d6)
    trans = torch.tensor([[1.0, -1.0, 0.5], [-0.5, 2.0, -1.0]])
    scales_iso = torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    g = Gaussians3D(
        mean_vectors=torch.randn(b_size, n_pts, 3),
        singular_values=torch.rand(b_size, n_pts, 3) + 0.1,
        quaternions=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(b_size, n_pts, 4),
        colors=torch.rand(b_size, n_pts, 3),
        opacities=torch.rand(b_size, n_pts),
    )

    out_iso = transform_gaussians_se3(g, rots, trans, scales_iso)
    for b in range(b_size):
        expected_pos = (g.mean_vectors[b] * scales_iso[b]) @ rots[b].T + trans[
            b
        ]
        torch.testing.assert_close(out_iso.mean_vectors[b], expected_pos)
        torch.testing.assert_close(
            out_iso.singular_values[b],
            g.singular_values[b] * scales_iso[b, :1],
            atol=1e-4,
            rtol=1e-4,
        )

    scales_aniso = torch.tensor([[1.5, 0.5, 2.0], [0.8, 1.2, 1.6]])
    out_aniso = transform_gaussians_se3(g, rots, trans, scales_aniso)
    cov_in = compose_covariance_matrices(g.quaternions, g.singular_values)
    cov_out = compose_covariance_matrices(
        out_aniso.quaternions, out_aniso.singular_values
    )
    for b in range(b_size):
        linear_b = rots[b] * scales_aniso[b].unsqueeze(0)
        expected_cov = linear_b @ cov_in[b] @ linear_b.transpose(-1, -2)
        torch.testing.assert_close(
            cov_out[b], expected_cov, atol=1e-5, rtol=1e-5
        )

    with pytest.raises(ValueError, match="Batch size mismatch"):
        transform_gaussians_se3(g, rots[:1], trans, scales_iso)
