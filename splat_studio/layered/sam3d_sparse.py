"""Pure-PyTorch sparse 3D convolutions and SE(3) transforms for SAM 3D."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.gaussians import (
    Gaussians3D,
    compose_covariance_matrices,
    decompose_covariance_matrices,
    quaternions_from_rotation_matrices,
)
from splat_studio.layered.moge3 import NeighborCache, build_neighbor_cache


@dataclass
class SparseTensor:
    """Pure-PyTorch sparse 3D voxel tensor.

    Attributes:
        feats: ``(M, C)`` active voxel feature tensor.
        coords: ``(M, 4)`` int32 ``(batch, x, y, z)`` voxel coordinates.
        spatial_shape: Dense 3D spatial grid dimensions ``(X, Y, Z)``.
        neighbor_cache: Optional cached 3x3x3 neighbor lookup table.
    """

    feats: torch.Tensor
    coords: torch.Tensor
    spatial_shape: tuple[int, int, int]
    neighbor_cache: NeighborCache | None = None

    @property
    def batch_size(self) -> int:
        """Return inferred batch size from coordinate batch indices."""
        if self.coords.numel() == 0:
            return 1
        return int(self.coords[:, 0].max().item()) + 1

    @property
    def grid_shape(self) -> torch.Size:
        """Return 5D grid shape ``[B, X, Y, Z, C]`` for neighbor caching."""
        channels = int(self.feats.shape[-1])
        return torch.Size([self.batch_size, *self.spatial_shape, channels])

    def replace(self, feats: torch.Tensor) -> SparseTensor:
        """Return a new ``SparseTensor`` sharing coordinates and cache."""
        return SparseTensor(
            feats=feats,
            coords=self.coords,
            spatial_shape=self.spatial_shape,
            neighbor_cache=self.neighbor_cache,
        )


@dataclass(frozen=True)
class _StridedTapParams:
    """Immutable parameters for mapping one strided kernel tap."""

    offset: tuple[int, int, int]
    pad: int
    stride: int
    out_shape: tuple[int, int, int]
    b_stride: int
    w_stride: int


@dataclass(frozen=True)
class _NeighborLookupCtx:
    """Shared sorted-key context for general odd-kernel neighbor lookups."""

    c64: torch.Tensor
    sorted_keys: torch.Tensor
    sort_order: torch.Tensor
    spatial_shape: tuple[int, int, int]


def _validate_non_empty(tensor: SparseTensor) -> None:
    """Raise ``ValueError`` when a ``SparseTensor`` has zero active voxels."""
    if tensor.coords.ndim != 2 or tensor.coords.shape[1] != 4:
        raise ValueError(
            f"Expected (M, 4) coords, got {tuple(tensor.coords.shape)}"
        )
    if tensor.feats.shape[0] != tensor.coords.shape[0]:
        raise ValueError("feats and coords must have matching voxel counts")
    if tensor.coords.shape[0] == 0:
        raise ValueError("SparseTensor is empty (0 active voxels).")


def _pack_coords_3d(
    coords: torch.Tensor, spatial_shape: tuple[int, int, int]
) -> torch.Tensor:
    """Pack ``(M, 4)`` int coords into unique int64 keys."""
    sx, sy, sz = spatial_shape
    w_stride = sy * sz
    b_stride = sx * w_stride
    c64 = coords.to(torch.int64)
    return (
        c64[:, 0] * b_stride + c64[:, 1] * w_stride + c64[:, 2] * sz + c64[:, 3]
    )


def _unpack_keys_3d(
    keys: torch.Tensor, spatial_shape: tuple[int, int, int]
) -> torch.Tensor:
    """Unpack int64 keys into ``(M, 4)`` int32 ``(b, x, y, z)`` coords."""
    sx, sy, sz = spatial_shape
    w_stride = sy * sz
    b_stride = sx * w_stride
    b_idx = torch.div(keys, b_stride, rounding_mode="floor")
    rem_b = keys - b_idx * b_stride
    x_idx = torch.div(rem_b, w_stride, rounding_mode="floor")
    rem_x = rem_b - x_idx * w_stride
    y_idx = torch.div(rem_x, sz, rounding_mode="floor")
    z_idx = rem_x - y_idx * sz
    return torch.stack([b_idx, x_idx, y_idx, z_idx], dim=-1).to(torch.int32)


def _lookup_offset_general(
    ctx: _NeighborLookupCtx, offset: tuple[int, int, int]
) -> torch.Tensor:
    """Look up active source voxel indices for one 3D offset."""
    m_count = int(ctx.c64.shape[0])
    sx, sy, sz = ctx.spatial_shape
    w_stride = sy * sz
    b_stride = sx * w_stride
    dx, dy, dz = offset
    nx = ctx.c64[:, 1] + dx
    ny = ctx.c64[:, 2] + dy
    nz = ctx.c64[:, 3] + dz
    in_bounds = (
        (nx >= 0) & (nx < sx) & (ny >= 0) & (ny < sy) & (nz >= 0) & (nz < sz)
    )
    q_keys = (
        ctx.c64[:, 0] * b_stride
        + nx.clamp(0, sx - 1) * w_stride
        + ny.clamp(0, sy - 1) * sz
        + nz.clamp(0, sz - 1)
    )
    pos = torch.searchsorted(ctx.sorted_keys, q_keys)
    clamped = pos.clamp_max(m_count - 1)
    hit = in_bounds & (pos < m_count) & (ctx.sorted_keys[clamped] == q_keys)
    sentinel = torch.full_like(clamped, m_count)
    return torch.where(hit, ctx.sort_order[clamped], sentinel)


def _offsets_3d(coords_range: range) -> list[tuple[int, int, int]]:
    """Return explicit 3D integer offset triples over ``coords_range``."""
    return [
        (dx, dy, dz)
        for dx in coords_range
        for dy in coords_range
        for dz in coords_range
    ]


def _build_general_neighbor_cache(
    coords: torch.Tensor,
    spatial_shape: tuple[int, int, int],
    kernel_size: int,
) -> NeighborCache:
    """Build ``(M, K^3)`` neighbor index table for arbitrary odd kernels."""
    keys = _pack_coords_3d(coords, spatial_shape)
    sorted_keys, sort_order = torch.sort(keys)
    ctx = _NeighborLookupCtx(
        c64=coords.to(torch.int64),
        sorted_keys=sorted_keys,
        sort_order=sort_order,
        spatial_shape=spatial_shape,
    )
    half = kernel_size // 2
    offsets = _offsets_3d(range(-half, half + 1))
    taps = [_lookup_offset_general(ctx, offset) for offset in offsets]
    return NeighborCache(
        neighbors=torch.stack(taps, dim=1), num_voxels=int(coords.shape[0])
    )


def _apply_submanifold_taps(
    feats: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cache: NeighborCache,
) -> torch.Tensor:
    """Evaluate active-edge submanifold convolution using cached neighbors."""
    m_count = cache.num_voxels
    num_taps = int(cache.neighbors.shape[1])
    center_tap = num_taps // 2
    out_ch = int(weight.shape[0])
    in_ch = int(weight.shape[1])
    w_flat = weight.reshape(out_ch, in_ch, num_taps)
    out = F.linear(feats, w_flat[:, :, center_tap], bias)
    for tap in range(num_taps):
        if tap == center_tap:
            continue
        nb = cache.neighbors[:, tap]
        valid = nb < m_count
        if not bool(valid.any().item()):
            continue
        dst = torch.nonzero(valid, as_tuple=False).squeeze(1)
        src = nb[dst]
        contrib = F.linear(feats[src], w_flat[:, :, tap]).to(dtype=out.dtype)
        out.index_add_(0, dst, contrib)
    return out


class SparseSubmanifoldConv3d(nn.Module):
    """Pure-PyTorch submanifold sparse 3D convolution (PyTorch weight layout)."""

    bias: nn.Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ) -> None:
        """Initialize weights with ``(Co, Ci, K, K, K)`` layout."""
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be positive odd int, got {kernel_size}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size,
                kernel_size,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        fan_in = self.in_channels * (self.kernel_size**3)
        bound = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Apply submanifold 3D convolution at active voxel locations."""
        _validate_non_empty(x)
        if self.kernel_size == 1:
            w = self.weight.reshape(self.out_channels, self.in_channels)
            return x.replace(F.linear(x.feats, w, self.bias))

        if self.kernel_size == 3:
            cache = x.neighbor_cache or build_neighbor_cache(
                x.coords, x.grid_shape
            )
            out = _apply_submanifold_taps(
                x.feats, self.weight, self.bias, cache
            )
            return SparseTensor(
                feats=out,
                coords=x.coords,
                spatial_shape=x.spatial_shape,
                neighbor_cache=cache,
            )

        cache = _build_general_neighbor_cache(
            x.coords, x.spatial_shape, self.kernel_size
        )
        out = _apply_submanifold_taps(x.feats, self.weight, self.bias, cache)
        return x.replace(out)


def _conv_padding(kernel_size: int, stride: int) -> int:
    """Resolve symmetric padding for odd kernels or unpadded strided kernels."""
    if kernel_size % 2 == 1:
        return kernel_size // 2
    if kernel_size == stride:
        return 0
    raise ValueError(
        f"Unsupported kernel_size={kernel_size} for stride={stride}"
    )


def _map_strided_tap(
    c64: torch.Tensor, params: _StridedTapParams
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Map active input voxels through one kernel offset to output keys."""
    kx, ky, kz = params.offset
    rx = c64[:, 1] + params.pad - kx
    ry = c64[:, 2] + params.pad - ky
    rz = c64[:, 3] + params.pad - kz
    ox = torch.div(rx, params.stride, rounding_mode="floor")
    oy = torch.div(ry, params.stride, rounding_mode="floor")
    oz = torch.div(rz, params.stride, rounding_mode="floor")
    divisible = (
        (rx % params.stride == 0)
        & (ry % params.stride == 0)
        & (rz % params.stride == 0)
    )
    sx, sy, sz = params.out_shape
    in_bounds = (
        (ox >= 0) & (ox < sx) & (oy >= 0) & (oy < sy) & (oz >= 0) & (oz < sz)
    )
    valid = divisible & in_bounds
    if not bool(valid.any().item()):
        return None
    src_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
    keys = (
        c64[src_idx, 0] * params.b_stride
        + ox[src_idx] * params.w_stride
        + oy[src_idx] * sz
        + oz[src_idx]
    )
    return src_idx, keys


def _finalize_strided_taps(
    raw_taps: list[tuple[int, torch.Tensor, torch.Tensor]],
    out_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor]]]:
    """Deduplicate output keys into sorted coordinates and tap index pairs."""
    if not raw_taps:
        raise ValueError("SparseConv3d produced empty output occupancy.")
    all_keys = torch.cat([item[2] for item in raw_taps], dim=0)
    unique_keys, inverse = torch.unique(
        all_keys, sorted=True, return_inverse=True
    )
    out_coords = _unpack_keys_3d(unique_keys, out_shape)
    lengths = [int(item[2].shape[0]) for item in raw_taps]
    dst_splits = torch.split(inverse, lengths)
    pairs = [
        (item[0], item[1], dst)
        for item, dst in zip(raw_taps, dst_splits, strict=True)
    ]
    return out_coords, pairs


class SparseConv3d(nn.Module):
    """Pure-PyTorch strided sparse 3D convolution matching ``nn.Conv3d``."""

    bias: nn.Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
    ) -> None:
        """Initialize weights with ``(Co, Ci, K, K, K)`` layout."""
        super().__init__()
        if kernel_size < 1 or stride < 1:
            raise ValueError("kernel_size and stride must be >= 1")
        self.pad = _conv_padding(kernel_size, stride)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size,
                kernel_size,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        fan_in = self.in_channels * (self.kernel_size**3)
        bound = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _collect_strided_taps(
        self, coords: torch.Tensor, out_shape: tuple[int, int, int]
    ) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor, torch.Tensor]]]:
        """Collect unique output coordinates and per-tap index mappings."""
        c64 = coords.to(torch.int64)
        sx, sy, sz = out_shape
        w_stride = sy * sz
        b_stride = sx * w_stride
        raw_taps: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        offsets = _offsets_3d(range(self.kernel_size))
        for tap_idx, offset in enumerate(offsets):
            params = _StridedTapParams(
                offset=offset,
                pad=self.pad,
                stride=self.stride,
                out_shape=out_shape,
                b_stride=b_stride,
                w_stride=w_stride,
            )
            mapped = _map_strided_tap(c64, params)
            if mapped is not None:
                raw_taps.append((tap_idx, mapped[0], mapped[1]))
        return _finalize_strided_taps(raw_taps, out_shape)

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Apply strided sparse 3D convolution."""
        _validate_non_empty(x)
        out_shape = (
            (x.spatial_shape[0] + 2 * self.pad - self.kernel_size)
            // self.stride
            + 1,
            (x.spatial_shape[1] + 2 * self.pad - self.kernel_size)
            // self.stride
            + 1,
            (x.spatial_shape[2] + 2 * self.pad - self.kernel_size)
            // self.stride
            + 1,
        )
        out_coords, tap_pairs = self._collect_strided_taps(x.coords, out_shape)
        out_feats = torch.zeros(
            (out_coords.shape[0], self.out_channels),
            dtype=x.feats.dtype,
            device=x.feats.device,
        )
        if self.bias is not None:
            out_feats = out_feats + self.bias.to(dtype=x.feats.dtype)
        w_flat = self.weight.reshape(
            self.out_channels, self.in_channels, self.kernel_size**3
        )
        for tap_idx, src_idx, dst_idx in tap_pairs:
            contrib = F.linear(x.feats[src_idx], w_flat[:, :, tap_idx]).to(
                dtype=out_feats.dtype
            )
            out_feats.index_add_(0, dst_idx, contrib)
        return SparseTensor(
            feats=out_feats, coords=out_coords, spatial_shape=out_shape
        )


class SparseUpsample3d(nn.Module):
    """Pure-PyTorch sparse 3D nearest-neighbor voxel subdivision upsampler."""

    def __init__(self, factor: int = 2) -> None:
        """Initialize upsampler expanding each voxel into ``factor^3`` cells."""
        super().__init__()
        if factor < 1:
            raise ValueError(f"factor must be >= 1, got {factor}")
        self.factor = factor

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Subdivide every active voxel into ``factor^3`` child voxels."""
        _validate_non_empty(x)
        num_sub = self.factor**3
        rng = torch.arange(
            self.factor, device=x.coords.device, dtype=torch.int32
        )
        gx, gy, gz = torch.meshgrid(rng, rng, rng, indexing="ij")
        offsets = torch.stack((gx, gy, gz), dim=-1).reshape(num_sub, 3)
        b_col = (
            x.coords[:, :1].to(torch.int32).repeat_interleave(num_sub, dim=0)
        )
        xyz = (
            x.coords[:, 1:].to(torch.int32).unsqueeze(1) * self.factor
            + offsets.unsqueeze(0)
        ).reshape(-1, 3)
        new_coords = torch.cat((b_col, xyz), dim=1)
        new_feats = x.feats.repeat_interleave(num_sub, dim=0)
        new_shape = (
            x.spatial_shape[0] * self.factor,
            x.spatial_shape[1] * self.factor,
            x.spatial_shape[2] * self.factor,
        )
        return SparseTensor(
            feats=new_feats, coords=new_coords, spatial_shape=new_shape
        )


class SparseResBlock(nn.Module):
    """Pre-norm sparse 3D residual block reusing cached neighborhoods."""

    def __init__(self, channels: int, out_channels: int | None = None) -> None:
        """Initialize LayerNorms, submanifold convs, and skip projection."""
        super().__init__()
        out_ch = out_channels if out_channels is not None else channels
        self.channels = channels
        self.out_channels = out_ch
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.conv1 = SparseSubmanifoldConv3d(channels, out_ch)
        self.norm2 = nn.LayerNorm(out_ch, elementwise_affine=True, eps=1e-6)
        self.conv2 = SparseSubmanifoldConv3d(out_ch, out_ch)
        self.skip_connection: nn.Module = (
            nn.Linear(channels, out_ch) if channels != out_ch else nn.Identity()
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Run pre-norm residual block over active sparse voxels."""
        _validate_non_empty(x)
        h = x.replace(F.silu(self.norm1(x.feats).type_as(x.feats)))
        h = cast(SparseTensor, self.conv1(h))
        h = h.replace(F.silu(self.norm2(h.feats).type_as(h.feats)))
        h = cast(SparseTensor, self.conv2(h))
        return h.replace(h.feats + self.skip_connection(x.feats))


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representations into column-vector ``3x3`` SO(3).

    Args:
        d6: Tensor of shape ``(..., 6)`` containing two unnormalized 3D vectors.

    Returns:
        Rotation matrices of shape ``(..., 3, 3)`` with columns ``[b1 | b2 | b3]``.
    """
    if d6.shape[-1] != 6:
        raise ValueError(f"Expected (..., 6) tensor, got {tuple(d6.shape)}")
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def _expand_scale(scale: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast scalar, ``(1,)``, or ``(..., 3)`` scale to ``(..., 3)``."""
    s = scale.to(device=ref.device, dtype=ref.dtype)
    if s.ndim == 0 or s.shape[-1] == 1:
        return s.expand(*ref.shape[:-1], 3)
    if s.shape[-1] != 3:
        raise ValueError(f"Expected scalar or 3-vector scale, got {s.shape}")
    return s.expand(*ref.shape[:-1], 3)


def compose_se3(
    rotation: torch.Tensor,
    translation: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Compose ``4x4`` similarity matrix ``[R @ diag(s), t; 0, 1]``."""
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (..., 3, 3) rotation, got {rotation.shape}")
    if translation.shape[-1] != 3:
        raise ValueError(
            f"Expected (..., 3) translation, got {translation.shape}"
        )
    scale_vec = _expand_scale(scale, translation)
    batch_shape = rotation.shape[:-2]
    mat = torch.zeros(
        (*batch_shape, 4, 4), device=rotation.device, dtype=rotation.dtype
    )
    mat[..., :3, :3] = rotation * scale_vec.unsqueeze(-2)
    mat[..., :3, 3] = translation.to(
        device=rotation.device, dtype=rotation.dtype
    )
    mat[..., 3, 3] = 1.0
    return mat


def _quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply ``(w, x, y, z)`` quaternions ``q1 * q2``."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


@dataclass(frozen=True)
class _Se3Prepared:
    """Normalized SE(3) tensors aligned for broadcasting with ``Gaussians3D``."""

    rot: torch.Tensor
    trans: torch.Tensor
    scale_vec: torch.Tensor
    linear: torch.Tensor


def _validate_se3_shapes(
    rot: torch.Tensor, trans: torch.Tensor, ref: torch.Tensor
) -> None:
    """Validate SE(3) rotation and translation shapes against ``Gaussians3D``."""
    if rot.ndim not in (2, 3) or rot.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected (3, 3) or (B, 3, 3) rotation, got {rot.shape}"
        )
    if trans.ndim not in (1, 2) or trans.shape[-1] != 3:
        raise ValueError(
            f"Expected (3,) or (B, 3) translation, got {trans.shape}"
        )
    if rot.ndim == 3 and ref.ndim == 3 and rot.shape[0] != ref.shape[0]:
        raise ValueError(
            f"Batch size mismatch: rotation {rot.shape[0]} vs {ref.shape[0]}"
        )
    if trans.ndim == 2 and ref.ndim == 3 and trans.shape[0] != ref.shape[0]:
        raise ValueError(
            f"Batch size mismatch: translation {trans.shape[0]} vs {ref.shape[0]}"
        )


def _prepare_se3(
    gaussians: Gaussians3D,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    scale: torch.Tensor,
) -> _Se3Prepared:
    """Cast, validate, and batch-align SE(3) inputs to ``gaussians``."""
    ref = gaussians.mean_vectors
    rot = rotation.to(device=ref.device, dtype=ref.dtype)
    trans = translation.to(device=ref.device, dtype=ref.dtype)
    _validate_se3_shapes(rot, trans, ref)
    if rot.ndim == 2 and trans.ndim == 2:
        rot = rot.unsqueeze(0).expand(trans.shape[0], 3, 3)
    elif rot.ndim == 3 and trans.ndim == 1:
        trans = trans.unsqueeze(0).expand(rot.shape[0], 3)
    scale_vec = _expand_scale(scale, trans)
    linear = rot * scale_vec.unsqueeze(-2)
    return _Se3Prepared(
        rot=rot, trans=trans, scale_vec=scale_vec, linear=linear
    )


def _transform_orientations_and_scales(
    gaussians: Gaussians3D, se3: _Se3Prepared
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform Gaussian quaternions and singular values under SE(3)."""
    s_max = se3.scale_vec.max(dim=-1).values
    s_min = se3.scale_vec.min(dim=-1).values
    per_item_iso = (s_max - s_min) <= 1e-6 * s_max.abs().clamp(min=1.0)
    is_isotropic = bool((s_min > 0.0).all() and per_item_iso.all())
    if is_isotropic:
        q_rot = quaternions_from_rotation_matrices(se3.rot)
        if q_rot.ndim == 2 and gaussians.quaternions.ndim == 3:
            q_rot = q_rot.unsqueeze(1)
        scale_iso = se3.scale_vec[..., :1]
        if scale_iso.ndim == 2 and gaussians.singular_values.ndim == 3:
            scale_iso = scale_iso.unsqueeze(1)
        return _quat_multiply(q_rot, gaussians.quaternions), (
            gaussians.singular_values * scale_iso
        )
    cov = compose_covariance_matrices(
        gaussians.quaternions, gaussians.singular_values
    )
    linear = (
        se3.linear.unsqueeze(1)
        if se3.linear.ndim == 3 and cov.ndim == 4
        else se3.linear
    )
    cov_tx = linear @ cov @ linear.transpose(-1, -2)
    return decompose_covariance_matrices(cov_tx)


def transform_gaussians_se3(
    gaussians: Gaussians3D,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    scale: torch.Tensor,
) -> Gaussians3D:
    """Transform ``Gaussians3D`` by rotation, translation, and 3D scale.

    Uses exact quaternion composition for positive isotropic scaling (preserving
    principal-axis ordering) and covariance SVD decomposition for anisotropic
    scaling. Supports both unbatched ``(3, 3)`` and batched ``(B, 3, 3)``
    transforms over ``(B, N, ...)`` Gaussians.
    """
    if gaussians.mean_vectors.numel() == 0:
        return gaussians
    se3 = _prepare_se3(gaussians, rotation, translation, scale)
    trans = (
        se3.trans.unsqueeze(1)
        if se3.trans.ndim == 2 and gaussians.mean_vectors.ndim == 3
        else se3.trans
    )
    means = gaussians.mean_vectors @ se3.linear.transpose(-1, -2) + trans
    quats, scales = _transform_orientations_and_scales(gaussians, se3)
    return Gaussians3D(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=gaussians.colors,
        opacities=gaussians.opacities,
    )
