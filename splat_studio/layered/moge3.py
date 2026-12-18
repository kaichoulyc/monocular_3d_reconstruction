"""Pure-PyTorch MoGe-3 sparse 3D U-Net refiner and model wrapper."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
import utils3d  # type: ignore[import-untyped]
from huggingface_hub import hf_hub_download
from moge.model.v2 import MoGeModel as MoGeModelV2
from moge.utils.geometry_torch import (
    normalized_view_plane_uv,
    recover_focal_shift,
)
from torch import nn

_KERNEL_TAPS = 27
_CENTER_TAP = 13
_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (di, dj, dz) for di in (-1, 0, 1) for dj in (-1, 0, 1) for dz in (-1, 0, 1)
)


@dataclass(frozen=True)
class NeighborCache:
    """Precomputed 3x3x3 sparse neighborhood index table for one grid level.

    Attributes:
        neighbors: ``(M, 27)`` int64 source voxel indices, or ``M`` for misses.
        num_voxels: Active voxel count ``M`` at this level.
    """

    neighbors: torch.Tensor
    num_voxels: int


@dataclass(frozen=True)
class PoolCache:
    """Cached coordinate mapping for symmetric downsample and upsample pairs.

    Attributes:
        coarse_coords: ``(M_c, 4)`` int32 coarse ``(b, i, j, z)`` coordinates.
        coarse_shape: Spatial/channel shape at the coarse resolution.
        inverse: ``(M_f,)`` int64 map from fine voxels to coarse voxels.
        counts: ``(M_c,)`` int64 fine voxels per coarse voxel.
    """

    coarse_coords: torch.Tensor
    coarse_shape: torch.Size
    inverse: torch.Tensor
    counts: torch.Tensor


@dataclass(frozen=True)
class SparseUNetConfig:
    """Architecture hyperparameters for ``Sparse3DUNet``.

    Attributes:
        in_channels: Input feature channels at level 0.
        out_channels: Output feature channels at level 0.
        encoder_channels: Conditioning feature channels at the bottleneck.
        model_channels: Channel width per U-Net resolution level.
        encoder_blocks_per_level: Residual blocks per encoder level.
        decoder_blocks_per_level: Residual blocks per decoder level.
        bottleneck_blocks: Residual blocks at the deepest level.
        downsample_factors: Spatial stride per encoder transition.
        encoder_downsample: Total spatial stride to ``encoder_feature``.
    """

    in_channels: int
    out_channels: int
    encoder_channels: int
    model_channels: list[int]
    encoder_blocks_per_level: int | list[int]
    decoder_blocks_per_level: int | list[int]
    bottleneck_blocks: int = 1
    downsample_factors: list[int] | None = None
    encoder_downsample: int = 16

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SparseUNetConfig:
        """Build ``SparseUNetConfig`` from an upstream checkpoint dict."""
        return cls(
            in_channels=int(raw["in_channels"]),
            out_channels=int(raw["out_channels"]),
            encoder_channels=int(raw["encoder_channels"]),
            model_channels=[int(c) for c in raw["model_channels"]],
            encoder_blocks_per_level=raw["encoder_blocks_per_level"],
            decoder_blocks_per_level=raw["decoder_blocks_per_level"],
            bottleneck_blocks=int(raw.get("bottleneck_blocks", 1)),
            downsample_factors=raw.get("downsample_factors"),
            encoder_downsample=int(raw.get("encoder_downsample", 16)),
        )


def _grid_strides(shape: torch.Size) -> tuple[int, int, int, int]:
    """Return ``(h, w, z)`` bounds and mixed-radix strides for ``shape``."""
    height = int(shape[1])
    width = int(shape[2])
    depth = int(shape[3])
    return height, width, depth, width * depth


def _pack_coords(coords: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Pack ``(M, 4)`` int coords ``(b, i, j, z)`` into unique int64 keys."""
    height, _width, depth, w_stride = _grid_strides(shape)
    b_stride = height * w_stride
    c64 = coords.to(torch.int64)
    return (
        c64[:, 0] * b_stride
        + c64[:, 1] * w_stride
        + c64[:, 2] * depth
        + c64[:, 3]
    )


def _unpack_keys(keys: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Unpack mixed-radix int64 keys into ``(M, 4)`` int32 coordinates."""
    height, _width, depth, w_stride = _grid_strides(shape)
    b_stride = height * w_stride
    b_idx = torch.div(keys, b_stride, rounding_mode="floor")
    rem_b = keys - b_idx * b_stride
    i_idx = torch.div(rem_b, w_stride, rounding_mode="floor")
    rem_i = rem_b - i_idx * w_stride
    j_idx = torch.div(rem_i, depth, rounding_mode="floor")
    z_idx = rem_i - j_idx * depth
    return torch.stack([b_idx, i_idx, j_idx, z_idx], dim=-1).to(torch.int32)


def _lookup_offset_neighbors(
    coords_64: torch.Tensor,
    sorted_keys: torch.Tensor,
    sort_order: torch.Tensor,
    shape: torch.Size,
    offset: tuple[int, int, int],
) -> torch.Tensor:
    """Find matching voxel indices for one 3D kernel tap offset."""
    m_count = int(coords_64.shape[0])
    height, width, depth, w_stride = _grid_strides(shape)
    b_stride = height * w_stride
    di, dj, dz = offset
    ni = coords_64[:, 1] + di
    nj = coords_64[:, 2] + dj
    nz = coords_64[:, 3] + dz
    in_bounds = (
        (ni >= 0)
        & (ni < height)
        & (nj >= 0)
        & (nj < width)
        & (nz >= 0)
        & (nz < depth)
    )
    q_keys = (
        coords_64[:, 0] * b_stride
        + ni.clamp(0, height - 1) * w_stride
        + nj.clamp(0, width - 1) * depth
        + nz.clamp(0, depth - 1)
    )
    pos = torch.searchsorted(sorted_keys, q_keys)
    clamped = pos.clamp_max(m_count - 1)
    matched = in_bounds & (pos < m_count) & (sorted_keys[clamped] == q_keys)
    sentinel = torch.full_like(clamped, m_count)
    return torch.where(matched, sort_order[clamped], sentinel)


def build_neighbor_cache(
    coords: torch.Tensor,
    shape: torch.Size,
) -> NeighborCache:
    """Build a ``(M, 27)`` 3x3x3 neighbor lookup table for active voxels.

    Out-of-bounds or unoccupied offsets map to ``M`` (the active voxel count)
    and never wrap across grid boundaries.

    Args:
        coords: ``(M, 4)`` int32 ``(batch, i, j, z)`` voxel coordinates.
        shape: Dense grid shape ``Size([B, H, W, Z, C])``.

    Returns:
        Populated ``NeighborCache`` on ``coords.device``.
    """
    m_count = int(coords.shape[0])
    if m_count == 0:
        empty = torch.empty((0, _KERNEL_TAPS), dtype=torch.int64)
        return NeighborCache(neighbors=empty.to(coords.device), num_voxels=0)

    keys = _pack_coords(coords, shape)
    sorted_keys, sort_order = torch.sort(keys)
    coords_64 = coords.to(torch.int64)
    taps: list[torch.Tensor] = []
    identity = torch.arange(m_count, dtype=torch.int64, device=coords.device)
    for tap_idx, offset in enumerate(_OFFSETS_3D):
        if tap_idx == _CENTER_TAP:
            taps.append(identity)
            continue
        taps.append(
            _lookup_offset_neighbors(
                coords_64, sorted_keys, sort_order, shape, offset
            )
        )
    return NeighborCache(neighbors=torch.stack(taps, dim=1), num_voxels=m_count)


def _ceil_downsample_shape(
    shape: torch.Size,
    factor: int,
    out_channels: int,
) -> torch.Size:
    """Compute ceiling-divided spatial shape for ``PoolDown``."""
    dims = [(int(shape[idx]) + factor - 1) // factor for idx in (1, 2, 3)]
    return torch.Size([int(shape[0]), *dims, out_channels])


class SubmanifoldConv3d(nn.Module):
    """Pure-PyTorch 3x3x3 submanifold sparse 3D convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
    ) -> None:
        """Initialize weights matching ``FlexGEMM`` ``(Co, K, K, K, Ci)``."""
        super().__init__()
        if kernel_size != 3:
            raise ValueError(f"Only kernel_size=3 supported, got {kernel_size}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                kernel_size,
                kernel_size,
                kernel_size,
                in_channels,
            )
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        fan_in = self.in_channels * (self.kernel_size**3)
        bound = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
        neighbor_cache: NeighborCache | None = None,
    ) -> tuple[torch.Tensor, NeighborCache]:
        """Apply active-edge 3x3x3 sparse convolution over occupied voxels."""
        cache = neighbor_cache or build_neighbor_cache(coords, shape)
        m_count = cache.num_voxels
        w_flat = self.weight.reshape(
            self.out_channels, _KERNEL_TAPS, self.in_channels
        )
        out = F.linear(feats, w_flat[:, _CENTER_TAP, :], self.bias)
        if m_count == 0:
            return out, cache

        for tap in range(_KERNEL_TAPS):
            if tap == _CENTER_TAP:
                continue
            nb = cache.neighbors[:, tap]
            valid = nb < m_count
            if not bool(valid.any().item()):
                continue
            dst = torch.nonzero(valid, as_tuple=False).squeeze(1)
            src = nb[dst]
            contrib = F.linear(feats[src], w_flat[:, tap, :])
            out.index_add_(0, dst, contrib)
        return out, cache


class SparseResBlock3d(nn.Module):
    """Pre-norm sparse 3D residual block matching ``Ruicheng/MoGe-3``."""

    def __init__(self, channels: int, out_channels: int | None = None) -> None:
        """Initialize LayerNorm, two sparse convs, and optional skip proj."""
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.conv1 = SubmanifoldConv3d(channels, self.out_channels)
        self.conv2 = SubmanifoldConv3d(self.out_channels, self.out_channels)
        self.skip_connection: nn.Module = (
            nn.Linear(channels, self.out_channels)
            if channels != self.out_channels
            else nn.Identity()
        )

    def init_weights(self) -> None:
        """Zero-initialize ``conv2`` parameters for identity residual start."""
        for param in self.conv2.parameters():
            nn.init.zeros_(param)

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
        neighbor_cache: NeighborCache | None = None,
    ) -> tuple[torch.Tensor, NeighborCache]:
        """Run pre-norm residual sparse conv block."""
        h = F.silu(self.norm1(feats).type_as(feats))
        h, cache = self.conv1(h, coords, shape, neighbor_cache=neighbor_cache)
        h = F.silu(h)
        h, cache = self.conv2(h, coords, shape, neighbor_cache=cache)
        return h + self.skip_connection(feats), cache


class PoolDown(nn.Module):
    """Sparse 3D mean pooling followed by linear channel projection."""

    def __init__(self, in_ch: int, out_ch: int, factor: int) -> None:
        """Initialize sparse downsampling block."""
        super().__init__()
        self.factor = factor
        self.linear = nn.Linear(in_ch, out_ch)

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size, PoolCache]:
        """Mean-pool voxels by ``factor`` and project channels."""
        coarse_shape = _ceil_downsample_shape(
            shape, self.factor, int(feats.shape[-1])
        )
        b_col = coords[:, :1].to(torch.int32)
        spatial = torch.div(
            coords[:, 1:].to(torch.int32), self.factor, rounding_mode="floor"
        )
        raw_coarse = torch.cat([b_col, spatial], dim=1)
        coarse_keys = _pack_coords(raw_coarse, coarse_shape)
        unique_keys, inverse, counts = torch.unique(
            coarse_keys, sorted=True, return_inverse=True, return_counts=True
        )
        coarse_coords = _unpack_keys(unique_keys, coarse_shape)
        pooled = torch.zeros(
            (unique_keys.shape[0], feats.shape[1]),
            dtype=feats.dtype,
            device=feats.device,
        )
        pooled.index_add_(0, inverse, feats)
        pooled = pooled / counts.to(dtype=feats.dtype).unsqueeze(1)
        projected = self.linear(pooled)
        out_shape = torch.Size([*coarse_shape[:4], int(projected.shape[-1])])
        cache = PoolCache(
            coarse_coords=coarse_coords,
            coarse_shape=coarse_shape,
            inverse=inverse,
            counts=counts,
        )
        return projected, coarse_coords, out_shape, cache


class NearestUp(nn.Module):
    """Linear channel projection followed by cached nearest-neighbor unpool."""

    def __init__(self, in_ch: int, out_ch: int, factor: int) -> None:
        """Initialize sparse upsampling block."""
        super().__init__()
        self.factor = factor
        self.linear = nn.Linear(in_ch, out_ch)

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
        pool_cache: PoolCache,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """Project features and scatter back to fine voxel ordering."""
        projected = self.linear(feats)
        unpooled = projected[pool_cache.inverse]
        out_shape = torch.Size([*shape[:4], int(unpooled.shape[-1])])
        return unpooled, coords, out_shape


def _resolve_block_counts(
    spec: int | list[int],
    num_levels: int,
    name: str,
) -> list[int]:
    """Normalize per-level block counts and validate length."""
    counts = [spec] * num_levels if isinstance(spec, int) else list(spec)
    if len(counts) != num_levels:
        raise ValueError(f"{name} must have length {num_levels}, got {counts}")
    if any(count < 0 for count in counts):
        raise ValueError(f"{name} must be non-negative, got {counts}")
    return counts


def _make_stage(channels: int, num_blocks: int) -> nn.ModuleList:
    """Create a ``ModuleList`` of ``SparseResBlock3d`` layers."""
    return nn.ModuleList(
        [SparseResBlock3d(channels) for _ in range(num_blocks)]
    )


class Sparse3DUNet(nn.Module):
    """Pure-PyTorch sparse 3D U-Net matching ``Ruicheng/MoGe-3`` weights."""

    def __init__(self, config: SparseUNetConfig) -> None:
        """Construct the multi-scale sparse 3D U-Net from ``config``."""
        super().__init__()
        channels = config.model_channels
        if len(channels) < 2:
            raise ValueError(
                f"model_channels must have >= 2 levels, got {channels}"
            )
        factors = (
            [2] * (len(channels) - 1)
            if config.downsample_factors is None
            else list(config.downsample_factors)
        )
        if len(factors) != len(channels) - 1 or any(f <= 1 for f in factors):
            raise ValueError(f"Invalid downsample_factors: {factors}")
        self.encoder_downsample = config.encoder_downsample
        if self.encoder_downsample != math.prod(factors):
            raise ValueError(
                "encoder_downsample must match product of downsample_factors"
            )
        self.downsample_factors = factors
        enc_counts = _resolve_block_counts(
            config.encoder_blocks_per_level,
            len(channels),
            "encoder_blocks_per_level",
        )
        dec_counts = _resolve_block_counts(
            config.decoder_blocks_per_level,
            len(channels) - 1,
            "decoder_blocks_per_level",
        )
        self._build_projections(config)
        self._build_encoder_decoder(config, enc_counts, dec_counts)

    def _build_projections(self, config: SparseUNetConfig) -> None:
        channels = config.model_channels
        bottleneck_ch = channels[-1]
        self.input_proj = nn.Linear(config.in_channels, channels[0])
        self.encoder_fuse = nn.Linear(config.encoder_channels, bottleneck_ch)
        self.fuse_proj = nn.Sequential(
            nn.Linear(bottleneck_ch * 2, bottleneck_ch),
            nn.SiLU(),
            nn.Linear(bottleneck_ch, bottleneck_ch),
        )
        self.out_proj = nn.Linear(channels[0], config.out_channels)

    def _build_encoder_decoder(
        self,
        config: SparseUNetConfig,
        enc_counts: list[int],
        dec_counts: list[int],
    ) -> None:
        channels = config.model_channels
        self.down_stages = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        for idx, ch in enumerate(channels):
            self.down_stages.append(_make_stage(ch, enc_counts[idx]))
            if idx < len(channels) - 1:
                self.downsample_blocks.append(
                    PoolDown(
                        ch, channels[idx + 1], self.downsample_factors[idx]
                    )
                )
        self.bottleneck_stage = _make_stage(
            channels[-1], config.bottleneck_blocks
        )
        self.upsample_blocks = nn.ModuleList()
        self.up_stages = nn.ModuleList()
        for idx in range(len(channels) - 1):
            src_lvl = len(channels) - 1 - idx
            tgt_lvl = src_lvl - 1
            self.upsample_blocks.append(
                NearestUp(
                    channels[src_lvl],
                    channels[tgt_lvl],
                    self.downsample_factors[tgt_lvl],
                )
            )
            self.up_stages.append(
                _make_stage(channels[tgt_lvl], dec_counts[idx])
            )

    def init_weights(self) -> None:
        """Zero-initialize residual conv2 and output projection weights."""
        for module in self.modules():
            if isinstance(module, SparseResBlock3d):
                module.init_weights()
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _sample_encoder_feature(
        encoder_feature: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        coords_long = coords.long()
        return encoder_feature[
            coords_long[:, 0], :, coords_long[:, 1], coords_long[:, 2]
        ]

    @staticmethod
    def _run_stage(
        stage: nn.Module,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
        cache: NeighborCache | None,
    ) -> tuple[torch.Tensor, NeighborCache | None]:
        assert isinstance(stage, nn.ModuleList)
        for block in stage:
            feats, cache = block(feats, coords, shape, neighbor_cache=cache)
        return feats, cache

    def _encode_levels(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Size,
        list[NeighborCache | None],
        list[PoolCache],
        list[tuple[torch.Tensor, torch.Tensor, torch.Size]],
    ]:
        num_levels = len(self.down_stages)
        conv_caches: list[NeighborCache | None] = [None] * num_levels
        down_caches: list[PoolCache] = []
        skips: list[tuple[torch.Tensor, torch.Tensor, torch.Size]] = []
        for idx, stage in enumerate(self.down_stages):
            feats, conv_caches[idx] = self._run_stage(
                stage, feats, coords, shape, conv_caches[idx]
            )
            if idx < num_levels - 1:
                skips.append((feats, coords, shape))
                feats, coords, shape, p_cache = self.downsample_blocks[idx](
                    feats, coords, shape
                )
                down_caches.append(p_cache)
        return feats, coords, shape, conv_caches, down_caches, skips

    def _decode_levels(
        self,
        feats: torch.Tensor,
        down_caches: list[PoolCache],
        skips: list[tuple[torch.Tensor, torch.Tensor, torch.Size]],
        conv_caches: list[NeighborCache | None],
    ) -> torch.Tensor:
        num_levels = len(self.down_stages)
        for idx, (up_block, stage) in enumerate(
            zip(self.upsample_blocks, self.up_stages)
        ):
            tgt = num_levels - 2 - idx
            skip_feats, skip_coords, skip_shape = skips[tgt]
            feats, coords, shape = up_block(
                feats, skip_coords, skip_shape, down_caches[tgt]
            )
            feats = feats + skip_feats
            feats, conv_caches[tgt] = self._run_stage(
                stage, feats, coords, shape, conv_caches[tgt]
            )
        return cast(torch.Tensor, self.out_proj(feats))

    def forward(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: torch.Size,
        encoder_feature: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse 3D U-Net refinement over active voxel coordinates."""
        if (
            int(shape[1])
            != int(encoder_feature.shape[2]) * self.encoder_downsample
            or int(shape[2])
            != int(encoder_feature.shape[3]) * self.encoder_downsample
        ):
            raise ValueError("Sparse shape and encoder_feature stride mismatch")

        feats = self.input_proj(feats)
        shape = torch.Size([*shape[:4], int(feats.shape[-1])])
        feats, coords, shape, conv_caches, down_caches, skips = (
            self._encode_levels(feats, coords, shape)
        )
        enc_sampled = self._sample_encoder_feature(encoder_feature, coords)
        enc_proj = self.encoder_fuse(enc_sampled)
        feats = self.fuse_proj(torch.cat([feats, enc_proj], dim=-1))
        feats, conv_caches[-1] = self._run_stage(
            self.bottleneck_stage, feats, coords, shape, conv_caches[-1]
        )
        return self._decode_levels(feats, down_caches, skips, conv_caches)


@dataclass(frozen=True)
class MoGe3InferOptions:
    """Inference options for ``MoGe3Model.infer``.

    Attributes:
        num_tokens: Optional ViT base token count override.
        resolution_level: Resolution tier in ``[0, 9]`` when ``num_tokens`` is
            unset.
        force_projection: Recompute 3D points from projected depth and
            intrinsics.
        apply_mask: Mask invalid pixels with ``inf`` / zeros when ``True``.
        fov_x: Optional known horizontal camera FoV in degrees.
        refine_steps: Number of sparse 3D U-Net refinement iterations.
        use_fp16: Enable CUDA FP16 autocast for the 2D backbone and heads.
    """

    num_tokens: int | None = None
    resolution_level: int = 9
    force_projection: bool = True
    apply_mask: bool = True
    fov_x: float | None = None
    refine_steps: int = 3
    use_fp16: bool = False


def _run_conv_stack_fp32_out(
    stack: nn.Module,
    in_features: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Run ``ConvStack`` while forcing its final output projection to FP32."""
    if not (
        hasattr(stack, "input_blocks")
        and hasattr(stack, "res_blocks")
        and hasattr(stack, "output_blocks")
        and hasattr(stack, "resamplers")
    ):
        return cast(list[torch.Tensor], stack(in_features))

    stack_mod: Any = stack  # ConvStack from untyped moge dependency.
    out_features: list[torch.Tensor] = []
    num_blocks = len(stack_mod.res_blocks)
    x: torch.Tensor | None = None
    for idx in range(num_blocks):
        feat = stack_mod.input_blocks[idx](in_features[idx])
        if idx == 0:
            x = feat
        elif feat is not None and x is not None:
            x = x + feat
        assert x is not None
        x = stack_mod.res_blocks[idx](x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out_features.append(stack_mod.output_blocks[idx](x.float()))
        if idx < num_blocks - 1:
            x = stack_mod.resamplers[idx](x)
    return out_features


def _resize_map(
    tensor: torch.Tensor,
    target_hw: tuple[int, int],
    *,
    channel_last: bool = False,
) -> torch.Tensor:
    """Bilinearly resize a spatial tensor to ``target_hw``."""
    work = tensor.movedim(-1, -3) if channel_last else tensor
    resized = F.interpolate(
        work,
        target_hw,
        mode="bilinear",
        align_corners=False,
        antialias=False,
    )
    return cast(torch.Tensor, resized.movedim(-3, -1 if channel_last else -3))


def _extract_base_config(config: dict[str, Any]) -> dict[str, Any]:
    """Extract ``MoGeModelV2`` kwargs from a MoGe-3 ``model_config`` dict."""
    keys = (
        "encoder",
        "neck",
        "points_head",
        "mask_head",
        "normal_head",
        "scale_head",
        "num_tokens_range",
    )
    base_cfg: dict[str, Any] = {
        key: config[key] for key in keys if key in config
    }
    base_cfg["remap_output"] = "exp"
    return base_cfg


class MoGe3Model(nn.Module):
    """MoGe-3 model pairing a MoGe-2 2D backbone with ``Sparse3DUNet``."""

    def __init__(
        self,
        base: nn.Module,
        refiner: Sparse3DUNet | None,
        refiner_depth_resolution: float = 256.0,
    ) -> None:
        """Wrap an initialized base model and optional sparse 3D refiner."""
        super().__init__()
        self.base = base
        self._base_any: Any = base  # MoGeModelV2 lacks stubs in strict mypy.
        self.refiner = refiner
        self.refiner_depth_resolution = float(refiner_depth_resolution)

    @property
    def device(self) -> torch.device:
        """Return the device of the first model parameter."""
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the first model parameter."""
        return next(self.parameters()).dtype

    @classmethod
    def _build_refiner(
        cls,
        config: dict[str, Any],
        state: dict[str, torch.Tensor],
    ) -> Sparse3DUNet | None:
        raw_cfg = config.get("refiner")
        if raw_cfg is None:
            return None
        refiner = Sparse3DUNet(
            SparseUNetConfig.from_dict(cast(dict[str, Any], raw_cfg))
        )
        refiner_state = {
            k.removeprefix("refiner."): v
            for k, v in state.items()
            if k.startswith("refiner.")
        }
        refiner.load_state_dict(refiner_state, strict=True)
        return refiner

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        **hf_kwargs: Any,
    ) -> MoGe3Model:
        """Load ``microsoft/moge-3-vitl`` checkpoint strictly on CPU."""
        local_path = Path(pretrained_model_name_or_path)
        ckpt_path = (
            str(local_path)
            if local_path.exists()
            else hf_hub_download(
                repo_id=str(pretrained_model_name_or_path),
                repo_type="model",
                filename="model.pt",
                **hf_kwargs,
            )
        )
        checkpoint = torch.load(
            ckpt_path, map_location="cpu", weights_only=True
        )
        config = cast(dict[str, Any], checkpoint["model_config"])
        state = cast(dict[str, torch.Tensor], checkpoint["model"])
        base = MoGeModelV2(**_extract_base_config(config))
        base_state = {
            k: v for k, v in state.items() if not k.startswith("refiner.")
        }
        base.load_state_dict(base_state, strict=True)
        refiner = cls._build_refiner(config, state)
        depth_res = float(config.get("refiner_depth_resolution", 256.0))
        model = cls(base, refiner, refiner_depth_resolution=depth_res)
        model.eval()
        return model

    def voxelize(
        self, point_coord: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size, torch.Tensor]:
        """Quantize ``[B, H, W, 3]`` ``(x/z, y/z, logz)`` into sparse voxels.

        Always executes in FP32 so ``1 / refiner_depth_resolution`` binning
        never collapses or jitters under FP16 autocast.
        """
        if point_coord.ndim != 4 or point_coord.shape[-1] != 3:
            raise ValueError(
                f"point_coord must be [B, H, W, 3], got {point_coord.shape}"
            )
        coord_f32 = point_coord.float()
        bsz, height, width, _ = coord_f32.shape
        dev = coord_f32.device

        logz = coord_f32[..., 2]
        zq = torch.round(logz * self.refiner_depth_resolution).long()
        z_idx = zq - zq.amin(dim=(1, 2), keepdim=True)
        z_extent = int(z_idx.amax().item()) + 1

        b_g, i_g, j_g = torch.meshgrid(
            torch.arange(bsz, device=dev, dtype=torch.long),
            torch.arange(height, device=dev, dtype=torch.long),
            torch.arange(width, device=dev, dtype=torch.long),
            indexing="ij",
        )
        coords = (
            torch.stack([b_g, i_g, j_g, z_idx], dim=-1)
            .reshape(-1, 4)
            .to(torch.int32)
        )
        feats = coord_f32.reshape(-1, 3)
        shape = torch.Size([bsz, height, width, z_extent, int(feats.shape[-1])])
        return feats, coords, shape, logz

    def _refine_logz(
        self,
        point_coord: torch.Tensor,
        encoder_feature: torch.Tensor,
    ) -> torch.Tensor:
        assert self.refiner is not None
        bsz, height, width, _ = point_coord.shape
        feats, coords, shape, logz = self.voxelize(point_coord)
        delta = self.refiner(feats, coords, shape, encoder_feature)
        return cast(
            torch.Tensor,
            logz + delta.float().squeeze(-1).reshape(bsz, height, width),
        )

    def _encode_uv_pyramid(
        self,
        image: torch.Tensor,
        num_tokens: int,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        bsz, _, img_h, img_w = image.shape
        aspect = img_w / img_h
        base_h = max(1, round((num_tokens / aspect) ** 0.5))
        base_w = max(1, round((num_tokens * aspect) ** 0.5))
        feat0, cls_token = self._base_any.encoder(
            image, base_h, base_w, return_class_token=True
        )
        pyramid: list[torch.Tensor] = []
        for level in range(5):
            uv = normalized_view_plane_uv(
                width=base_w * (2**level),
                height=base_h * (2**level),
                aspect_ratio=aspect,
                dtype=image.dtype,
                device=image.device,
            )
            uv_b = uv.permute(2, 0, 1).unsqueeze(0).expand(bsz, -1, -1, -1)
            pyramid.append(
                torch.cat([feat0, uv_b], dim=1) if level == 0 else uv_b
            )
        return pyramid, cast(torch.Tensor, cls_token)

    def _refine_coords(
        self,
        raw_coord: torch.Tensor,
        refiner_feat: torch.Tensor,
        refine_steps: int,
    ) -> torch.Tensor:
        current_coord = raw_coord.permute(0, 2, 3, 1).float()
        detached_feat = refiner_feat.detach()
        for _ in range(refine_steps):
            refined_logz = self._refine_logz(
                current_coord.detach(), detached_feat
            )
            current_coord = torch.cat(
                [current_coord[..., :2], refined_logz.unsqueeze(-1)], dim=-1
            )
        return current_coord

    def forward(
        self,
        image: torch.Tensor,
        num_tokens: int,
        refine_steps: int = 3,
    ) -> dict[str, torch.Tensor]:
        """Run MoGe-3 base backbone, heads, and sparse 3D refinement."""
        if refine_steps < 0:
            raise ValueError(f"refine_steps must be >= 0, got {refine_steps}")
        if refine_steps > 0 and self.refiner is None:
            raise ValueError("Refiner is not enabled but refine_steps > 0.")

        img_h, img_w = int(image.shape[2]), int(image.shape[3])
        pyramid, cls_token = self._encode_uv_pyramid(image, num_tokens)
        neck_features = cast(list[torch.Tensor], self._base_any.neck(pyramid))
        raw_coord = _run_conv_stack_fp32_out(
            self._base_any.points_head, neck_features
        )[-1]
        normal = _run_conv_stack_fp32_out(
            self._base_any.normal_head, neck_features
        )[-1]
        mask = cast(
            list[torch.Tensor], self._base_any.mask_head(neck_features)
        )[-1]
        metric_scale = cast(torch.Tensor, self._base_any.scale_head(cls_token))

        current_coord = self._refine_coords(raw_coord, pyramid[0], refine_steps)
        coord_hw = _resize_map(current_coord, (img_h, img_w), channel_last=True)
        points = cast(torch.Tensor, self._base_any._remap_points(coord_hw))
        normal_hw = F.normalize(
            _resize_map(normal, (img_h, img_w)).permute(0, 2, 3, 1), dim=-1
        )
        mask_hw = _resize_map(mask, (img_h, img_w)).squeeze(1).sigmoid()
        return {
            "points": points,
            "normal": normal_hw,
            "mask": mask_hw,
            "metric_scale": metric_scale.squeeze(1).exp(),
        }

    @staticmethod
    def _resolve_focal_shift(
        affine_pts: torch.Tensor,
        mask_binary: torch.Tensor,
        aspect_ratio: float,
        fov_x: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if fov_x is None:
            focal, shift = recover_focal_shift(affine_pts, mask_binary)
            return cast(torch.Tensor, focal), cast(torch.Tensor, shift)
        fov_rad = torch.deg2rad(
            torch.as_tensor(
                fov_x, device=affine_pts.device, dtype=torch.float32
            )
            / 2.0
        )
        diag = (1.0 + aspect_ratio**2) ** 0.5
        focal_t = aspect_ratio / diag / torch.tan(fov_rad)
        focal = focal_t.reshape(1).expand(affine_pts.shape[0])
        _, shift = recover_focal_shift(affine_pts, mask_binary, focal=focal)
        return cast(torch.Tensor, focal), cast(torch.Tensor, shift)

    @staticmethod
    def _apply_output_mask(
        points: torch.Tensor,
        depth: torch.Tensor,
        normal: torch.Tensor,
        mask_binary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.where(mask_binary[..., None], points, torch.inf),
            torch.where(mask_binary, depth, torch.inf),
            torch.where(
                mask_binary[..., None], normal, torch.zeros_like(normal)
            ),
        )

    def _recover_camera_outputs(
        self,
        raw: dict[str, torch.Tensor],
        aspect_ratio: float,
        options: MoGe3InferOptions,
    ) -> dict[str, torch.Tensor]:
        affine_pts = raw["points"].float()
        normal = raw["normal"].float()
        mask_binary = raw["mask"].float() > 0.5
        metric_scale = raw["metric_scale"].float()

        focal, shift = self._resolve_focal_shift(
            affine_pts, mask_binary, aspect_ratio, options.fov_x
        )
        diag = (1.0 + aspect_ratio**2) ** 0.5
        fx, fy = focal / 2.0 * diag / aspect_ratio, focal / 2.0 * diag
        half = torch.tensor(0.5, device=affine_pts.device, dtype=torch.float32)
        intrinsics = utils3d.pt.intrinsics_from_focal_center(fx, fy, half, half)

        points = affine_pts.clone()
        points[..., 2] += shift[..., None, None]
        depth = points[..., 2].clone()
        if options.force_projection:
            points = utils3d.pt.depth_map_to_point_map(
                depth, intrinsics=intrinsics
            )
        points = points * metric_scale[:, None, None, None]
        depth = depth * metric_scale[:, None, None]
        mask_binary = mask_binary & (depth > 0)
        if options.apply_mask:
            points, depth, normal = self._apply_output_mask(
                points, depth, normal, mask_binary
            )
        return {
            "points": points,
            "intrinsics": intrinsics,
            "depth": depth,
            "mask": mask_binary,
            "normal": normal,
        }

    def _resolve_num_tokens(self, options: MoGe3InferOptions) -> int:
        if options.num_tokens is not None:
            return options.num_tokens
        tok_range = cast(list[int], self._base_any.num_tokens_range)
        min_tok, max_tok = int(tok_range[0]), int(tok_range[1])
        return int(
            min_tok + (options.resolution_level / 9.0) * (max_tok - min_tok)
        )

    @torch.inference_mode()
    def infer(
        self,
        image: torch.Tensor,
        options: MoGe3InferOptions | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run user-friendly MoGe-3 inference returning metric points/normals.

        Args:
            image: Input image tensor of shape ``(3, H, W)`` or ``(B, 3, H, W)``
                normalized to ``[0.0, 1.0]``.
            options: Inference and refinement options.

        Returns:
            Dictionary containing ``points``, ``intrinsics``, ``depth``,
            ``mask``, and ``normal`` tensors.
        """
        opts = options or MoGe3InferOptions()
        omit_batch = image.dim() == 3
        work = image.unsqueeze(0) if omit_batch else image
        work = work.to(dtype=self.dtype, device=self.device)
        aspect_ratio = int(work.shape[-1]) / int(work.shape[-2])
        num_tokens = self._resolve_num_tokens(opts)

        use_amp = opts.use_fp16 and self.dtype != torch.float16
        amp_ctx = (
            torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=True,
            )
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            raw = self.forward(work, num_tokens, refine_steps=opts.refine_steps)
        with torch.autocast(device_type=self.device.type, enabled=False):
            out = self._recover_camera_outputs(raw, aspect_ratio, opts)
        return {k: v.squeeze(0) for k, v in out.items()} if omit_batch else out
