"""Pure-PyTorch Point Transformer V3 (Sonata) backbone for LHM++."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.layered.sam3d_sparse import (
    SparseSubmanifoldConv3d,
    SparseTensor,
)


def _z_order_lut(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Build 8-bit Z-order bit-interleaving lookup tables on ``device``."""
    r256 = torch.arange(256, dtype=torch.int64, device=device)
    ex = torch.zeros_like(r256)
    ey = torch.zeros_like(r256)
    ez = torch.zeros_like(r256)
    for bit in range(8):
        mask = 1 << bit
        ex = ex | ((r256 & mask) << (2 * bit + 2))
        ey = ey | ((r256 & mask) << (2 * bit + 1))
        ez = ez | ((r256 & mask) << (2 * bit + 0))
    return ex, ey, ez


_Z_LUT_CACHE: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def _get_z_lut(device: torch.device) -> tuple[torch.Tensor, ...]:
    if device not in _Z_LUT_CACHE:
        _Z_LUT_CACHE[device] = _z_order_lut(device)
    return _Z_LUT_CACHE[device]


def encode_z_order(
    grid_coord: torch.Tensor,
    depth: int = 16,
) -> torch.Tensor:
    """Encode ``(N, 3)`` integer voxel coordinates into 3D Z-order codes."""
    ex, ey, ez = _get_z_lut(grid_coord.device)
    x = grid_coord[:, 0].to(torch.int64)
    y = grid_coord[:, 1].to(torch.int64)
    z = grid_coord[:, 2].to(torch.int64)
    mask = 255 if depth > 8 else (1 << depth) - 1
    code = ex[x & mask] | ey[y & mask] | ez[z & mask]
    if depth > 8:
        hi_mask = (1 << (depth - 8)) - 1
        hi = ex[(x >> 8) & hi_mask] | ey[(y >> 8) & hi_mask]
        hi = hi | ez[(z >> 8) & hi_mask]
        code = (hi << 24) | code
    return code


def _gray_to_binary(gray: torch.Tensor) -> torch.Tensor:
    """Convert a ``(N, B)`` uint8 Gray-code bit tensor back to binary."""
    bits = int(gray.shape[-1])
    shift = 1 << ((bits - 1).bit_length() - 1) if bits > 1 else 0
    out = gray
    while shift > 0:
        shifted = F.pad(out[..., :-shift], (shift, 0), value=0)
        out = torch.bitwise_xor(out, shifted)
        shift //= 2
    return out


def _hilbert_step(gray: torch.Tensor, bit: int, dim: int) -> None:
    """In-place Skilling inverse-gray transform step for one (bit, dim)."""
    mask = gray[:, dim, bit : bit + 1]
    tail0 = gray[:, 0, bit + 1 :]
    taild = gray[:, dim, bit + 1 :]
    gray[:, 0, bit + 1 :] = torch.bitwise_xor(tail0, mask)
    inv_mask = 1 - mask
    to_flip = torch.bitwise_and(
        inv_mask, torch.bitwise_xor(gray[:, 0, bit + 1 :], taild)
    )
    gray[:, dim, bit + 1 :] = torch.bitwise_xor(taild, to_flip)
    gray[:, 0, bit + 1 :] = torch.bitwise_xor(gray[:, 0, bit + 1 :], to_flip)


def _unpack_coord_bits(
    grid_coord: torch.Tensor,
    num_bits: int,
) -> torch.Tensor:
    """Unpack ``(N, 3)`` integer coords to ``(N, 3, num_bits)`` uint8 bits."""
    shifts = torch.arange(
        num_bits - 1, -1, -1, dtype=torch.int64, device=grid_coord.device
    )
    coords = grid_coord.to(torch.int64).unsqueeze(-1)
    return ((coords >> shifts) & 1).to(torch.uint8)


def encode_hilbert(
    grid_coord: torch.Tensor,
    depth: int = 16,
) -> torch.Tensor:
    """Encode ``(N, 3)`` integer voxel coords into 3D Hilbert curve codes."""
    if 3 * depth > 63:
        raise ValueError(f"Hilbert depth {depth} overflows signed int64")
    gray = _unpack_coord_bits(grid_coord, depth)
    for bit in range(depth):
        for dim in range(3):
            _hilbert_step(gray, bit, dim)
    flat = gray.permute(0, 2, 1).reshape(grid_coord.shape[0], 3 * depth)
    hh_bin = _gray_to_binary(flat)
    n_bits = 3 * depth
    weights = 1 << torch.arange(
        n_bits - 1, -1, -1, dtype=torch.int64, device=grid_coord.device
    )
    res: torch.Tensor = (hh_bin.to(torch.int64) * weights).sum(dim=-1)
    return res


@torch.inference_mode()
def encode_point_order(
    grid_coord: torch.Tensor,
    batch: torch.Tensor,
    depth: int,
    order: str,
) -> torch.Tensor:
    """Compute batched serialization key for a given space-filling order."""
    if order == "z":
        code = encode_z_order(grid_coord, depth=depth)
    elif order == "z-trans":
        code = encode_z_order(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = encode_hilbert(grid_coord, depth=depth)
    elif order == "hilbert-trans":
        code = encode_hilbert(grid_coord[:, [1, 0, 2]], depth=depth)
    else:
        raise ValueError(f"Unsupported serialization order: {order}")
    return (batch.to(torch.int64) << (depth * 3)) | code


@dataclass
class SonataPoint:
    """Pure-PyTorch counterpart of Sonata's ``Point`` container."""

    coord: torch.Tensor
    grid_coord: torch.Tensor
    feat: torch.Tensor
    batch: torch.Tensor
    offset: torch.Tensor
    order: tuple[str, ...] = ("z", "z-trans", "hilbert", "hilbert-trans")
    serialized_code: torch.Tensor | None = None
    serialized_order: torch.Tensor | None = None
    serialized_inverse: torch.Tensor | None = None
    mm_order: torch.Tensor | None = None
    mm_inverse: torch.Tensor | None = None
    sparse_shape: tuple[int, int, int] | None = None
    sparse_conv_feat: SparseTensor | None = None
    pooling_inverse: torch.Tensor | None = None
    pooling_parent: SonataPoint | None = None
    inverse: torch.Tensor | None = None
    pad_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )

    def serialize(self, order: tuple[str, ...] | None = None) -> None:
        """Compute space-filling curve orderings and inverse permutations."""
        active_order = order or self.order
        self.order = active_order
        depth = max(1, int(self.grid_coord.max().item() + 1).bit_length())
        if depth > 16 or depth * 3 + len(self.offset).bit_length() > 63:
            raise ValueError(f"Invalid serialization depth: {depth}")
        codes = torch.stack(
            [
                encode_point_order(self.grid_coord, self.batch, depth, name)
                for name in active_order
            ]
        )
        sort_order = torch.argsort(codes, dim=1)
        idx_src = (
            torch.arange(codes.shape[1], dtype=torch.int64, device=codes.device)
            .unsqueeze(0)
            .expand(codes.shape[0], -1)
        )
        inv = torch.zeros_like(sort_order).scatter_(1, sort_order, idx_src)
        self.serialized_code = codes
        self.serialized_order = sort_order
        self.serialized_inverse = inv
        self.mm_order = (
            sort_order[2] if sort_order.shape[0] > 2 else sort_order[0]
        )
        self.mm_inverse = inv[2] if inv.shape[0] > 2 else inv[0]

    def sparsify(self, pad: int = 96) -> None:
        """Build pure-PyTorch ``SparseTensor`` for active-site 3D convs."""
        if self.sparse_shape is None:
            mx = torch.max(self.grid_coord, dim=0).values + pad
            self.sparse_shape = (int(mx[0]), int(mx[1]), int(mx[2]))
        coords = torch.cat(
            [
                self.batch.to(torch.int32).unsqueeze(-1),
                self.grid_coord.to(torch.int32),
            ],
            dim=1,
        ).contiguous()
        self.sparse_conv_feat = SparseTensor(
            feats=self.feat,
            coords=coords,
            spatial_shape=self.sparse_shape,
        )

    def update_feat(self, new_feat: torch.Tensor) -> None:
        """Replace both point features and backing sparse tensor features."""
        self.feat = new_feat
        if self.sparse_conv_feat is not None:
            self.sparse_conv_feat = self.sparse_conv_feat.replace(new_feat)


def _offset_to_bincount(offset: torch.Tensor) -> torch.Tensor:
    padded = F.pad(offset, (1, 0), value=0)
    return torch.diff(padded)


def _build_patch_pad(
    offset: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute repeat-padded indices and unpad inverse for fixed patches."""
    bincount = _offset_to_bincount(offset)
    chunks = torch.div(
        bincount + patch_size - 1, patch_size, rounding_mode="trunc"
    )
    padded_counts = torch.where(
        bincount > patch_size, chunks * patch_size, bincount
    )
    raw_off = F.pad(offset, (1, 0), value=0)
    pad_off = F.pad(torch.cumsum(padded_counts, dim=0), (1, 0), value=0)
    pad = torch.arange(int(pad_off[-1]), device=offset.device)
    unpad = torch.arange(int(raw_off[-1]), device=offset.device)
    for i in range(len(offset)):
        s_raw, e_raw = int(raw_off[i]), int(raw_off[i + 1])
        s_pad, e_pad = int(pad_off[i]), int(pad_off[i + 1])
        unpad[s_raw:e_raw] += s_pad - s_raw
        rem = int(bincount[i] % patch_size)
        if int(bincount[i]) != int(padded_counts[i]) and rem > 0:
            src_s = e_pad - 2 * patch_size + rem
            src_e = e_pad - patch_size
            dst_s = e_pad - patch_size + rem
            pad[dst_s:e_pad] = pad[src_s:src_e]
        pad[s_pad:e_pad] -= s_pad - s_raw
    return pad, unpad


def _preprocess_pv_points(
    neutral_coords: torch.Tensor,
    neutral_normals: torch.Tensor,
    grid_size: float = 0.01,
) -> SonataPoint:
    """Voxel-deduplicate canonical query points (matches ``transform.default``)."""
    coords = neutral_coords[0] if neutral_coords.ndim == 3 else neutral_coords
    normals = (
        neutral_normals[0] if neutral_normals.ndim == 3 else neutral_normals
    )
    x_min, y_min, z_min = coords.min(dim=0).values
    x_max, y_max, _ = coords.max(dim=0).values
    shift = torch.stack([(x_min + x_max) * 0.5, (y_min + y_max) * 0.5, z_min])
    shifted = coords - shift
    min_c = shifted.min(dim=0).values
    grid_raw = torch.floor((shifted - min_c) / grid_size).to(torch.int64)
    uniq_grid, inverse = torch.unique(
        grid_raw, sorted=False, return_inverse=True, dim=0
    )
    n_vox = int(uniq_grid.shape[0])
    rep_idx = torch.full(
        (n_vox,), shifted.shape[0], device=shifted.device, dtype=torch.int64
    )
    pos_idx = torch.arange(
        shifted.shape[0], device=shifted.device, dtype=torch.int64
    )
    rep_idx.scatter_reduce_(0, inverse, pos_idx, reduce="amin")
    v_coord = shifted[rep_idx]
    v_normal = normals[rep_idx]
    v_grid = uniq_grid.to(torch.int32)
    batch = torch.zeros(n_vox, dtype=torch.int64, device=shifted.device)
    offset = torch.tensor([n_vox], dtype=torch.int64, device=shifted.device)
    feat = torch.cat([v_coord.float(), v_normal.float()], dim=1)
    return SonataPoint(
        coord=v_coord,
        grid_coord=v_grid,
        feat=feat,
        batch=batch,
        offset=offset,
        inverse=inverse,
    )


class SerializedAttention(nn.Module):
    """Multi-head self-attention over space-filling serialized patches."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        qkv_bias: bool = True,
        order_index: int = 0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.patch_size_max = patch_size
        self.order_index = order_index
        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Apply serialized patch attention via native SDPA."""
        assert point.serialized_order is not None
        assert point.serialized_inverse is not None
        min_count = int(_offset_to_bincount(point.offset).min().item())
        k_size = min(min_count, self.patch_size_max)
        if k_size not in point.pad_cache:
            point.pad_cache[k_size] = _build_patch_pad(point.offset, k_size)
        pad, unpad = point.pad_cache[k_size]
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]
        qkv = self.qkv(point.feat)[order]
        qkv = qkv.reshape(-1, k_size, 3, self.num_heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        feat = out.transpose(1, 2).reshape(-1, self.channels)[inverse]
        point.feat = self.proj(feat)
        return point


class SonataMLP(nn.Module):
    """Two-layer GELU feed-forward network matching Sonata checkpoint keys."""

    def __init__(self, channels: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run feed-forward MLP."""
        out: torch.Tensor = self.fc2(self.act(self.fc1(x)))
        return out


class SonataCPE(nn.Module):
    """Conditional positional encoding: SubMConv3d -> Linear -> LayerNorm."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = SparseSubmanifoldConv3d(
            channels, channels, kernel_size=3, bias=True
        )
        self.linear = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Apply sparse 3D conv positional encoding to active voxels."""
        assert point.sparse_conv_feat is not None
        sp = self.conv(point.sparse_conv_feat)
        point.sparse_conv_feat = sp
        point.feat = self.norm(self.linear(sp.feats))
        return point


class SonataBlock(nn.Module):
    """Single Point Transformer V3 block with CPE, attention, and MLP."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        mlp_ratio: float = 4.0,
        order_index: int = 0,
    ) -> None:
        super().__init__()
        self.cpe = SonataCPE(channels)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = SerializedAttention(
            channels=channels,
            num_heads=num_heads,
            patch_size=patch_size,
            order_index=order_index,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = SonataMLP(channels, mlp_ratio=mlp_ratio)

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Run CPE + pre-norm attention + pre-norm MLP with residuals."""
        shortcut = point.feat
        point = self.cpe(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        point.feat = self.norm1(point.feat)
        point = self.attn(point)
        point.feat = shortcut + point.feat
        shortcut = point.feat
        point.feat = self.mlp(self.norm2(point.feat))
        point.update_feat(shortcut + point.feat)
        return point


class GridPooling(nn.Module):
    """Voxel-strided max pooling replacing ``torch_scatter.segment_csr``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.proj = nn.Linear(in_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Downsample active voxels by ``stride`` with max-pooled features."""
        grid_s = torch.div(
            point.grid_coord.to(torch.int64),
            self.stride,
            rounding_mode="trunc",
        )
        packed = grid_s | (point.batch.view(-1, 1) << 48)
        uniq, cluster, counts = torch.unique(
            packed,
            sorted=True,
            return_inverse=True,
            return_counts=True,
            dim=0,
        )
        n_out = int(uniq.shape[0])
        out_grid = (uniq & ((1 << 48) - 1)).to(torch.int32)
        proj_feat = self.proj(point.feat)
        c_dim = int(proj_feat.shape[-1])
        idx_f = cluster.unsqueeze(-1).expand(-1, c_dim)
        pooled = torch.full(
            (n_out, c_dim),
            float("-inf"),
            dtype=proj_feat.dtype,
            device=proj_feat.device,
        )
        pooled.scatter_reduce_(
            0, idx_f, proj_feat, reduce="amax", include_self=False
        )
        pooled = self.act(self.norm(pooled))
        idx_c = cluster.unsqueeze(-1).expand(-1, 3)
        coord_sum = torch.zeros(
            (n_out, 3), dtype=point.coord.dtype, device=point.coord.device
        )
        coord_sum.index_add_(0, cluster, point.coord)
        coord_mean = coord_sum / counts.unsqueeze(-1).to(point.coord.dtype)
        batch_out = torch.zeros(
            n_out, dtype=torch.int64, device=point.batch.device
        )
        batch_out.scatter_(0, cluster, point.batch)
        del idx_c
        out_point = SonataPoint(
            coord=coord_mean,
            grid_coord=out_grid,
            feat=pooled,
            batch=batch_out,
            offset=torch.tensor(
                [n_out], dtype=torch.int64, device=point.batch.device
            ),
            order=point.order,
            pooling_inverse=cluster,
            pooling_parent=point,
        )
        out_point.serialize(point.order)
        out_point.sparsify()
        return out_point


class GridUnpooling(nn.Module):
    """Residual skip-fusion upsampling back to parent voxel resolution."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)
        self.proj_norm = nn.LayerNorm(out_channels)
        self.proj_act = nn.GELU()
        self.proj_skip = nn.Linear(skip_channels, out_channels)
        self.skip_norm = nn.LayerNorm(out_channels)
        self.skip_act = nn.GELU()

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Fuse coarse features with encoder skip features on parent grid."""
        assert point.pooling_parent is not None
        assert point.pooling_inverse is not None
        parent = point.pooling_parent
        point.pooling_parent = None
        skip_f = self.skip_act(self.skip_norm(self.proj_skip(parent.feat)))
        up_f = self.proj_act(self.proj_norm(self.proj(point.feat)))
        parent.update_feat(skip_f + up_f[point.pooling_inverse])
        return parent


class SonataStage(nn.Module):
    """One encoder or decoder stage (optional down/up + blocks)."""

    def __init__(
        self,
        blocks: list[SonataBlock],
        down: GridPooling | None = None,
        up: GridUnpooling | None = None,
    ) -> None:
        super().__init__()
        self.down = down
        self.up = up
        self.blocks = nn.ModuleList(blocks)

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Execute optional resampling followed by stage transformer blocks."""
        if self.down is not None:
            point = self.down(point)
        if self.up is not None:
            point = self.up(point)
        for blk in self.blocks:
            point = blk(point)
        return point


@dataclass(frozen=True)
class PointBackboneConfig:
    """Configuration for the Sonata Point Transformer V3 backbone."""

    in_channels: int = 6
    order: tuple[str, ...] = ("z", "z-trans", "hilbert", "hilbert-trans")
    stride: tuple[int, ...] = (1, 2, 2)
    enc_channels: tuple[int, ...] = (64, 128, 256, 512)
    enc_depths: tuple[int, ...] = (4, 4, 4, 4)
    enc_num_head: tuple[int, ...] = (4, 8, 16, 16)
    enc_patch_size: tuple[int, ...] = (4096, 4096, 2048, 1024)
    dec_channels: tuple[int, ...] = (128, 256, 512)
    dec_depths: tuple[int, ...] = (4, 4, 4)
    dec_num_head: tuple[int, ...] = (16, 16, 16)
    dec_patch_size: tuple[int, ...] = (4096, 4096, 2048)
    mlp_ratio: float = 4.0


class PointEmbeddingStem(nn.Module):
    """Initial Linear -> LayerNorm -> GELU embedding over 6-D point inputs."""

    def __init__(self, in_channels: int, embed_channels: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_channels, embed_channels)
        self.norm = nn.LayerNorm(embed_channels)
        self.act = nn.GELU()

    def forward(self, point: SonataPoint) -> SonataPoint:
        """Embed input ``(coord, normal)`` features."""
        point.feat = self.act(self.norm(self.linear(point.feat)))
        return point


class SonataPTv3(nn.Module):
    """Pure-PyTorch Sonata Point Transformer V3 encoder-decoder."""

    def __init__(self, cfg: PointBackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = PointEmbeddingStem(
            cfg.in_channels, cfg.enc_channels[0]
        )
        self.enc = nn.ModuleList(self._build_encoder(cfg))
        self.dec = nn.ModuleList(self._build_decoder(cfg))

    @staticmethod
    def _build_encoder(cfg: PointBackboneConfig) -> list[SonataStage]:
        stages: list[SonataStage] = []
        n_stages = len(cfg.enc_depths)
        for s in range(n_stages):
            down = (
                GridPooling(
                    cfg.enc_channels[s - 1],
                    cfg.enc_channels[s],
                    stride=cfg.stride[s - 1],
                )
                if s > 0
                else None
            )
            blocks = [
                SonataBlock(
                    channels=cfg.enc_channels[s],
                    num_heads=cfg.enc_num_head[s],
                    patch_size=cfg.enc_patch_size[s],
                    mlp_ratio=cfg.mlp_ratio,
                    order_index=i % len(cfg.order),
                )
                for i in range(cfg.enc_depths[s])
            ]
            stages.append(SonataStage(blocks=blocks, down=down))
        return stages

    @staticmethod
    def _build_decoder(cfg: PointBackboneConfig) -> list[SonataStage]:
        stages: list[SonataStage] = []
        n_stages = len(cfg.enc_depths)
        dec_ch = (*cfg.dec_channels, cfg.enc_channels[-1])
        for s in reversed(range(n_stages - 1)):
            up = GridUnpooling(
                in_channels=dec_ch[s + 1],
                skip_channels=cfg.enc_channels[s],
                out_channels=dec_ch[s],
            )
            blocks = [
                SonataBlock(
                    channels=dec_ch[s],
                    num_heads=cfg.dec_num_head[s],
                    patch_size=cfg.dec_patch_size[s],
                    mlp_ratio=cfg.mlp_ratio,
                    order_index=i % len(cfg.order),
                )
                for i in range(cfg.dec_depths[s])
            ]
            stages.append(SonataStage(blocks=blocks, up=up))
        return stages

    def prepare_points(
        self,
        neutral_coords: torch.Tensor,
        neutral_normals: torch.Tensor,
    ) -> SonataPoint:
        """Voxelize, embed, serialize, and sparsify query points."""
        point = _preprocess_pv_points(neutral_coords, neutral_normals)
        embedded: SonataPoint = self.embedding(point)
        embedded.serialize(self.cfg.order)
        embedded.sparsify()
        return embedded
