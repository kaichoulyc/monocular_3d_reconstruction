"""Pure-PyTorch SAM 3D neural architectures, embedders, and pose decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.moge3 import build_neighbor_cache
from splat_studio.layered.sam3d_sparse import (
    SparseTensor,
    _apply_submanifold_taps,
    _pack_coords_3d,
    _unpack_keys_3d,
    rotation_6d_to_matrix,
)

# SH degree-0 normalization constant matching 3DGS / PlenOctrees.
_SH_C0 = 0.28209479177387814
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19)

ROTATION_6D_MEAN = torch.tensor(
    [
        -0.06366084883674913,
        0.008438224692279752,
        0.00017084786438302483,
        0.0007126610473540038,
        -0.0030916726538816417,
        0.5166093753457688,
    ],
    dtype=torch.float32,
)
ROTATION_6D_STD = torch.tensor(
    [
        0.6656971967514863,
        0.6787012271867754,
        0.30345010594844524,
        0.4394504420678794,
        0.39817973931717104,
        0.6176286868761914,
    ],
    dtype=torch.float32,
)


def _cfg_dict(raw: Any) -> dict[str, Any]:
    """Validate and narrow dynamic YAML config objects to a string-key dict."""
    if not isinstance(raw, dict):
        raise TypeError(f"Expected config mapping, got {type(raw).__name__}")
    return cast(dict[str, Any], raw)


@dataclass(frozen=True)
class DinoViTConfig:
    """Configuration for pure-PyTorch DINOv2 ViT with register tokens."""

    img_size: int = 518
    patch_size: int = 14
    embed_dim: int = 1024
    depth: int = 24
    num_heads: int = 16
    mlp_ratio: float = 4.0
    num_register_tokens: int = 4


@dataclass(frozen=True)
class DinoEmbedderConfig:
    """Configuration for ``DinoEmbedder`` conditioning wrapper."""

    vit: DinoViTConfig
    input_size: int = 518
    normalize_images: bool = True
    prenorm_features: bool = False


@dataclass(frozen=True)
class PointEmbedConfig:
    """Configuration for ``PointPatchEmbed``."""

    input_size: int = 256
    patch_size: int = 8
    embed_dim: int = 512
    num_heads: int = 16
    mlp_ratio: float = 2.0
    remap_output: str = "linear"


@dataclass(frozen=True)
class LatentSpec:
    """Configuration for one MOT latent modality."""

    name: str
    in_channels: int
    token_len: int
    resolution: int = 16
    patch_size: int = 1
    learned_pos: bool = True


@dataclass(frozen=True)
class MotFlowConfig:
    """Configuration for ``MOTSparseStructureFlow``."""

    model_channels: int
    cond_channels: int
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    latent_specs: tuple[LatentSpec, ...]
    shared_group: tuple[str, tuple[str, ...]]
    is_shortcut_model: bool = True
    force_zeros_cond: bool = True


@dataclass(frozen=True)
class SsDecoderConfig:
    """Configuration for ``SparseStructureDecoder``."""

    out_channels: int
    latent_channels: int
    num_res_blocks: int
    num_res_blocks_middle: int
    channels: tuple[int, ...]


@dataclass(frozen=True)
class SlatFlowConfig:
    """Configuration for ``SLatFlowModel``."""

    resolution: int
    in_channels: int
    out_channels: int
    model_channels: int
    cond_channels: int
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    patch_size: int
    num_io_res_blocks: int
    io_block_channels: tuple[int, ...]
    qk_rms_norm: bool = True
    force_zeros_cond: bool = True


@dataclass(frozen=True)
class GsDecoderConfig:
    """Configuration for ``SLatGaussianDecoder``."""

    resolution: int
    model_channels: int
    latent_channels: int
    num_blocks: int
    num_heads: int
    mlp_ratio: float
    window_size: int
    num_gaussians: int
    voxel_size: float
    perturb_offset: bool
    min_kernel_size: float
    scaling_bias: float
    opacity_bias: float
    scaling_activation: str
    lr_xyz: float
    lr_features_dc: float
    lr_opacity: float
    lr_scaling: float
    lr_rotation: float


@dataclass(frozen=True)
class _SparseAttnSpec:
    """Internal spec for sparse attention constructor."""

    channels: int
    ctx_channels: int
    num_heads: int
    attn_type: str
    qk_rms_norm: bool


class LayerNorm32(nn.LayerNorm):
    """LayerNorm running statistics and affine in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` in float32 and restore original dtype."""
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        out = F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps)
        return out.to(x.dtype)


class ChannelLayerNorm32(LayerNorm32):
    """Channel-first LayerNorm in float32 for 3D dense tensors."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize channel dimension 1 in float32."""
        ndim = x.dim()
        perm_to = (0, *range(2, ndim), 1)
        perm_back = (0, ndim - 1, *range(1, ndim - 1))
        y = super().forward(x.permute(perm_to).contiguous())
        return y.permute(perm_back).contiguous()


class MultiHeadRMSNorm(nn.Module):
    """Per-head L2 RMS normalization matching SAM 3D DiT blocks."""

    def __init__(self, dim: int, heads: int) -> None:
        """Initialize learnable per-head scale parameter."""
        super().__init__()
        self.scale = math.sqrt(dim)
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize along last dimension and scale by ``gamma * sqrt(d)``."""
        normed = F.normalize(x.float(), dim=-1)
        return (normed * self.gamma.float() * self.scale).to(x.dtype)


class SwiGLUFeedForward(nn.Module):
    """Llama-style SwiGLU projection MLP matching ``EmbedderFuser``."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        output_dim: int,
        multiple_of: int = 256,
    ) -> None:
        """Initialize SwiGLU linear projections."""
        super().__init__()
        scaled = int(2 * hidden_dim / 3)
        rounded = multiple_of * ((scaled + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, rounded, bias=False)
        self.w2 = nn.Linear(rounded, output_dim, bias=False)
        self.w3 = nn.Linear(dim, rounded, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate gated SwiGLU feed-forward layer."""
        return cast(torch.Tensor, self.w2(F.silu(self.w1(x)) * self.w3(x)))


class FeedForwardNet(nn.Module):
    """Standard DiT GELU(tanh) feed-forward network."""

    def __init__(self, channels: int, mlp_ratio: float = 4.0) -> None:
        """Initialize two-layer GELU-tanh MLP."""
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two-layer MLP."""
        return cast(torch.Tensor, self.mlp(x))


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep/step-size embedder with 2-layer SiLU MLP."""

    def __init__(self, hidden_size: int, freq_size: int = 256) -> None:
        """Initialize sinusoidal projection MLP."""
        super().__init__()
        self.frequency_embedding_size = freq_size
        self.mlp = nn.Sequential(
            nn.Linear(freq_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: float = 10000.0
    ) -> torch.Tensor:
        """Build ``(N, dim)`` sinusoidal embeddings for scalar times ``t``."""
        half = dim // 2
        idx = torch.arange(half, dtype=torch.float32, device=t.device)
        freqs = torch.exp(-math.log(max_period) * idx / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        if dim % 2:
            emb = torch.cat((emb, torch.zeros_like(emb[:, :1])), dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed 0D or 1D time tensor to ``(N, hidden_size)``."""
        t_vec = t.unsqueeze(0) if t.ndim == 0 else t
        t_freq = self.timestep_embedding(t_vec, self.frequency_embedding_size)
        first_w = cast(nn.Linear, self.mlp[0]).weight
        return cast(torch.Tensor, self.mlp(t_freq.to(dtype=first_w.dtype)))


class AbsolutePositionEmbedder(nn.Module):
    """3D sinusoidal absolute coordinate embedder matching SAM 3D DiT."""

    def __init__(self, channels: int, in_channels: int = 3) -> None:
        """Precompute geometric frequency grid (not a checkpoint buffer)."""
        super().__init__()
        self.channels = channels
        self.in_channels = in_channels
        self.freq_dim = channels // in_channels // 2
        exp = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = 1.0 / (10000.0**exp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed ``(N, in_channels)`` coordinates into ``(N, channels)``."""
        n_pts, dim = x.shape
        if dim != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} coords, got {dim}")
        freqs = self.freqs.to(device=x.device)
        angles = torch.outer(x.reshape(-1).float(), freqs)
        emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        emb = emb.reshape(n_pts, -1)
        if emb.shape[1] < self.channels:
            pad = torch.zeros(
                n_pts,
                self.channels - emb.shape[1],
                device=emb.device,
                dtype=emb.dtype,
            )
            emb = torch.cat((emb, pad), dim=-1)
        return emb


class _DinoPatchEmbed(nn.Module):
    """Conv2d patch tokenizer matching ``dinov2`` ``PatchEmbed``."""

    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_out = cast(torch.Tensor, self.proj(x))
        return proj_out.flatten(2).transpose(1, 2)


class _DinoLayerScale(nn.Module):
    """Learnable residual scaling layer matching DINOv2 ``LayerScale``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    """Multi-head self-attention for DINOv2 backed by PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        head_dim = dim // self.num_heads
        qkv = self.qkv(x).reshape(bsz, seq, 3, self.num_heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        out = F.scaled_dot_product_attention(q, k, v)
        return cast(
            torch.Tensor, self.proj(out.transpose(1, 2).reshape(bsz, seq, dim))
        )


class _DinoMlp(nn.Module):
    """GELU feed-forward network matching DINOv2 ``Mlp``."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc2(F.gelu(self.fc1(x))))


class _DinoBlock(nn.Module):
    """DINOv2 transformer block with LayerScale and pre-LayerNorm."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads)
        self.ls1 = _DinoLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim, int(dim * mlp_ratio))
        self.ls2 = _DinoLayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return cast(torch.Tensor, x + self.ls2(self.mlp(self.norm2(x))))


class DinoViT(nn.Module):
    """Pure-PyTorch DINOv2 ViT matching ``dinov2_vitl14_reg`` state dict."""

    def __init__(self, cfg: DinoViTConfig) -> None:
        """Initialize patch embed, positional/register tokens, and blocks."""
        super().__init__()
        self.patch_size = cfg.patch_size
        self.num_register_tokens = cfg.num_register_tokens
        num_patches = (cfg.img_size // cfg.patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, cfg.embed_dim)
        )
        self.register_tokens = nn.Parameter(
            torch.zeros(1, cfg.num_register_tokens, cfg.embed_dim)
        )
        self.mask_token = nn.Parameter(torch.zeros(1, cfg.embed_dim))
        self.patch_embed = _DinoPatchEmbed(cfg.patch_size, cfg.embed_dim)
        self.blocks = nn.ModuleList(
            [
                _DinoBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio)
                for _ in range(cfg.depth)
            ]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-6)

    def _interp_pos_embed(
        self, n_tokens: int, height: int, width: int
    ) -> torch.Tensor:
        n_patch = n_tokens - 1
        n_ref = self.pos_embed.shape[1] - 1
        if n_patch == n_ref and height == width:
            return self.pos_embed
        cls_pe = self.pos_embed[:, :1].float()
        patch_pe = self.pos_embed[:, 1:].float()
        side = int(math.sqrt(n_ref))
        h0 = height // self.patch_size
        w0 = width // self.patch_size
        dim = patch_pe.shape[-1]
        grid = patch_pe.reshape(1, side, side, dim).permute(0, 3, 1, 2)
        scaled = F.interpolate(
            grid,
            scale_factor=((h0 + 0.1) / side, (w0 + 0.1) / side),
            mode="bicubic",
            antialias=False,
        )
        patch_out = scaled.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((cls_pe, patch_out), dim=1).to(self.pos_embed.dtype)

    def forward_tokens(
        self, x: torch.Tensor, *, prenorm_features: bool
    ) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` image to ViT conditioning tokens."""
        bsz, _, height, width = x.shape
        tokens = self.patch_embed(x)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat((cls_tok, tokens), dim=1)
        tokens = tokens + self._interp_pos_embed(tokens.shape[1], height, width)
        reg = self.register_tokens.expand(bsz, -1, -1)
        tokens = torch.cat((tokens[:, :1], reg, tokens[:, 1:]), dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        if prenorm_features:
            normed = F.layer_norm(tokens.float(), (tokens.shape[-1],))
            return normed.to(tokens.dtype)
        x_norm = cast(torch.Tensor, self.norm(tokens))
        return torch.cat(
            (x_norm[:, :1], x_norm[:, 1 + self.num_register_tokens :]), dim=1
        )


class DinoEmbedder(nn.Module):
    """DINOv2 conditioning wrapper handling resize and ImageNet norm."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, cfg: DinoEmbedderConfig) -> None:
        """Initialize DINOv2 backbone and ImageNet normalization buffers."""
        super().__init__()
        self.cfg = cfg
        self.embed_dim = cfg.vit.embed_dim
        self.backbone = DinoViT(cfg.vit)
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preprocess image or mask tensor and extract ViT tokens."""
        size = (self.cfg.input_size, self.cfg.input_size)
        resized = F.interpolate(
            x, size=size, mode="bilinear", align_corners=False
        )
        if resized.shape[1] == 1:
            resized = resized.repeat(1, 3, 1, 1)
        if self.cfg.normalize_images:
            resized = (resized - self.mean.to(resized)) / self.std.to(resized)
        return self.backbone.forward_tokens(
            resized, prenorm_features=self.cfg.prenorm_features
        ).to(x.dtype)


class _PointPatchBlock(nn.Module):
    """Intra-window ViT block matching ``timm`` ``Block`` state dict."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return cast(torch.Tensor, x + self.mlp(self.norm2(x)))


class PointPatchEmbed(nn.Module):
    """Pure-PyTorch pointmap patch embedder matching SAM 3D state dict."""

    def __init__(self, cfg: PointEmbedConfig) -> None:
        """Initialize point projection, positional embeddings, and block."""
        super().__init__()
        self.cfg = cfg
        self.embed_dim = cfg.embed_dim
        self.point_proj = nn.Linear(3, cfg.embed_dim)
        self.invalid_xyz_token = nn.Parameter(torch.zeros(cfg.embed_dim))
        n_win = cfg.input_size // cfg.patch_size
        self.pos_embed = nn.Parameter(
            torch.zeros(1, cfg.embed_dim, n_win, n_win)
        )
        self.pos_embed_window = nn.Parameter(
            torch.zeros(1, 1 + cfg.patch_size * cfg.patch_size, cfg.embed_dim)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [_PointPatchBlock(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio)]
        )

    def _remap(self, pts: torch.Tensor) -> torch.Tensor:
        if self.cfg.remap_output == "linear":
            return pts
        if self.cfg.remap_output == "sinh":
            return torch.asinh(pts)
        if self.cfg.remap_output == "exp":
            xy, z = torch.split(pts, [2, 1], dim=-1)
            return torch.cat((xy / (1.0 + z), torch.log1p(z)), dim=-1)
        raise ValueError(f"Unsupported remap_output: {self.cfg.remap_output}")

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` pointmap into ``(B, n_win, D)`` tokens."""
        size = (self.cfg.input_size, self.cfg.input_size)
        pts = F.interpolate(xyz, size=size, mode="nearest").permute(0, 2, 3, 1)
        valid = pts.isfinite().all(dim=-1)
        safe_pts = torch.where(valid.unsqueeze(-1), pts, torch.zeros_like(pts))
        proj = cast(torch.Tensor, self.point_proj(self._remap(safe_pts)))
        inv_tok = self.invalid_xyz_token.to(dtype=proj.dtype).view(1, 1, 1, -1)
        x = torch.where(valid.unsqueeze(-1), proj, inv_tok)
        return self._attend_windows(x)

    def _attend_windows(self, x: torch.Tensor) -> torch.Tensor:
        bsz, height, width, dim = x.shape
        ps = self.cfg.patch_size
        nh, nw = height // ps, width // ps
        win = x.view(bsz, nh, ps, nw, ps, dim).permute(0, 1, 3, 2, 4, 5)
        toks = win.reshape(bsz * nh * nw, ps * ps, dim)
        cls_tok = self.cls_token.expand(toks.shape[0], -1, -1)
        seq = torch.cat((cls_tok, toks), dim=1) + self.pos_embed_window
        for blk in self.blocks:
            seq = cast(torch.Tensor, blk(seq))
        out = seq[:, 0].view(bsz, nh * nw, dim)
        pe = cast(
            torch.Tensor,
            F.interpolate(
                self.pos_embed,
                size=(nh, nw),
                mode="bilinear",
                align_corners=False,
            ),
        )
        return out + pe.permute(0, 2, 3, 1).reshape(1, nh * nw, dim)


class EmbedderFuser(nn.Module):
    """Multi-modal condition embedder fusing cropped + full visual tokens."""

    def __init__(
        self,
        embedders: Sequence[DinoEmbedder | PointPatchEmbed],
        kwarg_specs: Sequence[tuple[tuple[str, str], ...]],
        proj_mult: float = 4.0,
    ) -> None:
        """Initialize modality embedders, projectors, and group embeddings."""
        super().__init__()
        self.module_list = nn.ModuleList(list(embedders))
        self.kwarg_specs = [tuple(spec) for spec in kwarg_specs]
        self.embed_dim = max(int(mod.embed_dim) for mod in embedders)
        pos_map: dict[str, int] = {}
        groups = [grp for spec in self.kwarg_specs for _, grp in spec]
        for pos_group in groups:
            pos_map.setdefault(pos_group, len(pos_map))
        self.pos_map = pos_map
        self.idx_emb = nn.Parameter(
            torch.zeros(len(pos_map) + 1, self.embed_dim)
        )
        self.projection_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(int(mod.embed_dim)),
                    SwiGLUFeedForward(
                        int(mod.embed_dim),
                        int(proj_mult * self.embed_dim),
                        self.embed_dim,
                    ),
                )
                for mod in embedders
            ]
        )

    def forward(self, **kwargs: torch.Tensor) -> torch.Tensor:
        """Encode and concatenate all configured conditioning modalities."""
        tokens: list[torch.Tensor] = []
        for idx, (mod, spec) in enumerate(
            zip(self.module_list, self.kwarg_specs, strict=True)
        ):
            proj = self.projection_nets[idx]
            for kw_name, pos_group in spec:
                tok = cast(torch.Tensor, proj(mod(kwargs[kw_name])))
                p_idx = self.pos_map[pos_group]
                tok = tok + self.idx_emb[p_idx : p_idx + 1, None]
                tokens.append(tok)
        return torch.cat(tokens, dim=1)


class _LatentAdapter(nn.Module):
    """Per-modality input/output linear adapter with positional embedding."""

    def __init__(self, spec: LatentSpec, model_channels: int) -> None:
        super().__init__()
        self.input_layer = nn.Linear(spec.in_channels, model_channels)
        self.out_layer = nn.Linear(model_channels, spec.in_channels)
        if spec.learned_pos:
            self.pos_emb: torch.Tensor | nn.Parameter = nn.Parameter(
                torch.zeros(spec.token_len, model_channels)
            )
            return
        pe_gen = AbsolutePositionEmbedder(model_channels, 3)
        side = spec.resolution // spec.patch_size
        rng = torch.arange(side)
        gx, gy, gz = torch.meshgrid(rng, rng, rng, indexing="ij")
        coords = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
        self.register_buffer("pos_emb", pe_gen(coords))

    def to_input(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.input_layer.weight.dtype
        x_in = x.to(dtype=w_dtype)
        return cast(
            torch.Tensor,
            self.input_layer(x_in) + self.pos_emb[None].to(x_in),
        )

    def to_output(self, h: torch.Tensor) -> torch.Tensor:
        w_dtype = self.out_layer.weight.dtype
        normed = F.layer_norm(h.float(), (h.shape[-1],)).to(dtype=w_dtype)
        return cast(torch.Tensor, self.out_layer(normed)).float()


class _MotSelfAttention(nn.Module):
    """Mixture-of-Transformers self-attention protecting shape tokens."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        latent_names: Sequence[str],
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = channels // num_heads
        self.to_qkv = nn.ModuleDict(
            {n: nn.Linear(channels, channels * 3) for n in latent_names}
        )
        self.q_rms_norm = nn.ModuleDict(
            {n: MultiHeadRMSNorm(head_dim, num_heads) for n in latent_names}
        )
        self.k_rms_norm = nn.ModuleDict(
            {n: MultiHeadRMSNorm(head_dim, num_heads) for n in latent_names}
        )
        self.to_out = nn.ModuleDict(
            {n: nn.Linear(channels, channels) for n in latent_names}
        )

    def _project_qkv(
        self, x_dict: dict[str, torch.Tensor]
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        qs: dict[str, torch.Tensor] = {}
        ks: dict[str, torch.Tensor] = {}
        vs: dict[str, torch.Tensor] = {}
        for name, x in x_dict.items():
            bsz, seq, _ = x.shape
            qkv = self.to_qkv[name](x).reshape(bsz, seq, 3, self.num_heads, -1)
            q, k, v = qkv.unbind(dim=2)
            qs[name] = self.q_rms_norm[name](q).transpose(1, 2)
            ks[name] = self.k_rms_norm[name](k).transpose(1, 2)
            vs[name] = v.transpose(1, 2)
        return qs, ks, vs

    def forward(
        self, x_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        qs, ks, vs = self._project_qkv(x_dict)
        out: dict[str, torch.Tensor] = {}
        shape_out = F.scaled_dot_product_attention(
            qs["shape"], ks["shape"], vs["shape"]
        )
        bsz, _, seq_s, _ = shape_out.shape
        out["shape"] = cast(
            torch.Tensor,
            self.to_out["shape"](
                shape_out.transpose(1, 2).reshape(bsz, seq_s, -1)
            ),
        )
        others = [n for n in x_dict if n != "shape"]
        if not others:
            return out
        q_oth = torch.cat([qs[n] for n in others], dim=2)
        k_all = torch.cat([ks[n] for n in others] + [ks["shape"]], dim=2)
        v_all = torch.cat([vs[n] for n in others] + [vs["shape"]], dim=2)
        h_oth = F.scaled_dot_product_attention(q_oth, k_all, v_all)
        start = 0
        for name in others:
            cur = x_dict[name].shape[1]
            part = h_oth[:, :, start : start + cur].transpose(1, 2)
            out[name] = cast(
                torch.Tensor, self.to_out[name](part.reshape(bsz, cur, -1))
            )
            start += cur
        return out


class _DenseCrossAttention(nn.Module):
    """Multi-head cross-attention backed by PyTorch SDPA."""

    def __init__(
        self, channels: int, ctx_channels: int, num_heads: int
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.to_q = nn.Linear(channels, channels)
        self.to_kv = nn.Linear(ctx_channels, channels * 2)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        bsz, l_q, _ = x.shape
        l_kv = context.shape[1]
        q = self.to_q(x).reshape(bsz, l_q, self.num_heads, -1).transpose(1, 2)
        kv = self.to_kv(context).reshape(bsz, l_kv, 2, self.num_heads, -1)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        h = F.scaled_dot_product_attention(q, k, v)
        return cast(
            torch.Tensor, self.to_out(h.transpose(1, 2).reshape(bsz, l_q, -1))
        )


class _MotTransformerBlock(nn.Module):
    """Mixture-of-Transformers cross-attention DiT block."""

    def __init__(self, cfg: MotFlowConfig, latent_names: Sequence[str]) -> None:
        super().__init__()
        ch = cfg.model_channels
        self.norm1 = nn.ModuleDict(
            {
                n: LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
                for n in latent_names
            }
        )
        self.norm2 = nn.ModuleDict(
            {
                n: LayerNorm32(ch, elementwise_affine=True, eps=1e-6)
                for n in latent_names
            }
        )
        self.norm3 = nn.ModuleDict(
            {
                n: LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
                for n in latent_names
            }
        )
        self.self_attn = _MotSelfAttention(ch, cfg.num_heads, latent_names)
        self.cross_attn = nn.ModuleDict(
            {
                n: _DenseCrossAttention(ch, cfg.cond_channels, cfg.num_heads)
                for n in latent_names
            }
        )
        self.mlp = nn.ModuleDict(
            {n: FeedForwardNet(ch, cfg.mlp_ratio) for n in latent_names}
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(ch, 6 * ch, bias=True)
        )

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        mod: torch.Tensor,
        cond: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaLN_modulation(
            mod
        ).chunk(6, dim=1)
        h_in = {
            n: self.norm1[n](v) * (1.0 + sc_msa[:, None]) + s_msa[:, None]
            for n, v in x_dict.items()
        }
        sa = self.self_attn(h_in)
        x_cur = {n: x_dict[n] + sa[n] * g_msa[:, None] for n in x_dict}
        x_cur = {
            n: x_cur[n] + self.cross_attn[n](self.norm2[n](x_cur[n]), cond)
            for n in x_cur
        }
        mlp_in = {
            n: self.norm3[n](v) * (1.0 + sc_mlp[:, None]) + s_mlp[:, None]
            for n, v in x_cur.items()
        }
        return {
            n: x_cur[n] + self.mlp[n](mlp_in[n]) * g_mlp[:, None] for n in x_cur
        }


class MOTSparseStructureFlow(nn.Module):
    """Pure-PyTorch MOT Shortcut DiT for Stage-1 structure + layout."""

    def __init__(self, cfg: MotFlowConfig) -> None:
        """Initialize adapters, timestep/shortcut embedders, and DiT blocks."""
        super().__init__()
        self.cfg = cfg
        if cfg.is_shortcut_model:
            self.d_embedder = TimestepEmbedder(cfg.model_channels)
        self.t_embedder = TimestepEmbedder(cfg.model_channels)
        merged_name, merged_members = cfg.shared_group
        block_names = [
            spec.name
            for spec in cfg.latent_specs
            if spec.name not in merged_members
        ] + [merged_name]
        self.latent_mapping = nn.ModuleDict(
            {
                spec.name: _LatentAdapter(spec, cfg.model_channels)
                for spec in cfg.latent_specs
            }
        )
        self.blocks = nn.ModuleList(
            [
                _MotTransformerBlock(cfg, block_names)
                for _ in range(cfg.num_blocks)
            ]
        )

    def _pack_modalities(
        self, latents: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        merged_name, members = self.cfg.shared_group
        projected = {
            name: cast(_LatentAdapter, mod).to_input(latents[name])
            for name, mod in self.latent_mapping.items()
        }
        packed = {
            name: tensor
            for name, tensor in projected.items()
            if name not in members
        }
        packed[merged_name] = torch.cat([projected[m] for m in members], dim=1)
        return packed

    def _unpack_modalities(
        self, h_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        merged_name, members = self.cfg.shared_group
        split: dict[str, torch.Tensor] = {
            name: tensor
            for name, tensor in h_dict.items()
            if name != merged_name
        }
        merged = h_dict[merged_name]
        start = 0
        for member in members:
            tok_len = cast(
                torch.Tensor, self.latent_mapping[member].pos_emb
            ).shape[0]
            split[member] = merged[:, start : start + tok_len]
            start += tok_len
        return {
            name: cast(_LatentAdapter, mod).to_output(split[name])
            for name, mod in self.latent_mapping.items()
        }

    def forward(
        self,
        latents: dict[str, torch.Tensor],
        t: torch.Tensor,
        cond: torch.Tensor,
        d: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict velocity field for shape latent and 6-DoF layout tokens."""
        t_emb = self.t_embedder(t)
        if d is not None and hasattr(self, "d_embedder"):
            t_emb = t_emb + self.d_embedder(d)
        h = self._pack_modalities(latents)
        t_emb = t_emb.to(cond.dtype)
        h = {k: v.to(cond.dtype) for k, v in h.items()}
        for blk in self.blocks:
            h = blk(h, t_emb, cond)
        return self._unpack_modalities(h)


def _pixel_shuffle_3d(x: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Rearrange ``(B, C*f^3, D, H, W)`` into ``(B, C, D*f, H*f, W*f)``."""
    bsz, ch, d_sz, h_sz, w_sz = x.shape
    c_out = ch // (factor**3)
    y = x.reshape(bsz, c_out, factor, factor, factor, d_sz, h_sz, w_sz)
    y = y.permute(0, 1, 5, 2, 6, 3, 7, 4)
    return y.reshape(bsz, c_out, d_sz * factor, h_sz * factor, w_sz * factor)


class _DenseResBlock3d(nn.Module):
    """3D dense residual block matching ``SparseStructureDecoder``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = ChannelLayerNorm32(channels)
        self.norm2 = ChannelLayerNorm32(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return cast(torch.Tensor, x + h)


class _DenseUpsample3d(nn.Module):
    """3D conv + 2x pixel-shuffle upsample block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch * 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _pixel_shuffle_3d(cast(torch.Tensor, self.conv(x)), 2)


class SparseStructureDecoder(nn.Module):
    """Pure-PyTorch 3D CNN decoder mapping ``16^3`` latents to ``64^3`` grid."""

    def __init__(self, cfg: SsDecoderConfig) -> None:
        """Initialize conv input, middle blocks, upsample pyramid, and head."""
        super().__init__()
        self.input_layer = nn.Conv3d(
            cfg.latent_channels, cfg.channels[0], 3, padding=1
        )
        self.middle_block = nn.Sequential(
            *[
                _DenseResBlock3d(cfg.channels[0])
                for _ in range(cfg.num_res_blocks_middle)
            ]
        )
        blocks: list[nn.Module] = []
        for idx, ch in enumerate(cfg.channels):
            blocks.extend(
                [_DenseResBlock3d(ch) for _ in range(cfg.num_res_blocks)]
            )
            if idx < len(cfg.channels) - 1:
                blocks.append(_DenseUpsample3d(ch, cfg.channels[idx + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.out_layer = nn.Sequential(
            ChannelLayerNorm32(cfg.channels[-1]),
            nn.SiLU(),
            nn.Conv3d(cfg.channels[-1], cfg.out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode ``(B, C, 16, 16, 16)`` latent cube into occupancy logits."""
        h = self.input_layer(x)
        h = self.middle_block(h)
        for blk in self.blocks:
            h = blk(h)
        return cast(torch.Tensor, self.out_layer(h))


class _SpconvWeightHolder(nn.Module):
    """Holds spconv ``(Co, K, K, K, Ci)`` weights under ``.conv.*`` keys."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_ch, kernel_size, kernel_size, kernel_size, in_ch)
        )
        self.bias = nn.Parameter(torch.zeros(out_ch))
        bound = 1.0 / math.sqrt(max(in_ch * (kernel_size**3), 1))
        nn.init.uniform_(self.weight, -bound, bound)


class SpconvSubmanifoldConv3d(nn.Module):
    """Submanifold sparse 3D conv matching spconv ``(Co, K, K, K, Ci)`` layout."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3
    ) -> None:
        """Initialize ``self.conv`` with spconv-compatible weight shape."""
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv = _SpconvWeightHolder(in_channels, out_channels, kernel_size)

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Evaluate active-voxel 3D submanifold convolution."""
        cache = x.neighbor_cache or build_neighbor_cache(x.coords, x.grid_shape)
        w_pt = self.conv.weight.permute(0, 4, 1, 2, 3).contiguous()
        out = _apply_submanifold_taps(x.feats, w_pt, self.conv.bias, cache)
        return SparseTensor(
            feats=out,
            coords=x.coords,
            spatial_shape=x.spatial_shape,
            neighbor_cache=cache,
        )


def _sparse_downsample(
    x: SparseTensor, factor: int = 2
) -> tuple[SparseTensor, tuple[SparseTensor, torch.Tensor]]:
    """Average-pool active voxels by ``factor`` and return upsample metadata."""
    coarse_shape = (
        max(1, x.spatial_shape[0] // factor),
        max(1, x.spatial_shape[1] // factor),
        max(1, x.spatial_shape[2] // factor),
    )
    c_div = x.coords.clone()
    c_div[:, 1:] = torch.div(c_div[:, 1:], factor, rounding_mode="floor")
    keys = _pack_coords_3d(c_div, coarse_shape)
    unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    new_coords = _unpack_keys_3d(unique_keys, coarse_shape)
    n_c = int(unique_keys.shape[0])
    sums = torch.zeros(
        (n_c, x.feats.shape[1]), dtype=x.feats.dtype, device=x.feats.device
    )
    sums.index_add_(0, inverse, x.feats)
    counts = (
        torch.bincount(inverse, minlength=n_c)
        .to(dtype=x.feats.dtype)
        .unsqueeze(1)
    )
    coarse = SparseTensor(
        feats=sums / counts.clamp(min=1.0),
        coords=new_coords,
        spatial_shape=coarse_shape,
    )
    return coarse, (x, inverse)


class _SLatResBlock3d(nn.Module):
    """Time-modulated sparse 3D residual block for ``SLatFlowModel``."""

    def __init__(
        self,
        io_channels: tuple[int, int],
        emb_channels: int,
        mode: str = "none",
    ) -> None:
        super().__init__()
        in_ch, out_ch = io_channels
        self.mode = mode
        self.norm1 = LayerNorm32(in_ch, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(out_ch, elementwise_affine=False, eps=1e-6)
        self.conv1 = SpconvSubmanifoldConv3d(in_ch, out_ch, 3)
        self.conv2 = SpconvSubmanifoldConv3d(out_ch, out_ch, 3)
        self.emb_layers = nn.Sequential(
            nn.SiLU(), nn.Linear(emb_channels, 2 * out_ch, bias=True)
        )
        self.skip_connection: nn.Module = (
            nn.Linear(in_ch, out_ch) if in_ch != out_ch else nn.Identity()
        )

    def _apply_updown(
        self,
        x: SparseTensor,
        up_info: tuple[SparseTensor, torch.Tensor] | None,
    ) -> tuple[SparseTensor, tuple[SparseTensor, torch.Tensor] | None]:
        if self.mode == "down":
            return _sparse_downsample(x, 2)
        if self.mode != "up":
            return x, None
        if up_info is None:
            raise ValueError("Missing upsample cache for SLat out_block.")
        ref, inv = up_info
        up_x = SparseTensor(
            feats=x.feats[inv],
            coords=ref.coords,
            spatial_shape=ref.spatial_shape,
            neighbor_cache=ref.neighbor_cache,
        )
        return up_x, None

    def forward(
        self,
        x: SparseTensor,
        emb: torch.Tensor,
        up_info: tuple[SparseTensor, torch.Tensor] | None = None,
    ) -> tuple[SparseTensor, tuple[SparseTensor, torch.Tensor] | None]:
        em = cast(torch.Tensor, self.emb_layers(emb)).to(x.feats.dtype)
        scale, shift = torch.chunk(em, 2, dim=1)
        x, new_up = self._apply_updown(x, up_info)
        h = x.replace(F.silu(self.norm1(x.feats)))
        h = cast(SparseTensor, self.conv1(h))
        b_idx = h.coords[:, 0].long()
        h_norm = self.norm2(h.feats)
        h = h.replace(F.silu(h_norm * (1.0 + scale[b_idx]) + shift[b_idx]))
        h = cast(SparseTensor, self.conv2(h))
        skip = cast(torch.Tensor, self.skip_connection(x.feats))
        return h.replace(h.feats + skip), new_up


class _SparseCrossAttention(nn.Module):
    """Sparse self- or cross-attention for batch-1 or multi-batch tokens."""

    def __init__(self, spec: _SparseAttnSpec) -> None:
        super().__init__()
        self.attn_type = spec.attn_type
        self.num_heads = spec.num_heads
        self.qk_rms_norm = spec.qk_rms_norm
        head_dim = spec.channels // spec.num_heads
        if spec.attn_type == "self":
            self.to_qkv = nn.Linear(spec.channels, spec.channels * 3)
        else:
            self.to_q = nn.Linear(spec.channels, spec.channels)
            self.to_kv = nn.Linear(spec.ctx_channels, spec.channels * 2)
        if spec.qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(head_dim, spec.num_heads)
            self.k_rms_norm = MultiHeadRMSNorm(head_dim, spec.num_heads)
        self.to_out = nn.Linear(spec.channels, spec.channels)

    def _run_self(self, feats: torch.Tensor) -> torch.Tensor:
        m_vox = feats.shape[0]
        qkv = self.to_qkv(feats).reshape(1, m_vox, 3, self.num_heads, -1)
        q, k, v = qkv.unbind(dim=2)
        if self.qk_rms_norm:
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return cast(
            torch.Tensor, self.to_out(out.transpose(1, 2).reshape(m_vox, -1))
        )

    def _run_cross(
        self, feats: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        m_vox = feats.shape[0]
        l_kv = context.shape[1]
        q = self.to_q(feats).reshape(1, m_vox, self.num_heads, -1)
        kv = self.to_kv(context).reshape(1, l_kv, 2, self.num_heads, -1)
        k, v = kv.unbind(dim=2)
        if self.qk_rms_norm:
            q = self.q_rms_norm(q)
            k = self.k_rms_norm(k)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return cast(
            torch.Tensor, self.to_out(out.transpose(1, 2).reshape(m_vox, -1))
        )

    def forward(
        self, x: SparseTensor, context: torch.Tensor | None = None
    ) -> SparseTensor:
        if self.attn_type == "self":
            return x.replace(self._run_self(x.feats))
        if context is None:
            raise ValueError("context is required for cross-attention")
        return x.replace(self._run_cross(x.feats, context))


class _SparseFeedForward(nn.Module):
    """Sparse wrapper matching ``SparseFeedForwardNet`` keys ``mlp.mlp.*``."""

    def __init__(self, channels: int, mlp_ratio: float) -> None:
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(cast(torch.Tensor, self.mlp(x.feats)))


class _ModulatedSparseCrossBlock(nn.Module):
    """Modulated sparse cross-attention DiT block for ``SLatFlowModel``."""

    def __init__(self, cfg: SlatFlowConfig) -> None:
        super().__init__()
        ch = cfg.model_channels
        self.norm1 = LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(ch, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
        self.self_attn = _SparseCrossAttention(
            _SparseAttnSpec(ch, ch, cfg.num_heads, "self", cfg.qk_rms_norm)
        )
        self.cross_attn = _SparseCrossAttention(
            _SparseAttnSpec(
                ch, cfg.cond_channels, cfg.num_heads, "cross", False
            )
        )
        self.mlp = _SparseFeedForward(ch, cfg.mlp_ratio)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(ch, 6 * ch, bias=True)
        )

    def forward(
        self, x: SparseTensor, mod: torch.Tensor, cond: torch.Tensor
    ) -> SparseTensor:
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaLN_modulation(
            mod
        ).chunk(6, dim=1)
        b_idx = x.coords[:, 0].long()
        h1 = self.norm1(x.feats) * (1.0 + sc_msa[b_idx]) + s_msa[b_idx]
        x = x.replace(
            x.feats + self.self_attn(x.replace(h1)).feats * g_msa[b_idx]
        )
        h2 = self.norm2(x.feats)
        x = x.replace(x.feats + self.cross_attn(x.replace(h2), cond).feats)
        h3 = self.norm3(x.feats) * (1.0 + sc_mlp[b_idx]) + s_mlp[b_idx]
        return x.replace(x.feats + self.mlp(x.replace(h3)).feats * g_mlp[b_idx])


class SLatFlowModel(nn.Module):
    """Pure-PyTorch Sparse Latent Flow DiT for Stage-2 3DGS latents."""

    def __init__(self, cfg: SlatFlowConfig) -> None:
        """Initialize sparse U-Net I/O res-blocks and DiT transformer core."""
        super().__init__()
        self.cfg = cfg
        self.t_embedder = TimestepEmbedder(cfg.model_channels)
        self.pos_embedder = AbsolutePositionEmbedder(cfg.model_channels, 3)
        self.input_layer = nn.Linear(cfg.in_channels, cfg.io_block_channels[0])
        self.input_blocks = self._build_input_blocks(cfg)
        self.blocks = nn.ModuleList(
            [_ModulatedSparseCrossBlock(cfg) for _ in range(cfg.num_blocks)]
        )
        self.out_blocks = self._build_out_blocks(cfg)
        self.out_layer = nn.Linear(cfg.io_block_channels[0], cfg.out_channels)

    @staticmethod
    def _build_input_blocks(cfg: SlatFlowConfig) -> nn.ModuleList:
        blocks: list[nn.Module] = []
        pairs = zip(
            cfg.io_block_channels,
            list(cfg.io_block_channels[1:]) + [cfg.model_channels],
            strict=True,
        )
        for chs, next_chs in pairs:
            for _ in range(cfg.num_io_res_blocks - 1):
                blocks.append(_SLatResBlock3d((chs, chs), cfg.model_channels))
            blocks.append(
                _SLatResBlock3d((chs, next_chs), cfg.model_channels, "down")
            )
        return nn.ModuleList(blocks)

    @staticmethod
    def _build_out_blocks(cfg: SlatFlowConfig) -> nn.ModuleList:
        blocks: list[nn.Module] = []
        rev_chs = list(reversed(cfg.io_block_channels))
        prev_list = [cfg.model_channels] + list(
            reversed(cfg.io_block_channels[1:])
        )
        for chs, prev_chs in zip(rev_chs, prev_list, strict=True):
            blocks.append(
                _SLatResBlock3d((prev_chs * 2, chs), cfg.model_channels, "up")
            )
            for _ in range(cfg.num_io_res_blocks - 1):
                blocks.append(
                    _SLatResBlock3d((chs * 2, chs), cfg.model_channels)
                )
        return nn.ModuleList(blocks)

    def forward(
        self, x: SparseTensor, t: torch.Tensor, cond: torch.Tensor
    ) -> SparseTensor:
        """Predict sparse latent velocity over active voxels."""
        h = x.replace(self.input_layer(x.feats))
        t_emb = self.t_embedder(t).to(cond.dtype)
        skips: list[torch.Tensor] = []
        ups: list[tuple[SparseTensor, torch.Tensor] | None] = []
        for blk in self.input_blocks:
            h, up_info = blk(h, t_emb)
            skips.append(h.feats)
            ups.append(up_info)
        pe = self.pos_embedder(h.coords[:, 1:]).to(h.feats.dtype)
        h = h.replace(h.feats + pe)
        for blk in self.blocks:
            h = blk(h, t_emb, cond)
        for blk, skip, up_info in zip(
            self.out_blocks, reversed(skips), reversed(ups), strict=True
        ):
            h, _ = blk(
                h.replace(torch.cat((h.feats, skip), dim=1)), t_emb, up_info
            )
        normed = F.layer_norm(h.feats.float(), (h.feats.shape[-1],)).to(
            h.feats.dtype
        )
        return h.replace(self.out_layer(normed))


@dataclass(frozen=True)
class _WindowPartition:
    """Cached 3D Swin voxel window permutation and sequence lengths."""

    fwd: torch.Tensor
    bwd: torch.Tensor
    seq_lens: tuple[int, ...]


def _partition_windows(
    coords: torch.Tensor, window_size: int, shift: int
) -> _WindowPartition:
    """Partition active 3D voxels into shifted cubic windows."""
    shifted = coords[:, 1:].to(torch.int64) + shift
    w_coords = torch.div(shifted, window_size, rounding_mode="floor")
    max_w = w_coords.max(dim=0).values + 1
    stride_y = int(max_w[2].item())
    stride_x = int(max_w[1].item()) * stride_y
    stride_b = int(max_w[0].item()) * stride_x
    lin = (
        coords[:, 0].to(torch.int64) * stride_b
        + w_coords[:, 0] * stride_x
        + w_coords[:, 1] * stride_y
        + w_coords[:, 2]
    )
    fwd = torch.argsort(lin, stable=True)
    bwd = torch.empty_like(fwd)
    bwd[fwd] = torch.arange(fwd.shape[0], device=fwd.device)
    _, counts = torch.unique_consecutive(lin[fwd], return_counts=True)
    seq_lens = tuple(int(v) for v in counts.tolist())
    return _WindowPartition(fwd=fwd, bwd=bwd, seq_lens=seq_lens)


def _eval_window_chunk(
    qkv_sorted: torch.Tensor,
    offsets: list[int],
    lens_c: tuple[int, ...],
    start_w: int,
) -> torch.Tensor:
    """Evaluate padded SDPA on a chunk of windows and return flat outputs."""
    _, _, n_heads, head_dim = qkv_sorted.shape
    max_len = max(lens_c)
    n_win = len(lens_c)
    padded = torch.zeros(
        (n_win, max_len, 3, n_heads, head_dim),
        dtype=qkv_sorted.dtype,
        device=qkv_sorted.device,
    )
    mask = torch.full(
        (n_win, 1, 1, max_len),
        float("-inf"),
        dtype=torch.float32,
        device=qkv_sorted.device,
    )
    for idx, w_len in enumerate(lens_c):
        s_tok = offsets[start_w + idx]
        padded[idx, :w_len] = qkv_sorted[s_tok : s_tok + w_len]
        mask[idx, 0, 0, :w_len] = 0.0
    q, k, v = padded.permute(2, 0, 3, 1, 4).unbind(dim=0)
    attn_out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask.to(q.dtype)
    ).transpose(1, 2)
    return torch.cat(
        [attn_out[idx, :w_len] for idx, w_len in enumerate(lens_c)], dim=0
    )


def _chunked_window_sdpa(
    qkv_sorted: torch.Tensor,
    seq_lens: tuple[int, ...],
    chunk_size: int = 128,
) -> torch.Tensor:
    """Run padded batched SDPA over variable-length windows in memory chunks."""
    offsets: list[int] = [0]
    for sl in seq_lens:
        offsets.append(offsets[-1] + sl)
    parts = [
        _eval_window_chunk(
            qkv_sorted, offsets, seq_lens[sw : sw + chunk_size], sw
        )
        for sw in range(0, len(seq_lens), chunk_size)
    ]
    return torch.cat(parts, dim=0)


class _SwinSparseAttention(nn.Module):
    """3D shifted-window sparse attention matching ``SLatGaussianDecoder``."""

    def __init__(self, cfg: GsDecoderConfig, shift: int) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.window_size = cfg.window_size
        self.shift = shift
        self.to_qkv = nn.Linear(cfg.model_channels, cfg.model_channels * 3)
        self.to_out = nn.Linear(cfg.model_channels, cfg.model_channels)

    def forward(self, x: SparseTensor, part: _WindowPartition) -> SparseTensor:
        m_vox = x.feats.shape[0]
        qkv = self.to_qkv(x.feats).reshape(m_vox, 3, self.num_heads, -1)
        out_sorted = _chunked_window_sdpa(qkv[part.fwd], part.seq_lens)
        out = out_sorted[part.bwd].reshape(m_vox, -1)
        return x.replace(cast(torch.Tensor, self.to_out(out)))


class _SwinSparseBlock(nn.Module):
    """3D Swin sparse transformer block with non-affine LayerNorms."""

    def __init__(self, cfg: GsDecoderConfig, shift: int) -> None:
        super().__init__()
        ch = cfg.model_channels
        self.norm1 = LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(ch, elementwise_affine=False, eps=1e-6)
        self.attn = _SwinSparseAttention(cfg, shift)
        self.mlp = _SparseFeedForward(ch, cfg.mlp_ratio)

    def forward(self, x: SparseTensor, part: _WindowPartition) -> SparseTensor:
        h1 = self.attn(x.replace(self.norm1(x.feats)), part).feats
        x = x.replace(x.feats + h1)
        h2 = self.mlp(x.replace(self.norm2(x.feats))).feats
        return x.replace(x.feats + h2)


def _radical_inverse(idx: int, base: int) -> float:
    val = 0.0
    inv = 1.0 / base
    cur = idx
    while cur > 0:
        val += (cur % base) * inv
        cur //= base
        inv /= base
    return val


def _hammersley_perturbation(
    num_gaussians: int, voxel_size: float
) -> torch.Tensor:
    """Compute Hammersley sub-voxel offset perturbation table."""
    pts = [
        [
            idx / num_gaussians,
            _radical_inverse(idx, _PRIMES[0]),
            _radical_inverse(idx, _PRIMES[1]),
        ]
        for idx in range(num_gaussians)
    ]
    raw = torch.tensor(pts, dtype=torch.float32) * 2.0 - 1.0
    return torch.atanh(raw / voxel_size)


def _softplus_inv(x: torch.Tensor) -> torch.Tensor:
    """Inverse softplus matching ``gaussian_model.py``."""
    return x + torch.log(-torch.expm1(-x))


def _srgb_to_linear_torch(srgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in ``[0, 1]`` to linear RGB."""
    clamped = srgb.clamp(0.0, 1.0)
    return torch.where(
        clamped <= 0.04045,
        clamped / 12.92,
        torch.pow((clamped + 0.055) / 1.055, 2.4),
    )


class SLatGaussianDecoder(nn.Module):
    """Pure-PyTorch 3D Swin transformer decoding SLat voxels to Gaussians3D."""

    offset_perturbation: torch.Tensor

    def __init__(self, cfg: GsDecoderConfig) -> None:
        """Initialize Swin transformer blocks, out_layer, and offset table."""
        super().__init__()
        self.cfg = cfg
        self.pos_embedder = AbsolutePositionEmbedder(cfg.model_channels, 3)
        self.input_layer = nn.Linear(cfg.latent_channels, cfg.model_channels)
        self.blocks = nn.ModuleList(
            [
                _SwinSparseBlock(cfg, (cfg.window_size // 2) * (idx % 2))
                for idx in range(cfg.num_blocks)
            ]
        )
        out_ch = cfg.num_gaussians * 14
        self.out_layer = nn.Linear(cfg.model_channels, out_ch)
        self.register_buffer(
            "offset_perturbation",
            _hammersley_perturbation(cfg.num_gaussians, cfg.voxel_size),
        )

    def _decode_means(
        self, raw_xyz: torch.Tensor, coords: torch.Tensor
    ) -> torch.Tensor:
        cfg = self.cfg
        n_vox = coords.shape[0]
        off = raw_xyz.reshape(n_vox, cfg.num_gaussians, 3) * cfg.lr_xyz
        if cfg.perturb_offset:
            off = off + self.offset_perturbation.to(off.device, off.dtype)
        delta = torch.tanh(off) / cfg.resolution * 0.5 * cfg.voxel_size
        vox_ctr = (coords[:, 1:].float() + 0.5) / cfg.resolution
        return (vox_ctr.unsqueeze(1) + delta - 0.5).reshape(1, -1, 3)

    def _decode_scales(self, raw_s: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        s_bias = _softplus_inv(
            torch.tensor(cfg.scaling_bias, device=raw_s.device)
        )
        s_raw = raw_s.reshape(-1, 3) * cfg.lr_scaling + s_bias
        s_act = (
            F.softplus(s_raw)
            if cfg.scaling_activation == "softplus"
            else torch.exp(s_raw)
        )
        return torch.sqrt(s_act.square() + cfg.min_kernel_size**2).unsqueeze(0)

    def _to_gaussians(
        self, feats: torch.Tensor, coords: torch.Tensor
    ) -> Gaussians3D:
        """Convert FP32 decoder head logits into canonical Z-up Gaussians3D."""
        cfg = self.cfg
        ng = cfg.num_gaussians
        slices = [ng * 3, ng * 3, ng * 3, ng * 4, ng]
        raw_xyz, raw_dc, raw_s, raw_r, raw_o = torch.split(feats, slices, dim=1)
        xyz = self._decode_means(raw_xyz, coords)
        scales = self._decode_scales(raw_s)
        r_bias = torch.tensor([1.0, 0.0, 0.0, 0.0], device=feats.device)
        quats = F.normalize(
            raw_r.reshape(-1, 4) * cfg.lr_rotation + r_bias, dim=-1
        ).unsqueeze(0)
        o_bias = math.log(cfg.opacity_bias / (1.0 - cfg.opacity_bias))
        opac = torch.sigmoid(
            raw_o.reshape(-1) * cfg.lr_opacity + o_bias
        ).unsqueeze(0)
        sh0 = raw_dc.reshape(-1, 3) * cfg.lr_features_dc
        colors = _srgb_to_linear_torch(
            (sh0 * _SH_C0 + 0.5).clamp(0.0, 1.0)
        ).unsqueeze(0)
        return Gaussians3D(xyz, scales, quats, colors, opac)

    def forward(self, x: SparseTensor) -> Gaussians3D:
        """Decode ``(M, 8)`` SLat features into canonical Z-up ``Gaussians3D``."""
        h = x.replace(
            self.input_layer(x.feats)
            + self.pos_embedder(x.coords[:, 1:]).to(x.feats.dtype)
        )
        even_p = _partition_windows(x.coords, self.cfg.window_size, 0)
        odd_p = _partition_windows(
            x.coords, self.cfg.window_size, self.cfg.window_size // 2
        )
        for idx, blk in enumerate(self.blocks):
            h = blk(h, even_p if idx % 2 == 0 else odd_p)
        feats_fp32 = F.layer_norm(h.feats.float(), (h.feats.shape[-1],))
        out_w = self.out_layer.weight.float()
        out_b = self.out_layer.bias.float()
        head_logits = F.linear(feats_fp32, out_w, out_b)
        return self._to_gaussians(head_logits, x.coords)


def normalize_pointmap_object_centric(
    pointmap: torch.Tensor,
    mask: torch.Tensor,
    scale_override: torch.Tensor | None = None,
    shift_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize ``(3, H, W)`` pointmap via ``ObjectCentricSSI``."""
    pm_hw = (pointmap.shape[1], pointmap.shape[2])
    m_in = mask[None] if mask.ndim == 2 else mask
    m_res = F.interpolate(m_in[None].float(), size=pm_hw, mode="nearest")[0, 0]
    pm_flat = pointmap.reshape(3, -1).float()
    mask_pts = pm_flat[:, m_res.reshape(-1) > 0.5]
    if scale_override is not None and shift_override is not None:
        scale = scale_override.float()
        shift = shift_override.float()
    elif mask_pts.numel() == 0 or not bool(mask_pts.isfinite().any()):
        scale = torch.ones(3, dtype=torch.float32, device=pointmap.device)
        shift = torch.zeros(3, dtype=torch.float32, device=pointmap.device)
    else:
        shift = torch.nanmedian(mask_pts, dim=-1).values
        centered = pm_flat - shift.unsqueeze(-1)
        max_dims = centered.abs().max(dim=0).values
        scale = torch.nanmedian(max_dims, dim=-1).values.expand(3)
    safe_scale = scale.clamp(min=1e-6)
    norm_pm = (pointmap.float() - shift[:, None, None]) / safe_scale[
        :, None, None
    ]
    return norm_pm, scale, shift


def decode_scale_shift_invariant_pose(
    raw_6d: torch.Tensor,
    raw_translation: torch.Tensor,
    raw_log_scale: torch.Tensor,
    scene_scale: torch.Tensor,
    scene_shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode ``ScaleShiftInvariant`` layout into ``(R, t, s)`` in PyTorch3D."""
    mean_6d = ROTATION_6D_MEAN.to(raw_6d.device, torch.float32)
    std_6d = ROTATION_6D_STD.to(raw_6d.device, torch.float32)
    rot_6d = raw_6d.float().reshape(-1, 6)[0] * std_6d + mean_6d
    rot = rotation_6d_to_matrix(rot_6d)
    x_scale = torch.exp(raw_log_scale.float().reshape(-1, 3)[0])
    x_trans = raw_translation.float().reshape(-1, 3)[0]
    sc = scene_scale.float().reshape(3).to(raw_6d.device)
    sh = scene_shift.float().reshape(3).to(raw_6d.device)
    inst_scale = (x_scale * sc).mean().expand(3)
    inst_trans = x_trans * sc + sh
    return rot, inst_trans, inst_scale


def _build_dino_embedder(spec: dict[str, Any]) -> DinoEmbedder:
    vit_cfg = DinoViTConfig(
        img_size=int(spec.get("img_size", spec.get("input_size", 518))),
        patch_size=int(spec.get("patch_size", 14)),
        embed_dim=int(spec.get("embed_dim", 1024)),
        depth=int(spec.get("depth", 24)),
        num_heads=int(spec.get("num_heads", 16)),
        mlp_ratio=float(spec.get("mlp_ratio", 4.0)),
        num_register_tokens=int(spec.get("num_register_tokens", 4)),
    )
    return DinoEmbedder(
        DinoEmbedderConfig(
            vit=vit_cfg,
            input_size=int(spec.get("input_size", 518)),
            normalize_images=bool(spec.get("normalize_images", True)),
            prenorm_features=bool(spec.get("prenorm_features", False)),
        )
    )


def _build_embedder_fuser(fuser_cfg: dict[str, Any]) -> EmbedderFuser:
    embedders: list[DinoEmbedder | PointPatchEmbed] = []
    kwarg_specs: list[tuple[tuple[str, str], ...]] = []
    for entry in fuser_cfg["embedder_list"]:
        mod_cfg = _cfg_dict(entry[0])
        target = str(mod_cfg.get("_target_", ""))
        if "PointPatchEmbed" in target:
            pe_cfg = PointEmbedConfig(
                input_size=int(mod_cfg.get("input_size", 256)),
                patch_size=int(mod_cfg.get("patch_size", 8)),
                embed_dim=int(mod_cfg.get("embed_dim", 512)),
                num_heads=int(mod_cfg.get("num_heads", 16)),
                mlp_ratio=float(mod_cfg.get("mlp_ratio", 2.0)),
                remap_output=str(mod_cfg.get("remap_output", "linear")),
            )
            embedders.append(PointPatchEmbed(pe_cfg))
        else:
            embedders.append(_build_dino_embedder(mod_cfg))
        kwarg_specs.append(tuple((str(k), str(p)) for k, p in entry[1]))
    mult = float(fuser_cfg.get("projection_net_hidden_dim_multiplier", 4.0))
    return EmbedderFuser(embedders, kwarg_specs, proj_mult=mult)


def _parse_latent_specs(
    backbone_cfg: dict[str, Any],
) -> tuple[LatentSpec, ...]:
    specs: list[LatentSpec] = []
    res_default = int(backbone_cfg.get("resolution", 16))
    ps_default = int(backbone_cfg.get("patch_size", 1))
    for name, raw_l in _cfg_dict(backbone_cfg["latent_mapping"]).items():
        ld = _cfg_dict(raw_l)
        pos_raw = _cfg_dict(ld.get("pos_embedder", {}))
        is_shape = "ShapePosition" in str(pos_raw.get("_target_", "")) or (
            name == "shape" and "token_len" not in ld
        )
        res = int(pos_raw.get("resolution", res_default))
        ps = int(pos_raw.get("patch_size", ps_default))
        tok_len = int(ld.get("token_len", pos_raw.get("token_len", 1)))
        if is_shape:
            tok_len = (res // ps) ** 3
        specs.append(
            LatentSpec(
                name=str(name),
                in_channels=int(ld["in_channels"]),
                token_len=tok_len,
                resolution=res,
                patch_size=ps,
                learned_pos=not is_shape,
            )
        )
    return tuple(specs)


def build_ss_stage_from_config(
    cfg: dict[str, Any],
) -> tuple[EmbedderFuser, MOTSparseStructureFlow]:
    """Instantiate Stage-1 ``EmbedderFuser`` and ``MOTSparseStructureFlow``."""
    mod = _cfg_dict(cfg["module"])
    fuser = _build_embedder_fuser(
        _cfg_dict(_cfg_dict(mod["condition_embedder"])["backbone"])
    )
    gen_bb = _cfg_dict(
        _cfg_dict(_cfg_dict(mod["generator"])["backbone"])["reverse_fn"]
    )["backbone"]
    bb = _cfg_dict(gen_bb)
    share_raw = _cfg_dict(bb["latent_share_transformer"])
    shared_key = next(iter(share_raw))
    shared_vals = tuple(str(v) for v in share_raw[shared_key])
    flow_cfg = MotFlowConfig(
        model_channels=int(bb["model_channels"]),
        cond_channels=int(bb["cond_channels"]),
        num_blocks=int(bb["num_blocks"]),
        num_heads=int(bb["num_heads"]),
        mlp_ratio=float(bb.get("mlp_ratio", 4.0)),
        latent_specs=_parse_latent_specs(bb),
        shared_group=(str(shared_key), shared_vals),
        is_shortcut_model=bool(bb.get("is_shortcut_model", True)),
        force_zeros_cond=bool(bb.get("force_zeros_cond", True)),
    )
    return fuser, MOTSparseStructureFlow(flow_cfg)


def build_ss_decoder_from_config(cfg: dict[str, Any]) -> SparseStructureDecoder:
    """Instantiate ``SparseStructureDecoder`` from ``ss_decoder.yaml``."""
    dec_cfg = SsDecoderConfig(
        out_channels=int(cfg.get("out_channels", 1)),
        latent_channels=int(cfg.get("latent_channels", 8)),
        num_res_blocks=int(cfg.get("num_res_blocks", 2)),
        num_res_blocks_middle=int(cfg.get("num_res_blocks_middle", 2)),
        channels=tuple(int(c) for c in cfg["channels"]),
    )
    return SparseStructureDecoder(dec_cfg)


def build_slat_stage_from_config(
    cfg: dict[str, Any],
) -> tuple[EmbedderFuser, SLatFlowModel]:
    """Instantiate Stage-2 ``EmbedderFuser`` and ``SLatFlowModel``."""
    mod = _cfg_dict(cfg["module"])
    fuser = _build_embedder_fuser(
        _cfg_dict(_cfg_dict(mod["condition_embedder"])["backbone"])
    )
    bb = _cfg_dict(
        _cfg_dict(
            _cfg_dict(_cfg_dict(mod["generator"])["backbone"])["reverse_fn"]
        )["backbone"]
    )
    flow_cfg = SlatFlowConfig(
        resolution=int(bb.get("resolution", 64)),
        in_channels=int(bb.get("in_channels", 8)),
        out_channels=int(bb.get("out_channels", 8)),
        model_channels=int(bb["model_channels"]),
        cond_channels=int(bb["cond_channels"]),
        num_blocks=int(bb["num_blocks"]),
        num_heads=int(bb["num_heads"]),
        mlp_ratio=float(bb.get("mlp_ratio", 4.0)),
        patch_size=int(bb.get("patch_size", 2)),
        num_io_res_blocks=int(bb.get("num_io_res_blocks", 2)),
        io_block_channels=tuple(int(c) for c in bb["io_block_channels"]),
        qk_rms_norm=bool(bb.get("qk_rms_norm", True)),
        force_zeros_cond=bool(bb.get("force_zeros_cond", True)),
    )
    return fuser, SLatFlowModel(flow_cfg)


def build_slat_decoder_from_config(cfg: dict[str, Any]) -> SLatGaussianDecoder:
    """Instantiate ``SLatGaussianDecoder`` from ``slat_decoder_gs.yaml``."""
    rep = _cfg_dict(cfg["representation_config"])
    lr = _cfg_dict(rep["lr"])
    dec_cfg = GsDecoderConfig(
        resolution=int(cfg.get("resolution", 64)),
        model_channels=int(cfg["model_channels"]),
        latent_channels=int(cfg.get("latent_channels", 8)),
        num_blocks=int(cfg["num_blocks"]),
        num_heads=int(cfg["num_heads"]),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        window_size=int(cfg.get("window_size", 8)),
        num_gaussians=int(rep["num_gaussians"]),
        voxel_size=float(rep.get("voxel_size", 1.5)),
        perturb_offset=bool(rep.get("perturb_offset", True)),
        min_kernel_size=float(rep.get("3d_filter_kernel_size", 0.0009)),
        scaling_bias=float(rep.get("scaling_bias", 0.004)),
        opacity_bias=float(rep.get("opacity_bias", 0.1)),
        scaling_activation=str(rep.get("scaling_activation", "softplus")),
        lr_xyz=float(lr.get("_xyz", 1.0)),
        lr_features_dc=float(lr.get("_features_dc", 1.0)),
        lr_opacity=float(lr.get("_opacity", 1.0)),
        lr_scaling=float(lr.get("_scaling", 1.0)),
        lr_rotation=float(lr.get("_rotation", 0.1)),
    )
    return SLatGaussianDecoder(dec_cfg)
