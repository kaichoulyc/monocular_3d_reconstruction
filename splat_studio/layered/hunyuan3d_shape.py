"""Pure-PyTorch Hunyuan3D-2.1 shape DiT, ShapeVAE decoder, and octree MC."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from diffusers.models.attention import FeedForward
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure
from torch import nn
from transformers import Dinov2Config, Dinov2Model


@dataclass(frozen=True)
class HunyuanShapeConfig:
    """Hyperparameters for Hunyuan3D-2.1 shape generation."""

    num_latents: int = 4096
    in_channels: int = 64
    hidden_size: int = 2048
    context_dim: int = 1024
    depth: int = 21
    num_heads: int = 16
    num_moe_layers: int = 6
    num_experts: int = 8
    moe_top_k: int = 2
    vae_width: int = 1024
    vae_heads: int = 16
    vae_decoder_layers: int = 16
    vae_num_freqs: int = 8
    vae_scale_factor: float = 1.0039506158752403
    num_inference_steps: int = 30
    guidance_scale: float = 5.0
    octree_resolution: int = 256
    box_bounds: float = 1.01
    chunk_size: int = 8192
    image_size: int = 512
    dino_image_size: int = 518
    border_ratio: float = 0.15


@dataclass(frozen=True)
class HunyuanShapeMesh:
    """Extracted watertight sculpted 3D mesh in Hunyuan canonical space."""

    vertices: npt.NDArray[np.float32]
    faces: npt.NDArray[np.int32]
    vertex_normals: npt.NDArray[np.float32]


def _recenter_rgba(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    border_ratio: float,
) -> npt.NDArray[np.uint8]:
    """Crop foreground, center in square canvas on white background."""
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(mask >= 128)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Input foreground mask is empty.")
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = max(1, y1 - y0), max(1, x1 - x0)
    side = max(h, w)
    desired = max(1, int(side * (1.0 - border_ratio)))
    scale = desired / max(bh, bw)
    nh, nw = max(1, int(bh * scale)), max(1, int(bw * scale))
    oy, ox = (side - nh) // 2, (side - nw) // 2
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_a = (mask[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None]
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    rsz_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp).astype(
        np.float32
    )
    rsz_a = cv2.resize(crop_a[..., 0], (nw, nh), interpolation=interp)[
        ..., None
    ]
    comp = rsz_rgb * rsz_a + 255.0 * (1.0 - rsz_a)
    canvas[oy : oy + nh, ox : ox + nw] = np.clip(comp, 0.0, 255.0).astype(
        np.uint8
    )
    return canvas


def prepare_shape_image(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    config: HunyuanShapeConfig | None = None,
) -> torch.Tensor:
    """Prepare centered ``[1, 3, 518, 518]`` DINOv2-normalized tensor."""
    cfg = config or HunyuanShapeConfig()
    centered = _recenter_rgba(rgb, mask, cfg.border_ratio)
    sq = cv2.resize(
        centered,
        (cfg.image_size, cfg.image_size),
        interpolation=cv2.INTER_CUBIC,
    )
    img_t = torch.from_numpy(sq).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    img_t = F.interpolate(
        img_t,
        size=(cfg.dino_image_size, cfg.dino_image_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out: torch.Tensor = (img_t - mean) / std
    return out


def _dinov2_config(image_size: int) -> Any:
    return Dinov2Config(  # type: ignore[no-untyped-call]
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.0,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=1024,
        image_size=image_size,
        initializer_range=0.02,
        layer_norm_eps=1e-6,
        layerscale_value=1.0,
        mlp_ratio=4,
        num_attention_heads=16,
        num_channels=3,
        num_hidden_layers=24,
        patch_size=14,
        qkv_bias=True,
        use_swiglu_ffn=False,
    )


class DinoV2Conditioner(nn.Module):
    """DINOv2-Large conditioner loaded from the Hunyuan3D-2.1 checkpoint."""

    def __init__(self, image_size: int = 518) -> None:
        super().__init__()
        self.model = Dinov2Model(_dinov2_config(image_size))
        self.num_patches = (image_size // 14) ** 2 + 1

    @torch.no_grad()
    def forward(self, image_norm: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` normalized image to ``[B, P, 1024]``."""
        out: torch.Tensor = self.model(image_norm).last_hidden_state
        return out


class _Timesteps(nn.Module):
    def __init__(self, num_channels: int, max_period: int = 10000) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.num_channels // 2
        exp = (
            -math.log(self.max_period)
            * torch.arange(half, dtype=torch.float32, device=timesteps.device)
            / half
        )
        emb = timesteps[:, None].float() * torch.exp(exp)[None, :]
        out = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.num_channels % 2 == 1:
            out = F.pad(out, (0, 1))
        return out


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int) -> None:
        super().__init__()
        self.time_embed = _Timesteps(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, freq_dim, bias=True),
            nn.GELU(),
            nn.Linear(freq_dim, hidden_size, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.time_embed(t).to(self.mlp[0].weight.dtype)
        out: torch.Tensor = self.mlp(t_freq).unsqueeze(1)
        return out


class _DiTMLP(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(self.gelu(self.fc1(x)))
        return out


class _MoEGate(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.n_routed_experts = num_experts
        self.weight = nn.Parameter(torch.empty(num_experts, dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        scores = F.linear(flat, self.weight, None).softmax(dim=-1)
        weights, indices = torch.topk(
            scores, k=self.top_k, dim=-1, sorted=False
        )
        return indices, weights


class _MoEBlock(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.moe_top_k = top_k
        self.experts = nn.ModuleList(
            [
                FeedForward(
                    dim,
                    dropout=0.0,
                    activation_fn="gelu",
                    final_dropout=False,
                    inner_dim=dim * 4,
                    bias=True,
                )
                for _ in range(num_experts)
            ]
        )
        self.gate = _MoEGate(dim, num_experts, top_k)
        self.shared_experts = FeedForward(
            dim,
            dropout=0.0,
            activation_fn="gelu",
            final_dropout=False,
            inner_dim=dim * 4,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        topk_idx, topk_w = self.gate(hidden_states)
        flat_x = hidden_states.view(-1, orig_shape[-1])
        flat_idx = topk_idx.view(-1)
        order = flat_idx.argsort()
        counts = torch.bincount(flat_idx, minlength=len(self.experts)).cumsum(0)
        tok_idxs = order // self.moe_top_k
        cache = torch.zeros_like(flat_x)
        flat_w = topk_w.view(-1, 1)
        start = 0
        for i, end_t in enumerate(counts.tolist()):
            end = int(end_t)
            if start < end:
                sel = tok_idxs[start:end]
                out = self.experts[i](flat_x[sel]) * flat_w[order[start:end]]
                cache = cache.to(out.dtype)
                cache.index_add_(0, sel, out)
            start = end
        shared: torch.Tensor = self.shared_experts(hidden_states)
        return cache.view(*orig_shape) + shared


class _DiTSelfAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(
            self.head_dim, elementwise_affine=True, eps=1e-6
        )
        self.k_norm = nn.RMSNorm(
            self.head_dim, elementwise_affine=True, eps=1e-6
        )
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        # Match upstream HunYuanDiTPlain interleaved cat -> view -> split layout.
        qkv = torch.cat((self.to_q(x), self.to_k(x), self.to_v(x)), dim=-1)
        qkv = qkv.view(1, -1, self.num_heads, self.head_dim * 3)
        q, k, v = torch.split(qkv, self.head_dim, dim=-1)
        q = q.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)
        proj: torch.Tensor = self.out_proj(out.transpose(1, 2).reshape(b, n, c))
        return proj


class _DiTCrossAttn(nn.Module):
    def __init__(self, qdim: int, kdim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = qdim // num_heads
        self.to_q = nn.Linear(qdim, qdim, bias=False)
        self.to_k = nn.Linear(kdim, qdim, bias=False)
        self.to_v = nn.Linear(kdim, qdim, bias=False)
        self.q_norm = nn.RMSNorm(
            self.head_dim, elementwise_affine=True, eps=1e-6
        )
        self.k_norm = nn.RMSNorm(
            self.head_dim, elementwise_affine=True, eps=1e-6
        )
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, s1, c = x.shape
        s2 = int(y.shape[1])
        # Match upstream HunYuanDiTPlain interleaved cat -> view -> split layout.
        q = self.to_q(x).view(b, s1, self.num_heads, self.head_dim)
        kv = torch.cat((self.to_k(y), self.to_v(y)), dim=-1)
        kv = kv.view(1, -1, self.num_heads, self.head_dim * 2)
        k, v = torch.split(kv, self.head_dim, dim=-1)
        k = k.reshape(b, s2, self.num_heads, self.head_dim)
        v = v.reshape(b, s2, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        proj: torch.Tensor = self.out_proj(
            out.transpose(1, 2).reshape(b, s1, c)
        )
        return proj


class _DiTBlock(nn.Module):
    def __init__(
        self,
        cfg: HunyuanShapeConfig,
        skip_connection: bool,
        use_moe: bool,
    ) -> None:
        super().__init__()
        h = cfg.hidden_size
        self.norm1 = nn.LayerNorm(h, elementwise_affine=True, eps=1e-6)
        self.attn1 = _DiTSelfAttn(h, cfg.num_heads)
        self.norm2 = nn.LayerNorm(h, elementwise_affine=True, eps=1e-6)
        self.attn2 = _DiTCrossAttn(h, cfg.context_dim, cfg.num_heads)
        self.norm3 = nn.LayerNorm(h, elementwise_affine=True, eps=1e-6)
        self.skip_linear: nn.Linear | None = None
        self.skip_norm: nn.LayerNorm | None = None
        if skip_connection:
            self.skip_norm = nn.LayerNorm(h, elementwise_affine=True, eps=1e-6)
            self.skip_linear = nn.Linear(2 * h, h)
        self.use_moe = use_moe
        self.moe: _MoEBlock | None = None
        self.mlp: _DiTMLP | None = None
        if use_moe:
            self.moe = _MoEBlock(h, cfg.num_experts, cfg.moe_top_k)
        else:
            self.mlp = _DiTMLP(h)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        skip_value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.skip_linear is not None and skip_value is not None:
            x = self.skip_linear(torch.cat([skip_value, x], dim=-1))
            assert self.skip_norm is not None
            x = self.skip_norm(x)
        x = x + self.attn1(self.norm1(x))
        x = x + self.attn2(self.norm2(x), cond)
        ff_in = self.norm3(x)
        if self.moe is not None:
            out_moe: torch.Tensor = x + self.moe(ff_in)
            return out_moe
        assert self.mlp is not None
        out_mlp: torch.Tensor = x + self.mlp(ff_in)
        return out_mlp


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(
            hidden_size, elementwise_affine=True, eps=1e-6
        )
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.linear(self.norm_final(x)[:, 1:])
        return out


class HunYuanDiTPlain(nn.Module):
    """Pure-PyTorch Hunyuan3D-2.1 MoE flow-matching Diffusion Transformer."""

    def __init__(self, config: HunyuanShapeConfig | None = None) -> None:
        super().__init__()
        cfg = config or HunyuanShapeConfig()
        self.depth = cfg.depth
        self.x_embedder = nn.Linear(cfg.in_channels, cfg.hidden_size, bias=True)
        self.t_embedder = _TimestepEmbedder(
            cfg.hidden_size, cfg.hidden_size * 4
        )
        half = cfg.depth // 2
        self.blocks = nn.ModuleList(
            [
                _DiTBlock(
                    cfg,
                    skip_connection=layer > half,
                    use_moe=(cfg.depth - layer) <= cfg.num_moe_layers,
                )
                for layer in range(cfg.depth)
            ]
        )
        self.final_layer = _FinalLayer(cfg.hidden_size, cfg.in_channels)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow velocity for ``x`` ``[B, L, C]`` at ``t`` in [0, 1]."""
        t_emb = self.t_embedder(t)
        h = torch.cat([t_emb, self.x_embedder(x)], dim=1)
        skips: list[torch.Tensor] = []
        half = self.depth // 2
        for layer, block in enumerate(self.blocks):
            skip_val = None if layer <= half else skips.pop()
            h = block(h, cond, skip_value=skip_val)
            if layer < half:
                skips.append(h)
        out: torch.Tensor = self.final_layer(h)
        return out


class _FourierEmbedder(nn.Module):
    frequencies: torch.Tensor

    def __init__(self, num_freqs: int = 8, include_pi: bool = False) -> None:
        super().__init__()
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        if include_pi:
            freqs = freqs * math.pi
        self.register_buffer("frequencies", freqs, persistent=False)
        self.out_dim = 3 * (num_freqs * 2 + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed = (x[..., None] * self.frequencies.to(x.dtype)).reshape(
            *x.shape[:-1], -1
        )
        return torch.cat([x, embed.sin(), embed.cos()], dim=-1)


class _VAEMLP(nn.Module):
    def __init__(self, width: int, expand_ratio: int = 4) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, width * expand_ratio)
        self.c_proj = nn.Linear(width * expand_ratio, width)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.c_proj(self.gelu(self.c_fc(x)))
        return out


class _QKVNormAttn(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        hd = width // heads
        self.q_norm = nn.LayerNorm(hd, elementwise_affine=True, eps=1e-6)
        self.k_norm = nn.LayerNorm(hd, elementwise_affine=True, eps=1e-6)

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        b, n, w = qkv.shape
        ch = w // self.heads // 3
        q, k, v = torch.split(qkv.view(b, n, self.heads, -1), ch, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(b, n, -1)


class _VAESelfAttn(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.c_qkv = nn.Linear(width, width * 3, bias=False)
        self.c_proj = nn.Linear(width, width)
        self.attention = _QKVNormAttn(width, heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.c_proj(self.attention(self.c_qkv(x)))
        return out


class _VAEResBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
        self.attn = _VAESelfAttn(width, heads)
        self.ln_2 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
        self.mlp = _VAEMLP(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        out: torch.Tensor = x + self.mlp(self.ln_2(x))
        return out


class _VAETransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList(
            [_VAEResBlock(width, heads) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class _QKVCrossNormAttn(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        hd = width // heads
        self.q_norm = nn.LayerNorm(hd, elementwise_affine=True, eps=1e-6)
        self.k_norm = nn.LayerNorm(hd, elementwise_affine=True, eps=1e-6)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q.shape
        nk = int(kv.shape[1])
        ch = int(kv.shape[2]) // self.heads // 2
        q_h = q.view(b, nq, self.heads, -1)
        k_h, v_h = torch.split(kv.view(b, nk, self.heads, -1), ch, dim=-1)
        q_h = self.q_norm(q_h).transpose(1, 2)
        k_h = self.k_norm(k_h).transpose(1, 2)
        v_h = v_h.transpose(1, 2)
        out = F.scaled_dot_product_attention(q_h, k_h, v_h)
        return out.transpose(1, 2).reshape(b, nq, -1)


class _VAECrossAttn(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.c_q = nn.Linear(width, width, bias=False)
        self.c_kv = nn.Linear(width, width * 2, bias=False)
        self.c_proj = nn.Linear(width, width)
        self.attention = _QKVCrossNormAttn(width, heads)

    def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.c_proj(
            self.attention(self.c_q(x), self.c_kv(data))
        )
        return out


class _VAEResCrossBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
        self.ln_2 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
        self.ln_3 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
        self.attn = _VAECrossAttn(width, heads)
        self.mlp = _VAEMLP(width)

    def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        out: torch.Tensor = x + self.mlp(self.ln_3(x))
        return out


class _GeoDecoder(nn.Module):
    def __init__(
        self, embedder: _FourierEmbedder, width: int, heads: int
    ) -> None:
        super().__init__()
        self.fourier_embedder = embedder
        self.query_proj = nn.Linear(embedder.out_dim, width)
        self.cross_attn_decoder = _VAEResCrossBlock(width, heads)
        self.ln_post = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, 1)

    def forward(
        self, queries: torch.Tensor, latents: torch.Tensor
    ) -> torch.Tensor:
        q_emb = self.query_proj(
            self.fourier_embedder(queries).to(latents.dtype)
        )
        x = self.cross_attn_decoder(q_emb, latents)
        out: torch.Tensor = self.output_proj(self.ln_post(x))
        return out


class ShapeDecoderVAE(nn.Module):
    """Inference-only decoder half of Hunyuan3D-2.1 ``ShapeVAE``."""

    def __init__(self, config: HunyuanShapeConfig | None = None) -> None:
        super().__init__()
        cfg = config or HunyuanShapeConfig()
        self.scale_factor = cfg.vae_scale_factor
        self.fourier_embedder = _FourierEmbedder(
            num_freqs=cfg.vae_num_freqs, include_pi=False
        )
        self.post_kl = nn.Linear(cfg.in_channels, cfg.vae_width)
        self.transformer = _VAETransformer(
            cfg.vae_width, cfg.vae_decoder_layers, cfg.vae_heads
        )
        self.geo_decoder = _GeoDecoder(
            self.fourier_embedder, cfg.vae_width, cfg.vae_heads
        )

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Transform denoised DiT latents into decoder token features."""
        scaled = latents / self.scale_factor
        out: torch.Tensor = self.transformer(self.post_kl(scaled))
        return out

    @torch.no_grad()
    def query_sdf(
        self,
        queries: torch.Tensor,
        decoded_latents: torch.Tensor,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        """Query SDF logits at ``[N, 3]`` coordinates in chunks."""
        chunks: list[torch.Tensor] = []
        total = int(queries.shape[0])
        for start in range(0, total, chunk_size):
            q = queries[start : start + chunk_size].unsqueeze(0)
            q = q.to(decoded_latents.dtype)
            out = self.geo_decoder(q, decoded_latents)[0, :, 0]
            chunks.append(out.float())
        return torch.cat(chunks, dim=0)


def _octree_levels(target_res: int, min_res: int = 40) -> list[int]:
    levels: list[int] = []
    cur = target_res
    if cur < min_res:
        return [cur]
    while cur >= min_res:
        levels.append(cur)
        cur //= 2
    levels.reverse()
    return levels


def _near_surface_mask(grid: torch.Tensor, level: float = 0.0) -> torch.Tensor:
    valid = grid > -9000.0
    sign = torch.sign(grid.float() - level)
    same = torch.ones_like(valid)
    for dim in (0, 1, 2):
        lo = torch.roll(sign, shifts=1, dims=dim)
        hi = torch.roll(sign, shifts=-1, dims=dim)
        v_lo = torch.roll(valid, shifts=1, dims=dim)
        v_hi = torch.roll(valid, shifts=-1, dims=dim)
        lo_safe = torch.where(v_lo, lo, sign)
        hi_safe = torch.where(v_hi, hi, sign)
        same &= (lo_safe == sign) & (hi_safe == sign)
    return ((~same) | (grid.abs() < 0.95)) & valid


def _dilate_bool_3d(mask: torch.Tensor, steps: int = 1) -> torch.Tensor:
    out = mask.float()[None, None]
    for _ in range(steps):
        out = F.max_pool3d(out, kernel_size=3, stride=1, padding=1)
    return out[0, 0] > 0.5


def _dense_grid_coords(
    res: int, bounds: float, device: torch.device
) -> tuple[torch.Tensor, int]:
    axis = torch.linspace(-bounds, bounds, res + 1, device=device)
    gx, gy, gz = torch.meshgrid(axis, axis, axis, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    return pts, res + 1


@dataclass(frozen=True)
class _OctreeCtx:
    vae: ShapeDecoderVAE
    decoded: torch.Tensor
    cfg: HunyuanShapeConfig


def _refine_octree_grid(
    prev: torch.Tensor,
    level_res: int,
    ctx: _OctreeCtx,
    expand_coarse: bool,
) -> torch.Tensor:
    device = prev.device
    size = level_res + 1
    active = _near_surface_mask(prev, 0.0)
    if expand_coarse:
        active = _dilate_bool_3d(active, 1)
    cx, cy, cz = torch.nonzero(active, as_tuple=True)
    nxt_mask = torch.zeros((size, size, size), dtype=torch.bool, device=device)
    nxt_mask[
        (cx * 2).clamp(max=size - 1),
        (cy * 2).clamp(max=size - 1),
        (cz * 2).clamp(max=size - 1),
    ] = True
    nxt_mask = _dilate_bool_3d(nxt_mask, 1 if expand_coarse else 2)
    nidx = torch.nonzero(nxt_mask, as_tuple=True)
    step = (2.0 * ctx.cfg.box_bounds) / float(level_res)
    pts = torch.stack(nidx, dim=1).float() * step - ctx.cfg.box_bounds
    sdf = ctx.vae.query_sdf(pts, ctx.decoded, chunk_size=ctx.cfg.chunk_size)
    grid = torch.full(
        (size, size, size), -10000.0, dtype=torch.float32, device=device
    )
    grid[nidx] = sdf
    return grid


def _strip_nonfinite_mesh(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]:
    """Drop vertices with NaN/Inf coords and any faces referencing them."""
    v_ok = np.isfinite(verts).all(axis=1)
    if bool(v_ok.all()):
        return verts, faces
    f_ok = v_ok[faces].all(axis=1)
    faces_kept = faces[f_ok]
    used_v = np.unique(faces_kept)
    remap = np.full(len(verts), -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    return verts[used_v], remap[faces_kept]


def _filter_floater_components(
    verts: npt.NDArray[np.float32],
    faces: npt.NDArray[np.int32],
    min_area_frac: float = 0.02,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]:
    """Keep connected mesh components with area >= ``min_area_frac``."""
    if len(faces) == 0:
        return verts, faces
    n_v = len(verts)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    graph = coo_matrix((data, (rows, cols)), shape=(n_v, n_v))
    n_comp, labels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return verts, faces
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    comp_ids = labels[faces[:, 0]]
    comp_area = np.bincount(comp_ids, weights=areas, minlength=n_comp)
    keep_comp = comp_area >= float(comp_area.sum()) * min_area_frac
    if not np.any(keep_comp):
        keep_comp[int(np.argmax(comp_area))] = True
    keep_f = keep_comp[comp_ids]
    faces_kept = faces[keep_f]
    used_v = np.unique(faces_kept)
    remap = np.full(n_v, -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    return verts[used_v], remap[faces_kept]


def compute_vertex_normals(
    verts: npt.NDArray[np.float32], faces: npt.NDArray[np.int32]
) -> npt.NDArray[np.float32]:
    """Compute area-weighted outward unit vertex normals."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    acc = np.zeros_like(verts, dtype=np.float32)
    np.add.at(acc, faces[:, 0], tri_n)
    np.add.at(acc, faces[:, 1], tri_n)
    np.add.at(acc, faces[:, 2], tri_n)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.where(norms > 1e-8, acc / np.maximum(norms, 1e-8), fallback)


def extract_mesh_octree(
    vae: ShapeDecoderVAE,
    latents: torch.Tensor,
    config: HunyuanShapeConfig | None = None,
) -> HunyuanShapeMesh:
    """Decode ShapeVAE latents via coarse-to-fine octree Marching Cubes."""
    cfg = config or HunyuanShapeConfig()
    decoded = vae.decode_latents(latents)
    levels = _octree_levels(cfg.octree_resolution)
    pts0, sz0 = _dense_grid_coords(levels[0], cfg.box_bounds, latents.device)
    grid = vae.query_sdf(pts0, decoded, chunk_size=cfg.chunk_size).view(
        sz0, sz0, sz0
    )
    ctx = _OctreeCtx(vae=vae, decoded=decoded, cfg=cfg)
    for idx, res in enumerate(levels[1:], start=1):
        expand_coarse = idx < len(levels) - 1
        grid = _refine_octree_grid(grid, res, ctx, expand_coarse=expand_coarse)
    vol = grid.cpu().numpy()
    vol[vol == -10000.0] = np.nan
    verts_raw, faces_raw, _, _ = measure.marching_cubes(  # type: ignore[no-untyped-call]
        vol, level=0.0, method="lewiner"
    )
    grid_sz = float(cfg.octree_resolution + 1)
    verts = (
        verts_raw / grid_sz * (2.0 * cfg.box_bounds) - cfg.box_bounds
    ).astype(np.float32)
    # Match upstream export_to_trimesh face winding flip.
    faces = np.ascontiguousarray(faces_raw[:, ::-1], dtype=np.int32)
    verts, faces = _strip_nonfinite_mesh(verts, faces)
    verts, faces = _filter_floater_components(verts, faces)
    normals = compute_vertex_normals(verts, faces)
    return HunyuanShapeMesh(vertices=verts, faces=faces, vertex_normals=normals)


def _load_ckpt_dict(ckpt_path: Path) -> dict[str, Any]:
    raw: Any = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(f"Unexpected checkpoint format in {ckpt_path}")
    return raw


def _strict_load(
    module: nn.Module, state: dict[str, torch.Tensor], label: str
) -> None:
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{label} weight mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )


def _filter_vae_decoder_state(
    raw_vae: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    prefixes = ("post_kl.", "transformer.", "geo_decoder.")
    return {k: v for k, v in raw_vae.items() if k.startswith(prefixes)}


def _flow_match_sigmas(steps: int, device: torch.device) -> torch.Tensor:
    base = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    sigmas = torch.from_numpy(base).to(device=device)
    return torch.cat(
        [sigmas, torch.ones(1, device=device, dtype=torch.float32)]
    )


def _encode_conditioner_batch(
    ckpt: dict[str, Any],
    images: list[torch.Tensor],
    device: torch.device,
    cfg: HunyuanShapeConfig,
) -> list[torch.Tensor]:
    cond_model = DinoV2Conditioner(cfg.dino_image_size)
    cond_state = {
        k.removeprefix("main_image_encoder."): v
        for k, v in ckpt["conditioner"].items()
    }
    _strict_load(cond_model, cond_state, "HunyuanShape conditioner")
    cond_model = cond_model.to(device=device, dtype=torch.float16).eval()
    pairs: list[torch.Tensor] = []
    with torch.no_grad():
        for img_norm in images:
            feat = cond_model(img_norm.to(device=device, dtype=torch.float16))
            pairs.append(torch.cat([feat, torch.zeros_like(feat)], dim=0))
    del cond_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pairs


def _denoise_dit_batch(
    ckpt: dict[str, Any],
    cond_pairs: list[torch.Tensor],
    device: torch.device,
    cfg: HunyuanShapeConfig,
) -> list[torch.Tensor]:
    dit = HunYuanDiTPlain(cfg)
    _strict_load(dit, ckpt["model"], "HunyuanShape DiT")
    dit = dit.to(device=device, dtype=torch.float16).eval()
    sigmas = _flow_match_sigmas(cfg.num_inference_steps, device)
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for cond_pair in cond_pairs:
            gen = torch.Generator(device=device).manual_seed(42)
            lat = torch.randn(
                (1, cfg.num_latents, cfg.in_channels),
                generator=gen,
                device=device,
                dtype=torch.float16,
            )
            for idx in range(cfg.num_inference_steps):
                t_val = sigmas[idx].expand(2).to(torch.float16)
                pred = dit(torch.cat([lat, lat], dim=0), t_val, cond_pair)
                p_c, p_u = pred.chunk(2, dim=0)
                vel = p_u + cfg.guidance_scale * (p_c - p_u)
                dt = (sigmas[idx + 1] - sigmas[idx]).float()
                lat = (lat.float() + dt * vel.float()).to(torch.float16)
            outs.append(lat)
    del dit
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outs


def run_hunyuan3d_shape_batch(
    ckpt_path: Path,
    items: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]],
    device: torch.device,
    config: HunyuanShapeConfig | None = None,
) -> list[HunyuanShapeMesh]:
    """Load each Shape stage once and generate meshes for all ``items``."""
    cfg = config or HunyuanShapeConfig()
    images = [prepare_shape_image(rgb, mask, cfg) for rgb, mask in items]
    ckpt = _load_ckpt_dict(ckpt_path)
    cond_pairs = _encode_conditioner_batch(ckpt, images, device, cfg)
    latents_list = _denoise_dit_batch(ckpt, cond_pairs, device, cfg)
    del cond_pairs
    vae = ShapeDecoderVAE(cfg)
    _strict_load(
        vae, _filter_vae_decoder_state(ckpt["vae"]), "HunyuanShape VAE"
    )
    del ckpt
    vae = vae.to(device=device, dtype=torch.float16).eval()
    try:
        return [extract_mesh_octree(vae, lat, cfg) for lat in latents_list]
    finally:
        del vae, latents_list
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_hunyuan3d_shape(
    ckpt_path: Path,
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    device: torch.device,
    config: HunyuanShapeConfig | None = None,
) -> HunyuanShapeMesh:
    """Run sequential DINOv2 -> MoE DiT -> ShapeVAE octree MC on GPU."""
    return run_hunyuan3d_shape_batch(ckpt_path, [(rgb, mask)], device, config)[
        0
    ]
