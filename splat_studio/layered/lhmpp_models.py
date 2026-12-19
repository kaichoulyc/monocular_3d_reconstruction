"""Pure-PyTorch LHM++ (LHMPP-700M-PixelShuffle) inference network."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from splat_studio.layered.lhmpp_pose import Dinov2ViT
from splat_studio.layered.lhmpp_sonata import (
    PointBackboneConfig,
    SonataPoint,
    SonataPTv3,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


class _GeLUFF(nn.Module):
    """FeedForward matching diffusers ``net.0.proj`` / ``net.2`` layout."""

    def __init__(self, dim_in: int, dim_out: int, inner_dim: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim_in, inner_dim)
        self.proj_out = nn.Linear(inner_dim, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj_out(
            F.gelu(self.proj_in(x), approximate="tanh")
        )
        return out


class _AdaLayerNormZero(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 6 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        parts = self.linear(F.silu(emb)).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = parts
        normed = self.norm(x) * (1.0 + scale_msa[:, None]) + shift_msa[:, None]
        return normed, gate_msa, shift_mlp, scale_mlp, gate_mlp, shift_msa


class _AdaLayerNormCont(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 2 * dim, bias=True)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(F.silu(emb)).chunk(2, dim=-1)
        out: torch.Tensor = (
            self.norm(x) * (1.0 + scale[:, None]) + shift[:, None]
        )
        return out


class _JointAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        context_pre_only: bool,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.heads = num_heads
        self.head_dim = dim // num_heads
        self.context_pre_only = context_pre_only
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.add_q_proj = nn.Linear(dim, dim, bias=True)
        self.add_k_proj = nn.Linear(dim, dim, bias=True)
        self.add_v_proj = nn.Linear(dim, dim, bias=True)
        self.norm_q = _RMSNorm(self.head_dim, eps=eps)
        self.norm_k = _RMSNorm(self.head_dim, eps=eps)
        self.norm_added_q = _RMSNorm(self.head_dim, eps=eps)
        self.norm_added_k = _RMSNorm(self.head_dim, eps=eps)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.to_add_out = (
            None if context_pre_only else nn.Linear(dim, dim, bias=True)
        )

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = t.shape
        return t.reshape(bsz, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_pts = int(hidden.shape[1])
        q = self.norm_q(self._split(self.to_q(hidden)))
        k = self.norm_k(self._split(self.to_k(hidden)))
        v = self._split(self.to_v(hidden))
        cq = self.norm_added_q(self._split(self.add_q_proj(ctx)))
        ck = self.norm_added_k(self._split(self.add_k_proj(ctx)))
        cv = self._split(self.add_v_proj(ctx))
        out = F.scaled_dot_product_attention(
            torch.cat([q, cq], dim=2),
            torch.cat([k, ck], dim=2),
            torch.cat([v, cv], dim=2),
            dropout_p=0.0,
        )
        out = out.transpose(1, 2).reshape(hidden.shape[0], -1, hidden.shape[2])
        h_out = self.to_out(out[:, :n_pts])
        c_out = out[:, n_pts:]
        if self.to_add_out is not None:
            c_out = self.to_add_out(c_out)
        return h_out, c_out


class _SD3PMMBlock(nn.Module):
    """Dual-stream Point-Image joint transformer block (matches LHM++)."""

    def __init__(
        self,
        pv_dim: int,
        img_dim: int,
        dim: int,
        num_heads: int,
        context_pre_only: bool,
    ) -> None:
        super().__init__()
        self.context_pre_only = context_pre_only
        self.ff_proj = _GeLUFF(pv_dim, dim, pv_dim * 4)
        self.ff_context_proj = _GeLUFF(img_dim, dim, pv_dim * 4)
        self.inv_ff_proj = _GeLUFF(dim, pv_dim, dim * 4)
        self.norm1 = _AdaLayerNormZero(dim)
        self.norm1_context: nn.Module = (
            _AdaLayerNormCont(dim)
            if context_pre_only
            else _AdaLayerNormZero(dim)
        )
        self.attn = _JointAttention(
            dim=dim,
            num_heads=num_heads,
            context_pre_only=context_pre_only,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-5)
        self.ff = _GeLUFF(dim, dim, dim * 4)
        if not context_pre_only:
            self.norm2_context: nn.Module | None = nn.LayerNorm(
                dim, elementwise_affine=False, eps=1e-5
            )
            self.ff_context: _GeLUFF | None = _GeLUFF(dim, dim, dim * 4)
        else:
            self.norm2_context = None
            self.ff_context = None

    def forward(
        self,
        pts: torch.Tensor,
        ctx: torch.Tensor,
        motion_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.ff_proj(pts)
        c = self.ff_context_proj(ctx)
        nh, g_msa, sh_mlp, sc_mlp, g_mlp, _ = self.norm1(h, motion_emb)
        if isinstance(self.norm1_context, _AdaLayerNormCont):
            nc = self.norm1_context(c, motion_emb)
            cg_msa = csh_mlp = csc_mlp = cg_mlp = None
        else:
            nc, cg_msa, csh_mlp, csc_mlp, cg_mlp, _ = self.norm1_context(
                c, motion_emb
            )
        ah, ac = self.attn(nh, nc)
        h = h + g_msa[:, None] * ah
        nh2 = self.norm2(h) * (1.0 + sc_mlp[:, None]) + sh_mlp[:, None]
        h = h + g_mlp[:, None] * self.ff(nh2)
        h_out = self.inv_ff_proj(h)
        if self.context_pre_only or cg_msa is None:
            return h_out, None
        assert self.norm2_context is not None and self.ff_context is not None
        assert csh_mlp is not None and csc_mlp is not None
        assert cg_mlp is not None
        c = c + cg_msa[:, None] * ac
        nc2 = (
            self.norm2_context(c) * (1.0 + csc_mlp[:, None]) + csh_mlp[:, None]
        )
        cff = self.ff_context(nc2)
        # Matches upstream SD3PMMJointTransformerBlock (adds gated + raw cff).
        c = c + cg_mlp[:, None] * cff
        c = c + cff
        return h_out, c


class _RoPE2D(nn.Module):
    def __init__(self, freq: float = 100.0) -> None:
        super().__init__()
        self.freq = freq

    def _apply_1d(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        half = int(tokens.shape[-1]) // 2
        rot = torch.cat([-tokens[..., half:], tokens[..., :half]], dim=-1)
        c = F.embedding(pos, cos)[:, None, :, :]
        s = F.embedding(pos, sin)[:, None, :, :]
        return tokens * c + rot * s

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        dim = int(tokens.shape[-1]) // 2
        max_pos = int(positions.max().item()) + 1
        exp = (
            torch.arange(0, dim, 2, device=tokens.device, dtype=torch.float32)
            / dim
        )
        inv_f = 1.0 / (self.freq**exp)
        ang = torch.einsum(
            "i,j->ij",
            torch.arange(max_pos, device=tokens.device, dtype=torch.float32),
            inv_f,
        )
        ang = torch.cat([ang, ang], dim=-1)
        cos = ang.cos().to(tokens.dtype)
        sin = ang.sin().to(tokens.dtype)
        vert, horiz = tokens.chunk(2, dim=-1)
        vert = self._apply_1d(vert, positions[..., 0], cos, sin)
        horiz = self._apply_1d(horiz, positions[..., 1], cos, sin)
        return torch.cat([vert, horiz], dim=-1)


class _VGGTAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qk_norm: bool,
        rope: _RoPE2D | None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm: nn.Module = (
            nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        )
        self.k_norm: nn.Module = (
            nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        )
        self.proj = nn.Linear(dim, dim, bias=True)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq, ch = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, seq, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        proj: torch.Tensor = self.proj(
            out.transpose(1, 2).reshape(bsz, seq, ch)
        )
        return proj


class _VGGTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qk_norm: bool = True,
        rope: _RoPE2D | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _VGGTAttn(dim, num_heads, qk_norm=qk_norm, rope=rope)
        self.ls1 = nn.Parameter(0.01 * torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.ls2 = nn.Parameter(0.01 * torch.ones(dim))

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.ls1 * self.attn(self.norm1(x), pos=pos)
        out: torch.Tensor = x + self.ls2 * self.fc2(
            F.gelu(self.fc1(self.norm2(x)))
        )
        return out


class _VGGTImageBackbone(nn.Module):
    def __init__(self, depth: int = 3, dim: int = 1024) -> None:
        super().__init__()
        self.rope = _RoPE2D(freq=100.0)
        self.pose_token = nn.Parameter(torch.zeros(1, 2, 1, dim))
        self.register_token = nn.Parameter(torch.zeros(1, 2, 4, dim))
        self.frame_blocks = nn.ModuleList(
            [
                _VGGTBlock(dim, num_heads=16, qk_norm=True, rope=self.rope)
                for _ in range(depth)
            ]
        )

    def prepare_tokens(
        self,
        patch_tokens: torch.Tensor,
        latent_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, views, n_p, ch = patch_tokens.shape
        gh, gw = latent_hw
        # Single-view uses slice 0 for frame 0 (matching upstream expand).
        pose_t = self.pose_token[:, :1].expand(bsz, 1, 1, ch)
        reg_t = self.register_token[:, :1].expand(bsz, 1, 4, ch)
        if views > 1:
            pose_rest = self.pose_token[:, 1:2].expand(bsz, views - 1, 1, ch)
            reg_rest = self.register_token[:, 1:2].expand(bsz, views - 1, 4, ch)
            pose_t = torch.cat([pose_t, pose_rest], dim=1)
            reg_t = torch.cat([reg_t, reg_rest], dim=1)
        tokens = torch.cat(
            [
                pose_t.reshape(bsz * views, 1, ch),
                reg_t.reshape(bsz * views, 4, ch),
                patch_tokens.reshape(bsz * views, n_p, ch),
            ],
            dim=1,
        )
        ys = torch.arange(gh, device=tokens.device)
        xs = torch.arange(gw, device=tokens.device)
        grid_pos = torch.cartesian_prod(ys, xs) + 1
        pos_sp = torch.zeros(
            bsz * views, 5, 2, device=tokens.device, dtype=grid_pos.dtype
        )
        pos = torch.cat(
            [pos_sp, grid_pos.unsqueeze(0).expand(bsz * views, -1, -1)], dim=1
        )
        return tokens, pos


class _ShapeHead(nn.Module):
    """Iterative AdaLN shape/betas head (matches LHM++ ``ShapeHead``)."""

    def __init__(self, dim: int = 1024, target_dim: int = 10) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(dim)
        self.trunk_norm = nn.LayerNorm(dim)
        self.empty_shape_tokens = nn.Parameter(torch.zeros(1, 1, target_dim))
        self.embed_shape = nn.Linear(target_dim, dim)
        self.shape_ln_mod = nn.Linear(dim, 3 * dim, bias=True)
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.trunk_blocks = nn.ModuleList(
            [
                _VGGTBlock(dim, num_heads=16, qk_norm=False, rope=None)
                for _ in range(2)
            ]
        )
        self.branch_fc1 = nn.Linear(dim, dim // 2)
        self.branch_fc2 = nn.Linear(dim // 2, target_dim)

    def forward(
        self,
        img_tokens: torch.Tensor,
        num_iterations: int = 4,
    ) -> torch.Tensor:
        """Predict 10-D SMPL-X ``betas`` from multi-view token sequence."""
        shape_tok = self.token_norm(img_tokens[:, :, 0, :].mean(dim=1))
        shape_tok = shape_tok.unsqueeze(1)
        pred: torch.Tensor | None = None
        for _ in range(num_iterations):
            mod_in = (
                self.embed_shape(self.empty_shape_tokens)
                if pred is None
                else self.embed_shape(pred.detach())
            )
            sh, sc, gt = self.shape_ln_mod(F.silu(mod_in)).chunk(3, dim=-1)
            x = shape_tok + gt * (self.adaln_norm(shape_tok) * (1.0 + sc) + sh)
            for blk in self.trunk_blocks:
                x = blk(x)
            delta = self.branch_fc2(F.gelu(self.branch_fc1(self.trunk_norm(x))))
            pred = delta if pred is None else pred + delta
        assert pred is not None
        return pred.squeeze(1)


class _GSMLPNet(nn.Module):
    def __init__(self, dim: int = 128, hidden: int = 512) -> None:
        super().__init__()
        self.fc0 = nn.Linear(dim, hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(F.silu(self.fc1(F.silu(self.fc0(x)))))
        return out


class _GSAttrHead(nn.Module):
    """Gaussian attribute prediction head matching ``GSMLPDecoder``."""

    def __init__(
        self,
        dim: int = 128,
        clip_scaling: float = 0.05,
        xyz_offset_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.clip_scaling = clip_scaling
        self.xyz_offset_max = xyz_offset_max
        self.shs = nn.Linear(dim, 3)
        self.scaling = nn.Linear(dim, 3)
        self.xyz = nn.Linear(dim, 3)
        self.opacity = nn.Linear(dim, 1)
        self.rotation = nn.Linear(dim, 4)

    def forward(
        self,
        feats: torch.Tensor,
        is_hands: torch.Tensor,
        is_upper: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Decode ``(offset_xyz, scaling, rotation, opacity, rgb_srgb)``."""
        offset_xyz = (
            torch.sigmoid(self.xyz(feats)) - 0.5
        ) * self.xyz_offset_max
        scaling = torch.exp(self.scaling(feats).float()).clamp(
            min=0.0, max=self.clip_scaling
        )
        scaling = torch.where(
            is_upper.unsqueeze(-1), scaling.clamp(max=0.02), scaling
        )
        rot = F.normalize(self.rotation(feats).float(), dim=-1)
        op_logit = self.opacity(feats).float()
        fix_val = math.log(0.95 / 0.05)
        op_logit = torch.where(
            is_hands.unsqueeze(-1), torch.full_like(op_logit, fix_val), op_logit
        )
        opacity = torch.sigmoid(op_logit)
        rgb_srgb = torch.sigmoid(self.shs(feats).float())
        return {
            "offset_xyz": offset_xyz.float(),
            "scaling": scaling,
            "rotation": rot,
            "opacity": opacity,
            "rgb_srgb": rgb_srgb,
        }


@dataclass(frozen=True)
class LHMPPOutput:
    """Canonical Gaussian prediction tensors + predicted SMPL-X betas."""

    offset_xyz: torch.Tensor
    scaling: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    rgb_srgb: torch.Tensor
    pred_betas: torch.Tensor


class LHMPPNet(nn.Module):
    """Pure-PyTorch ``LHMPP-700M-PixelShuffle`` direct 3DGS inference net."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Dinov2ViT(
            embed_dim=1024,
            depth=24,
            num_heads=16,
            num_register_tokens=4,
            has_mask_token=False,
        )
        self.motion_fc0 = nn.Linear(1024, 256)
        self.motion_fc1 = nn.Linear(256, 1024)
        self.point_backbone = SonataPTv3(PointBackboneConfig())
        self.image_backbone = _VGGTImageBackbone(depth=3, dim=1024)
        enc_pv = (128, 256, 512)
        dec_pv = (512, 256, 128)
        self.pi_enc = nn.ModuleList(
            [
                _SD3PMMBlock(pv, 1024, 1024, 16, context_pre_only=False)
                for pv in enc_pv
            ]
        )
        self.pi_dec = nn.ModuleList(
            [
                _SD3PMMBlock(pv, 1024, 1024, 16, context_pre_only=(i == 2))
                for i, pv in enumerate(dec_pv)
            ]
        )
        self.outnorm = nn.LayerNorm(128)
        self.shape_head = _ShapeHead(dim=1024, target_dim=10)
        self.mlp_net = _GSMLPNet(dim=128, hidden=512)
        self.gs_net = _GSAttrHead(
            dim=128, clip_scaling=0.05, xyz_offset_max=1.0
        )

    def _mm_step(
        self,
        block: _SD3PMMBlock,
        img_tokens: torch.Tensor,
        point: SonataPoint,
        motion_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, SonataPoint]:
        assert point.mm_order is not None and point.mm_inverse is not None
        reg, patch_mv = img_tokens[:, :, :5], img_tokens[:, :, 5:]
        n_views = int(patch_mv.shape[1])
        mv_flat = patch_mv.reshape(1, -1, patch_mv.shape[-1])
        pt_seq = point.feat[point.mm_order].unsqueeze(0)
        pt_out, mv_out = block(pt_seq, mv_flat, motion_emb)
        point.update_feat(pt_out.squeeze(0)[point.mm_inverse])
        if mv_out is None:
            return img_tokens, point
        mv_back = mv_out.reshape(1, n_views, patch_mv.shape[2], -1)
        return torch.cat([reg, mv_back], dim=2), point

    @torch.no_grad()
    def forward_canonical(
        self,
        image_01: torch.Tensor,
        neutral_coords: torch.Tensor,
        neutral_normals: torch.Tensor,
        part_masks: tuple[torch.Tensor, torch.Tensor],
    ) -> LHMPPOutput:
        """Predict 160K canonical Gaussians + betas from ``[1,3,H,W]`` img."""
        is_hands, is_upper = part_masks
        _, _, h, w = image_01.shape
        new_h, new_w = (h // 14) * 14, (w // 14) * 14
        img_r = F.interpolate(
            image_01,
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=True,
            antialias=True,
        )
        # Upstream LHM++ Dinov2Wrapper passes raw [0, 1] RGB (no ImageNet norm).
        dino_tok = self.encoder.forward_tokens(img_r, drop_registers=True)
        cls_f = dino_tok[:, :1].mean(dim=1)
        motion_emb = self.motion_fc1(F.silu(self.motion_fc0(cls_f)))
        patch_f = dino_tok[:, 1:].unsqueeze(1)
        gh, gw = new_h // 14, new_w // 14
        point = self.point_backbone.prepare_points(
            neutral_coords, neutral_normals
        )
        assert point.inverse is not None
        point = self.point_backbone.enc[0](point)
        img_tok, pos = self.image_backbone.prepare_tokens(patch_f, (gh, gw))
        for i in range(3):
            point = self.point_backbone.enc[i + 1](point)
            img_tok = self.image_backbone.frame_blocks[i](img_tok, pos=pos)
            mv_in = img_tok.reshape(1, 1, img_tok.shape[1], img_tok.shape[2])
            enc_blk = self.pi_enc[i]
            assert isinstance(enc_blk, _SD3PMMBlock)
            mv_out, point = self._mm_step(enc_blk, mv_in, point, motion_emb)
            img_tok = mv_out.reshape(1, mv_out.shape[2], mv_out.shape[3])
        mv_cur = img_tok.reshape(1, 1, img_tok.shape[1], img_tok.shape[2])
        for i in range(3):
            point = self.point_backbone.dec[i](point)
            dec_blk = self.pi_dec[i]
            assert isinstance(dec_blk, _SD3PMMBlock)
            mv_cur, point = self._mm_step(dec_blk, mv_cur, point, motion_emb)
        q_feats = self.outnorm(point.feat[point.inverse])
        pred_betas = self.shape_head(mv_cur, num_iterations=4)
        gs_raw = self.gs_net(self.mlp_net(q_feats), is_hands, is_upper)
        return LHMPPOutput(
            offset_xyz=gs_raw["offset_xyz"],
            scaling=gs_raw["scaling"],
            rotation=gs_raw["rotation"],
            opacity=gs_raw["opacity"],
            rgb_srgb=gs_raw["rgb_srgb"],
            pred_betas=pred_betas.float(),
        )


def _remap_point_key(
    key: str, tensor: torch.Tensor
) -> tuple[str, torch.Tensor]:
    """Remap Sonata PointTransformerV3 checkpoint keys and conv layout."""
    k = key.replace("transformer.point_backbone.", "point_backbone.")
    k = k.replace("embedding.stem.", "embedding.")
    for s in range(4):
        k = k.replace(f".enc.enc{s}.", f".enc.{s}.")
    for idx, orig in enumerate((2, 1, 0)):
        k = k.replace(f".dec.dec{orig}.", f".dec.{idx}.")
    k = k.replace(".block", ".blocks.")
    k = k.replace(".blocks.s.", ".blocks.")
    k = k.replace(".cpe.0.", ".cpe.conv.")
    k = k.replace(".cpe.1.", ".cpe.linear.")
    k = k.replace(".cpe.2.", ".cpe.norm.")
    k = k.replace(".norm1.0.", ".norm1.")
    k = k.replace(".norm2.0.", ".norm2.")
    k = k.replace(".mlp.0.", ".mlp.")
    k = k.replace(".down.norm.0.", ".down.norm.")
    k = k.replace(".up.proj.0.", ".up.proj.")
    k = k.replace(".up.proj.1.", ".up.proj_norm.")
    k = k.replace(".up.proj_skip.0.", ".up.proj_skip.")
    k = k.replace(".up.proj_skip.1.", ".up.skip_norm.")
    if k.endswith(".cpe.conv.weight") and tensor.ndim == 5:
        # spconv (Co, K, K, K, Ci) -> PyTorch (Co, Ci, K, K, K)
        tensor = tensor.permute(0, 4, 1, 2, 3).contiguous()
    return k, tensor


def _remap_pi_key(key: str) -> str:
    k = key.replace("transformer.pi_transformer_enc.", "pi_enc.")
    k = k.replace("transformer.pi_transformer_dec.", "pi_dec.")
    k = k.replace(".attn.to_out.0.", ".attn.to_out.")
    k = k.replace(".net.0.proj.", ".proj_in.")
    k = k.replace(".net.2.", ".proj_out.")
    return k


def _remap_lhmpp_key(
    key: str,
    tensor: torch.Tensor,
) -> tuple[str, torch.Tensor] | None:
    """Map one ``model.safetensors`` key into ``LHMPPNet`` or skip unused."""
    if key.startswith(("neural_renderer.", "renderer.smplx_model.")):
        return None
    if key == "renderer.background_embedding":
        return None
    if key.startswith("encoder.model."):
        return key.replace("encoder.model.", "encoder."), tensor
    if key.startswith("motion_embed_mlp."):
        k = key.replace("motion_embed_mlp.0.", "motion_fc0.")
        return k.replace("motion_embed_mlp.2.", "motion_fc1."), tensor
    if key.startswith("transformer.point_backbone."):
        return _remap_point_key(key, tensor)
    if key.startswith("transformer.image_backbone."):
        k = key.replace("transformer.image_backbone.", "image_backbone.")
        k = k.replace(".ls1.gamma", ".ls1").replace(".ls2.gamma", ".ls2")
        return k.replace(".mlp.fc", ".fc"), tensor
    if key.startswith("transformer.pi_transformer_"):
        return _remap_pi_key(key), tensor
    if key.startswith("transformer.outnorm."):
        return key.replace("transformer.outnorm.", "outnorm."), tensor
    if key.startswith("shape_head."):
        k = key.replace(".shapeLN_modulation.1.", ".shape_ln_mod.")
        k = k.replace(".shape_branch.fc1.", ".branch_fc1.")
        k = k.replace(".shape_branch.fc2.", ".branch_fc2.")
        k = k.replace(".ls1.gamma", ".ls1").replace(".ls2.gamma", ".ls2")
        return k.replace(".mlp.fc", ".fc"), tensor
    if key.startswith("renderer.mlp_net.layers."):
        k = key.replace("renderer.mlp_net.layers.0.", "mlp_net.fc0.")
        k = k.replace("renderer.mlp_net.layers.2.", "mlp_net.fc1.")
        return k.replace("renderer.mlp_net.layers.4.", "mlp_net.fc2."), tensor
    if key.startswith("renderer.gs_net.out_layers."):
        return key.replace("renderer.gs_net.out_layers.", "gs_net."), tensor
    return key, tensor


def load_lhmpp_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> LHMPPNet:
    """Load ``LHMPP-700M-PixelShuffle/model.safetensors`` strictly."""
    remapped: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as fh:
        for key in list(fh.keys()):
            tensor = fh.get_tensor(key)
            mapped = _remap_lhmpp_key(key, tensor)
            if mapped is not None:
                remapped[mapped[0]] = mapped[1]
    model = LHMPPNet()
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    # Dinov2ViT has mask_token buffer/param loaded from safetensors as well.
    if missing or unexpected:
        raise RuntimeError(
            f"LHMPP checkpoint mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    return model.to(device).eval()
