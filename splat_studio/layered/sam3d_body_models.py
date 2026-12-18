"""Pure-PyTorch architecture for facebook/sam-3d-body-dinov3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import einops
import numpy as np
import numpy.typing as npt
import timm
import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.layered.sam3d_body_math import (
    MHR_PARAM_HAND_IDXS,
    bbox_xyxy2cs,
    compact_cont_to_model_params_body,
    compact_cont_to_model_params_hand,
    euler_xyz_to_rotmat,
    euler_xzy_to_rotmat,
    fix_aspect_ratio,
    fix_wrist_euler,
    get_warp_matrix,
    perspective_projection,
    rot6d_to_rotmat,
    rotation_angle_difference,
    rotmat_to_euler_xyz,
    rotmat_to_euler_xzy,
    rotmat_to_euler_zyx,
    unitquat_to_rotmat,
)

_IMAGE_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGE_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_TIMM_DINOV3_NAME = "vit_huge_plus_patch16_dinov3_qkvb"


@dataclass(frozen=True)
class CropCameraBatch:
    """Bundled crop geometry and camera intrinsics for a decoder branch."""

    img: torch.Tensor
    mask: torch.Tensor
    mask_score: torch.Tensor
    bbox_center: torch.Tensor
    bbox_scale: torch.Tensor
    ori_img_size: torch.Tensor
    img_size: torch.Tensor
    affine_trans: torch.Tensor
    cam_int: torch.Tensor


class _RopeProtocol(Protocol):
    """Typed protocol for timm RotaryEmbeddingDinoV3 buffer updates."""

    periods: nn.Buffer | torch.Tensor

    def _cache_embed(self, feat_shape: list[int]) -> None: ...


class _EvaEncoderProtocol(Protocol):
    """Typed protocol for timm Eva backbone used as DINOv3 ViT-H/16+."""

    rope: _RopeProtocol

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: int = 1,
        norm: bool = True,
        output_fmt: str = "NCHW",
        intermediates_only: bool = True,
    ) -> list[torch.Tensor]: ...


class _PoseFn(Protocol):
    """Protocol for intermediate decoder-to-MHR pose callback."""

    def __call__(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decode pose token into MHR and projected 2D/3D outputs."""


class _KpUpdateFn(Protocol):
    """Protocol for intermediate 2D/3D keypoint token feedback callback."""

    def __call__(
        self,
        tokens: torch.Tensor,
        augment: torch.Tensor,
        pose_output: dict[str, torch.Tensor],
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update keypoint query tokens and positional embeddings."""


class LayerNorm32(nn.LayerNorm):
    """LayerNorm always computing statistics in float32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize in float32 and cast back to input dtype."""
        return super().forward(x.float()).type(x.dtype)


class LayerNorm2d(nn.Module):
    """Channel-first 2D LayerNorm matching SAM / SAM-3D-Body."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize NCHW feature maps across channel dimension."""
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        normed = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * normed + self.bias[:, None, None]


class MLP(nn.Module):
    """ReLU MLP for bounding box regression."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        dims = [input_dim] + [hidden_dim] * (num_layers - 1)
        outs = [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(in_d, out_d) for in_d, out_d in zip(dims, outs)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear layers with ReLU before the final linear head."""
        for idx, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if idx < self.num_layers - 1 else layer(x)
        return x


class FFN(nn.Module):
    """Feed-forward network matching checkpoint ``layers`` layout."""

    def __init__(
        self,
        embed_dims: int,
        feedforward_channels: int,
        output_dims: int | None = None,
        num_fcs: int = 2,
        add_identity: bool = True,
    ) -> None:
        super().__init__()
        out_d = output_dims or embed_dims
        layers: list[nn.Module] = []
        in_c = embed_dims
        for _ in range(num_fcs - 1):
            layers.append(
                nn.Sequential(
                    nn.Linear(in_c, feedforward_channels),
                    nn.ReLU(),
                    nn.Dropout(0.0),
                )
            )
            in_c = feedforward_channels
        layers.append(nn.Linear(in_c, out_d))
        layers.append(nn.Dropout(0.0))
        self.layers = nn.Sequential(*layers)
        self.add_identity = add_identity

    def forward(
        self, x: torch.Tensor, identity: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Run MLP stack with optional residual connection."""
        out: torch.Tensor = self.layers(x)
        if not self.add_identity:
            return out
        return (x if identity is None else identity) + out


class Attention(nn.Module):
    """Multi-head scaled dot-product attention for self and cross attention."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        query_dims: int | None = None,
        key_dims: int | None = None,
        value_dims: int | None = None,
    ) -> None:
        super().__init__()
        q_d = query_dims or embed_dims
        k_d = key_dims or embed_dims
        v_d = value_dims or embed_dims
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dims = embed_dims // num_heads
        self.q_proj = nn.Linear(q_d, embed_dims, bias=True)
        self.k_proj = nn.Linear(k_d, embed_dims, bias=True)
        self.v_proj = nn.Linear(v_d, embed_dims, bias=True)
        self.proj = nn.Linear(embed_dims, q_d, bias=True)

    def _separate_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dims).transpose(1, 2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute multi-head attention output."""
        b, n, _ = q.shape
        qh = self._separate_heads(self.q_proj(q))
        kh = self._separate_heads(self.k_proj(k))
        vh = self._separate_heads(self.v_proj(v))
        mask = (
            attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            if attn_mask is not None
            else None
        )
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        return cast(
            torch.Tensor,
            self.proj(out.transpose(1, 2).reshape(b, n, self.embed_dims)),
        )


class TransformerDecoderLayer(nn.Module):
    """Cross-attention Transformer decoder layer with optional repeat PE."""

    def __init__(
        self,
        token_dims: int,
        context_dims: int,
        num_heads: int = 8,
        head_dims: int = 64,
        mlp_dims: int = 1024,
        skip_first_pe: bool = False,
    ) -> None:
        super().__init__()
        self.skip_first_pe = skip_first_pe
        self.ln_pe_1 = LayerNorm32(token_dims, eps=1e-6)
        self.ln_pe_2 = LayerNorm32(context_dims, eps=1e-6)
        self.ln1 = LayerNorm32(token_dims, eps=1e-6)
        attn_dim = num_heads * head_dims
        self.self_attn = Attention(
            attn_dim, num_heads, token_dims, token_dims, token_dims
        )
        self.ln2_1 = LayerNorm32(token_dims, eps=1e-6)
        self.ln2_2 = LayerNorm32(context_dims, eps=1e-6)
        self.cross_attn = Attention(
            attn_dim, num_heads, token_dims, context_dims, context_dims
        )
        self.ln3 = LayerNorm32(token_dims, eps=1e-6)
        self.ffn = FFN(token_dims, mlp_dims, add_identity=True)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        x_pe: torch.Tensor | None,
        context_pe: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run self-attention, image cross-attention, and FFN."""
        if context_pe is not None and x_pe is not None:
            x_pe = self.ln_pe_1(x_pe)
            context_pe = self.ln_pe_2(context_pe)
        x_n1 = self.ln1(x)
        q = k = x_n1 if (self.skip_first_pe or x_pe is None) else x_n1 + x_pe
        x = x + self.self_attn(q=q, k=k, v=x_n1)
        x_n2 = self.ln2_1(x)
        ctx_n2 = self.ln2_2(context)
        cq = x_n2 if x_pe is None else x_n2 + x_pe
        ck = ctx_n2 if context_pe is None else ctx_n2 + context_pe
        x = x + self.cross_attn(q=cq, k=ck, v=ctx_n2)
        return self.ffn(self.ln3(x), identity=x), context


class PromptableDecoder(nn.Module):
    """Multi-layer SAM-style promptable decoder with intermediate heads."""

    def __init__(
        self,
        dims: int = 1024,
        context_dims: int = 1280,
        depth: int = 6,
        num_heads: int = 8,
        head_dims: int = 64,
        mlp_dims: int = 1024,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            TransformerDecoderLayer(
                token_dims=dims,
                context_dims=context_dims,
                num_heads=num_heads,
                head_dims=head_dims,
                mlp_dims=mlp_dims,
                skip_first_pe=(idx == 0),
            )
            for idx in range(depth)
        )
        self.norm_final = LayerNorm32(dims, eps=1e-6)

    def forward(
        self,
        tokens: torch.Tensor,
        image_emb: torch.Tensor,
        token_pe: torch.Tensor,
        image_pe: torch.Tensor,
        pose_fn: _PoseFn,
        kp_update_fn: _KpUpdateFn,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Run all decoder layers and return final tokens + per-layer poses."""
        ctx = image_emb.flatten(2).permute(0, 2, 1)
        ctx_pe = image_pe.flatten(2).permute(0, 2, 1)
        outputs: list[dict[str, torch.Tensor]] = []
        last_idx = len(self.layers) - 1
        for layer_idx, layer in enumerate(self.layers):
            tokens, ctx = layer(tokens, ctx, token_pe, ctx_pe)
            pose_out = pose_fn(self.norm_final(tokens))
            outputs.append(pose_out)
            if layer_idx < last_idx:
                tokens, token_pe = kp_update_fn(
                    tokens, token_pe, pose_out, layer_idx
                )
        return self.norm_final(tokens), outputs


class CameraEncoder(nn.Module):
    """Fourier ray-direction conditioning fused into backbone patch features."""

    def __init__(self, embed_dim: int = 1280, patch_size: int = 16) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv2d(
            embed_dim + 99, embed_dim, kernel_size=1, bias=False
        )
        self.norm = LayerNorm2d(embed_dim)

    def _encode_fourier(self, pos: torch.Tensor) -> torch.Tensor:
        bands = torch.linspace(
            1.0, 32.0, steps=16, device=pos.device, dtype=pos.dtype
        )
        scaled = pos.unsqueeze(-1) * bands.view(1, 1, 1, 16)
        flat = scaled.reshape(pos.shape[0], pos.shape[1], -1)
        angles = math.pi * flat
        return torch.cat((pos, torch.sin(angles), torch.cos(angles)), dim=-1)

    def forward(
        self, img_embeddings: torch.Tensor, rays: torch.Tensor
    ) -> torch.Tensor:
        """Fuse bilinearly downsampled ray coordinates with patch embeddings."""
        b, _, h, w = img_embeddings.shape
        with torch.no_grad():
            scale = 1.0 / float(self.patch_size)
            ds = F.interpolate(
                rays,
                scale_factor=(scale, scale),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).permute(0, 2, 3, 1)
            rays_3 = torch.cat((ds, torch.ones_like(ds[..., :1])), dim=-1)
            emb = self._encode_fourier(rays_3.reshape(b, -1, 3))
            rays_map = einops.rearrange(
                emb, "b (h w) c -> b c h w", h=h, w=w
            ).contiguous()
        cat = torch.cat(
            (img_embeddings, rays_map.to(img_embeddings.dtype)), dim=1
        )
        return cast(torch.Tensor, self.norm(self.conv(cat)))


class PositionEmbeddingRandom(nn.Module):
    """Random Fourier spatial positional encoding matching SAM."""

    def __init__(self, num_pos_feats: int = 640) -> None:
        super().__init__()
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        mat = cast(torch.Tensor, self.positional_encoding_gaussian_matrix)
        scaled = (2.0 * coords - 1.0) @ mat.float()
        angles = 2.0 * math.pi * scaled
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)

    def forward(self, size: tuple[int, int]) -> torch.Tensor:
        """Generate ``(C, H, W)`` positional encoding for a feature grid."""
        h, w = size
        dev = cast(
            torch.Tensor, self.positional_encoding_gaussian_matrix
        ).device
        grid = torch.ones((h, w), device=dev, dtype=torch.float32)
        y_emb = (grid.cumsum(dim=0) - 0.5) / float(h)
        x_emb = (grid.cumsum(dim=1) - 0.5) / float(w)
        return self._pe_encoding(torch.stack((x_emb, y_emb), dim=-1)).permute(
            2, 0, 1
        )


class PromptEncoder(nn.Module):
    """SAM-style keypoint and mask prompt encoder (``mask_embed_type=v2``)."""

    def __init__(
        self, embed_dim: int = 1280, num_body_joints: int = 70
    ) -> None:
        super().__init__()
        self.num_body_joints = num_body_joints
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)
        self.point_embeddings = nn.ModuleList(
            nn.Embedding(1, embed_dim) for _ in range(num_body_joints)
        )
        self.not_a_point_embed = nn.Embedding(1, embed_dim)
        self.invalid_point_embed = nn.Embedding(1, embed_dim)
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=2, stride=2),
            LayerNorm2d(4),
            nn.GELU(),
            nn.Conv2d(4, 16, kernel_size=2, stride=2),
            LayerNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 64, kernel_size=2, stride=2),
            LayerNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 256, kernel_size=2, stride=2),
            LayerNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def get_dense_pe(self, size: tuple[int, int]) -> torch.Tensor:
        """Return ``(1, C, H, W)`` dense spatial positional encoding."""
        return cast(torch.Tensor, self.pe_layer(size)).unsqueeze(0)

    def get_mask_embeddings(
        self, masks: torch.Tensor, bs: int, size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute downscaled mask and no-mask fallback embeddings."""
        no_mask = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            bs, -1, size[0], size[1]
        )
        return self.mask_downscaling(masks), no_mask

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """Encode normalized ``(B, N, 3)`` keypoint prompts."""
        coords = keypoints[:, :, :2].float()
        labels = keypoints[:, :, -1]
        emb = self.pe_layer._pe_encoding(coords)
        invalid = labels == -2
        if torch.any(invalid):
            emb[invalid] = self.invalid_point_embed.weight.to(emb.dtype)
        neg = labels == -1
        if torch.any(neg):
            emb[neg] = self.not_a_point_embed.weight.to(emb.dtype)
        for idx, layer in enumerate(self.point_embeddings):
            hit = labels == idx
            if torch.any(hit):
                pt_emb = cast(nn.Embedding, layer)
                emb[hit] = emb[hit] + pt_emb.weight.to(emb.dtype)
        return emb


class Dinov3Backbone(nn.Module):
    """Pure-PyTorch wrapper around ``timm`` DINOv3 ViT-H/16+."""

    def __init__(self, img_size: int = 512) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            _TIMM_DINOV3_NAME,
            pretrained=False,
            img_size=img_size,
            dynamic_img_size=True,
        )
        self.patch_size: int = 16
        self.embed_dim: int = 1280
        self.embed_dims: int = 1280

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract normalized ``(B, 1280, H/16, W/16)`` patch feature map."""
        enc = cast(_EvaEncoderProtocol, self.encoder)
        feats = enc.forward_intermediates(
            x,
            indices=1,
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        return feats[-1]


class MHRHead(nn.Module):
    """Momentum Human Rig (MHR) parameter head and TorchScript decoder."""

    def __init__(
        self,
        input_dim: int,
        mhr_model: torch.jit.ScriptModule,
        enable_hand_model: bool = False,
    ) -> None:
        super().__init__()
        self.num_shape_comps = 45
        self.num_scale_comps = 28
        self.num_hand_comps = 54
        self.num_face_comps = 72
        self.body_cont_dim = 260
        self.enable_hand_model = enable_hand_model
        self.npose = 6 + self.body_cont_dim + 45 + 28 + 108 + 72
        self.proj = FFN(
            input_dim,
            input_dim,
            output_dims=self.npose,
            num_fcs=2,
            add_identity=False,
        )
        self.joint_rotation = nn.Parameter(
            torch.zeros(127, 3, 3), requires_grad=False
        )
        self.scale_mean = nn.Parameter(torch.zeros(68), requires_grad=False)
        self.scale_comps = nn.Parameter(
            torch.zeros(28, 68), requires_grad=False
        )
        self.faces = nn.Parameter(
            torch.zeros(36874, 3).long(), requires_grad=False
        )
        self.hand_pose_mean = nn.Parameter(torch.zeros(54), requires_grad=False)
        self.hand_pose_comps = nn.Parameter(torch.eye(54), requires_grad=False)
        self.hand_joint_idxs_left = nn.Parameter(
            torch.zeros(27).long(), requires_grad=False
        )
        self.hand_joint_idxs_right = nn.Parameter(
            torch.zeros(27).long(), requires_grad=False
        )
        self.keypoint_mapping = nn.Parameter(
            torch.zeros(308, 18566), requires_grad=False
        )
        self.right_wrist_coords = nn.Parameter(
            torch.zeros(3), requires_grad=False
        )
        self.root_coords = nn.Parameter(torch.zeros(3), requires_grad=False)
        self.local_to_world_wrist = nn.Parameter(
            torch.zeros(3, 3), requires_grad=False
        )
        self.nonhand_param_idxs = nn.Parameter(
            torch.zeros(145).long(), requires_grad=False
        )
        self.mhr = mhr_model

    def _replace_hands(
        self, full_pose: torch.Tensor, hand_params: torch.Tensor
    ) -> torch.Tensor:
        left_h, right_h = torch.split(hand_params, [54, 54], dim=1)
        mean = self.hand_pose_mean.float()
        comps = self.hand_pose_comps.float()
        left_m = compact_cont_to_model_params_hand(mean + left_h @ comps)
        right_m = compact_cont_to_model_params_hand(mean + right_h @ comps)
        full_pose[:, self.hand_joint_idxs_left] = left_m
        full_pose[:, self.hand_joint_idxs_right] = right_m
        return full_pose

    def _wrist_to_body_root(
        self, g_rot: torch.Tensor, g_trans: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l2w = self.local_to_world_wrist.float()
        new_rot_m = euler_xyz_to_rotmat(g_rot) @ l2w
        new_rot = rotmat_to_euler_xyz(new_rot_m)
        delta = (self.right_wrist_coords - self.root_coords).float()
        offset = torch.einsum("bij,j->bi", euler_xyz_to_rotmat(new_rot), delta)
        new_trans = -(offset + self.root_coords.float()) + g_trans
        return new_rot, new_trans

    def mhr_forward(
        self,
        global_trans: torch.Tensor,
        global_rot: torch.Tensor,
        body_pose: torch.Tensor,
        hand_pose: torch.Tensor,
        scale_params: torch.Tensor,
        shape_params: torch.Tensor,
        expr_params: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Run TorchScript MHR skinning in float32 and extract keypoints."""
        with torch.autocast(device_type=global_rot.device.type, enabled=False):
            g_rot = global_rot.float()
            g_trans = global_trans.float()
            if self.enable_hand_model:
                g_rot, g_trans = self._wrist_to_body_root(g_rot, g_trans)
            scales = (
                self.scale_mean.float()[None, :]
                + scale_params.float() @ self.scale_comps.float()
            )
            full_pose = torch.cat(
                (g_trans * 10.0, g_rot, body_pose[..., :130].float()), dim=1
            )
            full_pose = self._replace_hands(full_pose, hand_pose.float())
            model_params = torch.cat((full_pose, scales), dim=1)
            if self.enable_hand_model:
                model_params[:, self.nonhand_param_idxs] = 0.0
            verts, skel = self.mhr(
                shape_params.float(), model_params, expr_params.float()
            )
            j_coords, j_quats, _ = torch.split(skel, [3, 4, 1], dim=2)
            verts_m = verts / 100.0
            j_coords_m = j_coords / 100.0
            j_rots = unitquat_to_rotmat(j_quats)
            cat = torch.cat((verts_m, j_coords_m), dim=1)
            kps = (
                (
                    self.keypoint_mapping.float()
                    @ cat.permute(1, 0, 2).flatten(1, 2)
                )
                .reshape(-1, cat.shape[0], 3)
                .permute(1, 0, 2)
            )
            if self.enable_hand_model:
                kps[:, :21] = 0.0
                kps[:, 42:] = 0.0
            return verts_m, kps, j_coords_m, model_params, j_rots

    def forward(
        self, x: torch.Tensor, init_estimate: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Predict MHR parameters and mesh vertices from decoder token."""
        pred = self.proj(x).float() + init_estimate.float()
        rot_6d = pred[:, :6]
        g_rot = rotmat_to_euler_zyx(rot6d_to_rotmat(rot_6d))
        p_cont = pred[:, 6:266]
        p_euler = compact_cont_to_model_params_body(p_cont)
        p_euler[:, list(MHR_PARAM_HAND_IDXS)] = 0.0
        p_euler[:, -3:] = 0.0
        shape = pred[:, 266:311]
        scale = pred[:, 311:339]
        hand = pred[:, 339:447]
        face = pred[:, 447:519] * 0.0
        verts, j3d, jcoords, m_params, j_rots = self.mhr_forward(
            torch.zeros_like(g_rot), g_rot, p_euler, hand, scale, shape, face
        )
        j3d = j3d[:, :70].clone()
        verts = verts.clone()
        jcoords = jcoords.clone()
        verts[..., [1, 2]] *= -1.0
        j3d[..., [1, 2]] *= -1.0
        jcoords[..., [1, 2]] *= -1.0
        return {
            "pred_pose_raw": torch.cat((rot_6d, p_cont), dim=1),
            "global_rot": g_rot,
            "body_pose": p_euler,
            "shape": shape,
            "scale": scale,
            "hand": hand,
            "face": face,
            "pred_keypoints_3d": j3d,
            "pred_vertices": verts,
            "pred_joint_coords": jcoords,
            "joint_global_rots": j_rots,
            "mhr_model_params": m_params,
        }


class PerspectiveHead(nn.Module):
    """Weak-to-full perspective camera head predicting ``(s, tx, ty)``."""

    def __init__(
        self, input_dim: int, default_scale_factor: float = 1.0
    ) -> None:
        super().__init__()
        self.ncam = 3
        self.default_scale_factor = default_scale_factor
        self.proj = FFN(
            input_dim, input_dim, output_dims=3, num_fcs=2, add_identity=False
        )

    def forward(
        self, x: torch.Tensor, init_estimate: torch.Tensor
    ) -> torch.Tensor:
        """Predict camera parameters ``(B, 3)``."""
        return cast(torch.Tensor, self.proj(x).float() + init_estimate.float())

    def project(
        self,
        points_3d: torch.Tensor,
        pred_cam: torch.Tensor,
        crop: CropCameraBatch,
    ) -> dict[str, torch.Tensor]:
        """Convert crop-normalized ``pred_cam`` into metric OpenCV camera."""
        cam = pred_cam.clone().float()
        cam[..., [0, 2]] *= -1.0
        bs = (
            crop.bbox_scale[:, 0].float()
            * cam[:, 0]
            * self.default_scale_factor
            + 1e-8
        )
        focal = crop.cam_int[:, 0, 0].float()
        tz = 2.0 * focal / bs
        cx = (
            2.0
            * (crop.bbox_center[:, 0].float() - crop.cam_int[:, 0, 2].float())
            / bs
        )
        cy = (
            2.0
            * (crop.bbox_center[:, 1].float() - crop.cam_int[:, 1, 2].float())
            / bs
        )
        cam_t = torch.stack((cam[:, 1] + cx, cam[:, 2] + cy, tz), dim=-1)
        pts_cam = points_3d.float() + cam_t.unsqueeze(1)
        j2d = perspective_projection(pts_cam, crop.cam_int.float())
        return {
            "pred_keypoints_2d": j2d,
            "pred_cam_t": cam_t,
            "focal_length": focal,
            "pred_keypoints_2d_depth": pts_cam[:, :, 2],
        }


@dataclass(frozen=True)
class _DecoderPoseCallback:
    """Callable turning decoder tokens into MHR outputs and 2D projections."""

    head_pose: MHRHead
    head_camera: PerspectiveHead
    init_pose: torch.Tensor
    init_camera: torch.Tensor
    crop: CropCameraBatch

    def __call__(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        pose_tok = tokens[:, 0]
        pose_out = cast(
            dict[str, torch.Tensor], self.head_pose(pose_tok, self.init_pose)
        )
        pred_cam = cast(
            torch.Tensor, self.head_camera(pose_tok, self.init_camera)
        )
        pose_out["pred_cam"] = pred_cam
        cam_kps = self.head_camera.project(
            pose_out["pred_keypoints_3d"], pred_cam, self.crop
        )
        pose_out.update(cam_kps)
        pose_out["pred_keypoints_2d_cropped"] = _full_to_crop(
            pose_out["pred_keypoints_2d"], self.crop
        )
        return pose_out


@dataclass(frozen=True)
class _KeypointTokenUpdater:
    """Callable updating 2D and 3D keypoint tokens between decoder layers."""

    posemb_2d: FFN
    feat_2d: nn.Linear
    posemb_3d: FFN
    image_emb: torch.Tensor
    kps_start: int
    kps3d_start: int

    def __call__(
        self,
        tokens: torch.Tensor,
        augment: torch.Tensor,
        pose_output: dict[str, torch.Tensor],
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_idx
        tokens = tokens.clone()
        augment = augment.clone()
        k2d = pose_output["pred_keypoints_2d_cropped"]
        z2d = pose_output["pred_keypoints_2d_depth"]
        k01 = k2d + 0.5
        invalid = (
            (k01[..., 0] < 0)
            | (k01[..., 0] > 1)
            | (k01[..., 1] < 0)
            | (k01[..., 1] > 1)
            | (z2d < 1e-5)
        )
        end2d = self.kps_start + 70
        augment[:, self.kps_start : end2d] = self.posemb_2d(
            k2d.to(self.image_emb.dtype)
        ) * (~invalid[:, :, None])
        feats = (
            F.grid_sample(
                self.image_emb.float(),
                (k2d * 2.0)[:, :, None, :].float(),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            .squeeze(3)
            .permute(0, 2, 1)
            .to(self.image_emb.dtype)
        )
        tokens[:, self.kps_start : end2d] += self.feat_2d(
            feats * (~invalid[:, :, None])
        )
        k3d = pose_output["pred_keypoints_3d"]
        pelvis = 0.5 * (k3d[:, [9], :] + k3d[:, [10], :])
        end3d = self.kps3d_start + 70
        augment[:, self.kps3d_start : end3d] = self.posemb_3d(
            (k3d - pelvis).to(self.image_emb.dtype)
        )
        return tokens, augment


def _full_to_crop(
    keypoints_2d: torch.Tensor, crop: CropCameraBatch
) -> torch.Tensor:
    """Convert full-image 2D keypoints to crop-normalized ``[-0.5, 0.5]``."""
    ones = torch.ones_like(keypoints_2d[:, :, :1])
    hom = torch.cat((keypoints_2d.float(), ones), dim=-1)
    warped = hom @ crop.affine_trans.float().mT
    return warped[:, :, :2] / crop.img_size.float().unsqueeze(1) - 0.5


def _compute_ray_cond(crop: CropCameraBatch) -> torch.Tensor:
    """Compute per-pixel camera ray directions ``(B, 2, H, W)`` on crop."""
    b, _, h, w = crop.img.shape
    dev = crop.img.device
    gy, gx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    aff = crop.affine_trans.float()[:, None, None]
    full_xy = (grid - aff[..., :, 2]) / aff[..., [0, 1], [0, 1]]
    k = crop.cam_int.float()[:, None, None]
    rays = (full_xy - k[..., [0, 1], 2]) / k[..., [0, 1], [0, 1]]
    return rays.permute(0, 3, 1, 2).contiguous()


def _cliff_condition(crop: CropCameraBatch) -> torch.Tensor:
    """Build CLIFF bounding-box center & scale condition normalized by focal."""
    cx = crop.bbox_center[:, 0] - crop.cam_int[:, 0, 2]
    cy = crop.bbox_center[:, 1] - crop.cam_int[:, 1, 2]
    b = crop.bbox_scale[:, 0]
    f = crop.cam_int[:, 0, 0]
    return torch.stack((cx / f, cy / f, b / f), dim=-1).to(crop.img.dtype)


def _crop_to_hand_xyxy(
    hand_boxes: torch.Tensor, crop: CropCameraBatch, img_size: int = 512
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Map predicted normalized left/right hand boxes back to full image."""
    boxes_np = hand_boxes.detach().float().cpu().numpy() * float(img_size)
    aff = crop.affine_trans[0].detach().float().cpu().numpy()
    scale_x = float(aff[0, 0])
    trans_xy = aff[:2, 2]
    out: list[npt.NDArray[np.float32]] = []
    for idx in (0, 1):
        side = boxes_np[0, idx]
        center = (side[:2] - trans_xy) / scale_x
        box_s = max(float(side[2]), float(side[3])) / scale_x
        half = 0.5 * box_s
        out.append(
            np.array(
                [
                    center[0] - half,
                    center[1] - half,
                    center[0] + half,
                    center[1] + half,
                ],
                dtype=np.float32,
            )
        )
    return out[0], out[1]


def prepare_crop_batch(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8] | None,
    box_xyxy: npt.NDArray[np.float32],
    cam_int: torch.Tensor,
    padding: float = 1.25,
) -> CropCameraBatch:
    """Build single-person ``512x512`` affine-warped crop batch."""
    height, width = rgb.shape[:2]
    center, scale = bbox_xyxy2cs(box_xyxy, padding=padding)
    scale = fix_aspect_ratio(fix_aspect_ratio(scale, 0.75), 1.0)
    warp = get_warp_matrix(center, scale, (512, 512))
    img_w = cv2.warpAffine(rgb, warp, (512, 512), flags=cv2.INTER_LINEAR)
    img_t = (
        torch.from_numpy(img_w).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    )
    has_mask = mask is not None
    mask_src = (
        mask if mask is not None else np.zeros((height, width), dtype=np.uint8)
    )
    mask_w = cv2.warpAffine(mask_src, warp, (512, 512), flags=cv2.INTER_LINEAR)
    mask_t = torch.from_numpy(mask_w).float().reshape(1, 1, 512, 512)
    if mask_t.max() > 1.0:
        mask_t = mask_t / 255.0
    dev = cam_int.device
    return CropCameraBatch(
        img=img_t.to(dev),
        mask=mask_t.to(dev),
        mask_score=torch.tensor([1.0 if has_mask else 0.0], device=dev),
        bbox_center=torch.from_numpy(center).unsqueeze(0).to(dev),
        bbox_scale=torch.from_numpy(scale).unsqueeze(0).to(dev),
        ori_img_size=torch.tensor([[float(width), float(height)]], device=dev),
        img_size=torch.tensor([[512.0, 512.0]], device=dev),
        affine_trans=torch.from_numpy(warp).unsqueeze(0).to(dev),
        cam_int=cam_int,
    )


class SAM3DBodyNet(nn.Module):
    """Pure-PyTorch SAM 3D Body (DINOv3 ViT-H/16+ + MHR) inference network."""

    def __init__(self, mhr_model: torch.jit.ScriptModule) -> None:
        super().__init__()
        mean = torch.tensor(_IMAGE_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGE_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)
        self.backbone = Dinov3Backbone(img_size=512)
        self.head_pose = MHRHead(1024, mhr_model, enable_hand_model=False)
        self.init_pose = nn.Embedding(1, self.head_pose.npose)
        self.head_pose_hand = MHRHead(1024, mhr_model, enable_hand_model=True)
        self.init_pose_hand = nn.Embedding(1, self.head_pose_hand.npose)
        self.head_camera = PerspectiveHead(1024, default_scale_factor=1.0)
        self.init_camera = nn.Embedding(1, 3)
        self.head_camera_hand = PerspectiveHead(1024, default_scale_factor=10.0)
        self.init_camera_hand = nn.Embedding(1, 3)
        init_dim = self.head_pose.npose + 3 + 3
        self.init_to_token_mhr = nn.Linear(init_dim, 1024)
        self.prev_to_token_mhr = nn.Linear(init_dim - 3, 1024)
        self.init_to_token_mhr_hand = nn.Linear(init_dim, 1024)
        self.prev_to_token_mhr_hand = nn.Linear(init_dim - 3, 1024)
        self.prompt_encoder = PromptEncoder(embed_dim=1280, num_body_joints=70)
        self.prompt_to_token = nn.Linear(1280, 1024)
        self.decoder = PromptableDecoder()
        self.decoder_hand = PromptableDecoder()
        self.hand_pe_layer = PositionEmbeddingRandom(640)
        self.ray_cond_emb = CameraEncoder(embed_dim=1280, patch_size=16)
        self.ray_cond_emb_hand = CameraEncoder(embed_dim=1280, patch_size=16)
        self.hand_box_embedding = nn.Embedding(2, 1024)
        self.hand_cls_embed = nn.Linear(1024, 2)
        self.bbox_embed = MLP(1024, 1024, 4, 3)
        self.keypoint_embedding = nn.Embedding(70, 1024)
        self.keypoint_embedding_hand = nn.Embedding(70, 1024)
        self.keypoint_posemb_linear = FFN(
            2, 1024, output_dims=1024, num_fcs=2, add_identity=False
        )
        self.keypoint_posemb_linear_hand = FFN(
            2, 1024, output_dims=1024, num_fcs=2, add_identity=False
        )
        self.keypoint_feat_linear = nn.Linear(1280, 1024)
        self.keypoint_feat_linear_hand = nn.Linear(1280, 1024)
        self.keypoint3d_embedding = nn.Embedding(70, 1024)
        self.keypoint3d_embedding_hand = nn.Embedding(70, 1024)
        self.keypoint3d_posemb_linear = FFN(
            3, 1024, output_dims=1024, num_fcs=2, add_identity=False
        )
        self.keypoint3d_posemb_linear_hand = FFN(
            3, 1024, output_dims=1024, num_fcs=2, add_identity=False
        )

    def _encode_image(self, crop: CropCameraBatch) -> torch.Tensor:
        mean = cast(torch.Tensor, self.image_mean).to(crop.img.dtype)
        std = cast(torch.Tensor, self.image_std).to(crop.img.dtype)
        normed = (crop.img - mean) / std
        emb = self.backbone(normed).to(crop.img.dtype)
        m_emb, no_m = self.prompt_encoder.get_mask_embeddings(
            crop.mask.to(emb.dtype), emb.shape[0], (emb.shape[2], emb.shape[3])
        )
        m_score = crop.mask_score.view(-1, 1, 1, 1).to(emb.dtype)
        mask_add = torch.where(
            m_score > 0, m_score * m_emb.to(emb.dtype), no_m.to(emb.dtype)
        )
        return cast(torch.Tensor, emb + mask_add)

    def _decode_branch(
        self,
        emb: torch.Tensor,
        crop: CropCameraBatch,
        hand: bool,
        keypoints: torch.Tensor,
        prev_estimate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b = emb.shape[0]
        init_pose = (
            self.init_pose_hand if hand else self.init_pose
        ).weight.expand(b, -1)
        init_cam = (
            self.init_camera_hand if hand else self.init_camera
        ).weight.expand(b, -1)
        init_est = torch.cat((init_pose, init_cam), dim=-1).unsqueeze(1)
        cond = _cliff_condition(crop).view(b, 1, -1)
        init_to_tok = (
            self.init_to_token_mhr_hand if hand else self.init_to_token_mhr
        )
        prev_to_tok = (
            self.prev_to_token_mhr_hand if hand else self.prev_to_token_mhr
        )
        pose_toks = init_to_tok(torch.cat((cond, init_est), dim=-1))
        prev_toks = prev_to_tok(
            init_est if prev_estimate is None else prev_estimate
        )
        pe_src = (
            self.hand_pe_layer((emb.shape[2], emb.shape[3])).unsqueeze(0)
            if hand
            else self.prompt_encoder.get_dense_pe((emb.shape[2], emb.shape[3]))
        ).to(emb.dtype)
        ray_enc = self.ray_cond_emb_hand if hand else self.ray_cond_emb
        emb = ray_enc(emb, _compute_ray_cond(crop))
        p_emb = self.prompt_to_token(self.prompt_encoder(keypoints)).to(
            emb.dtype
        )
        h_emb = self.hand_box_embedding.weight[None].expand(b, -1, -1)
        kp_emb = (
            (self.keypoint_embedding_hand if hand else self.keypoint_embedding)
            .weight[None]
            .expand(b, -1, -1)
        )
        kp3d_emb = (
            (
                self.keypoint3d_embedding_hand
                if hand
                else self.keypoint3d_embedding
            )
            .weight[None]
            .expand(b, -1, -1)
        )
        toks = torch.cat(
            (pose_toks, prev_toks, p_emb, h_emb, kp_emb, kp3d_emb), dim=1
        )
        aug = torch.zeros_like(toks)
        aug[:, 1:2] = prev_toks
        aug[:, 2 : 2 + p_emb.shape[1]] = p_emb
        pose_cb = _DecoderPoseCallback(
            head_pose=self.head_pose_hand if hand else self.head_pose,
            head_camera=self.head_camera_hand if hand else self.head_camera,
            init_pose=init_pose,
            init_camera=init_cam,
            crop=crop,
        )
        kps_start = 2 + p_emb.shape[1] + 2
        kp_cb = _KeypointTokenUpdater(
            posemb_2d=self.keypoint_posemb_linear_hand
            if hand
            else self.keypoint_posemb_linear,
            feat_2d=self.keypoint_feat_linear_hand
            if hand
            else self.keypoint_feat_linear,
            posemb_3d=self.keypoint3d_posemb_linear_hand
            if hand
            else self.keypoint3d_posemb_linear,
            image_emb=emb,
            kps_start=kps_start,
            kps3d_start=kps_start + 70,
        )
        dec = self.decoder_hand if hand else self.decoder
        out_toks, pose_list = dec(toks, emb, aug, pe_src, pose_cb, kp_cb)
        pose_out = pose_list[-1]
        hand_toks = out_toks[:, 2 + p_emb.shape[1] : 2 + p_emb.shape[1] + 2]
        pose_out["hand_box"] = self.bbox_embed(hand_toks).sigmoid()
        pose_out["hand_logits"] = self.hand_cls_embed(hand_toks)
        return out_toks, pose_out

    def _run_hand_crops(
        self,
        rgb: npt.NDArray[np.uint8],
        body_out: dict[str, torch.Tensor],
        body_crop: CropCameraBatch,
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        CropCameraBatch,
        CropCameraBatch,
    ]:
        width = rgb.shape[1]
        left_xyxy, right_xyxy = _crop_to_hand_xyxy(
            body_out["hand_box"], body_crop
        )
        tmp = left_xyxy.copy()
        left_flip = np.array(
            [width - tmp[2] - 1.0, tmp[1], width - tmp[0] - 1.0, tmp[3]],
            dtype=np.float32,
        )
        dummy = torch.tensor([[[0.0, 0.0, -2.0]]], device=body_crop.img.device)
        batch_lh = prepare_crop_batch(
            rgb[:, ::-1].copy(), None, left_flip, body_crop.cam_int, padding=0.9
        )
        _, lh = self._decode_branch(
            self._encode_image(batch_lh), batch_lh, True, dummy
        )
        s_r_m = float(self.head_pose.scale_mean[8].item())
        s_l_m = float(self.head_pose.scale_mean[9].item())
        s_r_s = float(self.head_pose.scale_comps[8, 8].item())
        s_l_s = float(self.head_pose.scale_comps[9, 9].item())
        lh["scale"][:, 9] = (
            (s_r_m + s_r_s * lh["scale"][:, 8]) - s_l_m
        ) / s_l_s
        lh["joint_global_rots"][:, 78] = lh["joint_global_rots"][:, 42].clone()
        lh["joint_global_rots"][:, 78, [1, 2], :] *= -1.0
        lh["hand"][:, :54] = lh["hand"][:, 54:]
        batch_rh = prepare_crop_batch(
            rgb, None, right_xyxy, body_crop.cam_int, padding=0.9
        )
        _, rh = self._decode_branch(
            self._encode_image(batch_rh), batch_rh, True, dummy
        )
        return lh, rh, batch_lh, batch_rh

    def _compute_hand_validity(
        self,
        body_out: dict[str, torch.Tensor],
        lh: dict[str, torch.Tensor],
        rh: dict[str, torch.Tensor],
        b_lh: CropCameraBatch,
        b_rh: CropCameraBatch,
    ) -> torch.Tensor:
        width = float(b_lh.ori_img_size[0, 0].item())
        ori_wrist = euler_xzy_to_rotmat(
            body_out["body_pose"][:, [41, 43, 42, 31, 33, 32]].reshape(-1, 2, 3)
        )
        dev = body_out["body_pose"].device
        low_arm = body_out["joint_global_rots"][
            :, torch.tensor([76, 40], device=dev)
        ]
        w_zero = (
            low_arm
            @ self.head_pose.joint_rotation[
                torch.tensor([77, 41], device=dev)
            ].float()
        )
        pred_w = torch.stack(
            (lh["joint_global_rots"][:, 78], rh["joint_global_rots"][:, 42]),
            dim=1,
        )
        fused = torch.einsum("kabc,kabd->kadc", pred_w, w_zero)
        ang_ok = rotation_angle_difference(ori_wrist, fused) < 1.4
        size_ok = torch.stack(
            ((b_lh.bbox_scale > 64).all(1), (b_rh.bbox_scale > 64).all(1)),
            dim=1,
        )
        k2d_ok = torch.stack(
            (
                lh["pred_keypoints_2d_cropped"].abs().amax((1, 2)) < 0.5,
                rh["pred_keypoints_2d_cropped"].abs().amax((1, 2)) < 0.5,
            ),
            dim=1,
        )
        r_w = rh["pred_keypoints_2d"][:, [41]]
        l_w = lh["pred_keypoints_2d"][:, [41]].clone()
        l_w[:, :, 0] = width - l_w[:, :, 0] - 1.0
        r_dist = (r_w - body_out["pred_keypoints_2d"][:, [41]]).norm(
            dim=-1
        ) / b_rh.bbox_scale[:, 0:1]
        l_dist = (l_w - body_out["pred_keypoints_2d"][:, [62]]).norm(
            dim=-1
        ) / b_lh.bbox_scale[:, 0:1]
        w_ok = torch.cat((l_dist < 0.25, r_dist < 0.25), dim=1)
        return ang_ok & size_ok & k2d_ok & w_ok

    def _fuse_hand_ik(
        self,
        body_out: dict[str, torch.Tensor],
        lh: dict[str, torch.Tensor],
        rh: dict[str, torch.Tensor],
        hand_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        upd_hand = torch.cat((lh["hand"][:, :54], rh["hand"][:, 54:]), dim=1)
        upd_scale = body_out["scale"].clone()
        upd_scale[:, 9], upd_scale[:, 8] = lh["scale"][:, 9], rh["scale"][:, 8]
        upd_scale[:, 18:] = 0.5 * (lh["scale"][:, 18:] + rh["scale"][:, 18:])
        upd_shape = body_out["shape"].clone()
        upd_shape[:, 40:] = 0.5 * (lh["shape"][:, 40:] + rh["shape"][:, 40:])
        _, _, _, _, j_rots = self.head_pose.mhr_forward(
            torch.zeros_like(body_out["global_rot"]),
            body_out["global_rot"],
            body_out["body_pose"],
            upd_hand,
            upd_scale,
            upd_shape,
            body_out["face"],
        )
        dev = hand_valid.device
        w_zero = (
            j_rots[:, torch.tensor([76, 40], device=dev)]
            @ self.head_pose.joint_rotation[
                torch.tensor([77, 41], device=dev)
            ].float()
        )
        pred_w = torch.stack(
            (lh["joint_global_rots"][:, 78], rh["joint_global_rots"][:, 42]),
            dim=1,
        )
        fused = torch.einsum("kabc,kabd->kadc", pred_w, w_zero)
        wrist_xzy = fix_wrist_euler(rotmat_to_euler_xzy(fused))
        ori_wrist = euler_xzy_to_rotmat(
            body_out["body_pose"][:, [41, 43, 42, 31, 33, 32]].reshape(-1, 2, 3)
        )
        valid = (
            hand_valid & (rotation_angle_difference(ori_wrist, fused) < 1.4)
        ).unsqueeze(-1)
        bp = body_out["body_pose"].clone()
        bp[:, [41, 43, 42, 31, 33, 32]] = torch.where(
            valid, wrist_xzy, bp[:, [41, 43, 42, 31, 33, 32]].reshape(-1, 2, 3)
        ).reshape(-1, 6)
        final_hand = torch.where(
            valid,
            upd_hand.reshape(-1, 2, 54),
            body_out["hand"].reshape(-1, 2, 54),
        ).reshape(-1, 108)
        final_scale = body_out["scale"].clone()
        final_scale[:, 9] = torch.where(
            valid[:, 0, 0], upd_scale[:, 9], final_scale[:, 9]
        )
        final_scale[:, 8] = torch.where(
            valid[:, 1, 0], upd_scale[:, 8], final_scale[:, 8]
        )
        verts, j3d, jcoords, m_params, _ = self.head_pose.mhr_forward(
            torch.zeros_like(body_out["global_rot"]),
            body_out["global_rot"],
            bp,
            final_hand,
            final_scale,
            body_out["shape"],
            body_out["face"],
        )
        verts, j3d, jcoords = (
            verts.clone(),
            j3d[:, :70].clone(),
            jcoords.clone(),
        )
        verts[..., [1, 2]] *= -1.0
        j3d[..., [1, 2]] *= -1.0
        jcoords[..., [1, 2]] *= -1.0
        out = dict(body_out)
        (
            out["pred_vertices"],
            out["pred_keypoints_3d"],
            out["pred_joint_coords"],
        ) = verts, j3d, jcoords
        out["mhr_model_params"] = m_params
        return out

    def forward_full(
        self, rgb: npt.NDArray[np.uint8], body_crop: CropCameraBatch
    ) -> dict[str, torch.Tensor]:
        """Run full-body inference with hand crop refinement and wrist IK."""
        emb = self._encode_image(body_crop)
        dummy = torch.tensor([[[0.0, 0.0, -2.0]]], device=body_crop.img.device)
        _, body_out = self._decode_branch(emb, body_crop, False, dummy)
        lh, rh, b_lh, b_rh = self._run_hand_crops(rgb, body_out, body_crop)
        hand_valid = self._compute_hand_validity(body_out, lh, rh, b_lh, b_rh)
        width = float(rgb.shape[1])
        r_w = rh["pred_keypoints_2d"][:, [41]]
        l_w = lh["pred_keypoints_2d"][:, [41]].clone()
        l_w[:, :, 0] = width - l_w[:, :, 0] - 1.0
        kp_full = torch.cat(
            (
                r_w,
                l_w,
                body_out["pred_keypoints_2d"][:, [8]],
                body_out["pred_keypoints_2d"][:, [7]],
            ),
            dim=1,
        )
        kp_crop = _full_to_crop(kp_full, body_crop)
        idxs = torch.tensor(
            [41, 62, 8, 7], device=kp_crop.device, dtype=kp_crop.dtype
        )
        kp_p = torch.cat((kp_crop, idxs.view(1, 4, 1)), dim=-1)
        valid_kp = ((kp_crop > -0.5) & (kp_crop < 0.5)).all(dim=2) & hand_valid[
            :, [1, 0, 1, 0]
        ]
        if bool(torch.any(valid_kp)):
            sel = kp_p[:, valid_kp[0]].clone()
            sel[:, :, :2] = torch.clamp(sel[:, :, :2] + 0.5, 0.0, 1.0)
            prev = torch.cat(
                (
                    body_out["pred_pose_raw"],
                    body_out["shape"],
                    body_out["scale"],
                    body_out["hand"],
                    body_out["face"],
                    body_out["pred_cam"],
                ),
                dim=1,
            ).unsqueeze(1)
            _, body_out = self._decode_branch(
                emb, body_crop, False, sel, prev_estimate=prev
            )
        return self._fuse_hand_ik(body_out, lh, rh, hand_valid)


def _remap_backbone_key(
    key: str,
    val: torch.Tensor,
    sd: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
) -> None:
    if not key.startswith("backbone.encoder."):
        out[key] = val
        return
    sub = key[len("backbone.encoder.") :]
    if sub == "storage_tokens":
        out["backbone.encoder.reg_token"] = val
        return
    if sub == "rope_embed.periods" or ".attn.qkv.bias_mask" in sub:
        return
    if ".attn.qkv.bias" in sub:
        dim = val.shape[0] // 3
        b_mask = sd.get(f"{key}_mask")
        eff = val * b_mask if b_mask is not None else val
        out[
            f"backbone.encoder.{sub.replace('.attn.qkv.bias', '.attn.q_bias')}"
        ] = eff[:dim]
        out[
            f"backbone.encoder.{sub.replace('.attn.qkv.bias', '.attn.v_bias')}"
        ] = eff[2 * dim :]
        return
    mapped = (
        sub.replace(".ls1.gamma", ".gamma_1")
        .replace(".ls2.gamma", ".gamma_2")
        .replace(".mlp.w1.", ".mlp.fc1_g.")
        .replace(".mlp.w2.", ".mlp.fc1_x.")
        .replace(".mlp.w3.", ".mlp.fc2.")
    )
    out[f"backbone.encoder.{mapped}"] = val


def load_sam3d_body_checkpoint(model: SAM3DBodyNet, ckpt_path: Path) -> None:
    """Load official ``model.ckpt`` into ``SAM3DBodyNet`` verifying all keys."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    mapped: dict[str, torch.Tensor] = {}
    for key, val in sd.items():
        _remap_backbone_key(key, val, sd, mapped)
    periods = sd.get("backbone.encoder.rope_embed.periods")
    if periods is not None:
        enc = cast(_EvaEncoderProtocol, model.backbone.encoder)
        enc.rope.periods.data.copy_(periods.float())
        enc.rope._cache_embed([32, 32])
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    bad_missing = [k for k in missing if ".mhr." not in k]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={bad_missing[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
