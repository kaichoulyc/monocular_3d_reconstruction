"""Pure-PyTorch MultiHMR SMPL-X pose estimator for LHM++."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.layered.lhmpp_skinning import (
    SmplxPoseParams,
    rotmat_to_axis_angle,
)
from splat_studio.layered.sam3d_body_math import rot6d_to_rotmat

_IMG_MEAN = (0.485, 0.456, 0.406)
_IMG_STD = (0.229, 0.224, 0.225)


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, ch = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, seq, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        proj: torch.Tensor = self.proj(
            out.transpose(1, 2).reshape(bsz, seq, ch)
        )
        return proj


class _DinoMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(F.gelu(self.fc1(x)))
        return out


class _DinoBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttn(dim, num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMLP(dim)
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        out: torch.Tensor = x + self.ls2(self.mlp(self.norm2(x)))
        return out


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, embed_dim: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj(x).flatten(2).transpose(1, 2)
        return out


class Dinov2ViT(nn.Module):
    """Pure-PyTorch Meta DINOv2 ViT-L/14 (with optional register tokens)."""

    def __init__(
        self,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        num_register_tokens: int = 0,
        has_mask_token: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = 14
        self.embed_dim = embed_dim
        self.num_register_tokens = num_register_tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, embed_dim))
        if has_mask_token:
            self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        else:
            self.register_parameter("mask_token", None)
        if num_register_tokens > 0:
            self.register_tokens = nn.Parameter(
                torch.zeros(1, num_register_tokens, embed_dim)
            )
        else:
            self.register_parameter("register_tokens", None)
        self.patch_embed = _PatchEmbed(14, embed_dim)
        self.blocks = nn.ModuleList(
            [_DinoBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def _interp_pos_embed(
        self,
        grid_h: int,
        grid_w: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        n_src = int(patch_pos.shape[1])
        src_side = math.isqrt(n_src)
        if grid_h == src_side and grid_w == src_side:
            return self.pos_embed.to(dtype)
        dim = int(patch_pos.shape[-1])
        grid = (
            patch_pos.float()
            .reshape(1, src_side, src_side, dim)
            .permute(0, 3, 1, 2)
        )
        # Meta DINOv2 adds a tiny +0.1 offset to avoid float rounding mismatch.
        up = F.interpolate(
            grid,
            size=(grid_h, grid_w),
            mode="bicubic",
            align_corners=False,
        )
        flat = up.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, dim)
        return torch.cat([cls_pos.float(), flat], dim=1).to(dtype)

    def forward_tokens(
        self,
        x: torch.Tensor,
        drop_registers: bool = True,
    ) -> torch.Tensor:
        """Return normalized ``[B, 1 + P, C]`` (CLS + patch tokens)."""
        bsz, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        patches = self.patch_embed(x)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tok, patches], dim=1)
        tokens = tokens + self._interp_pos_embed(gh, gw, tokens.dtype)
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(bsz, -1, -1)
            tokens = torch.cat([tokens[:, :1], regs, tokens[:, 1:]], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        if drop_registers and self.num_register_tokens > 0:
            p_start = 1 + self.num_register_tokens
            return torch.cat([tokens[:, :1], tokens[:, p_start:]], dim=1)
        out_tok: torch.Tensor = tokens
        return out_tok


def _fourier_ray_encoding(
    k_mat: torch.Tensor,
    grid_h: int,
    grid_w: int,
    patch_size: int = 14,
) -> torch.Tensor:
    """Compute MultiHMR 99-channel Fourier camera ray positional encoding."""
    ys = torch.arange(grid_h, device=k_mat.device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=k_mat.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([gy, gx], dim=-1) * patch_size + (patch_size // 2)
    pts = pts.reshape(1, -1, 2)
    hom = torch.cat([pts, torch.ones_like(pts[..., :1])], dim=-1)
    rays = torch.einsum("bij,bkj->bki", torch.inverse(k_mat.float()), hom)
    bands = torch.linspace(
        1.0, 32.0, steps=16, device=k_mat.device, dtype=torch.float32
    )
    feats = (rays.unsqueeze(-1) * bands.view(1, 1, 1, 16)).reshape(
        1, grid_h * grid_w, 48
    )
    sin_cos = torch.cat(
        [torch.sin(math.pi * feats), torch.cos(math.pi * feats)], dim=-1
    )
    enc = torch.cat([rays, sin_cos], dim=-1)
    return enc.reshape(1, grid_h, grid_w, 99)


class _CrossAttnBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        heads: int,
        dim_head: int,
    ) -> None:
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.sa_norm = nn.LayerNorm(dim)
        self.sa_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.sa_out = nn.Linear(inner, dim)
        self.ca_norm = nn.LayerNorm(dim)
        self.ca_q = nn.Linear(dim, inner, bias=False)
        self.ca_kv = nn.Linear(context_dim, inner * 2, bias=False)
        self.ca_out = nn.Linear(inner, dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff_1 = nn.Linear(dim, dim)
        self.ff_2 = nn.Linear(dim, dim)

    def _mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        bsz, nq, _ = q.shape
        nk = int(k.shape[1])
        qh = q.reshape(bsz, nq, self.heads, self.dim_head).transpose(1, 2)
        kh = k.reshape(bsz, nk, self.heads, self.dim_head).transpose(1, 2)
        vh = v.reshape(bsz, nk, self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0)
        res: torch.Tensor = out.transpose(1, 2).reshape(bsz, nq, -1)
        return res

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        xs = self.sa_norm(x)
        q, k, v = self.sa_qkv(xs).chunk(3, dim=-1)
        x = x + self.sa_out(self._mha(q, k, v))
        xc = self.ca_norm(x)
        kc, vc = self.ca_kv(context).chunk(2, dim=-1)
        x = x + self.ca_out(self._mha(self.ca_q(xc), kc, vc))
        xf = self.ff_norm(x)
        out: torch.Tensor = x + self.ff_2(F.gelu(self.ff_1(xf)))
        return out


class _HPHHead(nn.Module):
    """MultiHMR Human Pose Head (2-layer cross-attention SMPL-X decoder)."""

    init_body_pose: torch.Tensor
    init_betas: torch.Tensor
    init_cam: torch.Tensor
    init_expression: torch.Tensor

    def __init__(
        self,
        context_dim: int = 1123,
        dim: int = 1024,
        res: int = 64,
    ) -> None:
        super().__init__()
        npose = 53 * 6
        self.to_token_embedding = nn.Linear(npose + 10 + 3 + context_dim, dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, dim))
        self.layers = nn.ModuleList(
            [
                _CrossAttnBlock(dim, context_dim, heads=8, dim_head=32)
                for _ in range(2)
            ]
        )
        self.decpose = nn.Linear(dim, npose)
        self.decshape = nn.Linear(dim, 10)
        self.deccam = nn.Linear(dim, 3)
        self.decexpression = nn.Linear(dim, 10)
        self.cross_queries_x = nn.Parameter(torch.zeros(res, context_dim))
        self.cross_queries_y = nn.Parameter(torch.zeros(res, context_dim))
        self.cross_values_x = nn.Parameter(torch.zeros(res, context_dim))
        self.cross_values_y = nn.Parameter(torch.zeros(res, context_dim))
        self.register_buffer("init_body_pose", torch.zeros(1, npose))
        self.register_buffer("init_betas", torch.zeros(1, 10))
        self.register_buffer("init_cam", torch.zeros(1, 3))
        self.register_buffer("init_expression", torch.zeros(1, 10))

    def forward(
        self,
        z_central: torch.Tensor,
        z_map: torch.Tensor,
        gy: int,
        gx: int,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Decode SMPL-X 6D poses, betas, expression, and cam depth."""
        q_in = z_central + self.cross_queries_x[gy] + self.cross_queries_y[gx]
        kv_map = z_map.clone()
        kv_map[0, :, gy, gx] = (
            kv_map[0, :, gy, gx]
            + self.cross_values_x[gy]
            + self.cross_values_y[gx]
        )
        context = kv_map.flatten(2).transpose(1, 2)
        tok = torch.cat(
            [
                q_in.unsqueeze(0),
                self.init_body_pose,
                self.init_betas,
                self.init_cam,
            ],
            dim=-1,
        )
        x = self.to_token_embedding(tok).unsqueeze(1) + self.pos_embedding
        for layer in self.layers:
            x = layer(x, context)
        out = x.squeeze(1)
        pose6d = self.decpose(out) + self.init_body_pose
        betas = self.decshape(out) + self.init_betas
        cam = self.deccam(out) + self.init_cam
        expr = self.decexpression(out) + self.init_expression
        rotmats = rot6d_to_rotmat(pose6d.reshape(53, 6)).unsqueeze(0)
        return (
            {
                "global_orient": rotmats[:, :1],
                "body_pose": rotmats[:, 1:],
                "betas": betas,
                "expression": expr,
            },
            cam,
        )


def _remap_multihmr_keys(raw_sd: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Map ``multiHMR_896_L.pt`` state dict keys to ``MultiHMRNet``."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not torch.is_tensor(v):
            continue
        if k.startswith("backbone.encoder."):
            out[k.replace("backbone.encoder.", "backbone.")] = v
        elif k.startswith(("mlp_classif.", "mlp_offset.")):
            out[k] = v
        elif k.startswith("x_attention_head.transformer.transformer.layers."):
            rest = k.split("x_attention_head.transformer.transformer.layers.")[
                1
            ]
            parts = rest.split(".")
            li, slot = parts[0], parts[1]
            tail = ".".join(parts[2:])
            base = f"head.layers.{li}."
            if slot == "0":
                tail = (
                    tail.replace("norm.", "sa_norm.")
                    .replace("fn.to_qkv.", "sa_qkv.")
                    .replace("fn.to_out.0.", "sa_out.")
                )
            elif slot == "1":
                tail = (
                    tail.replace("norm.", "ca_norm.")
                    .replace("fn.to_q.", "ca_q.")
                    .replace("fn.to_kv.", "ca_kv.")
                    .replace("fn.to_out.0.", "ca_out.")
                )
            elif slot == "2":
                tail = (
                    tail.replace("norm.", "ff_norm.")
                    .replace("fn.net.0.", "ff_1.")
                    .replace("fn.net.3.", "ff_2.")
                )
            out[base + tail] = v
        elif k.startswith("x_attention_head.transformer."):
            out[k.replace("x_attention_head.transformer.", "head.")] = v
        elif k.startswith("x_attention_head."):
            name = k.replace("x_attention_head.", "head.")
            if not name.endswith("init_betas_kid"):
                out[name] = v
    return out


class MultiHMRNet(nn.Module):
    """Pure-PyTorch MultiHMR-896-L pose network (zero ``roma``/``smplx``)."""

    def __init__(self) -> None:
        super().__init__()
        self.img_size = 896
        self.patch_size = 14
        self.backbone = Dinov2ViT(
            embed_dim=1024, depth=24, num_heads=16, num_register_tokens=0
        )
        # Override pos_embed to match 896x896 (64x64 patches) if loaded.
        self.backbone.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + 37 * 37, 1024)
        )
        self.mlp_classif = nn.Sequential(
            nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1)
        )
        self.mlp_offset = nn.Sequential(
            nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 2)
        )
        self.head = _HPHHead(context_dim=1024 + 99, dim=1024, res=64)

    def _select_detection(
        self,
        scores_2d: torch.Tensor,
        mask_896: npt.NDArray[np.float32] | None,
        det_thresh: float = 0.2,
    ) -> tuple[int, int, float] | None:
        hmax = F.max_pool2d(scores_2d, kernel_size=3, stride=1, padding=1)
        peaks = scores_2d * (hmax == scores_2d).float()
        ys, xs = torch.nonzero(peaks[0, 0] >= det_thresh, as_tuple=True)
        if ys.numel() == 0:
            best_idx = int(torch.argmax(scores_2d[0, 0]).item())
            w_g = int(scores_2d.shape[-1])
            by, bx = divmod(best_idx, w_g)
            score = float(scores_2d[0, 0, by, bx].item())
            return (by, bx, score) if score >= 0.08 else None
        if mask_896 is None:
            vals = peaks[0, 0, ys, xs]
            top = int(torch.argmax(vals).item())
            return int(ys[top]), int(xs[top]), float(vals[top])
        # Pick detection inside (or closest to) the user's BiRefNet mask.
        mask_grid = F.interpolate(
            torch.from_numpy(mask_896)[None, None],
            size=scores_2d.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        m_scores = mask_grid[ys.cpu(), xs.cpu()] * peaks[0, 0, ys, xs].cpu()
        if float(m_scores.max().item()) > 0.01:
            top = int(torch.argmax(m_scores).item())
        else:
            top = int(torch.argmax(peaks[0, 0, ys, xs]).item())
        return int(ys[top]), int(xs[top]), float(peaks[0, 0, ys[top], xs[top]])

    @torch.no_grad()
    def predict(
        self,
        img_tensor: torch.Tensor,
        k_mat: torch.Tensor,
        mask_896: npt.NDArray[np.float32] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Run MultiHMR forward pass returning SMPL-X tensors or ``None``."""
        tokens = self.backbone.forward_tokens(img_tensor, drop_registers=True)[
            :, 1:
        ]
        gh = gw = self.img_size // self.patch_size
        scores_2d = torch.sigmoid(self.mlp_classif(tokens)).clamp(
            1e-4, 1.0 - 1e-4
        )
        scores_2d = scores_2d.transpose(1, 2).reshape(1, 1, gh, gw)
        det = self._select_detection(scores_2d, mask_896)
        if det is None:
            return None
        gy, gx, _ = det
        z_map = tokens.transpose(1, 2).reshape(1, 1024, gh, gw)
        z_k = _fourier_ray_encoding(k_mat, gh, gw, self.patch_size)
        z_central = torch.cat([z_map[0, :, gy, gx], z_k[0, gy, gx]], dim=0)
        z_all = torch.cat([z_map, z_k.permute(0, 3, 1, 2)], dim=1)
        params, cam = self.head(z_central, z_all, gy, gx)
        offset = self.mlp_offset(z_map[0, :, gy, gx])
        loc = (
            torch.tensor([gx, gy], device=z_map.device, dtype=torch.float32)
            + 0.5
            + offset
        ) * self.patch_size
        focal = float(k_mat[0, 0, 0].item())
        fovn_focal = self.img_size / (2.0 * math.tan(math.radians(60.0) / 2.0))
        raw_d = float(cam[0, 0].item())
        dist = math.exp(min(max(raw_d, -4.0), 4.0)) * (focal / fovn_focal)
        params["dist"] = torch.tensor([dist], device=z_map.device)
        params["loc"] = loc
        out: dict[str, torch.Tensor] = params
        return out


def load_multihmr(ckpt_path: Path, device: torch.device) -> MultiHMRNet:
    """Load ``multiHMR_896_L.pt`` strictly into pure-PyTorch ``MultiHMRNet``."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    remapped = _remap_multihmr_keys(raw["model_state_dict"])
    model = MultiHMRNet()
    if "backbone.pos_embed" in remapped:
        pos = remapped["backbone.pos_embed"]
        if pos.shape != model.backbone.pos_embed.shape:
            model.backbone.pos_embed = nn.Parameter(torch.zeros_like(pos))
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    ignored = {
        k
        for k in unexpected
        if k.startswith(("mlp_fov", "mlp_j2d", "mlp_offset_up", "mlp_princpt"))
    }
    real_unexp = set(unexpected) - ignored
    if missing or real_unexp:
        raise RuntimeError(
            f"MultiHMR key mismatch: missing={missing[:5]}, "
            f"unexpected={sorted(real_unexp)[:5]}"
        )
    return model.to(device).eval()


def _preprocess_multihmr_input(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8] | None,
    device: torch.device,
) -> tuple[torch.Tensor, npt.NDArray[np.float32] | None, torch.Tensor]:
    """Pad to square (+20% border), resize to 896x896, normalize."""
    h, w = rgb.shape[:2]
    pad_h = round(1.2 * h)
    pad_w = round(1.2 * w)
    side = max(pad_h, pad_w)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    off_y, off_x = (side - h) // 2, (side - w) // 2
    canvas[off_y : off_y + h, off_x : off_x + w] = rgb
    t_img = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float()
    t_img = F.interpolate(
        t_img, size=(896, 896), mode="bilinear", align_corners=False
    )
    t_img = t_img / 255.0
    mean = torch.tensor(_IMG_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMG_STD).view(1, 3, 1, 1)
    norm_img = ((t_img - mean) / std).to(device)
    mask_896: npt.NDArray[np.float32] | None = None
    if mask is not None:
        m_canvas = np.zeros((side, side), dtype=np.float32)
        m_canvas[off_y : off_y + h, off_x : off_x + w] = (
            mask.astype(np.float32) / 255.0
        )
        m_t = F.interpolate(
            torch.from_numpy(m_canvas)[None, None],
            size=(896, 896),
            mode="bilinear",
            align_corners=False,
        )
        mask_896 = m_t[0, 0].numpy().astype(np.float32)
    k_mat = torch.eye(3, device=device, dtype=torch.float32)
    focal = 896.0 / (2.0 * math.tan(math.radians(60.0) / 2.0))
    k_mat[0, 0] = k_mat[1, 1] = focal
    k_mat[0, 2] = k_mat[1, 2] = 448.0
    return norm_img, mask_896, k_mat.unsqueeze(0)


@dataclass(frozen=True)
class SmplxPoseEstimate:
    """Estimated SMPL-X pose parameters plus detection fallback flag."""

    params: SmplxPoseParams
    is_fallback: bool


def estimate_smplx_pose(
    model: MultiHMRNet,
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8] | None,
    device: torch.device,
) -> SmplxPoseEstimate:
    """Estimate single-person SMPL-X pose from ``rgb`` and BiRefNet ``mask``."""
    img_t, mask_896, k_mat = _preprocess_multihmr_input(rgb, mask, device)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        raw = model.predict(img_t, k_mat, mask_896=mask_896)
    if raw is None:
        return SmplxPoseEstimate(
            params=SmplxPoseParams.neutral(device), is_fallback=True
        )
    root_aa = rotmat_to_axis_angle(raw["global_orient"].float()).reshape(1, 3)
    body_52 = rotmat_to_axis_angle(raw["body_pose"].float()).reshape(1, 52, 3)
    expr_100 = torch.zeros((1, 100), dtype=torch.float32, device=device)
    expr_100[:, :10] = raw["expression"].float()[:, :10]
    zeros3 = torch.zeros((1, 3), dtype=torch.float32, device=device)
    params = SmplxPoseParams(
        root_pose=root_aa,
        body_pose=body_52[:, 0:21],
        jaw_pose=body_52[:, 51],
        leye_pose=zeros3,
        reye_pose=zeros3,
        lhand_pose=body_52[:, 21:36],
        rhand_pose=body_52[:, 36:51],
        betas=raw["betas"].float()[:, :10],
        expr=expr_100,
        trans=zeros3,
    )
    return SmplxPoseEstimate(params=params, is_fallback=False)
