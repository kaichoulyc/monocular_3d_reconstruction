"""Pure-PyTorch Hunyuan3D-Paint-v2-0 multi-view RGB diffusion stage."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    UNet2DConditionModel,
)
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.attention_processor import Attention
from einops import rearrange
from safetensors.torch import load_file as load_safetensors
from torch import nn

# diffusers ships incomplete typing stubs; alias dynamic classes as Any.
_ANY_UNET_CLS: Any = UNet2DConditionModel
_ANY_VAE_CLS: Any = AutoencoderKL
_ANY_SCHED_CLS: Any = EulerAncestralDiscreteScheduler
_ANY_TF_BLOCK_CLS: Any = BasicTransformerBlock
_ANY_ATTN_CLS: Any = Attention

from splat_studio.layered.hunyuan3d_raster import (
    CanonicalPaintMesh,
    PaintCamera,
    default_paint_cameras,
    rasterize_mesh_buffers,
)


@dataclass(frozen=True)
class HunyuanPaintConfig:
    """Hyperparameters for Hunyuan3D-Paint-v2-0 multi-view diffusion."""

    resolution: int = 512
    num_inference_steps: int = 25
    guidance_scale: float = 2.0
    seed: int = 0
    border_ratio: float = 0.2


@dataclass(frozen=True)
class HunyuanPaintResult:
    """Synthesized canonical multi-view RGB images and matching cameras."""

    views_rgb: tuple[npt.NDArray[np.uint8], ...]
    cameras: tuple[PaintCamera, ...]
    normal_maps: tuple[npt.NDArray[np.uint8], ...]
    position_maps: tuple[npt.NDArray[np.uint8], ...]


@dataclass(frozen=True)
class HunyuanPaintPaths:
    """Local filesystem paths for Hunyuan3D-Paint-v2-0 checkpoints."""

    unet_config: Path
    unet_weights: Path
    vae_config: Path
    vae_weights: Path
    scheduler_config: Path


@dataclass(frozen=True)
class _RefMvCtx:
    """Bundled cross-attention state for multiview/reference mixing."""

    mode: str
    n_batch: int
    mva_scale: float
    ref_scale: Any  # float or broadcastable torch.Tensor from diffusers kwargs
    cond_dict: dict[str, torch.Tensor]


class _Basic2p5DBlock(nn.Module):
    """Wrap diffusers BasicTransformerBlock with ref & multiview attention."""

    def __init__(
        self,
        transformer: Any,  # BasicTransformerBlock (untyped diffusers module)
        layer_name: str,
        use_ma: bool,
        use_ra: bool,
    ) -> None:
        super().__init__()
        self.transformer: Any = transformer
        self.layer_name = layer_name
        self.use_ma = use_ma
        self.use_ra = use_ra
        if use_ma:
            self.attn_multiview = _clone_self_attn(transformer)
        if use_ra:
            self.attn_refview = _clone_self_attn(transformer)

    def _run_norm1(
        self, x: torch.Tensor, timestep: torch.Tensor | None
    ) -> torch.Tensor:
        if self.transformer.norm_type == "ada_norm":
            out: torch.Tensor = self.transformer.norm1(x, timestep)
            return out
        out_ln: torch.Tensor = self.transformer.norm1(x)
        return out_ln

    def _parse_mv_ctx(self, kw_raw: dict[str, Any] | None) -> _RefMvCtx:
        kw = dict(kw_raw or {})
        return _RefMvCtx(
            mode=str(kw.pop("mode", "")),
            n_batch=int(kw.pop("num_in_batch", 1)),
            mva_scale=float(kw.pop("mva_scale", 1.0)),
            ref_scale=kw.pop("ref_scale", 1.0),
            cond_dict=kw.pop("condition_embed_dict", {}),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        **kwargs: Any,  # diffusers BasicTransformerBlock optional kwargs
    ) -> torch.Tensor:
        ctx = self._parse_mv_ctx(kwargs.get("cross_attention_kwargs"))
        h = hidden_states
        norm_h = self._run_norm1(h, kwargs.get("timestep"))
        if self.transformer.pos_embed is not None:
            norm_h = self.transformer.pos_embed(norm_h)
        sa = self.transformer.attn1(
            norm_h, encoder_hidden_states=None, attention_mask=attention_mask
        )
        h = (sa + h).squeeze(1) if sa.ndim == 4 else sa + h
        h = self._apply_ref_mv(h, norm_h, ctx)
        if self.transformer.attn2 is not None:
            ca = self.transformer.attn2(
                self.transformer.norm2(h),
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )
            h = ca + h
        h = self.transformer.ff(self.transformer.norm3(h)) + h
        out: torch.Tensor = h.squeeze(1) if h.ndim == 4 else h
        return out

    def _apply_ref_mv(
        self, h: torch.Tensor, norm_h: torch.Tensor, ctx: _RefMvCtx
    ) -> torch.Tensor:
        if "w" in ctx.mode:
            ctx.cond_dict[self.layer_name] = rearrange(
                norm_h, "(b n) l c -> b (n l) c", n=ctx.n_batch
            )
        if "r" in ctx.mode and self.use_ra:
            ref = (
                ctx.cond_dict[self.layer_name]
                .unsqueeze(1)
                .repeat(1, ctx.n_batch, 1, 1)
            )
            ra = self.attn_refview(
                norm_h,
                encoder_hidden_states=rearrange(ref, "b n l c -> (b n) l c"),
            )
            scale = ctx.ref_scale
            if isinstance(scale, torch.Tensor):
                scale = scale.unsqueeze(1).repeat(1, ctx.n_batch).view(-1, 1, 1)
            h = scale * ra + h
        if ctx.n_batch > 1 and self.use_ma:
            mv_in = rearrange(norm_h, "(b n) l c -> b (n l) c", n=ctx.n_batch)
            ma = self.attn_multiview(mv_in, encoder_hidden_states=mv_in)
            h = (
                ctx.mva_scale
                * rearrange(ma, "b (n l) c -> (b n) l c", n=ctx.n_batch)
                + h
            )
        return h


def _clone_self_attn(block: Any) -> Any:
    return _ANY_ATTN_CLS(
        query_dim=block.dim,
        heads=block.num_attention_heads,
        dim_head=block.attention_head_dim,
        dropout=block.dropout,
        bias=block.attention_bias,
        cross_attention_dim=None,
        upcast_attention=block.attn1.upcast_attention,
        out_bias=True,
    )


def _wrap_unet_blocks(unet: Any, use_ma: bool, use_ra: bool) -> None:
    for di, blk in enumerate(unet.down_blocks):
        if getattr(blk, "has_cross_attention", False):
            _wrap_attn_list(blk.attentions, f"down_{di}", use_ma, use_ra)
    if unet.mid_block is not None and getattr(
        unet.mid_block, "has_cross_attention", False
    ):
        _wrap_attn_list(unet.mid_block.attentions, "mid", use_ma, use_ra)
    for ui, blk in enumerate(unet.up_blocks):
        if getattr(blk, "has_cross_attention", False):
            _wrap_attn_list(blk.attentions, f"up_{ui}", use_ma, use_ra)


def _wrap_attn_list(
    attentions: Any, prefix: str, use_ma: bool, use_ra: bool
) -> None:
    for ai, attn in enumerate(attentions):
        for ti, tf in enumerate(attn.transformer_blocks):
            if isinstance(tf, _ANY_TF_BLOCK_CLS):
                attn.transformer_blocks[ti] = _Basic2p5DBlock(
                    tf, f"{prefix}_{ai}_{ti}", use_ma, use_ra
                )


@dataclass(frozen=True)
class _PaintForwardInputs:
    """Bundled inputs for ``UNet2p5DConditionModel.forward``."""

    sample: torch.Tensor
    timestep: torch.Tensor
    prompt_embeds: torch.Tensor
    cond_latents: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    cam_info: tuple[torch.Tensor, torch.Tensor]
    ref_scale: torch.Tensor | None = None


class UNet2p5DConditionModel(nn.Module):
    """Dual-stream multi-view UNet matching ``hunyuan3d-paint-v2-0``."""

    def __init__(self, base_unet: Any) -> None:
        super().__init__()
        self.unet: Any = base_unet
        self.max_num_ref_image = 5
        self.max_num_gen_image = 44
        self.unet_dual: Any = copy.deepcopy(base_unet)
        _wrap_unet_blocks(self.unet_dual, use_ma=False, use_ra=False)
        _wrap_unet_blocks(self.unet, use_ma=True, use_ra=True)
        orig_in = self.unet.conv_in
        self.unet.conv_in = nn.Conv2d(
            12,
            orig_in.out_channels,
            kernel_size=orig_in.kernel_size,
            stride=orig_in.stride,
            padding=orig_in.padding,
            dilation=orig_in.dilation,
            groups=orig_in.groups,
            bias=orig_in.bias is not None,
        )
        self.unet.learned_text_clip_gen = nn.Parameter(torch.zeros(1, 77, 1024))
        self.unet.learned_text_clip_ref = nn.Parameter(torch.zeros(1, 77, 1024))
        self.unet.class_embedding = nn.Embedding(
            self.max_num_ref_image + self.max_num_gen_image, 1280
        )

    def _encode_ref_stream(
        self, ref_lat: torch.Tensor, cam_ref: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        bsz, n_ref = int(ref_lat.shape[0]), int(ref_lat.shape[1])
        cond_dict: dict[str, torch.Tensor] = {}
        ref_txt = self.unet.learned_text_clip_ref.unsqueeze(1).repeat(
            bsz, n_ref, 1, 1
        )
        self.unet_dual(
            rearrange(ref_lat, "b n c h w -> (b n) c h w"),
            0,
            encoder_hidden_states=rearrange(ref_txt, "b n l c -> (b n) l c"),
            class_labels=rearrange(cam_ref, "b n -> (b n)"),
            return_dict=False,
            cross_attention_kwargs={
                "mode": "w",
                "num_in_batch": n_ref,
                "condition_embed_dict": cond_dict,
            },
        )
        return cond_dict

    def forward(self, inp: _PaintForwardInputs) -> torch.Tensor:
        """Predict noise residual across ``N_gen`` views."""
        ref_lat, nrm_lat, pos_lat = inp.cond_latents
        cam_gen, cam_ref = inp.cam_info
        n_gen = int(inp.sample.shape[1])
        cond_dict = self._encode_ref_stream(ref_lat, cam_ref)
        gen_in = torch.cat([inp.sample, nrm_lat, pos_lat], dim=2)
        gen_in = rearrange(gen_in, "b n c h w -> (b n) c h w")
        gen_txt = inp.prompt_embeds.unsqueeze(1).repeat(1, n_gen, 1, 1)
        gen_lbl = rearrange(cam_gen + self.max_num_ref_image, "b n -> (b n)")
        scale_val = 1.0 if inp.ref_scale is None else inp.ref_scale
        out: torch.Tensor = self.unet(
            gen_in,
            inp.timestep,
            encoder_hidden_states=rearrange(gen_txt, "b n l c -> (b n) l c"),
            class_labels=gen_lbl,
            return_dict=False,
            cross_attention_kwargs={
                "mode": "r",
                "num_in_batch": n_gen,
                "condition_embed_dict": cond_dict,
                "mva_scale": 1.0,
                "ref_scale": scale_val,
            },
        )[0]
        return out


def _prepare_ref_image(
    rgb: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.uint8],
    resolution: int,
    border_ratio: float,
) -> npt.NDArray[np.uint8]:
    ys, xs = np.nonzero(mask >= 128)
    if ys.size == 0 or xs.size == 0:
        crop_rgb, crop_m = rgb, mask
    else:
        crop_rgb = rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        crop_m = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop_rgb.shape[:2]
    bw, bh = int(cw * border_ratio), int(ch * border_ratio)
    sq = max(cw + 2 * bw, ch + 2 * bh, 1)
    canvas = np.full((sq, sq, 3), 255, dtype=np.uint8)
    ox, oy = (sq - cw) // 2, (sq - ch) // 2
    alpha = (crop_m.astype(np.float32) / 255.0)[..., None]
    comp = crop_rgb.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    canvas[oy : oy + ch, ox : ox + cw] = np.clip(comp, 0.0, 255.0).astype(
        np.uint8
    )
    resized = cv2.resize(
        canvas, (resolution, resolution), interpolation=cv2.INTER_AREA
    )
    return np.asarray(resized, dtype=np.uint8)


def _encode_single_views(
    vae: Any,
    images_u8: list[npt.NDArray[np.uint8]],
    device: torch.device,
) -> torch.Tensor:
    latents: list[torch.Tensor] = []
    scale = float(vae.config.scaling_factor)
    with torch.no_grad():
        for img in images_u8:
            t = (
                torch.from_numpy(img)
                .to(device=device, dtype=torch.float16)
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 255.0
            )
            t = (t - 0.5) * 2.0
            lat = vae.encode(t).latent_dist.sample() * scale
            latents.append(lat)
    return torch.cat(latents, dim=0).unsqueeze(0)


def _decode_single_views(
    vae: Any, latents: torch.Tensor
) -> tuple[npt.NDArray[np.uint8], ...]:
    scale = float(vae.config.scaling_factor)
    out: list[npt.NDArray[np.uint8]] = []
    with torch.no_grad():
        for i in range(int(latents.shape[0])):
            dec = vae.decode(latents[i : i + 1] / scale, return_dict=False)[0]
            img = (dec[0].float().clamp(-1.0, 1.0) * 0.5 + 0.5).permute(1, 2, 0)
            out.append(
                (img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            )
    return tuple(out)


def _load_paint_unet(
    paths: HunyuanPaintPaths, device: torch.device
) -> UNet2p5DConditionModel:
    with paths.unet_config.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    base = _ANY_UNET_CLS.from_config(cfg)
    model = UNet2p5DConditionModel(base)
    sd = load_safetensors(str(paths.unet_weights), device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Paint UNet mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    return model.to(device=device, dtype=torch.float16).eval()


def _load_paint_vae(paths: HunyuanPaintPaths, device: torch.device) -> Any:
    with paths.vae_config.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    vae = _ANY_VAE_CLS.from_config(cfg)
    sd = load_safetensors(str(paths.vae_weights), device="cpu")
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Paint VAE mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    return vae.to(device=device, dtype=torch.float16).eval()


def _load_paint_scheduler(
    paths: HunyuanPaintPaths, steps: int, device: torch.device
) -> Any:
    with paths.scheduler_config.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    sched = _ANY_SCHED_CLS.from_config(cfg, timestep_spacing="trailing")
    sched.set_timesteps(steps, device=device)
    return sched


def _prepare_cfg_pair(
    cond_latents: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cams: tuple[PaintCamera, ...],
    p_emb: torch.Tensor,
    do_cfg: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
]:
    device = cond_latents[0].device
    ref_lat, nrm_lat, pos_lat = cond_latents
    cam_gen = torch.tensor([[c.camera_index for c in cams]], device=device)
    cam_ref = torch.tensor([[0]], device=device)
    if not do_cfg:
        return (ref_lat, nrm_lat, pos_lat), (cam_gen, cam_ref), p_emb, None
    return (
        (
            torch.cat([torch.zeros_like(ref_lat), ref_lat], dim=0),
            torch.cat([nrm_lat, nrm_lat], dim=0),
            torch.cat([pos_lat, pos_lat], dim=0),
        ),
        (torch.cat([cam_gen, cam_gen], dim=0), torch.cat([cam_ref, cam_ref])),
        torch.cat([torch.zeros_like(p_emb), p_emb], dim=0),
        torch.tensor([0.0, 1.0], device=device, dtype=torch.float16),
    )


def _run_denoise_loop(
    unet: UNet2p5DConditionModel,
    sched: Any,
    cond_latents: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cams: tuple[PaintCamera, ...],
    cfg: HunyuanPaintConfig,
) -> torch.Tensor:
    device = cond_latents[0].device
    sched.set_timesteps(cfg.num_inference_steps, device=device)
    n_gen = len(cams)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    ls = cfg.resolution // 8
    latents: torch.Tensor = torch.randn(
        (n_gen, 4, ls, ls), generator=gen, device=device, dtype=torch.float16
    ) * float(sched.init_noise_sigma)
    do_cfg = cfg.guidance_scale > 1.0
    p_emb = unet.unet.learned_text_clip_gen.to(torch.float16)
    c_lats, c_info, p_in, ref_scale = _prepare_cfg_pair(
        cond_latents, cams, p_emb, do_cfg
    )
    with torch.no_grad():
        for t in sched.timesteps:
            x_in = latents.unsqueeze(0)
            if do_cfg:
                x_in = torch.cat([x_in, x_in], dim=0)
            x_flat = sched.scale_model_input(
                rearrange(x_in, "b n c h w -> (b n) c h w"), t
            )
            x_in = rearrange(x_flat, "(b n) c h w -> b n c h w", n=n_gen)
            pred = unet(
                _PaintForwardInputs(x_in, t, p_in, c_lats, c_info, ref_scale)
            )
            if do_cfg:
                p_u, p_c = pred.chunk(2, dim=0)
                pred = p_u + cfg.guidance_scale * (p_c - p_u)
            latents = sched.step(
                pred, t, latents, generator=gen, return_dict=False
            )[0]
    return latents


def _clear_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _prep_paint_item(
    mesh_cano: CanonicalPaintMesh,
    ref_rgb_mask: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
    cfg: HunyuanPaintConfig,
) -> tuple[
    npt.NDArray[np.uint8],
    list[npt.NDArray[np.uint8]],
    list[npt.NDArray[np.uint8]],
]:
    cams = default_paint_cameras(cfg.resolution)
    bufs = [rasterize_mesh_buffers(mesh_cano, cam) for cam in cams]
    nrms = [b.normal_rgb for b in bufs]
    poss = [b.position_rgb for b in bufs]
    ref_img = _prepare_ref_image(
        ref_rgb_mask[0], ref_rgb_mask[1], cfg.resolution, cfg.border_ratio
    )
    return ref_img, nrms, poss


def _encode_paint_batch(
    paths: HunyuanPaintPaths,
    prepped: list[
        tuple[
            npt.NDArray[np.uint8],
            list[npt.NDArray[np.uint8]],
            list[npt.NDArray[np.uint8]],
        ]
    ],
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    vae = _load_paint_vae(paths, device)
    try:
        return [
            (
                _encode_single_views(vae, [ref_img], device),
                _encode_single_views(vae, nrms, device),
                _encode_single_views(vae, poss, device),
            )
            for ref_img, nrms, poss in prepped
        ]
    finally:
        del vae
        _clear_cuda(device)


def run_hunyuan3d_paint_batch(
    items: list[
        tuple[
            CanonicalPaintMesh,
            tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
        ]
    ],
    paths: HunyuanPaintPaths,
    device: torch.device,
    config: HunyuanPaintConfig | None = None,
) -> list[HunyuanPaintResult]:
    """Load Paint stages once and synthesize multi-view RGB for all items."""
    cfg = config or HunyuanPaintConfig()
    cams = default_paint_cameras(cfg.resolution)
    prepped = [_prep_paint_item(mesh, ref, cfg) for mesh, ref in items]
    cond_list = _encode_paint_batch(paths, prepped, device)
    unet = _load_paint_unet(paths, device)
    sched = _load_paint_scheduler(paths, cfg.num_inference_steps, device)
    try:
        lat_list = [
            _run_denoise_loop(unet, sched, cl, cams, cfg) for cl in cond_list
        ]
    finally:
        del unet, sched, cond_list
        _clear_cuda(device)
    vae_dec = _load_paint_vae(paths, device)
    try:
        views_list = [_decode_single_views(vae_dec, lat) for lat in lat_list]
    finally:
        del vae_dec, lat_list
        _clear_cuda(device)
    return [
        HunyuanPaintResult(
            views_rgb=views,
            cameras=cams,
            normal_maps=tuple(nrms),
            position_maps=tuple(poss),
        )
        for views, (_, nrms, poss) in zip(views_list, prepped, strict=True)
    ]


def run_hunyuan3d_paint(
    mesh_cano: CanonicalPaintMesh,
    ref_rgb_mask: tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]],
    paths: HunyuanPaintPaths,
    device: torch.device,
    config: HunyuanPaintConfig | None = None,
) -> HunyuanPaintResult:
    """Render 6 canonical normal/position maps and synthesize RGB views."""
    return run_hunyuan3d_paint_batch(
        [(mesh_cano, ref_rgb_mask)], paths, device, config
    )[0]
