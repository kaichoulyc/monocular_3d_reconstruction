"""Export and verify BiRefNet, LaMa, and MoGe-2 ONNX models for Desktop."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from moge.model.v2 import MoGeModel
from moge.utils.geometry_torch import recover_focal_shift
from PIL import Image
from torch import nn
from transformers import AutoModelForImageSegmentation

from splat_studio.layered.bg_align import (
    MogeBgAlignInput,
    align_moge_background,
)
from splat_studio.layered.foreground import (
    MOGE_MODEL_ID,
    ForegroundGeometryModel,
)
from splat_studio.layered.inpaint import (
    LAMA_CHECKPOINT,
    MAX_INPAINT_DIM,
    BackgroundInpainter,
    compute_tilt_border_pad,
    pad_for_outpaint,
    pad_to_multiple,
    unpad_image,
)
from splat_studio.layered.matting import (
    MaskSettings,
    SubjectMattingModel,
    compute_coverage,
    dilate_inpaint_mask,
    is_no_subject,
    postprocess_mask,
)
from splat_studio.layered.pipeline import LayeredRunner, ReconstructRequest
from splat_studio.model import device_for, read_image

ONNX_OPSET = 17
BIREFNET_SIZE = SubjectMattingModel.INPUT_SIZE
MOGE_DEFAULT_TOKENS = 3600
DEFAULT_HF_REPO = "Kaichoulyc/splat-studio-onnx"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class ModelArtifact:
    """Metadata for an exported ONNX model file."""

    id: str
    filename: str
    bytes: int
    sha256: str
    inputs: list[str]
    outputs: list[str]


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity metrics comparing ONNX outputs vs. PyTorch oracle."""

    birefnet_iou: float
    lama_fullres_ep: str
    lama_psnr: float
    moge_depth_rel_err: float
    moge_normal_cos: float


@dataclass(frozen=True)
class _FfcSpec:
    """Channel and stride geometry for an FFC layer."""

    in_ch: int
    out_ch: int
    kernel: int
    ratio_gin: float
    ratio_gout: float
    stride: int = 1
    padding: int = 0


@dataclass(frozen=True)
class _SampleScene:
    """Loaded sample photo and derived camera parameters."""

    rgb: npt.NDArray[np.uint8]
    focal_px: float
    fov_x_deg: float
    path: Path


@dataclass(frozen=True)
class _FixtureBundle:
    """Golden arrays generated from sample scene for Rust parity tests."""

    mask_u8: npt.NDArray[np.uint8]
    hole_mask: npt.NDArray[np.uint8]
    inpainted_rgb: npt.NDArray[np.uint8]
    bg_pts_inner: npt.NDArray[np.float32]
    fg_pts: npt.NDArray[np.float32]
    fg_nrm: npt.NDArray[np.float32]
    aligned_pts: npt.NDArray[np.float32]
    aligned_nrm: npt.NDArray[np.float32]
    pad: int
    # Reconstruction metadata holds heterogeneous scalar and nested timings.
    splat_meta: dict[str, Any]


def compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest for ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _require_metric(name: str, value: float, low: float, high: float) -> None:
    """Raise ``ValueError`` when ``value`` is non-finite or outside bounds."""
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"{name} {value:.4f} outside [{low}, {high}]")


def assert_parity_thresholds(report: ParityReport) -> None:
    """Raise ``ValueError`` if any Phase 0 parity metric fails thresholds."""
    _require_metric("birefnet_iou", report.birefnet_iou, 0.98, 1.0 + 1e-4)
    if report.lama_fullres_ep not in {"DirectML", "CPU"}:
        raise ValueError(f"Unsupported LaMa EP: {report.lama_fullres_ep}")
    _require_metric("lama_psnr", report.lama_psnr, 25.0, float("inf"))
    _require_metric("moge_depth_rel_err", report.moge_depth_rel_err, 0.0, 0.02)
    _require_metric("moge_normal_cos", report.moge_normal_cos, 0.98, 1.0 + 1e-4)


def write_manifest(
    artifacts: list[ModelArtifact],
    dest: Path,
    hf_repo: str = DEFAULT_HF_REPO,
) -> None:
    """Write ``manifest.json`` pointing to Hugging Face model resolve URLs."""
    repo = hf_repo.strip("/")
    models_payload: list[dict[str, object]] = []
    for art in artifacts:
        url = (
            f"https://huggingface.co/{repo}/resolve/main/"
            f"{art.filename}?download=true"
        )
        models_payload.append(
            {
                "id": art.id,
                "filename": art.filename,
                "bytes": art.bytes,
                "sha256": art.sha256,
                "url": url,
                "mirror_urls": [],
                "inputs": art.inputs,
                "outputs": art.outputs,
            }
        )
    payload = {"version": 1, "models": models_payload}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# Optional onnxruntime package is dynamically imported and lacks type stubs.
def _import_ort() -> Any:
    """Import ``onnxruntime`` lazily for developer export/parity commands."""
    try:
        return importlib.import_module("onnxruntime")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "onnxruntime-directml is required. Run via: "
            "uv run --no-sync --with onnx==1.18.0 --with onnxscript "
            "--with onnxruntime-directml python -m tools.export_desktop_onnx"
        ) from exc


def _artifact_from_file(
    model_id: str, out_path: Path, inputs: list[str], outputs: list[str]
) -> ModelArtifact:
    """Build ``ModelArtifact`` metadata from a written ONNX file."""
    return ModelArtifact(
        id=model_id,
        filename=out_path.name,
        bytes=out_path.stat().st_size,
        sha256=compute_sha256(out_path),
        inputs=inputs,
        outputs=outputs,
    )


class _GridSampleDeformConv2d(nn.Module):
    """ONNX/DirectML-safe modulated deformable conv via ``F.grid_sample``."""

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        raw_pad = getattr(orig, "padding", 0)
        self.stride = cast(tuple[int, int], orig.stride)
        self.padding = (
            cast(tuple[int, int], raw_pad)
            if isinstance(raw_pad, tuple)
            else (int(raw_pad), int(raw_pad))
        )
        self.offset_conv = cast(nn.Conv2d, orig.offset_conv)
        self.modulator_conv = cast(nn.Conv2d, orig.modulator_conv)
        self.regular_conv = cast(nn.Conv2d, orig.regular_conv)
        self.in_ch = int(self.regular_conv.in_channels)
        self.out_ch = int(self.regular_conv.out_channels)
        self.kh, self.kw = self.regular_conv.kernel_size

    def _sampling_grid(
        self, offset: torch.Tensor, in_hw: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        h, w = in_hw
        pad_h, pad_w = self.padding
        sh, sw = self.stride
        out_h = (h + 2 * pad_h - self.kh) // sh + 1
        out_w = (w + 2 * pad_w - self.kw) // sw + 1
        ky = torch.arange(self.kh, dtype=offset.dtype, device=offset.device)
        kx = torch.arange(self.kw, dtype=offset.dtype, device=offset.device)
        gy_k, gx_k = torch.meshgrid(ky, kx, indexing="ij")
        base_y = (
            torch.arange(out_h, dtype=offset.dtype, device=offset.device) * sh
            - pad_h
        ).view(1, 1, out_h, 1)
        base_x = (
            torch.arange(out_w, dtype=offset.dtype, device=offset.device) * sw
            - pad_w
        ).view(1, 1, 1, out_w)
        k_pts = self.kh * self.kw
        samp_y = base_y + gy_k.reshape(1, k_pts, 1, 1) + offset[:, 0::2]
        samp_x = base_x + gx_k.reshape(1, k_pts, 1, 1) + offset[:, 1::2]
        norm_x = 2.0 * samp_x / float(max(w - 1, 1)) - 1.0
        norm_y = 2.0 * samp_y / float(max(h - 1, 1)) - 1.0
        return norm_x, norm_y, out_h, out_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute modulated deformable convolution using ``grid_sample``."""
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        b, _c, h, w = x.shape
        norm_x, norm_y, out_h, out_w = self._sampling_grid(offset, (h, w))
        acc = torch.zeros(
            b, self.out_ch, out_h, out_w, dtype=x.dtype, device=x.device
        )
        w_full = self.regular_conv.weight.reshape(
            self.out_ch, self.in_ch, self.kh * self.kw
        )
        for row_idx in range(self.kh):
            s = row_idx * self.kw
            e = s + self.kw
            grid_row = torch.stack(
                [norm_x[:, s:e], norm_y[:, s:e]], dim=-1
            ).reshape(b, self.kw * out_h, out_w, 2)
            samp = F.grid_sample(
                x,
                grid_row,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(b, self.in_ch, self.kw, out_h, out_w)
            cols = (samp * modulator[:, s:e].unsqueeze(1)).reshape(
                b, self.in_ch * self.kw, out_h * out_w
            )
            w_row = w_full[:, :, s:e].reshape(self.out_ch, self.in_ch * self.kw)
            acc = acc + torch.matmul(w_row, cols).reshape(
                b, self.out_ch, out_h, out_w
            )
        if self.regular_conv.bias is not None:
            acc = acc + self.regular_conv.bias.view(1, self.out_ch, 1, 1)
        return acc


def _patch_deform_convs(module: nn.Module) -> int:
    """Replace all ``DeformableConv2d`` children with ``GridSample`` ops."""
    count = 0
    for name, child in list(module.named_children()):
        if type(child).__name__ == "DeformableConv2d":
            setattr(module, name, _GridSampleDeformConv2d(child))
            count += 1
        else:
            count += _patch_deform_convs(child)
    return count


class _BiRefNetLogitsWrapper(nn.Module):
    """Wrap BiRefNet to return the final logit map tensor."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Run BiRefNet and return the full-resolution logit tensor."""
        out = self.model(image)
        return cast(
            torch.Tensor, out[-1] if isinstance(out, (list, tuple)) else out
        )


def export_birefnet(out_path: Path) -> ModelArtifact:
    """Export ``ZhengPeng7/BiRefNet`` to DirectML-compatible FP32 ONNX.

    Args:
        out_path: Destination ``.onnx`` path.

    Returns:
        Metadata describing ``birefnet.onnx``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = AutoModelForImageSegmentation.from_pretrained(
        SubjectMattingModel.MODEL_ID, trust_remote_code=True
    )
    model = cast(nn.Module, raw).eval().cpu()
    model.requires_grad_(False)
    _patch_deform_convs(model)
    wrapper = _BiRefNetLogitsWrapper(model).eval()
    dummy = torch.zeros(1, 3, BIREFNET_SIZE, BIREFNET_SIZE, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return _artifact_from_file("birefnet", out_path, ["input"], ["output"])


def _dft_1d_tables(
    length: torch.Tensor,
    freq_bins: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ortho-normalized 1D DFT cosine and sine matrices."""
    n_idx = torch.arange(
        cast(int, length), dtype=dtype, device=device
    ).unsqueeze(1)
    k_idx = torch.arange(
        cast(int, freq_bins), dtype=dtype, device=device
    ).unsqueeze(0)
    theta = (-2.0 * math.pi) * (n_idx * k_idx) / length.to(dtype)
    scale = torch.rsqrt(length.to(dtype))
    return torch.cos(theta) * scale, torch.sin(theta) * scale


def _build_dft_tables(
    height: torch.Tensor,
    width: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Precompute dynamic 2D RFFT/IRFFT trigonometric matrices once."""
    wf = torch.div(width, 2, rounding_mode="floor") + 1
    cos_w, sin_w = _dft_1d_tables(width, wf, dtype, device)
    cos_h, sin_h = _dft_1d_tables(height, height, dtype, device)
    kw_1d = torch.arange(cast(int, wf), dtype=torch.int64, device=device)
    is_single = (kw_1d == 0) | ((kw_1d * 2) == width)
    mult_w = torch.where(
        is_single,
        torch.ones_like(kw_1d, dtype=dtype),
        torch.full_like(kw_1d, 2.0, dtype=dtype),
    ).view(1, 1, 1, -1)
    return cos_w, sin_w, cos_h, sin_h, mult_w


class _OnnxFourierUnit(nn.Module):
    """Pure ONNX-exportable replacement for LaMa ``FourierUnit``."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(
            in_channels * 2, out_channels * 2, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, dft_tables: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply ortho 2D RFFT, 1x1 conv+BN+ReLU, and ortho 2D IRFFT."""
        cos_w, sin_w, cos_h, sin_h, mult_w = dft_tables
        b, c, h, _w = x.shape
        xw_re = torch.matmul(x, cos_w)
        xw_im = torch.matmul(x, sin_w)
        re = torch.matmul(cos_h, xw_re) - torch.matmul(sin_h, xw_im)
        im = torch.matmul(cos_h, xw_im) + torch.matmul(sin_h, xw_re)
        wf = re.shape[-1]
        ffted = torch.stack([re, im], dim=2).reshape(b, c * 2, h, wf)
        ffted = self.relu(self.bn(self.conv_layer(ffted)))
        ffted_c = ffted.reshape(b, c, 2, h, wf)
        y_re, y_im = ffted_c[:, :, 0], ffted_c[:, :, 1]
        yh_re = torch.matmul(cos_h, y_re) + torch.matmul(sin_h, y_im)
        yh_im = torch.matmul(cos_h, y_im) - torch.matmul(sin_h, y_re)
        return torch.matmul(yh_re * mult_w, cos_w.T) + torch.matmul(
            yh_im * mult_w, sin_w.T
        )


class _SpectralTransform(nn.Module):
    """LaMa ``SpectralTransform`` block wrapping ``_OnnxFourierUnit``."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        half = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=1, bias=False),
            nn.BatchNorm2d(half),
            nn.ReLU(inplace=True),
        )
        self.fu = _OnnxFourierUnit(half, half)
        self.conv2 = nn.Conv2d(half, out_channels, kernel_size=1, bias=False)

    def forward(
        self, x: torch.Tensor, dft_tables: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Apply spectral residual transform using precomputed DFT tables."""
        x1 = self.conv1(x)
        return cast(torch.Tensor, self.conv2(x1 + self.fu(x1, dft_tables)))


def _make_reflect_conv(in_c: int, out_c: int, spec: _FfcSpec) -> nn.Module:
    """Build reflection-padded Conv2d when both channels are positive."""
    if in_c <= 0 or out_c <= 0:
        return nn.Identity()
    return nn.Conv2d(
        in_c,
        out_c,
        spec.kernel,
        stride=spec.stride,
        padding=spec.padding,
        padding_mode="reflect",
        bias=False,
    )


class _FfcLayer(nn.Module):
    """Fast Fourier Convolution layer."""

    def __init__(self, spec: _FfcSpec) -> None:
        super().__init__()
        in_cg = round(spec.in_ch * spec.ratio_gin)
        in_cl = spec.in_ch - in_cg
        out_cg = round(spec.out_ch * spec.ratio_gout)
        out_cl = spec.out_ch - out_cg
        self.convl2l = _make_reflect_conv(in_cl, out_cl, spec)
        self.convl2g = _make_reflect_conv(in_cl, out_cg, spec)
        self.convg2l = _make_reflect_conv(in_cg, out_cl, spec)
        self.convg2g: nn.Module = (
            _SpectralTransform(in_cg, out_cg)
            if in_cg > 0 and out_cg > 0
            else nn.Identity()
        )
        self.has_in_g = in_cg > 0
        self.has_out_g = out_cg > 0

    def forward(
        self,
        x_l: torch.Tensor,
        x_g: torch.Tensor | None = None,
        dft_tables: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute local and global branches of the FFC layer."""
        out_l = self.convl2l(x_l)
        if self.has_in_g and x_g is not None:
            out_l = out_l + self.convg2l(x_g)
        if not self.has_out_g:
            return out_l, None
        out_g = self.convl2g(x_l)
        if self.has_in_g and x_g is not None and dft_tables is not None:
            out_g = out_g + self.convg2g(x_g, dft_tables)
        return out_l, out_g


class _FfcBnAct(nn.Module):
    """FFC layer followed by BatchNorm2d and ReLU on active branches."""

    def __init__(self, spec: _FfcSpec) -> None:
        super().__init__()
        out_cg = round(spec.out_ch * spec.ratio_gout)
        out_cl = spec.out_ch - out_cg
        self.ffc = _FfcLayer(spec)
        self.bn_l = nn.BatchNorm2d(out_cl) if out_cl > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(out_cg) if out_cg > 0 else nn.Identity()
        self.act_l = nn.ReLU(inplace=True) if out_cl > 0 else nn.Identity()
        self.act_g = nn.ReLU(inplace=True) if out_cg > 0 else nn.Identity()
        self.has_out_g = out_cg > 0

    def forward(
        self,
        x_l: torch.Tensor,
        x_g: torch.Tensor | None = None,
        dft_tables: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply FFC, BatchNorm, and ReLU."""
        out_l, out_g = self.ffc(x_l, x_g, dft_tables)
        out_l = self.act_l(self.bn_l(out_l))
        if self.has_out_g and out_g is not None:
            out_g = self.act_g(self.bn_g(out_g))
        return out_l, out_g


class _FfcResnetBlock(nn.Module):
    """Residual block of two FFC-BN-ACT layers."""

    def __init__(self, dim: int = 512, ratio_g: float = 0.75) -> None:
        super().__init__()
        spec = _FfcSpec(dim, dim, 3, ratio_g, ratio_g, padding=1)
        self.conv1 = _FfcBnAct(spec)
        self.conv2 = _FfcBnAct(spec)

    def forward(
        self,
        x_l: torch.Tensor,
        x_g: torch.Tensor,
        dft_tables: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run residual forward pass across local and global feature maps."""
        x_l1, x_g1 = self.conv1(x_l, x_g, dft_tables)
        x_l2, x_g2 = self.conv2(x_l1, x_g1, dft_tables)
        assert x_g2 is not None
        return x_l + x_l2, x_g + x_g2


def _build_lama_layers() -> nn.ModuleList:
    """Construct the 36-layer big-lama generator module list."""
    layers: list[nn.Module] = [
        nn.ReflectionPad2d(3),
        _FfcBnAct(_FfcSpec(4, 64, 7, 0.0, 0.0)),
        _FfcBnAct(_FfcSpec(64, 128, 3, 0.0, 0.0, stride=2, padding=1)),
        _FfcBnAct(_FfcSpec(128, 256, 3, 0.0, 0.0, stride=2, padding=1)),
        _FfcBnAct(_FfcSpec(256, 512, 3, 0.0, 0.75, stride=2, padding=1)),
    ]
    layers.extend(_FfcResnetBlock(512, 0.75) for _ in range(18))
    layers.append(nn.Identity())
    for in_c, out_c in ((512, 256), (256, 128), (128, 64)):
        layers.extend(
            [
                nn.ConvTranspose2d(
                    in_c, out_c, 3, stride=2, padding=1, output_padding=1
                ),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
        )
    layers.extend(
        [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7, padding=0), nn.Sigmoid()]
    )
    return nn.ModuleList(layers)


class _OnnxLaMa(nn.Module):
    """Pure-PyTorch LaMa generator matching ``models/big-lama.pt`` weights."""

    def __init__(self) -> None:
        super().__init__()
        gen = nn.Module()
        gen.model = _build_lama_layers()
        self.generator = gen

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Inpaint ``mask`` region in ``image``."""
        x = torch.cat([image * (1.0 - mask), mask], dim=1)
        m = cast(nn.ModuleList, self.generator.model)
        x = m[0](x)
        for idx in (1, 2, 3):
            x, _ = m[idx](x)
        x_l, x_g = m[4](x)
        shape_t = torch._shape_as_tensor(x_g).to(x.device)
        dft_tables = _build_dft_tables(
            shape_t[2], shape_t[3], x_g.dtype, x_g.device
        )
        for idx in range(5, 23):
            x_l, x_g = m[idx](x_l, x_g, dft_tables)
        x = torch.cat([x_l, x_g], dim=1)
        for idx in range(24, 36):
            x = m[idx](x)
        return cast(torch.Tensor, mask * x + (1.0 - mask) * image)


def _load_onnx_lama(checkpoint_path: Path) -> _OnnxLaMa:
    """Load TorchScript ``big-lama.pt`` weights strictly into ``_OnnxLaMa``."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"LaMa checkpoint not found: {checkpoint_path}")
    jit_model = torch.jit.load(  # type: ignore[no-untyped-call]
        str(checkpoint_path), map_location="cpu"
    )
    state = {
        k.removeprefix("model."): v for k, v in jit_model.state_dict().items()
    }
    model = _OnnxLaMa().eval()
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model


def export_lama(
    out_path: Path, checkpoint_path: Path = LAMA_CHECKPOINT
) -> ModelArtifact:
    """Export ``big-lama.pt`` with dynamic multiple-of-8 ``H, W`` to ONNX.

    Args:
        out_path: Destination ``.onnx`` path.
        checkpoint_path: Path to ``models/big-lama.pt``.

    Returns:
        Metadata describing ``lama.onnx``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = _load_onnx_lama(checkpoint_path)
    img = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
    mask = torch.zeros(1, 1, 512, 512, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (img, mask),
            str(out_path),
            input_names=["image", "mask"],
            output_names=["inpainted"],
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "mask": {0: "batch", 2: "height", 3: "width"},
                "inpainted": {0: "batch", 2: "height", 3: "width"},
            },
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return _artifact_from_file(
        "lama", out_path, ["image", "mask"], ["inpainted"]
    )


class _MogeWrapper(nn.Module):
    """Tuple-returning wrapper around ``MoGeModel.forward`` for ONNX."""

    def __init__(self, model: MoGeModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, image: torch.Tensor, num_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(points, normal, mask, metric_scale)`` tensors."""
        out = self.model(image, num_tokens)
        return (
            out["points"],
            out["normal"],
            out["mask"],
            out["metric_scale"],
        )


def export_moge2(out_path: Path) -> ModelArtifact:
    """Export ``microsoft/moge-2-vitl-normal`` in ``onnx_compatible_mode``.

    Args:
        out_path: Destination ``.onnx`` path.

    Returns:
        Metadata describing ``moge2.onnx``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = MoGeModel.from_pretrained(MOGE_MODEL_ID).eval().cpu()
    model.requires_grad_(False)
    model.onnx_compatible_mode = True
    wrapper = _MogeWrapper(model).eval()
    img = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
    num_tokens = torch.tensor(MOGE_DEFAULT_TOKENS, dtype=torch.int64)
    outputs = ["points", "normal", "mask", "metric_scale"]
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (img, num_tokens),
            str(out_path),
            input_names=["image", "num_tokens"],
            output_names=outputs,
            dynamic_axes={
                "image": {0: "batch", 2: "height", 3: "width"},
                "points": {0: "batch", 1: "height", 2: "width"},
                "normal": {0: "batch", 1: "height", 2: "width"},
                "mask": {0: "batch", 1: "height", 2: "width"},
            },
            opset_version=ONNX_OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    return _artifact_from_file(
        "moge2", out_path, ["image", "num_tokens"], outputs
    )


# Returns an onnxruntime.InferenceSession (optional dep without stubs).
def _create_ort_session(onnx_path: Path, provider: str) -> Any:
    """Instantiate an ONNX Runtime InferenceSession on ``provider``."""
    ort = _import_ort()
    avail = set(ort.get_available_providers())
    if provider not in avail:
        raise RuntimeError(f"EP {provider} unavailable in {sorted(avail)}")
    return ort.InferenceSession(str(onnx_path), providers=[provider])


def _prepare_birefnet_np(
    rgb: npt.NDArray[np.uint8],
) -> npt.NDArray[np.float32]:
    """Resize and ImageNet-normalize RGB image for BiRefNet ONNX."""
    resized = cv2.resize(
        rgb, (BIREFNET_SIZE, BIREFNET_SIZE), interpolation=cv2.INTER_LINEAR
    )
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None])


def _check_birefnet_parity(
    onnx_path: Path,
    rgb: npt.NDArray[np.uint8],
    oracle_device: torch.device,
) -> tuple[float, npt.NDArray[np.uint8]]:
    """Run BiRefNet DirectML ONNX vs. PyTorch oracle and return (IoU, mask)."""
    oracle = SubjectMattingModel()
    ref_mask = oracle.predict(rgb, oracle_device)
    oracle.unload()

    sess = _create_ort_session(onnx_path, "DmlExecutionProvider")
    inp = _prepare_birefnet_np(rgb)
    logits = np.asarray(
        sess.run(["output"], {"input": inp})[0], dtype=np.float32
    )
    del sess

    prob = 1.0 / (1.0 + np.exp(-logits[0, 0]))
    height, width = rgb.shape[:2]
    prob_r = cv2.resize(
        prob, (width, height), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)
    pred = np.clip(prob_r * 255.0, 0.0, 255.0).round().astype(np.uint8)
    inter = int(np.count_nonzero((pred > 127) & (ref_mask > 127)))
    union = int(np.count_nonzero((pred > 127) | (ref_mask > 127)))
    return float(inter / max(union, 1)), pred


def _compute_psnr(
    a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]
) -> float:
    """Return PSNR in dB for ``[0, 1]`` float images."""
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


# Accepts onnxruntime.InferenceSession (optional dep without stubs).
def _probe_lama_fullres(sess: Any) -> float:
    """Smoke-check LaMa at full 1536x1536 resolution and return PSNR vs JIT."""
    jit_m = torch.jit.load(  # type: ignore[no-untyped-call]
        str(LAMA_CHECKPOINT), map_location="cpu"
    ).eval()
    rng = np.random.default_rng(7)
    img = rng.random((1, 3, MAX_INPAINT_DIM, MAX_INPAINT_DIM), dtype=np.float32)
    msk = np.zeros((1, 1, MAX_INPAINT_DIM, MAX_INPAINT_DIM), dtype=np.float32)
    msk[:, :, 512:1024, 512:1024] = 1.0
    out = np.asarray(
        sess.run(["inpainted"], {"image": img, "mask": msk})[0],
        dtype=np.float32,
    )
    with torch.no_grad():
        ref = jit_m(torch.from_numpy(img), torch.from_numpy(msk)).numpy()
    return _compute_psnr(out, np.asarray(ref, dtype=np.float32))


# Accepts onnxruntime.InferenceSession (optional dep without stubs).
def _run_lama_onnx_inpaint(
    sess: Any,
    work_rgb: npt.NDArray[np.uint8],
    work_mask: npt.NDArray[np.uint8],
) -> npt.NDArray[np.uint8]:
    """Run ONNX LaMa with multiple-of-8 padding matching ``inpaint.py``."""
    pad_rgb, orig_hw = pad_to_multiple(work_rgb, multiple=8)
    pad_msk, _ = pad_to_multiple(work_mask, multiple=8)
    img_t = np.ascontiguousarray(
        np.transpose(pad_rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
    )
    msk_t = np.ascontiguousarray(
        (pad_msk > 0).astype(np.float32)[None, None, :, :]
    )
    pred = np.asarray(
        sess.run(["inpainted"], {"image": img_t, "mask": msk_t})[0],
        dtype=np.float32,
    )
    hwc = np.transpose(pred[0], (1, 2, 0))
    unpadded = unpad_image(hwc, orig_hw)
    out_u8 = np.clip(unpadded * 255.0, 0.0, 255.0).round().astype(np.uint8)
    result = work_rgb.copy()
    mask_bool = work_mask > 0
    result[mask_bool] = out_u8[mask_bool]
    return result


def _ort_ep_errors() -> tuple[type[BaseException], ...]:
    """Return tuple of ONNX Runtime exception classes for EP fallback."""
    errors: list[type[BaseException]] = [RuntimeError, OSError]
    try:
        capi = importlib.import_module(
            "onnxruntime.capi.onnxruntime_pybind11_state"
        )
    except ModuleNotFoundError:
        return tuple(errors)
    for name in (
        "EPFail",
        "EngineError",
        "Fail",
        "InvalidGraph",
        "NotImplemented",
        "RuntimeException",
    ):
        err_cls = getattr(capi, name, None)
        if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
            errors.append(err_cls)
    return tuple(errors)


def _check_lama_parity(
    onnx_path: Path,
    work_rgb: npt.NDArray[np.uint8],
    work_mask: npt.NDArray[np.uint8],
    oracle_device: torch.device,
) -> tuple[str, float, npt.NDArray[np.uint8]]:
    """Test LaMa on DirectML (fallback CPU EP at 1536px) and compute PSNR."""
    oracle = BackgroundInpainter()
    ref_rgb = oracle.inpaint(work_rgb, work_mask, oracle_device)
    oracle.unload()

    ep_label = "DirectML"
    try:
        sess = _create_ort_session(onnx_path, "DmlExecutionProvider")
        fullres_psnr = _probe_lama_fullres(sess)
        if fullres_psnr < 25.0:
            raise RuntimeError(f"Low DirectML 1536px PSNR: {fullres_psnr:.2f}")
    except _ort_ep_errors():
        ep_label = "CPU"
        sess = _create_ort_session(onnx_path, "CPUExecutionProvider")

    onnx_rgb = _run_lama_onnx_inpaint(sess, work_rgb, work_mask)
    del sess
    psnr = _compute_psnr(
        onnx_rgb.astype(np.float32) / 255.0,
        ref_rgb.astype(np.float32) / 255.0,
    )
    return ep_label, psnr, ref_rgb


def _depth_to_point_map_np(
    depth: npt.NDArray[np.float32], fov_x_deg: float
) -> npt.NDArray[np.float32]:
    """Reconstruct pinhole 3D points from ``depth`` matching ``utils3d``."""
    height, width = depth.shape[:2]
    aspect = width / float(height)
    focal = (
        aspect
        / math.sqrt(1.0 + aspect * aspect)
        / math.tan(math.radians(fov_x_deg) / 2.0)
    )
    fx = focal * 0.5 * math.sqrt(1.0 + aspect * aspect) / aspect
    fy = focal * 0.5 * math.sqrt(1.0 + aspect * aspect)
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    gx, gy = np.meshgrid(u, v)
    return np.stack(
        [((gx - 0.5) / fx) * depth, ((gy - 0.5) / fy) * depth, depth], axis=-1
    ).astype(np.float32)


def _postprocess_moge_raw(
    raw_outputs: list[npt.NDArray[np.float32]], fov_x_deg: float
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Apply MoGe-2 ``.infer()`` shift recovery and projection in FP32."""
    raw_pts, raw_nrm, raw_msk, m_scale = raw_outputs
    points_t = torch.from_numpy(np.asarray(raw_pts, dtype=np.float32))
    mask_t = torch.from_numpy(np.asarray(raw_msk, dtype=np.float32)) > 0.5
    height, width = points_t.shape[1], points_t.shape[2]
    aspect = width / float(height)
    focal = (
        aspect
        / math.sqrt(1.0 + aspect * aspect)
        / math.tan(math.radians(fov_x_deg) / 2.0)
    )
    focal_t = torch.tensor([focal], dtype=torch.float32)
    _, shift = recover_focal_shift(points_t, mask_t, focal=focal_t)
    depth = (points_t[0, ..., 2] + shift[0]).numpy().astype(np.float32)
    pts = _depth_to_point_map_np(depth, fov_x_deg) * float(m_scale[0])
    nrm = np.asarray(raw_nrm[0], dtype=np.float32)
    return pts, nrm


# Accepts onnxruntime.InferenceSession (optional dep without stubs).
def _predict_moge_onnx(
    sess: Any, rgb: npt.NDArray[np.uint8], fov_x_deg: float
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Run MoGe-2 ONNX session and post-process raw tensors."""
    img_t = np.ascontiguousarray(
        np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
    )
    ntok = np.array(MOGE_DEFAULT_TOKENS, dtype=np.int64)
    raw = sess.run(
        ["points", "normal", "mask", "metric_scale"],
        {"image": img_t, "num_tokens": ntok},
    )
    return _postprocess_moge_raw(raw, fov_x_deg)


def _check_moge_parity(
    onnx_path: Path,
    sample: _SampleScene,
    oracle_device: torch.device,
) -> tuple[float, float, npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Compare DirectML MoGe-2 ONNX against PyTorch oracle."""
    fg_oracle = ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)
    ref_pts, ref_nrm = fg_oracle.predict(
        sample.rgb, sample.focal_px, oracle_device
    )
    fg_oracle.unload()

    sess = _create_ort_session(onnx_path, "DmlExecutionProvider")
    onnx_pts, onnx_nrm = _predict_moge_onnx(sess, sample.rgb, sample.fov_x_deg)
    del sess

    rel_err = float(
        np.median(
            np.abs(onnx_pts[..., 2] - ref_pts[..., 2])
            / np.maximum(np.abs(ref_pts[..., 2]), 1e-4)
        )
    )
    normal_cos = float(np.mean(np.sum(onnx_nrm * ref_nrm, axis=-1)))
    return rel_err, normal_cos, ref_pts, ref_nrm


def _emit_golden_fixtures(
    fixtures_dir: Path, sample: _SampleScene, bundle: _FixtureBundle
) -> None:
    """Write binary golden fixtures and ``example_splat_meta.json``."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    bundle.mask_u8.astype(np.uint8).tofile(fixtures_dir / "example_mask.bin")
    bundle.hole_mask.astype(np.uint8).tofile(
        fixtures_dir / "example_hole_mask.bin"
    )
    bundle.inpainted_rgb.astype(np.uint8).tofile(
        fixtures_dir / "example_inpainted_rgb.bin"
    )
    bundle.bg_pts_inner.astype("<f4").tofile(
        fixtures_dir / "example_bg_pts.bin"
    )
    bundle.fg_pts.astype("<f4").tofile(fixtures_dir / "example_fg_pts.bin")
    bundle.fg_nrm.astype("<f4").tofile(fixtures_dir / "example_fg_nrm.bin")
    bundle.aligned_pts.astype("<f4").tofile(
        fixtures_dir / "example_aligned_pts.bin"
    )
    bundle.aligned_nrm.astype("<f4").tofile(
        fixtures_dir / "example_aligned_nrm.bin"
    )
    height, width = sample.rgb.shape[:2]
    meta = {
        "sample": sample.path.name,
        "width": width,
        "height": height,
        "focal_px": sample.focal_px,
        "fov_x_deg": sample.fov_x_deg,
        "pad": bundle.pad,
        "ext_width": width + 2 * bundle.pad,
        "ext_height": height + 2 * bundle.pad,
        "coverage": compute_coverage(bundle.mask_u8),
        "no_subject_detected": is_no_subject(bundle.mask_u8),
        **bundle.splat_meta,
    }
    (fixtures_dir / "example_splat_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


# Returns LayeredRunner.reconstruct metadata dict with mixed field types.
def _compute_layered_meta(
    sample_path: Path,
    mask_u8: npt.NDArray[np.uint8],
    oracle_device: torch.device,
) -> dict[str, Any]:
    """Run ``LayeredRunner.reconstruct`` in temp dir for golden meta."""
    runner = LayeredRunner(
        foreground=ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        mask_path = tmp / "mask.png"
        out_splat = tmp / "example.splat"
        Image.fromarray(mask_u8, mode="L").save(mask_path)
        req = ReconstructRequest(
            source=sample_path,
            mask_path=mask_path,
            splat_out=out_splat,
            settings=MaskSettings(),
            device=oracle_device,
            limit=1_000_000,
            publish=lambda _phase, _pct: None,
            step=lambda _stage: None,
        )
        meta = runner.reconstruct(req)
        meta["splat_sha256"] = compute_sha256(out_splat)
        return meta


@dataclass(frozen=True)
class _ParityIntermediate:
    """Intermediate arrays collected during parity verification."""

    mask_u8: npt.NDArray[np.uint8]
    hole_mask: npt.NDArray[np.uint8]
    inpainted_rgb: npt.NDArray[np.uint8]
    fg_pts: npt.NDArray[np.float32]
    fg_nrm: npt.NDArray[np.float32]
    pad: int


def _load_sample_scene(sample_path: Path) -> _SampleScene:
    """Load sample photo and compute horizontal field of view."""
    rgb, focal_px = read_image(sample_path)
    width = rgb.shape[1]
    fov_x = 2.0 * math.degrees(math.atan(width / (2.0 * max(focal_px, 1e-3))))
    return _SampleScene(rgb, focal_px, fov_x, sample_path)


def _generate_and_write_fixtures(
    fixtures_dir: Path,
    sample: _SampleScene,
    oracle_dev: torch.device,
    inter: _ParityIntermediate,
) -> None:
    """Compute golden bg_align arrays and write fixture files."""
    height, width = sample.rgb.shape[:2]
    pad = inter.pad
    bg_in = inter.inpainted_rgb[pad : pad + height, pad : pad + width]
    fg_oracle = ForegroundGeometryModel(MOGE_MODEL_ID, moge_version=2)
    bg_pts, _ = fg_oracle.predict(bg_in, sample.focal_px, oracle_dev)
    fg_oracle.unload()
    aligned_pts, aligned_nrm = align_moge_background(
        MogeBgAlignInput(
            bg_pts,
            inter.fg_pts,
            inter.fg_nrm,
            inter.hole_mask,
            sample.focal_px,
            pad,
        )
    )
    splat_meta = _compute_layered_meta(sample.path, inter.mask_u8, oracle_dev)
    bundle = _FixtureBundle(
        inter.mask_u8,
        inter.hole_mask,
        inter.inpainted_rgb,
        bg_pts,
        inter.fg_pts,
        inter.fg_nrm,
        aligned_pts,
        aligned_nrm,
        pad,
        splat_meta,
    )
    _emit_golden_fixtures(fixtures_dir, sample, bundle)


def verify_onnx_parity(
    models_dir: Path,
    sample_path: Path,
    fixtures_dir: Path | None = None,
) -> ParityReport:
    """Verify DirectML/CPU ONNX parity vs. PyTorch oracle on ``sample_path``.

    Args:
        models_dir: Dir with ``birefnet.onnx``, ``lama.onnx``, ``moge2.onnx``.
        sample_path: Path to reference image (``web/assets/example.webp``).
        fixtures_dir: Optional directory for golden binary/JSON fixtures.

    Returns:
        Measured ``ParityReport`` after asserting all quality thresholds.
    """
    sample = _load_sample_scene(sample_path)
    height, width = sample.rgb.shape[:2]
    oracle_dev = device_for()
    iou, mask_u8 = _check_birefnet_parity(
        models_dir / "birefnet.onnx", sample.rgb, oracle_dev
    )
    pad = compute_tilt_border_pad(width, height, sample.focal_px)
    alpha = postprocess_mask(mask_u8, MaskSettings())
    hole_mask = dilate_inpaint_mask(alpha)
    work_rgb, work_mask = pad_for_outpaint(sample.rgb, hole_mask, pad)
    lama_ep, lama_psnr, inpainted_rgb = _check_lama_parity(
        models_dir / "lama.onnx", work_rgb, work_mask, oracle_dev
    )
    depth_err, normal_cos, fg_pts, fg_nrm = _check_moge_parity(
        models_dir / "moge2.onnx", sample, oracle_dev
    )
    report = ParityReport(iou, lama_ep, lama_psnr, depth_err, normal_cos)
    assert_parity_thresholds(report)
    if fixtures_dir is not None:
        inter = _ParityIntermediate(
            mask_u8, hole_mask, inpainted_rgb, fg_pts, fg_nrm, pad
        )
        _generate_and_write_fixtures(fixtures_dir, sample, oracle_dev, inter)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ONNX export and parity verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models/onnx"))
    parser.add_argument(
        "--sample", type=Path, default=Path("web/assets/example.webp")
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--emit-fixtures", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Export ONNX models, verify parity, and emit manifest template."""
    args = _parse_args(argv)
    out_dir: Path = args.out
    specs = (
        ("birefnet", out_dir / "birefnet.onnx", ["input"], ["output"]),
        ("lama", out_dir / "lama.onnx", ["image", "mask"], ["inpainted"]),
        (
            "moge2",
            out_dir / "moge2.onnx",
            ["image", "num_tokens"],
            ["points", "normal", "mask", "metric_scale"],
        ),
    )
    if args.skip_export:
        artifacts = [
            _artifact_from_file(mid, path, ins, outs)
            for mid, path, ins, outs in specs
        ]
    else:
        artifacts = [
            export_birefnet(out_dir / "birefnet.onnx"),
            export_lama(out_dir / "lama.onnx"),
            export_moge2(out_dir / "moge2.onnx"),
        ]
    for art in artifacts:
        print(
            f"ARTIFACT {art.id}: {art.filename} bytes={art.bytes} "
            f"sha256={art.sha256}",
            flush=True,
        )
    if args.manifest is not None:
        write_manifest(artifacts, args.manifest, hf_repo=args.hf_repo)
    if args.verify:
        report = verify_onnx_parity(out_dir, args.sample, args.emit_fixtures)
        print(f"PARITY {report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
