"""Pure-PyTorch differentiable losses for 3D Gaussian Splatting."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_SSIM_WINDOW = 11
_SSIM_SIGMA = 1.5
_SSIM_C1 = 0.01**2
_SSIM_C2 = 0.03**2
_DEPTH_HUBER_BETA = 0.05
_MIN_LOG_SCALE = -15.0
_MAX_LOG_SCALE = 10.0


def _gaussian_1d_kernel(
    device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    half = _SSIM_WINDOW // 2
    coords = torch.arange(_SSIM_WINDOW, device=device, dtype=dtype) - half
    kernel = torch.exp(-(coords * coords) / (2.0 * _SSIM_SIGMA * _SSIM_SIGMA))
    return kernel / kernel.sum()


def _separable_blur(
    image: torch.Tensor, kernel_1d: torch.Tensor
) -> torch.Tensor:
    channels = image.shape[1]
    pad = _SSIM_WINDOW // 2
    k_horiz = kernel_1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    k_vert = kernel_1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    blurred = F.conv2d(image, k_horiz, padding=(0, pad), groups=channels)
    return F.conv2d(blurred, k_vert, padding=(pad, 0), groups=channels)


def _ssim_map(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.ndim != 4 or pred.shape != target.shape:
        raise ValueError(
            "pred and target must be 4D (B, C, H, W) tensors of equal shape."
        )
    pred_f = pred.to(torch.float32)
    target_f = target.to(torch.float32)
    kernel = _gaussian_1d_kernel(pred_f.device, pred_f.dtype)

    mu_p = _separable_blur(pred_f, kernel)
    mu_t = _separable_blur(target_f, kernel)
    mu_p_sq = mu_p * mu_p
    mu_t_sq = mu_t * mu_t
    mu_pt = mu_p * mu_t

    sigma_p_sq = _separable_blur(pred_f * pred_f, kernel) - mu_p_sq
    sigma_t_sq = _separable_blur(target_f * target_f, kernel) - mu_t_sq
    sigma_pt = _separable_blur(pred_f * target_f, kernel) - mu_pt

    numerator = (2.0 * mu_pt + _SSIM_C1) * (2.0 * sigma_pt + _SSIM_C2)
    denominator = (mu_p_sq + mu_t_sq + _SSIM_C1) * (
        sigma_p_sq + sigma_t_sq + _SSIM_C2
    )
    return numerator / denominator


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute pure-PyTorch ``1 - SSIM`` loss with an 11x11 Gaussian window.

    Args:
        pred: Predicted RGB tensor of shape ``(B, 3, H, W)`` in ``[0, 1]``.
        target: Target RGB tensor of shape ``(B, 3, H, W)`` in ``[0, 1]``.

    Returns:
        Scalar mean ``1 - SSIM`` loss tensor.

    Raises:
        ValueError: If inputs are not 4D tensors of matching shape.
    """
    return (-_ssim_map(pred, target) + 1.0).mean()


def _expand_spatial_mask(
    mask: torch.Tensor,
    target_shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    weight = mask.to(device=device, dtype=dtype)
    if weight.ndim == 2:
        weight = weight.unsqueeze(0).unsqueeze(0)
    elif weight.ndim == 3:
        weight = weight.unsqueeze(1)
    if weight.ndim != 4:
        raise ValueError("mask must be 2D, 3D, or 4D.")
    return weight.expand(target_shape)


def photometric_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_ssim: float = 0.2,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute combined L1 + SSIM photometric loss with optional spatial mask.

    Args:
        pred: Predicted image tensor ``(B, 3, H, W)`` in ``[0, 1]``.
        target: Target image tensor ``(B, 3, H, W)`` in ``[0, 1]``.
        lambda_ssim: Blend weight in ``[0, 1]`` for the SSIM loss term.
        mask: Optional spatial weight tensor broadcastable to ``(B, 3, H, W)``.

    Returns:
        Scalar weighted photometric loss tensor.

    Raises:
        ValueError: If ``lambda_ssim`` is outside ``[0, 1]`` or tensor shapes
            are incompatible.
    """
    if not 0.0 <= lambda_ssim <= 1.0:
        raise ValueError("lambda_ssim must be in [0, 1].")
    ssim_term = -_ssim_map(pred, target) + 1.0
    l1_map = torch.abs(pred.to(torch.float32) - target.to(torch.float32))
    if mask is None:
        return (
            l1_map.mean() * (1.0 - lambda_ssim) + ssim_term.mean() * lambda_ssim
        )

    weight = _expand_spatial_mask(
        mask, l1_map.shape, l1_map.device, l1_map.dtype
    )
    denom = weight.sum()
    valid = (denom > 1e-8).to(l1_map.dtype)
    safe_denom = denom.clamp_min(1e-8)
    l1_val = ((l1_map * weight).sum() / safe_denom) * valid
    ssim_val = ((ssim_term * weight).sum() / safe_denom) * valid
    return l1_val * (1.0 - lambda_ssim) + ssim_val * lambda_ssim


def depth_anchor_loss(
    rendered_depth: torch.Tensor,
    target_depth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked Huber metric depth anchor loss (``beta=0.05``).

    Args:
        rendered_depth: Rendered expected depth tensor.
        target_depth: Reference metric depth tensor matching ``rendered_depth``.
        valid_mask: Boolean mask selecting supervised pixels.

    Returns:
        Scalar Huber depth loss (or zero if no valid finite positive pixels).

    Raises:
        ValueError: If ``rendered_depth`` and ``target_depth`` shapes differ.
    """
    if rendered_depth.shape != target_depth.shape:
        raise ValueError(
            "rendered_depth and target_depth must have identical shape."
        )
    mask = valid_mask.to(device=rendered_depth.device, dtype=torch.bool)
    mask = torch.broadcast_to(mask, rendered_depth.shape)
    mask = mask & torch.isfinite(target_depth) & (target_depth > 0.0)
    if not bool(mask.any()):
        return rendered_depth[mask].to(torch.float32).sum() * 0.0
    return F.smooth_l1_loss(
        rendered_depth[mask].to(torch.float32),
        target_depth[mask].to(torch.float32),
        beta=_DEPTH_HUBER_BETA,
        reduction="mean",
    )


def scale_anisotropy_loss(
    log_scales: torch.Tensor,
    max_ratio: float = 10.0,
    max_scale: float = 0.5,
) -> torch.Tensor:
    """Penalize needle-like aspect ratios and oversized Gaussian scales.

    Args:
        log_scales: Log-scale tensor of shape ``(N, 3)``.
        max_ratio: Maximum allowed ``s_max / s_min`` aspect ratio (``>= 1.0``).
        max_scale: Maximum allowed linear scale in meters (``> 0.0``).

    Returns:
        Scalar regularization penalty tensor.

    Raises:
        ValueError: If ``log_scales`` is not ``(N, 3)`` or bounds are invalid.
    """
    if log_scales.ndim != 2 or log_scales.shape[1] != 3:
        raise ValueError("log_scales must have shape (N, 3).")
    if max_ratio < 1.0 or max_scale <= 0.0:
        raise ValueError("max_ratio must be >= 1.0 and max_scale > 0.0.")
    if log_scales.shape[0] == 0:
        return log_scales.to(torch.float32).sum() * 0.0

    scales = torch.exp(
        log_scales.to(torch.float32).clamp(
            min=_MIN_LOG_SCALE, max=_MAX_LOG_SCALE
        )
    )
    s_max = scales.max(dim=-1).values
    s_min = scales.min(dim=-1).values.clamp_min(1e-8)
    ratio_penalty = F.relu(s_max / s_min - max_ratio)
    size_penalty = F.relu(s_max - max_scale)
    return (ratio_penalty + size_penalty).mean()


def sh_regularization_loss(sh_n: torch.Tensor) -> torch.Tensor:
    """Compute smooth mean-squared L2 penalty on higher-order SH terms.

    Args:
        sh_n: Higher-order SH coefficients of shape ``(N, K, 3)``.

    Returns:
        Scalar mean-squared penalty (or zero if ``sh_n`` has zero elements).
    """
    if sh_n.numel() == 0:
        return sh_n.to(torch.float32).sum() * 0.0
    sh_f = sh_n.to(torch.float32)
    return (sh_f * sh_f).mean()
