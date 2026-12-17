"""Self-contained single-step nvidia/difix_ref reference-conditioned refiner."""

from __future__ import annotations

import gc
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

DIFIX_MODEL_ID = "nvidia/difix_ref"
DIFIX_DEFAULT_TIMESTEP = 199
DIFIX_DEFAULT_PROMPT = "remove degradation"
_DEFAULT_SCALING_FACTOR = 0.18215
_VAE_MODULE_NAME = "_gs_refine_difix_vae"
_UNET_MODULE_NAME = "_gs_refine_difix_unet"


class DifixComponentsLike(Protocol):
    """Structural protocol for loaded or test-injected Difix model parts."""

    @property
    def vae(self) -> Any:  # Custom HF AutoencoderKL or test fake.
        """VAE module (custom HF AutoencoderKL or test fake)."""

    @property
    def unet(self) -> Any:  # Custom HF UNet2DConditionModel or fake.
        """UNet module (custom HF UNet2DConditionModel or test fake)."""

    @property
    def scheduler(self) -> Any:  # Diffusers scheduler or test fake.
        """Diffusion scheduler (DDPMScheduler or test fake)."""

    @property
    def prompt_embeds(self) -> torch.Tensor:
        """Precomputed batch-2 text conditioning embeddings."""


@dataclass(frozen=True)
class _DifixComponents:
    """Loaded Difix VAE, UNet, scheduler, and precomputed text embeddings."""

    vae: Any  # Dynamic HF AutoencoderKL lacks static stubs.
    unet: Any  # Dynamic HF UNet2DConditionModel lacks static stubs.
    scheduler: Any  # Diffusers DDPMScheduler lacks complete type stubs.
    prompt_embeds: torch.Tensor


def _target_dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.float32


def _same_device(loaded: torch.device, target: torch.device) -> bool:
    if loaded.type != target.type:
        return False
    if target.type != "cuda":
        return True
    target_idx = (
        torch.cuda.current_device()
        if target.index is None and torch.cuda.is_available()
        else (target.index or 0)
    )
    return (loaded.index or 0) == target_idx


def _load_python_module(module_name: str, file_path: Path) -> ModuleType:
    if not file_path.is_file():
        raise FileNotFoundError(f"Difix module file not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _encode_prompt(
    snap_dir: Path,
    prompt: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(str(snap_dir / "tokenizer"))
    text_encoder = CLIPTextModel.from_pretrained(
        str(snap_dir / "text_encoder"), torch_dtype=dtype
    )
    text_encoder.to(device=device, dtype=dtype)
    text_encoder.eval()
    tokens = tokenizer(
        prompt,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        embeds = cast(
            torch.Tensor, text_encoder(tokens.input_ids.to(device))[0]
        )
    batch_embeds = embeds.to(device=device, dtype=dtype).repeat(2, 1, 1)
    del text_encoder
    return batch_embeds


def _load_difix_components(
    model_id: str, prompt: str, device: torch.device
) -> _DifixComponents:
    from diffusers import DDPMScheduler
    from huggingface_hub import snapshot_download

    dtype = _target_dtype(device)
    snap_dir = Path(snapshot_download(repo_id=model_id))

    vae_mod = _load_python_module(
        _VAE_MODULE_NAME, snap_dir / "vae" / "autoencoder_kl.py"
    )
    vae = vae_mod.AutoencoderKL.from_pretrained(
        str(snap_dir / "vae"), torch_dtype=dtype
    )
    vae.to(device=device, dtype=dtype)
    vae.eval()
    vae.requires_grad_(False)

    unet_mod = _load_python_module(
        _UNET_MODULE_NAME, snap_dir / "unet" / "unet_2d_condition.py"
    )
    unet = unet_mod.UNet2DConditionModel.from_pretrained(
        str(snap_dir / "unet"), torch_dtype=dtype
    )
    unet.to(device=device, dtype=dtype)
    unet.eval()
    unet.requires_grad_(False)

    scheduler = DDPMScheduler.from_pretrained(  # type: ignore[no-untyped-call]
        str(snap_dir / "scheduler")
    )
    prompt_embeds = _encode_prompt(snap_dir, prompt, device, dtype)
    return _DifixComponents(
        vae=vae, unet=unet, scheduler=scheduler, prompt_embeds=prompt_embeds
    )


def _validate_rgb_pair(
    novel_rgb: NDArray[np.uint8], ref_rgb: NDArray[np.uint8]
) -> tuple[int, int]:
    if novel_rgb.dtype != np.uint8 or ref_rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB images.")
    if novel_rgb.ndim != 3 or novel_rgb.shape[2] != 3:
        raise ValueError("Expected RGB images with shape (H, W, 3).")
    if novel_rgb.shape != ref_rgb.shape:
        raise ValueError("novel_rgb and ref_rgb must have identical shapes.")
    height, width = novel_rgb.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Input RGB images must be non-empty.")
    return int(height), int(width)


def _rgb_to_unit_tensor(rgb: NDArray[np.uint8]) -> torch.Tensor:
    chw = np.transpose(rgb.astype(np.float32) / 127.5 - 1.0, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def _to_padded_batch(
    novel_rgb: NDArray[np.uint8],
    ref_rgb: NDArray[np.uint8],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    height, width = novel_rgb.shape[:2]
    batch = torch.cat(
        [_rgb_to_unit_tensor(novel_rgb), _rgb_to_unit_tensor(ref_rgb)], dim=0
    )
    pad_h = (8 - (height % 8)) % 8
    pad_w = (8 - (width % 8)) % 8
    if pad_h > 0 or pad_w > 0:
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        batch = F.pad(batch, (0, pad_w, 0, pad_h), mode=mode)
    return batch.to(device=device, dtype=dtype)


def _slice_vae_skip_acts(
    vae: Any,  # Dynamic HF AutoencoderKL lacks static stubs.
) -> None:
    down_blocks = getattr(vae.encoder, "current_down_blocks", None)
    if down_blocks is not None:
        vae.decoder.incoming_skip_acts = [block[:1] for block in down_blocks]


def _clear_vae_skip_acts(
    vae: Any,  # Dynamic HF AutoencoderKL lacks static stubs.
) -> None:
    if hasattr(vae.encoder, "current_down_blocks"):
        vae.encoder.current_down_blocks = None
    if hasattr(vae.decoder, "incoming_skip_acts"):
        vae.decoder.incoming_skip_acts = None


def _tensor_to_uint8_rgb(
    decoded: torch.Tensor, orig_hw: tuple[int, int]
) -> NDArray[np.uint8]:
    orig_h, orig_w = orig_hw
    cropped = decoded[0, :, :orig_h, :orig_w].clamp(-1.0, 1.0)
    hwc = cropped.permute(1, 2, 0).detach().float().cpu().numpy()
    scaled = np.clip((hwc * 0.5 + 0.5) * 255.0, 0.0, 255.0).round()
    return np.asarray(scaled, dtype=np.uint8)


def _run_single_step(
    comp: DifixComponentsLike,
    batch: torch.Tensor,
    timestep: int,
    seed: int,
) -> torch.Tensor:
    device = comp.prompt_embeds.device
    dtype = comp.prompt_embeds.dtype
    generator = torch.Generator(device=device).manual_seed(seed)
    scaling = float(
        getattr(comp.vae.config, "scaling_factor", _DEFAULT_SCALING_FACTOR)
    )
    latents = comp.vae.encode(batch).latent_dist.sample(generator) * scaling
    comp.scheduler.set_timesteps(timesteps=[timestep], device=device)
    t_step = comp.scheduler.timesteps[0]
    model_input = comp.scheduler.scale_model_input(latents, t_step)
    embeds = comp.prompt_embeds.to(device=device, dtype=dtype)
    noise_pred = comp.unet(
        model_input, t_step, encoder_hidden_states=embeds, return_dict=False
    )[0]
    latents = comp.scheduler.step(
        noise_pred, t_step, latents, return_dict=False
    )[0]
    _slice_vae_skip_acts(comp.vae)
    try:
        decoded = comp.vae.decode(latents[:1] / scaling, return_dict=False)[0]
    finally:
        _clear_vae_skip_acts(comp.vae)
    return cast(torch.Tensor, decoded)


class DifixRefiner:
    """Self-contained single-step ``nvidia/difix_ref`` view refiner.

    Loads Difix's custom ``AutoencoderKL`` (with encoder-to-decoder skip
    connections and LoRA adapters) and ``UNet2DConditionModel`` (cross-view
    2-view self-attention) directly via ``diffusers==0.25.1`` and ``peft``.
    """

    def __init__(
        self,
        model_id: str = DIFIX_MODEL_ID,
        timestep: int = DIFIX_DEFAULT_TIMESTEP,
        prompt: str = DIFIX_DEFAULT_PROMPT,
    ) -> None:
        """Initialize the refiner configuration without loading weights.

        Args:
            model_id: Hugging Face model repository identifier.
            timestep: Single diffusion denoising timestep (default ``199``).
            prompt: Conditioning text prompt (default ``"remove degradation"``).

        Raises:
            ValueError: If ``timestep`` is negative.
        """
        if timestep < 0:
            raise ValueError("timestep must be non-negative.")
        self._model_id = model_id
        self._timestep = timestep
        self._prompt = prompt
        self._components: DifixComponentsLike | None = None
        self._device: torch.device | None = None

    def _inject_components_for_test(
        self, components: DifixComponentsLike
    ) -> None:
        self._components = components
        self._device = components.prompt_embeds.device

    def load(self, device: torch.device) -> None:
        """Download/resolve and load ``nvidia/difix_ref`` onto ``device``.

        Loads weights in ``torch.float16`` on CUDA or ``torch.float32`` on CPU
        and precomputes batch-2 prompt embeddings for single-step inference.

        Args:
            device: Target PyTorch device.
        """
        if self._components is not None:
            loaded_dev = self._device or self._components.prompt_embeds.device
            if _same_device(loaded_dev, device):
                return
            self.unload()
        self._components = _load_difix_components(
            self._model_id, self._prompt, device
        )
        self._device = device

    @torch.no_grad()
    def refine(
        self,
        novel_rgb: NDArray[np.uint8],
        ref_rgb: NDArray[np.uint8],
        seed: int = 42,
    ) -> NDArray[np.uint8]:
        """Enhance a rendered novel view conditioned on a clean reference view.

        Args:
            novel_rgb: Rendered novel-view RGB image ``(H, W, 3)`` uint8.
            ref_rgb: Clean source reference RGB image ``(H, W, 3)`` uint8.
            seed: Deterministic seed for VAE latent sampling.

        Returns:
            Difix-refined RGB uint8 image with original shape ``(H, W, 3)``.

        Raises:
            RuntimeError: If called before ``.load(device)``.
            ValueError: If input images are empty, non-RGB, or mismatched.
        """
        if self._components is None:
            raise RuntimeError(
                "DifixRefiner must be loaded with .load(device) "
                "before .refine()."
            )
        orig_hw = _validate_rgb_pair(novel_rgb, ref_rgb)
        device = self._components.prompt_embeds.device
        dtype = self._components.prompt_embeds.dtype
        batch = _to_padded_batch(novel_rgb, ref_rgb, device, dtype)
        decoded = _run_single_step(
            self._components, batch, self._timestep, seed
        )
        return _tensor_to_uint8_rgb(decoded, orig_hw)

    def unload(self) -> None:
        """Drop model references, run GC, and clear CUDA cache if available."""
        self._components = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
