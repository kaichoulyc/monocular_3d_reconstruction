"""Unit tests for the self-contained nvidia/difix_ref single-step refiner."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from gs_refine.difix import DifixRefiner


class _FakeEncoder:
    def __init__(self, track_skips: bool = True) -> None:
        self.track_skips = track_skips
        self.last_input_shape: tuple[int, ...] | None = None
        self.last_input_min: float = 0.0
        self.last_input_max: float = 0.0
        if track_skips:
            self.current_down_blocks: list[torch.Tensor] | None = []


class _FakeDecoder:
    def __init__(self, track_skips: bool = True) -> None:
        self.track_skips = track_skips
        self.last_skip_batch_size: int | None = None
        self.last_decode_batch_size: int | None = None
        self.last_skip_value: float | None = None
        self.last_decode_value: float | None = None
        if track_skips:
            self.incoming_skip_acts: list[torch.Tensor] | None = []


class _FakeLatentDist:
    def __init__(self, latents: torch.Tensor) -> None:
        self._latents = latents

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        del generator
        return self._latents


class _FakeVAE:
    def __init__(
        self,
        scaling_factor: float = 0.18215,
        track_skips: bool = True,
    ) -> None:
        self.config = SimpleNamespace(scaling_factor=scaling_factor)
        self.encoder = _FakeEncoder(track_skips=track_skips)
        self.decoder = _FakeDecoder(track_skips=track_skips)

    def encode(self, batch: torch.Tensor) -> SimpleNamespace:
        self.encoder.last_input_shape = tuple(batch.shape)
        self.encoder.last_input_min = float(batch.min().item())
        self.encoder.last_input_max = float(batch.max().item())
        b, _, h, w = batch.shape
        if self.encoder.track_skips:
            self.encoder.current_down_blocks = [
                batch[:, :1, ::factor, ::factor].clone()
                for factor in (1, 2, 4, 8)
            ]
        latents = batch[:, :1, ::8, ::8].expand(b, 4, h // 8, w // 8).clone()
        return SimpleNamespace(latent_dist=_FakeLatentDist(latents))

    def decode(
        self, z: torch.Tensor, return_dict: bool = False
    ) -> tuple[torch.Tensor] | SimpleNamespace:
        self.decoder.last_decode_batch_size = int(z.shape[0])
        self.decoder.last_decode_value = float(z[0, 0, 0, 0].item())
        if self.decoder.track_skips:
            skips = self.decoder.incoming_skip_acts
            assert skips is not None
            self.decoder.last_skip_batch_size = int(skips[0].shape[0])
            self.decoder.last_skip_value = float(skips[0][0, 0, 0, 0].item())
        b, _, h_lat, w_lat = z.shape
        out = torch.full((b, 3, h_lat * 8, w_lat * 8), 0.25, dtype=z.dtype)
        out[:, :, 0, 0] = -1.5
        out[:, :, 0, 1] = 1.5
        if not return_dict:
            return (out,)
        return SimpleNamespace(sample=out)


class _SeededDist:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self._shape = shape
        self._dtype = dtype

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return (
            torch.randn(self._shape, generator=generator, dtype=self._dtype)
            * 0.2
        )


class _SeededVAE(_FakeVAE):
    def encode(self, batch: torch.Tensor) -> SimpleNamespace:
        super().encode(batch)
        b, _, h, w = batch.shape
        dist = _SeededDist((b, 4, h // 8, w // 8), batch.dtype)
        return SimpleNamespace(latent_dist=dist)

    def decode(
        self, z: torch.Tensor, return_dict: bool = False
    ) -> tuple[torch.Tensor] | SimpleNamespace:
        self.decoder.last_decode_batch_size = int(z.shape[0])
        b, _, h_lat, w_lat = z.shape
        out = z[:, :3].repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
        assert out.shape == (b, 3, h_lat * 8, w_lat * 8)
        return (out,) if not return_dict else SimpleNamespace(sample=out)


class _FakeUNet:
    def __init__(self) -> None:
        self.last_batch_size: int | None = None
        self.last_timestep: int | None = None
        self.last_prompt_batch_size: int | None = None

    def __call__(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | int,
        encoder_hidden_states: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor] | SimpleNamespace:
        self.last_batch_size = int(sample.shape[0])
        self.last_timestep = int(
            timestep.item() if isinstance(timestep, torch.Tensor) else timestep
        )
        self.last_prompt_batch_size = int(encoder_hidden_states.shape[0])
        noise = torch.zeros_like(sample)
        if not return_dict:
            return (noise,)
        return SimpleNamespace(sample=noise)


class _FakeScheduler:
    def __init__(self) -> None:
        self.timesteps = torch.tensor([], dtype=torch.long)
        self.last_timesteps_arg: list[int] | None = None

    def set_timesteps(
        self,
        timesteps: list[int],
        device: torch.device | None = None,
    ) -> None:
        self.last_timesteps_arg = list(timesteps)
        self.timesteps = torch.tensor(
            timesteps, dtype=torch.long, device=device
        )

    def scale_model_input(
        self, sample: torch.Tensor, timestep: torch.Tensor | int
    ) -> torch.Tensor:
        del timestep
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor | int,
        sample: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor] | SimpleNamespace:
        del timestep
        next_sample = sample - model_output
        if not return_dict:
            return (next_sample,)
        return SimpleNamespace(prev_sample=next_sample)


class _FakeDifixComponents:
    def __init__(self, track_skips: bool = True) -> None:
        self.vae: _FakeVAE = _FakeVAE(track_skips=track_skips)
        self.unet = _FakeUNet()
        self.scheduler = _FakeScheduler()
        self.prompt_embeds = torch.zeros((2, 77, 16), dtype=torch.float32)


class _FakeTokenizer:
    model_max_length = 77
    recorded: dict[str, Any] = {}

    @classmethod
    def from_pretrained(cls, path: str) -> _FakeTokenizer:
        cls.recorded["tokenizer_path"] = path
        return cls()

    def __call__(self, prompt: str, **_kwargs: Any) -> SimpleNamespace:
        self.recorded["prompt"] = prompt
        return SimpleNamespace(input_ids=torch.ones((1, 77), dtype=torch.long))


class _FakeTextEncoder:
    recorded: dict[str, Any] = {}

    @classmethod
    def from_pretrained(
        cls, path: str, torch_dtype: torch.dtype | None = None
    ) -> _FakeTextEncoder:
        cls.recorded["text_encoder_path"] = path
        cls.recorded["text_encoder_dtype"] = torch_dtype
        return cls()

    def to(self, **_kwargs: Any) -> _FakeTextEncoder:
        return self

    def eval(self) -> _FakeTextEncoder:
        return self

    def __call__(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
        del input_ids
        dtype = self.recorded.get("text_encoder_dtype") or torch.float32
        return (torch.ones((1, 77, 16), dtype=dtype),)


class _FakeSnapshotDownloader:
    def __init__(self, snap_dir: Path, recorded: dict[str, Any]) -> None:
        self._snap_dir = snap_dir
        self._recorded = recorded

    def __call__(self, repo_id: str) -> str:
        self._recorded["repo_id"] = repo_id
        return str(self._snap_dir)


def _write_fake_difix_snapshot(
    snap_dir: Path, recorded: dict[str, Any]
) -> None:
    for subdir in ("vae", "unet", "scheduler", "tokenizer", "text_encoder"):
        (snap_dir / subdir).mkdir(parents=True)

    vae_code = (
        "from tests.test_difix import _FakeVAE\n"
        "class AutoencoderKL:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, torch_dtype=None):\n"
        "        vae = _FakeVAE()\n"
        "        vae.loaded_from = path\n"
        "        vae.loaded_dtype = torch_dtype\n"
        "        vae.to = lambda device=None, dtype=None: vae\n"
        "        vae.eval = lambda: vae\n"
        "        vae.requires_grad_ = lambda flag=False: vae\n"
        "        return vae\n"
    )
    unet_code = (
        "from tests.test_difix import _FakeUNet\n"
        "class UNet2DConditionModel:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, torch_dtype=None):\n"
        "        unet = _FakeUNet()\n"
        "        unet.loaded_from = path\n"
        "        unet.loaded_dtype = torch_dtype\n"
        "        unet.to = lambda device=None, dtype=None: unet\n"
        "        unet.eval = lambda: unet\n"
        "        unet.requires_grad_ = lambda flag=False: unet\n"
        "        return unet\n"
    )
    (snap_dir / "vae" / "autoencoder_kl.py").write_text(
        vae_code, encoding="utf-8"
    )
    (snap_dir / "unet" / "unet_2d_condition.py").write_text(
        unet_code, encoding="utf-8"
    )
    recorded["snap_dir"] = snap_dir


def _patch_hf_loaders(
    monkeypatch: pytest.MonkeyPatch,
    snap_dir: Path,
    recorded: dict[str, Any],
) -> None:
    _FakeTokenizer.recorded = recorded
    _FakeTextEncoder.recorded = recorded

    fake_hf = types.ModuleType("huggingface_hub")
    downloader = _FakeSnapshotDownloader(snap_dir, recorded)
    fake_hf.snapshot_download = downloader  # type: ignore[attr-defined]
    fake_diff = types.ModuleType("diffusers")
    fake_sched = SimpleNamespace(from_pretrained=lambda path: _FakeScheduler())
    fake_diff.DDPMScheduler = fake_sched  # type: ignore[attr-defined]
    fake_tf = types.ModuleType("transformers")
    fake_tf.CLIPTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    fake_tf.CLIPTextModel = _FakeTextEncoder  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diff)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)


def test_difix_refiner_forward_slices_skip_acts_and_returns_uint8() -> None:
    refiner = DifixRefiner()
    fake = _FakeDifixComponents()
    refiner._inject_components_for_test(fake)
    novel = np.full((64, 80, 3), 120, dtype=np.uint8)
    ref = np.full((64, 80, 3), 200, dtype=np.uint8)
    out = refiner.refine(novel, ref, seed=42)
    assert out.shape == (64, 80, 3)
    assert out.dtype == np.uint8
    assert fake.vae.encoder.last_input_shape == (2, 3, 64, 80)
    assert -1.0 <= fake.vae.encoder.last_input_min <= 1.0
    assert -1.0 <= fake.vae.encoder.last_input_max <= 1.0
    assert fake.scheduler.last_timesteps_arg == [199]
    assert fake.unet.last_batch_size == 2
    assert fake.unet.last_timestep == 199
    assert fake.unet.last_prompt_batch_size == 2
    assert fake.vae.decoder.last_decode_batch_size == 1
    assert fake.vae.decoder.last_skip_batch_size == 1
    novel_norm = 120.0 / 127.5 - 1.0
    assert fake.vae.decoder.last_skip_value == pytest.approx(
        novel_norm, abs=1e-4
    )
    assert fake.vae.decoder.last_decode_value == pytest.approx(
        novel_norm, abs=1e-4
    )
    assert fake.vae.encoder.current_down_blocks is None
    assert fake.vae.decoder.incoming_skip_acts is None
    assert int(out[0, 0, 0]) == 0
    assert int(out[0, 1, 0]) == 255
    assert int(out[1, 1, 0]) == round((0.25 * 0.5 + 0.5) * 255.0)


def test_difix_refiner_pads_non_multiple_of_8_and_crops_back() -> None:
    refiner = DifixRefiner()
    fake = _FakeDifixComponents()
    refiner._inject_components_for_test(fake)

    novel = np.full((61, 77, 3), 100, dtype=np.uint8)
    ref = np.full((61, 77, 3), 150, dtype=np.uint8)
    out = refiner.refine(novel, ref, seed=7)
    assert out.shape == (61, 77, 3)
    assert out.dtype == np.uint8
    assert fake.vae.encoder.last_input_shape == (2, 3, 64, 80)

    tiny_novel = np.full((5, 7, 3), 90, dtype=np.uint8)
    tiny_ref = np.full((5, 7, 3), 180, dtype=np.uint8)
    tiny_out = refiner.refine(tiny_novel, tiny_ref, seed=7)
    assert tiny_out.shape == (5, 7, 3)
    assert fake.vae.encoder.last_input_shape == (2, 3, 8, 8)


def test_difix_refiner_works_without_custom_skip_attributes() -> None:
    refiner = DifixRefiner()
    fake = _FakeDifixComponents(track_skips=False)
    refiner._inject_components_for_test(fake)
    novel = np.full((16, 24, 3), 128, dtype=np.uint8)
    ref = np.full((16, 24, 3), 64, dtype=np.uint8)
    out = refiner.refine(novel, ref)
    assert out.shape == (16, 24, 3)
    assert out.dtype == np.uint8
    assert fake.vae.decoder.last_decode_batch_size == 1
    assert not hasattr(fake.vae.encoder, "current_down_blocks")
    assert not hasattr(fake.vae.decoder, "incoming_skip_acts")


def test_difix_refiner_errors_before_load_and_invalid_inputs() -> None:
    refiner = DifixRefiner()
    novel = np.zeros((16, 16, 3), dtype=np.uint8)
    ref = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="load"):
        refiner.refine(novel, ref)
    with pytest.raises(ValueError, match="timestep"):
        DifixRefiner(timestep=-1)

    refiner._inject_components_for_test(_FakeDifixComponents())
    bad_dtype = cast(NDArray[np.uint8], np.zeros((16, 16, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="uint8"):
        refiner.refine(bad_dtype, ref)
    with pytest.raises(ValueError, match="shape"):
        refiner.refine(novel, np.zeros((16, 24, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="RGB"):
        refiner.refine(
            np.zeros((16, 16, 4), dtype=np.uint8),
            np.zeros((16, 16, 4), dtype=np.uint8),
        )


def test_difix_refiner_unload_clears_components_and_cuda_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refiner = DifixRefiner()
    refiner._inject_components_for_test(_FakeDifixComponents())
    cleared = {"called": False}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: cleared.__setitem__("called", True)
    )
    refiner.unload()
    assert refiner._components is None
    assert cleared["called"] is True


def test_difix_refiner_load_resolves_snapshot_and_dtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}
    snap_dir = tmp_path / "difix_snap"
    _write_fake_difix_snapshot(snap_dir, recorded)
    _patch_hf_loaders(monkeypatch, snap_dir, recorded)

    refiner = DifixRefiner(
        model_id="nvidia/difix_ref",
        timestep=199,
        prompt="remove degradation",
    )
    refiner.load(torch.device("cpu"))
    assert refiner._components is not None
    assert recorded["repo_id"] == "nvidia/difix_ref"
    assert recorded["prompt"] == "remove degradation"
    assert recorded["text_encoder_dtype"] == torch.float32
    assert refiner._components.vae.loaded_dtype == torch.float32
    assert refiner._components.unet.loaded_dtype == torch.float32
    assert tuple(refiner._components.prompt_embeds.shape) == (2, 77, 16)

    novel = np.full((16, 16, 3), 100, dtype=np.uint8)
    ref = np.full((16, 16, 3), 200, dtype=np.uint8)
    assert refiner.refine(novel, ref, seed=42).shape == (16, 16, 3)

    recorded["repo_id"] = "cleared"
    refiner.load(torch.device("cpu"))
    assert recorded["repo_id"] == "cleared"
    refiner.unload()


def _mock_cpu_only_cuda_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_to = torch.Tensor.to
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **kw: orig_to(
            self, dtype=kw.get("dtype") or self.dtype
        ),
    )


def test_difix_refiner_load_selects_fp16_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}
    snap_dir = tmp_path / "difix_snap_cuda"
    _write_fake_difix_snapshot(snap_dir, recorded)
    _patch_hf_loaders(monkeypatch, snap_dir, recorded)
    if not torch.cuda.is_available():
        _mock_cpu_only_cuda_fallback(monkeypatch)

    refiner = DifixRefiner()
    refiner.load(torch.device("cpu"))
    refiner.load(torch.device("cuda"))
    assert refiner._components is not None
    assert recorded["text_encoder_dtype"] == torch.float16
    assert refiner._components.vae.loaded_dtype == torch.float16
    assert refiner._components.unet.loaded_dtype == torch.float16

    recorded["repo_id"] = "cleared"
    refiner.load(torch.device("cuda"))
    assert recorded["repo_id"] == "cleared"
    refiner.unload()


def test_difix_refiner_load_cuda_idempotent_when_cuda_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}
    snap_dir = tmp_path / "difix_snap_cpu_only"
    _write_fake_difix_snapshot(snap_dir, recorded)
    _patch_hf_loaders(monkeypatch, snap_dir, recorded)
    _mock_cpu_only_cuda_fallback(monkeypatch)

    refiner = DifixRefiner()
    refiner.load(torch.device("cuda"))
    assert refiner._components is not None
    assert refiner._components.prompt_embeds.device.type == "cpu"
    assert recorded["text_encoder_dtype"] == torch.float16

    recorded["repo_id"] = "cleared"
    refiner.load(torch.device("cuda"))
    assert recorded["repo_id"] == "cleared"
    refiner.unload()


def test_difix_refiner_seed_determinism() -> None:
    fake = _FakeDifixComponents()
    fake.vae = _SeededVAE()
    refiner = DifixRefiner()
    refiner._inject_components_for_test(fake)
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    out_a1 = refiner.refine(img, img, seed=123)
    out_a2 = refiner.refine(img, img, seed=123)
    out_b = refiner.refine(img, img, seed=999)
    assert np.array_equal(out_a1, out_a2)
    assert not np.array_equal(out_a1, out_b)
