"""Unit tests for pure-PyTorch SAM 3D checkpoint resolution and 3DGS runner."""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml  # type: ignore[import-untyped]
from torch import nn

from splat_studio.layered.sam3d import (
    Sam3DAuthError,
    Sam3DCheckpoints,
    Sam3DObjectsModel,
    Sam3DPrediction,
    _apply_mot_cfg,
    _EulerConfig,
    _parse_cfg_modalities,
    _preprocess_inputs,
    resolve_sam3d_checkpoints,
    sam3d_status,
)
from splat_studio.layered.sam3d_models import (
    ROTATION_6D_MEAN,
    ROTATION_6D_STD,
    SpconvSubmanifoldConv3d,
    build_slat_decoder_from_config,
    build_slat_stage_from_config,
    build_ss_decoder_from_config,
    build_ss_stage_from_config,
    decode_scale_shift_invariant_pose,
    normalize_pointmap_object_centric,
)
from splat_studio.layered.sam3d_sparse import SparseTensor


def _tiny_dino_entry(*, prenorm: bool = False) -> dict[str, Any]:
    return {
        "_target_": "Dino",
        "dino_model": "dinov2_vitl14_reg",
        "input_size": 28,
        "normalize_images": True,
        "prenorm_features": prenorm,
        "embed_dim": 64,
        "depth": 1,
        "num_heads": 4,
        "patch_size": 14,
        "num_register_tokens": 4,
    }


def _tiny_ss_backbone_cfg() -> dict[str, Any]:
    return {
        "cond_channels": 64,
        "in_channels": 4,
        "out_channels": 4,
        "model_channels": 64,
        "num_blocks": 1,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "resolution": 4,
        "patch_size": 1,
        "is_shortcut_model": True,
        "latent_mapping": {
            "shape": {"in_channels": 4, "token_len": 64},
            "6drotation_normalized": {"in_channels": 6, "token_len": 1},
            "translation": {"in_channels": 3, "token_len": 1},
            "scale": {"in_channels": 3, "token_len": 1},
            "translation_scale": {"in_channels": 1, "token_len": 1},
        },
        "latent_share_transformer": {
            "6drotation_normalized": [
                "6drotation_normalized",
                "translation",
                "scale",
                "translation_scale",
            ]
        },
    }


def _tiny_ss_gen_cfg() -> dict[str, Any]:
    pm_entry = {
        "_target_": "PointPatchEmbed",
        "embed_dim": 32,
        "input_size": 16,
        "patch_size": 8,
        "remap_output": "linear",
        "num_heads": 4,
    }
    fuser = {
        "projection_net_hidden_dim_multiplier": 1.0,
        "embedder_list": [
            [_tiny_dino_entry(), [["image", "cropped"], ["rgb_image", "full"]]],
            [
                _tiny_dino_entry(),
                [["mask", "cropped"], ["rgb_image_mask", "full"]],
            ],
            [pm_entry, [["pointmap", "cropped"], ["rgb_pointmap", "full"]]],
        ],
    }
    rev = {
        "strength": 1.0,
        "interval": [0, 500],
        "backbone": _tiny_ss_backbone_cfg(),
    }
    gen = {"inference_steps": 2, "rescale_t": 1.0, "reverse_fn": rev}
    return {
        "module": {
            "condition_embedder": {"backbone": fuser},
            "generator": {"backbone": gen},
        }
    }


def _tiny_slat_gen_cfg() -> dict[str, Any]:
    return {
        "module": {
            "condition_embedder": {
                "backbone": {
                    "projection_net_hidden_dim_multiplier": 1.0,
                    "embedder_list": [
                        [
                            _tiny_dino_entry(prenorm=True),
                            [["image", "cropped"], ["rgb_image", "full"]],
                        ],
                        [
                            _tiny_dino_entry(prenorm=True),
                            [["mask", "cropped"], ["rgb_image_mask", "full"]],
                        ],
                    ],
                }
            },
            "generator": {
                "backbone": {
                    "reverse_fn": {
                        "backbone": {
                            "cond_channels": 64,
                            "in_channels": 4,
                            "out_channels": 4,
                            "model_channels": 32,
                            "num_blocks": 1,
                            "num_heads": 4,
                            "mlp_ratio": 2.0,
                            "patch_size": 2,
                            "num_io_res_blocks": 2,
                            "io_block_channels": [16],
                            "resolution": 8,
                            "qk_rms_norm": True,
                        }
                    }
                }
            },
        }
    }


def _tiny_gs_dec_cfg() -> dict[str, Any]:
    lr = {
        "_xyz": 1.0,
        "_features_dc": 1.0,
        "_opacity": 1.0,
        "_scaling": 1.0,
        "_rotation": 0.1,
    }
    rep = {
        "lr": lr,
        "perturb_offset": True,
        "voxel_size": 1.5,
        "num_gaussians": 4,
        "3d_filter_kernel_size": 0.0009,
        "scaling_bias": 0.004,
        "opacity_bias": 0.1,
        "scaling_activation": "softplus",
    }
    return {
        "resolution": 8,
        "model_channels": 32,
        "latent_channels": 4,
        "num_blocks": 2,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "window_size": 4,
        "representation_config": rep,
    }


def _tiny_dec_cfgs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    pipe_cfg: dict[str, Any] = {
        "ss_generator_config_path": "ss_generator.yaml",
        "ss_generator_ckpt_path": "ss_generator.ckpt",
        "ss_decoder_config_path": "ss_decoder.yaml",
        "ss_decoder_ckpt_path": "ss_decoder.ckpt",
        "slat_generator_config_path": "slat_generator.yaml",
        "slat_generator_ckpt_path": "slat_generator.ckpt",
        "slat_decoder_gs_config_path": "slat_decoder_gs.yaml",
        "slat_decoder_gs_ckpt_path": "slat_decoder_gs.ckpt",
        "downsample_ss_dist": 1,
        "slat_cfg_strength": 1.0,
        "slat_rescale_t": 1.0,
        "slat_mean": [0.0] * 4,
        "slat_std": [1.0] * 4,
    }
    ss_dec_cfg: dict[str, Any] = {
        "out_channels": 1,
        "latent_channels": 4,
        "num_res_blocks": 1,
        "num_res_blocks_middle": 1,
        "channels": [16, 8],
    }
    return pipe_cfg, ss_dec_cfg, _tiny_gs_dec_cfg()


def _save_stage_ckpt(
    cond_mod: torch.nn.Module, gen_mod: torch.nn.Module, out_path: Path
) -> None:
    sd = {
        f"_base_models.condition_embedder.{k}": v
        for k, v in cond_mod.state_dict().items()
    }
    sd.update(
        {
            f"_base_models.generator.reverse_fn.backbone.{k}": v
            for k, v in gen_mod.state_dict().items()
        }
    )
    torch.save({"state_dict": sd}, out_path)


def _write_tiny_sam3d_bundle(
    root: Path, *, ss_bias: float = 5.0
) -> Sam3DCheckpoints:
    """Create tiny synthetic YAML configs and matching checkpoints on disk."""
    ss_gen_cfg, slat_gen_cfg = _tiny_ss_gen_cfg(), _tiny_slat_gen_cfg()
    pipe_cfg, ss_dec_cfg, slat_dec_cfg = _tiny_dec_cfgs()
    cfgs = [
        ("pipeline.yaml", pipe_cfg),
        ("ss_generator.yaml", ss_gen_cfg),
        ("ss_decoder.yaml", ss_dec_cfg),
        ("slat_generator.yaml", slat_gen_cfg),
        ("slat_decoder_gs.yaml", slat_dec_cfg),
    ]
    for fname, data in cfgs:
        (root / fname).write_text(yaml.safe_dump(data), encoding="utf-8")
    _save_stage_ckpt(
        *build_ss_stage_from_config(ss_gen_cfg), root / "ss_generator.ckpt"
    )
    dec_sd = build_ss_decoder_from_config(ss_dec_cfg).state_dict()
    dec_sd["out_layer.2.weight"].zero_()
    dec_sd["out_layer.2.bias"].fill_(ss_bias)
    torch.save(dec_sd, root / "ss_decoder.ckpt")
    _save_stage_ckpt(
        *build_slat_stage_from_config(slat_gen_cfg),
        root / "slat_generator.ckpt",
    )
    dec_gs = build_slat_decoder_from_config(slat_dec_cfg)
    torch.save(dec_gs.state_dict(), root / "slat_decoder_gs.ckpt")
    return Sam3DCheckpoints(
        pipeline_yaml=root / "pipeline.yaml",
        ss_generator_yaml=root / "ss_generator.yaml",
        ss_generator_ckpt=root / "ss_generator.ckpt",
        ss_decoder_yaml=root / "ss_decoder.yaml",
        ss_decoder_ckpt=root / "ss_decoder.ckpt",
        slat_generator_yaml=root / "slat_generator.yaml",
        slat_generator_ckpt=root / "slat_generator.ckpt",
        slat_decoder_gs_yaml=root / "slat_decoder_gs.yaml",
        slat_decoder_gs_ckpt=root / "slat_decoder_gs.ckpt",
    )


def test_sam3d_status_reports_local_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sam3d_status succeeds when SPLAT_SAM3D_DIR has pipeline.yaml."""
    (tmp_path / "pipeline.yaml").write_text(
        "slat_decoder_gs_config_path: slat_decoder_gs.yaml\n", encoding="utf-8"
    )
    monkeypatch.setenv("SPLAT_SAM3D_DIR", str(tmp_path))
    ok, detail = sam3d_status()
    assert ok is True
    assert detail is None


def test_sam3d_status_reports_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sam3d_status gives actionable instructions when unauthenticated."""
    monkeypatch.delenv("SPLAT_SAM3D_DIR", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with (
        patch(
            "splat_studio.layered.sam3d._has_cached_sam3d", return_value=False
        ),
        patch("splat_studio.layered.sam3d.get_token", return_value=None),
    ):
        ok, detail = sam3d_status()
    assert ok is False
    assert detail is not None
    assert "HF_TOKEN" in detail or "hf auth login" in detail


def test_resolve_checkpoints_raises_auth_error_on_gated_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gated 401/403 HF download errors wrap into Sam3DAuthError."""
    monkeypatch.delenv("SPLAT_SAM3D_DIR", raising=False)
    with (
        patch(
            "splat_studio.layered.sam3d.hf_hub_download",
            side_effect=PermissionError("401 Unauthorized"),
        ),
        pytest.raises(
            Sam3DAuthError, match="HF_TOKEN|hf auth login|SPLAT_SAM3D_DIR"
        ),
    ):
        resolve_sam3d_checkpoints()


def test_resolve_checkpoints_downloads_only_3dgs_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify only pipeline.yaml and the 4 3DGS config/ckpt pairs download."""
    monkeypatch.delenv("SPLAT_SAM3D_DIR", raising=False)
    requested: list[str] = []

    def fake_download(repo_id: str, filename: str) -> str:
        del repo_id
        requested.append(filename)
        out = tmp_path / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith("pipeline.yaml"):
            out.write_text(
                yaml.safe_dump(_tiny_dec_cfgs()[0]), encoding="utf-8"
            )
        else:
            out.write_bytes(b"ok")
        return str(out)

    with patch(
        "splat_studio.layered.sam3d.hf_hub_download", side_effect=fake_download
    ):
        ckpts = resolve_sam3d_checkpoints()

    assert ckpts.slat_decoder_gs_ckpt.name == "slat_decoder_gs.ckpt"
    assert len(requested) == 9
    assert not any("mesh" in name or "encoder" in name for name in requested)


def test_spconv_submanifold_conv_matches_dense_conv3d() -> None:
    """Verify SpconvSubmanifoldConv3d (Co,K,K,K,Ci) matches nn.Conv3d."""
    torch.manual_seed(0)
    coords = torch.tensor(
        [[0, 1, 1, 1], [0, 1, 2, 1], [0, 2, 2, 2]], dtype=torch.int32
    )
    feats = torch.randn(3, 4)
    dense = torch.zeros(1, 4, 4, 4, 4)
    dense[0, :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats.T

    conv_d = nn.Conv3d(4, 5, kernel_size=3, padding=1)
    conv_s = SpconvSubmanifoldConv3d(4, 5, kernel_size=3)
    assert conv_d.bias is not None
    with torch.no_grad():
        conv_s.conv.weight.copy_(conv_d.weight.permute(0, 2, 3, 4, 1))
        conv_s.conv.bias.copy_(conv_d.bias)

    out_s = conv_s(SparseTensor(feats, coords, (4, 4, 4)))
    out_d = conv_d(dense)[0, :, coords[:, 1], coords[:, 2], coords[:, 3]].T
    torch.testing.assert_close(out_s.feats, out_d, atol=1e-5, rtol=1e-5)


def test_object_centric_ssi_and_pose_decoder_parity() -> None:
    """Verify ObjectCentricSSI normalization and ScaleShiftInvariant decode."""
    pm = torch.tensor(
        [
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            [[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]], dtype=torch.float32
    )
    norm_pm, scale, shift = normalize_pointmap_object_centric(pm, mask)
    assert torch.allclose(shift, torch.tensor([1.0, 0.0, 2.0]))
    assert torch.all(scale > 0.0)
    assert torch.isfinite(norm_pm).all()

    identity_d6 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    norm_d6 = (identity_d6 - ROTATION_6D_MEAN) / ROTATION_6D_STD
    rot, trans, out_scale = decode_scale_shift_invariant_pose(
        raw_6d=norm_d6,
        raw_translation=torch.tensor([[0.5, -0.5, 1.0]]),
        raw_log_scale=torch.zeros(1, 3),
        scene_scale=torch.full((3,), 2.0),
        scene_shift=torch.tensor([0.0, 0.0, 3.0]),
    )
    torch.testing.assert_close(rot, torch.eye(3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        trans, torch.tensor([1.0, -1.0, 5.0]), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out_scale, torch.full((3,), 2.0), atol=1e-5, rtol=1e-5
    )


def test_sam3d_model_unloads_each_stage_sequentially_on_synthetic_weights(
    tmp_path: Path,
) -> None:
    """Verify 3-stage predict() returns finite Gaussians and unloads stages."""
    ckpts = _write_tiny_sam3d_bundle(tmp_path, ss_bias=5.0)
    model = Sam3DObjectsModel(checkpoints=ckpts, ss_steps=2, slat_steps=2)

    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    pointmap = np.zeros((32, 32, 3), dtype=np.float32)
    pointmap[..., 2] = 2.0

    unloaded: list[str] = []
    orig_unload = model._unload_stage

    def spy_unload(stage_name: str) -> None:
        unloaded.append(stage_name)
        orig_unload(stage_name)

    with patch.object(model, "_unload_stage", side_effect=spy_unload):
        pred = model.predict(
            rgb=rgb,
            mask=mask,
            pointmap=pointmap,
            focal_px=30.0,
            device=torch.device("cpu"),
        )

    assert isinstance(pred, Sam3DPrediction)
    assert unloaded == ["stage1", "stage2", "stage3"]
    assert pred.gaussians_local.mean_vectors.ndim == 3
    assert pred.gaussians_local.mean_vectors.shape[0] == 1
    assert pred.gaussians_local.mean_vectors.shape[1] > 0
    assert pred.gaussians_local.opacities.ndim == 2
    assert pred.rotation.shape == (3, 3)
    assert pred.translation.shape == (3,)
    assert pred.scale.shape == (3,)
    for t in pred.gaussians_local:
        assert torch.isfinite(t).all()


def test_sam3d_model_raises_value_error_on_empty_occupancy(
    tmp_path: Path,
) -> None:
    """Verify all-negative ss_decoder logits raise clean ValueError."""
    ckpts = _write_tiny_sam3d_bundle(tmp_path, ss_bias=-10.0)
    model = Sam3DObjectsModel(checkpoints=ckpts, ss_steps=2, slat_steps=2)
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    pointmap = np.zeros((32, 32, 3), dtype=np.float32)
    pointmap[..., 2] = 2.0

    with pytest.raises(ValueError, match="no occupied voxels"):
        model.predict(
            rgb=rgb,
            mask=mask,
            pointmap=pointmap,
            focal_px=30.0,
            device=torch.device("cpu"),
        )


def test_apply_mot_cfg_respects_cfg_modalities() -> None:
    """Verify ss_generator cfg_modalities only guides listed heads."""
    ss_cfg = _tiny_ss_gen_cfg()
    assert _parse_cfg_modalities(ss_cfg) is None
    ss_cfg["module"]["generator"]["backbone"]["cfg_modalities"] = ["shape"]
    mods = _parse_cfg_modalities(ss_cfg)
    assert mods == ("shape",)

    v_cond = {
        "shape": torch.ones((1, 4, 2)),
        "translation": torch.full((1, 1, 3), 2.0),
    }
    v_unc = {
        "shape": torch.zeros((1, 4, 2)),
        "translation": torch.full((1, 1, 3), 10.0),
    }
    cfg = _EulerConfig(
        steps=2, cfg_strength=7.0, rescale_t=1.0, cfg_modalities=mods
    )
    out = _apply_mot_cfg(v_cond, v_unc, cfg)
    torch.testing.assert_close(out["shape"], torch.full((1, 4, 2), 8.0))
    torch.testing.assert_close(out["translation"], v_cond["translation"])


def test_crop_around_mask_pads_out_of_frame_pointmap_with_nan() -> None:
    """Verify border-touching mask crop pads pointmap with NaN once."""
    rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[1:16, 14:16] = 255
    pointmap = np.zeros((16, 16, 3), dtype=np.float32)
    pointmap[..., 2] = 2.0

    with patch(
        "splat_studio.layered.sam3d.normalize_pointmap_object_centric",
        wraps=normalize_pointmap_object_centric,
    ) as ssi_spy:
        inputs = _preprocess_inputs(rgb, mask, pointmap, torch.device("cpu"))

    assert ssi_spy.call_count == 1
    out_of_frame = inputs.pointmap[0, :, :, -40:]
    assert torch.isnan(out_of_frame).all()
    assert inputs.pointmap[0, :, :, :100].isfinite().all()


def test_sam3d_unload_stage_releases_local_module_refs(
    tmp_path: Path,
) -> None:
    """Verify stage modules have zero caller refs when _unload_stage runs."""
    ckpts = _write_tiny_sam3d_bundle(tmp_path, ss_bias=5.0)
    model = Sam3DObjectsModel(checkpoints=ckpts, ss_steps=2, slat_steps=2)
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    pointmap = np.zeros((32, 32, 3), dtype=np.float32)
    pointmap[..., 2] = 2.0

    live_after_unload: dict[str, int] = {}
    orig_unload = model._unload_stage

    def check_unload(stage_name: str) -> None:
        refs = [weakref.ref(mod) for mod in model._active_modules]
        orig_unload(stage_name)
        live_after_unload[stage_name] = sum(r() is not None for r in refs)

    with patch.object(model, "_unload_stage", side_effect=check_unload):
        model.predict(rgb, mask, pointmap, 30.0, torch.device("cpu"))

    assert live_after_unload == {"stage1": 0, "stage2": 0, "stage3": 0}
