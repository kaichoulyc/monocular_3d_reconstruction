"""Unit tests for Stage 1 far-sphere sky depth fix in gs_refine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from gs_refine.config import PreparedImage, RefineConfig
from gs_refine.geom import (
    LamaOutpainter,
    MogeGeometryModel,
    prepare_scene_geometry,
)
from gs_refine.init import build_sky_gaussians


class _SkyMoge(MogeGeometryModel):
    def predict_with_mask(
        self,
        rgb: NDArray[np.uint8],
        focal_px: float,
        device: torch.device,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        del focal_px, device
        h, w = rgb.shape[:2]
        pts = np.zeros((h, w, 3), dtype=np.float32)
        pts[..., 2] = 60.0  # Inverted near-sky depth bug simulation
        pts[h // 3 :, :, 2] = 120.0  # Distant rooftops behind bogus sky
        nrm = np.zeros((h, w, 3), dtype=np.float32)
        nrm[..., 2] = -1.0
        valid = np.ones((h, w), dtype=bool)
        valid[: h // 3, :] = False  # MoGe infinity sky mask
        return pts, nrm, valid

    def unload(self) -> None:
        return None


class _SkyLama(LamaOutpainter):
    def __init__(self, checkpoint: Path) -> None:
        super().__init__(checkpoint)

    def inpaint(
        self,
        rgb: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        device: torch.device,
    ) -> NDArray[np.uint8]:
        del device
        out = rgb.copy()
        out[mask > 0] = np.array([15, 25, 45], dtype=np.uint8)
        return out

    def unload(self) -> None:
        return None


def test_sky_layer_replaces_near_sky_with_far_sphere(tmp_path: Path) -> None:
    ckpt = tmp_path / "big-lama.pt"
    ckpt.write_bytes(b"ok")
    rgb = np.full((64, 64, 3), 30, dtype=np.uint8)
    rgb[:20, :] = np.array([10, 20, 40], dtype=np.uint8)
    prepared = PreparedImage(rgb=rgb, focal_px=120.0, orig_hw=(64, 64))
    cfg = RefineConfig(
        border_outpaint=False,
        lama_checkpoint=ckpt,
        sky_fill=True,
        sh_degree=0,
    )
    geom = prepare_scene_geometry(
        prepared,
        cfg,
        torch.device("cpu"),
        moge=_SkyMoge(),
        lama=_SkyLama(ckpt),
    )
    assert geom.sky_mask is not None
    assert geom.sky_points is not None
    # Broken near-depth sky pixels removed from foreground valid_mask
    assert not geom.valid_mask[:16, :].any()
    assert geom.valid_mask[32:, :].all()
    # Far-sphere sky sits strictly behind distant buildings (120m)
    assert float(geom.sky_points[..., 2].min()) > 250.0
    sky_g = build_sky_gaussians(geom, cfg, torch.device("cpu"))
    assert sky_g is not None
    assert int(sky_g.means.shape[0]) > 0
