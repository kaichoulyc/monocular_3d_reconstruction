"""Unit tests for non-destructive prop splat cutout and inpainting."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

from splat_studio.gaussians import Gaussians3D
from splat_studio.scene_objects.prop_inpaint import (
    STREET_BASE_PLY_NAME,
    STREET_PLY_NAME,
    CutoutInpaintRequest,
    _ActivePropEntry,
    _CameraProj,
    _PlyLiftInput,
    apply_prop_cutout_inpaint,
    cutout_street_splats,
    ensure_street_backup,
    lift_inpainted_hole_vertices,
    restore_street_from_backup,
    save_metric_gaussians_ply,
)


def _make_ply_verts(xyz: np.ndarray, *, sh_degree: int = 0) -> np.ndarray:
    k_rest = (sh_degree + 1) ** 2 - 1
    fields = ["x", "y", "z"]
    if sh_degree > 0:
        fields += ["nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(3)]
    if k_rest > 0:
        fields += [f"f_rest_{i}" for i in range(3 * k_rest)]
    fields += ["opacity", "scale_0", "scale_1", "scale_2"]
    fields += ["rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(len(xyz), dtype=[(f, "<f4") for f in fields])
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["rot_0"] = 1.0
    arr["opacity"] = 2.0
    arr["scale_0"] = -3.0
    arr["scale_1"] = -3.0
    arr["scale_2"] = -4.0
    return arr


def _write_ply(path: Path, verts: np.ndarray) -> None:
    el = PlyElement.describe(verts, "vertex")
    with path.open("wb") as handle:
        PlyData([el], text=False, byte_order="<").write(handle)


def _read_ply_count(path: Path) -> int:
    with path.open("rb") as handle:
        ply = PlyData.read(handle)
    return int(ply["vertex"].count)


def test_backup_and_restore_isolate_hardlink(tmp_path: Path) -> None:
    scene_ply = tmp_path / "scene.ply"
    hybrid_dir = tmp_path / "hybrid"
    hybrid_dir.mkdir()
    orig_verts = _make_ply_verts(
        np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 12.0]], dtype=np.float32)
    )
    _write_ply(scene_ply, orig_verts)
    street_ply = hybrid_dir / STREET_PLY_NAME
    try:
        street_ply.hardlink_to(scene_ply)
    except OSError:
        pytest.skip("Hardlinks unavailable on this filesystem.")
    scene_json = hybrid_dir / "scene.json"
    scene_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "street_splats": 2,
                "objects": [
                    {"id": "prop_a", "source": "prompt", "cutout_applied": True}
                ],
                "instances": [],
            }
        ),
        encoding="utf-8",
    )
    base_ply = ensure_street_backup(hybrid_dir)
    assert base_ply.name == STREET_BASE_PLY_NAME
    assert os.stat(base_ply).st_ino != os.stat(scene_ply).st_ino
    # Overwrite street via atomic temp replace (breaks hardlink)
    _write_ply(
        street_ply.with_suffix(".ply.tmp"),
        _make_ply_verts(np.array([[0.0, 0.0, 10.0]], dtype=np.float32)),
    )
    street_ply.with_suffix(".ply.tmp").replace(street_ply)
    assert _read_ply_count(scene_ply) == 2
    assert _read_ply_count(street_ply) == 1

    res = restore_street_from_backup(hybrid_dir)
    assert res.total_street_splats == 2
    assert res.street_rev == 1
    assert res.street_has_backup is True
    assert _read_ply_count(street_ply) == 2
    updated = json.loads(scene_json.read_text(encoding="utf-8"))
    assert updated["objects"][0]["cutout_applied"] is False


def test_cutout_street_splats_is_depth_gated_and_saves_fallback(
    tmp_path: Path,
) -> None:
    # Center pixel projects to (0, 0, z)
    xyz = np.array(
        [
            [0.0, 0.0, 10.0],  # FG prop at 10m -> REMOVE
            [0.0, 0.0, 80.0],  # Deep BG behind prop -> KEEP
            [5.0, 0.0, 10.0],  # Outside mask -> KEEP
        ],
        dtype=np.float32,
    )
    verts = _make_ply_verts(xyz, sh_degree=0)
    mask = np.zeros((64, 64), dtype=bool)
    mask[28:36, 28:36] = True
    fg_z = np.full((64, 64), 10.0, dtype=np.float32)
    entry: dict[str, object] = {"id": "prop_bench_000", "source": "prompt"}
    active = [_ActivePropEntry(entry, "prop_bench_000", mask, mask)]
    proj = _CameraProj(focal_px=64.0, img_h=64, img_w=64)
    stats = cutout_street_splats(verts, proj, fg_z, active, tmp_path)
    assert stats.removed_count == 1
    assert int(stats.kept_verts.shape[0]) == 2
    assert np.allclose(stats.kept_verts["z"], [80.0, 10.0])
    assert stats.fallback_splats["prop_bench_000"] == (
        "objects/prop_bench_000_splat.ply"
    )
    assert (tmp_path / "objects/prop_bench_000_splat.ply").is_file()


@pytest.mark.parametrize("sh_degree", [0, 3])
def test_lift_inpainted_hole_vertices_matches_schema(sh_degree: int) -> None:
    tmpl = _make_ply_verts(
        np.array([[0.0, 0.0, 10.0]], dtype=np.float32), sh_degree=sh_degree
    )
    pts = np.zeros((8, 8, 3), dtype=np.float32)
    pts[..., 2] = 15.0
    nrm = np.zeros((8, 8, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    lifted = lift_inpainted_hole_vertices(
        _PlyLiftInput(tmpl.dtype, pts, nrm, rgb, mask, focal_px=64.0)
    )
    assert lifted.dtype == tmpl.dtype
    assert int(lifted.shape[0]) == 16
    assert np.all(np.isfinite(lifted["x"]))
    assert np.all(np.isfinite(lifted["opacity"]))
    if sh_degree == 3:
        assert lifted.dtype.names is not None
        assert "f_rest_44" in lifted.dtype.names
        assert np.all(lifted["f_rest_44"] == 0.0)


def test_apply_prop_cutout_inpaint_end_to_end_mocked(tmp_path: Path) -> None:
    src = tmp_path / "source.png"
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(src)
    hybrid = tmp_path / "hybrid"
    (hybrid / "prop_masks").mkdir(parents=True)
    m = np.zeros((64, 64), dtype=np.uint8)
    m[28:36, 28:36] = 255
    Image.fromarray(m, mode="L").save(hybrid / "prop_masks/prop_a.png")
    verts = _make_ply_verts(
        np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 80.0]], dtype=np.float32),
        sh_degree=3,
    )
    _write_ply(hybrid / STREET_PLY_NAME, verts)
    manifest = {
        "schema_version": 1,
        "camera": {"focal_px": 64.0, "image_hw": [64, 64]},
        "street_ply": STREET_PLY_NAME,
        "street_splats": 2,
        "objects": [],
        "instances": [
            {
                "id": "prop_a",
                "label": "lantern",
                "source": "prompt",
                "mask_file": "prop_masks/prop_a.png",
                "visible": True,
                "display": "mesh",
            }
        ],
    }
    (hybrid / "scene.json").write_text(json.dumps(manifest), encoding="utf-8")
    pts = np.zeros((64, 64, 3), dtype=np.float32)
    pts[..., 2] = 10.0
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 2] = -1.0

    mock_lama = MagicMock(return_value=rgb)
    mock_moge = MagicMock(return_value=(pts, nrm))
    with (
        patch(
            "splat_studio.scene_objects.prop_inpaint._inpaint_with_lama",
            mock_lama,
        ),
        patch(
            "splat_studio.scene_objects.prop_inpaint._predict_moge_pair",
            mock_moge,
        ),
    ):
        res = apply_prop_cutout_inpaint(
            CutoutInpaintRequest(
                source_path=src,
                hybrid_dir=hybrid,
                device=torch.device("cpu"),
                focal_px=64.0,
                dilate_px=1,
            )
        )
    assert res.cutout_ids == ("prop_a",)
    assert res.removed_splats == 1
    assert res.added_splats > 0
    assert res.street_has_backup is True
    assert res.street_rev == 1
    assert (hybrid / STREET_BASE_PLY_NAME).is_file()
    updated = json.loads((hybrid / "scene.json").read_text(encoding="utf-8"))
    assert updated["instances"][0]["cutout_applied"] is True
    assert updated["instances"][0]["splat_file"] == "objects/prop_a_splat.ply"


def test_save_metric_gaussians_ply(tmp_path: Path) -> None:
    gs = Gaussians3D(
        mean_vectors=torch.tensor([[[0.0, 0.0, 5.0], [1.0, -1.0, 8.0]]]),
        singular_values=torch.tensor([[[0.1, 0.1, 0.05], [0.2, 0.2, 0.1]]]),
        quaternions=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]
        ),
        colors=torch.tensor([[[0.5, 0.2, 0.1], [0.9, 0.9, 0.9]]]),
        opacities=torch.tensor([[0.9, 0.8]]),
    )
    out = tmp_path / "obj.ply"
    count = save_metric_gaussians_ply(gs, out)
    assert count == 2
    assert _read_ply_count(out) == 2
