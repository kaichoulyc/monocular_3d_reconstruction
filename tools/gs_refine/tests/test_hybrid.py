"""Unit tests for hybrid dual export (--hybrid-dir) in gs_refine."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import trimesh
from PIL import Image

from gs_refine.cli import parse_args
from gs_refine.config import GaussianParams, GeometryData, RefineConfig
from gs_refine.objects import (
    BUNDLE_SCHEMA_VERSION,
    HybridExportRequest,
    export_hybrid_scene_bundle,
    load_objects_gaussians,
    run_auto_objects_extractor,
)
from gs_refine.optimize import RasterizeRequest, run_warm_fit


def _write_mesh_bundle(bundle_dir: Path, size: int = 32) -> None:
    (bundle_dir / "masks").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "objects").mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    Image.fromarray(mask).save(bundle_dir / "masks" / "obj_00_car.png")
    payload = {
        "means": torch.tensor([[0.0, 0.0, 5.0]] * 6, dtype=torch.float32),
        "quats_wxyz": torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * 6, dtype=torch.float32
        ),
        "scales": torch.full((6, 3), 0.1, dtype=torch.float32),
        "opacities": torch.full((6,), 0.9, dtype=torch.float32),
        "colors_linear": torch.full((6, 3), 0.25, dtype=torch.float32),
        "front_mask": torch.tensor([True, True, True, False, False, False]),
    }
    torch.save(payload, bundle_dir / "objects" / "obj_00_car.pt")
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    box.vertices = box.vertices + np.array([0.0, 0.0, -5.0])
    vcols = np.full((len(box.vertices), 4), [200, 100, 50, 255], dtype=np.uint8)
    box.visual = trimesh.visual.ColorVisuals(mesh=box, vertex_colors=vcols)
    box.visual.material = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
        doubleSided=True
    )
    (bundle_dir / "objects" / "obj_00_car.glb").write_bytes(
        bytes(box.export(file_type="glb"))
    )
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "image_hw": [size, size],
        "focal_px": float(size),
        "moge_version": 3,
        "objects": [
            {
                "id": "obj_00_car",
                "label": "car",
                "score": 0.95,
                "mask_file": "masks/obj_00_car.png",
                "splat_file": "objects/obj_00_car.pt",
                "mesh_file": "objects/obj_00_car.glb",
                "median_depth_m": 5.0,
                "bbox_xyxy": [8, 8, 24, 24],
                "splat_count": 6,
                "front_splat_count": 3,
                "occluder_ids": [],
            }
        ],
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_cli_hybrid_dir_and_export_meshes_flag(tmp_path: Path) -> None:
    """Verify --hybrid-dir parses and passes UV PNG flags to extractor."""
    hybrid_dir = tmp_path / "hybrid"
    _, _, cfg = parse_args(
        [
            "photo.jpg",
            "--auto-objects",
            "--hybrid-dir",
            str(hybrid_dir),
            "--mesh-tex-size",
            "1024",
            "--max-mesh-faces",
            "40000",
        ]
    )
    assert cfg.hybrid_dir == hybrid_dir
    assert cfg.max_splats == 1_000_000
    assert cfg.mesh_tex_size == 1024
    assert cfg.max_mesh_faces == 40_000

    with patch("gs_refine.objects.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        run_auto_objects_extractor(Path("photo.jpg"), tmp_path / "bundle", cfg)
    called_cmd = mock_run.call_args.args[0]
    assert "--export-meshes" in called_cmd
    assert "--mesh-tex-size" in called_cmd and "1024" in called_cmd
    assert "--max-mesh-faces" in called_cmd and "40000" in called_cmd


def test_scale_glb_preserves_png_uv_normal_and_unlit() -> None:
    """Lossless GLB scaling preserves PNG bytes, UVs, normals, and unlit."""
    from gs_refine.objects import _scale_glb_positions_lossless

    verts = np.array(
        [[0.0, 0.0, -5.0], [1.0, 0.0, -5.0], [0.0, 1.0, -5.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uv = np.array([[0.1, 0.2], [0.9, 0.2], [0.1, 0.8]], dtype=np.float32)
    tex_arr = np.full((16, 16, 3), [12, 134, 245], dtype=np.uint8)
    tex_img = Image.fromarray(tex_arr, mode="RGB")
    mat = trimesh.visual.material.PBRMaterial(  # type: ignore[no-untyped-call]
        baseColorTexture=tex_img,
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    vis = trimesh.visual.TextureVisuals(uv=uv, material=mat)  # type: ignore[no-untyped-call]
    tm = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=np.array([[0, 0, 1]] * 3, dtype=np.float32),
        visual=vis,
        process=False,
    )
    raw_export = tm.export(file_type="glb")
    assert isinstance(raw_export, (bytes, bytearray))
    raw0 = bytes(raw_export)
    j0_len, _ = struct.unpack_from("<II", raw0, 12)
    g0 = json.loads(raw0[20 : 20 + j0_len].decode("utf-8"))
    g0["extensionsUsed"] = ["KHR_materials_unlit"]
    g0["materials"][0]["extensions"] = {"KHR_materials_unlit": {}}
    j0_pad = json.dumps(g0, separators=(",", ":")).encode("utf-8")
    j0_pad += b" " * ((4 - len(j0_pad) % 4) % 4)
    b0 = raw0[20 + j0_len :]
    hdr0 = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j0_pad) + len(b0))
    glb_in = hdr0 + struct.pack("<II", len(j0_pad), 0x4E4F534A) + j0_pad + b0

    glb_out = _scale_glb_positions_lossless(glb_in, 2.0)
    j1_len, _ = struct.unpack_from("<II", glb_out, 12)
    g1 = json.loads(glb_out[20 : 20 + j1_len].decode("utf-8"))
    assert "KHR_materials_unlit" in g1["extensionsUsed"]
    assert "KHR_materials_unlit" in g1["materials"][0]["extensions"]
    attrs = g1["meshes"][0]["primitives"][0]["attributes"]
    assert {"POSITION", "NORMAL", "TEXCOORD_0"}.issubset(attrs.keys())

    # Verify embedded PNG bytes are bit-identical before and after scaling.
    def _extract_png(buf: bytes, gltf: dict[str, object], jlen: int) -> bytes:
        base = 20 + jlen + 8
        imgs = gltf["images"]
        assert isinstance(imgs, list)
        bvs = gltf["bufferViews"]
        assert isinstance(bvs, list)
        bv = bvs[int(imgs[0]["bufferView"])]
        off = base + int(bv["byteOffset"])
        return buf[off : off + int(bv["byteLength"])]

    assert _extract_png(glb_in, g0, len(j0_pad)) == _extract_png(
        glb_out, g1, j1_len
    )


def test_export_hybrid_scene_bundle_scales_glb_and_writes_scene_json(
    tmp_path: Path,
) -> None:
    """Verify hybrid export writes street PLY, scaled GLB, and scene.json."""
    bundle_dir = tmp_path / "bundle"
    _write_mesh_bundle(bundle_dir, size=32)
    moge2_depth = np.full((16, 16), 10.0, dtype=np.float32)
    cfg = RefineConfig(sh_degree=0, hybrid_dir=tmp_path / "hybrid")
    loaded = load_objects_gaussians(
        bundle_dir, moge2_depth, (16, 16), cfg, torch.device("cpu")
    )
    assert len(loaded.object_mesh_entries) == 1
    assert abs(loaded.object_mesh_entries[0].depth_scale - 2.0) < 1e-4

    fused_ply = tmp_path / "fused.ply"
    fused_ply.write_bytes(b"ply-stub")
    street_params = GaussianParams(
        means=torch.tensor([[0.0, 0.0, 10.0]], dtype=torch.float32),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        log_scales=torch.tensor([[-2.0, -2.0, -2.0]], dtype=torch.float32),
        opacity_logits=torch.tensor([2.0], dtype=torch.float32),
        sh0=torch.zeros((1, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((1, 0, 3), dtype=torch.float32),
    )
    pts = np.zeros((16, 16, 3), dtype=np.float32)
    pts[..., 2] = 10.0
    geom = GeometryData(
        rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        points_3d=pts,
        normals=np.zeros((16, 16, 3), dtype=np.float32),
        valid_mask=np.ones((16, 16), dtype=bool),
        source_mask=np.ones((16, 16), dtype=bool),
        focal_px=32.0,
        pad=0,
    )
    scene_json = export_hybrid_scene_bundle(
        HybridExportRequest(
            hybrid_dir=tmp_path / "hybrid",
            street_params=street_params,
            fused_ply=fused_ply,
            bundle=loaded,
            geom=geom,
            config=cfg,
            pivot_depth_m=10.0,
            obj_params_by_id={"obj_00_car": street_params},
        )
    )
    data = json.loads(scene_json.read_text(encoding="utf-8"))
    assert data["street_ply"] == "street_3dgs.ply"
    assert data["fused_ply"] == "fused_3dgs.ply"
    assert data["objects"][0]["splat_file"] == "objects/obj_00_car_splat.ply"
    assert (tmp_path / "hybrid" / "objects" / "obj_00_car_splat.ply").is_file()
    assert (tmp_path / "hybrid" / "street_3dgs.ply").is_file()
    assert (tmp_path / "hybrid" / "fused_3dgs.ply").is_file()
    scaled_glb = tmp_path / "hybrid" / "objects" / "obj_00_car.glb"
    raw = scaled_glb.read_bytes()
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    assert "COLOR_0" in attrs
    assert gltf["materials"][0]["doubleSided"] is True
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    assert bin_type == 0x004E4942
    acc = gltf["accessors"][attrs["POSITION"]]
    bv = gltf["bufferViews"][acc["bufferView"]]
    start = (
        bin_off
        + 8
        + int(bv.get("byteOffset", 0))
        + int(acc.get("byteOffset", 0))
    )
    verts = np.frombuffer(
        raw, dtype="<f4", count=int(acc["count"]) * 3, offset=start
    ).reshape(-1, 3)
    assert abs(float(verts[:, 2].mean()) - (-10.0)) < 0.05


def test_run_warm_fit_preserve_indices() -> None:
    """Verify preserve_indices=True keeps splat count identical."""
    params = GaussianParams(
        means=torch.tensor(
            [[0.0, 0.0, 5.0], [0.5, 0.0, 5.0]], dtype=torch.float32
        ),
        quats=torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        ),
        log_scales=torch.full((2, 3), -2.0, dtype=torch.float32),
        opacity_logits=torch.zeros((2,), dtype=torch.float32),
        sh0=torch.zeros((2, 1, 3), dtype=torch.float32),
        sh_n=torch.zeros((2, 0, 3), dtype=torch.float32),
    )
    pts = np.zeros((8, 8, 3), dtype=np.float32)
    pts[..., 2] = 5.0
    geom = GeometryData(
        rgb=np.full((8, 8, 3), 128, dtype=np.uint8),
        points_3d=pts,
        normals=np.zeros((8, 8, 3), dtype=np.float32),
        valid_mask=np.ones((8, 8), dtype=bool),
        source_mask=np.ones((8, 8), dtype=bool),
        focal_px=8.0,
        pad=0,
    )

    def _toy_raster(
        request: RasterizeRequest,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        val = (request.params.means.sum() + request.params.sh0.sum()) * 0.01
        return (
            val.expand(request.height, request.width, 3),
            torch.full((request.height, request.width), 5.0),
            torch.ones((request.height, request.width)),
        )

    out, _ = run_warm_fit(
        params,
        geom,
        RefineConfig(sh_degree=0, warm_steps=2),
        rasterizer=_toy_raster,
        preserve_indices=True,
    )
    assert out.means.shape == (2, 3)
