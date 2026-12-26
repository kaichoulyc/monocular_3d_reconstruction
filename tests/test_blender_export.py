"""Unit and API tests for Blender hybrid scene export and importer script."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from splat_studio.scene_objects.blender_export import (
    BlenderExportOptions,
    blender_status,
    build_blend_file,
    export_combined_glb,
    find_blender_executable,
    launch_in_blender,
    main,
    render_blender_script,
    write_blender_script,
)


def _load_script_namespace(
    hybrid_dir: Path, options: BlenderExportOptions | None = None
) -> dict[str, Any]:
    src = render_blender_script(hybrid_dir, options)
    compile(src, "open_in_blender.py", "exec")
    ns: dict[str, Any] = {"__name__": "blender_script_test"}
    exec(src, ns)  # noqa: S102
    return ns


def _write_synthetic_3dgs_ply(
    path: Path,
    coords_cv: np.ndarray,
    dc_rgb: np.ndarray,
    opacities_logit: np.ndarray,
    log_scales: np.ndarray,
) -> Path:
    n = int(coords_cv.shape[0])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
        ]
    )
    recs = np.zeros(n, dtype=dtype)
    recs["x"], recs["y"], recs["z"] = (
        coords_cv[:, 0],
        coords_cv[:, 1],
        coords_cv[:, 2],
    )
    recs["f_dc_0"], recs["f_dc_1"], recs["f_dc_2"] = (
        dc_rgb[:, 0],
        dc_rgb[:, 1],
        dc_rgb[:, 2],
    )
    recs["opacity"] = opacities_logit
    recs["scale_0"], recs["scale_1"], recs["scale_2"] = (
        log_scales[:, 0],
        log_scales[:, 1],
        log_scales[:, 2],
    )
    path.write_bytes(header + recs.tobytes())
    return path


def _write_box_glb(path: Path, extents: tuple[float, float, float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.creation.box(extents=extents)
    raw = mesh.export(file_type="glb")
    assert isinstance(raw, (bytes, bytearray))
    path.write_bytes(bytes(raw))
    return path


def _make_hybrid_dir(root: Path, with_meshes: bool = True) -> Path:
    hdir = root / "hybrid"
    hdir.mkdir(parents=True, exist_ok=True)
    objects: list[dict[str, object]] = []
    instances: list[dict[str, object]] = []
    if with_meshes:
        _write_box_glb(hdir / "objects" / "car_00.glb", (2.0, 1.5, 4.0))
        _write_box_glb(hdir / "objects" / "hero_lantern.glb", (0.5, 0.8, 0.5))
        objects.append(
            {
                "id": "car_00",
                "label": "car",
                "glb_file": "objects/car_00.glb",
                "display": "mesh",
                "visible": True,
            }
        )
        instances.extend(
            [
                {
                    "id": "lantern_01",
                    "label": "lantern",
                    "hero_glb": "objects/hero_lantern.glb",
                    "position_gltf": [3.0, 2.5, -12.0],
                    "scale": [1.0, 2.0, 1.0],
                    "rotation_y": 0.5,
                    "display": "mesh",
                    "visible": True,
                },
                {
                    "id": "lantern_02",
                    "label": "lantern",
                    "hero_glb": "objects/hero_lantern.glb",
                    "position_gltf": [-4.0, 2.0, -10.0],
                    "scale": [1.0, 1.0, 1.0],
                    "rotation_y": 0.0,
                    "display": "off",
                    "visible": False,
                },
            ]
        )
    manifest = {
        "schema_version": 1,
        "camera": {
            "fov_y_deg": 45.0,
            "focal_px": 1000.0,
            "image_hw": [1000, 1600],
            "pivot_depth_m": 20.0,
        },
        "street_ply": "street_3dgs.ply",
        "fused_ply": None,
        "objects": objects,
        "instances": instances,
    }
    (hdir / "scene.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return hdir


def test_rendered_script_compiles_and_embeds_options(tmp_path: Path) -> None:
    hdir = _make_hybrid_dir(tmp_path)
    opts = BlenderExportOptions(
        shading="lit",
        include_splats=False,
        include_fused=True,
        max_splats=123_456,
        splat_mode="points",
        clear_scene=False,
    )
    ns = _load_script_namespace(hdir, opts)
    assert Path(ns["DEFAULT_HYBRID_DIR"]) == hdir.resolve()
    assert ns["DEFAULT_SHADING"] == "lit"
    assert ns["DEFAULT_INCLUDE_SPLATS"] is False
    assert ns["DEFAULT_INCLUDE_FUSED"] is True
    assert ns["DEFAULT_MAX_SPLATS"] == 123_456
    assert ns["DEFAULT_SPLAT_MODE"] == "points"
    assert ns["DEFAULT_CLEAR_SCENE"] is False


def test_script_coordinate_and_camera_helpers(tmp_path: Path) -> None:
    hdir = _make_hybrid_dir(tmp_path)
    ns = _load_script_namespace(hdir)

    assert ns["cv_to_blender"]([1.0, 2.0, 10.0]) == (1.0, 10.0, -2.0)
    assert ns["gltf_to_blender"]([1.0, 3.0, -10.0]) == (1.0, 10.0, 3.0)

    loc, scale, euler = ns["instance_transform_to_blender"](
        [2.0, 5.0, -15.0], [1.0, 2.0, 3.0], 0.75
    )
    assert loc == (2.0, 15.0, 5.0)
    assert scale == (1.0, 3.0, 2.0)
    assert euler == (0.0, 0.0, 0.75)

    lens_exact = ns["compute_camera_lens_mm"](1000.0, [1000, 1600], 45.0, 24.0)
    assert math.isclose(lens_exact, 24.0, rel_tol=1e-6)

    lens_fov = ns["compute_camera_lens_mm"](None, None, 90.0, 24.0)
    assert math.isclose(lens_fov, 12.0, rel_tol=1e-6)

    headlight_dir = ns["compute_beam_direction_blender"](
        {"kind": "headlight", "cone_yaw_deg": 0.0, "cone_pitch_deg": 0.0}
    )
    assert headlight_dir[1] < -0.9  # Points toward camera (-Y in Blender).
    assert headlight_dir[2] < 0.0  # Tilted slightly down (-Z in Blender).

    street_dir = ns["compute_beam_direction_blender"](
        {"kind": "streetlight", "cone_yaw_deg": 0.0, "cone_pitch_deg": 0.0}
    )
    assert math.isclose(street_dir[2], -1.0, abs_tol=1e-6)


def test_parse_3dgs_ply_filters_converts_and_caps(tmp_path: Path) -> None:
    hdir = _make_hybrid_dir(tmp_path)
    ns = _load_script_namespace(hdir)
    sh_c0 = 0.28209479177387814
    coords = np.array(
        [
            [1.0, 2.0, 10.0],  # kept (high opacity)
            [0.0, 0.0, 5.0],  # filtered (low opacity)
            [3.0, -1.0, 20.0],  # kept (largest radius)
            [float("nan"), 0.0, 1.0],  # filtered (non-finite)
        ],
        dtype=np.float32,
    )
    dc = np.array(
        [
            [(1.0 - 0.5) / sh_c0, (0.0 - 0.5) / sh_c0, (0.0 - 0.5) / sh_c0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    op = np.array([4.0, -6.0, 4.0, 4.0], dtype=np.float32)
    log_s = np.array(
        [
            [-4.0, -4.0, -4.0],
            [-3.0, -3.0, -3.0],
            [-2.0, -2.0, -2.0],
            [-3.0, -3.0, -3.0],
        ],
        dtype=np.float32,
    )
    ply_path = _write_synthetic_3dgs_ply(
        hdir / "street_3dgs.ply", coords, dc, op, log_s
    )

    pos_b, rgba, radii = ns["parse_3dgs_ply_to_blender_arrays"](
        ply_path, max_splats=10, min_opacity=0.05
    )
    assert pos_b.shape == (2, 3)
    assert rgba.shape == (2, 4)
    assert radii.shape == (2,)
    assert np.allclose(pos_b[0], [1.0, 10.0, -2.0])
    assert rgba[0, 0] > 0.99 and rgba[0, 1] < 0.01 and rgba[0, 2] < 0.01
    assert math.isclose(float(radii[0]), math.exp(-4.0), rel_tol=1e-4)

    pos_cap, _, _ = ns["parse_3dgs_ply_to_blender_arrays"](
        ply_path, max_splats=1, min_opacity=0.05
    )
    assert pos_cap.shape == (1, 3)
    assert np.allclose(pos_cap[0], [3.0, 20.0, 1.0])


def test_find_blender_executable_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bl = tmp_path / "blender.exe"
    fake_bl.write_bytes(b"stub")
    fake_other = tmp_path / "python.exe"
    fake_other.write_bytes(b"stub")

    monkeypatch.setenv("SPLAT_BLENDER_BIN", str(fake_bl))
    assert find_blender_executable() == fake_bl.resolve()
    st = blender_status()
    assert st.available is True
    assert st.executable == str(fake_bl.resolve())

    with pytest.raises(ValueError, match="Invalid Blender executable"):
        find_blender_executable(fake_other)

    bad_st = blender_status(fake_other)
    assert bad_st.available is False
    assert bad_st.detail is not None


def test_build_blend_and_launch_commands_mocked(tmp_path: Path) -> None:
    hdir = _make_hybrid_dir(tmp_path)
    fake_bl = tmp_path / "blender.exe"
    fake_bl.write_bytes(b"stub")
    out_blend = tmp_path / "out.blend"

    def _fake_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == str(fake_bl)
        assert "--background" in cmd
        assert "--factory-startup" in cmd
        assert "--save-blend" in cmd
        assert str(out_blend.resolve()) in cmd
        out_blend.write_bytes(b"BLENDER")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with patch(
        "splat_studio.scene_objects.blender_export.subprocess.run",
        side_effect=_fake_run,
    ):
        built = build_blend_file(hdir, out_blend=out_blend, blender_bin=fake_bl)
    assert built == out_blend.resolve()
    assert built.is_file()

    mock_popen = MagicMock()
    with patch(
        "splat_studio.scene_objects.blender_export.subprocess.Popen",
        mock_popen,
    ):
        script_path = launch_in_blender(hdir, blender_bin=fake_bl)
    assert script_path == hdir / "open_in_blender.py"
    assert mock_popen.called
    launched_cmd = mock_popen.call_args.args[0]
    assert launched_cmd[0] == str(fake_bl)
    assert "--python" in launched_cmd
    assert "--scene-dir" in launched_cmd


def test_export_combined_glb_includes_visible_and_skips_hidden(
    tmp_path: Path,
) -> None:
    hdir = _make_hybrid_dir(tmp_path, with_meshes=True)
    out_glb = export_combined_glb(hdir)
    assert out_glb == hdir / "hybrid_meshes.glb"
    loaded = trimesh.load(str(out_glb), force="scene")
    assert isinstance(loaded, trimesh.Scene)
    geom_names = list(loaded.graph.nodes_geometry)
    assert any(name.startswith("car_00") for name in geom_names)
    assert any(name.startswith("lantern_01") for name in geom_names)
    assert not any(name.startswith("lantern_02") for name in geom_names)

    lantern_node = next(n for n in geom_names if n.startswith("lantern_01"))
    tf, gkey = loaded.graph[lantern_node]
    verts = trimesh.transform_points(loaded.geometry[gkey].vertices, tf)
    center = verts.mean(axis=0)
    assert np.allclose(center, [3.0, 2.5, -12.0], atol=1e-4)


def test_cli_generates_script_and_combined_glb(tmp_path: Path) -> None:
    hdir = _make_hybrid_dir(tmp_path, with_meshes=True)
    custom_script = tmp_path / "custom_open.py"
    custom_glb = tmp_path / "packed.glb"
    rc = main(
        [
            str(hdir),
            "--output-script",
            str(custom_script),
            "--export-glb",
            str(custom_glb),
            "--shading",
            "lit",
        ]
    )
    assert rc == 0
    assert custom_script.is_file()
    assert custom_glb.is_file()
    assert 'DEFAULT_SHADING: str = "lit"' in custom_script.read_text(
        encoding="utf-8"
    )


def test_blender_api_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import splat_studio.server as srv

    autosave_root = tmp_path / "autosave"
    folder = autosave_root / "street-demo"
    _make_hybrid_dir(folder, with_meshes=True)
    monkeypatch.setenv("SPLAT_AUTOSAVE_DIR", str(autosave_root))

    with (
        patch(
            "splat_studio.scene_objects.blender_export.find_blender_executable",
            return_value=None,
        ),
        TestClient(srv.app) as client,
    ):
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        sdata = status_resp.json()
        assert "blender_available" in sdata
        assert "blender_detail" in sdata

        ref = "autosave:street-demo"
        bl_st = client.get(f"/api/scenes/{ref}/blender/status")
        assert bl_st.status_code == 200
        assert bl_st.json()["has_scene_json"] is True

        script_exp = client.post(
            f"/api/scenes/{ref}/blender/export",
            json={"action": "script", "shading": "lit"},
        )
        assert script_exp.status_code == 200
        assert script_exp.json()["action"] == "script"

        dl_script = client.get(f"/api/scenes/{ref}/blender/script")
        assert dl_script.status_code == 200
        assert "attachment" in dl_script.headers.get("content-disposition", "")
        assert "DEFAULT_SHADING" in dl_script.text

        glb_exp = client.post(
            f"/api/scenes/{ref}/blender/export",
            json={"action": "glb"},
        )
        assert glb_exp.status_code == 200
        dl_glb = client.get(f"/api/scenes/{ref}/blender/meshes.glb")
        assert dl_glb.status_code == 200
        assert dl_glb.content[:4] == b"glTF"

        launch_missing = client.post(
            f"/api/scenes/{ref}/blender/export",
            json={"action": "launch"},
        )
        assert launch_missing.status_code == 503

    fake_bl = tmp_path / "blender.exe"
    fake_bl.write_bytes(b"stub")
    fake_other = tmp_path / "cmd.exe"
    fake_other.write_bytes(b"stub")
    with TestClient(srv.app) as client:
        ref = "autosave:street-demo"
        bad_bin = client.post(
            f"/api/scenes/{ref}/blender/export",
            json={"action": "launch", "blender_path": str(fake_other)},
        )
        assert bad_bin.status_code == 400

        with patch(
            "splat_studio.scene_effects.routes.launch_in_blender",
            return_value=folder / "hybrid" / "open_in_blender.py",
        ) as mock_launch:
            ok_launch = client.post(
                f"/api/scenes/{ref}/blender/export",
                json={"action": "launch", "blender_path": str(fake_bl)},
            )
            assert ok_launch.status_code == 200
            assert ok_launch.json()["launched"] is True
            assert mock_launch.called

        def _fake_build(h: Path, _o: Any, _opts: Any, _exe: Path) -> Path:
            out = h / "hybrid_scene.blend"
            out.write_bytes(b"BLENDER")
            return out

        with patch(
            "splat_studio.scene_effects.routes.build_blend_file",
            side_effect=_fake_build,
        ):
            ok_blend = client.post(
                f"/api/scenes/{ref}/blender/export",
                json={"action": "build_blend", "blender_path": str(fake_bl)},
            )
            assert ok_blend.status_code == 200
            dl_blend = client.get(f"/api/scenes/{ref}/blender/blend")
            assert dl_blend.status_code == 200
            assert dl_blend.content == b"BLENDER"


def test_write_blender_script_requires_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="scene.json"):
        write_blender_script(tmp_path / "missing")
