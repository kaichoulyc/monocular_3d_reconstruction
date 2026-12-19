"""Unit tests for SPV1 binary viewer packing and /api/jobs/{id}/viewer."""

from __future__ import annotations

import io
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from plyfile import PlyData, PlyElement

from splat_studio import server
from splat_studio.gaussians import (
    Gaussians3D,
    rotation_matrices_from_quaternions,
    unproject_gaussians,
)
from splat_studio.layered.pipeline import FullSceneRequest, LayeredRunner
from splat_studio.viewer_pack import (
    SPV1_FLAG_ANTIALIASED,
    SPV1_FLAG_METRIC,
    SPV1_HEADER_BYTES,
    SPV1_MAGIC,
    SPV1_TEX_WIDTH,
    SPV1_VERSION,
    Spv1PackOptions,
    decode_smallest_three_quats,
    encode_smallest_three_quats,
    pack_full_sh_ply_to_spv1,
    pack_gaussians_to_spv1,
)

_SH_C0 = math.sqrt(1.0 / (4.0 * math.pi))
_HEADER_FMT = "<4sIIIIIf3fII4I"


def _parse_spv1(data: bytes) -> dict[str, Any]:
    assert len(data) >= SPV1_HEADER_BYTES
    vals = struct.unpack(_HEADER_FMT, data[:SPV1_HEADER_BYTES])
    magic, ver, count, sh_deg, flags, _, ewa, s1, s2, s3, tw, th = vals[:12]
    assert magic == SPV1_MAGIC
    assert ver == SPV1_VERSION
    assert tw == SPV1_TEX_WIDTH
    texels = tw * th
    expected = SPV1_HEADER_BYTES + texels * 16 * (2 + sh_deg)
    assert len(data) == expected
    pos = np.frombuffer(
        data, dtype="<f4", count=texels * 4, offset=SPV1_HEADER_BYTES
    ).reshape(texels, 4)
    geom_off = SPV1_HEADER_BYTES + texels * 16
    geom = np.frombuffer(
        data, dtype="<u4", count=texels * 4, offset=geom_off
    ).reshape(texels, 4)
    sh_tex: list[np.ndarray] = []
    for idx in range(sh_deg):
        off = geom_off + (idx + 1) * texels * 16
        arr = np.frombuffer(
            data, dtype=np.uint8, count=texels * 16, offset=off
        ).reshape(texels, 16)
        sh_tex.append(arr)
    return {
        "count": count,
        "sh_degree": sh_deg,
        "flags": flags,
        "ewa_filter": ewa,
        "sh_scales": (s1, s2, s3),
        "tex_height": th,
        "pos": pos,
        "geom": geom,
        "sh_tex": sh_tex,
    }


def _write_sh_ply(
    path: Path,
    xyz: np.ndarray,
    sh_rest_basis: np.ndarray | None,
    log_scales: np.ndarray,
    opac: np.ndarray,
) -> None:
    n = len(xyz)
    k_rest = 0 if sh_rest_basis is None else int(sh_rest_basis.shape[1])
    fields = (
        ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(k_rest * 3)]
        + ["opacity", "scale_0", "scale_1", "scale_2"]
        + ["rot_0", "rot_1", "rot_2", "rot_3"]
    )
    arr = np.zeros(n, dtype=[(name, "f4") for name in fields])
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    dc = (np.full((n, 3), 0.6, dtype=np.float32) - 0.5) / _SH_C0
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = dc[:, 0], dc[:, 1], dc[:, 2]
    if sh_rest_basis is not None:
        # Serialize channel-major [R_0..R_{k-1}, G_0..G_{k-1}, B_0..B_{k-1}].
        chan_major = sh_rest_basis.transpose(0, 2, 1).reshape(n, k_rest * 3)
        for i in range(k_rest * 3):
            arr[f"f_rest_{i}"] = chan_major[:, i]
    clamped = np.clip(opac, 1e-5, 1.0 - 1e-5)
    arr["opacity"] = np.log(clamped / (1.0 - clamped))
    arr["scale_0"] = log_scales[:, 0]
    arr["scale_1"] = log_scales[:, 1]
    arr["scale_2"] = log_scales[:, 2]
    arr["rot_0"] = 1.0
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def test_smallest_three_quaternion_round_trip() -> None:
    """Verify smallest-3 packing keeps rotation error below 3e-3."""
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((1000, 4)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    packed = encode_smallest_three_quats(raw)
    decoded = decode_smallest_three_quats(packed)
    rot_orig = rotation_matrices_from_quaternions(torch.from_numpy(raw))
    rot_dec = rotation_matrices_from_quaternions(torch.from_numpy(decoded))
    max_err = float((rot_orig - rot_dec).abs().max())
    assert max_err < 3e-3


@pytest.mark.parametrize("sh_degree,k_rest", [(0, 0), (1, 3), (2, 8), (3, 15)])
def test_pack_full_sh_ply_to_spv1_all_degrees(
    tmp_path: Path,
    sh_degree: int,
    k_rest: int,
) -> None:
    """Verify SPV1 header, f16 log-scales, and SH channel transpose."""
    rng = np.random.default_rng(100 + sh_degree)
    n = 12
    xyz = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, n),
            rng.uniform(-1.0, 1.0, n),
            rng.uniform(2.0, 10.0, n),
        ]
    ).astype(np.float32)
    log_scales = rng.uniform(-6.0, -1.0, (n, 3)).astype(np.float32)
    opac = rng.uniform(0.2, 0.95, n).astype(np.float32)
    sh_basis = (
        rng.uniform(-0.4, 0.4, (n, k_rest, 3)).astype(np.float32)
        if k_rest > 0
        else None
    )
    ply_path = tmp_path / f"deg{sh_degree}.ply"
    spv1_path = tmp_path / f"deg{sh_degree}.spv1"
    _write_sh_ply(ply_path, xyz, sh_basis, log_scales, opac)

    meta = pack_full_sh_ply_to_spv1(ply_path, spv1_path, limit=100)
    assert meta["splats"] == n
    assert meta["sh_degree"] == sh_degree
    assert meta["antialiased"] is True
    parsed = _parse_spv1(spv1_path.read_bytes())
    assert parsed["flags"] == (SPV1_FLAG_ANTIALIASED | SPV1_FLAG_METRIC)
    assert abs(float(parsed["ewa_filter"]) - 0.3) < 1e-6
    np.testing.assert_allclose(parsed["pos"][:n, :3], xyz, atol=1e-6)
    np.testing.assert_allclose(parsed["pos"][:n, 3], opac, atol=1e-6)

    f16_vals = (
        parsed["geom"][:n, :3].view("<f2").reshape(n, 6).astype(np.float32)
    )
    np.testing.assert_allclose(f16_vals[:, :3], log_scales, atol=1e-2)
    np.testing.assert_allclose(f16_vals[:, 3:], 0.6, atol=1e-2)

    if sh_basis is not None:
        raw_bytes = np.concatenate(parsed["sh_tex"], axis=1)[:n, : k_rest * 3]
        norm = (raw_bytes.astype(np.float32) - 128.0) / 127.0
        rec = norm.reshape(n, k_rest, 3)
        band_slices = ((0, 3), (3, 8), (8, 15))
        for b_idx in range(sh_degree):
            s_idx, e_idx = band_slices[b_idx]
            scale = float(parsed["sh_scales"][b_idx])
            np.testing.assert_allclose(
                rec[:, s_idx:e_idx, :] * scale,
                sh_basis[:, s_idx:e_idx, :],
                atol=0.01,
            )


def test_pack_full_sh_ply_importance_capping(tmp_path: Path) -> None:
    """Verify capping prefers prominent close splats over tiny far ones."""
    xyz = np.array(
        [[0.0, 0.0, 2.0], [0.0, 0.0, 50.0], [0.5, 0.0, 3.0]], dtype=np.float32
    )
    log_scales = np.array(
        [[-2.0, -2.0, -2.0], [-6.0, -6.0, -6.0], [-2.5, -2.5, -2.5]],
        dtype=np.float32,
    )
    opac = np.array([0.8, 0.9, 0.8], dtype=np.float32)
    ply_path = tmp_path / "cap.ply"
    spv1_path = tmp_path / "cap.spv1"
    _write_sh_ply(ply_path, xyz, None, log_scales, opac)

    meta = pack_full_sh_ply_to_spv1(ply_path, spv1_path, limit=2)
    assert meta["splats"] == 2
    parsed = _parse_spv1(spv1_path.read_bytes())
    kept_z = set(np.round(parsed["pos"][:2, 2], 1).tolist())
    assert kept_z == {2.0, 3.0}


def test_pack_gaussians_to_spv1_metric_unprojection(
    tmp_path: Path,
) -> None:
    """Verify NDC->metric unprojection and SPV1 limit capping."""
    focal = 400.0
    height, width = 200, 400
    means = torch.tensor(
        [[[0.5, -0.25, 2.0], [0.0, 0.0, 4.0], [-0.5, 0.5, 8.0]]],
        dtype=torch.float32,
    )
    scales = torch.full((1, 3, 3), 0.05, dtype=torch.float32)
    quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3], dtype=torch.float32)
    colors = torch.tensor(
        [[[0.2, 0.5, 0.8], [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    opac = torch.tensor([[[0.9, 0.7, 0.8]]], dtype=torch.float32)
    g = Gaussians3D(means, scales, quats, colors, opac)

    intr = torch.tensor(
        [
            [focal, 0.0, width * 0.5, 0.0],
            [0.0, focal, height * 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    expected_xyz = (
        unproject_gaussians(g, torch.eye(4), intr, (width, height))
        .mean_vectors[0]
        .numpy()
    )

    out = tmp_path / "full.spv1"
    meta = pack_gaussians_to_spv1(
        g,
        out,
        (focal, (height, width)),
        options=Spv1PackOptions(limit=3, ewa_filter=0.15, antialiased=True),
    )
    assert meta["splats"] == 3
    parsed = _parse_spv1(out.read_bytes())
    assert parsed["count"] == 3
    assert abs(float(parsed["ewa_filter"]) - 0.15) < 1e-6
    np.testing.assert_allclose(parsed["pos"][:3, :3], expected_xyz, atol=1e-5)

    out_cap = tmp_path / "capped.spv1"
    meta_cap = pack_gaussians_to_spv1(
        g,
        out_cap,
        (focal, (height, width)),
        options=Spv1PackOptions(limit=2, ewa_filter=0.15, antialiased=True),
    )
    assert meta_cap["splats"] == 2
    parsed_cap = _parse_spv1(out_cap.read_bytes())
    assert parsed_cap["count"] == 2


def test_server_viewer_endpoint_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/jobs/{id}/viewer serves SPV1 and DELETE cleans it up."""

    def _fake_full(
        self: LayeredRunner, req: FullSceneRequest
    ) -> dict[str, Any]:
        del self
        req.splat_out.write_bytes(b"\x00" * 32)
        req.splat_out.with_suffix(".spv1").write_bytes(
            SPV1_MAGIC + b"\x01" * 60
        )
        return {
            "splats": 1,
            "predicted": 1,
            "depth": 5.0,
            "width": 16,
            "height": 16,
            "focal": 20.0,
            "sh_degree": 3,
            "antialiased": True,
            "ewa_filter": 0.3,
            "backend": "gs_refine",
            "mode": "full",
            "timings": {"geometry": 0.1, "pack": 0.1},
        }

    monkeypatch.setattr(LayeredRunner, "reconstruct_full", _fake_full)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 90, 100)).save(buf, format="PNG")
    with TestClient(server.app) as client:
        resp = client.post(
            "/api/jobs?mode=full&quality=fast",
            content=buf.getvalue(),
            headers={"content-type": "image/png"},
        )
        assert resp.status_code == 202
        jid = resp.json()["id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            js = client.get(f"/api/jobs/{jid}").json()
            if js["phase"] in {"ready", "error"}:
                break
            time.sleep(0.02)
        assert js["phase"] == "ready"
        assert js["scene"]["viewer_url"] == f"/api/jobs/{jid}/viewer"

        vr = client.get(js["scene"]["viewer_url"])
        assert vr.status_code == 200
        assert vr.content.startswith(SPV1_MAGIC)

        dr = client.delete(f"/api/jobs/{jid}")
        assert dr.status_code == 200
        assert client.get(f"/api/jobs/{jid}/viewer").status_code == 404


def test_import_ply_to_spv1_embedded_mono_world_and_invalid(
    tmp_path: Path,
) -> None:
    """Verify embedded-intrinsic, telephoto monocular, world, and invalid."""
    from splat_studio.viewer_pack import import_ply_to_spv1

    # 1. Embedded Splat Studio intrinsic + image_size metadata.
    n = 10
    xyz = np.column_stack(
        [
            np.linspace(-0.5, 0.5, n),
            np.linspace(-0.2, 0.2, n),
            np.linspace(2.0, 5.0, n),
        ]
    ).astype(np.float32)
    emb_ply = tmp_path / "embedded.ply"
    _write_sh_ply(
        emb_ply, xyz, None, np.full((n, 3), -3.0, np.float32), np.full(n, 0.8)
    )
    data = PlyData.read(str(emb_ply))
    intr = np.array(
        [750.0, 0.0, 400.0, 0.0, 750.0, 300.0, 0.0, 0.0, 1.0], dtype="f4"
    )
    size = np.array([800, 600], dtype="u4")
    el_intr = PlyElement.describe(
        np.array([(v,) for v in intr], dtype=[("intrinsic", "f4")]),
        "intrinsic",
    )
    el_size = PlyElement.describe(
        np.array([(v,) for v in size], dtype=[("image_size", "u4")]),
        "image_size",
    )
    emb_out = tmp_path / "embedded_meta.ply"
    PlyData([data["vertex"], el_intr, el_size], text=False).write(str(emb_out))
    emb_meta = import_ply_to_spv1(emb_out, tmp_path / "embedded.spv1")
    assert emb_meta["width"] == 800
    assert emb_meta["height"] == 600
    assert abs(float(emb_meta["focal"]) - 750.0) < 1e-4  # type: ignore[arg-type]
    assert emb_meta["default_camera_mode"] == "framed"

    # 2. Telephoto monocular SH-3 PLY without intrinsic element.
    rng = np.random.default_rng(7)
    tele_xyz = np.column_stack(
        [
            rng.uniform(-4.0, 4.0, 50),
            rng.uniform(-5.0, 5.0, 50),
            rng.uniform(40.0, 50.0, 50),
        ]
    ).astype(np.float32)
    sh3 = rng.uniform(-0.2, 0.2, (50, 15, 3)).astype(np.float32)
    tele_ply = tmp_path / "tele.ply"
    _write_sh_ply(
        tele_ply,
        tele_xyz,
        sh3,
        np.full((50, 3), -2.5, np.float32),
        np.full(50, 0.85, np.float32),
    )
    tele_meta = import_ply_to_spv1(tele_ply, tmp_path / "tele.spv1")
    assert tele_meta["sh_degree"] == 3
    assert tele_meta["default_camera_mode"] == "framed"
    assert float(tele_meta["focal"]) > 2000.0  # type: ignore[arg-type]

    # 3. World-space PLY with negative Z -> Free 3D mode keeping all splats.
    world_xyz = np.array(
        [
            [-2.0, 0.0, -3.0],
            [2.0, 0.0, -1.0],
            [0.0, 1.0, 3.0],
            [0.0, -1.0, 1.0],
        ],
        dtype=np.float32,
    )
    world_ply = tmp_path / "world.ply"
    _write_sh_ply(
        world_ply,
        world_xyz,
        None,
        np.full((4, 3), -2.0, np.float32),
        np.full(4, 0.9, np.float32),
    )
    world_meta = import_ply_to_spv1(world_ply, tmp_path / "world.spv1")
    assert world_meta["splats"] == 4
    assert world_meta["default_camera_mode"] == "free"
    assert float(world_meta["orbit_distance"]) > 0.5  # type: ignore[arg-type]

    # 4. Invalid non-3DGS PLY raises ValueError.
    bad_ply = tmp_path / "bad.ply"
    bad_arr = np.zeros(3, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    PlyData([PlyElement.describe(bad_arr, "vertex")], text=False).write(
        str(bad_ply)
    )
    with pytest.raises(ValueError):
        import_ply_to_spv1(bad_ply, tmp_path / "bad.spv1")


def test_server_import_ply_splat_spv1_and_cleanup(tmp_path: Path) -> None:
    """Verify POST /api/scenes/import supports .ply/.splat/.spv1 and errors."""
    xyz = np.array([[0.0, 0.0, 3.0], [0.5, 0.0, 4.0]], dtype=np.float32)
    ply_path = tmp_path / "in.ply"
    _write_sh_ply(
        ply_path,
        xyz,
        None,
        np.full((2, 3), -2.0, np.float32),
        np.full(2, 0.8, np.float32),
    )
    spv1_path = tmp_path / "in.spv1"
    from splat_studio.viewer_pack import import_ply_to_spv1

    import_ply_to_spv1(ply_path, spv1_path)
    splat_bytes = np.zeros((2, 32), dtype=np.uint8)
    splat_bytes[:, :12].view("<f4").reshape(2, 3)[:] = xyz
    splat_bytes[:, 27] = 200

    with TestClient(server.app) as client:
        bad = client.post(
            "/api/scenes/import?filename=notes.txt", content=b"hello"
        )
        assert bad.status_code == 400

        r_ply = client.post(
            "/api/scenes/import?filename=export.ply",
            content=ply_path.read_bytes(),
        )
        assert r_ply.status_code == 200
        j_ply = r_ply.json()
        assert j_ply["phase"] == "ready"
        assert j_ply["mode"] == "import"
        assert client.get(j_ply["scene"]["viewer_url"]).content.startswith(
            SPV1_MAGIC
        )
        assert client.get(j_ply["scene"]["ply_url"]).status_code == 200
        assert client.delete(f"/api/jobs/{j_ply['id']}").status_code == 200
        assert client.get(j_ply["scene"]["viewer_url"]).status_code == 404

        r_splat = client.post(
            "/api/scenes/import?filename=legacy.splat",
            content=splat_bytes.tobytes(),
        )
        assert r_splat.status_code == 200
        j_splat = r_splat.json()
        assert client.get(j_splat["scene"]["url"]).status_code == 200

        r_spv1 = client.post(
            "/api/scenes/import?filename=cached.spv1",
            content=spv1_path.read_bytes(),
        )
        assert r_spv1.status_code == 200
        j_spv1 = r_spv1.json()
        assert client.get(j_spv1["scene"]["viewer_url"]).status_code == 200
