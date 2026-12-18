"""Unit tests for MHR sculpting, Option A back texturing, and fusion."""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import torch
import trimesh

from splat_studio.layered.foreground import ForegroundConfig
from splat_studio.layered.person360_fuse import (
    Person360FuseInput,
    _gate_moge_outliers,
    color_back_mesh_anatomical,
    fuse_moge_and_mhr,
    sculpt_mhr_to_moge,
)
from splat_studio.layered.sam3d_body import Sam3DBodyPrediction


def _make_synthetic_humanoid(
    shift_z: float = 0.0,
) -> tuple[Sam3DBodyPrediction, trimesh.Trimesh]:
    """Create watertight synthetic head+torso mesh with MHR-70 keypoints."""
    head = trimesh.creation.icosphere(subdivisions=3, radius=0.11)
    head.apply_translation([0.0, -0.35, 3.0 + shift_z])
    torso = trimesh.creation.cylinder(radius=0.18, height=0.52, sections=24)
    torso.apply_translation([0.0, 0.05, 3.0 + shift_z])
    mesh = cast(trimesh.Trimesh, trimesh.util.concatenate([head, torso]))

    kps = np.zeros((70, 3), dtype=np.float32)
    kps[0] = [0.0, -0.35, 2.89 + shift_z]
    kps[1] = [-0.03, -0.37, 2.90 + shift_z]
    kps[2] = [0.03, -0.37, 2.90 + shift_z]
    kps[3] = [-0.10, -0.35, 3.00 + shift_z]
    kps[4] = [0.10, -0.35, 3.00 + shift_z]
    kps[69] = [0.0, -0.22, 3.00 + shift_z]
    kps[5] = [-0.18, -0.18, 3.00 + shift_z]
    kps[6] = [0.18, -0.18, 3.00 + shift_z]
    kps[7] = [-0.22, 0.02, 3.00 + shift_z]
    kps[8] = [0.22, 0.02, 3.00 + shift_z]
    kps[62] = [-0.22, 0.20, 3.00 + shift_z]
    kps[41] = [0.22, 0.20, 3.00 + shift_z]
    kps[50] = [-0.22, 0.26, 3.00 + shift_z]
    kps[29] = [0.22, 0.26, 3.00 + shift_z]
    kps[9] = [-0.10, 0.28, 3.00 + shift_z]
    kps[10] = [0.10, 0.28, 3.00 + shift_z]
    kps[11] = [-0.10, 0.50, 3.00 + shift_z]
    kps[12] = [0.10, 0.50, 3.00 + shift_z]
    kps[13] = [-0.10, 0.72, 3.00 + shift_z]
    kps[14] = [0.10, 0.72, 3.00 + shift_z]
    kps[15] = [-0.10, 0.76, 2.95 + shift_z]
    kps[18] = [0.10, 0.76, 2.95 + shift_z]

    joints = np.zeros((127, 3), dtype=np.float32)
    joints[:10] = kps[:10]
    pred = Sam3DBodyPrediction(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        keypoints_3d=kps,
        joint_coords=joints,
        cam_t=np.array([0.0, 0.0, 3.0 + shift_z], dtype=np.float32),
        focal_px=300.0,
    )
    return pred, mesh


def _make_moge_front(
    mesh: trimesh.Trimesh,
    kps: npt.NDArray[np.float32],
    size_hw: tuple[int, int] = (160, 160),
    focal_px: float = 300.0,
) -> tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
    """Rasterize synthetic MoGe-3 front surface + crown/face/chest markers."""
    h, w = size_hw
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    pts = np.full((h, w, 3), np.nan, dtype=np.float32)
    nrm = np.full((h, w, 3), np.nan, dtype=np.float32)

    gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dx = (gx - w * 0.5) * 3.0 / focal_px
    dy = (gy - h * 0.5) * 3.0 / focal_px
    in_head = dx * dx + (dy + 0.35) ** 2 <= 0.11**2
    in_torso = (np.abs(dx) <= 0.18) & (dy >= -0.21) & (dy <= 0.31)
    fg = in_head | in_torso
    z_head = 3.0 - np.sqrt(
        np.maximum(0.11**2 - dx * dx - (dy + 0.35) ** 2, 0.0)
    )
    z_torso = 3.0 - np.sqrt(np.maximum(0.18**2 - dx * dx, 0.0))
    z_map = np.where(in_head, z_head, z_torso).astype(np.float32)

    alpha[fg] = 1.0
    pts[fg, 0] = (dx[fg] * z_map[fg]).astype(np.float32)
    pts[fg, 1] = (dy[fg] * z_map[fg]).astype(np.float32)
    pts[fg, 2] = z_map[fg]
    nrm[fg] = [0.0, 0.0, -1.0]

    # Blue jacket torso with a bright-yellow chest badge at center.
    rgb[in_torso] = [30, 80, 210]
    badge = (np.abs(dx) <= 0.06) & (dy >= -0.10) & (dy <= 0.15)
    rgb[in_torso & badge] = [245, 235, 30]

    # Dark-brown hair on crown + bright-red center face box.
    rgb[in_head] = [55, 32, 18]
    u_nose = focal_px * kps[0, 0] / kps[0, 2] + w * 0.5
    v_nose = focal_px * kps[0, 1] / kps[0, 2] + h * 0.5
    v_eye = focal_px * kps[1, 1] / kps[1, 2] + h * 0.5
    face_box = (
        in_head
        & (np.abs(gx - u_nose) < 5.0)
        & (gy >= v_eye - 1.0)
        & (gy <= v_nose + 6.0)
    )
    rgb[face_box] = [240, 25, 25]
    del mesh
    return rgb, alpha, pts, nrm


def test_sculpt_mhr_and_anatomical_back_texturing() -> None:
    """Verify flush sculpting, brown crown hair back, and flank torso."""
    pred_shifted, _ = _make_synthetic_humanoid(shift_z=0.18)
    pred_target, mesh_target = _make_synthetic_humanoid(shift_z=0.0)
    rgb, alpha, pts, nrm = _make_moge_front(
        mesh_target, pred_target.keypoints_3d
    )
    inputs = Person360FuseInput(
        fg_rgb=rgb,
        alpha=alpha,
        clean_pts=pts,
        clean_nrm=nrm,
        focal_px=300.0,
        body_pred=pred_shifted,
        fg_config=ForegroundConfig(max_long_edge=160, alpha_threshold=0.08),
        subject_budget=8000,
    )

    sculpted = sculpt_mhr_to_moge(inputs)
    fv = sculpted.front_visible
    assert int(np.count_nonzero(fv)) > 50
    h, w = rgb.shape[:2]
    ui = np.clip(
        np.rint(
            300.0 * sculpted.vertices[fv, 0] / sculpted.vertices[fv, 2]
            + w * 0.5
        ).astype(np.intp),
        0,
        w - 1,
    )
    vi = np.clip(
        np.rint(
            300.0 * sculpted.vertices[fv, 1] / sculpted.vertices[fv, 2]
            + h * 0.5
        ).astype(np.intp),
        0,
        h - 1,
    )
    z_m = pts[vi, ui, 2]
    ok = np.isfinite(z_m)
    assert (
        float(np.median(np.abs(sculpted.vertices[fv, 2][ok] - z_m[ok]))) < 0.02
    )

    colors = color_back_mesh_anatomical(sculpted, inputs)
    head_back = (sculpted.vertices[:, 1] < -0.25) & (
        sculpted.vertex_normals[:, 2] > 0.3
    )
    assert np.any(head_back)
    # Must sample dark brown crown hair (not bright red face box!).
    assert float(colors[head_back, 0].mean()) < 0.25
    assert float(colors[head_back, 2].mean()) < 0.15

    torso_back = (
        (sculpted.vertices[:, 1] > -0.10)
        & (sculpted.vertices[:, 1] < 0.20)
        & (sculpted.vertex_normals[:, 2] > 0.3)
    )
    assert np.any(torso_back)
    # Must inherit blue garment flanks and skip bright yellow chest badge!
    assert float(colors[torso_back, 2].mean()) > float(
        colors[torso_back, 0].mean()
    )


def test_fuse_moge_and_mhr_outputs_valid_ndc_and_gates_outliers() -> None:
    """Verify full hybrid fusion preserves MoGe front and gates outliers."""
    pred, mesh = _make_synthetic_humanoid(shift_z=0.05)
    rgb, alpha, pts, nrm = _make_moge_front(mesh, pred.keypoints_3d)
    # Inject a flying background leak pixel behind the silhouette.
    pts[80, 75] = [0.0, 0.0, 6.0]
    gated = _gate_moge_outliers(alpha, pts, pred.vertices, focal_px=300.0)
    assert float(gated[80, 75]) == 0.0

    fused = fuse_moge_and_mhr(
        Person360FuseInput(
            fg_rgb=rgb,
            alpha=alpha,
            clean_pts=pts,
            clean_nrm=nrm,
            focal_px=300.0,
            body_pred=pred,
            fg_config=ForegroundConfig(max_long_edge=160, alpha_threshold=0.08),
            subject_budget=6000,
        )
    )
    assert fused.moge_count > 0
    assert fused.sam3d_count > 0
    total = int(fused.subject_ndc.mean_vectors.shape[1])
    assert total == fused.moge_count + fused.sam3d_count
    assert total <= 6000 + 256
    assert torch.isfinite(fused.subject_ndc.mean_vectors).all()
    assert torch.isfinite(fused.subject_ndc.singular_values).all()
    assert (fused.subject_ndc.singular_values > 0.0).all()
    assert np.all(np.isfinite(fused.focus_center))
    assert abs(fused.focus_center[2] - 3.0) < 0.25
