"""Unit tests for stage-batched SAM 3D, occlusion alignment, and bundle IO."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from test_sam3d import _write_tiny_sam3d_bundle

from splat_studio.gaussians import Gaussians3D, compose_covariance_matrices
from splat_studio.layered.sam3d import (
    Sam3DObjectRequest,
    Sam3DObjectsModel,
    Sam3DPrediction,
)
from splat_studio.scene_objects.align import (
    _build_working_grid,
    align_gaussians_to_silhouette,
    densify_and_retexture_front_gaussians,
    subsample_gaussians_by_importance,
    transform_sam3d_to_opencv,
)
from splat_studio.scene_objects.bundle import (
    BUNDLE_SCHEMA_VERSION,
    ObjectBundleEntry,
    SceneObjectsManifest,
    save_object_splats,
    save_preview_masks,
    write_bundle_manifest,
)
from splat_studio.scene_objects.segmenter import (
    DetectedObject,
    SegmentConfig,
    filter_and_order_objects,
)


def _make_box_gaussians(
    n_pts: int = 64,
    z_center: float = 5.0,
    y_span: tuple[float, float] = (-0.5, 0.5),
) -> Gaussians3D:
    rng = np.random.default_rng(7)
    xs = rng.uniform(-0.4, 0.4, size=n_pts).astype(np.float32)
    ys = rng.uniform(y_span[0], y_span[1], size=n_pts).astype(np.float32)
    zs = rng.uniform(z_center - 0.2, z_center + 0.2, size=n_pts).astype(
        np.float32
    )
    means = torch.from_numpy(np.stack([xs, ys, zs], axis=-1)).unsqueeze(0)
    scales = torch.full((1, n_pts, 3), 0.05, dtype=torch.float32)
    quats = torch.zeros((1, n_pts, 4), dtype=torch.float32)
    quats[..., 0] = 1.0
    colors = torch.full((1, n_pts, 3), 0.25, dtype=torch.float32)
    opac = torch.linspace(0.2, 1.0, n_pts, dtype=torch.float32).unsqueeze(0)
    return Gaussians3D(
        mean_vectors=means,
        singular_values=scales,
        quaternions=quats,
        colors=colors,
        opacities=opac,
    )


def test_predict_batch_loads_each_stage_once(tmp_path: Path) -> None:
    """Verify stage-batched predict_batch loads each stage exactly once."""
    ckpts = _write_tiny_sam3d_bundle(tmp_path)
    model = Sam3DObjectsModel(checkpoints=ckpts, ss_steps=2, slat_steps=2)
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    pm = np.zeros((32, 32, 3), dtype=np.float32)
    pm[..., 2] = 2.0
    reqs = [
        Sam3DObjectRequest(
            rgb=rgb, mask=mask, pointmap=pm, focal_px=32.0, object_id=f"o{i}"
        )
        for i in range(3)
    ]
    with (
        patch.object(
            model, "_load_stage1_modules", wraps=model._load_stage1_modules
        ) as s1,
        patch.object(
            model, "_load_stage2_modules", wraps=model._load_stage2_modules
        ) as s2,
        patch.object(
            model, "_load_stage3_module", wraps=model._load_stage3_module
        ) as s3,
    ):
        preds = model.predict_batch(reqs, torch.device("cpu"))
    assert len(preds) == 3
    assert s1.call_count == 1
    assert s2.call_count == 1
    assert s3.call_count == 1
    for pred in preds:
        assert pred.gaussians_local.mean_vectors.shape[1] > 0


def test_predict_batch_empty_returns_empty() -> None:
    """Verify predict_batch short-circuits empty input without loading."""
    model = Sam3DObjectsModel()
    assert model.predict_batch([], torch.device("cpu")) == []


def test_occlusion_aware_working_grid_zeroes_occluder_penalty() -> None:
    """Verify occluder pixels carry zero dt_out penalty."""
    sil = np.zeros((64, 64), dtype=bool)
    sil[10:30, 20:44] = True
    occ = np.zeros((64, 64), dtype=bool)
    occ[30:55, 20:44] = True
    grid_no_occ = _build_working_grid(sil, focal_px=80.0)
    grid_occ = _build_working_grid(sil, focal_px=80.0, occluder_mask=occ)
    assert float(grid_no_occ.dt_out[40, 32]) > 0.0
    assert float(grid_occ.dt_out[40, 32]) == 0.0


def test_occlusion_aware_alignment_preserves_hidden_lower_half() -> None:
    """Verify alignment with occluder mask avoids collapsing hidden base."""
    h, w, focal = 128, 128, 160.0
    gs = _make_box_gaussians(n_pts=80, z_center=5.0, y_span=(-0.6, 0.6))
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[45:65, 51:77] = 1.0
    occ = np.zeros((h, w), dtype=bool)
    occ[65:90, 48:80] = True
    fg_pts = np.zeros((h, w, 3), dtype=np.float32)
    fg_pts[..., 2] = 5.0
    aligned_occ = align_gaussians_to_silhouette(
        gs, fg_pts, alpha, focal, occluder_mask=occ
    )
    aligned_raw = align_gaussians_to_silhouette(gs, fg_pts, alpha, focal)
    y_span_occ = float(
        aligned_occ.mean_vectors[0, :, 1].max()
        - aligned_occ.mean_vectors[0, :, 1].min()
    )
    y_span_raw = float(
        aligned_raw.mean_vectors[0, :, 1].max()
        - aligned_raw.mean_vectors[0, :, 1].min()
    )
    assert y_span_occ > y_span_raw


def test_retexture_excludes_occluder_pixels() -> None:
    """Verify occluder RGB does not bleed onto occluded background object."""
    h, w, focal = 64, 64, 64.0
    gs = _make_box_gaussians(n_pts=32, z_center=2.0, y_span=(-0.2, 0.2))
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[16:48, 16:48] = 1.0
    full_occ = np.ones((h, w), dtype=bool)
    front_g, back_g = densify_and_retexture_front_gaussians(
        gs, rgb, alpha, focal, 1000, occluder_mask=full_occ
    )
    assert int(front_g.mean_vectors.shape[1]) == 0
    assert int(back_g.mean_vectors.shape[1]) == 32


def test_subsample_gaussians_by_importance() -> None:
    """Verify importance subsampling keeps highest opacity*scale splats."""
    gs = _make_box_gaussians(n_pts=20)
    sub = subsample_gaussians_by_importance(gs, max_splats=5)
    assert int(sub.mean_vectors.shape[1]) == 5
    min_kept = float(sub.opacities.min().item())
    assert min_kept >= float(gs.opacities[0, 15].item()) - 1e-6


def test_filter_and_order_objects_and_occluders() -> None:
    """Verify depth sorting, overlap resolution, and occluder union."""
    h, w = 128, 128
    points = np.zeros((h, w, 3), dtype=np.float32)
    points[..., 2] = 10.0
    m_far = np.zeros((h, w), dtype=np.uint8)
    m_far[20:100, 20:100] = 255
    m_near = np.zeros((h, w), dtype=np.uint8)
    m_near[50:110, 40:90] = 255
    points[50:110, 40:90, 2] = 4.0
    m_tiny = np.zeros((h, w), dtype=np.uint8)
    m_tiny[5:12, 5:12] = 255
    raw = [
        DetectedObject("a", "car", 0.9, (20, 20, 100, 100), m_far, 6400, 0.0),
        DetectedObject(
            "b", "truck", 0.85, (40, 50, 90, 110), m_near, 3000, 0.0
        ),
        DetectedObject("c", "car", 0.99, (5, 5, 12, 12), m_tiny, 49, 0.0),
    ]
    cfg = SegmentConfig(
        max_objects=5,
        min_bbox_px=32,
        min_area_ratio=0.001,
        max_occlusion_ratio=1.0,
        skip_partial_slivers=False,
    )
    ordered, occluders = filter_and_order_objects(raw, points, cfg)
    assert len(ordered) == 2
    assert ordered[0].object_id == "obj_00_truck"
    assert ordered[1].object_id == "obj_01_car"
    assert ordered[0].median_depth_m < ordered[1].median_depth_m
    assert not np.any(occluders[0])
    assert np.all(occluders[1][50:110, 40:90])
    assert not np.any((ordered[0].mask >= 128) & (ordered[1].mask >= 128))


def test_bundle_roundtrip_and_preview(tmp_path: Path) -> None:
    """Verify .pt object bundle serialization, manifest, and preview PNG."""
    front = _make_box_gaussians(n_pts=8)
    back = _make_box_gaussians(n_pts=12)
    pt_path = tmp_path / "objects" / "obj_00_car.pt"
    total_n, front_n = save_object_splats(pt_path, front, back)
    assert (total_n, front_n) == (20, 8)
    loaded = torch.load(pt_path, weights_only=True)
    assert loaded["means"].shape == (20, 3)
    assert loaded["colors_linear"].shape == (20, 3)
    assert int(loaded["front_mask"].sum().item()) == 8

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:40, 10:40] = 255
    obj = DetectedObject(
        "obj_00_car", "car", 0.9, (10, 10, 40, 40), mask, 900, 6.2
    )
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    preview_path = tmp_path / "preview_masks.png"
    save_preview_masks(rgb, [obj], preview_path)
    assert preview_path.is_file() and preview_path.stat().st_size > 0

    manifest = SceneObjectsManifest(
        schema_version=BUNDLE_SCHEMA_VERSION,
        image_hw=(64, 64),
        focal_px=64.0,
        moge_version=3,
        objects=(
            ObjectBundleEntry(
                id="obj_00_car",
                label="car",
                score=0.9,
                mask_file="masks/obj_00_car.png",
                splat_file="objects/obj_00_car.pt",
                median_depth_m=6.2,
                bbox_xyxy=(10, 10, 40, 40),
                splat_count=20,
                front_splat_count=8,
                occluder_ids=(),
            ),
        ),
    )
    m_path = write_bundle_manifest(tmp_path, manifest)
    parsed = json.loads(m_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1
    assert parsed["objects"][0]["splat_count"] == 20


def test_merge_tiled_detections_prefers_unclipped_and_global() -> None:
    """Verify unclipped tiles beat global while global beats clipped tiles."""
    from splat_studio.scene_objects.segmenter import (
        Mask2FormerSegmenter,
        _TiledCandidate,
        merge_tiled_detections,
    )

    m_small = np.zeros((200, 200), dtype=np.uint8)
    m_small[20:60, 20:60] = 255
    cand_g_small = _TiledCandidate(
        DetectedObject(
            "g_small", "car", 0.99, (20, 20, 60, 60), m_small, 1600, 0.0
        ),
        from_tile=False,
        clipped=False,
    )
    cand_t_small = _TiledCandidate(
        DetectedObject(
            "t_small", "car", 0.80, (20, 20, 60, 60), m_small, 1600, 0.0
        ),
        from_tile=True,
        clipped=False,
    )

    m_big = np.zeros((200, 200), dtype=np.uint8)
    m_big[80:180, 60:160] = 255
    m_frag = np.zeros((200, 200), dtype=np.uint8)
    m_frag[80:140, 60:160] = 255
    cand_g_big = _TiledCandidate(
        DetectedObject(
            "g_big", "bus", 0.95, (60, 80, 160, 180), m_big, 10000, 0.0
        ),
        from_tile=False,
        clipped=False,
    )
    cand_t_clip = _TiledCandidate(
        DetectedObject(
            "t_clip", "bus", 0.99, (60, 80, 160, 140), m_frag, 6000, 0.0
        ),
        from_tile=True,
        clipped=True,
    )
    merged = merge_tiled_detections(
        [cand_g_small, cand_t_small, cand_g_big, cand_t_clip]
    )
    ids = [d.object_id for d in merged]
    assert ids == ["t_small", "g_big"]

    # Smoke-test predict_tiled calls global + tile passes and merges cleanly.
    seg = Mask2FormerSegmenter()
    calls: list[tuple[int, int]] = []

    def _fake_pred(
        rgb: np.ndarray, _cfg: SegmentConfig, _dev: torch.device
    ) -> list[DetectedObject]:
        h, w = rgb.shape[:2]
        calls.append((h, w))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[10 : min(h, 40), 10 : min(w, 40)] = 255
        return [
            DetectedObject(
                "d",
                "car",
                0.9,
                (10, 10, 40, 40),
                mask,
                int((mask > 0).sum()),
                0.0,
            )
        ]

    seg.predict = _fake_pred  # type: ignore[method-assign, assignment]
    out = seg.predict_tiled(
        np.zeros((1500, 1500, 3), dtype=np.uint8),
        SegmentConfig(),
        torch.device("cpu"),
        tile_size=1024,
        overlap=0.25,
    )
    assert len(calls) >= 5
    assert len(out) >= 1


def test_mask_hole_filling_and_class_presets() -> None:
    """Verify windshield hole filling seals interior gaps and presets work."""
    from splat_studio.scene_objects.segmenter import (
        _build_detected,
        classes_for_preset,
    )

    assert "bus" in classes_for_preset("vehicles")
    assert "person" in classes_for_preset("street")
    assert "traffic light" in classes_for_preset("street")
    assert classes_for_preset("all") == ("*",)

    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:90, 10:90] = 255
    mask[35:55, 35:55] = 0
    det = _build_detected("car_0", "car", 0.95, mask)
    assert det is not None
    assert int(det.mask[45, 45]) == 255
    assert det.area_px == 80 * 80


def test_partial_sliver_rejected_and_person_occluder_attached() -> None:
    """Bottom-occluded roof slivers are skipped while unoccluded cars stay."""
    pts = np.zeros((200, 200, 3), dtype=np.float32)
    pts[..., 2] = 60.0
    m_front = np.zeros((200, 200), dtype=np.uint8)
    m_front[110:190, 40:140] = 255
    pts[110:190, 40:140, 2] = 40.0
    m_sliver = np.zeros((200, 200), dtype=np.uint8)
    m_sliver[72:112, 40:140] = 255
    pts[72:112, 40:140, 2] = 55.0
    m_left = np.zeros((200, 200), dtype=np.uint8)
    m_left[60:115, 0:38] = 255
    pts[60:115, 0:38, 2] = 75.0
    m_ped = np.zeros((200, 200), dtype=np.uint8)
    m_ped[80:130, 150:175] = 255
    pts[80:130, 150:175, 2] = 35.0
    raw = [
        DetectedObject(
            "f", "car", 0.95, (40, 110, 140, 190), m_front, 8000, 0.0
        ),
        DetectedObject(
            "s", "car", 0.92, (40, 72, 140, 112), m_sliver, 4000, 0.0
        ),
        DetectedObject("l", "car", 0.96, (0, 60, 38, 115), m_left, 2090, 0.0),
    ]
    ped = DetectedObject(
        "p", "person", 0.9, (150, 80, 175, 130), m_ped, 1250, 0.0
    )
    cfg = SegmentConfig(
        min_bbox_px=24,
        min_area_ratio=0.001,
        max_objects=2,
        skip_partial_slivers=True,
    )
    ordered, occs = filter_and_order_objects(
        raw, pts, cfg, extra_occluders=[ped]
    )
    assert len(ordered) == 2
    assert ordered[0].median_depth_m < ordered[1].median_depth_m
    assert bool(occs[0][100, 160]) is True


def test_interior_driver_kept_and_side_sliver_rejected() -> None:
    """Interior drivers do not punch holes; side slivers drop cleanly."""
    pts = np.zeros((240, 240, 3), dtype=np.float32)
    pts[..., 2] = 60.0
    m_truck = np.zeros((240, 240), dtype=np.uint8)
    m_truck[40:140, 130:210] = 255
    pts[40:140, 130:210, 2] = 70.0
    m_driver = np.zeros((240, 240), dtype=np.uint8)
    m_driver[70:100, 145:170] = 255
    pts[70:100, 145:170, 2] = 68.0
    m_front = np.zeros((240, 240), dtype=np.uint8)
    m_front[90:170, 30:100] = 255
    pts[90:170, 30:100, 2] = 45.0
    m_side = np.zeros((240, 240), dtype=np.uint8)
    m_side[90:160, 95:122] = 255
    pts[90:160, 95:122, 2] = 58.0
    m_edge = np.zeros((240, 240), dtype=np.uint8)
    m_edge[195:240, 0:120] = 255
    pts[195:240, 0:120, 2] = 40.0
    raw = [
        DetectedObject(
            "t", "truck", 0.92, (130, 40, 210, 140), m_truck, 8000, 0.0
        ),
        DetectedObject(
            "f", "car", 0.96, (30, 90, 100, 170), m_front, 5600, 0.0
        ),
        DetectedObject("s", "car", 0.89, (95, 90, 122, 160), m_side, 1890, 0.0),
        DetectedObject("e", "car", 0.95, (0, 195, 120, 240), m_edge, 5400, 0.0),
    ]
    driver = DetectedObject(
        "d", "person", 0.9, (145, 70, 170, 100), m_driver, 750, 0.0
    )
    cfg = SegmentConfig(
        min_bbox_px=24,
        min_area_ratio=0.001,
        max_objects=5,
        skip_partial_slivers=True,
    )
    ordered, _ = filter_and_order_objects(
        raw, pts, cfg, extra_occluders=[driver]
    )
    labels = [o.label for o in ordered]
    assert labels == ["car", "car", "truck"]
    truck = ordered[2]
    assert int(truck.mask[85, 155]) == 255


def test_transform_sam3d_to_opencv_converts_p3d_layout_and_filters() -> None:
    """Verify PyTorch3D->OpenCV SE(3) conversion and invalid splat filter."""
    local_pts = torch.tensor(
        [
            [0.2, -0.1, 0.3],
            [0.0, 0.0, -5.0],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            [float("nan"), 0.0, 0.0],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    scales = torch.tensor(
        [
            [0.02, 0.04, 0.06],
            [0.02, 0.02, 0.02],
            [0.0, 0.02, 0.02],
            [0.02, 0.02, 0.02],
            [0.02, 0.02, 0.02],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    q0 = Rotation.from_euler("x", 30.0, degrees=True).as_quat()
    q_wxyz = torch.tensor([q0[3], q0[0], q0[1], q0[2]], dtype=torch.float32)
    quats = q_wxyz.view(1, 1, 4).repeat(1, 5, 1)
    colors = torch.full((1, 5, 3), 0.5, dtype=torch.float32)
    opacs = torch.tensor([[0.9, 0.9, 0.9, 0.001, 0.9]], dtype=torch.float32)

    r_p3d = (
        Rotation.from_euler("y", 40.0, degrees=True)
        .as_matrix()
        .astype(np.float32)
    )
    t_p3d = np.array([0.3, -0.2, 2.0], dtype=np.float32)
    s_p3d = np.array([1.5, 1.5, 1.5], dtype=np.float32)
    pred = Sam3DPrediction(
        gaussians_local=Gaussians3D(local_pts, scales, quats, colors, opacs),
        rotation=r_p3d,
        translation=t_p3d,
        scale=s_p3d,
    )

    out = transform_sam3d_to_opencv(pred)
    assert out.mean_vectors.shape == (1, 1, 3)

    flip = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    p_p3d = (local_pts[0, 0].numpy() * s_p3d) @ r_p3d + t_p3d
    expected_pos = flip @ p_p3d
    np.testing.assert_allclose(
        out.mean_vectors[0, 0].numpy(), expected_pos, atol=1e-5
    )

    r_cv = torch.from_numpy(flip @ r_p3d.T)
    cov_local = compose_covariance_matrices(quats[:, :1], scales[:, :1])[0, 0]
    expected_cov = (r_cv * 1.5) @ cov_local @ (r_cv * 1.5).T
    actual_cov = compose_covariance_matrices(
        out.quaternions, out.singular_values
    )[0, 0]
    torch.testing.assert_close(actual_cov, expected_cov, atol=1e-5, rtol=1e-5)


def test_transform_sam3d_to_opencv_raises_when_empty() -> None:
    """Verify ValueError when all SAM 3D splats fail depth/opacity filters."""
    empty_g = Gaussians3D(
        mean_vectors=torch.tensor([[[0.0, 0.0, -2.0]]], dtype=torch.float32),
        singular_values=torch.tensor(
            [[[0.01, 0.01, 0.01]]], dtype=torch.float32
        ),
        quaternions=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32),
        colors=torch.tensor([[[0.5, 0.5, 0.5]]], dtype=torch.float32),
        opacities=torch.tensor([[0.9]], dtype=torch.float32),
    )
    pred = Sam3DPrediction(
        gaussians_local=empty_g,
        rotation=np.eye(3, dtype=np.float32),
        translation=np.zeros(3, dtype=np.float32),
        scale=np.ones(3, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        transform_sam3d_to_opencv(pred)
