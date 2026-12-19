"""Unit tests for stage-batched SAM 3D, occlusion alignment, and bundle IO."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from test_sam3d import _write_tiny_sam3d_bundle

from splat_studio.gaussians import Gaussians3D
from splat_studio.layered.sam3d import Sam3DObjectRequest, Sam3DObjectsModel
from splat_studio.layered.subject360_adapt import (
    _build_working_grid,
    align_gaussians_to_silhouette,
    densify_and_retexture_front_gaussians,
    subsample_gaussians_by_importance,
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
    cfg = SegmentConfig(max_objects=5, min_bbox_px=32, min_area_ratio=0.001)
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
