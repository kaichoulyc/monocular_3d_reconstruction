"""Configuration and stage-boundary data models for gs_refine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

DEFAULT_LAMA_CHECKPOINT: Path = (
    Path(__file__).resolve().parents[3] / "models/big-lama.pt"
)


@dataclass(frozen=True)
class RefineConfig:
    """Pipeline and optimization configuration for ``gs-refine``.

    Attributes:
        max_edge: Maximum working long edge in pixels (aligned down to 8).
        max_tilt_deg: Maximum novel-view orbit tilt angle in degrees.
        rounds: Number of progressive Difix refinement rounds.
        views_per_round: Novel camera viewpoints rendered per round.
        warm_steps: Photometric warm-fit optimization steps.
        round_steps: Optimization steps per Difix distillation round.
        sh_degree: Maximum spherical harmonics degree (0..3).
        init_splats: Upper cap on initial lifted Gaussians.
        max_splats: Hard upper cap on Gaussians during densification/seeding.
        use_difix: Whether to run ``nvidia/difix_ref`` progressive refinement.
        border_outpaint: Whether to outpaint borders with LaMa.
        layered: Whether to enable BiRefNet layered background inpainting.
        focal_mm: Optional 35mm-equivalent focal length override in mm.
        lama_checkpoint: Path to TorchScript ``big-lama.pt`` checkpoint.
        preview_dir: Optional directory for diagnostic preview artifacts.
        turntable_fps: Frame rate for preview ``turntable.mp4``.
        turntable_frames: Number of orbit frames in preview ``turntable.mp4``.
        preview_edge: Long-edge pixel resolution for preview renders.
        tiled: Enable full-frame MoGe geometry + tiled gsplat crop optimization.
        tile_size: Tile window edge in pixels (multiple of 8, >= 256).
        tile_overlap: Fractional overlap between adjacent tiles in [0.1, 0.5].
        moge_version: MoGe model version (3 default, or 2 fallback).
        moge_refine_steps: MoGe-3 sparse 3D refinement iterations (0..3).
        hybrid_dir: Optional output directory for hybrid Mesh + 3DGS bundle.
        mesh_tex_size: UV PNG albedo atlas size for hybrid meshes.
        max_mesh_faces: Target decimated face count per hybrid mesh.
        object_preset: Class preset (``vehicles``, ``street``, or ``all``).
    """

    max_edge: int = 1024
    max_tilt_deg: float = 20.0
    rounds: int = 2
    views_per_round: int = 12
    warm_steps: int = 500
    round_steps: int = 800
    sh_degree: int = 3
    init_splats: int = 300_000
    max_splats: int = 600_000
    use_difix: bool = True
    border_outpaint: bool = True
    layered: bool = False
    focal_mm: float | None = None
    lama_checkpoint: Path = DEFAULT_LAMA_CHECKPOINT
    preview_dir: Path | None = None
    turntable_fps: int = 30
    turntable_frames: int = 120
    preview_edge: int = 1280
    seed: int = 42
    objects_dir: Path | None = None
    auto_objects: bool = False
    max_objects: int = 8
    object_classes: str = "car,bus,truck,motorcycle,bicycle"
    objects_compose_after: bool = False
    tiled: bool = False
    tile_size: int = 1024
    tile_overlap: float = 0.25
    moge_version: int = 3
    moge_refine_steps: int = 3
    hybrid_dir: Path | None = None
    mesh_tex_size: int = 2048
    max_mesh_faces: int = 50_000
    object_preset: str | None = None
    sky_fill: bool = True


@dataclass(frozen=True)
class PreparedImage:
    """EXIF-oriented, resized, multiple-of-8 aligned RGB input image.

    Attributes:
        rgb: RGB uint8 array of shape ``(H, W, 3)``.
        focal_px: Scaled isotropic pinhole focal length in pixels.
        orig_hw: EXIF-transposed ``(height, width)`` prior to resizing.
    """

    rgb: NDArray[np.uint8]
    focal_px: float
    orig_hw: tuple[int, int]


@dataclass(frozen=True)
class CameraPose:
    """OpenCV-convention camera pose for novel-view rendering.

    Attributes:
        world_to_cam: Rigid ``4x4`` float32 extrinsic matrix.
        angle_deg: Nominal tilt angle from the source camera in degrees.
        name: Human-readable camera pose identifier.
    """

    world_to_cam: NDArray[np.float32]
    angle_deg: float
    name: str


@dataclass(frozen=True)
class GeometryData:
    """Stage 1 metric OpenCV camera-space scene geometry.

    Attributes:
        rgb: RGB uint8 image of shape ``(H_ext, W_ext, 3)``.
        points_3d: Metric XYZ points ``(H_ext, W_ext, 3)`` in OpenCV space.
        normals: Unit surface normals ``(H_ext, W_ext, 3)``.
        valid_mask: Boolean mask of finite, positive-depth pixels.
        source_mask: Boolean mask identifying the original unpadded crop.
        focal_px: Isotropic pinhole focal length in pixels.
        pad: Symmetric border padding applied in pixels (0 if unpadded).
        extra_points: Optional flattened occluded layer points ``(M, 3)``.
        extra_normals: Optional flattened occluded layer normals ``(M, 3)``.
        extra_rgb: Optional flattened occluded layer RGB colors ``(M, 3)``.
    """

    rgb: NDArray[np.uint8]
    points_3d: NDArray[np.float32]
    normals: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    source_mask: NDArray[np.bool_]
    focal_px: float
    pad: int
    extra_points: NDArray[np.float32] | None = None
    extra_normals: NDArray[np.float32] | None = None
    extra_rgb: NDArray[np.uint8] | None = None
    object_union_mask: NDArray[np.bool_] | None = None
    bg_init_rgb: NDArray[np.uint8] | None = None
    object_depth_ref: NDArray[np.float32] | None = None
    sky_mask: NDArray[np.bool_] | None = None
    sky_points: NDArray[np.float32] | None = None
    sky_normals: NDArray[np.float32] | None = None
    sky_rgb: NDArray[np.uint8] | None = None


@dataclass(frozen=True)
class GaussianParams:
    """Differentiable 3D Gaussian Splatting parameter tensors.

    Attributes:
        means: World-space Gaussian centers ``(N, 3)``.
        quats: Rotation quaternions ``(N, 4)`` in ``(w, x, y, z)`` order.
        log_scales: Log standard deviations ``(N, 3)``.
        opacity_logits: Pre-sigmoid opacity logits ``(N,)``.
        sh0: Degree-0 spherical harmonic coefficients ``(N, 1, 3)``.
        sh_n: Higher-order SH coefficients ``(N, K, 3)``.
    """

    means: torch.Tensor
    quats: torch.Tensor
    log_scales: torch.Tensor
    opacity_logits: torch.Tensor
    sh0: torch.Tensor
    sh_n: torch.Tensor


@dataclass(frozen=True)
class NovelRender:
    """Rendered novel viewpoint outputs and optional Difix refinement.

    Attributes:
        pose: Camera pose used to render this view.
        rgb: Raw rendered uint8 RGB image ``(H, W, 3)``.
        depth: Expected depth map ``(H, W)`` in metric units.
        alpha: Accumulated opacity map ``(H, W)`` in ``[0, 1]``.
        fixed_rgb: Difix-repaired uint8 RGB image ``(H, W, 3)``, if run.
    """

    pose: CameraPose
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]
    alpha: NDArray[np.float32]
    fixed_rgb: NDArray[np.uint8] | None = None


@dataclass(frozen=True)
class StageMetrics:
    """Wall-clock timing and peak VRAM usage for one pipeline stage.

    Attributes:
        stage: Stage label.
        elapsed_s: Elapsed wall-clock duration in seconds.
        peak_vram_mb: Peak CUDA memory allocated in megabytes.
    """

    stage: str
    elapsed_s: float
    peak_vram_mb: float
