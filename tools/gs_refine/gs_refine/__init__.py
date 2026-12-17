"""Standalone MoGe-2 to anti-aliased full-SH 3D Gaussian Splatting CLI."""

from __future__ import annotations

from gs_refine.config import (
    DEFAULT_LAMA_CHECKPOINT,
    CameraPose,
    GaussianParams,
    GeometryData,
    NovelRender,
    PreparedImage,
    RefineConfig,
    StageMetrics,
)
from gs_refine.image_io import load_and_prepare_image

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_LAMA_CHECKPOINT",
    "CameraPose",
    "GaussianParams",
    "GeometryData",
    "NovelRender",
    "PreparedImage",
    "RefineConfig",
    "StageMetrics",
    "load_and_prepare_image",
]
