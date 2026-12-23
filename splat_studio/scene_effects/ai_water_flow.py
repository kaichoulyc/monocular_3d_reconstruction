"""Subprocess bridge invoking isolated ``tools/water_flow`` (LTX-Video + RAFT)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from splat_studio.scene_effects.schema import (
    SceneEffects,
    load_effects,
    save_effects,
)

PRESET_PROMPTS: dict[str, str] = {
    "waterfall_cascade": (
        "locked tripod camera, rushing white waterfall cascade and flowing "
        "shallow stream, completely motionless heron bird, stones, and duck"
    ),
    "rippling_river": (
        "locked tripod camera, gently rippling river current flowing across "
        "the water surface, completely motionless boats, people, and walls"
    ),
    "calm_lake": (
        "locked tripod camera, subtle calm lake surface ripples and drifting "
        "thin mist, completely motionless swan boats, pier, and mountains"
    ),
}


@dataclass(frozen=True)
class AiWaterFlowRequest:
    """Bundled inputs for ``run_ai_water_flow``."""

    source_path: Path
    hybrid_dir: Path
    preset: str = "rippling_river"
    frames: int = 25
    steps: int = 20


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_water_flow_python(repo_root: Path | None = None) -> Path | None:
    """Locate ``tools/water_flow/.venv`` Python executable if synced."""
    root = repo_root or _default_repo_root()
    for candidate in (
        root / "tools" / "water_flow" / ".venv" / "Scripts" / "python.exe",
        root / "tools" / "water_flow" / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return None


def ai_water_flow_status(
    repo_root: Path | None = None,
) -> tuple[bool, str | None]:
    """Check whether isolated LTX-Video + RAFT extraction is available."""
    if not torch.cuda.is_available():
        return False, "CUDA GPU unavailable for LTX-Video + RAFT flow."
    if resolve_water_flow_python(repo_root) is None:
        return (
            False,
            (
                "tools/water_flow/.venv missing; run "
                "'uv --directory tools/water_flow sync --python 3.12'."
            ),
        )
    return True, None


def run_ai_water_flow(
    req: AiWaterFlowRequest, *, repo_root: Path | None = None
) -> SceneEffects:
    """Run ``water-flow`` subprocess and update ``hybrid/effects.json``."""
    root = repo_root or _default_repo_root()
    py_exe = resolve_water_flow_python(root)
    if py_exe is None:
        raise RuntimeError(
            "tools/water_flow/.venv not synced. Run "
            "'uv --directory tools/water_flow sync --python 3.12'."
        )
    mask_path = req.hybrid_dir / "water_mask.png"
    if not mask_path.is_file():
        raise FileNotFoundError(
            "Run Auto-Detect Water first to create water_mask.png."
        )
    out_flow = req.hybrid_dir / "flow_map.png"
    prompt = PRESET_PROMPTS.get(req.preset, PRESET_PROMPTS["rippling_river"])
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    cmd = [
        str(py_exe),
        "-m",
        "water_flow",
        str(req.source_path),
        "--water-mask",
        str(mask_path),
        "-o",
        str(out_flow),
        "--prompt",
        prompt,
        "--frames",
        str(req.frames),
        "--steps",
        str(req.steps),
    ]
    completed = subprocess.run(
        cmd, cwd=str(root / "tools" / "water_flow"), env=env, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"water-flow exited with status {completed.returncode}."
        )
    existing = load_effects(req.hybrid_dir)
    updated_water = replace(
        existing.water,
        enabled=True,
        flow_map_file="flow_map.png",
        flow_source="ai_ltx_raft",
    )
    updated = replace(existing, water=updated_water)
    save_effects(req.hybrid_dir, updated)
    return updated
