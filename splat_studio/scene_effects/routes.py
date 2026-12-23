"""FastAPI routes for scene effects, sky fill, lights, props, and water."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from splat_studio.autosave import (
    find_autosave_source,
    resolve_autosave_dir,
    resolve_autosave_folder,
)
from splat_studio.model import device_for
from splat_studio.scene_effects.ai_water_flow import (
    AiWaterFlowRequest,
    ai_water_flow_status,
    run_ai_water_flow,
)
from splat_studio.scene_effects.lights import (
    LightDetectRequest,
    detect_scene_lights,
)
from splat_studio.scene_effects.manifest import (
    EnsureManifestRequest,
    ensure_hybrid_manifest,
    read_camera_meta_from_scene,
)
from splat_studio.scene_effects.schema import (
    load_effects,
    save_effects,
    scene_effects_from_dict,
)
from splat_studio.scene_effects.sky_fill import (
    SkyDomeRequest,
    generate_sky_dome,
)
from splat_studio.scene_effects.water import (
    WaterDetectRequest,
    detect_water_and_flow,
)
from splat_studio.scene_objects.lantern_assets import (
    DEFAULT_LANTERN_PROMPTS,
    PropExtractRequest,
    extract_instanced_props,
)

MAX_FLOW_PNG_BYTES = 20 * 1024 * 1024
router = APIRouter(prefix="/api/scenes", tags=["scene_effects"])


@dataclass(frozen=True)
class _ResolvedScene:
    hybrid_dir: Path
    source_path: Path | None
    scene_ply: Path
    autosave_dir: Path | None


def _resolve_scene_ref(
    request: Request, scene_ref: str, repo_root: Path
) -> _ResolvedScene:
    if scene_ref.startswith("autosave:"):
        folder = scene_ref.removeprefix("autosave:")
        autosave_root = resolve_autosave_dir(repo_root)
        if autosave_root is None:
            raise HTTPException(404, "Autosave directory is disabled.")
        try:
            folder_path = resolve_autosave_folder(autosave_root, folder)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return _ResolvedScene(
            hybrid_dir=folder_path / "hybrid",
            source_path=find_autosave_source(folder_path),
            scene_ply=folder_path / "scene.ply",
            autosave_dir=folder_path,
        )

    state = request.app.state
    job = state.jobs.get(scene_ref)
    if job is None or job.get("phase") == "error":
        raise HTTPException(404, "Scene not found.")
    storage: Path = state.storage
    matches = sorted(storage.glob(f"{scene_ref}.source.*"))
    src = next((p for p in matches if p.is_file()), None)
    return _ResolvedScene(
        hybrid_dir=storage / f"{scene_ref}_hybrid",
        source_path=src,
        scene_ply=storage / f"{scene_ref}.ply",
        autosave_dir=None,
    )


def _require_source(resolved: _ResolvedScene) -> Path:
    if resolved.source_path is None or not resolved.source_path.is_file():
        raise HTTPException(
            404, "Source photo missing for this scene; cannot run detection."
        )
    return resolved.source_path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


async def _read_json_dict(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid JSON payload.") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(400, "JSON body must be an object.")
    return parsed


@router.get("/{scene_ref}/effects")
async def get_scene_effects(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Return ``effects.json`` and AI water-flow availability."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    fx = load_effects(resolved.hybrid_dir)
    ai_ok, ai_detail = ai_water_flow_status(_repo_root())
    return {
        **fx.to_dict(),
        "ai_water_flow_available": ai_ok,
        "ai_water_flow_detail": ai_detail,
    }


@router.put("/{scene_ref}/effects")
async def put_scene_effects(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Validate and persist updated ``effects.json``."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    payload = await _read_json_dict(request)
    try:
        fx = scene_effects_from_dict(payload)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Invalid effects payload: {exc}") from exc
    save_effects(resolved.hybrid_dir, fx)
    return fx.to_dict()


@router.post("/{scene_ref}/effects/auto-sky")
async def post_auto_sky(scene_ref: str, request: Request) -> dict[str, object]:
    """Synthesize building-free LaMa sky dome and near-sky clip depth."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    focal, hw, pivot = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    ensure_hybrid_manifest(
        EnsureManifestRequest(
            hybrid_dir=resolved.hybrid_dir,
            source_path=src,
            scene_ply=resolved.scene_ply,
            focal_px=focal,
            image_hw=hw,
            pivot_depth_m=pivot,
        )
    )
    req = SkyDomeRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        device=device_for(),
        focal_px=focal,
    )
    fx = await asyncio.get_running_loop().run_in_executor(
        request.app.state.pool, generate_sky_dome, req
    )
    return fx.to_dict()


@router.post("/{scene_ref}/effects/auto-lights")
async def post_auto_lights(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Detect 3D light emitters via SAM 3 + luminance peak clustering."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    focal, _, _ = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    req = LightDetectRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        device=device_for(),
        focal_px=focal,
    )
    fx = await asyncio.get_running_loop().run_in_executor(
        request.app.state.pool, detect_scene_lights, req
    )
    return fx.to_dict()


@router.post("/{scene_ref}/effects/extract-props")
async def post_extract_props(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Run tiled SAM 3 + SAM 3D hero baking + metric 3D instancing."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    body = await _read_json_dict(request)
    raw_prompt = str(body.get("prompt", "")).strip()
    prompts = (
        tuple(p.strip() for p in raw_prompt.split(",") if p.strip())
        if raw_prompt
        else DEFAULT_LANTERN_PROMPTS
    )
    num_heroes = max(1, min(3, int(body.get("heroes", 2))))
    score_thresh = float(body.get("score_threshold", 0.30))
    focal, hw, pivot = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    ensure_hybrid_manifest(
        EnsureManifestRequest(
            hybrid_dir=resolved.hybrid_dir,
            source_path=src,
            scene_ply=resolved.scene_ply,
            focal_px=focal,
            image_hw=hw,
            pivot_depth_m=pivot,
        )
    )
    req = PropExtractRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        device=device_for(),
        prompts=prompts,
        num_heroes=num_heroes,
        focal_px=focal,
        score_threshold=score_thresh,
    )
    instances = await asyncio.get_running_loop().run_in_executor(
        request.app.state.pool, extract_instanced_props, req
    )
    return {
        "count": len(instances),
        "instances": instances,
        "effects": load_effects(resolved.hybrid_dir).to_dict(),
    }


@router.post("/{scene_ref}/effects/auto-water")
async def post_auto_water(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Auto-segment water (excluding subjects) and initialize slope flow."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    focal, hw, pivot = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    ensure_hybrid_manifest(
        EnsureManifestRequest(
            hybrid_dir=resolved.hybrid_dir,
            source_path=src,
            scene_ply=resolved.scene_ply,
            focal_px=focal,
            image_hw=hw,
            pivot_depth_m=pivot,
        )
    )
    req = WaterDetectRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        device=device_for(),
        focal_px=focal,
    )
    fx = await asyncio.get_running_loop().run_in_executor(
        request.app.state.pool, detect_water_and_flow, req
    )
    return fx.to_dict()


@router.post("/{scene_ref}/effects/ai-water-flow")
async def post_ai_water_flow(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Run isolated LTX-Video + RAFT flow extraction."""
    ok, detail = ai_water_flow_status(_repo_root())
    if not ok:
        raise HTTPException(503, detail or "AI water flow unavailable.")
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    fx_cur = load_effects(resolved.hybrid_dir)
    req = AiWaterFlowRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        preset=fx_cur.water.preset,
    )
    try:
        fx = await asyncio.get_running_loop().run_in_executor(
            request.app.state.pool, run_ai_water_flow, req
        )
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    return fx.to_dict()


@router.put("/{scene_ref}/effects/flow-map")
async def put_flow_map(scene_ref: str, request: Request) -> Response:
    """Persist an updated RGBA ``flow_map.png`` edited in the Flow Brush."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    payload = await request.body()
    if not payload or not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(400, "Body must be a valid PNG image.")
    if len(payload) > MAX_FLOW_PNG_BYTES:
        raise HTTPException(413, "flow_map.png exceeds 20 MB limit.")
    resolved.hybrid_dir.mkdir(parents=True, exist_ok=True)
    target = resolved.hybrid_dir / "flow_map.png"
    tmp = resolved.hybrid_dir / "flow_map.png.tmp"
    tmp.write_bytes(payload)
    tmp.replace(target)
    return Response(status_code=204)
