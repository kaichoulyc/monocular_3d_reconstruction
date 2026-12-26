"""FastAPI routes for scene effects, lights, props, and water."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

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
from splat_studio.scene_effects.water import (
    WaterDetectRequest,
    detect_water_and_flow,
)
from splat_studio.scene_objects.blender_export import (
    DEFAULT_MAX_SPLATS,
    VALID_BLENDER_SHADING,
    VALID_SPLAT_MODES,
    BlenderExportOptions,
    blender_status,
    build_blend_file,
    export_combined_glb,
    find_blender_executable,
    launch_in_blender,
    write_blender_script,
)
from splat_studio.scene_objects.lantern_assets import (
    DEFAULT_LANTERN_PROMPTS,
    VALID_DISPLAY_MODES,
    VALID_RECON_MODES,
    PropExtractRequest,
    extract_props_bundle,
    parse_prompts,
    remove_manifest_props,
    update_manifest_visibility,
)
from splat_studio.scene_objects.prop_inpaint import (
    CutoutInpaintRequest,
    apply_prop_cutout_inpaint,
    restore_street_from_backup,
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
    """Run multi-prompt SAM 3 + SAM 3D extraction and merge into manifest."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    body = await _read_json_dict(request)
    raw_prompts = body.get("prompts")
    has_prompts_list = isinstance(raw_prompts, list) and len(raw_prompts) > 0
    if isinstance(raw_prompts, list) and len(raw_prompts) > 0:
        prompts = parse_prompts([str(x) for x in raw_prompts])
    else:
        prompts = parse_prompts(str(body.get("prompt", "")))
    if not prompts:
        prompts = DEFAULT_LANTERN_PROMPTS
    default_mode = "unique" if has_prompts_list else "instanced"
    mode = str(body.get("mode", default_mode)).strip().lower()
    if mode not in VALID_RECON_MODES:
        raise HTTPException(
            400, f"Invalid mode {mode!r}; expected one of {VALID_RECON_MODES}."
        )
    num_heroes = max(1, min(3, int(body.get("heroes", 2))))
    max_per_prompt = max(1, min(24, int(body.get("max_per_prompt", 8))))
    score_thresh = float(body.get("score_threshold", 0.30))
    cutout_inpaint = bool(body.get("cutout_inpaint", False))
    replace_existing = bool(body.get("replace_existing", False))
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
        recon_mode=mode,
        num_heroes=num_heroes,
        max_per_prompt=max_per_prompt,
        focal_px=focal,
        score_threshold=score_thresh,
        cutout_inpaint=cutout_inpaint,
        replace_existing=replace_existing,
    )
    res = await asyncio.get_running_loop().run_in_executor(
        request.app.state.pool, extract_props_bundle, req
    )
    return {
        "count": res.total_prompt_items,
        "objects_added": len(res.objects_added),
        "instances_added": len(res.instances_added),
        "objects": list(res.objects_added),
        "instances": list(res.instances_added),
        "cutout": (res.cutout_result.to_dict() if res.cutout_result else None),
        "effects": load_effects(resolved.hybrid_dir).to_dict(),
    }


@router.patch("/{scene_ref}/props/visibility")
async def patch_props_visibility(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Persist per-item ``mesh | splat | off`` display state in manifest."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    body = await _read_json_dict(request)
    raw_updates = body.get("updates")
    if not isinstance(raw_updates, dict):
        raise HTTPException(400, "Field 'updates' must be an object.")
    cleaned: dict[str, str] = {}
    for k, v in raw_updates.items():
        mode = str(v).strip().lower()
        if mode not in VALID_DISPLAY_MODES:
            raise HTTPException(400, f"Invalid display mode: {v!r}.")
        cleaned[str(k)] = mode
    try:
        updated = update_manifest_visibility(resolved.hybrid_dir, cleaned)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"updated": updated}


@router.post("/{scene_ref}/props/remove")
async def post_remove_props(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Remove prompt-extracted items by category prompt or explicit IDs."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    body = await _read_json_dict(request)
    prompt = str(body["prompt"]) if body.get("prompt") is not None else None
    raw_ids = body.get("ids")
    ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else []
    if not prompt and not ids:
        raise HTTPException(400, "Provide 'prompt' or 'ids' to remove.")
    try:
        summary = remove_manifest_props(
            resolved.hybrid_dir, prompt=prompt, ids=ids
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {
        **summary,
        "effects": load_effects(resolved.hybrid_dir).to_dict(),
    }


@router.post("/{scene_ref}/props/cutout-inpaint")
async def post_cutout_inpaint_props(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Cut out active prompt items from street PLY and inpaint holes."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    src = _require_source(resolved)
    body = await _read_json_dict(request)
    raw_ids = body.get("item_ids")
    item_ids = (
        tuple(str(x) for x in raw_ids) if isinstance(raw_ids, list) else None
    )
    dilate_px = max(0, min(24, int(body.get("dilate_px", 6))))
    focal, _, _ = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    req = CutoutInpaintRequest(
        source_path=src,
        hybrid_dir=resolved.hybrid_dir,
        device=device_for(),
        focal_px=focal,
        item_ids=item_ids,
        dilate_px=dilate_px,
    )
    try:
        res = await asyncio.get_running_loop().run_in_executor(
            request.app.state.pool, apply_prop_cutout_inpaint, req
        )
    except FileNotFoundError as exc:
        raise HTTPException(400, str(exc)) from exc
    return res.to_dict()


@router.post("/{scene_ref}/props/restore-street")
async def post_restore_street(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Restore ``street_3dgs.ply`` losslessly from ``street_3dgs_base.ply``."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    try:
        res = restore_street_from_backup(resolved.hybrid_dir)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return res.to_dict()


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


def _ensure_blender_manifest(resolved: _ResolvedScene) -> Path:
    scene_json = resolved.hybrid_dir / "scene.json"
    if scene_json.is_file():
        return scene_json
    if not resolved.scene_ply.is_file():
        raise HTTPException(
            404, "Hybrid scene manifest not found for this scene."
        )
    focal, hw, pivot = read_camera_meta_from_scene(
        resolved.hybrid_dir, resolved.autosave_dir
    )
    return ensure_hybrid_manifest(
        EnsureManifestRequest(
            hybrid_dir=resolved.hybrid_dir,
            source_path=resolved.source_path,
            scene_ply=resolved.scene_ply,
            focal_px=focal,
            image_hw=hw,
            pivot_depth_m=pivot,
        )
    )


def _parse_blender_options(body: dict[str, Any]) -> BlenderExportOptions:
    shading = str(body.get("shading", "unlit")).strip().lower()
    if shading not in VALID_BLENDER_SHADING:
        shading = "unlit"
    splat_mode = str(body.get("splat_mode", "auto")).strip().lower()
    if splat_mode not in VALID_SPLAT_MODES:
        splat_mode = "auto"
    raw_max = body.get("max_splats", DEFAULT_MAX_SPLATS)
    max_splats = max(0, min(2_500_000, int(raw_max)))
    return BlenderExportOptions(
        shading=shading,
        include_splats=bool(body.get("include_splats", True)),
        include_fused=bool(body.get("include_fused", False)),
        max_splats=max_splats,
        splat_mode=splat_mode,
    )


def _resolve_requested_blender_bin(body: dict[str, Any]) -> Path | None:
    raw_bin = body.get("blender_path")
    override = str(raw_bin).strip() if raw_bin is not None else None
    try:
        return find_blender_executable(override or None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/{scene_ref}/blender/status")
async def get_blender_status(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Return local Blender availability and existing export artifacts."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    st = blender_status()
    hdir = resolved.hybrid_dir
    return {
        "available": st.available,
        "blender_path": st.executable,
        "detail": st.detail,
        "hybrid_dir": str(hdir),
        "has_scene_json": (hdir / "scene.json").is_file(),
        "script_exists": (hdir / "open_in_blender.py").is_file(),
        "blend_exists": (hdir / "hybrid_scene.blend").is_file(),
        "glb_exists": (hdir / "hybrid_meshes.glb").is_file(),
    }


async def _run_blender_glb_action(
    request: Request, hybrid_dir: Path, base_url: str
) -> dict[str, object]:
    try:
        glb_path = await asyncio.get_running_loop().run_in_executor(
            request.app.state.pool, export_combined_glb, hybrid_dir
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "action": "glb",
        "glb_path": str(glb_path),
        "glb_url": f"{base_url}/meshes.glb",
    }


def _run_blender_script_action(
    hybrid_dir: Path,
    opts: BlenderExportOptions,
    exe: Path | None,
    base_url: str,
) -> dict[str, object]:
    script_path = write_blender_script(hybrid_dir, options=opts)
    bl_bin = str(exe) if exe is not None else "blender"
    cmd = f'"{bl_bin}" --python "{script_path}" -- --scene-dir "{hybrid_dir}"'
    return {
        "action": "script",
        "script_path": str(script_path),
        "script_url": f"{base_url}/script",
        "command": cmd,
        "blender_available": exe is not None,
        "blender_path": str(exe) if exe is not None else None,
    }


async def _run_blender_build_action(
    request: Request,
    hybrid_dir: Path,
    opts: BlenderExportOptions,
    exe: Path,
    base_url: str,
) -> dict[str, object]:
    try:
        blend_path = await asyncio.get_running_loop().run_in_executor(
            request.app.state.pool,
            build_blend_file,
            hybrid_dir,
            None,
            opts,
            exe,
        )
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc
    return {
        "action": "build_blend",
        "script_path": str(hybrid_dir / "open_in_blender.py"),
        "blend_path": str(blend_path),
        "blend_url": f"{base_url}/blend",
        "blender_path": str(exe),
    }


@router.post("/{scene_ref}/blender/export")
async def post_blender_export(
    scene_ref: str, request: Request
) -> dict[str, object]:
    """Generate Blender script, launch GUI, build ``.blend``, or pack GLB."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    _ensure_blender_manifest(resolved)
    body = await _read_json_dict(request)
    action = str(body.get("action", "script")).strip().lower()
    if action not in ("script", "launch", "build_blend", "glb"):
        raise HTTPException(400, f"Invalid Blender action: {action!r}.")
    opts = _parse_blender_options(body)
    base_url = f"/api/scenes/{quote(scene_ref, safe='')}/blender"
    if action == "glb":
        return await _run_blender_glb_action(
            request, resolved.hybrid_dir, base_url
        )
    exe = _resolve_requested_blender_bin(body)
    if action == "script":
        return _run_blender_script_action(
            resolved.hybrid_dir, opts, exe, base_url
        )
    if exe is None:
        raise HTTPException(
            503,
            "Blender executable not found. Install Blender 3.6+ or set "
            "SPLAT_BLENDER_BIN.",
        )
    if action == "launch":
        script_path = launch_in_blender(
            resolved.hybrid_dir, options=opts, blender_bin=exe
        )
        return {
            "action": "launch",
            "launched": True,
            "script_path": str(script_path),
            "blender_path": str(exe),
        }
    return await _run_blender_build_action(
        request, resolved.hybrid_dir, opts, exe, base_url
    )


@router.get("/{scene_ref}/blender/script")
async def get_blender_script(scene_ref: str, request: Request) -> FileResponse:
    """Download ``open_in_blender.py`` (generating it if not yet written)."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    _ensure_blender_manifest(resolved)
    target = resolved.hybrid_dir / "open_in_blender.py"
    if not target.is_file():
        write_blender_script(resolved.hybrid_dir, output_path=target)
    return FileResponse(
        target,
        media_type="text/x-python",
        filename="open_in_blender.py",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{scene_ref}/blender/blend")
async def get_blender_blend(scene_ref: str, request: Request) -> FileResponse:
    """Download built ``hybrid_scene.blend`` if available."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    target = resolved.hybrid_dir / "hybrid_scene.blend"
    if not target.is_file():
        raise HTTPException(
            404, "hybrid_scene.blend not built yet. Run build_blend first."
        )
    return FileResponse(
        target,
        media_type="application/octet-stream",
        filename="hybrid_scene.blend",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/{scene_ref}/blender/meshes.glb")
async def get_blender_combined_glb(
    scene_ref: str, request: Request
) -> FileResponse:
    """Download combined ``hybrid_meshes.glb`` if available."""
    resolved = _resolve_scene_ref(request, scene_ref, _repo_root())
    target = resolved.hybrid_dir / "hybrid_meshes.glb"
    if not target.is_file():
        raise HTTPException(
            404, "hybrid_meshes.glb not exported yet. Run glb export first."
        )
    return FileResponse(
        target,
        media_type="model/gltf-binary",
        filename="hybrid_meshes.glb",
        headers={"Cache-Control": "no-cache"},
    )
