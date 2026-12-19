"""Local static HTTP server for viewing hybrid Mesh + 3DGS bundles."""

from __future__ import annotations

import argparse
import mimetypes
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

_EXTRA_MIMES: dict[str, str] = {
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".css": "text/css",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".png": "image/png",
    ".ply": "application/octet-stream",
    ".wasm": "application/wasm",
}


def build_hybrid_app(hybrid_dir: Path, web_dir: Path | None = None) -> FastAPI:
    """Create a FastAPI app mounting ``hybrid_dir`` at ``/scene`` and web UI."""
    for ext, mime in _EXTRA_MIMES.items():
        mimetypes.add_type(mime, ext)
    root_web = web_dir or (Path(__file__).resolve().parents[2] / "web")
    app = FastAPI(title="Splat Studio Hybrid Viewer")
    app.mount(
        "/scene",
        StaticFiles(directory=str(hybrid_dir), html=False),
        name="scene",
    )
    app.mount(
        "/",
        StaticFiles(directory=str(root_web), html=True),
        name="web",
    )
    return app


def main(argv: list[str] | None = None) -> int:
    """Serve a hybrid ``street_3dgs.ply + objects/*.glb + scene.json`` dir."""
    parser = argparse.ArgumentParser(
        prog="splat_studio.scene_objects.serve",
        description="Serve the Hybrid Mesh + 3DGS Web Viewer locally.",
    )
    parser.add_argument("hybrid_dir", type=Path, help="Hybrid bundle folder.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    ns = parser.parse_args(argv)
    if not ns.hybrid_dir.is_dir():
        parser.error(f"Hybrid directory not found: {ns.hybrid_dir}")
    app = build_hybrid_app(ns.hybrid_dir)
    url = f"http://{ns.host}:{ns.port}/hybrid.html?scene=/scene/scene.json"
    print(f"[hybrid-viewer] Open {url}", flush=True)
    uvicorn.run(app, host=ns.host, port=ns.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
