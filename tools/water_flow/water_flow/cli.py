"""CLI running LTX-Video I2V + RAFT optical flow to produce flow_map.png."""

from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from water_flow.flow_encode import aggregate_and_encode_flow

DEFAULT_MODEL_ID = "Lightricks/LTX-Video"
DEFAULT_NEG_PROMPT = (
    "camera movement, pan, zoom, tilt, dolly, shake, moving birds, "
    "moving boats, moving people, distorted geometry, flicker"
)


@dataclass(frozen=True)
class FlowCliConfig:
    """Bundled CLI parameters for LTX-Video + RAFT extraction."""

    source_image: Path
    water_mask: Path
    output_png: Path
    prompt: str
    frames: int = 25
    width: int = 768
    height: int = 512
    steps: int = 20
    seed: int = 42
    model_id: str = DEFAULT_MODEL_ID


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _align_32(val: int) -> int:
    return max(256, (val // 32) * 32)


def _generate_i2v_frames(cfg: FlowCliConfig) -> list[npt.NDArray[np.uint8]]:
    from diffusers import LTXImageToVideoPipeline

    pipe_cls: Any = LTXImageToVideoPipeline  # untyped diffusers API.
    pipe = pipe_cls.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    with Image.open(cfg.source_image) as raw:
        img = raw.convert("RGB").resize(
            (cfg.width, cfg.height), Image.Resampling.LANCZOS
        )
    gen = torch.Generator(device="cuda").manual_seed(cfg.seed)
    try:
        result = pipe(
            image=img,
            prompt=cfg.prompt,
            negative_prompt=DEFAULT_NEG_PROMPT,
            width=cfg.width,
            height=cfg.height,
            num_frames=cfg.frames,
            num_inference_steps=cfg.steps,
            generator=gen,
        )
        raw_frames = result.frames[0]
        return [
            np.asarray(f.convert("RGB"), dtype=np.uint8)
            if isinstance(f, Image.Image)
            else np.asarray(f, dtype=np.uint8)
            for f in raw_frames
        ]
    finally:
        del pipe
        _clear_cuda()


def _compute_raft_flows(
    frames: list[npt.NDArray[np.uint8]],
) -> npt.NDArray[np.float32]:
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.DEFAULT
    transforms = weights.transforms()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = raft_large(weights=weights, progress=False).to(device).eval()
    flows: list[npt.NDArray[np.float32]] = []
    try:
        with torch.inference_mode():
            for idx in range(len(frames) - 1):
                t1 = torch.from_numpy(frames[idx]).permute(2, 0, 1)
                t2 = torch.from_numpy(frames[idx + 1]).permute(2, 0, 1)
                b1, b2 = transforms(t1.unsqueeze(0), t2.unsqueeze(0))
                pred = model(b1.to(device), b2.to(device))[-1]
                uv = pred[0].permute(1, 2, 0).float().cpu().numpy()
                flows.append(np.asarray(uv, dtype=np.float32))
    finally:
        del model
        _clear_cuda()
    return np.stack(flows, axis=0)


def _save_mask_matched(
    mask_path: Path, hw: tuple[int, int]
) -> npt.NDArray[np.float32]:
    with Image.open(mask_path) as raw:
        gray = np.asarray(raw.convert("L"), dtype=np.float32) / 255.0
    if gray.shape[:2] != hw:
        gray = np.asarray(
            cv2.resize(gray, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    return gray


def _parse_args(argv: list[str] | None) -> FlowCliConfig:
    parser = argparse.ArgumentParser(
        prog="water-flow",
        description="Extract dense water flow_map.png via LTX-Video + RAFT.",
    )
    parser.add_argument("source_image", type=Path)
    parser.add_argument("--water-mask", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "locked tripod camera, realistic flowing water animation, "
            "completely motionless rocks, boats, birds, and buildings"
        ),
    )
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    ns = parser.parse_args(argv)
    return FlowCliConfig(
        source_image=ns.source_image,
        water_mask=ns.water_mask,
        output_png=ns.output,
        prompt=str(ns.prompt),
        frames=max(9, int(ns.frames)),
        width=_align_32(int(ns.width)),
        height=_align_32(int(ns.height)),
        steps=max(4, int(ns.steps)),
        seed=int(ns.seed),
        model_id=str(ns.model_id),
    )


def main(argv: list[str] | None = None) -> int:
    """Execute LTX-Video generation and RAFT optical flow extraction."""
    cfg = _parse_args(argv)
    if not cfg.source_image.is_file() or not cfg.water_mask.is_file():
        print("Error: source_image or water_mask missing.", file=sys.stderr)
        return 1
    if not torch.cuda.is_available():
        print("Error: CUDA GPU required for water-flow.", file=sys.stderr)
        return 1
    print(
        f"[water-flow] Generating {cfg.frames} frames "
        f"({cfg.width}x{cfg.height})...",
        file=sys.stderr,
        flush=True,
    )
    frames = _generate_i2v_frames(cfg)
    print(
        "[water-flow] Computing RAFT optical flow on "
        f"{len(frames) - 1} pairs...",
        file=sys.stderr,
        flush=True,
    )
    flows_uv = _compute_raft_flows(frames)
    with Image.open(cfg.water_mask) as raw_m:
        orig_hw = (raw_m.height, raw_m.width)
    mask_work = _save_mask_matched(cfg.water_mask, (cfg.height, cfg.width))
    rgba = aggregate_and_encode_flow(flows_uv, mask_work, out_hw=orig_hw)
    cfg.output_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.output_png.with_suffix(".png.tmp")
    Image.fromarray(rgba, mode="RGBA").save(tmp, format="PNG")
    tmp.replace(cfg.output_png)
    print(
        f"[water-flow] Wrote flow map to {cfg.output_png}",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
