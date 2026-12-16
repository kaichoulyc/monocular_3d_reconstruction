"""Save the original SHARP weights needed by the CPU decoder."""
import argparse
from pathlib import Path

import torch

from sharp_studio.model import CHECKPOINT

PREFIXES = tuple(f"monodepth_model.monodepth_predictor.encoder.{kind}_encoder."
                 for kind in ("patch", "image"))


def pack(source: Path, destination: Path):
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    decoder = {name: weight for name, weight in state.items() if not name.startswith(PREFIXES)}
    if len(decoder) == len(state):
        raise ValueError("The checkpoint has no transformer encoder weights.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    torch.save(decoder, temporary)
    temporary.replace(destination)
    print(f"{destination}: {destination.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=Path("models/runtime.pt"))
    args = parser.parse_args()
    pack(args.checkpoint, args.output)
