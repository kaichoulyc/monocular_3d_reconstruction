from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from sharp_studio.rknn_native import Stage


class RuntimeEncoder(nn.Module):
    """Run the original SHARP transformer stages for each 384 px tile."""

    num_prefix_tokens = 1

    def __init__(self, directory: Path, kind: str, core: str):
        super().__init__()
        self.intermediate_features_ids = [5, 11, 17, 23] if kind == "patch" else None
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["target"] != "rk3588":
            raise ValueError("The bundle must target rk3588.")
        self.lanes = []
        self.on_start = None
        self.on_tile = None
        self.last_elapsed = 0.0
        cores = ("0", "1", "2") if core == "parallel" and kind == "patch" else (
            "all" if core == "parallel" else core,
        )
        try:
            for lane, mask in enumerate(cores):
                stages = []
                self.lanes.append(stages)
                for index, stage in enumerate(manifest["stages"][kind]):
                    path = directory / f"{stage['name']}.rknn"
                    source = self.lanes[0][index][0] if lane else None
                    stages.append((Stage(path, stage["outputs"], mask, source), stage["outputs"]))
        except Exception:
            self.close()
            raise

    def close(self):
        for stages in reversed(self.lanes):
            for engine, _ in stages:
                engine.close()
        self.lanes.clear()

    def reshape_feature(self, tokens):
        return tokens[:, self.num_prefix_tokens:].reshape(-1, 24, 24, 1024).permute(0, 3, 1, 2)

    @staticmethod
    def infer_tile(stages, tile):
        value = np.ascontiguousarray(tile[None], dtype=np.float32)
        taps = {}
        for engine, names in stages:
            outputs = engine.infer(value)
            for name, output in zip(names, outputs, strict=True):
                if name.startswith("tap"):
                    taps[int(name[3:]) - 1] = output[:, :, 0, :].transpose(0, 2, 1)
            value = outputs[0]
        return value, taps

    def forward(self, images):
        images = images.detach().numpy()
        start = perf_counter()
        if self.on_start is not None:
            self.on_start()

        results = []
        completed = 0

        def report_tile():
            nonlocal completed
            completed += 1
            if self.on_tile is not None:
                self.on_tile(completed, len(images))

        if len(self.lanes) == 1:
            for tile in images:
                results.append(self.infer_tile(self.lanes[0], tile))
                report_tile()
        else:
            # Each worker owns its contexts for all four stages; preserve tile
            # order for the spatial merge even if a worker finishes early.
            with ThreadPoolExecutor(max_workers=len(self.lanes)) as pool:
                for offset in range(0, len(images), len(self.lanes)):
                    batch = images[offset:offset + len(self.lanes)]
                    outputs = [None] * len(batch)
                    pending = {
                        pool.submit(self.infer_tile, stages, tile): index
                        for index, (stages, tile) in enumerate(zip(self.lanes, batch))
                    }
                    for future in as_completed(pending):
                        outputs[pending[future]] = future.result()
                        report_tile()
                    results.extend(outputs)

        features, taps = zip(*results, strict=True)
        self.last_elapsed = perf_counter() - start
        return torch.from_numpy(np.concatenate(features)), {
            key: torch.from_numpy(np.concatenate([tile[key] for tile in taps])) for key in taps[0]
        }
