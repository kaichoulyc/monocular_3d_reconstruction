"""Compile split SHARP transformer graphs for the RK3588."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path


def check(result, action):
    if result != 0:
        raise RuntimeError(f"{action} returned {result}")


def compile_stage(source, target, dataset, verbose):
    from rknn.api import RKNN

    rknn = RKNN(verbose=verbose)
    staging = target.with_name(f".{target.name}.tmp.rknn")
    start = time.monotonic()
    try:
        check(rknn.config(target_platform="rk3588", optimization_level=3), "Configuration")
        check(rknn.load_onnx(model=str(source)), "ONNX load")
        check(rknn.build(do_quantization=dataset is not None,
                         dataset=str(dataset) if dataset else None), "RKNN build")
        check(rknn.export_rknn(str(staging)), "RKNN export")
        staging.replace(target)
        print(f"{target.name}: {target.stat().st_size / 2**20:.1f} MiB, "
              f"{time.monotonic() - start:.1f} sec", flush=True)
    finally:
        staging.unlink(missing_ok=True)
        rknn.release()


def main(args):
    specs = json.loads((args.source / "stages.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    manifest.unlink(missing_ok=True)
    for stage in (*specs["patch"], *specs["image"]):
        name = stage["name"]
        source = args.source / f"{name}.onnx"
        target = args.output / f"{name}.rknn"
        sidecar = target.with_suffix(".json")
        with source.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        dataset = None
        if args.calibration is not None:
            dataset = (args.calibration / name / "dataset.txt").resolve()
            if not dataset.is_file():
                raise FileNotFoundError(dataset)
        identity = {
            "onnx_sha256": checksum, "toolkit": importlib.metadata.version("rknn-toolkit2"),
            "precision": "int8" if dataset else "fp16",
        }
        if not dataset and args.resume and target.is_file() and sidecar.is_file():
            if json.loads(sidecar.read_text()) == identity:
                print(f"Reusing {name}", flush=True)
                continue
        print(f"Compiling {name}", flush=True)
        compile_stage(source, target, dataset, args.verbose)
        sidecar.write_text(json.dumps(identity) + "\n")
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps({
        "target": "rk3588", "precision": "int8" if args.calibration else "fp16",
        "stages": specs,
    }, indent=2) + "\n")
    os.replace(temp, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("models/onnx"))
    parser.add_argument("--output", type=Path, default=Path("models/rknn"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    main(parser.parse_args())
