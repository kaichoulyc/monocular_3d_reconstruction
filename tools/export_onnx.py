"""Export fixed-shape SHARP ViT stages from Apple's checkpoint."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from torch import nn

from sharp_studio.model import CHECKPOINT, empty_weights, model_sources


class TransformerStage(nn.Module):
    def __init__(self, encoder, begin: int, end: int, kind: str):
        super().__init__()
        self.encoder = encoder
        self.begin = begin
        self.end = end
        self.taps = [n for n in (6, 12) if kind == "patch" and begin < n <= end]

    @property
    def outputs(self):
        outputs = ["feature" if self.end == 24 else "tokens"]
        return outputs + [f"tap{tap}" for tap in self.taps]

    def forward(self, value):
        if self.begin == 0:
            value = self.encoder._pos_embed(self.encoder.patch_embed(value))
        else:
            value = value.squeeze(2).transpose(1, 2)
        taps = []
        for index in range(self.begin, self.end):
            value = self.encoder.blocks[index](value)
            if index + 1 in self.taps:
                taps.append(value.transpose(1, 2).unsqueeze(2))
        if self.end == 24:
            value = self.encoder.reshape_feature(self.encoder.norm(value))
        else:
            value = value.transpose(1, 2).unsqueeze(2)
        return (value, *taps)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    specs = {}
    torch.set_num_threads(2)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with model_sources():
        create_vit = importlib.import_module("sharp.models.encoders.vit_encoder").create_vit
        for kind in ("patch", "image"):
            with empty_weights():
                encoder = create_vit()
            encoder.head = nn.Identity()
            prefix = f"monodepth_model.monodepth_predictor.encoder.{kind}_encoder."
            expected = encoder.state_dict()
            encoder.load_state_dict({key: weights[prefix + key] for key in expected}, assign=True)
            encoder.eval()
            for block in encoder.blocks:
                block.attn.fused_attn = False

            specs[kind] = []
            for begin in range(0, 24, args.blocks):
                end = min(begin + args.blocks, 24)
                stage = TransformerStage(encoder, begin, end, kind).eval()
                name = f"{kind}_{begin:02d}_{end:02d}"
                filename = args.output / f"{name}.onnx"
                specs[kind].append({"name": name, "outputs": stage.outputs})
                if args.resume and filename.is_file():
                    continue

                shape = (1, 3, 384, 384) if begin == 0 else (1, 1024, 1, 577)
                example = torch.zeros(shape)
                print(f"Exporting {name}", flush=True)
                with torch.inference_mode():
                    temp = filename.with_suffix(".tmp")
                    torch.onnx.export(
                        stage, (example,), str(temp), input_names=["input"],
                        output_names=stage.outputs, opset_version=17,
                        dynamo=False, do_constant_folding=True,
                    )
                    temp.replace(filename)
    (args.output / "stages.json").write_text(json.dumps(specs, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=Path("models/onnx"))
    parser.add_argument("--blocks", type=int, choices=(3, 4, 6, 8, 12, 24), default=6)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
