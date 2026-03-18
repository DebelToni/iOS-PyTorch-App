#!/usr/bin/env python3

import argparse
import json
import shutil
import sys
from pathlib import Path

import coremltools as ct
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IOS_APP_DIR = PROJECT_ROOT / "CreateML-Test"


PICOYOLO_ROOT = Path("/Volumes/SSD/PicoYOLO-v1")
if str(PICOYOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(PICOYOLO_ROOT))

from picoyolo.model.picoyolo import PicoYOLO  # noqa: E402


class PicoYOLOCoreMLWrapper(torch.nn.Module):
    def __init__(self, model: PicoYOLO):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)
        p3, p4, p5 = preds
        p3_cls, p3_box = p3
        p4_cls, p4_box = p4
        p5_cls, p5_box = p5
        return p3_cls, p3_box, p4_cls, p4_box, p5_cls, p5_box


def load_checkpoint_state_dict(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        if checkpoint.get("ema") is not None:
            state_dict = checkpoint["ema"]
        elif checkpoint.get("state_dict") is not None:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
    return cleaned


def main():
    parser = argparse.ArgumentParser(description="Export PicoYOLO 320 checkpoint to Core ML")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/Volumes/SSD/PicoYOLO-v1/checkpoints/finetune_320_best_model.pth.tar"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=IOS_APP_DIR / "Models",
    )
    parser.add_argument("--model-name", type=str, default="PicoYOLO320")
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--image-size", type=int, default=320)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = PicoYOLO(num_classes=args.num_classes).eval()
    state_dict = load_checkpoint_state_dict(args.checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")

    wrapped = PicoYOLOCoreMLWrapper(model).eval()
    example = torch.randn(1, 3, args.image_size, args.image_size)
    traced = torch.jit.trace(wrapped, example)

    output_types = [
        ct.TensorType(name="p3_cls"),
        ct.TensorType(name="p3_box"),
        ct.TensorType(name="p4_cls"),
        ct.TensorType(name="p4_box"),
        ct.TensorType(name="p5_cls"),
        ct.TensorType(name="p5_box"),
    ]

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        inputs=[
            ct.ImageType(
                name="image",
                shape=example.shape,
                scale=1 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=output_types,
    )

    mlmodel.author = "PicoYOLO-v1 integration"
    mlmodel.license = "For demo use"
    mlmodel.short_description = "PicoYOLO 320 detector exported from PyTorch"
    mlmodel.input_description["image"] = "Input RGB image for 320x320 PicoYOLO detection"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.model_name}.mlpackage"
    if out_path.exists():
        if out_path.is_dir():
            shutil.rmtree(out_path)
        else:
            out_path.unlink()

    mlmodel.save(str(out_path))

    metadata = {
        "checkpoint": str(args.checkpoint),
        "output": str(out_path),
        "num_classes": args.num_classes,
        "image_size": args.image_size,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }
    metadata_path = args.output_dir / f"{args.model_name}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved Core ML package: {out_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
