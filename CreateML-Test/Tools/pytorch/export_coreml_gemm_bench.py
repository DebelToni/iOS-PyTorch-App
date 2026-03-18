#!/usr/bin/env python3

import argparse
import json
import shutil
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IOS_APP_DIR = PROJECT_ROOT / "CreateML-Test"


class GemmBench(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


def main():
    parser = argparse.ArgumentParser(description="Export CoreML GEMM benchmark model")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=IOS_APP_DIR / "Models",
    )
    parser.add_argument("--model-name", type=str, default="CoreMLGEMM1024")
    args = parser.parse_args()

    model = GemmBench().eval()
    a = torch.rand(args.m, args.k, dtype=torch.float32)
    b = torch.rand(args.k, args.n, dtype=torch.float32)
    traced = torch.jit.trace(model, (a, b))

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        inputs=[
            ct.TensorType(name="a", shape=a.shape, dtype=np.float32),
            ct.TensorType(name="b", shape=b.shape, dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="out")],
    )

    mlmodel.author = "CreateML-Test"
    mlmodel.short_description = "Synthetic GEMM benchmark model for CoreML throughput"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.model_name}.mlpackage"
    if out_path.exists():
        if out_path.is_dir():
            shutil.rmtree(out_path)
        else:
            out_path.unlink()
    mlmodel.save(str(out_path))

    metadata = {
        "model": str(out_path),
        "m": args.m,
        "k": args.k,
        "n": args.n,
        "ops_per_inference": int(2 * args.m * args.k * args.n),
    }
    meta_path = args.output_dir / f"{args.model_name}_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved CoreML GEMM model: {out_path}")
    print(f"Saved metadata: {meta_path}")


if __name__ == "__main__":
    main()
