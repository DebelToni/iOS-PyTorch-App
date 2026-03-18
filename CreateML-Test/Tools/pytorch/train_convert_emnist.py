#!/usr/bin/env python3

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Optional

import coremltools as ct
import numpy as np
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


DEFAULT_HF_HOME = "/Volumes/SSD/huggingface"
os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(Path(os.environ["HF_HOME"]) / "datasets"))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IOS_APP_DIR = PROJECT_ROOT / "CreateML-Test"


class EMNISTHFDataset(Dataset):
    def __init__(self, split: str, max_samples: Optional[int], seed: int):
        ds = load_dataset(
            "randall-lab/emnist",
            name="digits",
            split=split,
            trust_remote_code=True,
        )
        if max_samples is not None and max_samples < len(ds):
            ds = ds.shuffle(seed=seed).select(range(max_samples))
        self.ds = ds
        self.transform = transforms.Compose(
            [
                transforms.Resize((28, 28)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        image = row["image"].convert("RGB")
        x = self.transform(image)
        y = int(row["label"])
        return x, y


class TinyDigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * y.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_samples += int(y.size(0))

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += float(loss.item()) * y.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_samples += int(y.size(0))

    return total_loss / total_samples, total_correct / total_samples


def convert_to_coreml(model: nn.Module, output_path: Path):
    model = model.to("cpu").eval()
    example = torch.rand(1, 3, 28, 28)
    traced = torch.jit.trace(model, example)

    labels = [str(i) for i in range(10)]
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.ImageType(
                name="image",
                shape=example.shape,
                scale=1 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        classifier_config=ct.ClassifierConfig(labels),
        minimum_deployment_target=ct.target.iOS15,
    )
    mlmodel.author = "CreateML-Test"
    mlmodel.license = "For demo use"
    mlmodel.short_description = "EMNIST digit classifier trained in PyTorch and converted to Core ML"
    mlmodel.input_description["image"] = "RGB image that contains a digit"
    mlmodel.output_description["classLabel"] = "Predicted digit label"

    if output_path.exists():
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()

    mlmodel.save(str(output_path))


def main():
    parser = argparse.ArgumentParser(description="Train EMNIST digits in PyTorch and convert to Core ML")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=IOS_APP_DIR / "Models",
    )
    parser.add_argument("--model-name", type=str, default="DigitClassifier")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=30000)
    parser.add_argument("--max-test-samples", type=int, default=5000)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    if torch.backends.mps.is_available() and not args.force_cpu:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    print(f"HF_HOME: {os.environ['HF_HOME']}")
    print(f"HF_DATASETS_CACHE: {os.environ['HF_DATASETS_CACHE']}")

    train_ds = EMNISTHFDataset("train", args.max_train_samples, args.seed)
    test_ds = EMNISTHFDataset("test", args.max_test_samples, args.seed)
    print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TinyDigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.output_dir / f"{args.model_name}.pt"
    torch.save(model.to("cpu").state_dict(), weights_path)

    package_path = args.output_dir / f"{args.model_name}.mlpackage"
    convert_to_coreml(model, package_path)

    metadata = {
        "dataset": "randall-lab/emnist (digits)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "max_train_samples": args.max_train_samples,
        "max_test_samples": args.max_test_samples,
        "weights_path": str(weights_path),
        "mlpackage_path": str(package_path),
        "device": str(device),
    }
    metadata_path = args.output_dir / f"{args.model_name}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved weights: {weights_path}")
    print(f"Saved Core ML package: {package_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
