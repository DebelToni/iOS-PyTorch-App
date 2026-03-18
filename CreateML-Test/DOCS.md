# DOCS

This is the bootstrap guide for agents working on this project.

## Project layout

- Repo root: `/Users/antonhristov/Documents/Swift/CreateML-Test`
- Main project container: `/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test`
- Xcode project: `/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/CreateML-Test.xcodeproj`
- iOS app sources: `/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/CreateML-Test`
- Python conversion tools: `/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch`

## Python environment

- Preferred venv: `/Volumes/SSD/v/torch39`
- HF cache root: `/Volumes/SSD/huggingface`

Install/refresh dependencies:

```bash
/Volumes/SSD/v/torch39/bin/python -m pip install --upgrade pip
/Volumes/SSD/v/torch39/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 datasets==2.21.0 huggingface_hub==0.24.6 coremltools==8.3.0 pillow scipy albumentations opencv-python-headless
```

## Train and convert EMNIST digit model

```bash
HF_HOME="/Volumes/SSD/huggingface" \
HF_DATASETS_CACHE="/Volumes/SSD/huggingface/datasets" \
HF_HUB_CACHE="/Volumes/SSD/huggingface/hub" \
/Volumes/SSD/v/torch39/bin/python \
  "/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/train_convert_emnist.py" \
  --epochs 1 \
  --max-train-samples 10000 \
  --max-test-samples 2000
```

Output location:

- `/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/CreateML-Test/Models`

## Convert PicoYOLO checkpoint to CoreML

Uses checkpoint:

- `/Volumes/SSD/PicoYOLO-v1/checkpoints/finetune_320_best_model.pth.tar`

Command:

```bash
/Volumes/SSD/v/torch39/bin/python \
  "/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/export_picoyolo_coreml.py"
```

## Export CoreML GEMM benchmark model

Command:

```bash
/Volumes/SSD/v/torch39/bin/python \
  "/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/export_coreml_gemm_bench.py"
```

## Build app from CLI

Simulator build:

```bash
xcodebuild -project "/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/CreateML-Test.xcodeproj" -scheme "CreateML-Test" -destination "generic/platform=iOS Simulator" build
```

Device build (without signing, CI-style check):

```bash
xcodebuild -project "/Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/CreateML-Test.xcodeproj" -scheme "CreateML-Test" -destination "generic/platform=iOS" CODE_SIGNING_ALLOWED=NO build
```

## App modes

- `Paper -> Digit`: in-app CreateML gate, then digit classifier.
- `PicoYOLO`: photo mode and live camera mode (center crop to 320x320).
- `Benchmarks`: PicoYOLO max FPS benchmark and CoreML GEMM FLOPS benchmark.
