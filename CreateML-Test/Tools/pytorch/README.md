# PyTorch -> Core ML (EMNIST digits)

This folder trains a tiny digit CNN in PyTorch on `randall-lab/emnist` and converts it to Core ML.

## Environment used

- Compatible venv created at: `/Volumes/SSD/v/torch39`
- Hugging Face cache used: `/Volumes/SSD/huggingface`

## Install

```bash
/Volumes/SSD/v/torch39/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 datasets==2.21.0 huggingface_hub==0.24.6 coremltools==8.3.0 pillow scipy
```

## Train + convert

```bash
HF_HOME="/Volumes/SSD/huggingface" \
HF_DATASETS_CACHE="/Volumes/SSD/huggingface/datasets" \
HF_HUB_CACHE="/Volumes/SSD/huggingface/hub" \
/Volumes/SSD/v/torch39/bin/python /Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/train_convert_emnist.py \
  --epochs 1 \
  --max-train-samples 10000 \
  --max-test-samples 2000
```

Generated artifacts are written to `CreateML-Test/CreateML-Test/Models/`.

## Export PicoYOLO 320 checkpoint to Core ML

Using your friend's repo at `/Volumes/SSD/PicoYOLO-v1` and the checkpoint `checkpoints/finetune_320_best_model.pth.tar`:

```bash
/Volumes/SSD/v/torch39/bin/python /Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/export_picoyolo_coreml.py
```

This writes:

- `CreateML-Test/CreateML-Test/Models/PicoYOLO320.mlpackage`
- `CreateML-Test/CreateML-Test/Models/PicoYOLO320_metadata.json`

## Export CoreML GEMM benchmark model

This creates a synthetic matrix-multiply CoreML model (`1024x1024`) used by the app benchmark tab.

```bash
/Volumes/SSD/v/torch39/bin/python /Users/antonhristov/Documents/Swift/CreateML-Test/CreateML-Test/Tools/pytorch/export_coreml_gemm_bench.py
```

Generated files:

- `CreateML-Test/CreateML-Test/Models/CoreMLGEMM1024.mlpackage`
- `CreateML-Test/CreateML-Test/Models/CoreMLGEMM1024_metadata.json`
