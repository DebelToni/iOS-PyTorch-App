# CreateML-Test

Minimal demo app for:

1. PyTorch digit model trained on EMNIST and converted to Core ML.
2. In-app Create ML training of a PAPER / NO_PAPER classifier.
3. Two-stage inference pipeline: paper gate first, digit model second.
4. PicoYOLO mode: run a converted PicoYOLO 320 model on an imported photo.
5. Realtime PicoYOLO camera mode with live FPS and center 320x320 crop box.
6. Benchmarks mode with CoreML-only performance tests.

## What is already prepared

- Converted model bundled in app: `CreateML-Test/Models/DigitClassifier.mlpackage`
- Converted PicoYOLO model bundled in app: `CreateML-Test/Models/PicoYOLO320.mlpackage`
- CoreML GEMM benchmark model bundled in app: `CreateML-Test/Models/CoreMLGEMM1024.mlpackage`
- PyTorch weights: `CreateML-Test/Models/DigitClassifier.pt`
- Converted training photos: `CreateML-Test/TrainingData/paper` and `CreateML-Test/TrainingData/no_paper`

## Run on iPhone (recommended)

Create ML training is available on real iPhone builds. Simulator build works, but training button will show an informational message.

1. Open `CreateML-Test.xcodeproj` in Xcode.
2. Set your Team in Signing & Capabilities for target `CreateML-Test`.
3. Run on your iPhone.
4. Tap `Train PAPER / NO_PAPER`.
5. Pick a photo and tap `Run PAPER gate then Digit model`.
6. Switch mode to `PicoYOLO`.
7. Source `Photo`: pick a photo, tap `Run PicoYOLO on photo`.
8. Source `Live Camera`: tap `Start Camera`; the center box is the region sent to the model (center crop, resized to 320x320), detections are drawn live, and FPS is shown.
9. Enable `Fixed 1 FPS` if you want less jitter and easier visual inspection of boxes.
10. Switch to `Benchmarks` tab.
11. `Benchmark PicoYOLO max FPS` runs a 3-second CoreML model-only test (random 320x320 input, no decode/draw overhead).
12. `Benchmark CoreML GEMM FLOPS` runs a synthetic CoreML GEMM workload and reports GFLOPS/TFLOPS estimate.

## Re-train and reconvert digit model

Use the Python script in `Tools/pytorch/train_convert_emnist.py` (see `Tools/pytorch/README.md`).
