import Foundation
import Combine
import SwiftUI
import PhotosUI
import CoreML
import Vision
import UIKit
import CoreImage
import ImageIO
import QuartzCore
#if canImport(CreateML)
import CreateML
#endif

@MainActor
final class AppViewModel: ObservableObject {
    @Published var selectedImage: UIImage?
    @Published var statusMessage = "Loading models..."
    @Published var trainingDataSummary = "paper: 0 | no_paper: 0"
    @Published var isTraining = false
    @Published var digitModelReady = false
    @Published var paperModelReady = false
    @Published var picoModelReady = false
    @Published var gemmModelReady = false
    @Published var paperPrediction = "-"
    @Published var digitPrediction = "-"
    @Published var picoDetections: [String] = []
    @Published var picoAnnotatedImage: UIImage?
    @Published var isCameraRunning = false
    @Published var cameraPermissionDenied = false
    @Published var picoFPS = "-"
    @Published var useFixedOneFPS = false
    @Published var realtimeOverlays: [RealtimeOverlay] = []
    @Published var realtimeGeometry: RealtimeGeometry?
    @Published var isBenchmarking = false
    @Published var picoBenchmarkFPS = "-"
    @Published var isGEMMBenchmarking = false
    @Published var gemmBenchmarkCompute = "-"

    let cameraController = CameraController()

    private var digitModel: VNCoreMLModel?
    private var paperModel: VNCoreMLModel?
    private var picoModel: VNCoreMLModel?
    private var isProcessingRealtimeFrame = false
    private var lastRealtimeInferenceTime: CFTimeInterval = 0
    private var smoothedFPS = 0.0

    nonisolated private static let sharedCIContext = CIContext(options: nil)

    var canRunPipeline: Bool {
        selectedImage != nil && paperModelReady && digitModelReady
    }

    var canRunPicoYOLO: Bool {
        selectedImage != nil && picoModelReady
    }

    var canRunRealtimePicoYOLO: Bool {
        picoModelReady
    }

    func bootstrap() async {
        refreshTrainingDataSummary()

        do {
            digitModel = try Self.loadBundledDigitModel()
            digitModelReady = true
        } catch {
            digitModelReady = false
            statusMessage = "Digit model missing: \(error.localizedDescription)"
            return
        }

        do {
            picoModel = try Self.loadBundledPicoYOLOModel()
            picoModelReady = true
        } catch {
            picoModelReady = false
        }

        do {
            _ = try Self.coreMLGEMMModelURLForBenchmark()
            gemmModelReady = true
        } catch {
            gemmModelReady = false
        }

        do {
            if let loadedPaperModel = try Self.loadSavedPaperModelIfPresent() {
                paperModel = loadedPaperModel
                paperModelReady = true
                statusMessage = "Digit and PicoYOLO models ready. Loaded saved PAPER gate model."
            } else {
                #if canImport(CreateML)
                statusMessage = "Digit and PicoYOLO models ready. Train PAPER gate to run mode 1."
                #else
                statusMessage = "Digit and PicoYOLO models ready. CreateML training works on a real iPhone."
                #endif
            }
        } catch {
            paperModelReady = false
            statusMessage = "Models ready. Could not load saved PAPER gate: \(error.localizedDescription)"
        }

        if !picoModelReady {
            statusMessage = "Digit model ready, but PicoYOLO model is missing from app bundle."
        }
    }

    func loadPhoto(from item: PhotosPickerItem?) async {
        guard let item else { return }

        do {
            guard let data = try await item.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else {
                throw PipelineError.invalidImage
            }
            selectedImage = image
            paperPrediction = "-"
            digitPrediction = "-"
            picoDetections = []
            picoAnnotatedImage = nil
            statusMessage = "Image loaded. Run the pipeline."
        } catch {
            statusMessage = "Failed to load image: \(error.localizedDescription)"
        }
    }

    func trainPaperClassifier() async {
        guard !isTraining else { return }

        #if canImport(CreateML)

        isTraining = true
        statusMessage = "Training PAPER / NO_PAPER model..."
        paperPrediction = "-"
        digitPrediction = "-"

        do {
            let filesByLabel = try Self.makeBalancedTrainingSet()
            let countPerLabel = filesByLabel.values.first?.count ?? 0

            let trainedModel = try await Task.detached(priority: .userInitiated) {
                let parameters = MLImageClassifier.ModelParameters(
                    validation: .split(strategy: .automatic),
                    maxIterations: 20,
                    augmentation: []
                )
                let classifier = try MLImageClassifier(
                    trainingData: .filesByLabel(filesByLabel),
                    parameters: parameters
                )

                let metadata = MLModelMetadata(
                    author: "CreateML-Test",
                    shortDescription: "Paper vs no-paper image gate",
                    license: nil,
                    version: "1",
                    additional: nil
                )

                let modelURL = try Self.paperModelFileURL()
                if FileManager.default.fileExists(atPath: modelURL.path) {
                    try FileManager.default.removeItem(at: modelURL)
                }
                try classifier.write(to: modelURL, metadata: metadata)
                return try Self.loadVNModel(fromModelURL: modelURL)
            }.value

            paperModel = trainedModel
            paperModelReady = true
            statusMessage = "Training done with \(countPerLabel) images per class."
        } catch {
            paperModelReady = false
            statusMessage = "Training failed: \(error.localizedDescription)"
        }

        isTraining = false
        #else
        paperModelReady = false
        statusMessage = "CreateML training is unavailable on iOS Simulator. Run this on a physical iPhone."
        #endif
    }

    func runPicoYOLO() async {
        guard let image = selectedImage else {
            statusMessage = "Select an image first."
            return
        }
        guard let picoModel else {
            statusMessage = "PicoYOLO model is missing from the app bundle."
            return
        }

        do {
            let cgImage = try image.normalizedCGImage()
            let rawOutputs = try await Self.runMultiArrayRequest(
                image: cgImage,
                with: picoModel,
                cropAndScale: .scaleFit
            )

            let detections = try Self.decodePicoYOLO(
                outputs: rawOutputs,
                originalWidth: cgImage.width,
                originalHeight: cgImage.height,
                inputSize: 320,
                confidenceThreshold: 0.35,
                iouThreshold: 0.45,
                maxDetections: 20
            )

            if detections.isEmpty {
                picoDetections = ["No objects above threshold."]
                picoAnnotatedImage = image
                statusMessage = "PicoYOLO finished with no detections."
                return
            }

            picoDetections = detections.prefix(8).map { det in
                "\(det.label) \(Self.percent(det.score))"
            }
            picoAnnotatedImage = Self.drawDetections(on: image, detections: detections)
            statusMessage = "PicoYOLO finished with \(detections.count) detections."
        } catch {
            statusMessage = "PicoYOLO failed: \(error.localizedDescription)"
        }
    }

    func startRealtimePicoYOLO() {
        guard picoModelReady else {
            statusMessage = "PicoYOLO model is missing from the app bundle."
            return
        }
        if isCameraRunning {
            return
        }

        cameraController.onFrame = { [weak self] pixelBuffer in
            self?.enqueueRealtimeFrame(pixelBuffer)
        }
        realtimeOverlays = []
        realtimeGeometry = nil
        picoDetections = []
        picoFPS = "-"

        cameraController.start { [weak self] result in
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success:
                    self.cameraPermissionDenied = false
                    self.isCameraRunning = true
                    self.statusMessage = "Realtime PicoYOLO is running on camera."
                case .failure(let error):
                    self.isCameraRunning = false
                    self.cameraPermissionDenied = (error as? CameraControllerError) == .permissionDenied
                    self.statusMessage = "Camera failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func stopRealtimePicoYOLO() {
        cameraController.stop()
        isCameraRunning = false
        isProcessingRealtimeFrame = false
        picoFPS = "-"
        smoothedFPS = 0
        realtimeOverlays = []
        realtimeGeometry = nil
    }

    func benchmarkPicoYOLOMaxFPS() async {
        guard !isBenchmarking else { return }
        guard picoModelReady else {
            statusMessage = "PicoYOLO model is missing from the app bundle."
            return
        }

        stopRealtimePicoYOLO()
        isBenchmarking = true
        picoBenchmarkFPS = "-"
        statusMessage = "Benchmarking max PicoYOLO FPS (model-only)..."

        do {
            let modelURL = try Self.picoYOLOModelURLForDirectPrediction()
            let result = try await Task.detached(priority: .userInitiated) {
                try Self.runPicoYOLODirectBenchmark(modelURL: modelURL, warmup: 30, minDurationSeconds: 3.0)
            }.value

            picoBenchmarkFPS = String(format: "%.1f", result.fps)
            statusMessage = "Benchmark done: \(String(format: "%.1f", result.fps)) fps (\(String(format: "%.2f", result.averageMS)) ms)."
        } catch {
            statusMessage = "Benchmark failed: \(error.localizedDescription)"
        }

        isBenchmarking = false
    }

    func benchmarkCoreMLGEMM() async {
        guard !isGEMMBenchmarking else { return }
        guard gemmModelReady else {
            statusMessage = "CoreML GEMM benchmark model is missing from app bundle."
            return
        }

        stopRealtimePicoYOLO()
        isGEMMBenchmarking = true
        gemmBenchmarkCompute = "-"
        statusMessage = "Benchmarking CoreML GEMM throughput for 3s..."

        do {
            let modelURL = try Self.coreMLGEMMModelURLForBenchmark()
            let result = try await Task.detached(priority: .userInitiated) {
                try Self.runCoreMLGEMMBenchmark(modelURL: modelURL, durationSeconds: 3.0, warmup: 10)
            }.value

            let computeString: String
            if result.gflops >= 1000 {
                computeString = String(format: "%.3f TFLOPS", result.gflops / 1000.0)
            } else {
                computeString = String(format: "%.1f GFLOPS", result.gflops)
            }
            gemmBenchmarkCompute = computeString
            statusMessage = "CoreML GEMM benchmark done: \(computeString), \(result.iterations) iters."
        } catch {
            statusMessage = "CoreML GEMM benchmark failed: \(error.localizedDescription)"
        }

        isGEMMBenchmarking = false
    }

    nonisolated private func enqueueRealtimeFrame(_ pixelBuffer: CVPixelBuffer) {
        Task { @MainActor [weak self] in
            guard let self else {
                return
            }
            guard self.isCameraRunning else {
                return
            }

            let now = CACurrentMediaTime()
            let minInterval = self.useFixedOneFPS ? 1.0 : 0.12
            guard now - self.lastRealtimeInferenceTime >= minInterval else {
                return
            }
            guard !self.isProcessingRealtimeFrame else {
                return
            }
            guard let picoModel = self.picoModel else {
                return
            }

            self.isProcessingRealtimeFrame = true
            self.lastRealtimeInferenceTime = now

            do {
                let start = CACurrentMediaTime()
                let inference = try await Task.detached(priority: .userInitiated) {
                    let prepared = try Self.prepareRealtimeInput(pixelBuffer: pixelBuffer, targetSize: 320)
                    let rawOutputs = try Self.runMultiArrayRequest(
                        pixelBuffer: prepared.pixelBuffer,
                        with: picoModel,
                        cropAndScale: .scaleFit
                    )

                    let detections = try Self.decodePicoYOLO(
                        outputs: rawOutputs,
                        originalWidth: 320,
                        originalHeight: 320,
                        inputSize: 320,
                        confidenceThreshold: 0.35,
                        iouThreshold: 0.45,
                        maxDetections: 20
                    )
                    return RealtimeInferenceResult(detections: detections, geometry: prepared.geometry)
                }.value

                let elapsed = max(0.0001, CACurrentMediaTime() - start)
                let instantFPS = 1.0 / elapsed
                if self.smoothedFPS == 0 {
                    self.smoothedFPS = instantFPS
                } else {
                    self.smoothedFPS = self.smoothedFPS * 0.8 + instantFPS * 0.2
                }
                self.picoFPS = String(format: "%.1f", self.smoothedFPS)
                self.realtimeGeometry = inference.geometry

                if inference.detections.isEmpty {
                    self.picoDetections = ["No objects above threshold."]
                    self.realtimeOverlays = []
                } else {
                    self.picoDetections = inference.detections.prefix(6).map { det in
                        "\(det.label) \(Self.percent(det.score))"
                    }
                    self.realtimeOverlays = inference.detections.prefix(20).map { det in
                        let x = max(0, min(1, det.rect.origin.x / 320))
                        let y = max(0, min(1, det.rect.origin.y / 320))
                        let w = max(0, min(1 - x, det.rect.width / 320))
                        let h = max(0, min(1 - y, det.rect.height / 320))
                        return RealtimeOverlay(
                            label: det.label,
                            score: det.score,
                            rectNormalized: CGRect(x: x, y: y, width: w, height: h)
                        )
                    }
                }
            } catch {
                self.statusMessage = "Realtime PicoYOLO failed: \(error.localizedDescription)"
            }

            self.isProcessingRealtimeFrame = false
        }
    }

    func runPipeline() async {
        guard let image = selectedImage else {
            statusMessage = "Select an image first."
            return
        }
        guard let paperModel else {
            statusMessage = "Train the PAPER gate first."
            return
        }
        guard let digitModel else {
            statusMessage = "Bundled digit model is missing."
            return
        }

        do {
            let cgImage = try image.normalizedCGImage()
            let paperResult = try await Self.classify(
                image: cgImage,
                with: paperModel,
                cropAndScale: .centerCrop
            )

            paperPrediction = "\(paperResult.label) (\(Self.percent(paperResult.confidence)))"

            let normalizedPaperLabel = Self.normalizedLabel(paperResult.label)
            if normalizedPaperLabel == "paper" {
                let digitResult = try await Self.classify(
                    image: cgImage,
                    with: digitModel,
                    cropAndScale: .centerCrop
                )
                digitPrediction = "\(digitResult.label) (\(Self.percent(digitResult.confidence)))"
                statusMessage = "Paper detected. Digit model executed."
            } else {
                digitPrediction = "Skipped (no paper)"
                statusMessage = "No paper detected. Digit model skipped."
            }
        } catch {
            statusMessage = "Pipeline failed: \(error.localizedDescription)"
        }
    }

    private func refreshTrainingDataSummary() {
        let paper = Self.trainingURLs(for: "paper").count
        let noPaper = Self.trainingURLs(for: "no_paper").count
        trainingDataSummary = "paper: \(paper) | no_paper: \(noPaper)"
    }

    nonisolated private static func makeBalancedTrainingSet() throws -> [String: [URL]] {
        let paper = trainingURLs(for: "paper")
        let noPaper = trainingURLs(for: "no_paper")

        let minCount = min(paper.count, noPaper.count)
        guard minCount > 0 else {
            throw PipelineError.missingTrainingData
        }

        return [
            "paper": Array(paper.shuffled().prefix(minCount)),
            "no_paper": Array(noPaper.shuffled().prefix(minCount)),
        ]
    }

    nonisolated private static func trainingURLs(for label: String) -> [URL] {
        let direct = ["png", "jpg", "jpeg"]
            .flatMap { ext in
                Bundle.main.urls(forResourcesWithExtension: ext, subdirectory: "TrainingData/\(label)") ?? []
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if !direct.isEmpty {
            return direct
        }

        let all = ["png", "jpg", "jpeg"]
            .flatMap { ext in
                Bundle.main.urls(forResourcesWithExtension: ext, subdirectory: nil) ?? []
            }

        let prefix = label == "paper" ? "paper_" : "no_paper_"
        let prefixed = all
            .filter { $0.lastPathComponent.lowercased().hasPrefix(prefix) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if !prefixed.isEmpty {
            return prefixed
        }

        let marker = "/trainingdata/\(label)/"
        return all
            .filter { $0.path.lowercased().contains(marker) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    nonisolated private static func loadBundledDigitModel() throws -> VNCoreMLModel {
        if let compiledURL = Bundle.main.url(forResource: "DigitClassifier", withExtension: "mlmodelc") {
            let model = try MLModel(contentsOf: compiledURL)
            return try VNCoreMLModel(for: model)
        }

        if let packageURL = Bundle.main.url(forResource: "DigitClassifier", withExtension: "mlpackage") {
            return try loadVNModel(fromModelURL: packageURL)
        }

        if let modelURL = Bundle.main.url(forResource: "DigitClassifier", withExtension: "mlmodel") {
            return try loadVNModel(fromModelURL: modelURL)
        }

        throw PipelineError.modelNotFound("DigitClassifier")
    }

    nonisolated private static func loadBundledPicoYOLOModel() throws -> VNCoreMLModel {
        if let compiledURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlmodelc") {
            let model = try MLModel(contentsOf: compiledURL)
            return try VNCoreMLModel(for: model)
        }

        if let packageURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlpackage") {
            return try loadVNModel(fromModelURL: packageURL)
        }

        if let modelURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlmodel") {
            return try loadVNModel(fromModelURL: modelURL)
        }

        throw PipelineError.modelNotFound("PicoYOLO320")
    }

    nonisolated private static func picoYOLOModelURLForDirectPrediction() throws -> URL {
        if let compiledURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlmodelc") {
            return compiledURL
        }

        if let packageURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlpackage") {
            return try MLModel.compileModel(at: packageURL)
        }

        if let modelURL = Bundle.main.url(forResource: "PicoYOLO320", withExtension: "mlmodel") {
            return try MLModel.compileModel(at: modelURL)
        }

        throw PipelineError.modelNotFound("PicoYOLO320")
    }

    nonisolated private static func coreMLGEMMModelURLForBenchmark() throws -> URL {
        if let compiledURL = Bundle.main.url(forResource: "CoreMLGEMM1024", withExtension: "mlmodelc") {
            return compiledURL
        }

        if let packageURL = Bundle.main.url(forResource: "CoreMLGEMM1024", withExtension: "mlpackage") {
            return try MLModel.compileModel(at: packageURL)
        }

        if let modelURL = Bundle.main.url(forResource: "CoreMLGEMM1024", withExtension: "mlmodel") {
            return try MLModel.compileModel(at: modelURL)
        }

        throw PipelineError.modelNotFound("CoreMLGEMM1024")
    }

    nonisolated private static func loadSavedPaperModelIfPresent() throws -> VNCoreMLModel? {
        let modelURL = try paperModelFileURL()
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            return nil
        }
        return try loadVNModel(fromModelURL: modelURL)
    }

    nonisolated private static func paperModelFileURL() throws -> URL {
        let documents = try FileManager.default.url(
            for: .documentDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        return documents.appendingPathComponent("PaperGate.mlmodel")
    }

    nonisolated private static func loadVNModel(fromModelURL url: URL) throws -> VNCoreMLModel {
        let compiledURL = try MLModel.compileModel(at: url)
        let model = try MLModel(contentsOf: compiledURL)
        return try VNCoreMLModel(for: model)
    }

    nonisolated private static func classify(
        image: CGImage,
        with model: VNCoreMLModel,
        cropAndScale: VNImageCropAndScaleOption
    ) async throws -> ClassificationResult {
        try await Task.detached(priority: .userInitiated) {
            let request = VNCoreMLRequest(model: model)
            request.imageCropAndScaleOption = cropAndScale

            let handler = VNImageRequestHandler(cgImage: image, options: [:])
            try handler.perform([request])

            guard let top = (request.results as? [VNClassificationObservation])?.first else {
                throw PipelineError.noClassificationResult
            }
            return ClassificationResult(label: top.identifier, confidence: top.confidence)
        }.value
    }

    nonisolated private static func runMultiArrayRequest(
        image: CGImage,
        with model: VNCoreMLModel,
        cropAndScale: VNImageCropAndScaleOption
    ) async throws -> [String: MLMultiArray] {
        try await Task.detached(priority: .userInitiated) {
            let request = VNCoreMLRequest(model: model)
            request.imageCropAndScaleOption = cropAndScale

            let handler = VNImageRequestHandler(cgImage: image, options: [:])
            try handler.perform([request])

            guard let observations = request.results as? [VNCoreMLFeatureValueObservation] else {
                throw PipelineError.noClassificationResult
            }

            var output: [String: MLMultiArray] = [:]
            for obs in observations {
                if let arr = obs.featureValue.multiArrayValue {
                    output[obs.featureName] = arr
                }
            }
            return output
        }.value
    }

    nonisolated private static func runMultiArrayRequest(
        pixelBuffer: CVPixelBuffer,
        with model: VNCoreMLModel,
        cropAndScale: VNImageCropAndScaleOption
    ) throws -> [String: MLMultiArray] {
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = cropAndScale

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        try handler.perform([request])

        guard let observations = request.results as? [VNCoreMLFeatureValueObservation] else {
            throw PipelineError.noClassificationResult
        }

        var output: [String: MLMultiArray] = [:]
        for obs in observations {
            if let arr = obs.featureValue.multiArrayValue {
                output[obs.featureName] = arr
            }
        }
        return output
    }

    nonisolated private static func prepareRealtimeInput(
        pixelBuffer: CVPixelBuffer,
        targetSize: Int
    ) throws -> RealtimePreparedInput {
        let rawWidth = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let rawHeight = CGFloat(CVPixelBufferGetHeight(pixelBuffer))

        var orientedImage = CIImage(cvPixelBuffer: pixelBuffer)
        var orientedWidth = rawWidth
        var orientedHeight = rawHeight

        if rawWidth > rawHeight {
            orientedImage = orientedImage.oriented(.right)
            orientedWidth = rawHeight
            orientedHeight = rawWidth
        }

        let side = min(orientedWidth, orientedHeight)
        let cropRect = CGRect(
            x: (orientedWidth - side) / 2,
            y: (orientedHeight - side) / 2,
            width: side,
            height: side
        )

        let cropped = orientedImage.cropped(to: cropRect)
        let scale = CGFloat(targetSize) / side
        let resized = cropped.transformed(by: CGAffineTransform(scaleX: scale, y: scale))

        var outBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferWidthKey: targetSize,
            kCVPixelBufferHeightKey: targetSize,
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            targetSize,
            targetSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &outBuffer
        )
        guard status == kCVReturnSuccess, let outBuffer else {
            throw PipelineError.invalidImage
        }

        let bounds = CGRect(x: 0, y: 0, width: targetSize, height: targetSize)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        sharedCIContext.render(resized, to: outBuffer, bounds: bounds, colorSpace: colorSpace)

        let geometry = RealtimeGeometry(
            orientedSize: CGSize(width: orientedWidth, height: orientedHeight),
            cropRectInOrientedFrame: cropRect
        )

        return RealtimePreparedInput(pixelBuffer: outBuffer, geometry: geometry)
    }

    nonisolated private static func runPicoYOLODirectBenchmark(
        modelURL: URL,
        warmup: Int,
        minDurationSeconds: Double
    ) throws -> BenchmarkResult {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        let model = try MLModel(contentsOf: modelURL, configuration: config)

        let pixelBuffer = try makeRandomPixelBuffer(width: 320, height: 320)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: pixelBuffer),
        ])

        for _ in 0..<warmup {
            _ = try model.prediction(from: provider)
        }

        let start = CACurrentMediaTime()
        var runs = 0
        while CACurrentMediaTime() - start < minDurationSeconds {
            _ = try model.prediction(from: provider)
            runs += 1
        }
        let elapsed = max(0.0001, CACurrentMediaTime() - start)

        return BenchmarkResult(
            fps: Double(runs) / elapsed,
            averageMS: (elapsed * 1000) / Double(runs)
        )
    }

    nonisolated private static func runCoreMLGEMMBenchmark(
        modelURL: URL,
        durationSeconds: Double,
        warmup: Int
    ) throws -> GEMMBenchmarkResult {
        let m = 1024
        let k = 1024
        let n = 1024
        let opsPerInference = 2.0 * Double(m) * Double(k) * Double(n)

        let config = MLModelConfiguration()
        config.computeUnits = .all
        let model = try MLModel(contentsOf: modelURL, configuration: config)

        let a = try makeRandomFloat32MultiArray(rows: m, cols: k)
        let b = try makeRandomFloat32MultiArray(rows: k, cols: n)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "a": MLFeatureValue(multiArray: a),
            "b": MLFeatureValue(multiArray: b),
        ])

        for _ in 0..<warmup {
            _ = try model.prediction(from: provider)
        }

        let start = CACurrentMediaTime()
        var iterations = 0
        while CACurrentMediaTime() - start < durationSeconds {
            _ = try model.prediction(from: provider)
            iterations += 1
        }

        let elapsed = max(0.0001, CACurrentMediaTime() - start)
        let gflops = (opsPerInference * Double(iterations) / elapsed) / 1e9

        return GEMMBenchmarkResult(
            gflops: gflops,
            iterations: iterations,
            averageMS: (elapsed * 1000.0) / Double(max(1, iterations))
        )
    }

    nonisolated private static func makeRandomFloat32MultiArray(rows: Int, cols: Int) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [NSNumber(value: rows), NSNumber(value: cols)], dataType: .float32)
        let ptr = array.dataPointer.bindMemory(to: Float32.self, capacity: array.count)
        for i in 0..<array.count {
            ptr[i] = Float32.random(in: -1.0...1.0)
        }
        return array
    }

    nonisolated private static func makeRandomPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]

        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let pixelBuffer else {
            throw PipelineError.invalidImage
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw PipelineError.invalidImage
        }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let totalBytes = bytesPerRow * height
        arc4random_buf(base, totalBytes)
        return pixelBuffer
    }

    nonisolated private static func decodePicoYOLO(
        outputs: [String: MLMultiArray],
        originalWidth: Int,
        originalHeight: Int,
        inputSize: Int,
        confidenceThreshold: Float,
        iouThreshold: Float,
        maxDetections: Int
    ) throws -> [Detection] {
        let p3Cls = try output(named: "p3_cls", in: outputs)
        let p3Box = try output(named: "p3_box", in: outputs)
        let p4Cls = try output(named: "p4_cls", in: outputs)
        let p4Box = try output(named: "p4_box", in: outputs)
        let p5Cls = try output(named: "p5_cls", in: outputs)
        let p5Box = try output(named: "p5_box", in: outputs)

        var detections: [Detection] = []
        detections.reserveCapacity(200)

        let levels: [(MLMultiArray, MLMultiArray, Int)] = [
            (p3Cls, p3Box, 8),
            (p4Cls, p4Box, 16),
            (p5Cls, p5Box, 32),
        ]

        for (clsArray, boxArray, stride) in levels {
            let shape = clsArray.shape.map { Int(truncating: $0) }
            guard shape.count == 4 else { continue }
            let h = shape[2]
            let w = shape[3]

            for y in 0..<h {
                for x in 0..<w {
                    var bestClass = 0
                    var bestScore: Float = 0

                    for c in 0..<80 {
                        let logit = value(clsArray, 0, c, y, x)
                        let score = sigmoid(logit)
                        if score > bestScore {
                            bestScore = score
                            bestClass = c
                        }
                    }

                    if bestScore < confidenceThreshold {
                        continue
                    }

                    var distances = [Float](repeating: 0, count: 4)
                    for side in 0..<4 {
                        var logits = [Float](repeating: 0, count: 16)
                        for i in 0..<16 {
                            logits[i] = value(boxArray, 0, side * 16 + i, y, x)
                        }
                        distances[side] = expectedDistance(from: logits)
                    }

                    let fx = (Float(x) + 0.5) * Float(stride)
                    let fy = (Float(y) + 0.5) * Float(stride)

                    let left = distances[0] * Float(stride)
                    let top = distances[1] * Float(stride)
                    let right = distances[2] * Float(stride)
                    let bottom = distances[3] * Float(stride)

                    var x1 = fx - left
                    var y1 = fy - top
                    var x2 = fx + right
                    var y2 = fy + bottom

                    x1 = max(0, min(Float(inputSize), x1))
                    y1 = max(0, min(Float(inputSize), y1))
                    x2 = max(0, min(Float(inputSize), x2))
                    y2 = max(0, min(Float(inputSize), y2))

                    if x2 <= x1 || y2 <= y1 {
                        continue
                    }

                    let mapped = mapBoxToOriginalImage(
                        x1: x1,
                        y1: y1,
                        x2: x2,
                        y2: y2,
                        inputSize: Float(inputSize),
                        originalWidth: Float(originalWidth),
                        originalHeight: Float(originalHeight)
                    )

                    if mapped.width <= 1 || mapped.height <= 1 {
                        continue
                    }

                    let label = cocoLabel(for: bestClass)
                    detections.append(
                        Detection(
                            rect: mapped,
                            label: label,
                            score: bestScore,
                            classIndex: bestClass
                        )
                    )
                }
            }
        }

        let nms = nonMaximumSuppression(
            detections: detections,
            iouThreshold: iouThreshold,
            maxDetections: maxDetections
        )
        return nms.sorted { $0.score > $1.score }
    }

    nonisolated private static func output(named name: String, in outputs: [String: MLMultiArray]) throws -> MLMultiArray {
        if let exact = outputs[name] {
            return exact
        }
        if let partial = outputs.first(where: { $0.key.lowercased().contains(name.lowercased()) })?.value {
            return partial
        }
        throw PipelineError.missingModelOutput(name)
    }

    nonisolated private static func value(_ arr: MLMultiArray, _ b: Int, _ c: Int, _ y: Int, _ x: Int) -> Float {
        let idx: [NSNumber] = [
            NSNumber(value: b),
            NSNumber(value: c),
            NSNumber(value: y),
            NSNumber(value: x),
        ]
        return Float(truncating: arr[idx])
    }

    nonisolated private static func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + exp(-x))
    }

    nonisolated private static func expectedDistance(from logits: [Float]) -> Float {
        guard let maxLogit = logits.max() else { return 0 }
        var exps = [Float](repeating: 0, count: logits.count)
        var sum: Float = 0
        for i in 0..<logits.count {
            let e = exp(logits[i] - maxLogit)
            exps[i] = e
            sum += e
        }
        if sum <= 0 { return 0 }
        var value: Float = 0
        for i in 0..<exps.count {
            value += (exps[i] / sum) * Float(i)
        }
        return value
    }

    nonisolated private static func mapBoxToOriginalImage(
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        inputSize: Float,
        originalWidth: Float,
        originalHeight: Float
    ) -> CGRect {
        let scale = inputSize / max(originalWidth, originalHeight)
        let newW = originalWidth * scale
        let newH = originalHeight * scale
        let padX = (inputSize - newW) / 2
        let padY = (inputSize - newH) / 2

        let ox1 = max(0, min(originalWidth, (x1 - padX) / scale))
        let oy1 = max(0, min(originalHeight, (y1 - padY) / scale))
        let ox2 = max(0, min(originalWidth, (x2 - padX) / scale))
        let oy2 = max(0, min(originalHeight, (y2 - padY) / scale))

        return CGRect(
            x: CGFloat(ox1),
            y: CGFloat(oy1),
            width: CGFloat(max(0, ox2 - ox1)),
            height: CGFloat(max(0, oy2 - oy1))
        )
    }

    nonisolated private static func nonMaximumSuppression(
        detections: [Detection],
        iouThreshold: Float,
        maxDetections: Int
    ) -> [Detection] {
        let sorted = detections.sorted { $0.score > $1.score }
        var selected: [Detection] = []

        for det in sorted {
            var keep = true
            for existing in selected {
                if det.classIndex == existing.classIndex {
                    let iouValue = iou(det.rect, existing.rect)
                    if iouValue > iouThreshold {
                        keep = false
                        break
                    }
                }
            }
            if keep {
                selected.append(det)
            }
            if selected.count >= maxDetections {
                break
            }
        }
        return selected
    }

    nonisolated private static func cocoLabel(for index: Int) -> String {
        let labels: [String] = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
            "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
            "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
        ]

        guard index >= 0 && index < labels.count else {
            return "cls_\(index)"
        }
        return labels[index]
    }

    nonisolated private static func iou(_ a: CGRect, _ b: CGRect) -> Float {
        let inter = a.intersection(b)
        if inter.isNull || inter.width <= 0 || inter.height <= 0 {
            return 0
        }
        let interArea = inter.width * inter.height
        let union = a.width * a.height + b.width * b.height - interArea
        if union <= 0 { return 0 }
        return Float(interArea / union)
    }

    nonisolated private static func drawDetections(on image: UIImage, detections: [Detection]) -> UIImage {
        guard let cg = image.cgImage else { return image }
        let pixelW = CGFloat(cg.width)
        let pixelH = CGFloat(cg.height)
        let scaleX = image.size.width / pixelW
        let scaleY = image.size.height / pixelH

        let renderer = UIGraphicsImageRenderer(size: image.size)
        return renderer.image { ctx in
            image.draw(in: CGRect(origin: .zero, size: image.size))

            let cgContext = ctx.cgContext
            cgContext.setLineWidth(2)

            for det in detections {
                let box = CGRect(
                    x: det.rect.origin.x * scaleX,
                    y: det.rect.origin.y * scaleY,
                    width: det.rect.width * scaleX,
                    height: det.rect.height * scaleY
                )

                UIColor.systemGreen.setStroke()
                cgContext.stroke(box)

                let text = "\(det.label) \(percent(det.score))"
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: UIFont.systemFont(ofSize: 12, weight: .semibold),
                    .foregroundColor: UIColor.white,
                    .backgroundColor: UIColor.systemGreen.withAlphaComponent(0.9),
                ]
                let textSize = text.size(withAttributes: attrs)
                let textRect = CGRect(
                    x: box.minX,
                    y: max(0, box.minY - textSize.height),
                    width: textSize.width + 6,
                    height: textSize.height + 2
                )
                text.draw(in: textRect.insetBy(dx: 3, dy: 1), withAttributes: attrs)
            }
        }
    }

    nonisolated private static func normalizedLabel(_ value: String) -> String {
        value.lowercased().replacingOccurrences(of: "[^a-z0-9]", with: "", options: .regularExpression)
    }

    nonisolated private static func percent(_ confidence: Float) -> String {
        String(format: "%.1f%%", confidence * 100)
    }
}

private struct ClassificationResult {
    let label: String
    let confidence: Float
}

struct RealtimeOverlay: Identifiable {
    let id = UUID()
    let label: String
    let score: Float
    let rectNormalized: CGRect
}

struct RealtimeGeometry {
    let orientedSize: CGSize
    let cropRectInOrientedFrame: CGRect
}

private struct RealtimePreparedInput {
    let pixelBuffer: CVPixelBuffer
    let geometry: RealtimeGeometry
}

private struct RealtimeInferenceResult {
    let detections: [Detection]
    let geometry: RealtimeGeometry
}

private struct BenchmarkResult {
    let fps: Double
    let averageMS: Double
}

private struct GEMMBenchmarkResult {
    let gflops: Double
    let iterations: Int
    let averageMS: Double
}

private struct Detection {
    let rect: CGRect
    let label: String
    let score: Float
    let classIndex: Int
}

private enum PipelineError: LocalizedError {
    case invalidImage
    case missingTrainingData
    case modelNotFound(String)
    case noClassificationResult
    case missingModelOutput(String)

    var errorDescription: String? {
        switch self {
        case .invalidImage:
            return "The selected image could not be decoded."
        case .missingTrainingData:
            return "Training images were not found in the app bundle."
        case .modelNotFound(let name):
            return "Model '\(name)' was not found in the app bundle."
        case .noClassificationResult:
            return "Vision returned no classification result."
        case .missingModelOutput(let name):
            return "Model output '\(name)' is missing."
        }
    }
}

private extension UIImage {
    func normalizedCGImage() throws -> CGImage {
        if let cgImage, imageOrientation == .up {
            return cgImage
        }

        if let cgImage {
            let sourceImage = UIImage(cgImage: cgImage, scale: 1, orientation: imageOrientation)
            let renderSize = CGSize(width: cgImage.width, height: cgImage.height)
            let format = UIGraphicsImageRendererFormat()
            format.scale = 1
            let renderer = UIGraphicsImageRenderer(size: renderSize, format: format)
            let rendered = renderer.image { _ in
                sourceImage.draw(in: CGRect(origin: .zero, size: renderSize))
            }
            if let out = rendered.cgImage {
                return out
            }
        }

        if let ciImage {
            let context = CIContext(options: nil)
            if let out = context.createCGImage(ciImage, from: ciImage.extent) {
                return out
            }
        }

        if let data = self.pngData() ?? self.jpegData(compressionQuality: 1.0),
           let source = CGImageSourceCreateWithData(data as CFData, nil),
           let out = CGImageSourceCreateImageAtIndex(source, 0, nil) {
            return out
        }

        guard size.width > 0, size.height > 0 else {
            throw PipelineError.invalidImage
        }
        let renderer = UIGraphicsImageRenderer(size: size)
        let normalized = renderer.image { _ in
            draw(in: CGRect(origin: .zero, size: size))
        }

        guard let cg = normalized.cgImage else {
            throw PipelineError.invalidImage
        }
        return cg
    }
}
