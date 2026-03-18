//
//  ContentView.swift
//  CreateML-Test
//
//  Created by Anton Hristov on 12.03.26.
//

import SwiftUI
import PhotosUI

private enum AppMode: String, CaseIterable, Identifiable {
    case paperGate = "Paper -> Digit"
    case picoYOLO = "PicoYOLO"
    case benchmarks = "Benchmarks"

    var id: String { rawValue }
}

private enum PicoSourceMode: String, CaseIterable, Identifiable {
    case photo = "Photo"
    case camera = "Live Camera"

    var id: String { rawValue }
}

struct ContentView: View {
    @StateObject private var viewModel = AppViewModel()
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var mode: AppMode = .paperGate
    @State private var picoSourceMode: PicoSourceMode = .photo

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("PyTorch -> Core ML + Create ML")
                        .font(.title2.bold())

                    Picker("Mode", selection: $mode) {
                        ForEach(AppMode.allCases) { value in
                            Text(value.rawValue).tag(value)
                        }
                    }
                    .pickerStyle(.segmented)

                    GroupBox("Model status") {
                        VStack(alignment: .leading, spacing: 8) {
                            statusRow("Bundled digit model", value: viewModel.digitModelReady ? "Ready" : "Missing")
                            statusRow("Create ML paper model", value: viewModel.paperModelReady ? "Ready" : "Not trained")
                            statusRow("Bundled PicoYOLO model", value: viewModel.picoModelReady ? "Ready" : "Missing")
                            statusRow("CoreML GEMM model", value: viewModel.gemmModelReady ? "Ready" : "Missing")
                            statusRow("Training images", value: viewModel.trainingDataSummary)
                        }
                    }

                    if mode == .paperGate || (mode == .picoYOLO && picoSourceMode == .photo) {
                        GroupBox("2) Pick test image") {
                            VStack(alignment: .leading, spacing: 10) {
                                PhotosPicker(
                                    selection: $selectedPhotoItem,
                                    matching: .images,
                                    photoLibrary: .shared()
                                ) {
                                    Label("Pick Photo", systemImage: "photo")
                                }
                                .buttonStyle(.bordered)

                                if mode == .picoYOLO, let image = viewModel.picoAnnotatedImage {
                                    Image(uiImage: image)
                                        .resizable()
                                        .scaledToFit()
                                        .frame(maxHeight: 280)
                                        .clipShape(RoundedRectangle(cornerRadius: 10))
                                } else if let image = viewModel.selectedImage {
                                    Image(uiImage: image)
                                        .resizable()
                                        .scaledToFit()
                                        .frame(maxHeight: 260)
                                        .clipShape(RoundedRectangle(cornerRadius: 10))
                                } else {
                                    Text("No image selected.")
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }

                    if mode == .paperGate {
                        GroupBox("1) Train paper gate") {
                            VStack(alignment: .leading, spacing: 10) {
                                Button(viewModel.isTraining ? "Training..." : "Train PAPER / NO_PAPER") {
                                    Task { await viewModel.trainPaperClassifier() }
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(viewModel.isTraining)

                                Text("Uses bundled photos from TrainingData/paper and TrainingData/no_paper.")
                                    .font(.footnote)
                                    .foregroundStyle(.secondary)
                            }
                        }

                        GroupBox("3) Run pipeline") {
                            VStack(alignment: .leading, spacing: 10) {
                                Button("Run PAPER gate then Digit model") {
                                    Task { await viewModel.runPipeline() }
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(!viewModel.canRunPipeline)

                                statusRow("Paper prediction", value: viewModel.paperPrediction)
                                statusRow("Digit prediction", value: viewModel.digitPrediction)
                            }
                        }
                    } else if mode == .picoYOLO {
                        GroupBox("PicoYOLO input") {
                            VStack(alignment: .leading, spacing: 12) {
                                Picker("Source", selection: $picoSourceMode) {
                                    ForEach(PicoSourceMode.allCases) { source in
                                        Text(source.rawValue).tag(source)
                                    }
                                }
                                .pickerStyle(.segmented)

                                if picoSourceMode == .camera {
                                    ZStack {
                                        CameraPreviewView(session: viewModel.cameraController.session)
                                            .clipShape(RoundedRectangle(cornerRadius: 12))

                                        GeometryReader { geo in
                                            let guideRect = previewCropGuideRect(
                                                previewSize: geo.size,
                                                geometry: viewModel.realtimeGeometry
                                            )

                                            ForEach(viewModel.realtimeOverlays) { det in
                                                if let box = previewRect(
                                                    for: det.rectNormalized,
                                                    previewSize: geo.size,
                                                    geometry: viewModel.realtimeGeometry
                                                ) {
                                                    RoundedRectangle(cornerRadius: 6)
                                                        .stroke(.yellow, lineWidth: 2)
                                                        .frame(width: box.width, height: box.height)
                                                        .position(x: box.midX, y: box.midY)

                                                    Text(det.label + " " + String(format: "%.0f%%", Double(det.score * 100)))
                                                        .font(.caption2.bold())
                                                        .padding(.horizontal, 6)
                                                        .padding(.vertical, 3)
                                                        .background(.yellow.opacity(0.92))
                                                        .foregroundStyle(.black)
                                                        .clipShape(Capsule())
                                                        .position(x: box.midX, y: max(10, box.minY - 10))
                                                }
                                            }

                                            RoundedRectangle(cornerRadius: 12)
                                                .stroke(style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                                                .foregroundStyle(.green)
                                                .frame(width: guideRect.width, height: guideRect.height)
                                                .position(x: guideRect.midX, y: guideRect.midY)

                                            Text("Center crop -> 320x320")
                                                .font(.caption2.bold())
                                                .padding(.horizontal, 8)
                                                .padding(.vertical, 4)
                                                .background(.black.opacity(0.65))
                                                .foregroundStyle(.white)
                                                .clipShape(Capsule())
                                                .position(x: guideRect.midX, y: max(14, guideRect.maxY - 14))
                                        }
                                    }
                                    .aspectRatio(1, contentMode: .fit)

                                    statusRow("Realtime FPS", value: viewModel.picoFPS == "-" ? "-" : "\(viewModel.picoFPS) fps")

                                    Toggle("Fixed 1 FPS", isOn: $viewModel.useFixedOneFPS)
                                        .font(.footnote)

                                    HStack {
                                        Button(viewModel.isCameraRunning ? "Stop Camera" : "Start Camera") {
                                            if viewModel.isCameraRunning {
                                                viewModel.stopRealtimePicoYOLO()
                                            } else {
                                                viewModel.startRealtimePicoYOLO()
                                            }
                                        }
                                        .buttonStyle(.borderedProminent)
                                        .disabled(!viewModel.canRunRealtimePicoYOLO)

                                        if viewModel.cameraPermissionDenied {
                                            Text("Camera permission denied in iOS settings.")
                                                .font(.footnote)
                                                .foregroundStyle(.red)
                                        }
                                    }
                                }
                            }
                        }

                        GroupBox("3) Run PicoYOLO") {
                            VStack(alignment: .leading, spacing: 10) {
                                if picoSourceMode == .photo {
                                    Button("Run PicoYOLO on photo") {
                                        Task { await viewModel.runPicoYOLO() }
                                    }
                                    .buttonStyle(.borderedProminent)
                                    .disabled(!viewModel.canRunPicoYOLO)
                                }

                                if viewModel.picoDetections.isEmpty {
                                    Text("No detections yet.")
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                } else {
                                    ForEach(viewModel.picoDetections, id: \.self) { line in
                                        Text(line)
                                            .font(.footnote)
                                    }
                                }
                            }
                        }
                    } else {
                        GroupBox("Benchmarks") {
                            VStack(alignment: .leading, spacing: 10) {
                                Button(viewModel.isBenchmarking ? "Benchmarking PicoYOLO..." : "Benchmark PicoYOLO max FPS") {
                                    Task { await viewModel.benchmarkPicoYOLOMaxFPS() }
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(!viewModel.picoModelReady || viewModel.isBenchmarking)

                                statusRow(
                                    "PicoYOLO max FPS",
                                    value: viewModel.picoBenchmarkFPS == "-" ? "-" : "\(viewModel.picoBenchmarkFPS) fps"
                                )

                                Divider()

                                Button(viewModel.isGEMMBenchmarking ? "Benchmarking CoreML GEMM..." : "Benchmark CoreML GEMM FLOPS") {
                                    Task { await viewModel.benchmarkCoreMLGEMM() }
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(!viewModel.gemmModelReady || viewModel.isGEMMBenchmarking)

                                statusRow("CoreML GEMM", value: viewModel.gemmBenchmarkCompute)
                                Text("Uses synthetic GEMM in CoreML with computeUnits=all to estimate peak device compute.")
                                    .font(.footnote)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }

                    Text(viewModel.statusMessage)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("CreateML Test")
        }
        .task {
            await viewModel.bootstrap()
        }
        .onChange(of: selectedPhotoItem) { _, newValue in
            Task { await viewModel.loadPhoto(from: newValue) }
        }
        .onChange(of: mode) { _, newMode in
            if newMode == .picoYOLO && picoSourceMode == .camera {
                viewModel.startRealtimePicoYOLO()
            } else {
                viewModel.stopRealtimePicoYOLO()
            }
        }
        .onChange(of: picoSourceMode) { _, newSource in
            if mode == .picoYOLO && newSource == .camera {
                viewModel.startRealtimePicoYOLO()
            } else {
                viewModel.stopRealtimePicoYOLO()
            }
        }
        .onDisappear {
            viewModel.stopRealtimePicoYOLO()
        }
    }

    @ViewBuilder
    private func statusRow(_ title: String, value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
                .foregroundStyle(.secondary)
        }
        .font(.footnote)
    }

    private func previewCropGuideRect(previewSize: CGSize, geometry: RealtimeGeometry?) -> CGRect {
        guard let geometry else {
            let side = min(previewSize.width, previewSize.height)
            return CGRect(
                x: (previewSize.width - side) / 2,
                y: (previewSize.height - side) / 2,
                width: side,
                height: side
            )
        }

        let orientedSize = geometry.orientedSize
        let scale = max(
            previewSize.width / max(1.0, orientedSize.width),
            previewSize.height / max(1.0, orientedSize.height)
        )
        let drawnWidth = orientedSize.width * scale
        let drawnHeight = orientedSize.height * scale
        let offsetX = (previewSize.width - drawnWidth) / 2
        let offsetY = (previewSize.height - drawnHeight) / 2

        let crop = geometry.cropRectInOrientedFrame
        return CGRect(
            x: offsetX + crop.minX * scale,
            y: offsetY + crop.minY * scale,
            width: crop.width * scale,
            height: crop.height * scale
        )
    }

    private func previewRect(
        for normalizedRect: CGRect,
        previewSize: CGSize,
        geometry: RealtimeGeometry?
    ) -> CGRect? {
        guard let geometry else {
            let side = min(previewSize.width, previewSize.height)
            return CGRect(
                x: (previewSize.width - side) / 2 + normalizedRect.minX * side,
                y: (previewSize.height - side) / 2 + normalizedRect.minY * side,
                width: normalizedRect.width * side,
                height: normalizedRect.height * side
            )
        }

        let crop = geometry.cropRectInOrientedFrame
        let rectInOriented = CGRect(
            x: crop.minX + normalizedRect.minX * crop.width,
            y: crop.minY + normalizedRect.minY * crop.height,
            width: normalizedRect.width * crop.width,
            height: normalizedRect.height * crop.height
        )

        let orientedSize = geometry.orientedSize
        let scale = max(
            previewSize.width / max(1.0, orientedSize.width),
            previewSize.height / max(1.0, orientedSize.height)
        )
        let drawnWidth = orientedSize.width * scale
        let drawnHeight = orientedSize.height * scale
        let offsetX = (previewSize.width - drawnWidth) / 2
        let offsetY = (previewSize.height - drawnHeight) / 2

        return CGRect(
            x: offsetX + rectInOriented.minX * scale,
            y: offsetY + rectInOriented.minY * scale,
            width: rectInOriented.width * scale,
            height: rectInOriented.height * scale
        )
    }
}

#Preview {
    ContentView()
}
