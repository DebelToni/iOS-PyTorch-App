import Foundation
import AVFoundation

final class CameraController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "CreateMLTest.Camera.Session")
    private let videoOutputQueue = DispatchQueue(label: "CreateMLTest.Camera.VideoOutput", qos: .userInitiated)
    private var isConfigured = false

    var onFrame: ((CVPixelBuffer) -> Void)?

    func start(completion: @escaping (Result<Void, Error>) -> Void) {
        let permission = AVCaptureDevice.authorizationStatus(for: .video)
        switch permission {
        case .authorized:
            startInternal(completion: completion)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    self.startInternal(completion: completion)
                } else {
                    completion(.failure(CameraControllerError.permissionDenied))
                }
            }
        default:
            completion(.failure(CameraControllerError.permissionDenied))
        }
    }

    func stop() {
        sessionQueue.async {
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    private func startInternal(completion: @escaping (Result<Void, Error>) -> Void) {
        sessionQueue.async {
            do {
                if !self.isConfigured {
                    try self.configureSession()
                    self.isConfigured = true
                }

                if !self.session.isRunning {
                    self.session.startRunning()
                }
                completion(.success(()))
            } catch {
                completion(.failure(error))
            }
        }
    }

    private func configureSession() throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if session.canSetSessionPreset(.high) {
            session.sessionPreset = .high
        }

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw CameraControllerError.cameraUnavailable
        }

        let input = try AVCaptureDeviceInput(device: camera)
        if session.canAddInput(input) {
            session.addInput(input)
        } else {
            throw CameraControllerError.cameraUnavailable
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoOutputQueue)

        if session.canAddOutput(output) {
            session.addOutput(output)
        } else {
            throw CameraControllerError.cameraUnavailable
        }

        if let connection = output.connection(with: .video) {
            if connection.isVideoMirroringSupported {
                connection.isVideoMirrored = false
            }
            if #available(iOS 17.0, *) {
                if connection.isVideoRotationAngleSupported(90) {
                    connection.videoRotationAngle = 90
                }
            } else if connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }
        onFrame?(pixelBuffer)
    }
}

enum CameraControllerError: LocalizedError, Equatable {
    case permissionDenied
    case cameraUnavailable

    var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Camera permission is denied."
        case .cameraUnavailable:
            return "Back camera is unavailable on this device."
        }
    }
}
