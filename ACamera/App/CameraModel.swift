import AVFoundation
import ImageIO
import Observation
import Photos
import UIKit

@MainActor @Observable
final class CameraModel {
    enum Mode: String, CaseIterable { case lens = "Lens", photo = "Photo", night = "Night" }

    private(set) var lenses: [Lens] = []
    private(set) var lens: Lens?
    private(set) var isCapturing = false
    private(set) var processing = 0
    private(set) var lastPhoto: UIImage?
    private(set) var blink = false
    private(set) var ready = false
    var message: String?
    var lensPhoto: LensPhoto?       // shown in the Lens sheet
    var mode = Mode.photo
    var zoom = 1.0                  // digital zoom within the current lens
    var bias: Float = 0 { didSet { let b = bias; Task { await service?.setBias(b) } } }

    /// Keep shooting while earlier photos process, as far as memory allows.
    private static let maxProcessing = ProcessInfo.processInfo.physicalMemory > 5_500_000_000 ? 2 : 1
    var canShoot: Bool { ready && !isCapturing && processing < Self.maxProcessing }
    var backLenses: [Lens] { lenses.filter { !$0.isFront } }

    let session: AVCaptureSession?
    @ObservationIgnored private let processor = BurstProcessor()
    @ObservationIgnored private let service: CaptureService?
    @ObservationIgnored private let motion = MotionMeter()
    @ObservationIgnored private var rotation: AVCaptureDevice.RotationCoordinator?
    @ObservationIgnored private var observers: [NSObjectProtocol] = []

    init() {
        service = processor.map { CaptureService(processor: $0) }
        session = service?.session
    }

    func start() async {
        guard let service, !ready else { return }
        guard await AVCaptureDevice.requestAccess(for: .video) else { message = CaptureError.denied.localizedDescription; return }
        lenses = await Task.detached(priority: .userInitiated) { CaptureService.discoverLenses() }.value
        guard let first = lenses.first(where: { $0.factor == 1 && !$0.isFront }) ?? lenses.first else {
            message = CaptureError.noCamera.localizedDescription; return
        }
        do {
            try await service.start(lens: first)
            lens = first
            ready = true
            trackRotation(first)
            motion.start()
            observe()
        } catch { message = error.localizedDescription }
    }

    private func observe() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: .main) { [service] _ in
                Task { await service?.resumeIfNeeded() }
            },
            center.addObserver(forName: AVCaptureDevice.subjectAreaDidChangeNotification, object: nil, queue: .main) { [service] _ in
                Task { await service?.focus(at: nil) }
            },
            center.addObserver(forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: .main) { [processor] _ in
                processor?.releaseMemory()
            },
        ]
    }

    func sceneChanged(active: Bool, background: Bool) {
        guard ready, let service else { return }
        if active { motion.start(); Task { await service.resumeIfNeeded() } }
        if background {
            motion.stop()
            if processing == 0 { processor?.releaseMemory() }
            Task { await service.stop() }
        }
    }

    private func trackRotation(_ lens: Lens) {
        rotation = AVCaptureDevice(uniqueID: lens.id).map { AVCaptureDevice.RotationCoordinator(device: $0, previewLayer: nil) }
    }

    func select(_ new: Lens) {
        guard ready, !isCapturing, new != lens, let service else { zoom = 1; return }
        Task {
            do {
                try await service.select(new)
                lens = new; zoom = 1; bias = 0
                trackRotation(new)
            } catch { message = error.localizedDescription }
        }
    }

    func flip() {
        guard let lens, let other = lenses.first(where: { $0.isFront != lens.isFront && $0.factor == 1 }) else { return }
        select(other)
    }

    func focus(at point: CGPoint) {
        bias = 0
        Task { await service?.focus(at: point) }
    }

    func shoot() {
        guard canShoot, lensPhoto == nil, let service else { return }
        isCapturing = true
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        blink = true
        Task { try? await Task.sleep(for: .milliseconds(80)); blink = false }
        let night = mode == .night, shake = motion.shake, zoom = zoom
        let angle = rotation?.videoRotationAngleForHorizonLevelCapture ?? 90
        if mode == .lens {
            Task {
                defer { isCapturing = false }
                do {
                    let data = try await service.captureForLens(angle: angle)
                    let framed = zoom > 1.01 ? try await Self.crop(data, zoom) : data
                    lensPhoto = await Self.preview(framed).map { LensPhoto(image: $0) }
                } catch { message = error.localizedDescription }
            }
            return
        }
        Task {
            let capture: Capture
            do {
                capture = try await service.capture(night: night, shake: shake, angle: angle, zoom: zoom) {
                    Task { @MainActor in UIImpactFeedbackGenerator(style: .light).impactOccurred() }     // "you can move now"
                }
            } catch {
                isCapturing = false
                message = error.localizedDescription
                return
            }
            isCapturing = false
            processing += 1
            let task = UIApplication.shared.beginBackgroundTask(withName: "Finish photo")
            do { try await finish(capture) } catch { message = error.localizedDescription }
            processing -= 1
            UIApplication.shared.endBackgroundTask(task)
        }
    }

    private func finish(_ capture: Capture) async throws {
        let data: Data
        switch capture {
        case .burst(let burst):
            guard let processor else { return }
            data = try await processor.process(burst)
        case .processed(let original, let zoom):
            data = zoom > 1.01 ? try await Self.crop(original, zoom) : original
        }
        lastPhoto = await Self.preview(data)
        guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) == .authorized else {
            message = "Allow adding to Photos in Settings, or your pictures can't be saved."
            return
        }
        try await Self.save(data)
    }

    /// Photos runs the change block on its own queue, so it must not belong to the main actor.
    private nonisolated static func save(_ data: Data) async throws {
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
        }
    }

    private nonisolated static func crop(_ data: Data, _ zoom: Double) async throws -> Data {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return data }
        return try BurstProcessor.heic(image, zoom: zoom, properties: CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] ?? [:])
    }

    private nonisolated static func preview(_ data: Data) async -> UIImage? {
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                        kCGImageSourceThumbnailMaxPixelSize: 2400]
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        return UIImage(cgImage: image)
    }
}
