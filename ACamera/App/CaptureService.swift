import AVFoundation
import ImageIO
import Metal

struct Lens: Identifiable, Hashable {
    let id: String          // AVCaptureDevice.uniqueID
    let factor: Double      // field of view relative to the main camera
    let isFront: Bool
    var label: String { factor < 1 ? String(format: "%.1f", factor).replacingOccurrences(of: "0.", with: ".") : String(format: "%g", (factor * 10).rounded() / 10) }
}

enum CaptureError: LocalizedError {
    case noCamera, denied, failed(String)
    var errorDescription: String? {
        switch self {
        case .noCamera: "No camera is available on this device."
        case .denied: "Allow camera access in Settings to take photos."
        case .failed(let why): "The photo could not be taken. \(why)"
        }
    }
}

/// A captured RAW burst, already copied out of the camera's own buffers.
final class RawBurst: @unchecked Sendable {
    let frames: MTLBuffer
    var info: BCBurst
    let calibration: Data        // DNG of one frame: black level, colour matrices, noise, lens shading
    let angle: CGFloat
    let zoom: Double
    let exif: [String: Any]
    init(frames: MTLBuffer, info: BCBurst, calibration: Data, angle: CGFloat, zoom: Double, exif: [String: Any]) {
        self.frames = frames; self.info = info; self.calibration = calibration
        self.angle = angle; self.zoom = zoom; self.exif = exif
    }
}

enum Capture: @unchecked Sendable {
    case burst(RawBurst)
    case processed(Data, zoom: Double)      // cameras without Bayer RAW: Apple's own processing
}

/// Owns the capture session. All blocking AVFoundation calls run on this actor's queue, never on the main thread.
actor CaptureService {
    nonisolated(unsafe) let session = AVCaptureSession()
    private let output = AVCapturePhotoOutput()
    private var input: AVCaptureDeviceInput?
    private var configured = false
    private var focusTurn = 0               // tells a slow focus lock that something newer happened
    private var collectors: [ObjectIdentifier: AnyObject] = [:]
    private let processor: BurstProcessor

    private let queue = DispatchSerialQueue(label: "camera.session", qos: .userInteractive)
    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    init(processor: BurstProcessor) { self.processor = processor }

    // MARK: Session

    static func discoverLenses() -> [Lens] {
        func device(_ type: AVCaptureDevice.DeviceType, _ position: AVCaptureDevice.Position) -> AVCaptureDevice? {
            AVCaptureDevice.default(type, for: .video, position: position)
        }
        var lenses: [Lens] = []
        let ultra = device(.builtInUltraWideCamera, .back), wide = device(.builtInWideAngleCamera, .back), tele = device(.builtInTelephotoCamera, .back)
        if let ultra, wide != nil { lenses.append(Lens(id: ultra.uniqueID, factor: 0.5, isFront: false)) }
        if let wide { lenses.append(Lens(id: wide.uniqueID, factor: 1, isFront: false)) }
        if let tele {
            var factor = 2.0
            if let triple = device(.builtInTripleCamera, .back) {
                let f = triple.virtualDeviceSwitchOverVideoZoomFactors.map(\.doubleValue)
                if f.count == 2 { factor = f[1] / f[0] }
            } else if let f = device(.builtInDualCamera, .back)?.virtualDeviceSwitchOverVideoZoomFactors.first?.doubleValue { factor = f }
            lenses.append(Lens(id: tele.uniqueID, factor: factor, isFront: false))
        }
        if let front = device(.builtInTrueDepthCamera, .front) ?? device(.builtInWideAngleCamera, .front) {
            lenses.append(Lens(id: front.uniqueID, factor: 1, isFront: true))
        }
        return lenses
    }

    /// One configuration commit, photo output deferred until the preview is on screen (WWDC26 session 303).
    func start(lens: Lens) throws {
        if !configured {
            guard let device = AVCaptureDevice(uniqueID: lens.id) else { throw CaptureError.noCamera }
            session.beginConfiguration()
            defer { session.commitConfiguration() }
            session.sessionPreset = .photo
            let new = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(new), session.canAddOutput(output) else { throw CaptureError.failed("The camera is in use.") }
            session.addInput(new)
            session.addOutput(output)
            output.maxPhotoQualityPrioritization = .quality
            if #available(iOS 26.0, *) {
                session.automaticallyRunsDeferredStart = true
                if output.isDeferredStartSupported { output.isDeferredStartEnabled = true }
            }
            input = new
            configured = true
            configureDevice(device)
        }
        if !session.isRunning { session.startRunning() }
        prepare()
    }

    func stop() { if session.isRunning { session.stopRunning() } }

    func resumeIfNeeded() { if configured, !session.isRunning { session.startRunning() } }

    /// Single lenses only: virtual (multi-lens) cameras do not deliver Bayer RAW.
    func select(_ lens: Lens) throws {
        guard let device = AVCaptureDevice(uniqueID: lens.id), device.uniqueID != input?.device.uniqueID else { return }
        let new = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        let old = input
        if let old { session.removeInput(old) }
        if session.canAddInput(new) {
            session.addInput(new); input = new
        } else if let old { session.addInput(old) }
        turnScannerUpright()
        session.commitConfiguration()
        configureDevice(device)
        prepare()
    }

    /// Lens reads live frames; the extra output is only there while it is in use, so photos keep the whole camera.
    func setScanner(_ scanner: LensScanner, on: Bool) {
        guard configured, on != session.outputs.contains(scanner.output) else { return }
        session.beginConfiguration()
        if !on { session.removeOutput(scanner.output) }
        else if session.canAddOutput(scanner.output) { session.addOutput(scanner.output) }
        turnScannerUpright()
        session.commitConfiguration()
        prepare()
    }

    private func turnScannerUpright() {
        for case let video as AVCaptureVideoDataOutput in session.outputs {
            guard let connection = video.connection(with: .video) else { continue }
            if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
            if connection.isVideoMirroringSupported { connection.automaticallyAdjustsVideoMirroring = false; connection.isVideoMirrored = false }
        }
    }

    private func configureDevice(_ device: AVCaptureDevice) {
        focusTurn += 1
        withLock(device) {
            if device.isFocusModeSupported(.continuousAutoFocus) { device.focusMode = .continuousAutoFocus }
            if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
            device.isSubjectAreaChangeMonitoringEnabled = true
        }
    }

    private func withLock(_ device: AVCaptureDevice, _ body: () -> Void) {
        guard (try? device.lockForConfiguration()) != nil else { return }
        body()
        device.unlockForConfiguration()
    }

    /// nil goes back to automatic. `lock` keeps focus and exposure as they are once both have settled.
    func focus(at point: CGPoint?, lock: Bool = false) async {
        guard let device = input?.device else { return }
        focusTurn += 1
        let turn = focusTurn
        let target = point ?? CGPoint(x: 0.5, y: 0.5)
        withLock(device) {
            if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = target }
            let focus: AVCaptureDevice.FocusMode = point == nil ? .continuousAutoFocus : .autoFocus
            if device.isFocusModeSupported(focus) { device.focusMode = focus }
            if device.isExposurePointOfInterestSupported { device.exposurePointOfInterest = target }
            if device.isExposureModeSupported(.continuousAutoExposure) { device.exposureMode = .continuousAutoExposure }
            device.isSubjectAreaChangeMonitoringEnabled = !lock
        }
        guard lock else { return }
        for wait in [300] + Array(repeating: 50, count: 24) {
            try? await Task.sleep(for: .milliseconds(wait))
            guard turn == focusTurn else { return }         // tapped elsewhere or changed lens meanwhile
            if !device.isAdjustingFocus && !device.isAdjustingExposure { break }
        }
        withLock(device) {
            if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
            if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }    // exposure compensation still works
        }
    }

    func setBias(_ ev: Float) {
        guard let device = input?.device else { return }
        withLock(device) {
            device.setExposureTargetBias(min(max(ev, device.minExposureTargetBias), device.maxExposureTargetBias), completionHandler: nil)
        }
    }

    // MARK: Capture

    private var bayerFormat: OSType? { output.availableRawPhotoPixelFormatTypes.first { AVCapturePhotoOutput.isBayerRAWPixelFormat($0) } }

    /// Apple's rules for Bayer RAW: speed priority, a single physical lens, and device zoom left at 1.0 (we crop instead).
    private func bracket(_ format: OSType, _ frames: [BCExposure], _ device: AVCaptureDevice) -> AVCapturePhotoBracketSettings {
        let shortest = device.activeFormat.minExposureDuration, longest = device.activeFormat.maxExposureDuration
        let stills = frames.map {
            AVCaptureManualExposureBracketedStillImageSettings.manualExposureSettings(
                exposureDuration: CMTimeClampToRange(CMTime(seconds: $0.duration, preferredTimescale: 1_000_000_000),
                                                     range: CMTimeRange(start: shortest, end: longest)), iso: $0.iso)
        }
        let settings = AVCapturePhotoBracketSettings(rawPixelFormatType: format, rawFileType: .dng, processedFormat: nil,
                                                     processedFileType: nil, bracketedSettings: stills)
        settings.photoQualityPrioritization = .speed
        if output.isLensStabilizationDuringBracketedCaptureSupported { settings.isLensStabilizationEnabled = true }
        return settings
    }

    /// Lets the system allocate RAW buffers now, not on the first shutter press.
    private func prepare() {
        guard let format = bayerFormat, let device = input?.device, output.maxBracketedCapturePhotoCount > 0 else { return }
        let e = BCExposure(duration: max(0.01, device.activeFormat.minExposureDuration.seconds), iso: device.activeFormat.minISO)
        let frames = Array(repeating: e, count: output.maxBracketedCapturePhotoCount)
        _ = ObjCTry { self.output.setPreparedPhotoSettingsArray([self.bracket(format, frames, device)], completionHandler: nil) }
    }

    func capture(night: Bool, shake: Float, angle: CGFloat, zoom: Double, onExposed: @escaping @Sendable () -> Void) async throws -> Capture {
        guard session.isRunning, let device = input?.device else { throw CaptureError.failed("The camera is not ready.") }
        if let format = bayerFormat, output.maxBracketedCapturePhotoCount > 0 {
            do { return .burst(try await captureBurst(device, format, night, shake, angle, zoom, onExposed)) }
            catch { print("RAW burst failed, using the standard capture: \(error.localizedDescription)") }
        }
        return .processed(try await captureProcessed(angle: angle, onExposed: onExposed), zoom: zoom)
    }

    private func captureBurst(_ device: AVCaptureDevice, _ format: OSType, _ night: Bool, _ shake: Float, _ angle: CGFloat,
                              _ zoom: Double, _ onExposed: @escaping @Sendable () -> Void) async throws -> RawBurst {
        let f = device.activeFormat, bias = device.exposureTargetBias
        var plan = BCPlanInput(meteredDuration: device.exposureDuration.seconds, minDuration: f.minExposureDuration.seconds,
                               maxDuration: f.maxExposureDuration.seconds, meteredISO: device.iso, minISO: f.minISO, maxISO: f.maxISO,
                               shake: shake, night: night)
        var exposures = [BCExposure](repeating: BCExposure(), count: Int(BC_FRAMES_MAX))
        let planned = Int(bc_plan_burst(&plan, &exposures))
        exposures = Array(exposures.prefix(planned))

        // hold focus so every frame of the burst has the same framing
        let refocus = device.focusMode == .continuousAutoFocus && device.isFocusModeSupported(.locked)
        if refocus { withLock(device) { device.focusMode = .locked } }
        defer { if refocus { withLock(device) { device.focusMode = .continuousAutoFocus } } }

        let size = output.maxBracketedCapturePhotoCount
        let chunks = stride(from: 0, to: exposures.count, by: size).map { Array(exposures[$0..<min($0 + size, exposures.count)]) }
        let collector = BurstCollector(processor: processor, exposures: exposures, chunkSize: size, onExposed: onExposed)
        collectors[ObjectIdentifier(collector)] = collector
        defer { collectors[ObjectIdentifier(collector)] = nil }

        let result: BurstCollector.Result = try await withCheckedThrowingContinuation { continuation in
            collector.begin(continuation, requests: chunks.count)
            for (i, chunk) in chunks.enumerated() {
                var settings = bracket(format, chunk, device)
                if i > 0, #available(iOS 18.0, *), output.isShutterSoundSuppressionSupported {   // one click per photo, not one per bracket
                    let quiet = settings
                    if ObjCTry({ quiet.isShutterSoundSuppressionEnabled = true }) != nil { settings = bracket(format, chunk, device) }
                }
                collector.register(settings.uniqueID, chunk: i)
                if let reason = ObjCTry({ self.output.capturePhoto(with: settings, delegate: collector) }) {
                    collector.requestFailed(reason)
                }
            }
        }

        var info = BCBurst()
        info.width = Int32(result.width); info.height = Int32(result.height)
        info.frameCount = Int32(result.exposures.count)
        info.cfa = result.cfa
        withUnsafeMutableBytes(of: &info.exposure) { raw in
            let p = raw.bindMemory(to: BCExposure.self)
            for (i, e) in result.exposures.enumerated() { p[i] = e }
        }
        info.meteredDuration = plan.meteredDuration
        info.meteredISO = plan.meteredISO
        info.bias = bias
        info.night = night
        return RawBurst(frames: result.buffer, info: info, calibration: result.dng, angle: angle, zoom: zoom, exif: result.exif)
    }

    /// A quick ordinary photo for Lens; it is analysed, not saved.
    func captureForLens(angle: CGFloat) async throws -> Data {
        guard session.isRunning else { throw CaptureError.failed("The camera is not ready.") }
        return try await captureProcessed(angle: angle, quality: .balanced, onExposed: {})
    }

    private func captureProcessed(angle: CGFloat, quality: AVCapturePhotoOutput.QualityPrioritization = .quality, onExposed: @escaping @Sendable () -> Void) async throws -> Data {
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(angle) { connection.videoRotationAngle = angle }
        let settings = output.availablePhotoCodecTypes.contains(.hevc)
            ? AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc]) : AVCapturePhotoSettings()
        settings.photoQualityPrioritization = quality
        let delegate = SingleCollector(onExposed: onExposed)
        collectors[ObjectIdentifier(delegate)] = delegate
        defer { collectors[ObjectIdentifier(delegate)] = nil }
        return try await withCheckedThrowingContinuation { continuation in
            delegate.continuation = continuation
            if let reason = ObjCTry({ self.output.capturePhoto(with: settings, delegate: delegate) }) {
                delegate.finish(.failure(CaptureError.failed(reason)))
            }
        }
    }
}

// MARK: - Delegates

/// Copies each RAW frame out as it arrives, so the camera's small buffer pool never runs dry.
/// Callbacks and `begin`/`register` can come from different queues, hence the lock.
private final class BurstCollector: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    struct Result { let buffer: MTLBuffer; let width, height: Int; let cfa: (Int32, Int32, Int32, Int32); let exposures: [BCExposure]; let dng: Data; let exif: [String: Any] }

    private let processor: BurstProcessor
    private let planned: [BCExposure]
    private let chunkSize: Int
    private let onExposed: @Sendable () -> Void
    private let lock = NSRecursiveLock()
    private var continuation: CheckedContinuation<Result, Error>?
    private var chunkOf: [Int64: Int] = [:]
    private var pending = 0, exposed = 0, requests = 0
    private var buffer: MTLBuffer?
    private var width = 0, height = 0
    private var cfa: (Int32, Int32, Int32, Int32) = (0, 1, 1, 2)
    private var received: [BCExposure] = []
    private var dng: Data?
    private var exif: [String: Any] = [:]
    private var failure: String?

    init(processor: BurstProcessor, exposures: [BCExposure], chunkSize: Int, onExposed: @escaping @Sendable () -> Void) {
        self.processor = processor; planned = exposures; self.chunkSize = chunkSize; self.onExposed = onExposed
    }

    func begin(_ c: CheckedContinuation<Result, Error>, requests n: Int) { lock.withLock { continuation = c; pending = n; requests = n } }
    func register(_ id: Int64, chunk: Int) { lock.withLock { chunkOf[id] = chunk } }
    func requestFailed(_ reason: String) { lock.withLock { failure = reason; requests -= 1; completeOne() } }

    func photoOutput(_ output: AVCapturePhotoOutput, didCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) {
        let all = lock.withLock { exposed += 1; return exposed == requests }
        if all { onExposed() }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if let error { lock.withLock { failure = error.localizedDescription }; return }
        guard photo.isRawPhoto, let pixels = photo.pixelBuffer, let pattern = Self.pattern(CVPixelBufferGetPixelFormatType(pixels)) else { return }
        lock.lock(); defer { lock.unlock() }

        let w = CVPixelBufferGetWidth(pixels) & ~1, h = CVPixelBufferGetHeight(pixels) & ~1
        if buffer == nil {
            width = w; height = h; cfa = pattern
            buffer = processor.takeFrameBuffer(bytes: w * h * 2 * planned.count)
        }
        guard let buffer, w == width, h == height, received.count < planned.count else { return }

        CVPixelBufferLockBaseAddress(pixels, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let source = CVPixelBufferGetBaseAddress(pixels) else { return }
        let target = buffer.contents() + received.count * w * h * 2, stride = CVPixelBufferGetBytesPerRow(pixels)
        if stride == w * 2 { memcpy(target, source, w * h * 2) }
        else { for y in 0..<h { memcpy(target + y * w * 2, source + y * stride, w * 2) } }

        // trust what the sensor reports over what was asked for
        let frame = (chunkOf[photo.resolvedSettings.uniqueID] ?? 0) * chunkSize + max(photo.sequenceCount - 1, 0)
        var exposure = planned[min(frame, planned.count - 1)]
        let meta = photo.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        if let t = meta[kCGImagePropertyExifExposureTime as String] as? Double, t > 0 { exposure.duration = t }
        if let s = (meta[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber])?.first?.floatValue, s > 0 { exposure.iso = s }
        received.append(exposure)
        if dng == nil { dng = photo.fileDataRepresentation(); exif = meta }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        lock.withLock {
            if let error { failure = error.localizedDescription }
            completeOne()
        }
    }

    private func completeOne() {
        pending -= 1
        guard pending == 0, let c = continuation else { return }
        continuation = nil
        if let buffer, let dng, !received.isEmpty {      // a partial burst still makes a photo
            c.resume(returning: Result(buffer: buffer, width: width, height: height, cfa: cfa, exposures: received, dng: dng, exif: exif))
        } else {
            if let buffer { processor.returnFrameBuffer(buffer) }
            c.resume(throwing: CaptureError.failed(failure ?? "No RAW frames arrived."))
        }
    }

    private static func pattern(_ type: OSType) -> (Int32, Int32, Int32, Int32)? {
        switch type {
        case kCVPixelFormatType_14Bayer_RGGB: (0, 1, 1, 2)
        case kCVPixelFormatType_14Bayer_BGGR: (2, 1, 1, 0)
        case kCVPixelFormatType_14Bayer_GRBG: (1, 0, 2, 1)
        case kCVPixelFormatType_14Bayer_GBRG: (1, 2, 0, 1)
        default: nil
        }
    }
}

private final class SingleCollector: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    var continuation: CheckedContinuation<Data, Error>?
    private let onExposed: @Sendable () -> Void
    private var data: Data?
    init(onExposed: @escaping @Sendable () -> Void) { self.onExposed = onExposed }

    func finish(_ result: Swift.Result<Data, Error>) { continuation?.resume(with: result); continuation = nil }
    func photoOutput(_ output: AVCapturePhotoOutput, didCapturePhotoFor resolvedSettings: AVCaptureResolvedPhotoSettings) { onExposed() }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) { data = photo.fileDataRepresentation() }
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings, error: Error?) {
        if let data { finish(.success(data)) } else { finish(.failure(CaptureError.failed(error?.localizedDescription ?? "No photo arrived."))) }
    }
}
