import AVFoundation
import CoreImage
import UIKit
import Vision

/// One thing Lens recognised. `box` is in upright picture coordinates, 0...1 from the top left; empty when it has no place.
struct LensResult: Identifiable, Hashable, Sendable {
    enum Kind: Int { case link, barcode, code, text, label }
    let id: String
    let kind: Kind
    var value: String
    var box: CGRect
    var confidence: Float

    init(_ kind: Kind, _ value: String, box: CGRect = .zero, confidence: Float = 1) {
        id = "\(kind.rawValue) \(value)"; self.kind = kind; self.value = value; self.box = box; self.confidence = confidence
    }
}

/// Apple's on-device models for codes, text and objects. Nothing leaves the phone here.
enum LensFinder {
    static func find(_ handler: VNImageRequestHandler, lines: Int, labels: Int) throws -> [LensResult] {
        let text = VNRecognizeTextRequest(), codes = VNDetectBarcodesRequest(), classes = VNClassifyImageRequest()
        text.recognitionLevel = .accurate
        text.automaticallyDetectsLanguage = true
        try handler.perform([text, codes, classes])

        func place(_ b: CGRect) -> CGRect { CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height) }
        var found: [LensResult] = []
        for code in codes.results ?? [] {
            guard let value = code.payloadStringValue, !value.isEmpty else { continue }
            let kind: LensResult.Kind
            if [.ean13, .ean8, .upce].contains(code.symbology) { kind = .barcode }
            else if let url = URL(string: value), ["http", "https"].contains(url.scheme?.lowercased()), url.host != nil { kind = .link }
            else { kind = .code }
            found.append(LensResult(kind, value, box: place(code.boundingBox)))
        }
        // biggest text first: on a package that is usually the brand and the product name
        found += (text.results ?? [])
            .sorted { $0.boundingBox.height > $1.boundingBox.height }
            .compactMap { line in line.topCandidates(1).first.map { ($0, line.boundingBox) } }
            .filter { $0.0.confidence > 0.4 && $0.0.string.count > 1 }
            .prefix(lines).map { LensResult(.text, $0.0.string, box: place($0.1), confidence: $0.0.confidence) }
        found += (classes.results ?? [])
            .filter { $0.hasMinimumRecall(0.01, forPrecision: 0.9) }
            .sorted { $0.confidence > $1.confidence }
            .prefix(labels).map { LensResult(.label, $0.identifier.replacingOccurrences(of: "_", with: " ").capitalized, confidence: $0.confidence) }
        var seen = Set<String>()
        return found.filter { seen.insert($0.id).inserted }
    }

    static func find(in image: CGImage) async throws -> [LensResult] {
        try await Task.detached(priority: .userInitiated) {
            try LensFinder.find(VNImageRequestHandler(cgImage: image, options: [:]), lines: 8, labels: 4)
        }.value
    }
}

/// Reads the live viewfinder a few times a second. Frames that arrive while it is busy are dropped.
final class LensScanner: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    struct View { var zoom = 1.0; var angle: CGFloat = 90; var paused = false }

    let output = AVCaptureVideoDataOutput()
    var onResults: @Sendable ([LensResult]) -> Void = { _ in }      // set once, before the session starts
    private let queue = DispatchQueue(label: "camera.lens", qos: .userInitiated)
    private let lock = NSLock()
    private var view = View()
    private var last = ContinuousClock.now - .seconds(10)           // touched only on `queue`

    override init() {
        super.init()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        output.setSampleBufferDelegate(self, queue: queue)
    }

    func update(_ change: (inout View) -> Void) { lock.withLock { change(&view) } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let view = lock.withLock { self.view }
        let hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
        guard !view.paused, ContinuousClock.now - last > .milliseconds(hot ? 1000 : 350), let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        last = ContinuousClock.now

        // only what the viewfinder shows
        var image = CIImage(cvPixelBuffer: pixels)
        if view.zoom > 1.01 {
            let full = image.extent, w = full.width / view.zoom, h = full.height / view.zoom
            let part = CGRect(x: full.midX - w / 2, y: full.midY - h / 2, width: w, height: h).integral
            image = image.cropped(to: part).transformed(by: CGAffineTransform(translationX: -part.minX, y: -part.minY))
        }
        // frames arrive in portrait; `turns` is how far the phone is turned away from that, in quarter turns clockwise
        let turns = ((Int((90 - view.angle) / 90) % 4) + 4) % 4
        let orientation: CGImagePropertyOrientation = [.up, .left, .down, .right][turns]
        guard var found = try? LensFinder.find(VNImageRequestHandler(ciImage: image, orientation: orientation, options: [:]), lines: 3, labels: 1) else { return }
        for i in found.indices where !found[i].box.isEmpty {
            for _ in 0..<turns { let b = found[i].box; found[i].box = CGRect(x: 1 - b.maxY, y: b.minX, width: b.height, height: b.width) }
        }
        onResults(found)
    }
}

/// Keeps live results calm: they stay a moment after they are lost, and a slightly different reading of the same text is the same text.
struct LensTracker {
    private var kept: [(result: LensResult, seen: Date)] = []

    mutating func update(_ new: [LensResult], now: Date = .now) -> [LensResult] {
        for r in new {
            if let i = kept.firstIndex(where: { $0.result.id == r.id || ($0.result.kind == .text && r.kind == .text && Self.similar($0.result.value, r.value)) }) {
                kept[i].result.box = r.box
                kept[i].seen = now
                if r.confidence > kept[i].result.confidence { kept[i].result.value = r.value; kept[i].result.confidence = r.confidence }
            } else { kept.append((r, now)) }
        }
        kept.removeAll { now.timeIntervalSince($0.seen) > 1.2 }
        return kept.enumerated()
            .sorted { ($0.element.result.kind.rawValue, $0.offset) < ($1.element.result.kind.rawValue, $1.offset) }
            .map(\.element.result)
    }

    private static func similar(_ a: String, _ b: String) -> Bool {
        abs(a.count - b.count) < 4 && a.lowercased().difference(from: b.lowercased()).count <= max(2, a.count / 3)
    }
}
