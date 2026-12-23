import CoreGraphics
import Foundation
import ImageIO
import Metal
import UIKit
import UniformTypeIdentifiers

enum ProcessingError: LocalizedError {
    case unsupported, badCalibration, gpu(String), encode
    var errorDescription: String? {
        switch self {
        case .unsupported: "This device cannot process bursts."
        case .badCalibration: "The camera did not provide the RAW calibration data."
        case .gpu(let why): "Processing failed. \(why)"
        case .encode: "The photo could not be saved as HEIC."
        }
    }
}

/// Runs the pass list from BurstCore on the GPU. One photo at a time, off the main thread.
final class BurstProcessor: @unchecked Sendable {
    private let device: MTLDevice
    private let commands: MTLCommandQueue
    private let images = HDRPhoto.makeContext()
    private var kernels: [String: MTLComputePipelineState] = [:]
    private let queue = DispatchQueue(label: "burst.processing", qos: .userInitiated)
    private let lock = NSLock()
    private var freeFrames: [MTLBuffer] = []
    private var work: [Int: MTLBuffer] = [:]        // touched only on `queue`
    private var levelScale: Float = 0               // RAW samples per DNG level, as last measured; only on `queue`

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(), let commands = device.makeCommandQueue() else { return nil }
        self.device = device; self.commands = commands
        queue.async { [self] in try? loadKernels() }     // compile before the first photo
    }

    private func loadKernels() throws {
        guard kernels.isEmpty else { return }
        guard let library = device.makeDefaultLibrary() else { throw ProcessingError.unsupported }
        var built: [String: MTLComputePipelineState] = [:]
        for i in 0..<bc_kernel_count() {
            let name = String(cString: bc_kernel_name(i))
            guard let function = library.makeFunction(name: name) else { throw ProcessingError.unsupported }
            built[name] = try device.makeComputePipelineState(function: function)
        }
        kernels = built
    }

    // MARK: Buffers

    func takeFrameBuffer(bytes: Int) -> MTLBuffer? {
        lock.lock()
        if let i = freeFrames.firstIndex(where: { $0.length >= bytes }) {
            defer { lock.unlock() }
            return freeFrames.remove(at: i)
        }
        freeFrames.removeAll()
        lock.unlock()
        return device.makeBuffer(length: bytes, options: .storageModeShared)
    }

    func returnFrameBuffer(_ buffer: MTLBuffer) { lock.withLock { if freeFrames.count < 1 { freeFrames.append(buffer) } } }

    /// Called on memory warnings and in the background.
    func releaseMemory() {
        lock.withLock { freeFrames.removeAll() }
        queue.async { [self] in work.removeAll() }
    }

    // MARK: Processing

    /// Returns a HEIC photo. Waits for the foreground if iOS denies GPU access in the background.
    func process(_ burst: RawBurst) async throws -> Data {
        defer { returnFrameBuffer(burst.frames) }
        while true {
            do {
                return try await withCheckedThrowingContinuation { c in
                    queue.async { c.resume(with: Result { try autoreleasepool { try self.run(burst) } }) }
                }
            } catch let error as MTLCommandBufferError where error.code == .notPermitted {
                var inBackground = true
                while inBackground {
                    try await Task.sleep(for: .milliseconds(500))
                    inBackground = await MainActor.run { UIApplication.shared.applicationState == .background }
                }
            }
        }
    }

    private func run(_ burst: RawBurst) throws -> Data {
        try loadKernels()
        let calibration = UnsafeMutablePointer<BCDng>.allocate(capacity: 1)
        defer { calibration.deallocate() }
        let parsed = burst.calibration.withUnsafeBytes { bc_parse_dng($0.bindMemory(to: UInt8.self).baseAddress, $0.count, calibration) }
        guard parsed else { throw ProcessingError.badCalibration }

        let raw = burst.frames.contents().assumingMemoryBound(to: UInt16.self)
        var sure = false
        let scale = bc_match_levels(raw, &burst.info, calibration, levelScale, &sure)
        if sure { levelScale = scale }
        let reference = bc_pick_reference(raw, &burst.info)
        guard let pipeline = bc_pipeline_create(&burst.info, calibration, reference) else { throw ProcessingError.unsupported }
        defer { bc_pipeline_destroy(pipeline) }

        let shared: Set<Int> = [Int(bc_gainmap_buffer()), Int(bc_luma_buffer()), Int(bc_output_buffer()), Int(bc_hdr_buffer())]
        for id in 0..<Int(bc_buffer_count(pipeline)) where id != Int(bc_raw_buffer()) {
            let size = max(bc_buffer_size(pipeline, Int32(id)), 16)
            if let have = work[id], have.length >= size { continue }
            guard let made = device.makeBuffer(length: size, options: shared.contains(id) ? .storageModeShared : .storageModePrivate) else {
                throw ProcessingError.gpu("Not enough memory.")
            }
            work[id] = made
        }
        work[Int(bc_raw_buffer())] = burst.frames
        defer { work[Int(bc_raw_buffer())] = nil }
        memcpy(work[Int(bc_gainmap_buffer())]!.contents(), bc_gainmap_data(pipeline), bc_buffer_size(pipeline, bc_gainmap_buffer()))

        try execute(pipeline, stage: 0)
        bc_auto_tone(pipeline, work[Int(bc_luma_buffer())]!.contents().assumingMemoryBound(to: UInt16.self))
        try execute(pipeline, stage: 1)
        // kept in the file so a colour problem can be traced from the photo alone
        let levels = calibration.pointee
        let note = String(format: "ANcamera %d frames, black %.0f, white %.0f, scale %g%@, exposure %+.1f, corners x%.1f",
                          burst.info.frameCount, levels.black.0, levels.white, scale, sure ? "" : " (guess)", burst.info.bias, bc_corner_gain(calibration))
        let gains = work[Int(bc_hdr_buffer())]!.contents()
        let headroom = burst.hdr ? bc_hdr_headroom(pipeline, gains.assumingMemoryBound(to: UInt16.self)) : 1
        return try encode(work[Int(bc_output_buffer())]!, gains, headroom, burst, note)
    }

    private func execute(_ pipeline: OpaquePointer, stage: Int32) throws {
        let count = bc_pass_count(pipeline, stage)
        var running: [MTLCommandBuffer] = []
        var i: Int32 = 0
        while i < count {
            // short command buffers leave gaps for the live preview
            guard let buffer = commands.makeCommandBuffer(), let encoder = buffer.makeComputeCommandEncoder() else { throw ProcessingError.gpu("") }
            for _ in 0..<8 where i < count {
                guard let kernel = kernels[String(cString: bc_pass_kernel(pipeline, stage, i))] else { throw ProcessingError.unsupported }
                encoder.setComputePipelineState(kernel)
                for slot in 0..<bc_pass_binding_count(pipeline, stage, i) {
                    let b = bc_pass_binding(pipeline, stage, i, slot)
                    encoder.setBuffer(work[Int(b.buffer)], offset: b.offset, index: Int(slot))
                }
                encoder.setBytes(bc_pass_params(pipeline, stage, i), length: bc_params_size(), index: 8)
                var x: Int32 = 0, y: Int32 = 0
                bc_pass_grid(pipeline, stage, i, &x, &y)
                let grid = MTLSize(width: Int(x), height: Int(y), depth: 1)
                if bc_pass_is_tiled(pipeline, stage, i) {
                    encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1))
                } else {
                    let w = kernel.threadExecutionWidth
                    encoder.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: w, height: max(1, kernel.maxTotalThreadsPerThreadgroup / w), depth: 1))
                }
                i += 1
            }
            encoder.endEncoding()
            buffer.commit()
            running.append(buffer)
        }
        running.last?.waitUntilCompleted()
        if let error = running.lazy.compactMap(\.error).first {
            if let e = error as? MTLCommandBufferError { throw e }
            throw ProcessingError.gpu(error.localizedDescription)
        }
    }

    private func encode(_ pixels: MTLBuffer, _ gains: UnsafeMutableRawPointer, _ headroom: Float, _ burst: RawBurst, _ note: String) throws -> Data {
        var exif = burst.exif
        exif[kCGImagePropertyExifUserComment as String] = note
        let w = Int(burst.info.width), h = Int(burst.info.height)
        guard let provider = CGDataProvider(dataInfo: nil, data: pixels.contents(), size: w * h * 4, releaseData: { _, _, _ in }),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                  space: CGColorSpace(name: CGColorSpace.displayP3)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw ProcessingError.encode }
        let orientation: CGImagePropertyOrientation = switch Int(burst.angle.rounded()) { case 90: .right; case 180: .down; case 270: .left; default: .up }
        let properties: [CFString: Any] = [
            kCGImagePropertyOrientation: orientation.rawValue,
            kCGImagePropertyExifDictionary: exif,
            kCGImagePropertyTIFFDictionary: [kCGImagePropertyTIFFSoftware: "ANcamera", kCGImagePropertyTIFFMake: "Apple", kCGImagePropertyTIFFModel: "iPhone"],
        ]
        if burst.hdr, let data = HDRPhoto.heic(picture: .init(base: pixels.contents(), width: w, height: h, bytesPerPixel: 4),
                                               gains: .init(base: gains, width: w / 4, height: h / 4, bytesPerPixel: 8), headroom: headroom,
                                               zoom: burst.zoom, orientation: orientation, quality: Self.quality, properties: properties, context: images) {
            return data
        }
        return try Self.heic(image, zoom: burst.zoom, properties: properties)
    }

    static let quality = 0.94

    static func heic(_ image: CGImage, zoom: Double, properties: [CFString: Any]) throws -> Data {
        var image = image
        if zoom > 1.01 {
            let w = (Double(image.width) / zoom).rounded(), h = (Double(image.height) / zoom).rounded()
            image = image.cropping(to: CGRect(x: ((Double(image.width) - w) / 2).rounded(), y: ((Double(image.height) - h) / 2).rounded(), width: w, height: h)) ?? image
        }
        let data = NSMutableData()
        guard let file = CGImageDestinationCreateWithData(data, UTType.heic.identifier as CFString, 1, nil) else { throw ProcessingError.encode }
        var all = properties
        all[kCGImageDestinationLossyCompressionQuality] = quality
        CGImageDestinationAddImage(file, image, all as CFDictionary)
        guard CGImageDestinationFinalize(file) else { throw ProcessingError.encode }
        return data as Data
    }
}
