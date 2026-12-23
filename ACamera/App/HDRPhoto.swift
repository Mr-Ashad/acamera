import CoreGraphics
import CoreImage
import Foundation
import ImageIO

/// Saves a photo that shines on HDR screens and still looks right everywhere else: a normal picture plus a gain map (Adaptive HDR).
/// Uses no app types, so `tests/hdr.swift` can check the real file on a Mac.
enum HDRPhoto {
    static var isSupported: Bool { if #available(iOS 18.0, macOS 15.0, *) { true } else { false } }

    struct Plane { let base: UnsafeMutableRawPointer; let width, height, bytesPerPixel: Int }

    /// `picture` is RGBA8 in Display P3, `gains` RGBA16F with the linear brightness gain at a quarter of the size.
    static func heic(picture: Plane, gains: Plane, headroom: Float, zoom: Double, orientation: CGImagePropertyOrientation,
                     quality: Double, properties: [CFString: Any], context: CIContext) -> Data? {
        guard #available(iOS 18.0, macOS 15.0, *), headroom > 1.05,
              let p3 = CGColorSpace(name: CGColorSpace.displayP3), let linear = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else { return nil }

        func image(_ p: Plane, _ format: CIFormat, _ space: CGColorSpace) -> CIImage {
            let row = p.width * p.bytesPerPixel
            return CIImage(bitmapData: Data(bytesNoCopy: p.base, count: row * p.height, deallocator: .none), bytesPerRow: row,
                           size: CGSize(width: p.width, height: p.height), format: format, colorSpace: space)
        }
        let normal = image(picture, .RGBA8, p3), full = normal.extent
        let scale = CGFloat(picture.width / gains.width)
        // Core Image counts from the bottom, the planes from the top
        let gain = image(gains, .RGBAh, linear).clampedToExtent()
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale).concatenating(CGAffineTransform(translationX: 0, y: full.height - CGFloat(gains.height) * scale)))
            .cropped(to: full)
        let bright = normal.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: gain])

        func framed(_ image: CIImage) -> CIImage {
            let w = (full.width / zoom / 2).rounded() * 2, h = (full.height / zoom / 2).rounded() * 2
            let part = CGRect(x: ((full.width - w) / 2).rounded(), y: ((full.height - h) / 2).rounded(), width: w, height: h)
            let turned = image.cropped(to: part).oriented(orientation)
            return turned.transformed(by: CGAffineTransform(translationX: -turned.extent.minX, y: -turned.extent.minY))
        }
        var about: [AnyHashable: Any] = [:]
        for (key, value) in properties where key != kCGImagePropertyOrientation { about[key as String] = value }
        let base = framed(normal).settingProperties(about)
        var hdr = framed(bright)
        if #available(iOS 26.0, macOS 26.0, *) { hdr = hdr.settingContentHeadroom(headroom) }
        return context.heifRepresentation(of: base, format: .RGBA8, colorSpace: p3, options: [
            .hdrImage: hdr,
            CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): quality,
        ])
    }

    static func makeContext() -> CIContext {
        CIContext(options: [.workingFormat: CIFormat.RGBAh, .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) as Any,
                            .cacheIntermediates: false])
    }
}
