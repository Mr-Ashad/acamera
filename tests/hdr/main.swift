// Writes a small HDR photo with the app's own code and checks what other apps will find in the file.
// swiftc ACamera/App/HDRPhoto.swift tests/hdr/main.swift -o hdrtest && ./hdrtest
import CoreImage
import Foundation
import ImageIO

let w = 512, h = 384, gw = w / 4, gh = h / 4
let picture = UnsafeMutableRawPointer.allocate(byteCount: w * h * 4, alignment: 64)
let gains = UnsafeMutableRawPointer.allocate(byteCount: gw * gh * 8, alignment: 64)
// grey picture; the top left quarter is white and should shine four times brighter
for y in 0..<h { for x in 0..<w {
    let lit = x < w / 2 && y < h / 2, p = picture.advanced(by: (y * w + x) * 4).assumingMemoryBound(to: UInt8.self)
    p[0] = lit ? 250 : 90; p[1] = p[0]; p[2] = p[0]; p[3] = 255
} }
for y in 0..<gh { for x in 0..<gw {
    let lit = x < gw / 2 && y < gh / 2, p = gains.advanced(by: (y * gw + x) * 8).assumingMemoryBound(to: UInt16.self)
    let g: UInt16 = lit ? 0x4400 : 0x3C00            // 4.0 and 1.0 as half floats
    p[0] = g; p[1] = g; p[2] = g; p[3] = 0x3C00
} }

func check(_ ok: Bool, _ what: String) { print(ok ? "ok  " : "FAIL", what); if !ok { exit(1) } }

guard let data = HDRPhoto.heic(picture: .init(base: picture, width: w, height: h, bytesPerPixel: 4),
                               gains: .init(base: gains, width: gw, height: gh, bytesPerPixel: 8), headroom: 4, zoom: 1,
                               orientation: .right, quality: 0.92,
                               properties: [kCGImagePropertyExifDictionary: [kCGImagePropertyExifUserComment as String: "test"]],
                               context: HDRPhoto.makeContext()) else { print("FAIL nothing written"); exit(1) }
print("file", data.count, "bytes")
let source = CGImageSourceCreateWithData(data as CFData, nil)!
let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as! [CFString: Any]
check(info[kCGImagePropertyPixelWidth] as? Int == h && info[kCGImagePropertyPixelHeight] as? Int == w, "turned upright")
check((info[kCGImagePropertyOrientation] as? Int ?? 1) == 1, "no second rotation")
check(((info[kCGImagePropertyExifDictionary] as? [CFString: Any])?[kCGImagePropertyExifUserComment] as? String) == "test", "camera data kept")
let kinds = [kCGImageAuxiliaryDataTypeHDRGainMap, kCGImageAuxiliaryDataTypeISOGainMap]
check(kinds.contains { CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, 0, $0) != nil }, "gain map inside")

func brightness(_ image: CIImage, _ x: CGFloat, _ y: CGFloat) -> Float {
    var v = [Float](repeating: 0, count: 4)
    HDRPhoto.makeContext().render(image, toBitmap: &v, rowBytes: 16, bounds: CGRect(x: x, y: y, width: 1, height: 1), format: .RGBAf,
                                  colorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3))
    return v[1]
}
let sdr = CIImage(data: data)!, hdr = CIImage(data: data, options: [.expandToHDR: true])!
// turned right, the lit quarter sits at the top right; Core Image counts from the bottom
let lit = (CGFloat(h) * 0.75, CGFloat(w) * 0.75), dark = (CGFloat(h) * 0.25, CGFloat(w) * 0.25)
let a = brightness(sdr, lit.0, lit.1), b = brightness(hdr, lit.0, lit.1), c = brightness(sdr, dark.0, dark.1), d = brightness(hdr, dark.0, dark.1)
print("lit: normal \(a), HDR \(b); dark: normal \(c), HDR \(d)")
check(a > 0.8 && a < 1.05, "normal picture unchanged")
check(b / a > 2.8 && b / a < 5, "bright area shines in HDR")
check(abs(d / c - 1) < 0.15, "dark area stays the same")
