import AVFoundation
import AVKit
import SwiftUI

/// AVCaptureVideoPreviewLayer: the lowest-latency, lowest-power viewfinder iOS offers.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let zoom: Double
    let onTap: (_ device: CGPoint, _ view: CGPoint) -> Void
    let onHold: (_ device: CGPoint, _ view: CGPoint) -> Void
    let onHardwareShutter: () -> Void

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        var onTap: ((CGPoint, CGPoint) -> Void)?
        var onHold: ((CGPoint, CGPoint) -> Void)?

        @objc func tapped(_ g: UITapGestureRecognizer) {
            onTap?(previewLayer.captureDevicePointConverted(fromLayerPoint: g.location(in: self)), g.location(in: superview))
        }
        @objc func held(_ g: UILongPressGestureRecognizer) {
            guard g.state == .began else { return }
            onHold?(previewLayer.captureDevicePointConverted(fromLayerPoint: g.location(in: self)), g.location(in: superview))
        }
    }

    final class Coordinator { var shutter: () -> Void = {} }
    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UIView {
        let container = UIView(), view = PreviewView()
        container.clipsToBounds = true
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        if #available(iOS 26.0, *), view.previewLayer.isDeferredStartSupported { view.previewLayer.isDeferredStartEnabled = false }
        view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        container.addSubview(view)
        view.addGestureRecognizer(UITapGestureRecognizer(target: view, action: #selector(PreviewView.tapped)))
        view.addGestureRecognizer(UILongPressGestureRecognizer(target: view, action: #selector(PreviewView.held)))
        if #available(iOS 17.2, *) {       // volume buttons and Camera Control
            let coordinator = context.coordinator
            container.addInteraction(AVCaptureEventInteraction(handler: { event in if event.phase == .ended { coordinator.shutter() } }))
        }
        return container
    }

    func updateUIView(_ container: UIView, context: Context) {
        context.coordinator.shutter = onHardwareShutter
        guard let view = container.subviews.first as? PreviewView else { return }
        view.onTap = onTap
        view.onHold = onHold
        view.transform = CGAffineTransform(scaleX: zoom, y: zoom)
    }
}
