import SwiftUI
import UIKit
import UniformTypeIdentifiers
import VisionKit

/// The last photo, full screen: swipe down to close, pinch or double-tap to zoom, tap to hide the buttons.
struct PhotoViewer: View {
    let image: UIImage?
    let file: Data?
    @State private var full: UIImage?       // every pixel, and HDR
    @Environment(\.dismiss) private var dismiss
    @State private var drag = CGSize.zero
    @State private var closing = false
    @State private var buttonsHidden = false
    @State private var lensOn = false
    @State private var web: WebPage?

    var body: some View {
        GeometryReader { screen in
            let pull = min(max(drag.height / max(screen.size.height, 1), 0), 1)
            ZStack {
                Color.black.opacity(1 - Double(min(pull * 2, 1))).ignoresSafeArea()
                if let image {
                    ZoomableImage(image: full ?? image, liveText: lensOn, bottomInset: 0,
                                  onTap: { withAnimation(.easeOut(duration: 0.2)) { buttonsHidden.toggle() } },
                                  onDrag: { if !closing { drag = $0 } },
                                  onRelease: { distance, speed in
                                      if distance > 120 || speed > 900 { close(screen.size.height) }
                                      else { withAnimation(.snappy(duration: 0.3)) { drag = .zero } }
                                  })
                        .id(ObjectIdentifier(image))        // a new photo starts unzoomed, without the old one's text
                        .scaleEffect(1 - pull * 0.35)
                        .offset(drag)
                        .ignoresSafeArea()
                        .accessibilityLabel("Last photo")
                        .accessibilityAction(.escape) { dismiss() }
                }
                Group {
                    HStack(spacing: 12) {
                        if let image, let file {
                            ShareLink(item: PhotoFile(data: file), preview: SharePreview("Photo", image: Image(uiImage: image))) { RoundIcon("square.and.arrow.up") }
                                .accessibilityLabel("Share")
                        }
                        Button { withAnimation(.snappy) { lensOn.toggle() } } label: { RoundIcon("text.viewfinder", tint: lensOn ? .yellow : .white) }
                            .accessibilityLabel("Lens").accessibilityAddTraits(lensOn ? .isSelected : [])
                        Button { dismiss() } label: { RoundIcon("xmark") }.accessibilityLabel("Close")
                    }
                    .padding()
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                    if lensOn, let image {
                        LensResultsBar(image: image) { web = $0 }
                            .padding(.bottom, 12).frame(maxHeight: .infinity, alignment: .bottom).transition(.opacity)
                    }
                }
                .opacity(buttonsHidden || drag != .zero ? 0 : 1)
            }
        }
        .statusBarHidden(buttonsHidden)
        .task(id: image.map(ObjectIdentifier.init)) {       // another photo can finish while this is open
            full = nil
            guard let file, let opened = await Self.open(file), !Task.isCancelled else { return }
            full = opened
        }
        .presentationBackground(.clear)         // the camera shows through while the photo is pulled away
        .sheet(item: $web) { WebView(page: $0).ignoresSafeArea() }
    }

    private nonisolated static func open(_ file: Data) async -> UIImage? {
        await Task.detached(priority: .userInitiated) { decode(file) }.value
    }

    private nonisolated static func decode(_ file: Data) -> UIImage? {
        var settings = UIImageReader.Configuration()
        settings.prefersHighDynamicRange = true
        settings.preparesImagesForDisplay = true
        return UIImageReader(configuration: settings).image(data: file)
    }

    /// Lets the photo fall off the screen, then removes the empty cover without a second animation.
    private func close(_ height: CGFloat) {
        guard !closing else { return }
        closing = true
        withAnimation(.easeOut(duration: 0.22)) { drag.height = height * 1.2 } completion: {
            var still = Transaction()
            still.disablesAnimations = true
            withTransaction(still) { dismiss() }
        }
    }
}

/// Shares the photo exactly as saved, HDR included.
struct PhotoFile: Transferable {
    let data: Data
    static var transferRepresentation: some TransferRepresentation { DataRepresentation(exportedContentType: .heic) { $0.data } }
}

/// UIScrollView gives the exact pinch, pan and bounce people know from Photos.
struct ZoomableImage: UIViewRepresentable {
    let image: UIImage
    let liveText: Bool              // Apple's Live Text and Visual Look Up on top of the picture
    let bottomInset: CGFloat        // keeps their buttons clear of ours
    let onTap: () -> Void
    let onDrag: (CGSize) -> Void
    let onRelease: (_ distance: CGFloat, _ speed: CGFloat) -> Void

    func makeUIView(context: Context) -> ZoomView { ZoomView() }

    func updateUIView(_ view: ZoomView, context: Context) {
        view.onTap = onTap; view.onDrag = onDrag; view.onRelease = onRelease
        view.show(image)
        view.setLiveText(liveText, bottomInset: bottomInset)
    }

    final class ZoomView: UIScrollView, UIScrollViewDelegate {
        var onTap: () -> Void = {}
        var onDrag: (CGSize) -> Void = { _ in }
        var onRelease: (CGFloat, CGFloat) -> Void = { _, _ in }
        private let picture = UIImageView()
        private let pull = UIPanGestureRecognizer()
        private var fitted = CGSize.zero
        private var interaction: ImageAnalysisInteraction?
        private var analysis: Task<Void, Never>?

        init() {
            super.init(frame: .zero)
            delegate = self
            minimumZoomScale = 1; maximumZoomScale = 6
            showsHorizontalScrollIndicator = false; showsVerticalScrollIndicator = false
            contentInsetAdjustmentBehavior = .never
            picture.preferredImageDynamicRange = .high
            addSubview(picture)
            let once = UITapGestureRecognizer(target: self, action: #selector(tapped))
            let twice = UITapGestureRecognizer(target: self, action: #selector(doubleTapped))
            twice.numberOfTapsRequired = 2
            once.require(toFail: twice)
            pull.addTarget(self, action: #selector(pulled))
            pull.maximumNumberOfTouches = 1
            panGestureRecognizer.require(toFail: pull)
            [once, twice, pull].forEach(addGestureRecognizer)
        }
        required init?(coder: NSCoder) { nil }

        func show(_ image: UIImage) {
            guard picture.image !== image else { return }
            let old = picture.image?.size, new = image.size
            picture.image = image
            // the full version of the same picture keeps the zoom and the selected text
            if let old, new.height > 0, old.height > 0, abs(old.width / old.height - new.width / new.height) < 0.01 { return }
            setLiveText(false, bottomInset: 0)
            fitted = .zero
            setNeedsLayout()
        }

        func setLiveText(_ on: Bool, bottomInset: CGFloat) {
            guard on != (interaction != nil) else { return }
            picture.isUserInteractionEnabled = on
            guard on, ImageAnalyzer.isSupported, let image = picture.image else {
                analysis?.cancel()
                if let interaction { picture.removeInteraction(interaction) }
                interaction = nil
                return
            }
            let new = ImageAnalysisInteraction()
            new.preferredInteractionTypes = [.automatic, .visualLookUp]
            new.supplementaryInterfaceContentInsets = UIEdgeInsets(top: 0, left: 0, bottom: bottomInset, right: 0)
            picture.addInteraction(new)
            interaction = new
            analysis = Task { @MainActor in
                let types: ImageAnalyzer.AnalysisTypes = [.text, .machineReadableCode, .visualLookUp]
                if let result = try? await ImageAnalyzer().analyze(image, configuration: ImageAnalyzer.Configuration(types)), !Task.isCancelled {
                    new.analysis = result
                }
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            if bounds.size != fitted, let size = picture.image?.size, size.width > 0, size.height > 0, bounds.width > 0 {
                fitted = bounds.size
                zoomScale = 1
                let fit = min(bounds.width / size.width, bounds.height / size.height)
                picture.frame = CGRect(x: 0, y: 0, width: size.width * fit, height: size.height * fit)
                contentSize = picture.frame.size
            }
            let x = max((bounds.width - contentSize.width) / 2, 0), y = max((bounds.height - contentSize.height) / 2, 0)
            let inset = UIEdgeInsets(top: y, left: x, bottom: y, right: x)
            if contentInset != inset { contentInset = inset }
        }

        func viewForZooming(in scrollView: UIScrollView) -> UIView? { picture }
        func scrollViewDidZoom(_ scrollView: UIScrollView) { setNeedsLayout() }

        /// Pulling the photo away only starts downwards, and only when it isn't zoomed in.
        override func gestureRecognizerShouldBegin(_ gesture: UIGestureRecognizer) -> Bool {
            guard gesture === pull else { return super.gestureRecognizerShouldBegin(gesture) }
            let v = pull.velocity(in: self)
            return zoomScale <= 1.01 && v.y > 0 && v.y > abs(v.x)
        }

        @objc private func tapped() { onTap() }

        @objc private func doubleTapped(_ g: UITapGestureRecognizer) {
            if zoomScale > 1.01 { setZoomScale(1, animated: true); return }
            let p = g.location(in: picture), w = bounds.width / 3, h = bounds.height / 3
            zoom(to: CGRect(x: p.x - w / 2, y: p.y - h / 2, width: w, height: h), animated: true)
        }

        @objc private func pulled() {
            let moved = pull.translation(in: window)      // the view itself moves, the window doesn't
            switch pull.state {
            case .began, .changed: onDrag(CGSize(width: moved.x, height: max(moved.y, 0)))
            case .ended: onRelease(moved.y, pull.velocity(in: window).y)
            case .cancelled, .failed: onRelease(0, 0)
            default: break
            }
        }
    }
}
