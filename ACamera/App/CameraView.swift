import SwiftUI

struct CameraView: View {
    @Bindable var model: CameraModel
    @State private var focusPoint: CGPoint?
    @State private var focusID = 0
    @State private var pinchStart: Double?
    @State private var showPhoto = false

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 0)
            viewfinder
            Spacer(minLength: 16)
            modePicker.padding(.bottom, 20)
            controls.padding(.bottom, 24)
        }
        .background(Color.black.ignoresSafeArea())
        .fullScreenCover(isPresented: $showPhoto) { PhotoViewer(image: model.lastPhoto) }
        .sheet(item: $model.lensPhoto) { LensView(photo: $0) }
        .alert("Camera", isPresented: Binding(get: { model.message != nil }, set: { if !$0 { model.message = nil } })) {
            Button("Open Settings") { if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) } }
            Button("OK", role: .cancel) {}
        } message: { Text(model.message ?? "") }
    }

    private var viewfinder: some View {
        ZStack {
            Color.black
            if let session = model.session {
                CameraPreview(session: session, zoom: model.zoom, onTap: { device, view in
                    model.focus(at: device); focusPoint = view; focusID += 1
                }, onHardwareShutter: { model.shoot() })
                .accessibilityLabel("Viewfinder")
            }
            if model.blink { Color.black }
            if let point = focusPoint {
                HStack(spacing: 10) {
                    RoundedRectangle(cornerRadius: 6).stroke(.yellow, lineWidth: 1.5).frame(width: 76, height: 76)
                    Slider(value: $model.bias, in: -2...2) { Text("Exposure") }
                        .tint(.yellow).frame(width: 110)
                }
                .position(x: min(max(point.x + 60, 100), 280), y: point.y)
                .task(id: "\(focusID)-\(model.bias)") {
                    if (try? await Task.sleep(for: .seconds(3))) != nil { focusPoint = nil }
                }
            }
            if model.isCapturing && model.mode == .night {
                Text("Hold still").font(.headline).padding(.horizontal, 16).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule()).frame(maxHeight: .infinity, alignment: .top).padding(.top, 20)
            }
            lensPicker.frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 14)
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .gesture(MagnifyGesture()
            .onChanged { value in
                let start = pinchStart ?? model.zoom
                pinchStart = start
                model.zoom = min(max(start * value.magnification, 1), 4)
            }
            .onEnded { _ in pinchStart = nil })
    }

    @ViewBuilder private var lensPicker: some View {
        if let lens = model.lens, !lens.isFront {
            HStack(spacing: 8) {
                ForEach(model.backLenses) { item in
                    let selected = item == lens
                    Button { withAnimation(.snappy) { model.select(item) } } label: {
                        Text(selected ? String(format: "%.1f×", item.factor * model.zoom) : item.label)
                            .font(.system(size: selected ? 14 : 12, weight: .semibold)).monospacedDigit()
                            .foregroundStyle(selected ? .yellow : .white)
                            .frame(width: 44, height: 44)
                            .background(.black.opacity(0.45), in: Circle())
                    }
                    .accessibilityLabel("\(item.label) times lens")
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
        }
    }

    private var modePicker: some View {
        HStack(spacing: 28) {
            ForEach(CameraModel.Mode.allCases, id: \.self) { mode in
                Button(mode.rawValue) { withAnimation(.snappy) { model.mode = mode } }
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(model.mode == mode ? .yellow : .white.opacity(0.75))
                    .frame(minHeight: 44)
                    .accessibilityAddTraits(model.mode == mode ? .isSelected : [])
            }
        }
    }

    private var controls: some View {
        HStack {
            Button { showPhoto = model.lastPhoto != nil } label: {
                ZStack {
                    RoundedRectangle(cornerRadius: 10).fill(.white.opacity(0.12))
                    if let photo = model.lastPhoto {
                        Image(uiImage: photo).resizable().scaledToFill().frame(width: 54, height: 54).clipShape(RoundedRectangle(cornerRadius: 10))
                    }
                    if model.processing > 0 { ProgressView().tint(.white) }
                }
                .frame(width: 54, height: 54)
            }
            .accessibilityLabel(model.processing > 0 ? "Last photo, still processing" : "Last photo")
            Spacer()
            Button { model.shoot() } label: { Circle().fill(.white).frame(width: 64, height: 64) }
                .buttonStyle(ShutterStyle(busy: model.isCapturing))
                .disabled(!model.canShoot)
                .accessibilityLabel("Take photo")
            Spacer()
            Button { model.flip() } label: {
                Image(systemName: "arrow.triangle.2.circlepath").font(.system(size: 20, weight: .medium)).foregroundStyle(.white)
                    .frame(width: 54, height: 54).background(.white.opacity(0.12), in: Circle())
            }
            .accessibilityLabel("Switch camera")
        }
        .padding(.horizontal, 32)
    }
}

private struct ShutterStyle: ButtonStyle {
    let busy: Bool
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed || busy ? 0.86 : 1)
            .padding(7)
            .overlay(Circle().stroke(.white, lineWidth: 4))
            .animation(.snappy(duration: 0.15), value: configuration.isPressed)
            .animation(.snappy(duration: 0.15), value: busy)
    }
}

private struct PhotoViewer: View {
    let image: UIImage?
    @Environment(\.dismiss) private var dismiss
    @State private var closeUp = false
    @State private var lens: LensPhoto?

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Color.black.ignoresSafeArea()
            if let image {
                ScrollView(closeUp ? [.horizontal, .vertical] : []) {
                    Image(uiImage: image).resizable().scaledToFit()
                        .containerRelativeFrame([.horizontal, .vertical]) { length, _ in closeUp ? length * 3 : length }
                }
                .defaultScrollAnchor(.center)
                .onTapGesture(count: 2) { closeUp.toggle() }
                .accessibilityLabel("Last photo")
            }
            HStack(spacing: 12) {
                Button { lens = image.map { LensPhoto(image: $0) } } label: { icon("text.viewfinder") }.accessibilityLabel("Identify with Lens")
                Button { dismiss() } label: { icon("xmark") }.accessibilityLabel("Close")
            }
            .padding()
        }
        .sheet(item: $lens) { LensView(photo: $0) }
    }

    private func icon(_ name: String) -> some View {
        Image(systemName: name).font(.headline).foregroundStyle(.white).frame(width: 44, height: 44).background(.ultraThinMaterial, in: Circle())
    }
}
