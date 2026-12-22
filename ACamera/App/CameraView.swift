import SwiftUI

struct CameraView: View {
    @Bindable var model: CameraModel
    @State private var web: WebPage?
    @State private var dragStart: (vertical: Bool, bias: Float)?
    @State private var pinchStart: Double?
    @State private var lastPinch = Date.distantPast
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
        .sensoryFeedback(.selection, trigger: model.mode)
        .fullScreenCover(isPresented: $showPhoto) { PhotoViewer(image: model.lastPhoto) }
        .sheet(item: $web) { WebView(page: $0).ignoresSafeArea() }
        .onChange(of: web != nil || showPhoto || model.still != nil) { _, covered in model.pauseScanning(covered) }
        .alert("Camera", isPresented: Binding(get: { model.message != nil }, set: { if !$0 { model.message = nil } })) {
            Button("Open Settings") { if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) } }
            Button("OK", role: .cancel) {}
        } message: { Text(model.message ?? "") }
    }

    private var viewfinder: some View {
        ZStack {
            Color.black
            if let session = model.session {
                CameraPreview(session: session, zoom: model.zoom,
                              onTap: { model.focus(at: $0, mark: $1, lock: false) },
                              onHold: { model.focus(at: $0, mark: $1, lock: true); UIImpactFeedbackGenerator(style: .medium).impactOccurred() },
                              onHardwareShutter: { model.shoot() })
                .accessibilityLabel("Viewfinder")
            }
            if model.blink { Color.black }
            if model.mode == .lens { LensMarks(results: model.lensResults) }
            if let mark = model.focusMark {
                GeometryReader { area in FocusReticle(mark: mark, bias: model.bias, area: area.size) { model.adjustExposure($0) }.id(mark.id) }
                if mark.locked {
                    Text("AE/AF LOCK").font(.caption.weight(.semibold)).foregroundStyle(.black).padding(.horizontal, 8).padding(.vertical, 4)
                        .background(.yellow, in: RoundedRectangle(cornerRadius: 5)).frame(maxHeight: .infinity, alignment: .top).padding(.top, 14)
                }
            }
            if model.isCapturing && model.mode == .night {
                Text("Hold still").font(.headline).padding(.horizontal, 16).padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule()).frame(maxHeight: .infinity, alignment: .top).padding(.top, 20)
            }
            VStack(spacing: 10) {
                if model.mode == .lens {
                    if model.lensResults.isEmpty { LensNote("Point at text, a product or a code") }
                    else { LensChips(results: model.lensResults) { web = $0 } }
                }
                lensPicker
            }
            .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 14)
            if let still = model.still { LensStill(photo: still, open: { web = $0 }, close: { withAnimation(.snappy) { model.still = nil } }).id(still.id) }
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .gesture(MagnifyGesture()
            .onChanged { value in
                let start = pinchStart ?? model.zoom
                pinchStart = start
                model.zoom = min(max(start * value.magnification, 1), 4)
            }
            .onEnded { _ in pinchStart = nil; lastPinch = .now }, including: model.still == nil ? .all : .subviews)
        .simultaneousGesture(DragGesture(minimumDistance: 14)
            .onChanged { swipe in
                let move = swipe.translation
                let start = dragStart ?? (vertical: abs(move.height) > abs(move.width), bias: model.bias)
                dragStart = start
                // like Apple's Camera: after tapping, slide up or down anywhere to make it brighter or darker
                if start.vertical, model.focusMark != nil, pinchStart == nil { model.adjustExposure(start.bias - Float(move.height) / 110) }
            }
            .onEnded { swipe in
                if dragStart?.vertical == false { changeMode(swipe.translation) }
                dragStart = nil
            }, including: model.still == nil ? .all : .subviews)
    }

    /// Swiping sideways over the viewfinder changes the mode, unless the fingers were pinching.
    private func changeMode(_ swipe: CGSize) {
        guard pinchStart == nil, lastPinch.timeIntervalSinceNow < -0.4, !model.isCapturing,
              abs(swipe.width) > 60, abs(swipe.width) > 2 * abs(swipe.height) else { return }
        let modes = CameraModel.Mode.allCases
        guard let now = modes.firstIndex(of: model.mode) else { return }
        let next = now + (swipe.width < 0 ? 1 : -1)
        if modes.indices.contains(next) { withAnimation(.snappy) { model.mode = modes[next] } }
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
        .disabled(model.isCapturing)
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

/// The yellow box and the sun beside it.
private struct FocusReticle: View {
    let mark: CameraModel.FocusMark
    let bias: Float
    let area: CGSize
    let adjust: (Float) -> Void
    @State private var landed = false
    @State private var dimmed = false

    var body: some View {
        let x = min(max(mark.point.x, 44), max(area.width - 44, 44)), y = min(max(mark.point.y, 70), max(area.height - 70, 70))
        let rise = CGFloat(bias) / 2 * 42
        ZStack {
            RoundedRectangle(cornerRadius: 4).stroke(.yellow, lineWidth: 1.5).frame(width: 76, height: 76).scaleEffect(landed ? 1 : 1.5)
            VStack(spacing: 4) {
                Rectangle().frame(width: 1, height: 42 - rise)
                Image(systemName: "sun.max.fill").font(.system(size: 20))
                Rectangle().frame(width: 1, height: 42 + rise)
            }
            .foregroundStyle(.yellow)
            .offset(x: x > area.width - 84 ? -56 : 56)
        }
        .shadow(color: .black.opacity(0.35), radius: 1)
        .opacity(dimmed ? 0.5 : 1)
        .position(x: x, y: y)
        .allowsHitTesting(false)
        .onAppear { withAnimation(.snappy(duration: 0.25)) { landed = true } }
        .task(id: bias) {
            dimmed = false
            if (try? await Task.sleep(for: .seconds(3))) != nil { withAnimation { dimmed = true } }
        }
        .accessibilityElement()
        .accessibilityLabel("Exposure")
        .accessibilityValue(String(format: "%+.1f", bias))
        .accessibilityAdjustableAction { adjust(bias + ($0 == .increment ? 0.3 : -0.3)) }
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
