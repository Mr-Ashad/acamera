import SwiftUI

@main
struct ACameraApp: App {
    @State private var model = CameraModel()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            CameraView(model: model)
                .preferredColorScheme(.dark)
                .statusBarHidden()
                .task { await model.start() }
                .onChange(of: phase) { _, new in model.sceneChanged(active: new == .active, background: new == .background) }
        }
    }
}
