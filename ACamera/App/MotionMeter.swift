import CoreMotion

/// Recent hand shake as RMS rotation rate (rad/s), used to choose exposure times.
final class MotionMeter {
    private let manager = CMMotionManager()

    func start() {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 50
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        manager.startDeviceMotionUpdates(to: queue) { [weak self] motion, _ in
            guard let self, let r = motion?.rotationRate else { return }
            let square = Float(r.x * r.x + r.y * r.y + r.z * r.z)
            self.lock.withLock { self.meanSquare = self.meanSquare * 0.93 + square * 0.07 }
        }
    }

    func stop() { manager.stopDeviceMotionUpdates() }
    var shake: Float { lock.withLock { meanSquare.squareRoot() } }

    private let lock = NSLock()
    private var meanSquare: Float = 0.001
}
