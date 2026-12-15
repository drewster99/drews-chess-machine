import Foundation
import Observation

/// The board view's state (R6): the frame chosen and the heat maps for the
/// run and method shown, rebuilt only when one of them changes (never in a
/// view body).
@MainActor
@Observable
final class AblationBoardHeatModel {
    var frame: AblationBoardFrame = .mover {
        didSet {
            guard frame != oldValue else { return }
            rebuild()
        }
    }
    private(set) var heat = AblationBoardHeat.notLoaded
    private var run: AblationRun?
    private var method = ""

    /// Shows `run`'s spatial passes of `method`.
    func use(run: AblationRun, method: String) {
        self.run = run
        self.method = method
        rebuild()
    }

    private func rebuild() {
        guard let run else { return }
        heat = AblationBoardHeat.make(run: run, method: method, frame: frame)
    }
}
