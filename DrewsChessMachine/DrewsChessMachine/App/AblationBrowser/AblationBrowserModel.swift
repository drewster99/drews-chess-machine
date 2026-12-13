import Foundation
import Observation

/// The Ablation Browser's state: the run being read, the method shown and
/// the selected pass. Loads the folder on a GCD queue (synchronous file work
/// never runs on the main actor or the cooperative pool).
@MainActor
@Observable
final class AblationBrowserModel {
    enum State {
        case loading
        case loaded(AblationRun)
        case failed(String)
    }

    private(set) var state: State = .loading
    var method = "zero"
    /// The selected pass's `AblationRun.Pass.id`.
    var selectedPassID: String?

    let folder: URL

    init(folder: URL) {
        self.folder = folder
    }

    func open() {
        let folder = self.folder
        Self.loadQueue.async { [weak self] in
            let result = Result { try AblationRun.load(folder: folder) }
            Task { @MainActor in
                guard let self else { return }
                switch result {
                case .success(let run):
                    self.state = .loaded(run)
                    if !run.manifest.methods.contains(self.method), let first = run.manifest.methods.first {
                        self.method = first
                    }
                case .failure(let error):
                    self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    private static let loadQueue = DispatchQueue(label: "AblationBrowserModel.load", qos: .userInitiated)

    var run: AblationRun? {
        if case .loaded(let run) = state { return run }
        return nil
    }

    var selectedPass: AblationRun.Pass? {
        guard let run, let id = selectedPassID else { return nil }
        return run.passes.first { $0.id == id }
    }

    /// The category label (`ProbeCategory.lichessThemeID`, else the raw key).
    static func categoryLabel(_ key: String) -> String {
        ProbeCategory(rawValue: key)?.lichessThemeID ?? key
    }
}
