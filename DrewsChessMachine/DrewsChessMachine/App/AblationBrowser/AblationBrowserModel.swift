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
    /// The method the map shows. Switching it moves the selection to the
    /// same unit's pass of the new method (none when that unit has no such
    /// pass), so the detail, the exemplars and the board always show the
    /// method the map does.
    var method = "zero" {
        didSet {
            guard method != oldValue, let passID = selectedPassID else { return }
            selectedPassID = Self.passID(matching: passID, method: method, in: run)
        }
    }
    /// The selected pass's `AblationRun.Pass.id`.
    var selectedPassID: String? {
        didSet {
            guard selectedPassID != oldValue else { return }
            exemplars = nil
            selectedExemplar = nil
            if let selectedPassID { loadExemplars(passID: selectedPassID) }
        }
    }
    /// The selected pass's exemplars (`exemplars/<unit>.<method>.json`); nil
    /// while loading or when the run recorded none.
    private(set) var exemplars: AblationExemplar.Lists?
    var selectedExemplar: AblationExemplar?
    /// The run's site glossary, read from its model file after the run
    /// loads; nil while reading.
    private(set) var glossary: AblationRunGlossary?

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
                    self.loadGlossary()
                case .failure(let error):
                    self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    private static let loadQueue = DispatchQueue(label: "AblationBrowserModel.load", qos: .userInitiated)

    /// Reads the glossary on the load queue (it hashes the model file).
    private func loadGlossary() {
        let folder = self.folder
        Self.loadQueue.async { [weak self] in
            let glossary = AblationRunGlossary.load(folder: folder)
            Task { @MainActor in
                self?.glossary = glossary
            }
        }
    }

    /// Reads one pass's exemplars on the load queue; a run made before
    /// exemplars were recorded has none (the list stays empty).
    private func loadExemplars(passID: String) {
        let url = folder.appendingPathComponent("exemplars").appendingPathComponent("\(passID).json")
        Self.loadQueue.async { [weak self] in
            let lists: AblationExemplar.Lists?
            if FileManager.default.fileExists(atPath: url.path) {
                do {
                    lists = try JSONDecoder().decode(AblationExemplar.Lists.self, from: Data(contentsOf: url))
                } catch {
                    SessionLogger.shared.log("[ABLATION] browser: \(url.path) unreadable: \(error.localizedDescription)")
                    lists = nil
                }
            } else {
                lists = nil
            }
            Task { @MainActor in
                guard let self, self.selectedPassID == passID else { return }
                self.exemplars = lists
            }
        }
    }

    var run: AblationRun? {
        if case .loaded(let run) = state { return run }
        return nil
    }

    var selectedPass: AblationRun.Pass? {
        guard let run, let id = selectedPassID else { return nil }
        return run.passes.first { $0.id == id }
    }

    /// The pass of `method` for the unit of pass `passID` (`<unit>.<method>`),
    /// or nil when the run has none.
    static func passID(matching passID: String, method: String, in run: AblationRun?) -> String? {
        guard let run, let pass = run.passes.first(where: { $0.id == passID }) else { return nil }
        return run.passes.first { $0.unit == pass.unit && $0.method == method }?.id
    }

    /// The category label (`ProbeCategory.lichessThemeID`, else the raw key).
    static func categoryLabel(_ key: String) -> String {
        ProbeCategory(rawValue: key)?.lichessThemeID ?? key
    }
}
