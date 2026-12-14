import Foundation
import Observation

/// The Compare view's state (S1): what is compared, and the result. Records
/// are read and model files hashed on a GCD queue, never on the main actor.
@MainActor
@Observable
final class AblationCompareModel {
    enum Mode: String, CaseIterable, Identifiable {
        case twoUnits = "Two units"
        case twoMethods = "Zero vs mean"
        case twoCheckpoints = "Two checkpoints"

        var id: String { rawValue }
    }

    var mode: Mode = .twoUnits
    var unitA = ""
    var unitB = ""
    var method = "zero"
    /// The second run (two checkpoints): another run folder of the same set.
    var otherRun: URL?

    private(set) var result: AblationCompare.Result?
    /// What the comparison covers when it is not unit passes (two networks
    /// of different lineages: whole-network outcomes only).
    private(set) var scopeNote: String?
    private(set) var failure: String?
    private(set) var computing = false

    let runFolder: URL
    private static let queue = DispatchQueue(label: "AblationCompareModel", qos: .userInitiated)

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    /// What the form asks for; a result is published only while the form
    /// still asks for it.
    private struct FormKey: Equatable {
        let mode: Mode
        let unitA: String
        let unitB: String
        let method: String
        let otherRun: URL?
    }

    private var formKey: FormKey { FormKey(mode: mode, unitA: unitA, unitB: unitB, method: method, otherRun: otherRun) }

    /// Runs the comparison the fields describe against `run`.
    func compare(run: AblationRun) {
        let asked = formKey
        result = nil
        scopeNote = nil
        failure = nil
        let request = Request(mode: mode, unitA: unitA.trimmingCharacters(in: .whitespaces),
                              unitB: unitB.trimmingCharacters(in: .whitespaces), method: method, runFolder: runFolder,
                              otherRun: otherRun, puzzles: run.manifest.set.puzzles,
                              sites: Dictionary(run.passes.map { ($0.unit, $0.site) }) { first, _ in first },
                              passIDs: Set(run.passes.map(\.id)))
        computing = true
        Self.queue.async { [weak self] in
            let outcome = Result { try request.run() }
            Task { @MainActor in
                guard let self else { return }
                self.computing = false
                guard self.formKey == asked else {
                    self.failure = "The form changed while comparing: compare again."
                    return
                }
                switch outcome {
                case .success(let (result, note)):
                    self.result = result
                    self.scopeNote = note
                    self.failure = nil
                case .failure(let error):
                    self.result = nil
                    self.scopeNote = nil
                    self.failure = error.localizedDescription
                }
            }
        }
    }

    /// One comparison, as plain values for the queue.
    struct Request: Sendable {
        let mode: Mode
        let unitA: String
        let unitB: String
        let method: String
        let runFolder: URL
        let otherRun: URL?
        let puzzles: Int
        /// Each unit's site, from the run's passes.
        let sites: [String: String]
        let passIDs: Set<String>

        enum RequestError: Error, LocalizedError {
            case invalid(String)
            var errorDescription: String? {
                switch self {
                case .invalid(let reason): return reason
                }
            }
        }

        func run() throws -> (AblationCompare.Result, String?) {
            let thisLayout = try AblationRunFolder.readStoredRun(runFolder).intactLayout
            func side(_ folder: URL, unit: String, method: String, layout: AblationRunFolder.StoredRun.IntactLayout)
                throws -> AblationCompare.Side {
                guard let site = sites[unit] else { throw RequestError.invalid("the run has no unit \(unit)") }
                let intactFile = AblationRunFolder.intactRecordFile(layout: layout, site: site)
                return AblationCompare.Side(
                    label: "\(unit).\(method)",
                    intact: try AblationCompare.record(runFolder: folder, file: intactFile, puzzles: puzzles),
                    ablated: try AblationCompare.record(runFolder: folder, file: "\(unit).\(method).bin", puzzles: puzzles))
            }
            switch mode {
            case .twoUnits:
                for unit in [unitA, unitB] where !passIDs.contains("\(unit).\(method)") {
                    throw RequestError.invalid("the run has no \(method) pass of \(unit)")
                }
                return (try AblationCompare.compare(side(runFolder, unit: unitA, method: method, layout: thisLayout),
                                                    side(runFolder, unit: unitB, method: method, layout: thisLayout)), nil)
            case .twoMethods:
                for method in ["zero", "mean"] where !passIDs.contains("\(unitA).\(method)") {
                    throw RequestError.invalid("the run has no \(method) pass of \(unitA)")
                }
                return (try AblationCompare.compare(side(runFolder, unit: unitA, method: "zero", layout: thisLayout),
                                                    side(runFolder, unit: unitA, method: "mean", layout: thisLayout)), nil)
            case .twoCheckpoints:
                guard let otherRun else { throw RequestError.invalid("choose the other checkpoint's run folder") }
                let otherLayout = try AblationRunFolder.readStoredRun(otherRun).intactLayout
                switch try AblationCompare.scope(runA: runFolder, runB: otherRun) {
                case .units:
                    guard passIDs.contains("\(unitA).\(method)") else {
                        throw RequestError.invalid("the run has no \(method) pass of \(unitA)")
                    }
                    let a = try side(runFolder, unit: unitA, method: method, layout: thisLayout)
                    let b = try side(otherRun, unit: unitA, method: method, layout: otherLayout)
                    return (try AblationCompare.compare(
                        AblationCompare.Side(label: "this run · \(a.label)", intact: a.intact, ablated: a.ablated),
                        AblationCompare.Side(label: "\(otherRun.lastPathComponent) · \(b.label)", intact: b.intact,
                                             ablated: b.ablated)), nil)
                case .wholeNetworkOnly(let reason):
                    // Each run's own intact record: one site both runs
                    // mapped (the unit's own first), or a single-intact run's
                    // one record.
                    let thisSites = try AblationRunFolder.readStoredRun(runFolder).siteNames
                    let otherSites = try AblationRunFolder.readStoredRun(otherRun).siteNames
                    let preferred = sites[unitA].map { [$0] } ?? []
                    guard let site = (preferred + thisSites).first(where: { thisSites.contains($0) && otherSites.contains($0) }) else {
                        throw RequestError.invalid("the two runs mapped no site in common")
                    }
                    let intactA = AblationRunFolder.intactRecordFile(layout: thisLayout, site: site)
                    let intactB = AblationRunFolder.intactRecordFile(layout: otherLayout, site: site)
                    return (try AblationCompare.compareIntact(
                        ("this run intact", try AblationCompare.record(runFolder: runFolder, file: intactA, puzzles: puzzles)),
                        ("\(otherRun.lastPathComponent) intact",
                         try AblationCompare.record(runFolder: otherRun, file: intactB, puzzles: puzzles))),
                            "Whole-network outcomes only (intact passes of \(site)): \(reason).")
                }
            }
        }
    }
}
