import Foundation
import Observation

/// The selected pass's propagation (R8) and "what feeds this unit", read
/// from the run's propagation product (`AblationRunFolder.propagationFiles`,
/// the one reader). Every file is read once, off the main actor; the heat
/// rows and the feeder list are prepared here when the selection changes, so
/// the views only draw them.
@MainActor
@Observable
final class AblationPropagationModel {
    /// One downstream site's row of the heat map.
    struct HeatRow: Identifiable {
        let site: String
        /// Per unit: |Δ| / σ, or the absolute |Δ| of a constant unit.
        let magnitudes: [Double]
        let constant: [Bool]
        let label: String
        var id: String { site }
    }

    /// A unit whose removal changes the selected downstream unit.
    struct Feeder: Identifiable {
        let unit: String
        let value: String
        var id: String { unit }
    }

    enum State {
        case loading
        case loaded([String: AblationPropagation.File])
        case absent(String)
        case failed(String)
    }

    private(set) var state: State = .absent("Select a unit")
    private(set) var rows: [HeatRow] = []
    private(set) var caption = "Select a unit"
    /// The downstream unit the feeder list is for (`site`, unit index).
    private(set) var selectedTarget: (site: String, unit: Int)?
    private(set) var feeders: [Feeder] = []
    private(set) var feedersCaption = AblationPropagationModel.feedersPrompt
    nonisolated static let feedersPrompt = "Click a cell to list the units whose removal changes it most."
    private var pass: AblationRun.Pass?
    private var requested = false
    let runFolder: URL

    /// Feeders listed per downstream unit.
    static let feederCount = 12

    init(runFolder: URL) {
        self.runFolder = runFolder
    }

    func select(pass: AblationRun.Pass?) {
        self.pass = pass
        if !requested, pass != nil {
            requested = true
            load()
        }
        present()
    }

    /// Lists the feeders of `site`'s unit `unit` (the method of the
    /// selected pass).
    func selectTarget(site: String, unit: Int) {
        selectedTarget = (site, unit)
        presentFeeders()
    }

    private func load() {
        state = .loading
        let folder = runFolder
        Self.queue.async { [weak self] in
            let loaded = Self.read(folder: folder)
            Task { @MainActor in
                guard let self else { return }
                self.state = loaded
                self.present()
            }
        }
    }

    private static let queue = DispatchQueue(label: "AblationPropagationModel.load", qos: .userInitiated)

    nonisolated private static func read(folder: URL) -> State {
        do {
            let run = try AblationRunFolder.readStoredRun(folder)
            let files = try AblationRunFolder.propagationFiles(runFolder: folder, run: run)
            return files.isEmpty ? .absent("No propagation for this run (--ablation-analysis … --ablation-product propagation)")
                : .loaded(files)
        } catch {
            return .failed(error.localizedDescription)
        }
    }

    private func present() {
        switch state {
        case .loading:
            rows = []
            caption = "Reading the propagation files…"
        case .absent(let text), .failed(let text):
            rows = []
            caption = text
        case .loaded(let files):
            guard let pass else {
                rows = []
                caption = "Select a unit"
                break
            }
            guard let file = files[pass.site],
                  let index = file.header.passes.firstIndex(where: { $0.unit == pass.unit && $0.method == pass.method }) else {
                rows = []
                caption = "No propagation recorded for \(pass.unit) · \(pass.method)"
                break
            }
            rows = Self.rows(file, pass: index)
            caption = Self.caption(file, rows: rows)
        }
        presentFeeders()
    }

    nonisolated static func rows(_ file: AblationPropagation.File, pass: Int) -> [HeatRow] {
        file.header.taps.indices.map { tap in
            let description = file.header.taps[tap]
            let changes = (0..<description.units).map { file.change(pass: pass, tap: tap, unit: $0) }
            // A change within the measurement floor is drawn as none.
            let resolved = (0..<description.units).map {
                AblationPropagation.resolved(meanAbsolute: file.meanAbsolute(pass: pass, tap: tap, unit: $0),
                                             floor: description.nullPassMeanAbsolute[$0])
            }
            let l2 = file.relativeL2(pass: pass, tap: tap).map { String(format: "‖Δ‖/‖x‖ %.3f", $0) } ?? "‖x‖ = 0"
            return HeatRow(site: description.site, magnitudes: zip(changes, resolved).map { $1 ? $0.magnitude : 0 },
                           constant: changes.map { if case .constant = $0 { return true } else { return false } },
                           label: "\(description.site)  \(l2)")
        }
    }

    nonisolated static func caption(_ file: AblationPropagation.File, rows: [HeatRow]) -> String {
        guard !rows.isEmpty else { return "Nothing is downstream of this site." }
        let floor = file.header.taps.map(\.nullPassMaxMeanAbsolute).max() ?? 0
        let agreement = file.header.agreement.map { "\($0.solveDifferences) of \($0.puzzles) puzzles" } ?? "not run"
        return "Mean |Δ| / σ per downstream unit over \(file.header.puzzles) puzzles (σ: the unit's reference σ from the "
            + "run's statistics; grey: a unit constant there, absolute |Δ|). Null-pass floor \(String(format: "%.3g", floor)); network vs production: "
            + "\(agreement)."
    }

    private func presentFeeders() {
        guard case .loaded(let files) = state, let target = selectedTarget, let method = pass?.method else {
            feeders = []
            // The caption describes the list shown: none now.
            feedersCaption = selectedTarget != nil && pass == nil
                ? "Select a unit to list the units whose removal by its method changes the clicked cell." : Self.feedersPrompt
            return
        }
        let found = Self.feeders(files, site: target.site, unit: target.unit, method: method)
        feeders = found.prefix(Self.feederCount).map { entry in
            Feeder(unit: entry.unit, value: entry.change.map { change in
                switch change {
                case .relative(let ratio): return String(format: "%.3f σ", ratio)
                case .constant(let absolute): return String(format: "%.3g (constant unit)", absolute)
                }
            } ?? "—")
        }
        let unitName = "\(target.site) unit \(target.unit)"
        let measured = Self.measuredPasses(files, site: target.site, unit: target.unit, method: method)
        feedersCaption = measured == 0 ? "No \(method) removal upstream of \(unitName) was measured."
            : found.isEmpty ? "No \(method) removal of the \(measured) measured changes \(unitName) above twice its floor."
            : "Units whose \(method) removal changes \(unitName) most (\(found.count) of \(measured) measured above twice its floor)."
    }

    /// How many passes of `method` measured `site`'s unit `unit`.
    nonisolated static func measuredPasses(_ files: [String: AblationPropagation.File], site: String, unit: Int,
                                           method: String) -> Int {
        files.values.reduce(0) { total, file in
            guard let tap = file.header.taps.first(where: { $0.site == site }), tap.units > unit else { return total }
            return total + file.header.passes.filter { $0.method == method }.count
        }
    }

    /// Every measured pass of `method` whose downstream sites include
    /// `site` and whose change at `unit` stands above the unit's floor, by
    /// that change, largest first.
    nonisolated static func feeders(_ files: [String: AblationPropagation.File], site: String, unit: Int, method: String)
        -> [(unit: String, change: AblationPropagation.UnitChange?)] {
        var out: [(unit: String, change: AblationPropagation.UnitChange?)] = []
        for file in files.values {
            guard let tap = file.header.taps.firstIndex(where: { $0.site == site }),
                  file.header.taps[tap].units > unit else { continue }
            let floor = file.header.taps[tap].nullPassMeanAbsolute[unit]
            for (index, pass) in file.header.passes.enumerated() where pass.method == method
                && AblationPropagation.resolved(meanAbsolute: file.meanAbsolute(pass: index, tap: tap, unit: unit), floor: floor) {
                out.append((pass.unit, file.change(pass: index, tap: tap, unit: unit)))
            }
        }
        return out.sorted { ($0.change?.magnitude ?? -1, $1.unit) > ($1.change?.magnitude ?? -1, $0.unit) }
    }
}
