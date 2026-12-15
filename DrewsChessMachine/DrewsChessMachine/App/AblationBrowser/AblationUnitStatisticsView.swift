import SwiftUI

/// The selected unit's R7 statistics beside its ablation result: activation
/// moments over the run's reference sample (a constant-offset channel shows
/// a high |mean| / std), how much its mean varies across squares, and the
/// weights that make and read it. Selecting a pass loads its site's files.
struct AblationUnitStatisticsView: View {
    let statistics: AblationUnitStatisticsModel
    let pass: AblationRun.Pass?

    var body: some View {
        let rows = Self.rows(statistics)
        VStack(alignment: .leading, spacing: 4) {
            Text("Activation statistics").font(AblationBrowserStyle.sectionTitle)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                ForEach(rows, id: \.label) { row in
                    GridRow {
                        Text(row.label).foregroundStyle(.secondary)
                        Text(row.value).font(AblationBrowserStyle.numbers).textSelection(.enabled)
                    }
                }
            }
        }
        .task(id: pass?.id) { statistics.select(site: pass?.site, index: pass?.index) }
    }

    static func rows(_ model: AblationUnitStatisticsModel) -> [AblationStatRow] {
        switch model.statistics {
        case .loading: return [AblationStatRow(label: "Reading", value: "…")]
        case .absent(let text), .failed(let text): return [AblationStatRow(label: "None", value: text)]
        case .loaded(let file):
            guard let unit = model.unitIndex, file.summaries.indices.contains(unit) else {
                return [AblationStatRow(label: "None", value: "a whole-site unit has no statistics row")]
            }
            return rows(file, unit: unit)
        }
    }

    static func rows(_ file: AblationSiteStatistics, unit: Int) -> [AblationStatRow] {
        let s = file.summaries[unit]
        let w = file.weights.units.indices.contains(unit) ? file.weights.units[unit] : nil
        func number(_ value: Double?) -> String { value.map { String(format: "%+.4f", $0) } ?? "—" }
        let offset = s.standardDeviation > 0 ? String(format: "%.2f", abs(s.mean) / s.standardDeviation) : "∞ (constant)"
        return [
            AblationStatRow(label: "Mean / std", value: "\(number(s.mean)) / \(number(s.standardDeviation))  (|mean| / std \(offset))"),
            AblationStatRow(label: "Mean |x|, > 0", value: "\(number(s.meanAbs)), \(String(format: "%.1f%%", s.fractionPositive * 100))"),
            AblationStatRow(label: "Min / max", value: "\(number(s.minimum)) / \(number(s.maximum))"),
            AblationStatRow(label: "Spatial std", value: file.squares > 1 ? number(s.spatialStandardDeviation) : "— (no squares)"),
            AblationStatRow(label: "Weights in / out", value: "\(number(w?.incomingL2)) / \(number(w?.outgoingL2))"),
            AblationStatRow(label: "Norm γ / β, β/|γ|", value: "\(number(w?.normGamma)) / \(number(w?.normBeta)), \(number(w?.betaOverAbsGamma))"),
            AblationStatRow(label: "Sample", value: "\(file.sample.positions) positions of \(file.sample.corpusID); readback "
                + "\(file.readback.solveDifferences) of \(file.readback.puzzles) puzzles off production"
                + (file.weights.note.map { "; weights: \($0)" } ?? "")),
        ]
    }
}
