import SwiftUI

/// A pass's overall row: solves, McNemar, NLL and pElo with intervals, the
/// value change, and its specialists.
struct AblationOverallStatsView: View {
    let pass: AblationRun.Pass?

    var body: some View {
        let rows: [AblationStatRow] = pass.map { p in [
            AblationStatRow(label: "Solved", value: "\(p.solved) of \(p.puzzles) (intact \(p.intactSolved), \(AblationBrowserFormat.signed(p.deltaSolved)))"),
            AblationStatRow(label: "Lost / gained", value: "\(p.lost) / \(p.gained), McNemar p \(AblationBrowserFormat.p(p.mcnemarP))"),
            AblationStatRow(label: "Δ pElo", value: "\(AblationBrowserFormat.pelo(p.deltaPElo)) (95%: \(AblationBrowserFormat.interval(p.deltaPEloInterval)))"),
            AblationStatRow(label: "Δ mean NLL", value: String(format: "%+.4f", p.meanDeltaNLL) + " (95%: \(AblationBrowserFormat.interval(p.meanDeltaNLLInterval, digits: 4)))"),
            AblationStatRow(label: "Δ value", value: String(format: "%+.4f mean, %.4f mean |Δ|, Wilcoxon p ", p.value.meanDelta, p.value.meanAbsoluteDelta) + AblationBrowserFormat.p(p.value.wilcoxonP)),
            AblationStatRow(label: "Specialist", value: p.specialists.isEmpty ? "none" : p.specialists.map { "\(AblationBrowserModel.categoryLabel($0.category)) \(AblationBrowserFormat.points($0.contrast)) pts" }.joined(separator: ", ")),
        ] } ?? []
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 4) {
            ForEach(rows, id: \.label) { row in
                GridRow {
                    Text(row.label).foregroundStyle(.secondary)
                    Text(row.value).font(AblationBrowserStyle.numbers).textSelection(.enabled)
                }
            }
        }
    }
}

/// One labelled line of the overall statistics.
struct AblationStatRow {
    let label: String
    let value: String
}
