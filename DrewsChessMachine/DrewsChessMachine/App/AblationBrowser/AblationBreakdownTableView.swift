import SwiftUI

/// Every breakdown cell of a pass: kind, key, puzzles, lost / gained, change
/// in solve rate, q; flagged cells bold, small cells dimmed. Exports as CSV.
struct AblationBreakdownTableView: View {
    let cells: [AblationSummary.Cell]
    /// The export's file name, or nil when no pass is selected.
    let exportName: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Breakdown").font(AblationBrowserStyle.sectionTitle)
                Spacer()
                Button("Export CSV") { AblationExport.saveCSV(AblationThemeTables.breakdownTable(cells), suggestedName: exportName ?? "") }
                    .disabled(exportName == nil)
            }
            Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 2) {
                GridRow {
                    Text("Cell").gridColumnAlignment(.leading)
                    Text("Puzzles")
                    Text("Lost / gained")
                    Text("Δ pts")
                    Text("q")
                }
                .foregroundStyle(.secondary)
                ForEach(cells, id: \.identity) { AblationBreakdownRowView(cell: $0) }
            }
            .font(AblationBrowserStyle.numbers)
        }
    }
}

extension AblationSummary.Cell {
    /// Kind and key: unique within one pass's breakdown.
    var identity: String { "\(kind):\(key)" }
}
