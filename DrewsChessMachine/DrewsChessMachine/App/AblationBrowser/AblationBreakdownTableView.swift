import SwiftUI

/// Every breakdown cell of a pass: kind, key, puzzles, lost / gained, change
/// in solve rate, q; flagged cells bold, small cells dimmed.
struct AblationBreakdownTableView: View {
    let cells: [AblationSummary.Cell]

    var body: some View {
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

extension AblationSummary.Cell {
    /// Kind and key: unique within one pass's breakdown.
    var identity: String { "\(kind):\(key)" }
}
