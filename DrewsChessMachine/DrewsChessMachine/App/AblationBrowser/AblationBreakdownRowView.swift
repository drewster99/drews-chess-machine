import SwiftUI

/// One breakdown cell's row.
struct AblationBreakdownRowView: View {
    let cell: AblationSummary.Cell

    var body: some View {
        GridRow {
            Text(AblationBrowserModel.groupLabel(kind: cell.kind, key: cell.key))
                .gridColumnAlignment(.leading)
            Text("\(cell.puzzles)")
            Text("\(cell.lost) / \(cell.gained)")
            // ST4: a small cell shows counts only.
            Text(cell.small ? "" : AblationBrowserFormat.points(cell.deltaSolveRate))
                .foregroundStyle(cell.deltaSolveRate < 0 ? AblationBrowserStyle.cost : (cell.deltaSolveRate > 0 ? AblationBrowserStyle.gain : .primary))
            Text(cell.q.map { AblationBrowserFormat.p($0) } ?? "small")
        }
        .fontWeight(cell.flagged ? .bold : .regular)
        .opacity(cell.small ? 0.5 : 1)
    }
}
