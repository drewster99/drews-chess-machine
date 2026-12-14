import SwiftUI

/// One unit of the lookup: its contrast and q, its Δ solve rate on the
/// theme and its lost / gained puzzles; a click selects the unit.
struct AblationThemeLookupRowView: View {
    let row: AblationThemeTables.LookupRow
    let model: AblationBrowserModel

    var body: some View {
        Button {
            model.selectedPassID = row.passID
        } label: {
            HStack {
                Text((row.contrast.flagged ? "★ " : "") + row.unit).frame(maxWidth: .infinity, alignment: .leading)
                Text(AblationBrowserFormat.points(row.contrast.contrast) + " pts").frame(width: 80, alignment: .trailing)
                Text("q " + AblationBrowserFormat.p(row.contrast.q)).frame(width: 90, alignment: .trailing)
                Text(AblationBrowserFormat.points(row.deltaSolveRate)).frame(width: 60, alignment: .trailing)
                Text("\(row.lost) / \(row.gained)").frame(width: 80, alignment: .trailing)
            }
            .font(AblationBrowserStyle.numbers)
            .fontWeight(row.contrast.flagged ? .bold : .regular)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(row.passID == model.selectedPassID ? AblationBrowserStyle.neutral : .clear)
    }
}
