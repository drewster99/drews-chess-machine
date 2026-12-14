import SwiftUI

/// One unit under the filter; a click selects the unit and lists its
/// filtered puzzles. A group under `minimumCellPuzzles` shows counts only.
struct AblationFilterRowView: View {
    let unit: AblationFilterUnitResult
    let model: AblationBrowserModel

    var body: some View {
        Button {
            // The puzzles of the result this row shows, not of a filter edited since.
            guard let result = model.filter.result else { return }
            model.selectedPassID = unit.passID
            model.showPuzzles(passID: unit.passID, title: "\(unit.unit) · \(result.filter.description)", filter: result.filter)
        } label: {
            HStack {
                Text(unit.unit).frame(maxWidth: .infinity, alignment: .leading)
                Text(AblationBrowserFormat.signed(unit.deltaSolved)).frame(width: 64, alignment: .trailing)
                Text("\(unit.lost) / \(unit.gained)").frame(width: 96, alignment: .trailing)
                Text(unit.small ? "" : unit.statistics.map { AblationBrowserFormat.points($0.deltaSolveRate) } ?? "")
                    .frame(width: 52, alignment: .trailing)
                Text(unit.q.map(AblationBrowserFormat.p) ?? "").frame(width: 64, alignment: .trailing)
                Text(AblationFilterRowView.specificity(unit.specificity)).frame(width: 130, alignment: .trailing)
                Text(AblationBrowserFormat.points(unit.overallDeltaRate)).frame(width: 56, alignment: .trailing)
                    .foregroundStyle(.secondary)
            }
            .font(AblationBrowserStyle.numbers)
            .fontWeight(unit.flagged ? .bold : .regular)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(model.filter.computing)
        .background(unit.passID == model.selectedPassID ? AblationBrowserStyle.neutral : .clear)
    }

    static func specificity(_ specificity: AblationFilterUnitResult.Specificity) -> String {
        switch specificity {
        case .smallGroup: return "counts only"
        case .noComplement: return "n/a (no complement)"
        case .tested(let contrast, _, let q, let flagged):
            return (flagged ? "★ " : "") + AblationBrowserFormat.points(contrast) + " (" + AblationBrowserFormat.p(q) + ")"
        }
    }
}
