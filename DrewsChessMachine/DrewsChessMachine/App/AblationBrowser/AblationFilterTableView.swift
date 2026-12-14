import SwiftUI

/// R11's exact numbers: the units under the filter (Δ solved, lost /
/// gained, Δ rate, q, contrast and its q, overall Δ rate for context),
/// sortable, labelled exploratory (ST3), the first `shown` rows listed;
/// exports every unit as CSV. A row lists its filtered puzzles.
struct AblationFilterTableView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    @State private var order: AblationFilterOrder = .deltaSolved

    static let shown = 200

    var body: some View {
        let result = model.filter.result
        let rows = Array(order.sorted(result?.units ?? []).prefix(Self.shown))
        VStack(alignment: .leading, spacing: 6) {
            AblationFilterTableHeaderView(model: model, run: run, order: $order)
            Text(result.map { "\($0.filter.description) · \($0.puzzles) puzzles · \(AblationFilterResult.exploratoryLabel)"
                + ($0.puzzles < AblationSummary.minimumCellPuzzles ? " · under \(AblationSummary.minimumCellPuzzles) puzzles: counts only" : "") }
                 ?? "No result yet.")
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(rows) { AblationFilterRowView(unit: $0, model: model) }
                }
            }
        }
    }
}
