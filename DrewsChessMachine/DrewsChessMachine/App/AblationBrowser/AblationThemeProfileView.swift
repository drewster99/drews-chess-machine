import SwiftUI

/// R1: the selected pass's profile over every theme with at least
/// `minimumCellPuzzles` puzzles — lost to the left, gained to the right, the
/// net, the cell's q and the contrast with its q; specialists marked.
/// Sortable; hovering a theme previews it on the map; exports as CSV.
struct AblationThemeProfileView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let pass: AblationRun.Pass?
    let breakdown: AblationRun.PassBreakdown?
    @State private var order: AblationThemeProfileOrder = .group

    var body: some View {
        let rows = order.sorted(AblationThemeTables.profile(cells: breakdown?.cells ?? [], contrasts: breakdown?.contrasts ?? []))
        let largest = max(rows.map { max($0.lost, $0.gained) }.max() ?? 1, 1)
        VStack(alignment: .leading, spacing: 4) {
            AblationThemeProfileHeaderView(order: $order, rows: rows, exportName: pass.map { "\($0.id)-themes.csv" })
            Text(breakdown != nil && breakdown?.contrasts == nil
                 ? "This run's summaries predate theme contrasts: rebuild them with --resume --ablation-summaries-only." : "")
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            ForEach(rows) { row in
                AblationThemeProfileRowView(row: row, largest: largest, model: model)
            }
        }
    }
}
