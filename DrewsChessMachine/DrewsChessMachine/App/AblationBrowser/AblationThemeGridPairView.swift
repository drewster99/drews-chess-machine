import SwiftUI

/// The losses grid beside the gains grid, with the column groups above and
/// what the pointer is over below.
struct AblationThemeGridPairView: View {
    let model: AblationBrowserModel
    let grid: AblationThemeTables.Grid?
    @State private var hovered: (row: Int, column: Int)?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(Self.describe(grid, hovered)).font(AblationBrowserStyle.numbers)
            HStack(alignment: .top, spacing: 24) {
                AblationThemeGridCanvasView(model: model, grid: grid, showsGains: false, hovered: $hovered)
                AblationThemeGridCanvasView(model: model, grid: grid, showsGains: true, hovered: $hovered)
            }
        }
    }

    /// The hovered cell's unit, theme and counts.
    static func describe(_ grid: AblationThemeTables.Grid?, _ hovered: (row: Int, column: Int)?) -> String {
        guard let grid, let hovered, grid.passes.indices.contains(hovered.row), grid.themes.indices.contains(hovered.column) else {
            return "Hover a cell: unit × theme. Click to pin it."
        }
        let unit = grid.passes[hovered.row].unit, theme = grid.themes[hovered.column].label
        guard let cell = grid.cells[hovered.row][hovered.column] else { return "\(unit) × \(theme): no puzzles" }
        return "\(unit) × \(theme): lost \(cell.lost), gained \(cell.gained) of \(cell.puzzles)"
            + (cell.q.map { ", q " + AblationBrowserFormat.p($0) } ?? " (small)")
    }
}
