import SwiftUI

/// One theme grid: a cell per unit (row) and theme (column), its color the
/// share of the theme's puzzles the unit's removal loses (or gains); the
/// column groups are labelled above. Hover reports the cell, a click pins
/// its popover.
struct AblationThemeGridCanvasView: View {
    let model: AblationBrowserModel
    let grid: AblationThemeTables.Grid?
    let showsGains: Bool
    @Binding var hovered: (row: Int, column: Int)?

    static let cellWidth: CGFloat = 8
    static let cellHeight: CGFloat = 5
    static let headerHeight: CGFloat = 16

    var body: some View {
        let rows = grid?.passes.count ?? 0, columns = grid?.themes.count ?? 0
        VStack(alignment: .leading, spacing: 2) {
            Text(showsGains ? "Gains (gained / theme size)" : "Losses (lost / theme size)").font(AblationBrowserStyle.caption)
            AblationThemeGridGroupsView(grid: grid)
            Canvas { context, _ in
                guard let grid else { return }
                AblationThemeGridCanvasView.draw(grid, showsGains: showsGains, in: &context)
            }
            .frame(width: CGFloat(columns) * Self.cellWidth, height: CGFloat(rows) * Self.cellHeight)
            .onContinuousHover { phase in hover(phase) }
            .onTapGesture { location in click(location) }
        }
    }

    static func draw(_ grid: AblationThemeTables.Grid, showsGains: Bool, in context: inout GraphicsContext) {
        for row in grid.passes.indices {
            for column in grid.themes.indices {
                let share = showsGains ? grid.gainedShare(row: row, column: column) : grid.lostShare(row: row, column: column)
                let rect = CGRect(x: CGFloat(column) * cellWidth, y: CGFloat(row) * cellHeight, width: cellWidth, height: cellHeight)
                context.fill(Path(rect), with: .color(AblationBrowserStyle.color(forShare: share, gains: showsGains)))
            }
        }
    }

    private func cell(at location: CGPoint) -> (row: Int, column: Int)? {
        guard let grid else { return nil }
        let row = Int(location.y / Self.cellHeight), column = Int(location.x / Self.cellWidth)
        guard grid.passes.indices.contains(row), grid.themes.indices.contains(column) else { return nil }
        return (row, column)
    }

    private func hover(_ phase: HoverPhase) {
        switch phase {
        case .active(let location):
            let next = cell(at: location)
            if let next, let grid, hovered?.column != next.column { model.hoverBegan(theme: grid.themes[next.column]) }
            hovered = next
        case .ended:
            hovered = nil
            model.hoverEnded()
        }
    }

    private func click(_ location: CGPoint) {
        guard let grid, let at = cell(at: location) else { return }
        model.gridCellClicked(passID: grid.passes[at.row].id, theme: grid.themes[at.column])
    }
}
