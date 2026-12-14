import Foundation

/// The pass and theme of the pinned theme-grid cell popover, and what its
/// buttons do.
@MainActor
struct AblationGridCellTarget {
    let pass: AblationRun.Pass
    let theme: AblationTheme
    let cell: AblationSummary.Cell?

    /// The cell `overlay` pins, or nil when no cell popover is open.
    init?(_ overlay: AblationOverlayState.Overlay?, run: AblationRun) {
        guard let overlay, overlay.kind == .cellPopover, let cell = AblationBrowserModel.gridCell(fromAnchor: overlay.anchor),
              let pass = run.passes.first(where: { $0.id == cell.passID }) else { return nil }
        self.pass = pass
        theme = cell.theme
        self.cell = run.cell(of: pass, theme: cell.theme)
    }

    var title: String { "\(pass.unit) × \(theme.label)" }

    var counts: String {
        guard let cell else { return "no puzzles" }
        return "lost \(cell.lost), gained \(cell.gained) of \(cell.puzzles)"
    }

    /// The filter keeping exactly the cell's puzzles: a rating band as the
    /// filter's range (ST6: the stored rating cell equals the band's
    /// filter), a category or tag as its one theme.
    var filter: AblationPuzzleFilter {
        if theme.kind == AblationSummary.Kind.rating, let band = AblationSummary.ratingBandBounds(theme.key) {
            return AblationPuzzleFilter(themes: [], match: .any, rating: .bounded(band))
        }
        return AblationPuzzleFilter(themes: [theme], match: .any, rating: .full)
    }

    /// Lists the cell's lost and gained puzzles in the Filter tab.
    func listPuzzles(_ model: AblationBrowserModel) {
        model.showPuzzles(passID: pass.id, title: title, filter: filter)
        model.centerTab = .filter
    }

    /// Adds the theme to the shared filter (a rating band sets its range).
    func addToFilter(_ model: AblationBrowserModel) {
        model.filter.toggle(theme)
    }
}
