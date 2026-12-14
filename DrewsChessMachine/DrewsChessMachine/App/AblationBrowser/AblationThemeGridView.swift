import SwiftUI

/// R4: units of the chosen sites against themes (tags and rating bands, in
/// groups), as two grids side by side: losses (lost / theme size, cost
/// color) and gains (gained / theme size, gain color), for the map's
/// method. Hovering a column previews its theme on the map; clicking a cell
/// pins its popover, which lists that unit × theme's puzzles from the
/// run's index. Exports as PNG and CSV.
struct AblationThemeGridView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            AblationThemeGridToolbarView(model: model, run: run)
            ScrollView([.horizontal, .vertical]) {
                AblationThemeGridPairView(model: model, grid: model.themeGrid)
            }
            .onTapGesture { model.clickedOutsideOverlay() }
        }
        .overlay(alignment: .topTrailing) {
            AblationThemeCellPopoverView(model: model, run: run)
        }
        .onAppear { model.filter.loadIndexIfNeeded() }
    }
}
