import SwiftUI

/// The middle column's map and theme tabs (map, theme grids, theme lookup,
/// filter): split from `AblationCenterTabView` so neither switch is slow to
/// type-check. Each instance shows one fixed tab for its whole life.
struct AblationCenterPuzzleTabView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let tab: AblationBrowserModel.CenterTab

    var body: some View {
        switch tab {
        case .themeGrids: AblationThemeGridView(model: model, run: run)
        case .themeLookup: AblationThemeLookupView(model: model, run: run)
        case .filter: AblationFilterTabView(model: model, run: run)
        case .map: AblationSiteMapView(model: model, run: run)
        // `AblationCenterTabView` routes only the four tabs above here.
        case .compare, .checkpoints, .similarity, .board, .network3D: EmptyView()
        }
    }
}
