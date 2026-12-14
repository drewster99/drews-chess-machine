import SwiftUI

/// The middle column: the site map, the theme grids, the theme-first
/// lookup, the filter's table and puzzles, Compare, and a lineage's
/// checkpoint history.
struct AblationCenterView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        TabView(selection: $model.centerTab) {
            AblationSiteMapView(model: model, run: run)
                .tabItem { Text(AblationBrowserModel.CenterTab.map.rawValue) }
                .tag(AblationBrowserModel.CenterTab.map)
            AblationThemeGridView(model: model, run: run)
                .tabItem { Text(AblationBrowserModel.CenterTab.themeGrids.rawValue) }
                .tag(AblationBrowserModel.CenterTab.themeGrids)
            AblationThemeLookupView(model: model, run: run)
                .tabItem { Text(AblationBrowserModel.CenterTab.themeLookup.rawValue) }
                .tag(AblationBrowserModel.CenterTab.themeLookup)
            AblationFilterTabView(model: model, run: run)
                .tabItem { Text(AblationBrowserModel.CenterTab.filter.rawValue) }
                .tag(AblationBrowserModel.CenterTab.filter)
            AblationCompareView(model: model, compare: model.compare, run: run)
                .tabItem { Text(AblationBrowserModel.CenterTab.compare.rawValue) }
                .tag(AblationBrowserModel.CenterTab.compare)
            AblationCheckpointsView(model: model.checkpoints)
                .tabItem { Text(AblationBrowserModel.CenterTab.checkpoints.rawValue) }
                .tag(AblationBrowserModel.CenterTab.checkpoints)
        }
    }
}
