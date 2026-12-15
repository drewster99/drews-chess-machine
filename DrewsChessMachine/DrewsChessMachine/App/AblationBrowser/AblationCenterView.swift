import SwiftUI

private typealias Tab = AblationBrowserModel.CenterTab

/// The middle column: the site map, the theme grids, the theme-first
/// lookup, the filter's table and puzzles, Compare, a lineage's
/// checkpoint history, a site's channel similarity, and R6's boards.
struct AblationCenterView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        TabView(selection: $model.centerTab) {
            AblationSiteMapView(model: model, run: run)
                .tabItem { Text(Tab.map.rawValue) }.tag(Tab.map)
            AblationThemeGridView(model: model, run: run)
                .tabItem { Text(Tab.themeGrids.rawValue) }.tag(Tab.themeGrids)
            AblationThemeLookupView(model: model, run: run)
                .tabItem { Text(Tab.themeLookup.rawValue) }.tag(Tab.themeLookup)
            AblationFilterTabView(model: model, run: run)
                .tabItem { Text(Tab.filter.rawValue) }.tag(Tab.filter)
            AblationCompareView(model: model, compare: model.compare, run: run)
                .tabItem { Text(Tab.compare.rawValue) }.tag(Tab.compare)
            AblationCheckpointsView(model: model.checkpoints)
                .tabItem { Text(Tab.checkpoints.rawValue) }.tag(Tab.checkpoints)
            AblationChannelClusterView(similarity: model.similarity, site: model.selectedPass?.site, method: model.method)
                .tabItem { Text(Tab.similarity.rawValue) }.tag(Tab.similarity)
            AblationBoardHeatTabView(model: model, boardHeat: model.boardHeat, run: run)
                .tabItem { Text(Tab.board.rawValue) }.tag(Tab.board)
        }
    }
}
