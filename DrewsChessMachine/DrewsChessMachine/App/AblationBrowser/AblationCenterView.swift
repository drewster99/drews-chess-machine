import SwiftUI

/// The middle column: the site map, the theme grids, the theme-first
/// lookup, the filter's table and puzzles, Compare, a lineage's
/// checkpoint history, a site's channel similarity, R6's boards and R9's 3D
/// view of the network. One tab per `CenterTab` case, each drawn by
/// `AblationCenterTabView` (one view per tab keeps this body cheap to
/// type-check).
struct AblationCenterView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        TabView(selection: $model.centerTab) {
            ForEach(AblationBrowserModel.CenterTab.allCases, id: \.id) { tab in
                AblationCenterTabView(model: model, run: run, tab: tab)
                    .tabItem { Text(tab.rawValue) }
                    .tag(tab)
            }
        }
    }
}
