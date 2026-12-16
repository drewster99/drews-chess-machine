import SwiftUI

/// The middle column's tool tabs (compare, checkpoints, similarity, board,
/// 3D): split from `AblationCenterTabView` so no switch is slow to
/// type-check. Each instance shows one fixed tab for its whole life.
struct AblationCenterToolTabView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let tab: AblationBrowserModel.CenterTab

    var body: some View {
        switch tab {
        case .compare: AblationCompareView(model: model, compare: model.compare, run: run)
        case .checkpoints: AblationCheckpointsView(browser: model)
        case .similarity: AblationCenterSimilarityTabView(model: model)
        case .board: AblationBoardHeatTabView(model: model, boardHeat: model.boardHeat, run: run)
        case .network3D: Network3DTabView(browser: model, modelID: run.manifest.modelID)
        // `AblationCenterTabView` routes only the five tabs above here.
        case .map, .themeGrids, .themeLookup, .filter: EmptyView()
        }
    }
}
