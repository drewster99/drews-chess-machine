import SwiftUI

/// One tab of the middle column. Each instance shows one fixed tab for its
/// whole life (`AblationCenterView` makes one per `CenterTab` case), so the
/// switch never changes a view's identity.
struct AblationCenterTabView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let tab: AblationBrowserModel.CenterTab

    var body: some View {
        switch tab {
        case .map, .themeGrids, .themeLookup, .filter:
            AblationCenterPuzzleTabView(model: model, run: run, tab: tab)
        case .compare: AblationCompareView(model: model, compare: model.compare, run: run)
        case .checkpoints: AblationCheckpointsView(browser: model)
        case .similarity:
            AblationChannelClusterView(similarity: model.similarity, site: model.selectedPass?.site, method: model.method)
        case .board: AblationBoardHeatTabView(model: model, boardHeat: model.boardHeat, run: run)
        case .network3D: Network3DTabView(tab: model.network3D, browser: model, modelID: run.manifest.modelID)
        }
    }
}
