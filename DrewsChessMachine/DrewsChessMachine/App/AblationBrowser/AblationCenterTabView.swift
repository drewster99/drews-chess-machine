import SwiftUI

/// One tab of the middle column, routed to the view of its group. Each
/// instance shows one fixed tab for its whole life (`AblationCenterView`
/// makes one per `CenterTab` case), so the switch never changes a view's
/// identity.
struct AblationCenterTabView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let tab: AblationBrowserModel.CenterTab

    var body: some View {
        switch tab {
        case .map, .themeGrids, .themeLookup, .filter:
            AblationCenterPuzzleTabView(model: model, run: run, tab: tab)
        case .compare, .checkpoints, .similarity, .board, .network3D:
            AblationCenterToolTabView(model: model, run: run, tab: tab)
        }
    }
}
