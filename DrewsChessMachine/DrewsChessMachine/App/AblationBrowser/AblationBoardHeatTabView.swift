import SwiftUI

/// The Board tab (R6): every site's rank, file and square passes on 8×8
/// boards, in the frame chosen, with CSV and PNG export.
struct AblationBoardHeatTabView: View {
    let model: AblationBrowserModel
    @Bindable var boardHeat: AblationBoardHeatModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            AblationBoardHeatToolbarView(boardHeat: boardHeat, modelID: run.manifest.modelID)
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    ForEach(boardHeat.heat.groups, id: \.id) { group in
                        AblationBoardHeatSiteView(model: model, group: group, heat: boardHeat.heat)
                    }
                }
                .padding(.trailing, 8)
            }
        }
        .padding(8)
    }
}
