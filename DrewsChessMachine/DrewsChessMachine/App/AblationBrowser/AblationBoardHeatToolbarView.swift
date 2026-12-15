import SwiftUI

/// The Board tab's frame picker, color scale and exports.
struct AblationBoardHeatToolbarView: View {
    @Bindable var boardHeat: AblationBoardHeatModel
    let modelID: String

    var body: some View {
        HStack {
            Picker("Frame", selection: $boardHeat.frame) {
                ForEach(AblationBoardFrame.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented).fixedSize()
            Text(boardHeat.heat.caption)
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            Spacer()
            AblationBoardHeatExportButtonsView(heat: boardHeat.heat, modelID: modelID)
        }
    }
}
