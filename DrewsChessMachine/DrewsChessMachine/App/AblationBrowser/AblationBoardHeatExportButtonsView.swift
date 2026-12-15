import SwiftUI

/// The Board tab's PNG and CSV exports (S2), named by model, method and frame.
struct AblationBoardHeatExportButtonsView: View {
    let heat: AblationBoardHeat
    let modelID: String

    var body: some View {
        Button("Export PNG") {
            AblationExport.savePNG(AblationBoardHeatExportView(heat: heat).padding(),
                                   suggestedName: "\(modelID)-board-\(heat.method)-\(heat.fileNameFrame).png")
        }
        .disabled(heat.groups.isEmpty)
        Button("Export CSV") {
            AblationExport.saveCSV(heat.table, suggestedName: "\(modelID)-board-\(heat.method)-\(heat.fileNameFrame).csv")
        }
        .disabled(heat.groups.isEmpty)
    }
}
