import SwiftUI

/// A card's exports (S2): every field as CSV (section, label, value) and the
/// card — boards, saliency maps, history strip and fields — as PNG.
struct AblationCardExportButtonsView: View {
    let content: AblationCardExportContent
    let fileStem: String

    var body: some View {
        HStack {
            Button("Export CSV") {
                AblationExport.saveCSV(content.table, suggestedName: "\(fileStem).csv")
            }
            Button("Export PNG") {
                AblationExport.savePNG(AblationCardExportView(content: content), suggestedName: "\(fileStem).png")
            }
        }
    }
}
