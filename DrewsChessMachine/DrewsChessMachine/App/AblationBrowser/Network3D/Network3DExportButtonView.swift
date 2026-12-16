import SwiftUI

/// Exports the 3D view as PNG (S2): the frame on screen drawn offscreen at
/// the display's aspect, named by model and that frame's quantity (enabled
/// only while the frame on screen is the current one).
struct Network3DExportButtonView: View {
    let tab: Network3DTabModel
    let modelID: String

    /// The exported image's longer side in pixels (the display's aspect).
    static let exportLongSide = 2_400

    var body: some View {
        Button("Export PNG") {
            Task { @MainActor in
                do {
                    let export = try await tab.renderPNG(longSide: Self.exportLongSide)
                    AblationExport.save(export.data, suggestedName: "\(modelID)-3d-\(export.quantity.fileNameSlug).png", type: .png)
                } catch {
                    AblationExport.report(error)
                }
            }
        }
        .disabled(!tab.frameIsCurrent)
    }
}
