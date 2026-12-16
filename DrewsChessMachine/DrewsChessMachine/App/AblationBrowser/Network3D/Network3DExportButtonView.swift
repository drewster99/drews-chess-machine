import SwiftUI

/// Exports the 3D view as PNG (S2), drawn offscreen at a fixed size with the
/// current camera, quantity and slice, named by model and the drawn
/// frame's quantity (enabled only while that frame is the current one).
struct Network3DExportButtonView: View {
    let tab: Network3DTabModel
    let modelID: String

    /// The exported image's size in pixels.
    static let exportWidth = 2_400
    static let exportHeight = 1_500

    var body: some View {
        Button("Export PNG") {
            guard let quantity = tab.publishedQuantity else { return }
            let name = "\(modelID)-3d-\(quantity.fileNameSlug).png"
            Task { @MainActor in
                do {
                    let data = try await tab.renderPNG(width: Self.exportWidth, height: Self.exportHeight)
                    AblationExport.save(data, suggestedName: name, type: .png)
                } catch {
                    AblationExport.report(error)
                }
            }
        }
        .disabled(!tab.frameIsCurrent)
    }
}
