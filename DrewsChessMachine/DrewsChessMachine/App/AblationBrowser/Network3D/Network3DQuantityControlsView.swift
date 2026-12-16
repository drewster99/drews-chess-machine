import SwiftUI

/// The 3D tab's quantity picker, camera reset and PNG export (S2).
struct Network3DQuantityControlsView: View {
    let tab: Network3DTabModel
    let modelID: String

    var body: some View {
        HStack(spacing: 12) {
            Network3DQuantityPickerView(tab: tab)
            Text(tab.computingLabel).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            Spacer()
            Button("Reset view") { tab.resetCamera() }.disabled(!tab.sceneIsReady)
            Network3DExportButtonView(tab: tab, modelID: modelID)
        }
    }
}
