import SwiftUI

/// The Ablation Browser's 3D tab (`NETWORK_INSIGHT_PLAN.md` R9): the network
/// as one cube per activation element, coloured and sized by one quantity,
/// with its controls above and what the colours mean below.
struct Network3DTabView: View {
    let browser: AblationBrowserModel
    let modelID: String

    private var tab: Network3DTabModel { browser.network3D }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Network3DQuantityControlsView(tab: tab, modelID: modelID)
            Network3DSliceControlsView(tab: tab)
            Network3DStageView(tab: tab)
            Network3DCaptionView(tab: tab)
        }
        .task { tab.activate(browser: browser) }
        .onDisappear { tab.deactivate() }
    }
}
