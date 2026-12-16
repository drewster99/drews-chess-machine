import SwiftUI

/// The scene itself, with the tab's status over it until it is drawn.
struct Network3DStageView: View {
    let tab: Network3DTabModel

    /// The scene's smallest height.
    static let minimumHeight: CGFloat = 360

    var body: some View {
        let status: String? = tab.status
        ZStack {
            Network3DView(tab: tab, renderer: tab.renderer)
            Text(status ?? "")
                .foregroundStyle(.secondary)
                .opacity(status == nil ? 0 : 1)
        }
        .frame(minHeight: Self.minimumHeight)
    }
}
