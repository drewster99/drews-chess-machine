import SwiftUI

/// What the 3D view's colours mean (granularity, scale, coverage), how to
/// navigate it, the last click, and every note (sites not drawn, statistics
/// not read).
struct Network3DCaptionView: View {
    let tab: Network3DTabModel

    private static let navigation = "Drag to orbit, scroll or pinch to zoom, click to select. The path runs left to right; "
        + "Engram branches sit beside the card they join."

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(tab.caption).fixedSize(horizontal: false, vertical: true)
            Text(tab.pickText).font(AblationBrowserStyle.numbers)
            Text(Self.navigation).foregroundStyle(.secondary)
            Network3DNotesView(notes: tab.notes)
        }
        .font(AblationBrowserStyle.caption)
        .textSelection(.enabled)
    }
}
