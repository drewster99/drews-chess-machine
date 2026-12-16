import SwiftUI

/// The raster row last clicked, and its puzzle card in the open run (found
/// by Lichess ID across sets, by set name only on the same set).
struct AblationCheckpointsPinnedView: View {
    let model: AblationCheckpointHistoryModel
    let browser: AblationBrowserModel

    var body: some View {
        HStack {
            Text(Self.caption(model.pinned?.id))
                .font(AblationBrowserStyle.caption)
            Button("Puzzle card") { open() }
                .disabled(model.pinned == nil)
            Text(browser.cardLinkProblem ?? "")
                .font(AblationBrowserStyle.caption)
                .foregroundStyle(AblationBrowserStyle.unavailable)
        }
    }

    private func open() {
        guard let pinned = model.pinned else { return }
        browser.openPuzzleCard(historyRowID: pinned.id, historyIndex: pinned.index,
                               historySetFingerprintSHA256: pinned.setFingerprintSHA256)
    }

    static func caption(_ id: String?) -> String {
        id.map { "Clicked: puzzle \($0)" } ?? "Click a row to pick its puzzle."
    }
}
