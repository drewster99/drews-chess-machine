import SwiftUI

/// The open A11 card over the browser, an overlay under R3's rules: a click on
/// the dimmed backdrop (outside the card), its Close button, Escape (the
/// browser's shortcut) or selecting a cell closes it, all through the
/// browser's one overlay state.
struct AblationCardPanelView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        let isOpen = model.cards.open != nil
        ZStack {
            Button { model.clickedOutsideOverlay() } label: {
                AblationBrowserStyle.cardBackdrop.contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Close the card")
            AblationCardSheetView(card: model.cards.open, model: model, run: run)
                .background(AblationBrowserStyle.cardBackground)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .padding(28)
        }
        .opacity(isOpen ? 1 : 0)
        .allowsHitTesting(isOpen)
    }
}
