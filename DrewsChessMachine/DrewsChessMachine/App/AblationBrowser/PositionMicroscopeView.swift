import SwiftUI

/// The position microscope (A11): any FEN or edited board, evaluated live
/// through the run's model — top moves and value, the lens by depth, and
/// saliency for the selected move (production's top move when none is
/// selected). A FEN carries no repetition history; the view says so.
struct PositionMicroscopeView: View {
    let model: AblationBrowserModel

    var body: some View {
        let cards = model.cards
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("Position microscope").font(AblationBrowserStyle.title)
                Text("A FEN carries no repetition history: the position is encoded as if seen for the first time.")
                    .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
                HStack(alignment: .top, spacing: 16) {
                    PositionMicroscopeBoardView(cards: cards)
                    PositionMicroscopeControlsView(cards: cards)
                }
                PositionMicroscopeResultView(model: model)
            }
            .padding(14)
        }
    }
}
