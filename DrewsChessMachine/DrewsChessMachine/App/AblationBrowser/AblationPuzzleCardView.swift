import SwiftUI

/// A puzzle card (A11): the board and its saliency, the checkpoint history
/// strip, then every field (moves, saliency numbers, lens by depth, breaking
/// units, history, value head), each a value or "not available: <reason>".
struct AblationPuzzleCardView: View {
    let model: AblationBrowserModel

    var body: some View {
        let cards = model.cards
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text(cards.puzzleCard == nil ? "Reading the card's sources…" : "")
                    .font(AblationBrowserStyle.caption)
                AblationPuzzleCardHeaderView(model: model, card: cards.puzzleCard)
                AblationHistoryStripView(ranks: cards.puzzleCard?.historyRanks ?? [], steps: cards.puzzleCard?.historySteps ?? [])
                AblationCardSectionsView(title: cards.puzzleCard?.title ?? "", sections: cards.puzzleCard?.sections ?? [])
            }
            .padding(14)
        }
    }
}
