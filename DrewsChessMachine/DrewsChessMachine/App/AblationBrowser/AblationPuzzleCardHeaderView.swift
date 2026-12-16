import SwiftUI

/// A puzzle card's boards and actions: the position with its saliency map,
/// the exports, and the position microscope on this position.
struct AblationPuzzleCardHeaderView: View {
    let model: AblationBrowserModel
    let card: AblationPuzzleCard?

    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            AblationSaliencyBoardView(pieces: card?.board ?? Self.emptyBoard, maps: card?.saliency ?? [])
            VStack(alignment: .leading, spacing: 8) {
                AblationCardExportButtonsView(content: Self.export(card), fileStem: "puzzle-\(Self.puzzleIndex(model.cards.open))-card")
                Button("Examine in the position microscope") {
                    if let fen = card?.fen { model.openMicroscope(fen: fen) }
                }
                .disabled(card?.fen == nil)
            }
        }
        .opacity(card?.board == nil ? 0.5 : 1)
    }

    /// The board shown without a position (none read, or its FEN refused):
    /// empty, never another position.
    static let emptyBoard = [Piece?](repeating: nil, count: 64)

    static func export(_ card: AblationPuzzleCard?) -> AblationCardExportContent {
        AblationCardExportContent(title: card?.title ?? "", sections: card?.sections ?? [], pieces: card?.board,
                                  saliency: card?.saliency ?? [], historyRanks: card?.historyRanks ?? [],
                                  historySteps: card?.historySteps ?? [])
    }

    static func puzzleIndex(_ open: AblationCardModel.Card?) -> String {
        if case .puzzle(let index) = open { return String(index) }
        return "none"
    }
}
