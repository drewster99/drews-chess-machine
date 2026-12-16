import SwiftUI

/// The microscope's result: the saliency map over the board, a link to the
/// puzzle card when the board is a run puzzle, and every field.
struct PositionMicroscopeResultView: View {
    let model: AblationBrowserModel

    var body: some View {
        let cards = model.cards
        let sections = PositionMicroscopeCard.sections(Self.evaluation(cards.microscope), selectedMove: cards.selectedMove,
                                                       matchingPuzzles: cards.matchingPuzzles)
        VStack(alignment: .leading, spacing: 10) {
            AblationSaliencyBoardView(pieces: cards.board.board, maps: Self.maps(cards.microscope))
            Button("Open this puzzle's card") {
                if let puzzle = cards.linkedPuzzle { model.openPuzzleCard(puzzle) }
            }
            .disabled(cards.linkedPuzzle == nil)
            AblationCardExportButtonsView(content: AblationCardExportContent(title: "Position microscope", sections: sections,
                                                                     pieces: cards.board.board, saliency: Self.maps(cards.microscope)),
                                          fileStem: "position-microscope")
            AblationCardSectionsView(title: "", sections: sections)
        }
    }

    static func evaluation(_ state: AblationCardModel.MicroscopeState) -> PositionMicroscopeCard.Evaluation {
        switch state {
        case .idle: return .notRun
        case .running: return .running
        case .failed(let reason): return .failed(reason)
        case .done(let result): return .done(result)
        }
    }

    static func maps(_ state: AblationCardModel.MicroscopeState) -> [AblationPuzzleCard.SaliencyMap] {
        if case .done(let result) = state { return result.saliency }
        return []
    }
}
