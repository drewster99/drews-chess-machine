import SwiftUI

/// The selected exemplar on the board, with the right move and the network's
/// top moves intact and ablated (as the run recorded them), and its puzzle
/// card (A11).
struct AblationExemplarBoardView: View {
    let model: AblationBrowserModel

    var body: some View {
        let exemplar: AblationExemplar? = model.selectedExemplar
        let state = exemplar?.fen.flatMap { fen in Result { try FENParser.parse(fen) }.success } ?? GameState.starting
        VStack(alignment: .leading, spacing: 6) {
            ChessBoardView(pieces: state.board)
                .frame(width: 240, height: 240)
            Text(exemplar.map { "Right move \($0.rightMove) · rank \($0.intactRank) → \($0.ablatedRank)" } ?? "Select a puzzle")
                .font(AblationBrowserStyle.numbers)
            Text("Intact: " + (exemplar.map { AblationExemplarBoardView.describe($0.intactTop) } ?? ""))
                .font(AblationBrowserStyle.caption)
            Text("Ablated: " + (exemplar.map { AblationExemplarBoardView.describe($0.ablatedTop) } ?? ""))
                .font(AblationBrowserStyle.caption)
            Button("Puzzle card") { openCard() }
                .disabled(exemplar == nil)
        }
        .opacity(exemplar == nil ? 0.4 : 1)
    }

    private func openCard() {
        guard let exemplar = model.selectedExemplar else { return }
        model.openPuzzleCard(exemplar.puzzleIndex)
    }

    static func describe(_ moves: [AblationExemplar.TopMove]) -> String {
        moves.map { String(format: "%@ %.0f%%", $0.uci, $0.prob * 100) }.joined(separator: ", ")
    }
}

private extension Result {
    var success: Success? {
        if case .success(let value) = self { return value }
        return nil
    }
}
