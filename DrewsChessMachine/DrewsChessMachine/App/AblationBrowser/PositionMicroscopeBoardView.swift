import SwiftUI

/// The microscope's board: each square a button that places the palette's
/// piece (or empties the square when it already holds that piece).
struct PositionMicroscopeBoardView: View {
    let cards: AblationCardModel

    var body: some View {
        ZStack {
            ChessBoardView(pieces: cards.board.board)
            Grid(horizontalSpacing: 0, verticalSpacing: 0) {
                ForEach(0..<8, id: \.self) { row in
                    GridRow {
                        ForEach(0..<8, id: \.self) { col in
                            PositionMicroscopeSquareButton(cards: cards, square: row * 8 + col)
                        }
                    }
                }
            }
        }
        .frame(width: 320, height: 320)
    }
}
