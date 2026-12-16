import SwiftUI

/// The microscope's controls: the FEN, the piece a click places, the side to
/// move, the move to examine, and Evaluate.
struct PositionMicroscopeControlsView: View {
    let cards: AblationCardModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            PositionMicroscopeFENView(cards: cards)
            PositionMicroscopePaletteView(cards: cards)
            PositionMicroscopeMovePickerView(cards: cards)
            Button("Evaluate") { cards.evaluate() }
                .disabled(!cards.canEvaluate)
        }
    }
}
