import SwiftUI

/// The move the microscope's target favours: one of the board's legal moves,
/// or production's top move.
struct PositionMicroscopeMovePickerView: View {
    @Bindable var cards: AblationCardModel

    var body: some View {
        Picker("Move", selection: $cards.selectedMove) {
            Text("Production's top move").tag(String?.none)
            ForEach(cards.legalMoves, id: \.self) { move in
                Text(move).tag(String?.some(move))
            }
        }
        .frame(width: 320)
    }
}
