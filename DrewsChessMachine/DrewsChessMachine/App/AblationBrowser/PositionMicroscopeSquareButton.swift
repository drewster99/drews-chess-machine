import SwiftUI

/// One clickable square of the microscope's board.
struct PositionMicroscopeSquareButton: View {
    let cards: AblationCardModel
    let square: Int

    var body: some View {
        Button {
            cards.squareClicked(square)
        } label: {
            Rectangle().fill(Color.clear).contentShape(Rectangle())
                .frame(width: 40, height: 40)
        }
        .buttonStyle(.plain)
        .help(BoardEncoder.squareName(square))
    }
}
