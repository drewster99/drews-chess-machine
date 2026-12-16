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
        .help(Self.name(square))
    }

    /// The square's name as White sees it (`GameState.board` row 0 = rank 8).
    static func name(_ square: Int) -> String {
        "\(Character(UnicodeScalar(UInt8(97 + square % 8))))\(8 - square / 8)"
    }
}
