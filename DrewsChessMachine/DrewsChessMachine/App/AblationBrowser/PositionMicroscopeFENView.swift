import SwiftUI

/// The microscope's FEN field, applied on request, and why a FEN or the
/// edited board is refused.
struct PositionMicroscopeFENView: View {
    @Bindable var cards: AblationCardModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            TextField("FEN", text: $cards.fenText)
                .font(AblationBrowserStyle.numbers)
                .frame(width: 420)
            HStack {
                Button("Apply FEN") { cards.applyFEN() }
                Text(cards.fenProblem ?? cards.boardProblem ?? "")
                    .font(AblationBrowserStyle.caption)
                    .foregroundStyle(AblationBrowserStyle.unavailable)
            }
        }
    }
}
