import SwiftUI

/// One board of a feature card, as the model prepared it: the position with
/// the channel's square marked, its activation and game; an empty, dimmed
/// board when there is none.
struct AblationFeatureCardBoardView: View {
    let title: String
    let board: AblationUnitStatisticsModel.BoardPresentation

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            ChessBoardView(pieces: board.pieces, overlay: .channel(board.mark), channelColor: AblationBrowserStyle.gain)
                .frame(width: 180, height: 180)
            Text(board.line).font(AblationBrowserStyle.numbers)
            Text(board.caption).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
        .opacity(board.available ? 1 : 0.4)
    }
}
