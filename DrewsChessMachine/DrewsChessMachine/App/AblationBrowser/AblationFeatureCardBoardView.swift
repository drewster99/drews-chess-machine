import SwiftUI

/// One board of a feature card: the position with the channel's square
/// marked, its activation and game.
struct AblationFeatureCardBoardView: View {
    let title: String
    let board: ActivationQuietMatches.Board?
    let note: String?

    var body: some View {
        let parsed = board.map { board in Result { try FENParser.parse(board.fen) } }
        let state = Self.state(parsed)
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            ChessBoardView(pieces: (state ?? GameState.starting).board, overlay: .channel(Self.mark(board?.boardSquare)), channelColor: AblationBrowserStyle.gain)
                .frame(width: 180, height: 180)
            Text(board.map { String(format: "%@  activation %+.3f", $0.algebraic, $0.activation) } ?? "—")
                .font(AblationBrowserStyle.numbers)
            Text(Self.caption(parsed: parsed, note: note, game: board?.game)).font(AblationBrowserStyle.caption)
                .foregroundStyle(.secondary)
        }
        .opacity(state == nil ? 0.4 : 1)
    }

    /// The board to draw: nil (drawn dimmed as the start position) when
    /// there is none or its FEN does not parse.
    static func state(_ parsed: Result<GameState, Error>?) -> GameState? {
        guard case .success(let state) = parsed else { return nil }
        return state
    }

    static func caption(parsed: Result<GameState, Error>?, note: String?, game: String?) -> String {
        if case .failure(let error) = parsed { return "unreadable FEN: \(error.localizedDescription)" }
        return note ?? game ?? ""
    }

    /// A full-strength mark on one displayed square (`GameState.board` index).
    static func mark(_ square: Int?) -> [Float] {
        var values = [Float](repeating: 0, count: 64)
        if let square, values.indices.contains(square) { values[square] = 1 }
        return values
    }
}
