import SwiftUI

/// The selected listed puzzle on the board, with its right move(s) and,
/// on request, the network's top moves intact and with the unit removed
/// from a live pass (`AblationLivePass`; the run's model only).
struct AblationPuzzleBoardView: View {
    let model: AblationBrowserModel

    var body: some View {
        let entry: AblationRunFolder.IndexedPuzzle? = model.selectedPuzzle.flatMap { model.filter.index?.puzzle($0) }
        let position = Self.position(entry?.fen)
        VStack(alignment: .leading, spacing: 6) {
            ChessBoardView(pieces: position.state.board)
                .frame(width: 240, height: 240)
            Text(position.failure ?? entry.map { "Right move \($0.accepted.joined(separator: " ")) · \($0.tags.joined(separator: " "))" }
                 ?? "Select a puzzle")
                .font(AblationBrowserStyle.caption)
            HStack {
                Button("Top moves (live pass)") { model.runLivePass() }
                    .disabled(entry == nil || model.live == .running)
                Button("Puzzle card") { if let entry { model.openPuzzleCard(entry.index) } }
                    .disabled(entry == nil)
            }
            AblationLivePassResultView(live: model.live)
        }
        .opacity(entry == nil ? 0.4 : 1)
    }

    /// The puzzle's position, or the starting position with the reason its
    /// FEN did not parse (none selected: the starting position, dimmed).
    static func position(_ fen: String?) -> (state: GameState, failure: String?) {
        guard let fen else { return (GameState.starting, nil) }
        do {
            return (try FENParser.parse(fen), nil)
        } catch {
            return (GameState.starting, "FEN \(fen) does not parse: \(error)")
        }
    }
}
