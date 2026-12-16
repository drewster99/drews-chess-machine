import SwiftUI

/// One saliency map drawn over the position, with its caption (the board
/// half of `AblationSaliencyBoardView`, and what a card's PNG export draws).
struct AblationSaliencyMapBoardView: View {
    let pieces: [Piece?]
    let map: AblationPuzzleCard.SaliencyMap?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ZStack {
                ChessBoardView(pieces: pieces)
                AblationSaliencyOverlayView(values: map?.values ?? Array(repeating: nil, count: 64))
            }
            .frame(width: 260, height: 260)
            Text(Self.caption(map)).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }

    static func caption(_ map: AblationPuzzleCard.SaliencyMap?) -> String {
        guard let map else { return "No saliency map." }
        let measured = map.values.compactMap { $0 }
        let largest = measured.map(abs).max() ?? 0
        return "\(map.method): \(measured.count) squares measured; full color at |Δ margin| " + String(format: "%.3f", largest)
    }
}
