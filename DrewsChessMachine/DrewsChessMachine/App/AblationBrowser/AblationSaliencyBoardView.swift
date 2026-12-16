import SwiftUI

/// A saliency map (A6) over the board: each square green where removing it
/// costs the solution margin (it supports the solution against the rival),
/// pink where removing it helps; full color at the map's largest |value|.
/// Unmeasured squares (empty, a king, a move removed) stay clear. One
/// method at a time, chosen above the board (the first until one is chosen).
struct AblationSaliencyBoardView: View {
    let pieces: [Piece?]
    let maps: [AblationPuzzleCard.SaliencyMap]
    @State private var method: String?

    var body: some View {
        let shown = maps.first { $0.method == method } ?? maps.first
        VStack(alignment: .leading, spacing: 4) {
            Picker("Method", selection: $method) {
                ForEach(maps, id: \.id) { Text($0.method).tag(String?.some($0.method)) }
            }
            .pickerStyle(.segmented)
            .frame(width: 300)
            AblationSaliencyMapBoardView(pieces: pieces, map: shown)
        }
        .opacity(maps.isEmpty ? 0.4 : 1)
    }
}
