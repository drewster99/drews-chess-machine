import SwiftUI

/// A saliency map (A6) over the board: each square green where removing it
/// costs the solution margin (it supports the solution against the rival),
/// pink where removing it helps; full color at the map's largest |value|.
/// Unmeasured squares (empty, a king, a move removed) stay clear. One
/// method at a time, chosen above the board; the choice follows the maps
/// (the first when the chosen one is absent), and there is no picker
/// without maps.
struct AblationSaliencyBoardView: View {
    let pieces: [Piece?]
    let maps: [AblationPuzzleCard.SaliencyMap]
    @State private var method: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker("Method", selection: $method) {
                ForEach(maps, id: \.id) { Text($0.method).tag(String?.some($0.method)) }
            }
            .pickerStyle(.segmented)
            .frame(width: 300, height: maps.isEmpty ? 0 : nil)
            .opacity(maps.isEmpty ? 0 : 1)
            AblationSaliencyMapBoardView(pieces: pieces, map: maps.first { $0.method == method } ?? maps.first)
        }
        .opacity(maps.isEmpty ? 0.4 : 1)
        .task(id: maps.map(\.id)) {
            if !maps.contains(where: { $0.method == method }) { method = maps.first?.method }
        }
    }
}
