import SwiftUI

/// One 8×8 board of R6 passes: a square's color is its pass's change in
/// solve rate (orange lost, blue gained, stronger = larger), ranks down the
/// side and files along the bottom in the frame shown; clicking a square
/// selects its pass.
struct AblationBoardHeatView: View {
    let model: AblationBrowserModel?
    let board: AblationBoardHeat.Board
    let heat: AblationBoardHeat

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(board.kind.rawValue).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            Grid(horizontalSpacing: 1, verticalSpacing: 1) {
                ForEach(0..<8, id: \.self) { row in
                    GridRow {
                        Text(heat.rankLabels[row]).font(AblationBrowserStyle.caption).monospacedDigit().frame(width: 12)
                        ForEach(board.squares[(row * 8)..<(row * 8 + 8)], id: \.id) { square in
                            AblationBoardHeatSquareView(model: model, square: square, fullScale: heat.fullScale)
                        }
                    }
                }
                AblationBoardHeatFileLabelsView(labels: heat.fileLabels)
            }
        }
    }
}
