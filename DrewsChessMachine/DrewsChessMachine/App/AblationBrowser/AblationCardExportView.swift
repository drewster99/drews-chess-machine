import SwiftUI

/// What a card's PNG holds: its position with every saliency map (the bare
/// position when it has none), the history strip, then every field.
struct AblationCardExportView: View {
    let content: AblationCardExportContent

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                ForEach(content.boards, id: \.id) { board in
                    AblationSaliencyMapBoardView(pieces: board.pieces, map: board.map)
                }
            }
            AblationHistoryStripView(ranks: content.historyRanks, steps: content.historySteps)
            AblationCardSectionsView(title: content.title, sections: content.sections)
        }
        .padding()
        .frame(width: 900)
    }
}
