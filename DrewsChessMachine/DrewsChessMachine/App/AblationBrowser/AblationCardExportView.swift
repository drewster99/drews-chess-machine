import SwiftUI

/// What a card's PNG holds: its position with every saliency map, the
/// history strip, then every field.
struct AblationCardExportView: View {
    let content: AblationCardExportContent

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                ForEach(content.saliency, id: \.id) { map in
                    AblationSaliencyMapBoardView(pieces: content.pieces ?? Array(repeating: nil, count: 64), map: map)
                }
            }
            AblationHistoryStripView(ranks: content.historyRanks, steps: content.historySteps)
            AblationCardSectionsView(title: content.title, sections: content.sections)
        }
        .padding()
        .frame(width: 900)
    }
}
