import SwiftUI

/// One exemplar as a selectable row: puzzle, rating, category, rank change.
struct AblationExemplarRowView: View {
    let exemplar: AblationExemplar
    let model: AblationBrowserModel

    var body: some View {
        Button {
            model.selectedExemplar = exemplar
        } label: {
            HStack {
                Text(exemplar.puzzleID ?? "#\(exemplar.puzzleIndex)").frame(width: 70, alignment: .leading)
                Text(exemplar.rating.map(String.init) ?? "—").frame(width: 50, alignment: .trailing)
                Text(AblationBrowserModel.categoryLabel(exemplar.category)).frame(maxWidth: .infinity, alignment: .leading)
                Text("rank \(exemplar.intactRank) → \(exemplar.ablatedRank)").frame(width: 120, alignment: .trailing)
            }
            .font(AblationBrowserStyle.numbers)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(model.selectedExemplar == exemplar ? AblationBrowserStyle.neutral : .clear)
    }
}
