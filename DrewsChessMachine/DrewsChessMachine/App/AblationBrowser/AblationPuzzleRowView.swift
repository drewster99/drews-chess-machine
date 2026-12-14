import SwiftUI

/// One listed puzzle: its Lichess ID, rating and category; a click shows it
/// on the board.
struct AblationPuzzleRowView: View {
    let puzzle: Int
    let model: AblationBrowserModel

    var body: some View {
        let entry: AblationRunFolder.IndexedPuzzle? = model.filter.index?.puzzle(puzzle)
        let selected: Bool = model.selectedPuzzle == puzzle
        Button {
            model.selectedPuzzle = puzzle
        } label: {
            HStack {
                Text(entry?.id ?? "#\(puzzle)").frame(width: 70, alignment: .leading)
                Text(entry?.rating.map(String.init) ?? "—").frame(width: 50, alignment: .trailing)
                Text(AblationBrowserModel.categoryLabel(entry?.category ?? "")).frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(AblationBrowserStyle.numbers)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(selected ? AblationBrowserStyle.neutral : .clear)
    }
}
