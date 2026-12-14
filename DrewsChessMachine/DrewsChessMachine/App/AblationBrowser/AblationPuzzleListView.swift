import SwiftUI

/// The puzzles of the chosen unit under a filter (or a grid cell's theme):
/// those it loses and those it gains, from the run's index; a row shows
/// the puzzle on the board. Each list shows its first `pageSize` puzzles
/// until "Show all" (every indexed puzzle is reachable). Exports as CSV.
struct AblationPuzzleListView: View {
    let model: AblationBrowserModel
    @State private var showsAll = false

    static let pageSize = 100

    var body: some View {
        let list: AblationBrowserModel.PuzzleList? = model.puzzleList
        let lost: [Int] = Self.shown(list?.lost ?? [], all: showsAll)
        let gained: [Int] = Self.shown(list?.gained ?? [], all: showsAll)
        ScrollView {
            VStack(alignment: .leading, spacing: 6) {
                AblationPuzzleListHeaderView(model: model, showsAll: $showsAll)
                AblationPuzzleBoardView(model: model)
                Text("Lost (\(list?.lost.count ?? 0))").font(AblationBrowserStyle.sectionTitle)
                ForEach(lost, id: \.self) { AblationPuzzleRowView(puzzle: $0, model: model) }
                Text("Gained (\(list?.gained.count ?? 0))").font(AblationBrowserStyle.sectionTitle)
                ForEach(gained, id: \.self) { AblationPuzzleRowView(puzzle: $0, model: model) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.leading, 8)
        }
    }

    static func shown(_ puzzles: [Int], all: Bool) -> [Int] {
        all ? puzzles : Array(puzzles.prefix(pageSize))
    }
}
