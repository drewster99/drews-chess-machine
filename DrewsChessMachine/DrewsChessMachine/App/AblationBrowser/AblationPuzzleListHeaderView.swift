import SwiftUI

/// The puzzle list's title, the "Show all" switch (each list shows its
/// first `AblationPuzzleListView.pageSize` puzzles otherwise), the export,
/// and why a list could not be made.
struct AblationPuzzleListHeaderView: View {
    let model: AblationBrowserModel
    @Binding var showsAll: Bool

    var body: some View {
        let list: AblationBrowserModel.PuzzleList? = model.puzzleList
        VStack(alignment: .leading, spacing: 4) {
            Text(list?.title ?? "Choose a unit in the table, or a grid cell's puzzles").font(AblationBrowserStyle.sectionTitle)
            HStack {
                Toggle("Show all", isOn: $showsAll)
                Spacer()
                Button("Export CSV") { export() }
                    .disabled(list == nil || model.filter.index == nil)
            }
            Text(model.puzzleListFailure ?? "").font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }

    private func export() {
        guard let list = model.puzzleList, let index = model.filter.index else { return }
        AblationExport.saveCSV(AblationThemeTables.puzzleListTable(list, puzzles: index.puzzles),
                               suggestedName: "\(list.passID)-puzzles.csv")
    }
}
