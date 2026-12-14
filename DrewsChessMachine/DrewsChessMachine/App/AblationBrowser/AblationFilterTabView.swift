import SwiftUI

/// The Filter tab: the filter's exact numbers per unit (left) and the
/// puzzles of the chosen unit under the filter, with the board (right).
struct AblationFilterTabView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        HSplitView {
            AblationFilterTableView(model: model, run: run)
                .frame(minWidth: 420)
            AblationPuzzleListView(model: model)
                .frame(minWidth: 260)
        }
        .onAppear { model.filter.loadIndexIfNeeded() }
    }
}
