import SwiftUI

/// S1 Compare: two units, zero vs mean of one unit, or one unit at two
/// checkpoints of one lineage (another run folder of the same set), as the
/// paired difference of their per-puzzle effects; the largest differences
/// listed and exported as CSV.
struct AblationCompareView: View {
    let model: AblationBrowserModel
    @Bindable var compare: AblationCompareModel
    let run: AblationRun

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                AblationCompareFormView(compare: compare, run: run)
                Text(compare.failure ?? compare.scopeNote ?? "")
                    .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
                AblationCompareResultView(result: compare.result, puzzles: model.filter.index?.puzzles,
                                          exportName: "\(run.manifest.modelID)-compare.csv")
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.trailing, 8)
        }
        .onAppear { model.filter.loadIndexIfNeeded() }
    }
}
