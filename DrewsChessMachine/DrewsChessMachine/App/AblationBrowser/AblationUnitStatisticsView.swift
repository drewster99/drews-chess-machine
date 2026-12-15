import SwiftUI

/// The selected unit's R7 statistics beside its ablation result: activation
/// moments over the run's reference sample (a constant-offset channel shows
/// a high |mean| / std), how much its mean varies across squares, and the
/// weights that make and read it. Selecting a pass loads its site's files;
/// the rows come prepared from `AblationUnitStatisticsModel`.
struct AblationUnitStatisticsView: View {
    let statistics: AblationUnitStatisticsModel
    let pass: AblationRun.Pass?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Activation statistics").font(AblationBrowserStyle.sectionTitle)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                ForEach(statistics.rows, id: \.label) { row in
                    GridRow {
                        Text(row.label).foregroundStyle(.secondary)
                        Text(row.value).font(AblationBrowserStyle.numbers).textSelection(.enabled)
                    }
                }
            }
        }
        .task(id: pass?.id) { statistics.select(pass: pass) }
    }
}
