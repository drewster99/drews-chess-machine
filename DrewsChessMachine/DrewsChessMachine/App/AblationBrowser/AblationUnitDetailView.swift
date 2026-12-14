import SwiftUI

/// The selected pass: its overall statistics, specialists and every
/// breakdown cell (flagged cells marked).
struct AblationUnitDetailView: View {
    let run: AblationRun
    let pass: AblationRun.Pass?
    let model: AblationBrowserModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text(pass.map { "\($0.unit) · \($0.method)" } ?? "Select a unit in the map or a list")
                    .font(AblationBrowserStyle.sectionTitle)
                    .help(pass.map { model.glossary?.help(forUnit: $0.unit, site: $0.site, index: $0.index) ?? "Reading the glossary…" } ?? "")
                AblationOverallStatsView(pass: pass)
                AblationExemplarBoardView(exemplar: model.selectedExemplar)
                AblationExemplarsView(model: model)
                AblationBreakdownTableView(cells: pass.flatMap { run.breakdowns[$0.id] } ?? [])
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.leading, 8)
        }
    }
}
