import SwiftUI

/// The selected pass: its overall statistics, specialists, the unit's
/// activation statistics (R7), feature card (A5) and propagation (R8), its
/// theme profile, its most similar units (R2) and every breakdown cell
/// (flagged cells marked).
struct AblationUnitDetailView: View {
    let run: AblationRun
    let pass: AblationRun.Pass?
    let model: AblationBrowserModel

    var body: some View {
        let breakdown = pass.flatMap { run.breakdowns[$0.id] }
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text(pass.map { "\($0.unit) · \($0.method)" } ?? "Select a unit in the map or a list")
                    .font(AblationBrowserStyle.sectionTitle)
                    .help(pass.map { model.glossary?.help(forUnit: $0.unit, site: $0.site, index: $0.index, spatial: $0.spatial) ?? "Reading the glossary…" } ?? "")
                AblationOverallStatsView(pass: pass)
                AblationUnitStatisticsView(statistics: model.unitStatistics, pass: pass)
                AblationFeatureCardView(statistics: model.unitStatistics)
                AblationPropagationView(propagation: model.propagation, pass: pass)
                AblationExemplarBoardView(exemplar: model.selectedExemplar)
                AblationExemplarsView(model: model)
                AblationThemeProfileView(model: model, run: run, pass: pass, breakdown: breakdown)
                AblationNeighboursView(similarity: model.similarity, model: model, run: run, pass: pass)
                AblationBreakdownTableView(cells: breakdown?.cells ?? [], exportName: pass.map { "\($0.id)-breakdown.csv" })
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.leading, 8)
        }
    }
}
