import SwiftUI

/// Theme-first lookup (R1): pick a theme and get the units that carry it,
/// ranked by their stored contrast (ST2: the theme against its complement),
/// most negative first, for the map's method. A row selects its unit;
/// exports as CSV.
struct AblationThemeLookupView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        let rows = model.lookupTheme.map {
            AblationThemeTables.lookup(theme: $0, passes: run.passes.filter { $0.method == model.method }, breakdowns: run.breakdowns)
        } ?? []
        VStack(alignment: .leading, spacing: 8) {
            AblationThemeLookupToolbarView(model: model, run: run, rows: rows)
            Text(run.contrastsRecorded ? "Ranked by contrast (the theme minus the rest); ★ flagged at q ≤ 0.05, |contrast| ≥ 1 pt."
                 : "This run's summaries predate theme contrasts: rebuild them with --resume --ablation-summaries-only.")
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(rows) { AblationThemeLookupRowView(row: $0, model: model) }
                }
            }
        }
    }
}
