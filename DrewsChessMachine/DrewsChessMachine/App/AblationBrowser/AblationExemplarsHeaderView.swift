import SwiftUI

/// The exemplars' first heading and their CSV export.
struct AblationExemplarsHeaderView: View {
    let model: AblationBrowserModel

    var body: some View {
        HStack {
            Text("Puzzles it costs most").font(AblationBrowserStyle.sectionTitle)
            Spacer()
            Button("Export CSV") { export() }
                .disabled(model.exemplars == nil)
        }
    }

    private func export() {
        guard let lists = model.exemplars, let pass = model.selectedPassID else { return }
        AblationExport.saveCSV(AblationThemeTables.exemplarsTable(lists), suggestedName: "\(pass)-exemplars.csv")
    }
}
