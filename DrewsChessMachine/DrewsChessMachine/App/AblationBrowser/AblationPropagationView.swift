import SwiftUI

/// R8 for the selected pass: how removing it changes every downstream site's
/// units (a heat map of sites × units), and for a clicked unit the units
/// whose removal changes it most. Rows come prepared from
/// `AblationPropagationModel`.
struct AblationPropagationView: View {
    let propagation: AblationPropagationModel
    let pass: AblationRun.Pass?

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Propagation").font(AblationBrowserStyle.sectionTitle)
            Text(propagation.caption).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(propagation.rows, id: \.id) { row in
                AblationPropagationRowView(row: row, propagation: propagation)
            }
            AblationPropagationFeedersView(propagation: propagation)
        }
        .task(id: pass?.id) { propagation.select(pass: pass) }
    }
}
