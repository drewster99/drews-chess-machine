import SwiftUI

/// One downstream site's units as a strip of cells, colored by mean |Δ| / σ
/// (a constant unit in grey, by its absolute |Δ|); a click lists the unit's
/// feeders.
struct AblationPropagationRowView: View {
    let row: AblationPropagationModel.HeatRow
    let propagation: AblationPropagationModel

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(row.label).font(AblationBrowserStyle.numbers).foregroundStyle(.secondary)
            AblationPropagationStripView(row: row) { unit in
                propagation.selectTarget(site: row.site, unit: unit)
            }
            .frame(height: 12)
        }
    }
}
