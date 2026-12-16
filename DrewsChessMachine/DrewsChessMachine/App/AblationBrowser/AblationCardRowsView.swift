import SwiftUI

/// A card field's rows: label and value, aligned (labels are unique within
/// a field: every card builder names its rows apart).
struct AblationCardRowsView: View {
    let rows: [AblationStatRow]

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
            ForEach(rows, id: \.label) { row in
                GridRow {
                    Text(row.label).foregroundStyle(.secondary)
                    Text(row.value).font(AblationBrowserStyle.numbers).textSelection(.enabled)
                }
            }
        }
    }
}
