import SwiftUI

/// A glossary entry's labelled fields.
struct AblationGlossaryFieldsView: View {
    let rows: [AblationStatRow]

    var body: some View {
        Grid(alignment: .topLeading, horizontalSpacing: 8, verticalSpacing: 3) {
            ForEach(rows, id: \.label) { row in
                GridRow {
                    Text(row.label).foregroundStyle(.secondary)
                    Text(row.value).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                }
            }
        }
        .font(AblationBrowserStyle.caption)
    }
}
