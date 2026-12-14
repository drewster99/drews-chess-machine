import SwiftUI

/// The theme profile's title, sort order and export.
struct AblationThemeProfileHeaderView: View {
    @Binding var order: AblationThemeProfileOrder
    let rows: [AblationThemeTables.ProfileRow]
    let exportName: String?

    var body: some View {
        HStack {
            Text("Themes").font(AblationBrowserStyle.sectionTitle)
            Picker("Sort", selection: $order) {
                ForEach(AblationThemeProfileOrder.allCases) { Text($0.rawValue).tag($0) }
            }
            .frame(width: 150)
            Spacer()
            Button("Export CSV") { AblationExport.saveCSV(AblationThemeTables.profileTable(rows), suggestedName: exportName ?? "") }
                .disabled(exportName == nil)
        }
    }
}
