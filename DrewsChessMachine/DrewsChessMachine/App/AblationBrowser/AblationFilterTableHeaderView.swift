import SwiftUI

/// The filter table's sort order, export and column titles.
struct AblationFilterTableHeaderView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    @Binding var order: AblationFilterOrder

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Picker("Sort", selection: $order) {
                    ForEach(AblationFilterOrder.allCases) { Text($0.rawValue).tag($0) }
                }
                .frame(width: 170)
                Spacer()
                Button("Export CSV") { export() }
                    .disabled(model.filter.result == nil)
            }
            AblationFilterColumnTitlesView()
        }
    }

    private func export() {
        guard let result = model.filter.result else { return }
        AblationExport.saveCSV(AblationThemeTables.filterTable(result, order: order),
                               suggestedName: "\(run.manifest.modelID)-filter-\(result.method)-exploratory.csv")
    }
}
