import SwiftUI

/// What the map's filter row shows, and its exports.
struct AblationMapToolbarView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        HStack {
            Text(model.filter.displayedLabel ?? "No filter: rows are the categories")
                .font(AblationBrowserStyle.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Button("Export PNG") {
                AblationExport.savePNG(AblationSiteStripsView(model: model, run: run).frame(width: 900).padding(),
                                       suggestedName: "\(run.manifest.modelID)-map-\(model.method).png")
            }
            Button("Export CSV") {
                AblationExport.saveCSV(AblationThemeTables.passesTable(run.passes.filter { $0.method == model.method },
                                                                       filteredDeltas: model.filter.displayedDeltas),
                                       suggestedName: "\(run.manifest.modelID)-passes-\(model.method).csv")
            }
        }
    }
}
