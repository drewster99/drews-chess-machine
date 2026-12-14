import SwiftUI

/// The lookup's theme choice, a button adding it to the filter, and the
/// export.
struct AblationThemeLookupToolbarView: View {
    @Bindable var model: AblationBrowserModel
    let run: AblationRun
    let rows: [AblationThemeTables.LookupRow]

    var body: some View {
        HStack {
            Picker("Theme", selection: $model.lookupTheme) {
                Text("Choose a theme").tag(AblationTheme?.none)
                ForEach(run.themes, id: \.self) { Text($0.label).tag(AblationTheme?.some($0)) }
            }
            .frame(width: 300)
            Button("Add to filter") {
                guard let theme = model.lookupTheme else { return }
                model.filter.toggle(theme)
            }
            .disabled(model.lookupTheme == nil)
            Spacer()
            Button("Export CSV") {
                AblationExport.saveCSV(AblationThemeTables.lookupTable(rows),
                                       suggestedName: "\(run.manifest.modelID)-lookup-\(model.lookupTheme?.key ?? "")-\(model.method).csv")
            }
            .disabled(rows.isEmpty)
        }
    }
}
