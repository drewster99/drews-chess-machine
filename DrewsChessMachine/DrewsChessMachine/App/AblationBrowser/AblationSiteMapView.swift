import SwiftUI

/// One heat strip per site (units across, categories down), the whole-site
/// passes and the most costly units, for the selected method; under an
/// active filter or a theme preview, each strip's first row and the ranked
/// lists follow it. The map exports as PNG, the ranked units as CSV.
struct AblationSiteMapView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                AblationMapToolbarView(model: model, run: run)
                AblationSiteStripsView(model: model, run: run)
                AblationRankedPassesView(model: model, run: run)
            }
            .padding(.trailing, 8)
        }
    }
}
