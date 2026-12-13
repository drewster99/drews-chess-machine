import SwiftUI

/// One heat strip per site (units across, categories down), the whole-site
/// passes and the most costly units, for the selected method.
struct AblationSiteMapView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                ForEach(run.manifest.sites, id: \.id) { site in
                    AblationSiteStripView(model: model, run: run, siteID: site.id)
                }
                AblationRankedPassesView(model: model, run: run)
            }
            .padding(.trailing, 8)
        }
    }
}
