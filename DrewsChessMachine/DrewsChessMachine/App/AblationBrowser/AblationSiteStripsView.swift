import SwiftUI

/// Every site's heat strip, the part of the map a PNG export renders.
struct AblationSiteStripsView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            ForEach(run.manifest.sites, id: \.id) { site in
                AblationSiteStripView(model: model, run: run, siteID: site.id)
            }
        }
    }
}
