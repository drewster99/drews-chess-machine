import SwiftUI

/// One site's heat strip: a cell per unit and category, colored by the change
/// in solve rate; clicking a column selects that unit's pass.
struct AblationSiteStripView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let siteID: String

    /// The site's glossary line (`AblationRunGlossary`), or the reason it is
    /// missing.
    private var siteHelp: String { model.glossary?.help(forSite: siteID) ?? "Reading the glossary…" }

    var body: some View {
        let passes = run.unitPasses(site: siteID, method: model.method)
        VStack(alignment: .leading, spacing: 4) {
            Text("\(siteID) · \(passes.count) units").font(AblationBrowserStyle.sectionTitle)
                .help(siteHelp)
            AblationHeatCanvasView(run: run, passes: passes, selectedPassID: model.selectedPassID) { index in
                model.selectedPassID = passes[index].id
            }
            .frame(height: CGFloat(run.categories.count) * 9)
            .help(siteHelp)
        }
        .opacity(passes.isEmpty ? 0.4 : 1)
    }
}
