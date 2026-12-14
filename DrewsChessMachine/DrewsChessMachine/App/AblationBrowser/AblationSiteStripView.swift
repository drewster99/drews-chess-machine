import SwiftUI

/// One site's heat strip: a cell per unit and category, colored by the change
/// in solve rate; under an active puzzle filter (or a theme's hover preview)
/// a first row shows each unit's change on the filtered puzzles. Clicking a
/// column selects that unit's pass.
struct AblationSiteStripView: View {
    let model: AblationBrowserModel
    let run: AblationRun
    let siteID: String

    /// The site's glossary line (`AblationRunGlossary`), or the reason it is
    /// missing.
    private var siteHelp: String { model.glossary?.help(forSite: siteID) ?? "Reading the glossary…" }

    var body: some View {
        let passes: [AblationRun.Pass] = run.unitPasses(site: siteID, method: model.method)
        let filterRow: [Double?]? = Self.filterRow(model.filter.displayedDeltas, passes: passes)
        let height: CGFloat = Self.height(categories: run.categories.count, filtered: filterRow != nil)
        VStack(alignment: .leading, spacing: 4) {
            Text("\(siteID) · \(passes.count) units").font(AblationBrowserStyle.sectionTitle)
                .help(siteHelp)
            AblationHeatCanvasView(run: run, passes: passes, filterRow: filterRow, selectedPassID: model.selectedPassID) { index in
                model.selectedPassID = passes[index].id
            }
            .frame(height: height)
            .help(siteHelp)
        }
        .opacity(passes.isEmpty ? 0.4 : 1)
    }

    /// Each column's filtered change, or nil with no filter shown.
    static func filterRow(_ deltas: [String: Double]?, passes: [AblationRun.Pass]) -> [Double?]? {
        guard let deltas else { return nil }
        return passes.map { deltas[$0.id] }
    }

    static func height(categories: Int, filtered: Bool) -> CGFloat {
        CGFloat(categories + (filtered ? AblationHeatCanvasView.filterRowSpan : 0)) * 9
    }
}
