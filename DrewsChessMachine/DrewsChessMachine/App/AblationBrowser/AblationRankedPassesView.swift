import SwiftUI

/// The whole-site and group passes, then the 25 most costly single units
/// (channels, hidden units, R6's ranks, files and squares), for the
/// selected method; a row selects its pass.
struct AblationRankedPassesView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        let ofMethod = run.passes.filter { $0.method == model.method }
        let wholes = ofMethod.filter { $0.index == nil && $0.spatial == nil }
        let costly = Array(ofMethod.filter { $0.index != nil || $0.spatial != nil }.sorted { $0.deltaSolved < $1.deltaSolved }.prefix(25))
        VStack(alignment: .leading, spacing: 6) {
            Text("Whole sites and groups").font(AblationBrowserStyle.sectionTitle)
            ForEach(wholes, id: \.id) { AblationPassRowView(pass: $0, model: model) }
            Text("Most costly units").font(AblationBrowserStyle.sectionTitle).padding(.top, 8)
            ForEach(costly, id: \.id) { AblationPassRowView(pass: $0, model: model) }
        }
    }
}
