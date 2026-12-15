import SwiftUI

/// R2's clustered heat map of one site's channels: residualized r between
/// every two channels in the average-linkage order the similarity file
/// stores (teal correlated, purple anticorrelated, stronger = deeper), with
/// the pair under the pointer named. The site is the selected pass's.
struct AblationChannelClusterView: View {
    let similarity: AblationSimilarityModel
    let site: String?
    let method: String
    @State private var caption: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(site.map { "\($0): channels clustered on residualized r" } ?? "Select a unit to cluster its site")
                .font(AblationBrowserStyle.sectionTitle)
            Text(caption ?? AblationNeighboursHeaderView.status(similarity.state))
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            AblationClusterImageView(similarity: similarity, caption: $caption)
        }
        .padding(8)
        .task(id: method) { similarity.load(method: method) }
        .task(id: "\(site ?? "")|\(similarity.file != nil)") { similarity.showCluster(site: site) }
    }
}
