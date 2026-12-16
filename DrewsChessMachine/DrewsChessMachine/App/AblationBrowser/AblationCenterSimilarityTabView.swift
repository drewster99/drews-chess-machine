import SwiftUI

/// The Similarity tab: the selected unit's site's channel similarity.
struct AblationCenterSimilarityTabView: View {
    let model: AblationBrowserModel

    var body: some View {
        let site: String? = model.selectedPass?.site
        AblationChannelClusterView(similarity: model.similarity, site: site, method: model.method)
    }
}
