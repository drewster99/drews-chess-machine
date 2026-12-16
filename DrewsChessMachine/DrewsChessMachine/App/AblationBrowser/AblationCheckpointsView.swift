import SwiftUI

/// The Checkpoints tab (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// A1): a lineage's puzzle × checkpoint raster from a `--checkpoint-history`
/// folder, with its row order and class filter. Not tied to the open ablation
/// run: a history covers a whole lineage, so it is chosen on its own; a
/// clicked row opens the run's card of the same puzzle (A11).
struct AblationCheckpointsView: View {
    let browser: AblationBrowserModel

    var body: some View {
        let model = browser.checkpoints
        VStack(alignment: .leading, spacing: 8) {
            AblationCheckpointsToolbarView(model: model)
            AblationCheckpointsStatusView(model: model)
            AblationCheckpointsPinnedView(model: model, browser: browser)
            AblationCheckpointsRasterView(model: model)
            AblationCheckpointsLegendView()
        }
        .padding(8)
    }
}
