import SwiftUI

/// "What feeds this unit": the units whose removal (the selected pass's
/// method) changes the clicked downstream unit most, by mean |Δ| / σ.
struct AblationPropagationFeedersView: View {
    let propagation: AblationPropagationModel

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(propagation.feedersCaption).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 2) {
                ForEach(propagation.feeders, id: \.id) { feeder in
                    GridRow {
                        Text(feeder.unit).font(AblationBrowserStyle.numbers)
                        Text(feeder.value).font(AblationBrowserStyle.numbers).textSelection(.enabled)
                    }
                }
            }
        }
    }
}
