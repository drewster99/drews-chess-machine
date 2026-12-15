import SwiftUI

/// A5's feature card for the selected channel: one of its top-activating
/// boards beside its matched quiet board (below the channel's median at the
/// same square, nearest 3×3 neighbourhood, another game), the square marked
/// on both, with the channel's ablation themes. The stepper walks the
/// channel's top boards; everything shown is prepared by the model.
struct AblationFeatureCardView: View {
    @Bindable var statistics: AblationUnitStatisticsModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Feature card").font(AblationBrowserStyle.sectionTitle)
            Stepper(statistics.stepperLabel, value: $statistics.cardIndex, in: 0...max(0, statistics.cards.count - 1))
                .disabled(statistics.cards.count < 2)
            HStack(alignment: .top, spacing: 12) {
                AblationFeatureCardBoardView(title: "Top", board: statistics.top)
                AblationFeatureCardBoardView(title: "Quiet match", board: statistics.match)
            }
            Text(statistics.caption).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }
}
