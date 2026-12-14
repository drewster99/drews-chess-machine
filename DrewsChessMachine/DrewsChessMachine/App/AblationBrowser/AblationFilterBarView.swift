import SwiftUI

/// The one shared puzzle filter (R11 / R12): its themes (any / all), its
/// rating range, and what it is doing (index loading, computing, times).
struct AblationFilterBarView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("Filter").font(AblationBrowserStyle.sectionTitle)
            AblationThemeMenuView(model: model, run: run)
            AblationFilterMatchView(filter: model.filter)
            AblationRatingRangeView(filter: model.filter)
            Button("Clear") { model.filter.clear() }
                .disabled(model.filter.filter.keepsEverything)
            AblationFilterStatusView(filter: model.filter)
            Spacer()
        }
    }
}
