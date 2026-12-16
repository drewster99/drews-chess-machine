import SwiftUI

/// The open A11 card: the unit card, a puzzle card or the position
/// microscope, with a Close button (none open: empty).
struct AblationCardSheetView: View {
    let card: AblationCardModel.Card?
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Spacer()
                Button("Close") { model.closeButtonPressed() }
            }
            .padding([.top, .horizontal], 10)
            AblationCardContentView(card: card, model: model, run: run)
        }
        .frame(maxWidth: 940, maxHeight: .infinity)
    }
}
