import SwiftUI

/// The open card's own view (none: empty).
struct AblationCardContentView: View {
    let card: AblationCardModel.Card?
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        switch card {
        case .unit(let passID):
            AblationUnitCardView(model: model, run: run, passID: passID)
        case .puzzle:
            AblationPuzzleCardView(model: model)
        case .microscope:
            PositionMicroscopeView(model: model)
        case nil:
            Text("")
        }
    }
}
