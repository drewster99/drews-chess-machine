import SwiftUI

/// One square of a board heat map: a button selecting its pass.
struct AblationBoardHeatSquareView: View {
    let model: AblationBrowserModel?
    let square: AblationBoardHeat.Square
    let fullScale: Double

    var body: some View {
        Button {
            guard let model, let passID = square.passID else { return }
            model.selectedPassID = passID
        } label: {
            Rectangle()
                .fill(AblationBrowserStyle.color(forDelta: square.delta, fullScale: fullScale))
                .overlay(Rectangle().stroke(model?.selectedPassID == square.passID && square.passID != nil
                                            ? AblationBrowserStyle.selection : AblationBrowserStyle.neutral, lineWidth: 1))
                .frame(width: 18, height: 18)
        }
        .buttonStyle(.plain)
        .disabled(square.passID == nil)
        .help(square.help)
    }
}
