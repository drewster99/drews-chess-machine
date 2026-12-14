import SwiftUI

/// One pass as a selectable row: unit, change in solves, change in pElo.
struct AblationPassRowView: View {
    let pass: AblationRun.Pass
    let model: AblationBrowserModel

    var body: some View {
        Button {
            model.selectedPassID = pass.id
        } label: {
            HStack {
                Text(pass.unit).frame(maxWidth: .infinity, alignment: .leading)
                Text(AblationBrowserFormat.signed(pass.deltaSolved)).frame(width: 70, alignment: .trailing)
                Text(AblationBrowserFormat.pelo(pass.deltaPElo)).frame(width: 70, alignment: .trailing)
            }
            .font(AblationBrowserStyle.numbers)
            .foregroundStyle(pass.deltaSolved < 0 ? AblationBrowserStyle.cost : (pass.deltaSolved > 0 ? AblationBrowserStyle.gain : .primary))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(model.glossary?.help(forUnit: pass.unit, site: pass.site, index: pass.index) ?? "Reading the glossary…")
        .background(pass.id == model.selectedPassID ? AblationBrowserStyle.neutral : .clear)
    }
}
