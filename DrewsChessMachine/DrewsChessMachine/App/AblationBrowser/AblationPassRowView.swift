import SwiftUI

/// One pass as a selectable row: unit, change in solves, change in pElo,
/// and, under an active filter or a theme preview, its change in solve rate
/// on the filtered puzzles.
struct AblationPassRowView: View {
    let pass: AblationRun.Pass
    let model: AblationBrowserModel

    var body: some View {
        let filtered = model.filter.displayedDeltas?[pass.id]
        Button {
            model.selectedPassID = pass.id
        } label: {
            HStack {
                Text(pass.unit).frame(maxWidth: .infinity, alignment: .leading)
                Text(AblationBrowserFormat.signed(pass.deltaSolved)).frame(width: 70, alignment: .trailing)
                Text(AblationBrowserFormat.pelo(pass.deltaPElo)).frame(width: 70, alignment: .trailing)
                Text(filtered.map { AblationBrowserFormat.points($0) + " pts" } ?? "")
                    .frame(width: 80, alignment: .trailing)
                    .foregroundStyle(AblationBrowserStyle.color(forDelta: filtered))
            }
            .font(AblationBrowserStyle.numbers)
            .foregroundStyle(pass.deltaSolved < 0 ? AblationBrowserStyle.cost : (pass.deltaSolved > 0 ? AblationBrowserStyle.gain : .primary))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(model.glossary?.help(forUnit: pass.unit, site: pass.site, index: pass.index, spatial: pass.spatial) ?? "Reading the glossary…")
        .background(pass.id == model.selectedPassID ? AblationBrowserStyle.neutral : .clear)
    }
}
