import SwiftUI

/// One theme of the profile: its name (a specialist marked ★), a bar of
/// lost puzzles growing left and one of gained growing right (both scaled
/// to the profile's largest count), the net, the cell's q and the contrast.
/// Hovering previews the theme on the map; the + adds it to the filter.
struct AblationThemeProfileRowView: View {
    let row: AblationThemeTables.ProfileRow
    let largest: Int
    let model: AblationBrowserModel

    var body: some View {
        HStack(spacing: 6) {
            Button("+") { model.filter.toggle(row.theme) }
                .buttonStyle(.borderless)
                .help("Add \(row.theme.label) to the filter")
            Text((row.isSpecialist ? "★ " : "") + row.theme.label)
                .frame(width: 150, alignment: .leading)
                .lineLimit(1)
            AblationProfileBarView(count: row.lost, largest: largest, color: AblationBrowserStyle.cost, growsLeft: true)
            AblationProfileBarView(count: row.gained, largest: largest, color: AblationBrowserStyle.gain, growsLeft: false)
            Text(AblationBrowserFormat.signed(row.net)).frame(width: 48, alignment: .trailing)
            Text(row.cellQ.map { "q " + AblationBrowserFormat.p($0) } ?? "").frame(width: 80, alignment: .trailing)
            Text(row.contrast.map { AblationBrowserFormat.points($0.contrast) + " (q " + AblationBrowserFormat.p($0.q) + ")" }
                 ?? "n/a (no complement)")
                .frame(width: 140, alignment: .trailing)
        }
        .font(AblationBrowserStyle.numbers)
        .fontWeight(row.isSpecialist ? .bold : .regular)
        .help("\(row.theme.label): \(row.puzzles) puzzles, lost \(row.lost), gained \(row.gained), Δ \(AblationBrowserFormat.points(row.deltaSolveRate)) pts")
        .onHover { inside in
            if inside { model.hoverBegan(theme: row.theme) } else { model.hoverEnded() }
        }
    }
}
