import SwiftUI

/// The pinned theme-grid cell's popover (R4, closing per R3): the unit ×
/// theme's counts, a button listing its lost and gained puzzles from the
/// run's index (in the Filter tab), one adding the theme to the filter, and
/// a close button. Shown only while the overlay state holds a cell popover.
struct AblationThemeCellPopoverView: View {
    let model: AblationBrowserModel
    let run: AblationRun

    var body: some View {
        let target: AblationGridCellTarget? = AblationGridCellTarget(model.overlay.overlay, run: run)
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(target?.title ?? "").font(AblationBrowserStyle.sectionTitle)
                Spacer()
                Button("×") { model.closeButtonPressed() }.buttonStyle(.borderless).help("Close")
            }
            Text(target?.counts ?? "").font(AblationBrowserStyle.numbers)
            Button("List these puzzles") { target?.listPuzzles(model) }
            Button("Add theme to the filter") { target?.addToFilter(model) }
        }
        .padding(10)
        .frame(width: 300)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
        .padding(8)
        .opacity(target == nil ? 0 : 1)
        .allowsHitTesting(target != nil)
    }
}
