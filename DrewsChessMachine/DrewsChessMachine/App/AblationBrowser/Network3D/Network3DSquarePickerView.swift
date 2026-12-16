import SwiftUI

/// The square a square slice shows: file and mover-relative rank (enabled
/// for a square slice).
struct Network3DSquarePickerView: View {
    let tab: Network3DTabModel

    var body: some View {
        HStack(spacing: 4) {
            Network3DFilePickerView(tab: tab)
            Network3DRankPickerView(tab: tab)
        }
        .disabled(tab.sliceKind != .square)
        .help("Mover-relative rank: 1 is the side to move's back rank; squares are named as White sees the mover's board (R6).")
    }
}
