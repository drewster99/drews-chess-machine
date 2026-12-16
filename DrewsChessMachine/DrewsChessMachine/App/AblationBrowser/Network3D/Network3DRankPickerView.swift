import SwiftUI

/// The mover-relative rank (1…8) of a square slice.
struct Network3DRankPickerView: View {
    @Bindable var tab: Network3DTabModel

    private static let ranks: [Int] = Array(1...ChessNetwork.boardSize)

    var body: some View {
        Picker("Rank", selection: $tab.sliceRank) {
            ForEach(Self.ranks, id: \.self) { (rank: Int) in
                Text(String(rank)).tag(rank)
            }
        }
        .labelsHidden()
        .frame(width: 60)
    }
}
