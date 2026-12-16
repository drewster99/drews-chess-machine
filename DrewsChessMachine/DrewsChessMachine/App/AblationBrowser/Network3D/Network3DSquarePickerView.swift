import SwiftUI

/// The square a square slice shows: file and mover-relative rank (enabled
/// for a square slice).
struct Network3DSquarePickerView: View {
    @Bindable var tab: Network3DTabModel

    /// Files a…h by index, and mover-relative ranks 1…8.
    private static let files: [Int] = Array(0..<ChessNetwork.boardSize)
    private static let ranks: [Int] = Array(1...ChessNetwork.boardSize)

    var body: some View {
        HStack(spacing: 4) {
            Picker("Square", selection: $tab.sliceFile) {
                ForEach(Self.files, id: \.self) { (file: Int) in
                    Text(String(AblationSpatialCut.fileLetters[file])).tag(file)
                }
            }
            .frame(width: 110)
            Picker("Rank", selection: $tab.sliceRank) {
                ForEach(Self.ranks, id: \.self) { (rank: Int) in
                    Text(String(rank)).tag(rank)
                }
            }
            .labelsHidden()
            .frame(width: 60)
        }
        .disabled(tab.sliceKind != .square)
        .help("Mover-relative rank: 1 is the side to move's back rank; squares are named as White sees the mover's board (R6).")
    }
}
