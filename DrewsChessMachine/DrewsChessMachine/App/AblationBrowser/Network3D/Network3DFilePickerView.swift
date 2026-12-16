import SwiftUI

/// The file (a…h) of a square slice.
struct Network3DFilePickerView: View {
    @Bindable var tab: Network3DTabModel

    /// Files by index, 0 = a.
    private static let files: [Int] = Array(0..<ChessNetwork.boardSize)

    var body: some View {
        Picker("Square", selection: $tab.sliceFile) {
            ForEach(Self.files, id: \.self) { (file: Int) in
                Text(String(AblationSpatialCut.fileLetters[file])).tag(file)
            }
        }
        .frame(width: 110)
    }
}
