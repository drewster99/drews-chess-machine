import SwiftUI

/// A picker over every case of an Engram token enum (feature set, hash
/// algorithm, gate, storage, …), each shown by the token the architecture
/// JSON writes, so the editor and a file name the same choice the same way.
struct EngramTokenPicker<Token: CaseIterable & Hashable & RawRepresentable>: View
where Token.RawValue == String, Token.AllCases: RandomAccessCollection {
    let title: String
    @Binding var selection: Token

    var body: some View {
        Picker(title, selection: $selection) {
            ForEach(Array(Token.allCases), id: \.self) { token in
                Text(token.rawValue).tag(token)
            }
        }
    }
}
