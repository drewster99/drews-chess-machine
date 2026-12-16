import SwiftUI

/// The 3D tab's notes (sites not drawn, statistics not read, the filter's
/// state), scrolled inside a bounded height so a long list never pushes the
/// scene off screen. Notes are unique (`Network3DTabModel`), so each is its
/// own identity.
struct Network3DNotesView: View {
    let notes: [String]

    /// The notes' height before they scroll.
    static let maximumHeight: CGFloat = 90

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(notes, id: \.self) { note in
                    Text(note).foregroundStyle(AblationBrowserStyle.unavailable)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .frame(maxHeight: notes.isEmpty ? 0 : Self.maximumHeight)
    }
}
