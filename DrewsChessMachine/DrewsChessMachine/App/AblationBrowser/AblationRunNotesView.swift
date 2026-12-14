import SwiftUI

/// The run's provenance notes (`AblationRunGlossary.runNotes`), in the cost
/// color: what the reader must know before trusting a breakdown or a mean.
struct AblationRunNotesView: View {
    let notes: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(notes, id: \.self) { note in
                Text(note).font(AblationBrowserStyle.caption).foregroundStyle(AblationBrowserStyle.cost)
            }
        }
    }
}
