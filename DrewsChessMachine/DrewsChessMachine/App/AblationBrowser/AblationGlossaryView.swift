import SwiftUI

/// The glossary sidebar: what each of the run's sites is, where it sits in
/// the model and what each intervention means there; the input site lists its
/// planes. Says why when the glossary could not be read, and shows the run's
/// provenance notes (index and analysis products).
struct AblationGlossaryView: View {
    let model: AblationBrowserModel

    var body: some View {
        let glossary: AblationRunGlossary? = model.glossary
        let status: String = glossary.map { $0.unavailableReason ?? "" } ?? "Reading the model file…"
        let notes: [String] = glossary?.runNotes ?? []
        let entries: [AblationSiteGlossaryEntry] = glossary?.entries ?? []
        let planes: [InputPlane] = glossary?.inputPlanes ?? []
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text("Glossary").font(AblationBrowserStyle.sectionTitle)
                Text(status).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
                AblationRunNotesView(notes: notes)
                ForEach(entries, id: \.site) { entry in
                    AblationGlossaryEntryView(entry: entry, inputPlanes: planes)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.trailing, 8)
        }
    }
}
