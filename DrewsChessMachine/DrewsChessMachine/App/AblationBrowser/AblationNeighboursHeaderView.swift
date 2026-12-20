import SwiftUI

/// The neighbours section's title, its raw / residualized choice, and the
/// similarity file's state.
struct AblationNeighboursHeaderView: View {
    @Bindable var similarity: AblationSimilarityModel

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Similar units").font(AblationBrowserStyle.sectionTitle)
                Picker("", selection: $similarity.residualized) {
                    Text("Residualized r").tag(true)
                    Text("Raw r").tag(false)
                }
                .pickerStyle(.segmented)
                .frame(width: 220)
            }
            Text(AblationNeighboursHeaderView.caption(similarity))
                .font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
    }

    /// The selection's note (else the file's state), followed by how the
    /// file's records were checked when that was weaker than the writer's own
    /// list, so a file read without the model is never shown unlabeled.
    static func caption(_ similarity: AblationSimilarityModel) -> String {
        [similarity.selectionNote ?? status(similarity.state), similarity.recordCheckNote]
            .compactMap { $0 }.joined(separator: " · ")
    }

    static func status(_ state: AblationSimilarityModel.State) -> String {
        switch state {
        case .empty, .loaded: return "unit · r · percentile among random pairs · tag-profile r"
        case .loading: return "Reading the similarity file…"
        case .failed(let reason): return reason
        }
    }
}
