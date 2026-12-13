import SwiftUI

/// Window ▸ Ablation Browser: one `--ablation-map` run folder.
struct AblationBrowserView: View {
    let model: AblationBrowserModel

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            AblationBrowserStateView(model: model)
        }
        .frame(minWidth: 900, minHeight: 600)
        .task { model.open() }
    }
}

/// Loading, failure, or the loaded run.
struct AblationBrowserStateView: View {
    let model: AblationBrowserModel

    var body: some View {
        switch model.state {
        case .loading:
            ProgressView("Reading \(model.folder.lastPathComponent)…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        case .failed(let message):
            Text(message)
                .padding()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        case .loaded(let run):
            AblationBrowserLoadedView(model: model, run: run)
        }
    }
}
