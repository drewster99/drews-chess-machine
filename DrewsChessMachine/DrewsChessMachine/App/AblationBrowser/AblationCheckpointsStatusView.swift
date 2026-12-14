import SwiftUI

/// What the Checkpoints tab holds: nothing yet, loading, the history's size,
/// or why it could not be read.
struct AblationCheckpointsStatusView: View {
    let model: AblationCheckpointHistoryModel

    var body: some View {
        Text(Self.text(model))
            .font(AblationBrowserStyle.caption)
            .foregroundStyle(.secondary)
    }

    @MainActor
    static func text(_ model: AblationCheckpointHistoryModel) -> String {
        switch model.state {
        case .empty: return "No history open. A history is a --checkpoint-history output folder."
        case .loading: return "Reading…"
        case .failed(let reason): return reason
        case .loaded(let history):
            let first = history.steps.first.map(String.init) ?? "-", last = history.steps.last.map(String.init) ?? "-"
            return "\(history.folder.lastPathComponent): \(history.puzzles.count) puzzles × \(history.steps.count) checkpoints "
                + "(steps \(first)…\(last)); \(model.rows.count) rows shown. Columns are placed by trainer step. "
                + (model.hovered ?? "Point at the raster to name a puzzle and checkpoint.")
        }
    }
}
