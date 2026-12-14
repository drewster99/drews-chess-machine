import SwiftUI

/// What the filter is doing: the index loading (and its time), a recompute
/// running, the last recompute's time and the puzzles kept.
struct AblationFilterStatusView: View {
    let filter: AblationPuzzleFilterModel

    var body: some View {
        Text(Self.status(filter))
            .font(AblationBrowserStyle.caption)
            .foregroundStyle(.secondary)
            .lineLimit(2)
    }

    static func status(_ filter: AblationPuzzleFilterModel) -> String {
        switch filter.indexState {
        case .notLoaded: return filter.filter.keepsEverything ? "every puzzle" : "loading the index…"
        case .loading: return "loading the index…"
        case .failed(let reason): return reason
        case .loaded:
            var parts: [String] = []
            if let seconds = filter.indexLoadSeconds { parts.append(String(format: "index loaded in %.2f s", seconds)) }
            if filter.computing {
                parts.append("computing…")
            } else if let result = filter.result {
                parts.append("\(result.puzzles) puzzles kept")
                if result.unratedDropped > 0 { parts.append("\(result.unratedDropped) unrated dropped") }
                if let publish = filter.publishSeconds { parts.append(String(format: "recomputed in %.0f ms", publish * 1000)) }
            }
            if let failure = filter.failure { parts.append(failure) }
            return parts.joined(separator: " · ")
        }
    }
}
