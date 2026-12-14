import SwiftUI

/// A live pass's result: the right move's rank and the top moves intact and
/// with the unit removed, and any note (another build, means used, a live
/// intact row differing from the stored one).
struct AblationLivePassResultView: View {
    let live: AblationBrowserModel.LiveState

    var body: some View {
        Text(Self.describe(live))
            .font(AblationBrowserStyle.caption)
            .textSelection(.enabled)
    }

    static func describe(_ live: AblationBrowserModel.LiveState) -> String {
        switch live {
        case .idle: return ""
        case .running: return "Running the live pass…"
        case .failed(let reason): return reason
        case .done(let result):
            var lines = [
                "Intact: rank \(result.intact.rank) · " + AblationExemplarBoardView.describe(result.intact.top),
                "Removed: rank \(result.ablated.rank) · " + AblationExemplarBoardView.describe(result.ablated.top),
            ]
            if let build = result.runBuildDiffers { lines.append("Note: the run was made by build \(build); this is build \(BuildInfo.buildNumber).") }
            if let means = result.meansSource { lines.append("Means: \(means).") }
            if let difference = result.intactDifference { lines.append("Note: \(difference).") }
            if let replay = result.replayNote { lines.append("Note: \(replay).") }
            return lines.joined(separator: "\n")
        }
    }
}
