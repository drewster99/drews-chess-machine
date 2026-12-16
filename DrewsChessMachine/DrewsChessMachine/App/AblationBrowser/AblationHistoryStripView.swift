import SwiftUI

/// A puzzle's right-move rank at every checkpoint of its history (A1), one
/// column per checkpoint in step order, in the Checkpoints tab's palette
/// (solved, top 5, worse ranks lighter).
struct AblationHistoryStripView: View {
    let ranks: [UInt8]
    let steps: [Int]

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Canvas { context, size in
                guard !ranks.isEmpty else { return }
                let width = size.width / CGFloat(ranks.count)
                for (column, rank) in ranks.enumerated() {
                    let (r, g, b) = AblationCheckpointPalette.rgb(rank: rank)
                    let rect = CGRect(x: CGFloat(column) * width, y: 0, width: max(width, 1), height: size.height)
                    context.fill(Path(rect), with: .color(Color(red: Double(r) / 255, green: Double(g) / 255, blue: Double(b) / 255)))
                }
            }
            .frame(height: 18)
            Text(Self.caption(steps: steps)).font(AblationBrowserStyle.caption).foregroundStyle(.secondary)
        }
        .opacity(ranks.isEmpty ? 0 : 1)
    }

    static func caption(steps: [Int]) -> String {
        guard let first = steps.first, let last = steps.last else { return "" }
        return "\(steps.count) checkpoints, \(AblationCardFormat.step(first)) to \(AblationCardFormat.step(last)) (evenly spaced, "
            + "not by step); blue = solved, amber = right move in the top 5"
    }
}
