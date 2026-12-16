import SwiftUI

/// The colored squares of one saliency map, board order (row 0 = rank 8),
/// drawn over a board of the same size.
struct AblationSaliencyOverlayView: View {
    let values: [Double?]

    var body: some View {
        let scale = values.compactMap { $0.map(abs) }.max() ?? 0
        Canvas { context, size in
            let side = min(size.width, size.height) / 8
            for square in 0..<min(64, values.count) {
                let rect = CGRect(x: CGFloat(square % 8) * side, y: CGFloat(square / 8) * side, width: side, height: side)
                context.fill(Path(rect), with: .color(AblationBrowserStyle.color(forSaliency: values[square], scale: scale)))
            }
        }
        .allowsHitTesting(false)
    }
}
