import SwiftUI

/// The cluster heat map itself, magnified without smoothing; hovering names
/// the pair under the pointer.
struct AblationClusterImageView: View {
    let similarity: AblationSimilarityModel
    @Binding var caption: String?
    /// Screen points per channel.
    static let magnification: CGFloat = 4

    var body: some View {
        let side = CGFloat(similarity.clusterImage?.width ?? 1) * Self.magnification
        ScrollView([.vertical, .horizontal]) {
            Image(decorative: similarity.clusterImage ?? AblationCheckpointsRasterView.blank, scale: 1)
                .interpolation(.none)
                .resizable()
                .frame(width: side, height: side)
                .opacity(similarity.clusterImage == nil ? 0 : 1)
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let point):
                        caption = similarity.clusterCaption(at: CGPoint(x: point.x / Self.magnification, y: point.y / Self.magnification))
                    case .ended: caption = nil
                    }
                }
        }
    }
}
