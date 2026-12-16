import SwiftUI

/// One page of the raster: a row per puzzle, a column per checkpoint placed
/// by trainer step, drawn as one bitmap without smoothing.
struct AblationCheckpointsRasterView: View {
    let model: AblationCheckpointHistoryModel

    var body: some View {
        ScrollView([.vertical, .horizontal]) {
            Image(decorative: model.image ?? AblationCheckpointsRasterView.blank, scale: 1)
                .interpolation(.none)
                .resizable()
                .frame(width: CGFloat(model.image?.width ?? 1), height: CGFloat(model.image?.height ?? 1))
                .opacity(model.image == nil ? 0 : 1)
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let point): model.hover(at: point)
                    case .ended: model.hover(at: nil)
                    }
                }
                // A click names a row by its point, which a Button cannot give.
                .gesture(SpatialTapGesture().onEnded { model.pin(at: $0.location) })
        }
    }

    /// A one-pixel image held while no page is drawn, so the view keeps its
    /// identity whether or not a page exists.
    static let blank: CGImage = {
        let context = CGContext(data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let image = context?.makeImage() else { preconditionFailure("a 1×1 bitmap context always makes an image") }
        return image
    }()
}
