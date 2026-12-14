import SwiftUI

/// One bar of the theme profile: `count` out of `largest`, growing left
/// (lost) or right (gained) from the bar's inner edge.
struct AblationProfileBarView: View {
    let count: Int
    let largest: Int
    let color: Color
    let growsLeft: Bool

    static let width: CGFloat = 70

    var body: some View {
        HStack(spacing: 0) {
            Spacer(minLength: 0)
                .frame(width: growsLeft ? Self.width * (1 - CGFloat(count) / CGFloat(largest)) : 0)
            Rectangle()
                .fill(color)
                .frame(width: Self.width * CGFloat(count) / CGFloat(largest), height: 8)
            Spacer(minLength: 0)
        }
        .frame(width: Self.width, alignment: growsLeft ? .trailing : .leading)
    }
}
