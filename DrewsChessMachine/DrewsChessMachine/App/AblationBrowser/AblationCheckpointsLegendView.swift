import SwiftUI

/// The raster's color key.
struct AblationCheckpointsLegendView: View {
    var body: some View {
        HStack(spacing: 12) {
            ForEach(AblationCheckpointPalette.legend, id: \.label) { entry in
                HStack(spacing: 4) {
                    Rectangle()
                        .fill(Self.color(rank: entry.rank))
                        .frame(width: 12, height: 12)
                    Text(entry.label).font(AblationBrowserStyle.caption)
                }
            }
        }
    }

    static func color(rank: UInt8) -> Color {
        let (r, g, b) = AblationCheckpointPalette.rgb(rank: rank)
        return Color(red: Double(r) / 255, green: Double(g) / 255, blue: Double(b) / 255)
    }
}
