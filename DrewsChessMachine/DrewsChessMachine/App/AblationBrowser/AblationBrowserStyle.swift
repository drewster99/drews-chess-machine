import SwiftUI

/// The Ablation Browser's colors and fonts, in one place. Cost and gain use
/// the system's orange and blue, which adapt to light and dark; the neutral
/// is the window's separator tone.
enum AblationBrowserStyle {
    static let cost = Color(nsColor: .systemOrange)
    static let gain = Color(nsColor: .systemBlue)
    static let neutral = Color(nsColor: .quaternaryLabelColor)
    static let selection = Color(nsColor: .labelColor)
    /// Correlated and anticorrelated units in the similarity views (R2):
    /// their own pair, never cost and gain's.
    static let similarNS = NSColor.systemTeal
    static let dissimilarNS = NSColor.systemPurple
    static let similar = Color(nsColor: similarNS)
    static let dissimilar = Color(nsColor: dissimilarNS)
    /// |change in solve rate| at full color.
    static let fullScale = 0.20

    static let title = Font.system(.title2, design: .default).weight(.semibold)
    static let sectionTitle = Font.headline
    static let caption = Font.caption
    static let numbers = Font.system(.callout, design: .monospaced)

    /// A share at full color in the theme grids (lost or gained / theme size).
    static let fullShare = 0.10

    /// A theme-grid cell's color: the share of the theme's puzzles lost
    /// (cost) or gained (gain); nil (no puzzles) is clear.
    static func color(forShare share: Double?, gains: Bool) -> Color {
        guard let share else { return .clear }
        let strength = min(1, share / fullShare).squareRoot()
        return (gains ? gain : cost).opacity(0.06 + 0.94 * strength)
    }

    /// The heat-map color of a change in solve rate (nil: no puzzles).
    static func color(forDelta delta: Double?) -> Color {
        color(forDelta: delta, fullScale: fullScale)
    }

    /// The same color with full color at `scale` (> 0): R6's board view,
    /// whose single-rank and single-square changes are far below a whole
    /// channel's, scales to the largest change it shows.
    static func color(forDelta delta: Double?, fullScale scale: Double) -> Color {
        guard let delta else { return .clear }
        let strength = min(1, abs(delta) / scale).squareRoot()
        return (delta < 0 ? cost : gain).opacity(0.12 + 0.88 * strength)
    }
}
