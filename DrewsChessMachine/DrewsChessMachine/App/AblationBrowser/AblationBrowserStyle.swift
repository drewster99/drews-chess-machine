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
    /// How much a downstream unit moves when a unit is removed (R8): its own
    /// hue, never cost or gain's (the change has no sign).
    static let propagation = Color(nsColor: .systemIndigo)
    /// Saliency (A6): a square that supports the solution against the
    /// rival, and one that opposes it — their own pair, never cost and
    /// gain's (saliency is not an ablation's change in solves).
    static let saliencySupport = Color(nsColor: .systemGreen)
    static let saliencyOppose = Color(nsColor: .systemPink)
    /// Behind an open card (A11): the browser dimmed; a click there is a
    /// click outside the card.
    static let cardBackdrop = Color(nsColor: .shadowColor).opacity(0.35)
    static let cardBackground = Color(nsColor: .windowBackgroundColor)
    /// A field without a producer (A11 cards).
    static let unavailable = Color(nsColor: .secondaryLabelColor)
    /// A constant downstream unit (|Δ| shown absolute, not per σ).
    static let propagationConstant = Color(nsColor: .systemGray)
    /// Mean |Δ| / σ at full color: a change as large as the unit's own spread.
    static let propagationFullScale = 1.0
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

    /// A saliency square's color, full at `scale` (> 0, the map's largest
    /// |value|); nil (not measured) is clear.
    static func color(forSaliency value: Double?, scale: Double) -> Color {
        guard let value, value != 0, scale > 0 else { return .clear }
        let strength = min(1, abs(value) / scale).squareRoot()
        return (value > 0 ? saliencySupport : saliencyOppose).opacity(0.10 + 0.70 * strength)
    }

    /// The propagation heat map's color of one downstream unit.
    static func color(forPropagation magnitude: Double, constant: Bool) -> Color {
        guard magnitude.isFinite, magnitude > 0 else { return .clear }
        let strength = min(1, magnitude / propagationFullScale).squareRoot()
        return (constant ? propagationConstant : propagation).opacity(0.08 + 0.92 * strength)
    }
}
