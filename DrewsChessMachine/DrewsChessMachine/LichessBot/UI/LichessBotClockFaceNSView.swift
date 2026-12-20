import AppKit

/// A player's clock face (`LichessBotClockFace`): the time and, while it
/// runs, its highlight, drawn by AppKit and redrawn by its own timer at each
/// moment its text changes (`LichessBotClockSchedule.nextDisplayChange`).
///
/// Why AppKit and not a SwiftUI `Text` in a `TimelineView`: every SwiftUI
/// update in the Lichess Bot window — even one confined to a fixed-size
/// frame, or to a separate `NSHostingView` nested in it — makes the window's
/// `NSHostingView` lay out the whole view tree again, and every section
/// (Overview's Record card with its panes and 200-row recent-games grid,
/// Settings) stays mounted so its state survives switching. Measured on a
/// stand-in window (four clocks at ten ticks a second over a mounted
/// 2,400-cell grid), a SwiftUI clock kept the main thread at ~100% CPU
/// whether plain, in a fixed frame, with the host's sizing options off, or
/// in its own hosting view; this view at ~3%. A redraw here marks only this
/// view's layer for display: no view-graph update and no layout pass.
///
/// Layout changes only when the text's size does (10:00 → 9:59, 0:10 →
/// 0:09.9, a new reading, running ↔ stopped), through
/// `invalidateIntrinsicContentSize` — a few times a game, not every tick.
@MainActor
final class LichessBotClockFaceNSView: NSView {
    /// What the face shows; a new value redraws at once and restarts the
    /// redraw timer from it.
    var schedule: LichessBotClockSchedule {
        didSet {
            guard schedule != oldValue else { return }
            refresh(now: Date())
        }
    }

    /// The time drawn now, and its text: the color is read from the same
    /// value, so red starts exactly with the tenths.
    private var shownRemaining: Int?
    private var shownText: String
    private var textSize: NSSize
    private var redrawTimer: Timer?

    /// Inset of the time within its running highlight
    /// (`LichessBotClockView.horizontalPadding`, which the tiles' labels
    /// line up with).
    private static let horizontalPadding = LichessBotClockView.horizontalPadding
    private static let verticalPadding: CGFloat = 2
    private static let highlightCornerRadius: CGFloat = 4
    /// The opacity of the running highlight's accent color.
    private static let highlightOpacity: CGFloat = 0.15
    /// The title 3 text style's size, monospaced like the old SwiftUI clock.
    private static let pointSize = NSFont.preferredFont(forTextStyle: .title3).pointSize
    private static let runningFont = NSFont.monospacedSystemFont(ofSize: pointSize, weight: .semibold)
    private static let stoppedFont = NSFont.monospacedSystemFont(ofSize: pointSize, weight: .regular)

    init(schedule: LichessBotClockSchedule) {
        self.schedule = schedule
        let remaining = schedule.remaining(at: Date())
        let text = LichessBotClockView.format(remaining)
        shownRemaining = remaining
        shownText = text
        textSize = Self.size(of: text, font: Self.font(isRunning: schedule.isRunning))
        super.init(frame: .zero)
        // Like a `.fixedSize()` text: never stretched, never clipped.
        for orientation in [NSLayoutConstraint.Orientation.horizontal, .vertical] {
            setContentHuggingPriority(.required, for: orientation)
            setContentCompressionResistancePriority(.required, for: orientation)
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    override var isFlipped: Bool { true }

    override var intrinsicContentSize: NSSize {
        let text = Self.laidOut(textSize)
        return NSSize(width: text.width + 2 * Self.horizontalPadding, height: text.height + 2 * Self.verticalPadding)
    }

    /// So a `.firstTextBaseline` row lines the time up with its labels.
    override var firstBaselineOffsetFromTop: CGFloat {
        Self.verticalPadding + font.ascender
    }

    override var lastBaselineOffsetFromBottom: CGFloat {
        intrinsicContentSize.height - firstBaselineOffsetFromTop
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        // Off screen (the window closed, the tile went away): no timer.
        refresh(now: Date())
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        // The semantic colors resolve differently in light and dark.
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        if schedule.isRunning {
            NSColor.controlAccentColor.withAlphaComponent(Self.highlightOpacity).setFill()
            NSBezierPath(roundedRect: bounds, xRadius: Self.highlightCornerRadius, yRadius: Self.highlightCornerRadius).fill()
        }
        let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: textColor]
        (shownText as NSString).draw(at: NSPoint(x: Self.horizontalPadding, y: Self.verticalPadding), withAttributes: attributes)
    }

    /// Show the time at `now`, and set the timer for its next change.
    /// Relays out only when the text's size changed.
    private func refresh(now: Date) {
        let remaining = schedule.remaining(at: now)
        let text = LichessBotClockView.format(remaining)
        let size = Self.size(of: text, font: font)
        // Compared as laid out (whole points), so a subpixel difference
        // never costs a layout pass.
        if Self.laidOut(size) != Self.laidOut(textSize) {
            textSize = size
            invalidateIntrinsicContentSize()
        }
        shownRemaining = remaining
        shownText = text
        // Also for an unchanged text: running ↔ stopped changes the
        // highlight and the weight.
        needsDisplay = true
        scheduleRedraw(after: now)
    }

    /// One one-shot timer at the next display change; none while off screen
    /// or once the text never changes again (stopped, at zero, no reading).
    private func scheduleRedraw(after now: Date) {
        redrawTimer?.invalidate()
        redrawTimer = nil
        guard window != nil, let next = schedule.nextDisplayChange(after: now) else { return }
        // A timer on the main run loop fires on the main thread. Never early,
        // so the text read at its fire date is already the new one.
        let timer = Timer(fire: next, interval: 0, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.refresh(now: Date())
            }
        }
        // `.common`, so the clock keeps counting while a scroll view tracks.
        RunLoop.main.add(timer, forMode: .common)
        redrawTimer = timer
    }

    private var font: NSFont {
        Self.font(isRunning: schedule.isRunning)
    }

    private var textColor: NSColor {
        guard let remaining = shownRemaining else { return .secondaryLabelColor }
        // Red exactly while the tenths show.
        return remaining < LichessBotClockSchedule.tenthsBelowMilliseconds ? .systemRed : .labelColor
    }

    private static func font(isRunning: Bool) -> NSFont {
        isRunning ? runningFont : stoppedFont
    }

    private static func laidOut(_ size: NSSize) -> NSSize {
        NSSize(width: ceil(size.width), height: ceil(size.height))
    }

    private static func size(of text: String, font: NSFont) -> NSSize {
        (text as NSString).size(withAttributes: [.font: font])
    }
}
