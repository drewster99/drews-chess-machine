import Foundation

/// Which overlay the Ablation Browser shows, and the one set of rules that
/// closes it (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, R3).
///
/// The HTML report's tip once hid only when the pointer left the canvas, so
/// it stuck after scrolling, touch, or leaving through another element. Every
/// overlay the browser adds (a heat-cell popover, a filter's hover preview,
/// a card) is opened and closed only through this type, so each closes on the
/// same four paths: Escape, a click outside it, its close button, and
/// selecting another cell. `scripts/dcm_ablation_report.py`'s tip follows the
/// same four rules.
struct AblationOverlayState: Equatable, Sendable {
    enum Kind: Equatable, Sendable {
        /// A heat-map cell's puzzle-type popover.
        case cellPopover
        /// A puzzle filter's hover preview.
        case hoverPreview
        /// A unit, puzzle or position card.
        case card
    }

    struct Overlay: Equatable, Sendable {
        let kind: Kind
        /// The cell (or row) the overlay belongs to.
        let anchor: String
    }

    /// How the last overlay closed.
    enum Dismissal: Equatable, Sendable {
        case escape
        case clickOutside
        case closeButton
        case anotherCellSelected
    }

    private(set) var overlay: Overlay?
    private(set) var lastDismissal: Dismissal?

    /// Shows `overlay`, replacing any open one.
    mutating func open(_ overlay: Overlay) {
        self.overlay = overlay
    }

    mutating func escapePressed() { close(.escape) }

    mutating func closeButtonPressed() { close(.closeButton) }

    /// A click anywhere: inside the open overlay it stays, outside it closes.
    mutating func clicked(insideOverlay: Bool) {
        guard !insideOverlay else { return }
        close(.clickOutside)
    }

    /// A cell was selected: an overlay belonging to another cell closes.
    mutating func cellSelected(_ anchor: String) {
        guard let overlay, overlay.anchor != anchor else { return }
        close(.anotherCellSelected)
    }

    private mutating func close(_ dismissal: Dismissal) {
        guard overlay != nil else { return }
        overlay = nil
        lastDismissal = dismissal
    }
}
