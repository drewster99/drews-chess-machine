import XCTest
@testable import DrewsChessMachine

/// The Ablation Browser's one overlay model (`AblationOverlayState`, plan R3):
/// every overlay closes on Escape, a click outside it, its close button, and
/// selecting another cell — the four paths the report's tip lacked.
final class AblationOverlayStateTests: XCTestCase {

    private static let popover = AblationOverlayState.Overlay(kind: .cellPopover, anchor: "block1.branch.ch011|fork")

    private func opened() -> AblationOverlayState {
        var state = AblationOverlayState()
        state.open(Self.popover)
        XCTAssertEqual(state.overlay, Self.popover)
        return state
    }

    /// Protects: Escape closes an open overlay.
    /// Fails if: Escape leaves it open (the report tip's sticking bug).
    func testEscapeCloses() {
        var state = opened()
        state.escapePressed()
        XCTAssertNil(state.overlay)
        XCTAssertEqual(state.lastDismissal, .escape)
    }

    /// Protects: a click outside closes; a click inside (on the overlay's
    /// own content) keeps it.
    /// Fails if: any click closes it (it could never be used), or an
    /// outside click does not.
    func testAClickOutsideClosesAndAClickInsideKeeps() {
        var state = opened()
        state.clicked(insideOverlay: true)
        XCTAssertEqual(state.overlay, Self.popover)
        state.clicked(insideOverlay: false)
        XCTAssertNil(state.overlay)
        XCTAssertEqual(state.lastDismissal, .clickOutside)
    }

    /// Protects: the close button closes.
    /// Fails if: the button's action does nothing.
    func testTheCloseButtonCloses() {
        var state = opened()
        state.closeButtonPressed()
        XCTAssertNil(state.overlay)
        XCTAssertEqual(state.lastDismissal, .closeButton)
    }

    /// Protects: selecting another cell closes an overlay that belongs to
    /// the old one; reselecting the same cell keeps it.
    /// Fails if: an overlay outlives a change of cell, describing the wrong
    /// cell.
    func testSelectingAnotherCellCloses() {
        var state = opened()
        state.cellSelected(Self.popover.anchor)
        XCTAssertEqual(state.overlay, Self.popover)
        state.cellSelected("block1.branch.ch012|fork")
        XCTAssertNil(state.overlay)
        XCTAssertEqual(state.lastDismissal, .anotherCellSelected)
    }

    /// Protects: a close with nothing open records no dismissal.
    /// Fails if: a stray Escape overwrites how the last overlay closed.
    func testClosingNothingRecordsNothing() {
        var state = opened()
        state.closeButtonPressed()
        state.escapePressed()
        XCTAssertEqual(state.lastDismissal, .closeButton)
    }

    /// Protects: a hover preview opens on hover and closes when the hover
    /// ends, but never replaces a pinned popover (a hover over another
    /// theme while a cell is pinned leaves the pin).
    /// Fails if: hovering closes the pinned cell's popover, or a preview
    /// outlives its hover.
    func testAHoverPreviewNeverReplacesAPinnedOverlay() {
        var state = AblationOverlayState()
        state.hoverBegan("theme|tag|fork")
        XCTAssertEqual(state.overlay?.kind, .hoverPreview)
        state.hoverBegan("theme|tag|pin")
        XCTAssertEqual(state.overlay?.anchor, "theme|tag|pin", "a preview follows the pointer")
        state.hoverEnded()
        XCTAssertNil(state.overlay)
        XCTAssertEqual(state.lastDismissal, .hoverEnded)

        var pinned = opened()
        pinned.hoverBegan("theme|tag|pin")
        XCTAssertEqual(pinned.overlay, Self.popover)
        pinned.hoverEnded()
        XCTAssertEqual(pinned.overlay, Self.popover, "the end of a hover does not close a pinned overlay")
    }
}
