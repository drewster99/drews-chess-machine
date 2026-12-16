import AppKit
import MetalKit

/// The 3D view's `MTKView`: drawn on demand by `Network3DRenderer`, and the
/// source of the navigation gestures. A drag orbits, the scroll wheel and a
/// pinch zoom, and a click (a press released within a few points of where it
/// began) picks the element under the pointer.
final class Network3DMTKView: MTKView {
    /// Radians of orbit per point dragged.
    static let orbitPerPoint: Float = 0.006
    /// Points the pointer may move between press and release for a click.
    static let clickTolerance: CGFloat = 3

    var onOrbit: ((Float, Float) -> Void)?
    var onZoom: ((Float) -> Void)?
    /// A click, in drawable pixels (origin top-left, as the ID attachment).
    var onClick: ((Int, Int) -> Void)?
    var onAppearanceChange: ((NSAppearance) -> Void)?

    private var pressLocation: NSPoint?
    private var dragged = false

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        pressLocation = convert(event.locationInWindow, from: nil)
        dragged = false
    }

    override func mouseDragged(with event: NSEvent) {
        let location = convert(event.locationInWindow, from: nil)
        if let press = pressLocation, hypot(location.x - press.x, location.y - press.y) > Self.clickTolerance { dragged = true }
        guard dragged else { return }
        onOrbit?(-Float(event.deltaX) * Self.orbitPerPoint, Float(event.deltaY) * Self.orbitPerPoint)
    }

    override func mouseUp(with event: NSEvent) {
        defer { pressLocation = nil }
        guard !dragged else { return }
        let location = convert(event.locationInWindow, from: nil)
        guard let pixel = Self.drawablePixel(of: location, bounds: bounds, drawableSize: drawableSize, flipped: isFlipped) else { return }
        onClick?(pixel.x, pixel.y)
    }

    /// The drawable pixel (origin top-left, as the ID attachment) under
    /// `location` in a view of `bounds`; nil outside the view. AppKit's
    /// origin is bottom-left unless the view is flipped; the drawable is the
    /// bounds scaled by the backing scale.
    static func drawablePixel(of location: NSPoint, bounds: NSRect, drawableSize: CGSize, flipped: Bool) -> (x: Int, y: Int)? {
        guard bounds.width > 0, bounds.height > 0, drawableSize.width >= 1, drawableSize.height >= 1 else { return nil }
        let fromLeft = (location.x - bounds.minX) / bounds.width
        let fromTop = flipped ? (location.y - bounds.minY) / bounds.height : (bounds.maxY - location.y) / bounds.height
        guard (0..<1).contains(fromLeft), (0..<1).contains(fromTop) else { return nil }
        return (Int(fromLeft * drawableSize.width), Int(fromTop * drawableSize.height))
    }

    override func scrollWheel(with event: NSEvent) {
        let delta = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY * 0.01 : event.scrollingDeltaY * 0.1
        onZoom?(Float(exp(-delta)))
    }

    override func magnify(with event: NSEvent) {
        onZoom?(Float(1 / max(0.1, 1 + event.magnification)))
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        onAppearanceChange?(effectiveAppearance)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window != nil { onAppearanceChange?(effectiveAppearance) }
    }
}
