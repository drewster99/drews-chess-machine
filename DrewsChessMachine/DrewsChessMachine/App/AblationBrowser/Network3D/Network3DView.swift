import MetalKit
import SwiftUI

/// The `MTKView` host of the 3D tab: draws through the tab's renderer and
/// sends the view's gestures and appearance to the tab model. Until the scene
/// is laid out (`renderer` nil) the view is empty; the tab shows its status
/// over it.
struct Network3DView: NSViewRepresentable {
    let tab: Network3DTabModel
    let renderer: Network3DRenderer?

    func makeNSView(context: Context) -> Network3DMTKView {
        let view = Network3DMTKView(frame: .zero, device: nil)
        view.colorPixelFormat = Network3DRenderer.colourFormat
        view.depthStencilPixelFormat = Network3DRenderer.depthFormat
        // Drawn only on a change: the GPU is shared with training runs.
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.onOrbit = { [weak tab] azimuth, elevation in tab?.orbit(azimuth: azimuth, elevation: elevation) }
        view.onZoom = { [weak tab] factor in tab?.zoom(by: factor) }
        view.onClick = { [weak tab] x, y in tab?.clicked(x: x, y: y) }
        view.onAppearanceChange = { [weak tab] appearance in tab?.appearanceChanged(appearance) }
        return view
    }

    func updateNSView(_ view: Network3DMTKView, context: Context) {
        guard let renderer, view.delegate !== renderer else { return }
        view.device = renderer.device
        view.delegate = renderer
        renderer.view = view
        tab.appearanceChanged(view.effectiveAppearance)
        renderer.redraw()
    }
}
