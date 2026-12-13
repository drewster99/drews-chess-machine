import AppKit
import SwiftUI

/// One Ablation Browser window over one run folder; kept alive by
/// `AblationBrowserWindowRegistry` until closed.
final class AblationBrowserWindowController: NSWindowController, NSWindowDelegate {
    @MainActor
    init(folder: URL) {
        let model = AblationBrowserModel(folder: folder)
        let hosting = NSHostingController(rootView: AblationBrowserView(model: model))
        let window = NSWindow(contentViewController: hosting)
        window.setContentSize(NSSize(width: 1200, height: 820))
        window.minSize = NSSize(width: 900, height: 600)
        window.title = "Ablation Browser — \(folder.lastPathComponent)"
        window.isReleasedWhenClosed = false
        window.center()
        super.init(window: window)
        window.delegate = self
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) not supported for AblationBrowserWindowController")
    }

    func windowWillClose(_ notification: Notification) {
        AblationBrowserWindowRegistry.shared.unregister(self)
    }
}
