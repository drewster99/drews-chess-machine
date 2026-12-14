import SwiftUI

/// Escape closes the browser's open overlay (R3: a pinned popover or a hover
/// preview): an invisible button holding the window's cancel shortcut,
/// enabled only while an overlay is open, so Escape keeps its usual meaning
/// otherwise.
struct AblationEscapeShortcutView: View {
    let model: AblationBrowserModel

    var body: some View {
        Button("Close overlay") { model.escapePressed() }
            .keyboardShortcut(.cancelAction)
            .frame(width: 0, height: 0)
            .opacity(0)
            .disabled(model.overlay.overlay == nil)
            .accessibilityHidden(true)
    }
}
