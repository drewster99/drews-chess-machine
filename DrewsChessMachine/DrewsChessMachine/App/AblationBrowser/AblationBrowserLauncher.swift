import AppKit

/// Window ▸ Ablation Browser…: choose a run folder (default the app's
/// `Ablation` folder) and open a browser window on it.
enum AblationBrowserLauncher {
    static var runsFolder: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DrewsChessMachine/Ablation", isDirectory: true)
    }

    @MainActor
    static func openWindow() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.message = "Choose an --ablation-map run folder"
        panel.directoryURL = runsFolder
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        let controller = AblationBrowserWindowController(folder: folder)
        AblationBrowserWindowRegistry.shared.register(controller)
        controller.showWindow(nil)
    }
}
