import AppKit
import SwiftUI

/// The other checkpoint's run folder (two checkpoints only).
struct AblationCompareOtherRunView: View {
    let compare: AblationCompareModel

    var body: some View {
        HStack {
            Button("Other checkpoint's run…") {
                let panel = NSOpenPanel()
                panel.canChooseDirectories = true
                panel.canChooseFiles = false
                panel.allowsMultipleSelection = false
                panel.directoryURL = AblationBrowserLauncher.runsFolder
                guard panel.runModal() == .OK, let folder = panel.url else { return }
                compare.otherRun = folder
            }
            Text(compare.otherRun?.lastPathComponent ?? "none chosen").font(AblationBrowserStyle.caption)
        }
        .disabled(compare.mode != .twoCheckpoints)
        .opacity(compare.mode == .twoCheckpoints ? 1 : 0.4)
    }
}
