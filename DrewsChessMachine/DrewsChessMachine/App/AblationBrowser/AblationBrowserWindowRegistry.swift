import Foundation

/// Holds the open Ablation Browser windows' controllers (a window controller
/// nothing references is released and its window closes).
@MainActor
final class AblationBrowserWindowRegistry {
    static let shared = AblationBrowserWindowRegistry()
    private var controllers: [AblationBrowserWindowController] = []

    private init() {}

    func register(_ controller: AblationBrowserWindowController) {
        controllers.append(controller)
    }

    func unregister(_ controller: AblationBrowserWindowController) {
        controllers.removeAll { $0 === controller }
    }
}
