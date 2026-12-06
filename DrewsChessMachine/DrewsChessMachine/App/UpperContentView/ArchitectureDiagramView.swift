import SwiftUI

/// Read-only, live-updating schematic of an ENTIRE network, rendered from a
/// (valid) `NetworkArchitecture`. Two call sites share this renderer: the
/// Build-New-Model draft ("what am I about to build") and the About
/// popover's current network ("what am I running").
///
/// It draws `ArchitectureLayout` — the geometry of `ArchitectureDescription`,
/// the same layout the `--model-structure-html` page draws as SVG
/// (`MODEL_STRUCTURE_VIEW_PLAN.md`) — and decides nothing itself but colors
/// and fonts (`ArchitectureDiagramStyle`). The trunk runs down the centre
/// (box width proportional to channels, so a width staircase is visible;
/// every box carries its parameter count), the heads sit side by side under
/// it, and each Engram branch sits to the right, joined at its add marker.
/// The layout is computed once, in `init`, not on every body evaluation.
struct ArchitectureDiagramView: View {
    private let outcome: Outcome

    private enum Outcome {
        case drawn(ArchitectureLayout)
        /// `validate()`'s refusal: nothing is drawn for an architecture that
        /// could not be built.
        case refused(String)
    }

    init(architecture: NetworkArchitecture) {
        do {
            outcome = .drawn(try ArchitectureLayout.make(for: architecture))
        } catch {
            outcome = .refused(String(describing: error))
        }
    }

    var body: some View {
        switch outcome {
        case .drawn(let layout):
            ArchitectureDiagramCanvasView(layout: layout)
                .frame(maxWidth: .infinity)
        case .refused(let reason):
            Label(reason, systemImage: "exclamationmark.triangle.fill")
                .font(ArchitectureDiagramStyle.refusalFont)
                .foregroundStyle(ArchitectureDiagramStyle.refusalColor)
        }
    }
}
