import SwiftUI

/// Popover content for the About menu item / button. Describes the **actual**
/// built network's architecture (not the static default) plus a couple of live
/// values from the current `ChessMPSNetwork` instance (network ID, build time)
/// when one exists.
struct AboutPopoverContent: View {
    let network: ChessMPSNetwork?
    /// The champion's name, preset and file format; nil while its weights
    /// have no recorded origin.
    let nameplate: ModelNameplate?

    /// The architecture of the live network, or the current preset when none is
    /// built yet — so the popover reflects what was actually built.
    private var arch: NetworkArchitecture { network?.network.arch ?? .current }

    var body: some View {
        // The WHOLE popover scrolls (one outer ScrollView), not just the diagram.
        // The earlier design scrolled only the diagram inside a fixed-height VStack,
        // so the header/summary + the diagram's tail (the `Σ … params` line, pushed
        // lower by the feature-skip marker row) clipped past the screen with no way
        // to reach them. `maxHeight` caps the popover so it fits the screen and the
        // overflow scrolls; the width stays fixed.
        ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 12) {
                Text("About Drew's Chess Machine")
                    .font(.headline)
                Text("Forward pass through a ~\(parameterCountMillionsText) parameter convolutional network using MPSGraph on the GPU.")
                    .font(.callout)
                Divider()
                Text(arch.architectureSummary)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                Text("Parameters: \(parameterCountText)")
                    .font(.system(.callout, design: .monospaced))
                if let nameplate {
                    AboutNameplateRows(nameplate: nameplate)
                }
                if let net = network {
                    Text("Network ID: \(net.identifier?.description ?? "–")")
                        .font(.system(.callout, design: .monospaced))
                    Text("Build time: \(String(format: "%.1f ms", net.buildTimeMs))")
                        .font(.system(.callout, design: .monospaced))
                }
                Divider()
                // "What am I running" — same renderer as the Build-New-Model
                // draft pane, fed from the LIVE network's embedded config.
                // Scrolls sideways: an Engram branch column makes the
                // diagram wider than the popover.
                ScrollView(.horizontal) {
                    ArchitectureDiagramView(architecture: arch)
                        .padding(.vertical, 4)
                }
                .frame(maxWidth: .infinity)
            }
            .padding(16)
        }
        .frame(width: 540)
        .frame(maxHeight: 600)
    }

    /// Exact persistent-tensor count with thousands separators plus a
    /// rounded-millions tag, e.g. "4,917,971 (~4.9M)". From the live arch.
    private var parameterCountText: String {
        let count = arch.parameterCount
        let grouped = count.formatted(.number.grouping(.automatic))
        return "\(grouped) (~\(parameterCountMillionsText))"
    }

    /// Rounded-millions form of the live arch's parameter count, e.g. "4.9M".
    private var parameterCountMillionsText: String {
        String(format: "%.1fM", Double(arch.parameterCount) / 1_000_000)
    }
}
