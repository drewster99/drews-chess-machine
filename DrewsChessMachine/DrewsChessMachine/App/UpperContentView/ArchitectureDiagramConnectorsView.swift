import SwiftUI

/// Every connector of a structure diagram in one `Canvas`: straight segments
/// through the layout's points, dashed where the role says so, and the
/// layout's arrowhead filled where it gives one.
struct ArchitectureDiagramConnectorsView: View {
    let connectors: [ArchitectureLayout.Connector]

    var body: some View {
        Canvas { context, _ in
            for connector in connectors where connector.points.count >= 2 {
                let color = GraphicsContext.Shading.color(ArchitectureDiagramStyle.connectorColor(connector.role))
                context.stroke(Path { $0.addLines(connector.points) }, with: color,
                               style: ArchitectureDiagramStyle.connectorStroke(connector.role))
                // `addLines` on an empty arrowhead starts no subpath, and
                // closing none would log a Core Graphics error.
                if !connector.arrowhead.isEmpty {
                    context.fill(Path { $0.addLines(connector.arrowhead); $0.closeSubpath() }, with: color)
                }
            }
        }
    }
}
