import SwiftUI

/// An `ArchitectureLayout` drawn at its own size: the connectors underneath,
/// then every box placed at its frame.
struct ArchitectureDiagramCanvasView: View {
    let layout: ArchitectureLayout

    var body: some View {
        ZStack(alignment: .topLeading) {
            ArchitectureDiagramConnectorsView(connectors: layout.connectors)
            ForEach(layout.boxes, id: \.id) { box in
                ArchitectureDiagramBoxView(box: box)
                    .position(x: box.frame.midX, y: box.frame.midY)
            }
        }
        .frame(width: layout.size.width, height: layout.size.height)
    }
}
