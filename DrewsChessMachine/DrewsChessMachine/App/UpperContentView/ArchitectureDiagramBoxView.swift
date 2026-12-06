import SwiftUI

/// One box of the structure diagram at its layout size: its outline (by
/// role) and its lines, one per layout line height.
struct ArchitectureDiagramBoxView: View {
    let box: ArchitectureLayout.Box

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(box.lines.enumerated()), id: \.offset) { entry in
                ArchitectureDiagramLineView(line: entry.element, role: box.role)
            }
        }
        .padding(.horizontal, ArchitectureLayout.Metrics.horizontalPadding)
        .frame(width: box.frame.width, height: box.frame.height)
        .background(ArchitectureDiagramBoxOutline(role: box.role))
    }
}
