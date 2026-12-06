import SwiftUI

/// A structure-diagram box's fill and outline: a capsule for a one-line
/// marker, a rounded rectangle otherwise (the total line's colors are clear).
struct ArchitectureDiagramBoxOutline: View {
    let role: ArchitectureLayout.BoxRole

    var body: some View {
        RoundedRectangle(cornerRadius: ArchitectureDiagramStyle.cornerRadius(role))
            .fill(ArchitectureDiagramStyle.fill(role))
            .overlay(
                RoundedRectangle(cornerRadius: ArchitectureDiagramStyle.cornerRadius(role))
                    .strokeBorder(ArchitectureDiagramStyle.stroke(role))
            )
    }
}
