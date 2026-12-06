import SwiftUI

/// One text line of a structure-diagram box. Shrinks rather than overflowing
/// its box (the layout sizes boxes from fixed metrics).
struct ArchitectureDiagramLineView: View {
    let line: ArchitectureDescription.Line
    let role: ArchitectureLayout.BoxRole

    var body: some View {
        Text(line.text)
            .font(ArchitectureDiagramStyle.font(line.style, role: role))
            .monospacedDigit()
            .foregroundStyle(ArchitectureDiagramStyle.textColor(line.style))
            .lineLimit(1)
            .minimumScaleFactor(0.6)
            .help(ArchitectureDiagramStyle.helpText(line))
            .frame(maxWidth: .infinity, alignment: ArchitectureDiagramStyle.lineAlignment(role))
            .frame(height: ArchitectureLayout.Metrics.lineHeight)
    }
}
