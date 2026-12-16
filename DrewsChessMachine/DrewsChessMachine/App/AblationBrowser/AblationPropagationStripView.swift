import SwiftUI

/// The cells of one propagation row on a canvas; a tap reports the unit.
struct AblationPropagationStripView: View {
    let row: AblationPropagationModel.HeatRow
    let onSelect: (Int) -> Void

    var body: some View {
        GeometryReader { geometry in
            Canvas { context, size in
                guard !row.magnitudes.isEmpty else { return }
                let width = size.width / CGFloat(row.magnitudes.count)
                for (unit, magnitude) in row.magnitudes.enumerated() {
                    let rect = CGRect(x: CGFloat(unit) * width, y: 0, width: width, height: size.height)
                    let color = AblationBrowserStyle.color(forPropagation: magnitude, constant: row.constant[unit])
                    context.fill(Path(rect), with: .color(color))
                }
            }
            .contentShape(Rectangle())
            .onTapGesture { location in
                guard !row.magnitudes.isEmpty else { return }
                let unit = Int(location.x / geometry.size.width * CGFloat(row.magnitudes.count))
                onSelect(min(max(unit, 0), row.magnitudes.count - 1))
            }
        }
    }
}
