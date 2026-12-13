import SwiftUI

/// The cells of one heat strip, drawn on a canvas (a site has up to a few
/// hundred units × 13 categories); a tap reports the column.
struct AblationHeatCanvasView: View {
    let run: AblationRun
    let passes: [AblationRun.Pass]
    let selectedPassID: String?
    let onSelect: (Int) -> Void

    var body: some View {
        let deltas = passes.map { run.categoryDeltas(of: $0) }
        GeometryReader { geometry in
            Canvas { context, size in
                guard !passes.isEmpty else { return }
                let width = size.width / CGFloat(passes.count)
                let height = size.height / CGFloat(max(run.categories.count, 1))
                for (column, row) in deltas.enumerated() {
                    for (r, delta) in row.enumerated() {
                        let rect = CGRect(x: CGFloat(column) * width, y: CGFloat(r) * height, width: width, height: height)
                        context.fill(Path(rect), with: .color(AblationBrowserStyle.color(forDelta: delta)))
                    }
                    if passes[column].id == selectedPassID {
                        let outline = CGRect(x: CGFloat(column) * width, y: 0, width: max(width, 2), height: size.height)
                        context.stroke(Path(outline), with: .color(AblationBrowserStyle.selection), lineWidth: 1.5)
                    }
                }
            }
            .contentShape(Rectangle())
            .onTapGesture { location in
                guard !passes.isEmpty else { return }
                let column = Int(location.x / geometry.size.width * CGFloat(passes.count))
                onSelect(min(max(column, 0), passes.count - 1))
            }
        }
    }
}
