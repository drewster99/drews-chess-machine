import SwiftUI

/// The cells of one heat strip, drawn on a canvas (a site has up to a few
/// hundred units × 13 categories); a tap reports the column. `filterRow`,
/// when given, is drawn first and taller: each unit's change in solve rate
/// on the filtered puzzles.
struct AblationHeatCanvasView: View {
    let run: AblationRun
    let passes: [AblationRun.Pass]
    let filterRow: [Double?]?
    let selectedPassID: String?
    let onSelect: (Int) -> Void

    /// Category rows the filter row spans.
    static let filterRowSpan = 2

    var body: some View {
        let deltas = passes.map { run.categoryDeltas(of: $0) }
        GeometryReader { geometry in
            Canvas { context, size in
                guard !passes.isEmpty else { return }
                let width = size.width / CGFloat(passes.count)
                let span = filterRow == nil ? 0 : Self.filterRowSpan
                let height = size.height / CGFloat(max(run.categories.count + span, 1))
                for (column, row) in deltas.enumerated() {
                    if let filterRow {
                        let rect = CGRect(x: CGFloat(column) * width, y: 0, width: width, height: height * CGFloat(span) - 1)
                        context.fill(Path(rect), with: .color(AblationBrowserStyle.color(forDelta: filterRow[column])))
                    }
                    for (r, delta) in row.enumerated() {
                        let rect = CGRect(x: CGFloat(column) * width, y: CGFloat(r + span) * height, width: width, height: height)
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
