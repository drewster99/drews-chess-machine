import SwiftUI

/// The rating range's two handles (lowest and highest rating kept), over the
/// run's rating extent; Apply sets the filter's range.
struct AblationRatingRangeEditorView: View {
    let filter: AblationPuzzleFilterModel
    @Binding var editing: Bool
    @State private var low = 0.0
    @State private var high = 0.0

    var body: some View {
        let extent = filter.ratingExtent ?? 0...0
        VStack(alignment: .leading, spacing: 8) {
            Text("Ratings \(Int(low.rounded()))-\(Int(high.rounded()))").font(AblationBrowserStyle.numbers)
            Slider(value: $low, in: Double(extent.lowerBound)...Double(extent.upperBound)) { Text("Lowest") }
            Slider(value: $high, in: Double(extent.lowerBound)...Double(extent.upperBound)) { Text("Highest") }
            HStack {
                Button("Cancel") { editing = false }
                Button("Apply") {
                    filter.filter.rating = Self.range(low: low, high: high, extent: extent)
                    editing = false
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding()
        .frame(width: 320)
        .onAppear {
            low = Double(extent.lowerBound)
            high = Double(extent.upperBound)
            if case .bounded(let range) = filter.filter.rating {
                low = Double(range.lowerBound)
                high = Double(range.upperBound)
            }
        }
    }

    /// The handles as a range. Both at the run's extremes is "full range"
    /// (ST6: no rating filter, unrated puzzles kept); anything narrower is
    /// bounded and drops unrated puzzles.
    static func range(low: Double, high: Double, extent: ClosedRange<Int>) -> AblationPuzzleFilter.RatingRange {
        let lower = Int(min(low, high).rounded()), upper = Int(max(low, high).rounded())
        if lower <= extent.lowerBound, upper >= extent.upperBound { return .full }
        return .bounded(lower...upper)
    }
}
