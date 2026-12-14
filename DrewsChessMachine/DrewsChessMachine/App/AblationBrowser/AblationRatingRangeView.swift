import SwiftUI

/// The filter's rating range: "Full range" (no rating filter, ST6), each
/// 400-point band the run covers as a preset, or any range set in the range
/// editor's two handles.
struct AblationRatingRangeView: View {
    let filter: AblationPuzzleFilterModel
    @State private var editing = false

    var body: some View {
        Menu(Self.title(filter.filter.rating)) {
            Button("Full range (unrated puzzles kept)") { filter.filter.rating = .full }
            Section("Bands (unrated puzzles dropped)") {
                ForEach(filter.ratingBands, id: \.lowerBound) { band in
                    Button("\(band.lowerBound)-\(band.upperBound)") { filter.filter.rating = .bounded(band) }
                }
            }
            Button("Range…") { editing = true }
                .disabled(filter.ratingExtent == nil)
        }
        .frame(width: 170)
        .popover(isPresented: $editing) {
            AblationRatingRangeEditorView(filter: filter, editing: $editing)
        }
    }

    static func title(_ rating: AblationPuzzleFilter.RatingRange) -> String {
        switch rating {
        case .full: return "Rating: full range"
        case .bounded(let range): return "Rating: \(range.lowerBound)-\(range.upperBound)"
        }
    }
}
