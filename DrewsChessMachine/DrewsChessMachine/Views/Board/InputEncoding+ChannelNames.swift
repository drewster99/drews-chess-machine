import Foundation

/// Per-plane names for the board / forward-pass visualizers and the weight
/// analyzer, read from the encoding's one per-plane table
/// (`InputEncoding.planes`).
///
/// These began as a standalone list hardcoded to the 30 planes of the default
/// architecture, then became three literal tables composed per encoding here.
/// Both drifted from `planeGroups`; reading the table makes the encoding the
/// single source of truth, so `count == planeCount` for every encoding and the
/// UI can never index past the end.
extension InputEncoding {

    /// Full human-readable name per plane. `count == planeCount`.
    var channelNames: [String] { planes.map(\.name) }

    /// Compact per-plane label for the strip thumbnails. `count == planeCount`.
    var shortChannelNames: [String] { planes.map(\.shortName) }

    /// snake_case per-plane labels for the weight-analysis stem detail
    /// (`NetworkWeightAnalyzer`), in that tool's historical vocabulary.
    /// `count == planeCount`.
    var analyzerPlaneLabels: [String] { planes.map(\.analyzerLabel) }
}
