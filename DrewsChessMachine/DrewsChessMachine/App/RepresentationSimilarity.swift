import Foundation

/// A8, representation similarity (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// "A3 / A4 / A8"): debiased linear CKA between sites, the diagonal
/// (channel c against channel c) correlation, and channel matching across two
/// models, all from F3's Gram matrices.
///
/// **Rows.** Sites with squares are compared on (position, square) rows;
/// `value.fc1`, which has no square axis, on position rows against the other
/// site's per-channel board means (F3's position layout). **Across two
/// models** only a paired pass (`--activation-pair-stats`) holds the cross
/// products: two single-model statistics files share their folds but no
/// product between the models, so they are never combined here.
///
/// **Matching** (paired pass, the same site in both models): Pearson r
/// between every pair of kept channels on the **train** fold, channels with
/// σ below 1e-3 × the site's median σ left out; the Hungarian assignment
/// maximizing the summed train r; each matched pair's r then read on the
/// **test** fold, accepted at test r ≥ 0.5 (`acceptedTestCorrelation`), so a
/// match is not judged on the rows that chose it. The margin is the A
/// channel's best train r minus its second-best, whatever the assignment
/// chose.
enum RepresentationSimilarity {
    static let acceptedTestCorrelation = 0.5
    static let lowVarianceRelativeFloor = 1e-3

    /// The two row kinds of F3's layouts.
    enum RowKind: String, Codable, Sendable {
        case positionSquare = "position_square"
        case position
    }

    /// The columns of `site` in `layout` (its features and its norm), or nil
    /// when the layout leaves it out (a site without squares on (position,
    /// square) rows).
    static func columns(of site: String, in layout: ActivationFeatureLayout) -> DebiasedCKA.SiteColumns? {
        guard let features = layout.block(.site, site), let norm = layout.block(.norm, site) else { return nil }
        return DebiasedCKA.SiteColumns(features: Array(features.offset..<(features.offset + features.width)),
                                       norm: norm.offset)
    }

    /// The row kind two sites are compared on: (position, square) when both
    /// have squares, else positions.
    static func rowKind(_ a: ActivationStatsFile.SiteRef, _ b: ActivationStatsFile.SiteRef) -> RowKind {
        a.squares > 1 && b.squares > 1 ? .positionSquare : .position
    }

    struct CKAEntry: Codable, Equatable, Sendable {
        let a: String
        let b: String
        let rows: RowKind
        /// Nil when either site is constant over the rows.
        let cka: Double?
    }

    /// CKA of every pair in `pairs` (layout names) over `squareGram` /
    /// `positionGram` (the rows of whichever folds the caller combined).
    static func ckaEntries(pairs: [(ActivationStatsFile.SiteRef, ActivationStatsFile.SiteRef)],
                           squareLayout: ActivationFeatureLayout, squareGram: GramSums,
                           positionLayout: ActivationFeatureLayout, positionGram: GramSums) throws -> [CKAEntry] {
        try pairs.map { a, b in
            let kind = rowKind(a, b)
            let layout = kind == .positionSquare ? squareLayout : positionLayout
            let gram = kind == .positionSquare ? squareGram : positionGram
            guard let x = columns(of: a.name, in: layout), let y = columns(of: b.name, in: layout) else {
                throw ActivationStatistics.StatisticsError.shape("\(a.name) or \(b.name) is not in the \(kind.rawValue) layout")
            }
            return CKAEntry(a: a.name, b: b.name, rows: kind, cka: try DebiasedCKA.cka(gram, x, y))
        }
    }

    /// One matched channel pair.
    struct Match: Codable, Equatable, Sendable {
        let a: Int
        let b: Int
        let trainCorrelation: Double
        /// Nil when either channel is constant on the test fold (no
        /// correlation there; the match is not accepted).
        let testCorrelation: Double?
        /// The A channel's best minus its second-best train r over the kept
        /// B channels, whatever the assignment chose (nil with one kept B
        /// channel): how clearly its best partner stands out.
        let margin: Double?
        let accepted: Bool

        enum CodingKeys: String, CodingKey {
            case a, b, margin, accepted
            case trainCorrelation = "train_r"
            case testCorrelation = "test_r"
        }
    }

    struct Matching: Codable, Equatable, Sendable {
        let site: String
        let rows: RowKind
        let channelsA: Int
        let channelsB: Int
        /// Channels left out for low variance (σ < 1e-3 × median σ, or 0),
        /// on the train fold.
        let lowVarianceA: [Int]
        let lowVarianceB: [Int]
        /// r(c, c) on the test fold for every index both sites have and both
        /// kept (nil otherwise, or when constant on the test fold).
        let diagonalTestCorrelation: [Double?]
        let matches: [Match]
        /// A channels with no accepted match ("unmatched").
        let unmatchedA: [Int]
        /// B channels no accepted match uses.
        let unmatchedB: [Int]
        let identityMatches: Int

        enum CodingKeys: String, CodingKey {
            case site, rows, matches
            case channelsA = "channels_a"
            case channelsB = "channels_b"
            case lowVarianceA = "low_variance_a"
            case lowVarianceB = "low_variance_b"
            case diagonalTestCorrelation = "diagonal_test_r"
            case unmatchedA = "unmatched_a"
            case unmatchedB = "unmatched_b"
            case identityMatches = "identity_matches"
        }
    }

    /// Matches `a`'s channels to `b`'s (any widths) on `train`, scored on
    /// `test` (both over the same layout).
    static func match(site: String, a: DebiasedCKA.SiteColumns, b: DebiasedCKA.SiteColumns, rows: RowKind,
                      train: GramSums, test: GramSums) throws -> Matching {
        let channelsA = a.features.count, channelsB = b.features.count
        let keptA = ChannelCorrelation.keptChannels(
            standardDeviations: ChannelCorrelation.standardDeviations(train, a.features), relativeFloor: lowVarianceRelativeFloor)
        let keptB = ChannelCorrelation.keptChannels(
            standardDeviations: ChannelCorrelation.standardDeviations(train, b.features), relativeFloor: lowVarianceRelativeFloor)
        let trainR = ChannelCorrelation.matrix(train, keptA.map { a.features[$0] }, keptB.map { b.features[$0] })
        let testR = ChannelCorrelation.matrix(test, keptA.map { a.features[$0] }, keptB.map { b.features[$0] })
        var matches: [Match] = []
        if !keptA.isEmpty, !keptB.isEmpty {
            // Every kept channel is non-constant on train, so every train r is finite.
            let assignment = try assign(trainR, rows: keptA.count, columns: keptB.count)
            for (i, j) in assignment.enumerated() {
                guard let j else { continue }
                let train = trainR[i * keptB.count + j]
                let test = testR[i * keptB.count + j]
                let row = (0..<keptB.count).map { trainR[i * keptB.count + $0] }.sorted(by: >)
                matches.append(Match(a: keptA[i], b: keptB[j], trainCorrelation: train,
                                     testCorrelation: test.isFinite ? test : nil,
                                     margin: row.count > 1 ? row[0] - row[1] : nil,
                                     accepted: test.isFinite && test >= acceptedTestCorrelation))
            }
        }
        let acceptedA = Set(matches.filter(\.accepted).map(\.a)), acceptedB = Set(matches.filter(\.accepted).map(\.b))
        let shared = min(channelsA, channelsB)
        let bothKept = Set(keptA).intersection(keptB)
        let diagonal = ChannelCorrelation.matrix(test, Array(a.features.prefix(shared)), Array(b.features.prefix(shared)))
        return Matching(
            site: site, rows: rows, channelsA: channelsA, channelsB: channelsB,
            lowVarianceA: (0..<channelsA).filter { !keptA.contains($0) },
            lowVarianceB: (0..<channelsB).filter { !keptB.contains($0) },
            diagonalTestCorrelation: (0..<shared).map { c in
                let value = diagonal[c * shared + c]
                return bothKept.contains(c) && value.isFinite ? value : nil
            },
            matches: matches, unmatchedA: (0..<channelsA).filter { !acceptedA.contains($0) },
            unmatchedB: (0..<channelsB).filter { !acceptedB.contains($0) },
            identityMatches: matches.filter { $0.accepted && $0.a == $0.b }.count)
    }

    /// The median a report gives a site's defined diagonal test r: the middle
    /// value, or the mean of the two middle values; nil when none is defined.
    /// One definition for the writer (`RepresentationSimilarityCLI`) and the
    /// card's reader (`RepresentationSimilarityProduct`), which checks it.
    static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    }

    /// For each row of `scores` (`rows × columns`), its column in the
    /// assignment maximizing the summed score, or nil when there are more
    /// rows than columns and the row is left out.
    static func assign(_ scores: [Double], rows: Int, columns: Int) throws -> [Int?] {
        if rows <= columns {
            return try HungarianAssignment.maximize(scores, rows: rows, columns: columns).map { Optional($0) }
        }
        var transposed = [Double](repeating: 0, count: scores.count)
        for i in 0..<rows { for j in 0..<columns { transposed[j * rows + i] = scores[i * columns + j] } }
        let byColumn = try HungarianAssignment.maximize(transposed, rows: columns, columns: rows)
        var out = [Int?](repeating: nil, count: rows)
        for (j, i) in byColumn.enumerated() { out[i] = j }
        return out
    }
}
