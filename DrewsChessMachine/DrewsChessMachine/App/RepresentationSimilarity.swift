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
/// match is not judged on the rows that chose it. The margin is the matched
/// train r minus the A channel's second-best train r.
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
        let testCorrelation: Double
        /// Matched train r minus the A channel's second-best train r over
        /// the kept B channels (nil with a single kept B channel).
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
        let channels: Int
        /// Channels left out for low variance (σ < 1e-3 × median σ, or 0),
        /// on the train fold.
        let lowVarianceA: [Int]
        let lowVarianceB: [Int]
        /// r(c, c) on the test fold for every channel both kept.
        let diagonalTestCorrelation: [Double?]
        let matches: [Match]
        /// A channels with no accepted match ("unmatched").
        let unmatchedA: [Int]
        let identityMatches: Int

        enum CodingKeys: String, CodingKey {
            case site, rows, channels, matches
            case lowVarianceA = "low_variance_a"
            case lowVarianceB = "low_variance_b"
            case diagonalTestCorrelation = "diagonal_test_r"
            case unmatchedA = "unmatched_a"
            case identityMatches = "identity_matches"
        }
    }

    /// Matches `a`'s channels to `b`'s (same unit count) on `train`, scored
    /// on `test` (both over the same layout).
    static func match(site: String, a: DebiasedCKA.SiteColumns, b: DebiasedCKA.SiteColumns, rows: RowKind,
                      train: GramSums, test: GramSums) throws -> Matching {
        guard a.features.count == b.features.count else {
            throw ActivationStatistics.StatisticsError.shape("\(site): \(a.features.count) and \(b.features.count) channels")
        }
        let channels = a.features.count
        let keptA = ChannelCorrelation.keptChannels(
            standardDeviations: ChannelCorrelation.standardDeviations(train, a.features), relativeFloor: lowVarianceRelativeFloor)
        let keptB = ChannelCorrelation.keptChannels(
            standardDeviations: ChannelCorrelation.standardDeviations(train, b.features), relativeFloor: lowVarianceRelativeFloor)
        let trainR = ChannelCorrelation.matrix(train, keptA.map { a.features[$0] }, keptB.map { b.features[$0] })
        let testR = ChannelCorrelation.matrix(test, keptA.map { a.features[$0] }, keptB.map { b.features[$0] })
        var matches: [Match] = []
        if !keptA.isEmpty, !keptB.isEmpty {
            // Every kept channel is non-constant on train, so every train r is finite.
            let rowsAreA = keptA.count <= keptB.count
            let assignment: [Int]
            if rowsAreA {
                assignment = try HungarianAssignment.maximize(trainR, rows: keptA.count, columns: keptB.count)
            } else {
                var transposed = [Double](repeating: 0, count: trainR.count)
                for i in keptA.indices { for j in keptB.indices { transposed[j * keptA.count + i] = trainR[i * keptB.count + j] } }
                let byB = try HungarianAssignment.maximize(transposed, rows: keptB.count, columns: keptA.count)
                var inverse = [Int](repeating: -1, count: keptA.count)
                for (j, i) in byB.enumerated() { inverse[i] = j }
                assignment = inverse
            }
            for (i, j) in assignment.enumerated() where j >= 0 {
                let train = trainR[i * keptB.count + j]
                let test = testR[i * keptB.count + j]
                let others = keptB.indices.filter { $0 != j }.map { trainR[i * keptB.count + $0] }
                let margin = others.max().map { train - $0 }
                matches.append(Match(a: keptA[i], b: keptB[j], trainCorrelation: train, testCorrelation: test, margin: margin,
                                     accepted: test.isFinite && test >= acceptedTestCorrelation))
            }
        }
        let accepted = Set(matches.filter(\.accepted).map(\.a))
        let bothKept = Set(keptA).intersection(keptB)
        let diagonal = ChannelCorrelation.matrix(test, a.features, b.features)
        return Matching(
            site: site, rows: rows, channels: channels,
            lowVarianceA: (0..<channels).filter { !keptA.contains($0) },
            lowVarianceB: (0..<channels).filter { !keptB.contains($0) },
            diagonalTestCorrelation: (0..<channels).map { c in
                let value = diagonal[c * channels + c]
                return bothKept.contains(c) && value.isFinite ? value : nil
            },
            matches: matches, unmatchedA: (0..<channels).filter { !accepted.contains($0) },
            identityMatches: matches.filter { $0.accepted && $0.a == $0.b }.count)
    }
}
