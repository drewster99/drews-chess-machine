import Foundation

/// The statistics of one ablation pass against the intact pass on the same
/// puzzles (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`, "What is
/// measured"): the one implementation the CLI writes and the browser and the
/// HTML report read, never recomputed elsewhere.
///
/// - Overall: delta solved (lost, gained), exact McNemar on the discordant
///   pairs, mean delta NLL with a paired bootstrap interval, delta pElo with a
///   paired bootstrap interval (puzzles resampled, both ratings refitted).
/// - Per breakdown cell (category, 400-point rating bucket, Lichess tag,
///   side to move):
///   delta solve rate with lost / gained / denominator, exact McNemar, mean
///   delta NLL. No per-cell pElo. Cells under `minimumCellPuzzles` are shown,
///   flagged and left out of the correction family.
/// - Multiple comparisons: one unit's cells (one method) are one family;
///   Benjamini–Yekutieli at `falseDiscoveryRate`; a cell is flagged only when
///   its q passes and |delta solve rate| >= `minimumEffect`.
/// - Value: the paired delta of the native value (W/D/L: p_win − p_loss) —
///   signed and absolute means, Wilcoxon signed-rank p (exact for small
///   samples).
/// - Specificity (`NETWORK_INSIGHT_PLAN.md` ST1, ST2, ST4): every category,
///   rating band and tag with at least `minimumCellPuzzles` puzzles inside
///   and outside it gets a contrast — its mean per-puzzle solve change minus
///   its complement's (a Welch t on the −1 / 0 / +1 changes) — BY-corrected
///   within its kind (one family per unit, method and kind). A specialist is
///   a contrast whose q passes with |contrast| ≥ `minimumEffect`, not one
///   significant cell.
///
/// The count-based pieces (`cellStatistics`, `welch(inside:outside:)`,
/// `benjaminiYekutieli`) are what `summarize` itself calls, so the browser's
/// puzzle filter, which has only solved bits, computes the same numbers the
/// CLI stores (ST5: one implementation).
enum AblationSummary {
    static let minimumCellPuzzles = 30
    static let falseDiscoveryRate = 0.05
    static let minimumEffect = 0.01
    static let ratingBucketWidth = 400
    static let bootstrapResamples = 200

    /// One puzzle's breakdown keys.
    struct Puzzle: Sendable {
        let category: String
        let rating: Int?
        let tags: [String]
        /// The side to move in the puzzle's position (`side_to_move` cells,
        /// R6: one spatial pass mixes both sides, whose absolute ranks are
        /// mirrored); nil when the caller has no position (it then joins no
        /// side-to-move cell, as an unrated puzzle joins no rating cell).
        let sideToMove: PieceColor?

        init(category: String, rating: Int?, tags: [String], sideToMove: PieceColor) {
            self.category = category
            self.rating = rating
            self.tags = tags
            self.sideToMove = sideToMove
        }

        /// A puzzle known by its breakdown keys only, without its position
        /// (the breakdown fingerprint reads no side to move).
        init(category: String, rating: Int?, tags: [String]) {
            self.category = category
            self.rating = rating
            self.tags = tags
            sideToMove = nil
        }
    }

    /// The side-to-move cell a puzzle belongs to (none without a position).
    private static func sideToMoveKeys(_ puzzle: Puzzle) -> [String] {
        guard let side = puzzle.sideToMove else { return [] }
        return [sideToMoveKey(side)]
    }

    /// A side-to-move cell's key.
    static func sideToMoveKey(_ side: PieceColor) -> String {
        switch side {
        case .white: return "white"
        case .black: return "black"
        }
    }

    struct Interval: Codable, Sendable, Equatable {
        let low: Double
        let high: Double
    }

    struct Cell: Codable, Sendable, Equatable {
        let kind: String
        let key: String
        let puzzles: Int
        let intactSolved: Int
        let solved: Int
        let lost: Int
        let gained: Int
        let deltaSolveRate: Double
        let mcnemarP: Double
        let meanDeltaNLL: Double
        /// Under `minimumCellPuzzles`: shown, not corrected, never flagged.
        let small: Bool
        /// BY q; nil for a small cell.
        let q: Double?
        let flagged: Bool
    }

    /// The breakdown kinds, in the order cells and contrasts are listed.
    enum Kind {
        static let category = "category"
        static let rating = "rating"
        static let tag = "tag"
        static let sideToMove = "side_to_move"
        static let all = [category, rating, tag, sideToMove]
    }

    /// One group's specificity (ST2): its mean per-puzzle solve change
    /// minus its complement's, tested within its kind's family. Only groups
    /// with `minimumCellPuzzles` puzzles inside and outside are tested
    /// (ST4); the rest have none.
    struct Contrast: Codable, Sendable, Equatable {
        let kind: String
        let key: String
        let contrast: Double
        let p: Double
        /// BY q within the unit's contrasts of this kind (ST1).
        let q: Double
        let flagged: Bool
    }

    /// A flagged contrast: a group the unit's removal hits differently from
    /// the rest of the set.
    struct Specialist: Codable, Sendable, Equatable {
        let kind: String
        let key: String
        /// Mean per-puzzle solve change in the group minus in the rest.
        let contrast: Double
        let p: Double
        let q: Double

        enum CodingKeys: String, CodingKey {
            case kind, key, contrast, p, q
            /// Summaries written before tag and rating contrasts (phase 2 of
            /// the insight plan) had category specialists only, keyed so.
            case category
        }

        init(kind: String, key: String, contrast: Double, p: Double, q: Double) {
            self.kind = kind
            self.key = key
            self.contrast = contrast
            self.p = p
            self.q = q
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            if let kind = try container.decodeIfPresent(String.self, forKey: .kind) {
                self.kind = kind
                key = try container.decode(String.self, forKey: .key)
            } else {
                // The older form could only name a category.
                kind = Kind.category
                key = try container.decode(String.self, forKey: .category)
            }
            contrast = try container.decode(Double.self, forKey: .contrast)
            p = try container.decode(Double.self, forKey: .p)
            q = try container.decode(Double.self, forKey: .q)
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(kind, forKey: .kind)
            try container.encode(key, forKey: .key)
            try container.encode(contrast, forKey: .contrast)
            try container.encode(p, forKey: .p)
            try container.encode(q, forKey: .q)
        }
    }

    struct Value: Codable, Sendable, Equatable {
        let meanDelta: Double
        let meanAbsoluteDelta: Double
        let wilcoxonP: Double
    }

    struct Result: Codable, Sendable, Equatable {
        let puzzles: Int
        let intactSolved: Int
        let solved: Int
        let lost: Int
        let gained: Int
        let mcnemarP: Double
        let meanDeltaNLL: Double
        let meanDeltaNLLInterval: Interval
        /// nil when either rating is not finite (all or none solved).
        let deltaPElo: Double?
        let deltaPEloInterval: Interval?
        let value: Value
        let cells: [Cell]
        /// Every tested contrast (the breakdown file keeps them all).
        let contrasts: [Contrast]
        let specialists: [Specialist]
    }

    /// A rating's 400-point band key (`1200-1599`): the rating cells' keys
    /// and the puzzle filter's presets.
    static func ratingBandKey(_ rating: Int) -> String {
        let low = ratingBandLow(rating)
        return "\(low)-\(low + ratingBucketWidth - 1)"
    }

    /// The ratings a band key names (`1200-1599` → 1200…1599), or nil for a
    /// key that is not one `ratingBandKey` writes.
    static func ratingBandBounds(_ key: String) -> ClosedRange<Int>? {
        let parts = key.split(separator: "-", omittingEmptySubsequences: false)
        guard parts.count == 2, let low = Int(parts[0]), let high = Int(parts[1]), low >= 0,
              low % ratingBucketWidth == 0, high == low + ratingBucketWidth - 1 else { return nil }
        return low...high
    }

    /// The lowest rating of `rating`'s band (puzzle ratings are positive).
    static func ratingBandLow(_ rating: Int) -> Int {
        (rating / ratingBucketWidth) * ratingBucketWidth
    }

    /// The statistics of `ablated` against `intact` (same puzzles, same
    /// order). `seed` makes the bootstrap reproducible (the CLI derives it
    /// from the unit and method names).
    static func summarize(puzzles: [Puzzle], intact: AblationPassRecord, ablated: AblationPassRecord,
                          seed: UInt64) -> Result {
        let n = puzzles.count
        precondition(intact.solved.count == n && ablated.solved.count == n, "records and puzzles differ in length")
        let logFactorials = LogFactorials(upTo: n)
        var lost = 0
        var gained = 0
        var deltaNLL = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let before = intact.solved[i], after = ablated.solved[i]
            if before == 1, after == 0 { lost += 1 }
            if before == 0, after == 1 { gained += 1 }
            deltaNLL[i] = Double(ablated.nll[i]) - Double(intact.nll[i])
        }

        // Paired bootstrap: the same resampled puzzles for both conditions.
        var random = DCMRandom(seed: seed)
        var nllMeans: [Double] = []
        var peloDeltas: [Double] = []
        let rated = puzzles.indices.filter { puzzles[$0].rating != nil }
        let intactPElo = puzzleElo(rated.map { (puzzles[$0].rating ?? 0, intact.solved[$0] == 1) })
        let ablatedPElo = puzzleElo(rated.map { (puzzles[$0].rating ?? 0, ablated.solved[$0] == 1) })
        // Each puzzle's rating as an index into the distinct ratings, so a
        // resample's counts are arrays, not dictionaries (-1: unrated).
        let distinctRatings = Array(Set(puzzles.compactMap(\.rating))).sorted()
        let ratingSlot = Dictionary(uniqueKeysWithValues: distinctRatings.enumerated().map { ($1, $0) })
        let slotOf = puzzles.map { puzzle in puzzle.rating.flatMap { ratingSlot[$0] } ?? -1 }
        for _ in 0..<bootstrapResamples {
            var nllSum = 0.0
            var totals = [Int](repeating: 0, count: distinctRatings.count)
            var intactSolved = [Int](repeating: 0, count: distinctRatings.count)
            var ablatedSolved = [Int](repeating: 0, count: distinctRatings.count)
            for _ in 0..<n {
                let i = Int(random.nextBounded(UInt64(n)))
                nllSum += deltaNLL[i]
                let slot = slotOf[i]
                guard slot >= 0 else { continue }
                totals[slot] += 1
                intactSolved[slot] += Int(intact.solved[i])
                ablatedSolved[slot] += Int(ablated.solved[i])
            }
            nllMeans.append(nllSum / Double(n))
            let a = puzzleElo(ratings: distinctRatings, solved: ablatedSolved, totals: totals)
            let b = puzzleElo(ratings: distinctRatings, solved: intactSolved, totals: totals)
            if a.isFinite, b.isFinite { peloDeltas.append(a - b) }
        }
        let deltaPElo = ablatedPElo.isFinite && intactPElo.isFinite ? ablatedPElo - intactPElo : nil

        // Breakdown cells.
        var groups: [(kind: String, key: String, members: [Int])] = []
        func group(_ kind: String, _ keyOf: (Puzzle) -> [String]) {
            var members: [String: [Int]] = [:]
            // A puzzle counts once per cell, however often its set file
            // repeats a tag (`all_themes: "fork fork"`).
            for i in 0..<n { for key in Set(keyOf(puzzles[i])) { members[key, default: []].append(i) } }
            for key in members.keys.sorted() { groups.append((kind, key, members[key] ?? [])) }
        }
        group(Kind.category) { [$0.category] }
        group(Kind.rating) { puzzle in puzzle.rating.map { [ratingBandKey($0)] } ?? [] }
        group(Kind.tag) { $0.tags }
        group(Kind.sideToMove, sideToMoveKeys)
        var cells: [Cell] = []
        var pValues: [Double] = []
        // Each group's solve changes, for its contrast with the complement.
        var groupChanges: [SolveChanges] = []
        for g in groups {
            var cLost = 0, cGained = 0, intactSolved = 0, solved = 0, nll = 0.0
            for i in g.members {
                intactSolved += Int(intact.solved[i])
                solved += Int(ablated.solved[i])
                if intact.solved[i] == 1, ablated.solved[i] == 0 { cLost += 1 }
                if intact.solved[i] == 0, ablated.solved[i] == 1 { cGained += 1 }
                nll += deltaNLL[i]
            }
            let count = g.members.count
            let statistics = cellStatistics(lost: cLost, gained: cGained, intactSolved: intactSolved, solved: solved,
                                            count: count, logFactorials: logFactorials)
            let small = count < minimumCellPuzzles
            if !small { pValues.append(statistics.mcnemarP) }
            groupChanges.append(SolveChanges(lost: cLost, gained: cGained, unchanged: count - cLost - cGained))
            cells.append(Cell(kind: g.kind, key: g.key, puzzles: count, intactSolved: intactSolved, solved: solved,
                              lost: cLost, gained: cGained,
                              deltaSolveRate: statistics.deltaSolveRate,
                              mcnemarP: statistics.mcnemarP, meanDeltaNLL: nll / Double(count),
                              small: small, q: nil, flagged: false))
        }
        let qValues = benjaminiYekutieli(pValues)
        var qIndex = 0
        cells = cells.map { cell in
            guard !cell.small else { return cell }
            let q = qValues[qIndex]
            qIndex += 1
            return Cell(kind: cell.kind, key: cell.key, puzzles: cell.puzzles, intactSolved: cell.intactSolved,
                        solved: cell.solved, lost: cell.lost, gained: cell.gained, deltaSolveRate: cell.deltaSolveRate,
                        mcnemarP: cell.mcnemarP, meanDeltaNLL: cell.meanDeltaNLL, small: false, q: q,
                        flagged: q <= falseDiscoveryRate && abs(cell.deltaSolveRate) >= minimumEffect)
        }

        // Specificity: each group against its complement (Welch on the
        // solve changes), one BY family per kind.
        let contrasts = contrastsOfGroups(groups.map { ($0.kind, $0.key) }, changes: groupChanges,
                                          all: SolveChanges(lost: lost, gained: gained, unchanged: n - lost - gained))
        let specialists = contrasts.filter(\.flagged).map {
            Specialist(kind: $0.kind, key: $0.key, contrast: $0.contrast, p: $0.p, q: $0.q)
        }

        // Value: native value v = p_win − p_loss (W/D/L).
        var valueDelta = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let c = intact.classes
            let before = Double(intact.value[i * c]) - Double(intact.value[i * c + c - 1])
            let after = Double(ablated.value[i * c]) - Double(ablated.value[i * c + c - 1])
            valueDelta[i] = after - before
        }

        return Result(
            puzzles: n, intactSolved: intact.solvedCount, solved: ablated.solvedCount, lost: lost, gained: gained,
            mcnemarP: mcnemarExactP(lost: lost, gained: gained, logFactorials: logFactorials),
            meanDeltaNLL: deltaNLL.reduce(0, +) / Double(n),
            meanDeltaNLLInterval: percentileInterval(nllMeans),
            deltaPElo: deltaPElo,
            deltaPEloInterval: peloDeltas.count == bootstrapResamples ? percentileInterval(peloDeltas) : nil,
            value: Value(meanDelta: valueDelta.reduce(0, +) / Double(n),
                         meanAbsoluteDelta: valueDelta.reduce(0) { $0 + abs($1) } / Double(n),
                         wilcoxonP: wilcoxonSignedRankP(valueDelta)),
            cells: cells, contrasts: contrasts, specialists: specialists)
    }

    /// Each group's contrast with its complement (ST2), one BY family per
    /// kind (ST1); groups without `minimumCellPuzzles` inside and outside
    /// are not tested (ST4).
    private static func contrastsOfGroups(_ groups: [(kind: String, key: String)], changes: [SolveChanges],
                                          all: SolveChanges) -> [Contrast] {
        var contrasts: [Contrast] = []
        for kind in Kind.all {
            var keys: [String] = []
            var differences: [Double] = []
            var pValues: [Double] = []
            for (group, inside) in zip(groups, changes) where group.kind == kind {
                guard let outside = all.complement(of: inside), hasSpecificity(inside: inside, outside: outside) else { continue }
                let tested = welch(inside: inside, outside: outside)
                keys.append(group.key)
                differences.append(tested.difference)
                pValues.append(tested.p)
            }
            let qValues = benjaminiYekutieli(pValues)
            for i in keys.indices {
                contrasts.append(Contrast(kind: kind, key: keys[i], contrast: differences[i], p: pValues[i], q: qValues[i],
                                          flagged: isFlaggedContrast(differences[i], q: qValues[i])))
            }
        }
        return contrasts
    }

    // MARK: - Count forms (ST5)

    /// A group's per-puzzle solve changes: lost (−1), gained (+1) and
    /// unchanged (0), all a contrast needs.
    struct SolveChanges: Equatable, Sendable {
        let lost: Int
        let gained: Int
        let unchanged: Int

        var count: Int { lost + gained + unchanged }

        /// The rest of the puzzles when `self` is the whole set; nil when
        /// `inside` holds more than `self` (not a subset).
        func complement(of inside: SolveChanges) -> SolveChanges? {
            let rest = SolveChanges(lost: lost - inside.lost, gained: gained - inside.gained,
                                    unchanged: unchanged - inside.unchanged)
            return rest.lost >= 0 && rest.gained >= 0 && rest.unchanged >= 0 ? rest : nil
        }
    }

    /// ST4: a group has a specificity only with `minimumCellPuzzles` puzzles
    /// inside and outside it (a filter that keeps every puzzle has none).
    static func hasSpecificity(inside: SolveChanges, outside: SolveChanges) -> Bool {
        inside.count >= minimumCellPuzzles && outside.count >= minimumCellPuzzles
    }

    /// ST2's flag: q at the false discovery rate and at least the minimum
    /// effect.
    static func isFlaggedContrast(_ contrast: Double, q: Double) -> Bool {
        q <= falseDiscoveryRate && abs(contrast) >= minimumEffect
    }

    /// A breakdown cell's change in solve rate and exact McNemar p, from
    /// its counts.
    struct CellStatistics: Equatable, Sendable {
        let deltaSolveRate: Double
        let mcnemarP: Double
    }

    /// The statistics of a group of `count` (> 0) puzzles: `intactSolved` and
    /// `solved` solved before and after, `lost` and `gained` of them
    /// changing. `logFactorials` must reach `lost + gained`.
    static func cellStatistics(lost: Int, gained: Int, intactSolved: Int, solved: Int, count: Int,
                               logFactorials: LogFactorials) -> CellStatistics {
        precondition(count > 0, "a cell needs at least one puzzle")
        return CellStatistics(deltaSolveRate: Double(solved - intactSolved) / Double(count),
                              mcnemarP: mcnemarExactP(lost: lost, gained: gained, logFactorials: logFactorials))
    }

    /// Welch's contrast of two groups' per-puzzle solve changes, from their
    /// counts: each change is −1, 0 or +1, so a group's mean and variance
    /// follow from three counts. Equal (to rounding) to `welch(_:_:)` on the
    /// expanded arrays.
    static func welch(inside: SolveChanges, outside: SolveChanges) -> (difference: Double, p: Double) {
        func moments(_ c: SolveChanges) -> (mean: Double, variance: Double) {
            let n = Double(c.count)
            let mean = (Double(c.gained) - Double(c.lost)) / n
            let squares = Double(c.lost) * (-1 - mean) * (-1 - mean) + Double(c.gained) * (1 - mean) * (1 - mean)
                + Double(c.unchanged) * mean * mean
            return (mean, squares / Double(max(c.count - 1, 1)))
        }
        return welch(moments(inside), count: inside.count, moments(outside), count: outside.count)
    }

    // MARK: - Statistics

    /// `LichessProbeHistory.mlePuzzleElo` (the one rating rule).
    static func puzzleElo(_ pairs: [(Int, Bool)]) -> Double {
        LichessProbeHistory.mlePuzzleElo(pairs: pairs.map { (rating: $0.0, correct: $0.1) })
    }

    /// The same maximum-likelihood rating over puzzles grouped by rating
    /// (counts solved / total per rating): the same bisection, so equal to
    /// `mlePuzzleElo` up to summation order, at a cost per distinct rating —
    /// what makes the bootstrap affordable on the large set.
    static func puzzleElo(ratings: [Int], solved: [Int], totals: [Int]) -> Double {
        let total = totals.reduce(0, +)
        guard total > 0 else { return .nan }
        let target = Double(solved.reduce(0, +))
        if target == 0 { return -.infinity }
        if target == Double(total) { return .infinity }
        var lo = -1000.0, hi = 4000.0
        // Called 200 times per pass by the bootstrap: the inner sum runs over
        // raw buffers with an index counter (a generic `indices` iteration
        // cost a map-4 rebuild most of its time in the unoptimized build).
        // Same terms in the same order as `for k in ratings.indices`.
        precondition(ratings.count == totals.count, "ratings and totals differ in length")
        ratings.withUnsafeBufferPointer { r in
            totals.withUnsafeBufferPointer { t in
                for _ in 0..<60 {
                    let mid = (lo + hi) / 2
                    var sumP = 0.0
                    var k = 0
                    while k < r.count {
                        if t[k] > 0 { sumP += Double(t[k]) / (1.0 + pow(10.0, (Double(r[k]) - mid) / 400.0)) }
                        k += 1
                    }
                    if sumP < target { lo = mid } else { hi = mid }
                }
            }
        }
        return (lo + hi) / 2
    }

    /// log(k!) for k = 0 … `upper`, summed in order, so a longer table's
    /// prefix is bit-identical to a shorter one's: a p from the filter's
    /// whole-set table equals the same counts' p from any other.
    struct LogFactorials: Sendable {
        let values: [Double]

        init(upTo upper: Int) {
            precondition(upper >= 0, "a log-factorial table needs a non-negative size")
            var values = [Double](repeating: 0, count: upper + 1)
            if upper >= 2 {
                for k in 2...upper { values[k] = values[k - 1] + log(Double(k)) }
            }
            self.values = values
        }

        var upper: Int { values.count - 1 }

        /// log C(n, k).
        func logChoose(_ n: Int, _ k: Int) -> Double { values[n] - values[k] - values[n - k] }
    }

    /// Exact two-sided McNemar: binomial(lost + gained, 1/2) tail at
    /// min(lost, gained), doubled, capped at 1; 1 with no discordant pair.
    static func mcnemarExactP(lost: Int, gained: Int) -> Double {
        mcnemarExactP(lost: lost, gained: gained, logFactorials: LogFactorials(upTo: lost + gained))
    }

    /// `mcnemarExactP` with a log-factorial table reaching `lost + gained`
    /// (built once for many cells: the filter recomputes thousands).
    static func mcnemarExactP(lost: Int, gained: Int, logFactorials: LogFactorials) -> Double {
        let discordant = lost + gained
        guard discordant > 0 else { return 1 }
        precondition(logFactorials.upper >= discordant, "the log-factorial table is shorter than the discordant pairs")
        let k = min(lost, gained)
        // log C(n, i) − n log 2, summed in log space for large n.
        let logHalfPower = Double(discordant) * log(2.0)
        var logTail = -Double.infinity
        for i in 0...k {
            let term = logFactorials.logChoose(discordant, i) - logHalfPower
            logTail = max(logTail, term) + log1p(exp(-abs(logTail - term)))
        }
        return min(1, 2 * exp(logTail))
    }

    /// Benjamini–Yekutieli q-values (any dependence): p_(i) · m · c(m) / i,
    /// made monotone from the largest down, capped at 1; input order kept.
    static func benjaminiYekutieli(_ p: [Double]) -> [Double] {
        let m = p.count
        guard m > 0 else { return [] }
        let harmonic = (1...m).reduce(0.0) { $0 + 1.0 / Double($1) }
        let order = p.indices.sorted { p[$0] < p[$1] }
        var q = [Double](repeating: 1, count: m)
        var running = 1.0
        for rank in stride(from: m, through: 1, by: -1) {
            let index = order[rank - 1]
            running = min(running, p[index] * Double(m) * harmonic / Double(rank))
            q[index] = min(1, running)
        }
        return q
    }

    /// Up to this many non-zero differences the Wilcoxon p is exact; above
    /// it, the normal approximation (at 50 its error is far below the
    /// differences the maps report, and the exact count stays within a
    /// Double's exact integers: 2^50 < 2^53).
    static let wilcoxonExactMaximum = 50

    /// Wilcoxon signed-rank two-sided p: zero differences dropped (Wilcoxon's
    /// rule), tied |differences| given their average rank; 1 when no
    /// difference is non-zero. Exact up to `wilcoxonExactMaximum` non-zero
    /// differences — the permutation distribution of W+ given these ranks
    /// (each sign + or − with probability 1/2), so ties are exact too, and
    /// p = 2 · min(P(W+ ≤ w), P(W+ ≥ w)), capped at 1. Above it the normal
    /// approximation with the tie-corrected variance (no continuity
    /// correction).
    static func wilcoxonSignedRankP(_ differences: [Double]) -> Double {
        let nonZero = differences.filter { $0 != 0 }
        let n = nonZero.count
        guard n > 0 else { return 1 }
        let sorted = nonZero.indices.sorted { abs(nonZero[$0]) < abs(nonZero[$1]) }
        // Ranks doubled, so average ranks of ties (halves) stay integers.
        var doubledRanks = [Int](repeating: 0, count: n)
        var tieCorrection = 0.0
        var i = 0
        while i < n {
            var j = i
            while j + 1 < n, abs(nonZero[sorted[j + 1]]) == abs(nonZero[sorted[i]]) { j += 1 }
            // Average of the 1-based ranks i+1 ... j+1, doubled.
            let doubledAverage = i + j + 2
            for k in i...j { doubledRanks[sorted[k]] = doubledAverage }
            let t = Double(j - i + 1)
            tieCorrection += t * t * t - t
            i = j + 1
        }
        let doubledWPlus = zip(nonZero, doubledRanks).reduce(0) { $0 + ($1.0 > 0 ? $1.1 : 0) }
        if n <= wilcoxonExactMaximum {
            // counts[s]: sign assignments whose doubled W+ is s.
            let total = doubledRanks.reduce(0, +)
            var counts = [Double](repeating: 0, count: total + 1)
            counts[0] = 1
            var reach = 0
            for rank in doubledRanks {
                for s in stride(from: reach, through: 0, by: -1) where counts[s] != 0 {
                    counts[s + rank] += counts[s]
                }
                reach += rank
            }
            let assignments = pow(2.0, Double(n))
            let lower = counts[0...doubledWPlus].reduce(0, +) / assignments
            let upper = counts[doubledWPlus...total].reduce(0, +) / assignments
            return min(1, 2 * min(lower, upper))
        }
        let wPlus = Double(doubledWPlus) / 2
        let mean = Double(n) * Double(n + 1) / 4
        let variance = Double(n) * Double(n + 1) * Double(2 * n + 1) / 24 - tieCorrection / 48
        guard variance > 0 else { return 1 }
        let z = (wPlus - mean) / variance.squareRoot()
        return min(1, erfc(abs(z) / 2.0.squareRoot()))
    }

    /// Welch's two-sample comparison: (mean(a) − mean(b), two-sided p from
    /// Student's t with the Welch–Satterthwaite degrees of freedom). A
    /// category holds as few as `minimumCellPuzzles` puzzles, where the
    /// normal tail would understate p (30 puzzles, 4 gained, the rest
    /// unchanged: normal 0.0347, t with 29 df 0.0434). With no spread in
    /// either sample: p 1 for equal means, else 0.
    static func welch(_ a: [Double], _ b: [Double]) -> (difference: Double, p: Double) {
        func moments(_ x: [Double]) -> (mean: Double, variance: Double) {
            let mean = x.reduce(0, +) / Double(x.count)
            let variance = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(max(x.count - 1, 1))
            return (mean, variance)
        }
        return welch(moments(a), count: a.count, moments(b), count: b.count)
    }

    /// Welch's test from each sample's mean, variance and size: the one
    /// tail both forms share.
    private static func welch(_ ma: (mean: Double, variance: Double), count na: Int,
                              _ mb: (mean: Double, variance: Double), count nb: Int) -> (difference: Double, p: Double) {
        let difference = ma.mean - mb.mean
        let va = ma.variance / Double(na), vb = mb.variance / Double(nb)
        let se = (va + vb).squareRoot()
        guard se > 0 else { return (difference, difference == 0 ? 1 : 0) }
        let t = difference / se
        let df = (va + vb) * (va + vb) / (va * va / Double(max(na - 1, 1)) + vb * vb / Double(max(nb - 1, 1)))
        return (difference, studentTTwoSidedP(t: t, degreesOfFreedom: df))
    }

    /// P(|T| ≥ |t|) for Student's t with `degreesOfFreedom` (> 0, not
    /// necessarily whole): I_x(ν/2, 1/2) at x = ν / (ν + t²).
    static func studentTTwoSidedP(t: Double, degreesOfFreedom nu: Double) -> Double {
        precondition(nu > 0 && t.isFinite, "Student's t needs finite t and positive degrees of freedom")
        return min(1, regularizedIncompleteBeta(nu / (nu + t * t), a: nu / 2, b: 0.5))
    }

    /// The regularized incomplete beta function I_x(a, b) (a, b > 0), from
    /// its continued fraction (modified Lentz), evaluated on the side of the
    /// symmetry I_x(a, b) = 1 − I_{1−x}(b, a) where it converges quickly.
    static func regularizedIncompleteBeta(_ x: Double, a: Double, b: Double) -> Double {
        precondition(a > 0 && b > 0 && x >= 0 && x <= 1, "incomplete beta outside its domain")
        if x == 0 { return 0 }
        if x == 1 { return 1 }
        let logFront = lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x)
        if x < (a + 1) / (a + b + 2) {
            return exp(logFront) * betaContinuedFraction(x, a: a, b: b) / a
        }
        return 1 - exp(logFront) * betaContinuedFraction(1 - x, a: b, b: a) / b
    }

    /// The incomplete beta's continued fraction (Numerical Recipes `betacf`).
    /// It converges in about √max(a, b) steps, so the cap is never reached
    /// for the degrees of freedom a puzzle set gives.
    private static func betaContinuedFraction(_ x: Double, a: Double, b: Double) -> Double {
        let tiny = 1e-300, epsilon = 1e-15
        let qab = a + b, qap = a + 1, qam = a - 1
        var c = 1.0
        var d = 1 - qab * x / qap
        if abs(d) < tiny { d = tiny }
        d = 1 / d
        var h = d
        for m in 1...100_000 {
            let m = Double(m), m2 = 2 * m
            var aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d
            if abs(d) < tiny { d = tiny }
            c = 1 + aa / c
            if abs(c) < tiny { c = tiny }
            d = 1 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            if abs(d) < tiny { d = tiny }
            c = 1 + aa / c
            if abs(c) < tiny { c = tiny }
            d = 1 / d
            let step = d * c
            h *= step
            if abs(step - 1) < epsilon { return h }
        }
        preconditionFailure("the incomplete beta's continued fraction did not converge (x \(x), a \(a), b \(b))")
    }

    /// The 2.5% and 97.5% percentiles (`NetworkWeightAnalyzer.percentile`).
    static func percentileInterval(_ values: [Double]) -> Interval {
        let sorted = values.sorted()
        return Interval(low: NetworkWeightAnalyzer.percentile(p: 2.5, sortedAscending: sorted),
                        high: NetworkWeightAnalyzer.percentile(p: 97.5, sortedAscending: sorted))
    }
}
