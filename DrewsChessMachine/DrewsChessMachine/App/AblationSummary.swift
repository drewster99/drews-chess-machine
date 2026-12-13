import Foundation

/// The statistics of one ablation pass against the intact pass on the same
/// puzzles (`documentation/plans-active/NETWORK_ABLATION_MAP_PLAN.md`, "What is
/// measured"): the one implementation the CLI writes and the browser and the
/// HTML report read, never recomputed elsewhere.
///
/// - Overall: delta solved (lost, gained), exact McNemar on the discordant
///   pairs, mean delta NLL with a paired bootstrap interval, delta pElo with a
///   paired bootstrap interval (puzzles resampled, both ratings refitted).
/// - Per breakdown cell (category, 400-point rating bucket, Lichess tag):
///   delta solve rate with lost / gained / denominator, exact McNemar, mean
///   delta NLL. No per-cell pElo. Cells under `minimumCellPuzzles` are shown,
///   flagged and left out of the correction family.
/// - Multiple comparisons: one unit's cells (one method) are one family;
///   Benjamini–Yekutieli at `falseDiscoveryRate`; a cell is flagged only when
///   its q passes and |delta solve rate| >= `minimumEffect`.
/// - Value: the paired delta of the native value (W/D/L: p_win − p_loss) —
///   signed and absolute means, Wilcoxon signed-rank p.
/// - Specialist: a category whose per-puzzle effect differs from the rest's
///   (a contrast, BY-corrected across categories, with the same minimum
///   effect), not one significant cell.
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

    struct Specialist: Codable, Sendable, Equatable {
        let category: String
        /// Mean per-puzzle solve change in the category minus in the rest.
        let contrast: Double
        let p: Double
        let q: Double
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
        let specialists: [Specialist]
    }

    /// The statistics of `ablated` against `intact` (same puzzles, same
    /// order). `seed` makes the bootstrap reproducible (the CLI derives it
    /// from the unit and method names).
    static func summarize(puzzles: [Puzzle], intact: AblationPassRecord, ablated: AblationPassRecord,
                          seed: UInt64) -> Result {
        let n = puzzles.count
        precondition(intact.solved.count == n && ablated.solved.count == n, "records and puzzles differ in length")
        var lost = 0
        var gained = 0
        var deltaNLL = [Double](repeating: 0, count: n)
        var deltaSolve = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let before = intact.solved[i], after = ablated.solved[i]
            if before == 1, after == 0 { lost += 1 }
            if before == 0, after == 1 { gained += 1 }
            deltaSolve[i] = Double(after) - Double(before)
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
            for i in 0..<n { for key in keyOf(puzzles[i]) { members[key, default: []].append(i) } }
            for key in members.keys.sorted() { groups.append((kind, key, members[key] ?? [])) }
        }
        group("category") { [$0.category] }
        group("rating") { puzzle in
            puzzle.rating.map { rating in
                let low = (rating / ratingBucketWidth) * ratingBucketWidth
                return ["\(low)-\(low + ratingBucketWidth - 1)"]
            } ?? []
        }
        group("tag") { $0.tags }
        var cells: [Cell] = []
        var pValues: [Double] = []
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
            let p = mcnemarExactP(lost: cLost, gained: cGained)
            let small = count < minimumCellPuzzles
            if !small { pValues.append(p) }
            cells.append(Cell(kind: g.kind, key: g.key, puzzles: count, intactSolved: intactSolved, solved: solved,
                              lost: cLost, gained: cGained,
                              deltaSolveRate: Double(solved - intactSolved) / Double(count),
                              mcnemarP: p, meanDeltaNLL: nll / Double(count),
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

        // Specialists: each category's mean per-puzzle solve change vs the rest's (Welch).
        let categories = Set(puzzles.map(\.category)).sorted()
        var contrasts: [(category: String, contrast: Double, p: Double)] = []
        for category in categories {
            let inside = (0..<n).filter { puzzles[$0].category == category }.map { deltaSolve[$0] }
            let outside = (0..<n).filter { puzzles[$0].category != category }.map { deltaSolve[$0] }
            guard inside.count >= minimumCellPuzzles, outside.count >= minimumCellPuzzles else { continue }
            let (difference, p) = welch(inside, outside)
            contrasts.append((category, difference, p))
        }
        let contrastQ = benjaminiYekutieli(contrasts.map(\.p))
        let specialists = zip(contrasts, contrastQ).compactMap { c, q -> Specialist? in
            q <= falseDiscoveryRate && abs(c.contrast) >= minimumEffect
                ? Specialist(category: c.category, contrast: c.contrast, p: c.p, q: q) : nil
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
            mcnemarP: mcnemarExactP(lost: lost, gained: gained),
            meanDeltaNLL: deltaNLL.reduce(0, +) / Double(n),
            meanDeltaNLLInterval: percentileInterval(nllMeans),
            deltaPElo: deltaPElo,
            deltaPEloInterval: peloDeltas.count == bootstrapResamples ? percentileInterval(peloDeltas) : nil,
            value: Value(meanDelta: valueDelta.reduce(0, +) / Double(n),
                         meanAbsoluteDelta: valueDelta.reduce(0) { $0 + abs($1) } / Double(n),
                         wilcoxonP: wilcoxonSignedRankP(valueDelta)),
            cells: cells, specialists: specialists)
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
        for _ in 0..<60 {
            let mid = (lo + hi) / 2
            var sumP = 0.0
            for k in ratings.indices where totals[k] > 0 {
                sumP += Double(totals[k]) / (1.0 + pow(10.0, (Double(ratings[k]) - mid) / 400.0))
            }
            if sumP < target { lo = mid } else { hi = mid }
        }
        return (lo + hi) / 2
    }

    /// Exact two-sided McNemar: binomial(lost + gained, 1/2) tail at
    /// min(lost, gained), doubled, capped at 1; 1 with no discordant pair.
    static func mcnemarExactP(lost: Int, gained: Int) -> Double {
        let discordant = lost + gained
        guard discordant > 0 else { return 1 }
        let k = min(lost, gained)
        // log C(n, i) − n log 2, summed in log space for large n.
        var logTail = -Double.infinity
        var logChoose = 0.0  // log C(n, 0)
        for i in 0...k {
            if i > 0 { logChoose += log(Double(discordant - i + 1)) - log(Double(i)) }
            let term = logChoose - Double(discordant) * log(2.0)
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

    /// Wilcoxon signed-rank two-sided p (normal approximation, average ranks
    /// for ties, zero differences dropped, tie-corrected variance); 1 when no
    /// difference is non-zero.
    static func wilcoxonSignedRankP(_ differences: [Double]) -> Double {
        let nonZero = differences.filter { $0 != 0 }
        let n = nonZero.count
        guard n > 0 else { return 1 }
        let sorted = nonZero.indices.sorted { abs(nonZero[$0]) < abs(nonZero[$1]) }
        var ranks = [Double](repeating: 0, count: n)
        var tieCorrection = 0.0
        var i = 0
        while i < n {
            var j = i
            while j + 1 < n, abs(nonZero[sorted[j + 1]]) == abs(nonZero[sorted[i]]) { j += 1 }
            let average = Double(i + j) / 2 + 1
            for k in i...j { ranks[sorted[k]] = average }
            let t = Double(j - i + 1)
            tieCorrection += t * t * t - t
            i = j + 1
        }
        let wPlus = zip(nonZero, ranks).reduce(0.0) { $0 + ($1.0 > 0 ? $1.1 : 0) }
        let mean = Double(n) * Double(n + 1) / 4
        let variance = Double(n) * Double(n + 1) * Double(2 * n + 1) / 24 - tieCorrection / 48
        guard variance > 0 else { return 1 }
        let z = (wPlus - mean) / variance.squareRoot()
        return min(1, erfc(abs(z) / 2.0.squareRoot()))
    }

    /// Welch's two-sample comparison: (mean(a) − mean(b), two-sided p from
    /// the normal approximation — the samples are thousands of puzzles).
    static func welch(_ a: [Double], _ b: [Double]) -> (difference: Double, p: Double) {
        func moments(_ x: [Double]) -> (mean: Double, variance: Double) {
            let mean = x.reduce(0, +) / Double(x.count)
            let variance = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(max(x.count - 1, 1))
            return (mean, variance)
        }
        let ma = moments(a), mb = moments(b)
        let difference = ma.mean - mb.mean
        let se = (ma.variance / Double(a.count) + mb.variance / Double(b.count)).squareRoot()
        guard se > 0 else { return (difference, difference == 0 ? 1 : 0) }
        return (difference, min(1, erfc(abs(difference / se) / 2.0.squareRoot())))
    }

    /// The 2.5% and 97.5% percentiles (`NetworkWeightAnalyzer.percentile`).
    static func percentileInterval(_ values: [Double]) -> Interval {
        let sorted = values.sorted()
        return Interval(low: NetworkWeightAnalyzer.percentile(p: 2.5, sortedAscending: sorted),
                        high: NetworkWeightAnalyzer.percentile(p: 97.5, sortedAscending: sorted))
    }
}
