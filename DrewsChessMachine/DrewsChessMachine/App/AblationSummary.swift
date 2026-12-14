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
///   signed and absolute means, Wilcoxon signed-rank p (exact for small
///   samples).
/// - Specialist: a category whose per-puzzle effect differs from the rest's
///   (a Welch t contrast, BY-corrected across categories, with the same
///   minimum effect), not one significant cell.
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
            // A puzzle counts once per cell, however often its set file
            // repeats a tag (`all_themes: "fork fork"`).
            for i in 0..<n { for key in Set(keyOf(puzzles[i])) { members[key, default: []].append(i) } }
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
        let ma = moments(a), mb = moments(b)
        let difference = ma.mean - mb.mean
        let va = ma.variance / Double(a.count), vb = mb.variance / Double(b.count)
        let se = (va + vb).squareRoot()
        guard se > 0 else { return (difference, difference == 0 ? 1 : 0) }
        let t = difference / se
        let df = (va + vb) * (va + vb) / (va * va / Double(max(a.count - 1, 1)) + vb * vb / Double(max(b.count - 1, 1)))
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
