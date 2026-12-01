import Foundation

/// One key's tally: how often it was looked up, and the sum of the sampled
/// positions' outcomes z (+1 win / 0 draw / −1 loss for the side to move)
/// over those lookups, for the outcome signal.
struct EngramKeyTally: Equatable {
    var count: UInt32 = 0
    var outcomeSum: Int32 = 0
    /// Lookups whose outcome was decisive (z ≠ 0); with `outcomeSum` it splits
    /// the count into wins, draws and losses.
    var decisive: UInt32 = 0

    mutating func add(outcome: Int32) {
        count += 1
        outcomeSum += outcome
        if outcome != 0 { decisive += 1 }
    }

    /// (wins, draws, losses) for the side to move.
    var results: (wins: Int, draws: Int, losses: Int) {
        let sum = Int(outcomeSum), d = Int(decisive)
        return ((d + sum) / 2, Int(count) - d, (d - sum) / 2)
    }
}

/// Exact occurrence counts of every 3×3-family key over a stream of
/// positions, and the statistics the frequency analysis reports from them
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Counting
/// and metrics" and "Second pass"). Keys are counted exactly — no hashing —
/// so the counts are the patterns' real frequencies.
///
/// Besides the per-key tallies it keeps the position-level totals the
/// relevance measures need: the outcome sum and the number of decisive
/// positions (z² = 1), for the outcome baseline and its spread, and how often
/// each absolute square held each code, for the co-occurrence lift.
///
/// Single-threaded: the analysis command feeds positions one at a time.
final class EngramFrequencyCounter {
    /// The feature sets this counter counts, in output order.
    let sets: [EngramFeatureSet]

    /// One map per variant, in `variants` order.
    private(set) var tallies: [[UInt64: EngramKeyTally]]
    private(set) var positions = 0
    /// Σ z over positions.
    private(set) var outcomeSum = 0
    /// Positions with z ≠ 0 (= Σ z², since z ∈ {−1, 0, +1}).
    private(set) var decisivePositions = 0
    /// `squareCodeCounts[square][code]`: positions with `code` (0…12) on plan square `square`.
    private(set) var squareCodeCounts: [[Int]]

    /// Joint (patch, set) keys for the overlap measure: one per pairable set
    /// counted alongside the 3×3 patch.
    let joints: [EngramJointKeys]

    init(sets: [EngramFeatureSet]) {
        precondition(!sets.isEmpty, "count at least one feature set")
        self.sets = sets
        joints = sets.contains(.patch3x3)
            ? EngramJointKeys.pairable.filter { sets.contains($0) }.map { EngramJointKeys(other: $0) }
            : []
        tallies = Array(repeating: [:], count: sets.count)
        squareCodeCounts = Array(repeating: Array(repeating: 0, count: 13), count: 64)
    }

    /// Count one position. `outcome` is its z for the side to move.
    func count(_ codes: EngramSquareCodes, outcome: Int) {
        precondition((-1...1).contains(outcome), "an outcome is −1, 0 or +1, got \(outcome)")
        let z = Int32(outcome)
        for square in 0..<64 {
            squareCodeCounts[square][Int(codes.codes[square])] += 1
        }
        for (index, set) in sets.enumerated() {
            set.forEachKey(codes) { key, _ in
                tallies[index][key, default: EngramKeyTally()].add(outcome: z)
            }
        }
        for joint in joints { joint.count(codes, outcome: z) }
        positions += 1
        outcomeSum += outcome
        if outcome != 0 { decisivePositions += 1 }
    }

    /// Occurrence counts of the variant at `index` (in `variants` order).
    func counts(at index: Int) -> [UInt64: UInt32] {
        tallies[index].mapValues(\.count)
    }

    func counts(of variant: EngramFeatureSet) -> [UInt64: UInt32] {
        counts(at: index(of: variant))
    }

    func index(of variant: EngramFeatureSet) -> Int {
        guard let index = sets.firstIndex(of: variant) else {
            preconditionFailure("\(variant) is not counted")
        }
        return index
    }
}

/// The reported statistics of one variant's counts at one checkpoint.
struct EngramVariantStatistics {
    static let coverageThresholds = [1, 2, 5, 10, 100, 1_000]
    static let topMassSizes = [10_000, 100_000, 1_000_000, 10_000_000]
    static let coverageTargets = [0.5, 0.8, 0.9, 0.95]
    static let dumpedTopPatterns = 1_000

    struct HistogramRow: Equatable {
        /// Times a pattern was seen.
        let timesSeen: Int
        /// Patterns seen exactly `timesSeen` times.
        let patterns: Int
        var occurrences: Int { timesSeen * patterns }
    }

    struct TopPattern: Equatable {
        let rank: Int
        let key: UInt64
        let count: Int
    }

    let variant: EngramFeatureSet
    /// Lookups counted: 64 per position.
    let lookups: Int
    let distinct: Int
    /// Ascending by `timesSeen`.
    let histogram: [HistogramRow]
    /// Share of lookups on patterns seen at least k times, per
    /// `coverageThresholds`.
    let coverage: [(threshold: Int, share: Double)]
    /// Share of lookups covered by the most frequent N patterns, per
    /// `topMassSizes` (all of them when fewer patterns exist).
    let topMass: [(patterns: Int, share: Double)]
    /// Fewest most-frequent patterns covering each `coverageTargets` share.
    let patternsForCoverage: [(target: Double, patterns: Int)]
    /// Most frequent first; ties by ascending key, so the dump is deterministic.
    let topPatterns: [TopPattern]

    var singletonPatterns: Int { histogram.first { $0.timesSeen == 1 }?.patterns ?? 0 }

    init(variant: EngramFeatureSet, counts: [UInt64: UInt32]) {
        var byTimesSeen: [Int: Int] = [:]
        var lookups = 0
        for count in counts.values {
            byTimesSeen[Int(count), default: 0] += 1
            lookups += Int(count)
        }
        let histogram = byTimesSeen.keys.sorted().map { HistogramRow(timesSeen: $0, patterns: byTimesSeen[$0] ?? 0) }
        let total = Double(lookups)

        // Cumulative mass from the most frequent pattern down, walked over
        // the histogram (descending times seen) instead of a sort of every
        // count.
        let descending = Array(histogram.reversed())
        func mass(ofTop n: Int) -> Int {
            var remaining = n
            var covered = 0
            for row in descending where remaining > 0 {
                let taken = min(remaining, row.patterns)
                covered += taken * row.timesSeen
                remaining -= taken
            }
            return covered
        }
        func patterns(covering target: Double) -> Int {
            let needed = (target * total).rounded(.up)
            var covered = 0
            var patterns = 0
            for row in descending {
                let remaining = needed - Double(covered)
                if remaining <= 0 { break }
                let take = min(row.patterns, Int((remaining / Double(row.timesSeen)).rounded(.up)))
                covered += take * row.timesSeen
                patterns += take
            }
            return patterns
        }

        self.variant = variant
        self.distinct = counts.count
        self.lookups = lookups
        self.histogram = histogram
        self.coverage = Self.coverageThresholds.map { threshold in
            let covered = histogram.filter { $0.timesSeen >= threshold }.reduce(0) { $0 + $1.occurrences }
            return (threshold, total > 0 ? Double(covered) / total : 0)
        }
        self.topMass = Self.topMassSizes.map { n in (n, total > 0 ? Double(mass(ofTop: n)) / total : 0) }
        self.patternsForCoverage = Self.coverageTargets.map { ($0, patterns(covering: $0)) }

        let ordered = counts.sorted { a, b in a.value != b.value ? a.value > b.value : a.key < b.key }
        self.topPatterns = ordered.prefix(Self.dumpedTopPatterns).enumerated().map {
            TopPattern(rank: $0.offset + 1, key: $0.element.key, count: Int($0.element.value))
        }
    }
}

/// How a later checkpoint's patterns relate to an earlier one's.
struct EngramVariantGrowth {
    static let thresholds = [2, 10, 100]

    struct Row: Equatable {
        let threshold: Int
        /// Patterns seen at least `threshold` times now.
        let atLeastNow: Int
        /// …of which the earlier checkpoint never saw.
        let unseenBefore: Int
        /// …of which the earlier checkpoint saw fewer than `threshold` times
        /// (includes `unseenBefore`).
        let belowBefore: Int
    }

    let variant: EngramFeatureSet
    let distinctBefore: Int
    let distinctNow: Int
    let rows: [Row]

    init(variant: EngramFeatureSet, before: [UInt64: UInt32], now: [UInt64: UInt32]) {
        self.variant = variant
        distinctBefore = before.count
        distinctNow = now.count
        rows = Self.thresholds.map { threshold in
            var atLeast = 0
            var unseen = 0
            var below = 0
            for (key, count) in now where Int(count) >= threshold {
                atLeast += 1
                let earlier = Int(before[key] ?? 0)
                if earlier == 0 { unseen += 1 }
                if earlier < threshold { below += 1 }
            }
            return Row(threshold: threshold, atLeastNow: atLeast, unseenBefore: unseen, belowBefore: below)
        }
    }
}

/// CSV text for the analysis's output files. Numbers are written in one
/// fixed format (integers plain, shares with 9 decimals) so equal results
/// give byte-identical files.
enum EngramFrequencyCSV {
    static func share(_ value: Double) -> String { String(format: "%.9f", value) }

    static func histogram(_ s: EngramVariantStatistics) -> String {
        var text = "times_seen,patterns,occurrences\n"
        for row in s.histogram { text += "\(row.timesSeen),\(row.patterns),\(row.occurrences)\n" }
        return text
    }

    static func coverage(_ s: EngramVariantStatistics) -> String {
        var text = "min_times_seen,share_of_lookups\n"
        for row in s.coverage { text += "\(row.threshold),\(share(row.share))\n" }
        return text
    }

    static func mass(_ s: EngramVariantStatistics) -> String {
        var text = "kind,value,result\n"
        for row in s.topMass { text += "top_patterns_share,\(row.patterns),\(share(row.share))\n" }
        for row in s.patternsForCoverage { text += "patterns_for_share,\(share(row.target)),\(row.patterns)\n" }
        return text
    }

    static func top(_ s: EngramVariantStatistics) -> String {
        var text = "rank,key,count,share_of_lookups,pattern\n"
        let total = Double(s.lookups)
        for p in s.topPatterns {
            text += "\(p.rank),\(p.key),\(p.count),\(share(Double(p.count) / total)),\(s.variant.readable(p.key))\n"
        }
        return text
    }

    static func summary(_ all: [EngramVariantStatistics], positions: Int) -> String {
        var text = "variant,positions,lookups,distinct,singleton_patterns,singleton_pattern_share,"
            + "singleton_occurrence_share,coverage_min100,patterns_for_90pct\n"
        for s in all {
            let singletons = s.singletonPatterns
            let coverage100 = s.coverage.first { $0.threshold == 100 }?.share ?? 0
            let for90 = s.patternsForCoverage.first { $0.target == 0.9 }?.patterns ?? 0
            text += "\(s.variant.rawValue),\(positions),\(s.lookups),\(s.distinct),\(singletons),"
                + "\(share(s.distinct > 0 ? Double(singletons) / Double(s.distinct) : 0)),"
                + "\(share(s.lookups > 0 ? Double(singletons) / Double(s.lookups) : 0)),"
                + "\(share(coverage100)),\(for90)\n"
        }
        return text
    }

    static func growth(_ all: [EngramVariantGrowth], positionsBefore: Int, positionsNow: Int) -> String {
        var text = "variant,positions_before,positions_now,distinct_before,distinct_now,min_times_seen,"
            + "patterns_now,unseen_before,below_threshold_before\n"
        for g in all {
            for row in g.rows {
                text += "\(g.variant.rawValue),\(positionsBefore),\(positionsNow),\(g.distinctBefore),\(g.distinctNow),"
                    + "\(row.threshold),\(row.atLeastNow),\(row.unseenBefore),\(row.belowBefore)\n"
            }
        }
        return text
    }
}
