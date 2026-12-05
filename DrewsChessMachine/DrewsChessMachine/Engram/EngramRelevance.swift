import Foundation

// The relevance measures of the Engram frequency analysis
// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Second
// pass"). Raw frequency ranks empty squares and board edges first; these say
// what a pattern tells you: whether it predicts the game's result (outcome
// signal), whether it predicts the move played (move signal), whether its
// squares occur together more than chance (co-occurrence lift), and which
// frequent patterns hold pieces at all (non-trivial frequency). Every
// per-pattern measure uses only patterns seen at least `minimumCount` times.

enum EngramRelevance {
    /// Patterns seen fewer times than this are left out of every per-pattern
    /// measure (the plan's keep-rule threshold).
    static let minimumCount = 100
    /// Rows written per ranked list.
    static let listedPatterns = 1_000
    /// A window counts as non-trivial when it holds at least this many pieces.
    static let nonTrivialPieces = 2
    /// A pattern counts as winning (losing) for the side to move when its
    /// mean score sits at least this far above (below) the baseline.
    static let outcomeDeviationThreshold = 0.05
}

extension EngramFeatureVariant {
    /// Pieces (codes 1–12) among the nine slots of a key's patch.
    static func pieceCount(ofKey key: UInt64) -> Int {
        var patch = key & ((1 << patchBits) - 1)
        var pieces = 0
        for _ in 0..<9 {
            let code = patch % EngramSquareCodes.codeBase
            if code >= 1 && code <= 12 { pieces += 1 }
            patch /= EngramSquareCodes.codeBase
        }
        return pieces
    }
}

/// The most frequent patterns holding at least `EngramRelevance.nonTrivialPieces` pieces.
struct EngramNonTrivialPatterns {
    let variant: EngramFeatureSet
    /// Most frequent first; ties by ascending key.
    let top: [EngramVariantStatistics.TopPattern]
    /// Lookups that landed on a non-trivial pattern, and the share of all lookups.
    let lookups: Int
    let lookupShare: Double

    init(variant: EngramFeatureSet, counts: [UInt64: UInt32]) {
        self.variant = variant
        var total = 0
        var kept: [(key: UInt64, count: UInt32)] = []
        var keptLookups = 0
        for (key, count) in counts {
            total += Int(count)
            if variant.pieceCount(ofKey: key) >= EngramRelevance.nonTrivialPieces {
                kept.append((key, count))
                keptLookups += Int(count)
            }
        }
        kept.sort { $0.count != $1.count ? $0.count > $1.count : $0.key < $1.key }
        top = kept.prefix(EngramRelevance.listedPatterns).enumerated().map {
            .init(rank: $0.offset + 1, key: $0.element.key, count: Int($0.element.count))
        }
        lookups = keptLookups
        lookupShare = total > 0 ? Double(keptLookups) / Double(total) : 0
    }
}

/// Outcome signal: how far each frequent pattern's mean result for the side
/// to move sits from the mean over every sampled position.
///
/// Deviations are reported in score units (win 1, draw ½, loss 0), i.e. half
/// the deviation in z. `strength` = d_z / (σ_z / √n) ranks patterns by how
/// unlikely their deviation would be for n independent positions; lookups
/// within one game (and a position drawn twice) are not independent, so it
/// ranks without being a significance test.
struct EngramOutcomeSignal {
    struct Row: Equatable {
        let key: UInt64
        let count: Int
        /// Mean score (0…1) for the side to move when the pattern is present.
        let meanScore: Double
        /// meanScore − the baseline score.
        let deviation: Double
        let strength: Double
    }

    let variant: EngramFeatureSet
    /// Mean score over all sampled positions.
    let baselineScore: Double
    /// Standard deviation of z over all sampled positions.
    let sigmaZ: Double
    /// Patterns seen ≥ `minimumCount`, and the share of lookups they take.
    let eligiblePatterns: Int
    let eligibleLookupShare: Double
    /// Occurrence-weighted mean |deviation| (score units) over eligible patterns.
    let weightedMeanAbsDeviation: Double
    /// Share of all lookups on eligible patterns at least
    /// `outcomeDeviationThreshold` above (winning) or below (losing) the baseline.
    let winningLookupShare: Double
    let losingLookupShare: Double
    /// Occurrence-weighted mean deviation over eligible patterns above (below)
    /// the baseline: how much better (worse) the side to move does on them.
    let meanPositiveDeviation: Double
    let meanNegativeDeviation: Double
    /// The `listedPatterns` rows with the largest |strength|; ties by ascending key.
    let top: [Row]

    init(variant: EngramFeatureSet, tallies: [UInt64: EngramKeyTally],
         positions: Int, outcomeSum: Int, decisivePositions: Int) {
        precondition(positions > 0, "outcome signal needs at least one position")
        self.variant = variant
        let meanZ = Double(outcomeSum) / Double(positions)
        let varianceZ = max(0, Double(decisivePositions) / Double(positions) - meanZ * meanZ)
        sigmaZ = varianceZ.squareRoot()
        baselineScore = (meanZ + 1) / 2
        var rows: [Row] = []
        var total = 0
        var eligibleLookups = 0
        var weightedAbs = 0.0
        var winningLookups = 0
        var losingLookups = 0
        var positiveLookups = 0
        var negativeLookups = 0
        var positiveSum = 0.0
        var negativeSum = 0.0
        for (key, tally) in tallies {
            let n = Int(tally.count)
            total += n
            guard n >= EngramRelevance.minimumCount else { continue }
            let patternMeanZ = Double(tally.outcomeSum) / Double(n)
            let deviationZ = patternMeanZ - meanZ
            eligibleLookups += n
            let deviation = deviationZ / 2
            weightedAbs += Double(n) * abs(deviation)
            if deviation > 0 {
                positiveLookups += n
                positiveSum += Double(n) * deviation
            } else if deviation < 0 {
                negativeLookups += n
                negativeSum += Double(n) * deviation
            }
            if deviation >= EngramRelevance.outcomeDeviationThreshold { winningLookups += n }
            if deviation <= -EngramRelevance.outcomeDeviationThreshold { losingLookups += n }
            let strength = sigmaZ > 0 ? deviationZ / (sigmaZ / Double(n).squareRoot()) : 0
            rows.append(Row(key: key, count: n, meanScore: (patternMeanZ + 1) / 2,
                            deviation: deviationZ / 2, strength: strength))
        }
        eligiblePatterns = rows.count
        eligibleLookupShare = total > 0 ? Double(eligibleLookups) / Double(total) : 0
        weightedMeanAbsDeviation = eligibleLookups > 0 ? weightedAbs / Double(eligibleLookups) : 0
        winningLookupShare = total > 0 ? Double(winningLookups) / Double(total) : 0
        losingLookupShare = total > 0 ? Double(losingLookups) / Double(total) : 0
        meanPositiveDeviation = positiveLookups > 0 ? positiveSum / Double(positiveLookups) : 0
        meanNegativeDeviation = negativeLookups > 0 ? negativeSum / Double(negativeLookups) : 0
        rows.sort { abs($0.strength) != abs($1.strength) ? abs($0.strength) > abs($1.strength) : $0.key < $1.key }
        top = Array(rows.prefix(EngramRelevance.listedPatterns))
    }
}

/// Co-occurrence lift: a pattern's count divided by the count expected if
/// each of its nine slots held its code independently, at the frequency that
/// code has on that board square. The expected count sums over every centre
/// the variant allows: all 64 squares for the plain patch, the 8 squares of
/// its rank or file for `+rank` / `+file`, its one square for `+square`. A
/// slot outside the board must hold the off-board code (and one on the board
/// must not) for that centre to count; off-board slots contribute 1.
///
/// Only patterns seen ≥ `minimumCount` times holding ≥ `nonTrivialPieces`
/// pieces (owner, 2026-12-01: empty windows otherwise fill the top). Ranked
/// by `weight` = count × log₂(lift), the pattern's contribution to how
/// strongly the squares depend on one another: lift alone puts rare, dense
/// windows first (a product of nine frequencies is tiny), so the weighted
/// rank favours patterns that are both coherent and common.
struct EngramCooccurrenceLift {
    struct Row: Equatable {
        let key: UInt64
        let count: Int
        let expected: Double
        var lift: Double { Double(count) / expected }
        var weight: Double { Double(count) * log2(lift) }
    }

    let variant: EngramFeatureVariant
    /// The `listedPatterns` eligible patterns with the highest weight; ties by ascending key.
    let byWeight: [Row]
    /// The `listedPatterns` eligible patterns with the highest lift; ties by ascending key.
    let byLift: [Row]

    /// Centres a key of `variant` can sit on.
    static func centres(of variant: EngramFeatureVariant, decoded: EngramFeatureVariant.Decoded) -> [Int] {
        switch variant {
        case .patch3x3: return Array(0..<64)
        case .patch3x3Rank:
            guard let rank = decoded.rank else { preconditionFailure("a +rank key carries its rank") }
            return (0..<8).map { rank * 8 + $0 }
        case .patch3x3File:
            guard let file = decoded.file else { preconditionFailure("a +file key carries its file") }
            return (0..<8).map { $0 * 8 + file }
        case .patch3x3Square:
            guard let square = decoded.square else { preconditionFailure("a +square key carries its square") }
            return [square]
        }
    }

    /// Expected count of `key` under independence, summed over its variant's centres.
    static func expectedCount(of variant: EngramFeatureVariant, key: UInt64, squareCodeCounts: [[Int]],
                              positions: Int) -> Double {
        let decoded = variant.decode(key)
        var expected = 0.0
        for centre in centres(of: variant, decoded: decoded) {
            let rank = centre / 8
            let file = centre % 8
            var probability = 1.0
            slots: for dr in -1...1 {
                for df in -1...1 {
                    let code = decoded.slots[(dr + 1) * 3 + (df + 1)]
                    let r = rank + dr
                    let f = file + df
                    let onBoard = (0..<8).contains(r) && (0..<8).contains(f)
                    if !onBoard {
                        if code != EngramSquareCodes.offBoard { probability = 0; break slots }
                        continue
                    }
                    if code == EngramSquareCodes.offBoard { probability = 0; break slots }
                    probability *= Double(squareCodeCounts[r * 8 + f][Int(code)]) / Double(positions)
                }
            }
            expected += Double(positions) * probability
        }
        return expected
    }

    init(variant: EngramFeatureVariant, counts: [UInt64: UInt32], squareCodeCounts: [[Int]], positions: Int) {
        self.variant = variant
        var rows: [Row] = []
        for (key, count) in counts where Int(count) >= EngramRelevance.minimumCount
            && EngramFeatureVariant.pieceCount(ofKey: key) >= EngramRelevance.nonTrivialPieces {
            let expected = Self.expectedCount(of: variant, key: key, squareCodeCounts: squareCodeCounts,
                                              positions: positions)
            precondition(expected > 0, "a pattern seen \(count) times has every square's code seen")
            rows.append(Row(key: key, count: Int(count), expected: expected))
        }
        byWeight = Array(rows.sorted { $0.weight != $1.weight ? $0.weight > $1.weight : $0.key < $1.key }
            .prefix(EngramRelevance.listedPatterns))
        byLift = Array(rows.sorted { $0.lift != $1.lift ? $0.lift > $1.lift : $0.key < $1.key }
            .prefix(EngramRelevance.listedPatterns))
    }
}

/// The played move relative to a key's region, as the move signal codes it:
/// offsets (Δrank, Δfile) from the region's anchor square, each −7…+7.
enum EngramMoveCode {
    static let offsetSpan = 15
    /// Codes below this start in the region: offsetIndex(from) × 225 + offsetIndex(to).
    static let enteringBase = offsetSpan * offsetSpan * offsetSpan * offsetSpan

    /// Plan squares (rank × 8 + file, side-to-move frame) of a policy index's
    /// move. The policy index is in the encoder frame (`channel × 64 + row × 8
    /// + col`, the mover at rows 6–7), decoded geometrically as white-to-move
    /// (`PolicyEncoding.geometricDecode`; the frame is already the mover's),
    /// then plan rank = 7 − encoder row.
    static func planSquares(ofPolicyIndex index: Int) -> (from: Int, to: Int) {
        let channel = index / 64
        let row = (index % 64) / 8
        let col = index % 8
        guard let move = PolicyEncoding.geometricDecode(channel: channel, row: row, col: col, currentPlayer: .white) else {
            preconditionFailure("policy index \(index) is not a move on the board")
        }
        return ((7 - move.fromRow) * 8 + move.fromCol, (7 - move.toRow) * 8 + move.toCol)
    }

    static func offsetIndex(_ square: Int, anchor: Int) -> Int {
        (square / 8 - anchor / 8 + 7) * offsetSpan + (square % 8 - anchor % 8 + 7)
    }

    /// The move's code for `region`, or nil when it neither starts nor ends there.
    static func code(from: Int, to: Int, region: EngramFeatureSet.Region) -> Int? {
        if region.contains(from) {
            return offsetIndex(from, anchor: region.anchor) * offsetSpan * offsetSpan + offsetIndex(to, anchor: region.anchor)
        }
        if region.contains(to) { return enteringBase + offsetIndex(to, anchor: region.anchor) }
        return nil
    }

    /// The 3×3 window centred on `center`.
    static func code(from: Int, to: Int, center: Int) -> Int? {
        code(from: from, to: to, region: EngramFeatureSet.patch3x3.regions[center])
    }

    /// Readable form: offsets from the anchor, rank first, "+" up the board
    /// (toward the opponent): `(0,0)→(+1,0)` starts at the anchor and moves one
    /// rank up; `enters (+1,-1)` arrives on that square of the region.
    static func describe(_ code: Int) -> String {
        func offset(_ index: Int) -> String {
            func signed(_ v: Int) -> String { v > 0 ? "+\(v)" : "\(v)" }
            return "(\(signed(index / offsetSpan - 7)),\(signed(index % offsetSpan - 7)))"
        }
        if code >= enteringBase { return "enters " + offset(code - enteringBase) }
        let span2 = offsetSpan * offsetSpan
        return offset(code / span2) + "→" + offset(code % span2)
    }
}

/// Move counts per eligible pattern, gathered in the second pass.
final class EngramMoveCounter {
    struct Tally {
        var lookups = 0
        var involved = 0
        var moves: [Int: Int] = [:]

        mutating func record(_ code: Int?) {
            lookups += 1
            guard let code else { return }
            involved += 1
            moves[code, default: 0] += 1
        }
    }

    /// One map per stream (in `streams` order), keyed only by the patterns
    /// eligible for the move signal.
    private(set) var tallies: [[UInt64: Tally]]
    let streams: [EngramKeyStream]

    /// `eligible[i]`: the keys of `streams[i]` to track.
    init(streams: [EngramKeyStream], eligible: [[UInt64]]) {
        precondition(streams.count == eligible.count, "one eligible list per stream")
        self.streams = streams
        tallies = eligible.map { keys in Dictionary(uniqueKeysWithValues: keys.map { ($0, Tally()) }) }
    }

    convenience init(sets: [EngramFeatureSet], eligible: [[UInt64]]) {
        self.init(streams: sets.map(EngramKeyStream.of), eligible: eligible)
    }

    func count(_ codes: EngramSquareCodes, policyIndex: Int) {
        let move = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        for (index, stream) in streams.enumerated() {
            let regions = stream.regions
            stream.forEachKey(codes) { key, regionID in
                let code = regionID >= 0 ? EngramMoveCode.code(from: move.from, to: move.to, region: regions[regionID]) : nil
                // One in-place access; keys not eligible are skipped by the optional chain.
                tallies[index][key]?.record(code)
            }
        }
    }
}

/// Move signal of one variant: how much the pattern tells you about the
/// played move, over its eligible patterns' lookups.
///
/// H(move) is the entropy of the move code over every involved lookup of an
/// eligible pattern; H(move | pattern) the involved-lookup-weighted mean of
/// each pattern's own move entropy. Their difference is the move information
/// the pattern carries, in bits. Plug-in entropies are biased low at small
/// counts; the minimum counts limit that.
struct EngramMoveSignal {
    struct Row: Equatable {
        let key: UInt64
        let lookups: Int
        let involved: Int
        let topMove: Int
        let topMoveCount: Int
        let entropyBits: Double
        var involvementRate: Double { Double(involved) / Double(lookups) }
        var topMoveShare: Double { Double(topMoveCount) / Double(involved) }
    }

    let variant: EngramFeatureSet
    let lookups: Int
    let involved: Int
    let moveEntropyBits: Double
    let conditionalEntropyBits: Double
    var informationBits: Double { moveEntropyBits - conditionalEntropyBits }
    /// Patterns with ≥ `minimumCount` involved lookups, by top-move share (ties: key).
    let mostPredictable: [Row]
    /// Eligible patterns by involvement rate (ties: key).
    let mostInvolved: [Row]

    static func entropyBits<S: Sequence>(_ counts: S, total: Int) -> Double where S.Element == Int {
        guard total > 0 else { return 0 }
        var h = 0.0
        for c in counts where c > 0 {
            let p = Double(c) / Double(total)
            h -= p * log2(p)
        }
        return h
    }

    init(variant: EngramFeatureSet, tallies: [UInt64: EngramMoveCounter.Tally]) {
        self.variant = variant
        var marginal: [Int: Int] = [:]
        var lookups = 0
        var involved = 0
        var weightedConditional = 0.0
        var rows: [Row] = []
        for (key, t) in tallies where t.lookups > 0 {
            lookups += t.lookups
            involved += t.involved
            for (code, c) in t.moves { marginal[code, default: 0] += c }
            guard t.involved > 0 else {
                rows.append(Row(key: key, lookups: t.lookups, involved: 0, topMove: -1, topMoveCount: 0, entropyBits: 0))
                continue
            }
            let h = Self.entropyBits(t.moves.values, total: t.involved)
            weightedConditional += Double(t.involved) * h
            let top = t.moves.max { a, b in a.value != b.value ? a.value < b.value : a.key > b.key }
            guard let top else { preconditionFailure("an involved pattern has a move") }
            rows.append(Row(key: key, lookups: t.lookups, involved: t.involved, topMove: top.key,
                            topMoveCount: top.value, entropyBits: h))
        }
        self.lookups = lookups
        self.involved = involved
        moveEntropyBits = Self.entropyBits(marginal.values, total: involved)
        conditionalEntropyBits = involved > 0 ? weightedConditional / Double(involved) : 0
        mostPredictable = Array(rows.filter { $0.involved >= EngramRelevance.minimumCount }
            .sorted { $0.topMoveShare != $1.topMoveShare ? $0.topMoveShare > $1.topMoveShare : $0.key < $1.key }
            .prefix(EngramRelevance.listedPatterns))
        mostInvolved = Array(rows
            .sorted { $0.involvementRate != $1.involvementRate ? $0.involvementRate > $1.involvementRate : $0.key < $1.key }
            .prefix(EngramRelevance.listedPatterns))
    }
}

/// Impact: the training signal each frequent pattern carries over all its
/// occurrences, in bits, and how many rows hold most of a set's total
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Impact
/// and table sizing").
///
/// Ranked by impact = choice bits + outcome bits. Move bits = involved ×
/// KL(move | pattern ‖ move over the set's involved
/// lookups); outcome bits = n × KL(W/D/L | pattern ‖ W/D/L over all
/// positions). Each is Miller–Madow corrected (minus (k − 1) / (2 ln 2), k the
/// outcomes the pattern shows), floored at 0: a plug-in KL on n samples is
/// inflated by about that much even when the pattern says nothing. Summed over
/// patterns, the uncorrected terms are exactly the set's mutual information
/// with the move and with the result (times the lookups).
struct EngramImpact {
    struct Row: Equatable {
        let key: UInt64
        let count: Int
        let involved: Int
        let moveBits: Double
        /// Move bits beyond what the pattern's legal moves explain.
        let choiceBits: Double
        let outcomeBits: Double
        /// What the pattern's legal-move limits explain.
        var legalityBits: Double { moveBits - choiceBits }
        /// The ranking measure: choice + outcome.
        var impactBits: Double { choiceBits + outcomeBits }
    }

    static let coverageTargets = [0.5, 0.8, 0.9, 0.95]

    /// All eligible patterns, most impact first; ties by ascending key.
    let ranked: [Row]
    /// Σ max(0, impact): the total the row counts share.
    let totalBits: Double
    let totalMoveBits: Double
    let totalChoiceBits: Double
    let totalOutcomeBits: Double
    /// Involved lookups of the eligible patterns (the move pass's denominator).
    let involvedLookups: Int
    /// Lookups of the set (eligible or not), for bits per lookup.
    let lookups: Int
    /// Fewest top-impact patterns holding each `coverageTargets` share of `totalBits`.
    let rowsForShare: [(target: Double, rows: Int)]

    static func klBits(_ counts: [Int], total: Int, reference: [Double]) -> Double {
        guard total > 0 else { return 0 }
        var kl = 0.0
        for (c, q) in zip(counts, reference) where c > 0 {
            let p = Double(c) / Double(total)
            precondition(q > 0, "a seen outcome has a nonzero reference probability")
            kl += p * log2(p / q)
        }
        return kl
    }

    static func corrected(_ bits: Double, outcomes k: Int) -> Double {
        max(0, bits - Double(max(0, k - 1)) / (2 * log(2)))
    }

    init(tallies: [UInt64: EngramKeyTally], moves: [UInt64: EngramMoveCounter.Tally]?,
         choices: [UInt64: EngramChoiceCounter.Tally]?,
         positions: Int, outcomeSum: Int, decisivePositions: Int) {
        let wins = (decisivePositions + outcomeSum) / 2
        let losses = (decisivePositions - outcomeSum) / 2
        let draws = positions - decisivePositions
        let resultReference = [wins, draws, losses].map { Double($0) / Double(positions) }
        var marginal: [Int: Int] = [:]
        var involvedTotal = 0
        if let moves {
            for t in moves.values {
                involvedTotal += t.involved
                for (code, c) in t.moves { marginal[code, default: 0] += c }
            }
        }
        var rows: [Row] = []
        var lookups = 0
        for (key, tally) in tallies {
            lookups += Int(tally.count)
            guard Int(tally.count) >= EngramRelevance.minimumCount else { continue }
            let r = tally.results
            let resultCounts = [r.wins, r.draws, r.losses]
            let outcomeBits = Self.corrected(Double(tally.count) * Self.klBits(resultCounts, total: Int(tally.count),
                                                                                 reference: resultReference),
                                             outcomes: resultCounts.filter { $0 > 0 }.count)
            var moveBits = 0.0
            var choiceBits = 0.0
            var involved = 0
            if let t = moves?[key], t.involved > 0 {
                involved = t.involved
                var kl = 0.0
                for (code, c) in t.moves {
                    let p = Double(c) / Double(t.involved)
                    let q = Double(marginal[code] ?? 0) / Double(involvedTotal)
                    kl += p * log2(p / q)
                }
                moveBits = Self.corrected(Double(t.involved) * kl, outcomes: t.moves.count)
                if let c = choices?[key] {
                    precondition(c.lookups == t.involved, "the choice pass saw the move pass's involved lookups")
                    // Same correction as move bits (the pattern's distribution is
                    // fitted on these lookups); not floored: a pattern can predict
                    // worse than a uniform legal pick.
                    choiceBits = c.bits - Double(max(0, t.moves.count - 1)) / (2 * log(2))
                }
            }
            rows.append(Row(key: key, count: Int(tally.count), involved: involved, moveBits: moveBits,
                            choiceBits: choiceBits, outcomeBits: outcomeBits))
        }
        rows.sort { $0.impactBits != $1.impactBits ? $0.impactBits > $1.impactBits : $0.key < $1.key }
        ranked = rows
        self.lookups = lookups
        totalMoveBits = rows.reduce(0) { $0 + $1.moveBits }
        totalChoiceBits = rows.reduce(0) { $0 + $1.choiceBits }
        totalOutcomeBits = rows.reduce(0) { $0 + $1.outcomeBits }
        involvedLookups = rows.reduce(0) { $0 + $1.involved }
        let total = rows.reduce(0) { $0 + max(0, $1.impactBits) }
        totalBits = total
        rowsForShare = Self.coverageTargets.map { target in
            guard total > 0 else { return (target, 0) }
            var cumulative = 0.0
            for (i, row) in rows.enumerated() {
                cumulative += max(0, row.impactBits)
                if cumulative >= target * total { return (target, i + 1) }
            }
            return (target, rows.count)
        }
    }
}

/// CSV text for the relevance outputs (same fixed number formats as
/// `EngramFrequencyCSV`).
enum EngramRelevanceCSV {
    static let share = EngramFrequencyCSV.share

    static func nonTrivial(_ s: EngramNonTrivialPatterns, totalLookups: Int) -> String {
        var text = "rank,key,count,share_of_lookups,pieces,pattern\n"
        for p in s.top {
            text += "\(p.rank),\(p.key),\(p.count),\(share(Double(p.count) / Double(totalLookups))),"
                + "\(s.variant.pieceCount(ofKey: p.key)),\(s.variant.readable(p.key))\n"
        }
        return text
    }

    static func outcome(_ s: EngramOutcomeSignal) -> String {
        var text = "rank,key,count,mean_score,deviation,strength,pattern\n"
        for (i, r) in s.top.enumerated() {
            text += "\(i + 1),\(r.key),\(r.count),\(share(r.meanScore)),\(share(r.deviation)),"
                + "\(String(format: "%.3f", r.strength)),\(s.variant.readable(r.key))\n"
        }
        return text
    }

    static func lift(_ rows: [EngramCooccurrenceLift.Row], variant: EngramFeatureVariant) -> String {
        var text = "rank,key,count,expected,lift,weight_bits,pattern\n"
        for (i, r) in rows.enumerated() {
            text += "\(i + 1),\(r.key),\(r.count),\(String(format: "%.3f", r.expected)),"
                + "\(String(format: "%.3f", r.lift)),\(String(format: "%.1f", r.weight)),\(variant.readable(r.key))\n"
        }
        return text
    }

    static func moves(_ rows: [EngramMoveSignal.Row], variant: EngramFeatureSet) -> String {
        var text = "rank,key,lookups,involved,involvement_rate,top_move,top_move_share,move_entropy_bits,pattern\n"
        for (i, r) in rows.enumerated() {
            // Quoted: the move's readable form contains commas.
            let top = r.involved > 0 ? "\"\(EngramMoveCode.describe(r.topMove))\"" : ""
            let topShare = r.involved > 0 ? share(r.topMoveShare) : ""
            text += "\(i + 1),\(r.key),\(r.lookups),\(r.involved),\(share(r.involvementRate)),\(top),\(topShare),"
                + "\(String(format: "%.4f", r.entropyBits)),\(variant.readable(r.key))\n"
        }
        return text
    }

    static func summary(outcome: [EngramOutcomeSignal], nonTrivial: [EngramNonTrivialPatterns]) -> String {
        var text = "variant,baseline_score,sigma_z,eligible_patterns,eligible_lookup_share,"
            + "weighted_mean_abs_score_deviation,nontrivial_lookup_share,winning_lookup_share,losing_lookup_share,"
            + "mean_positive_deviation,mean_negative_deviation\n"
        for (o, n) in zip(outcome, nonTrivial) {
            text += "\(o.variant.rawValue),\(share(o.baselineScore)),\(share(o.sigmaZ)),\(o.eligiblePatterns),"
                + "\(share(o.eligibleLookupShare)),\(share(o.weightedMeanAbsDeviation)),\(share(n.lookupShare)),"
                + "\(share(o.winningLookupShare)),\(share(o.losingLookupShare)),"
                + "\(share(o.meanPositiveDeviation)),\(share(o.meanNegativeDeviation))\n"
        }
        return text
    }

    static func moveSummary(_ all: [EngramMoveSignal]) -> String {
        var text = "variant,eligible_lookups,involved_lookups,involvement_rate,move_entropy_bits,"
            + "conditional_entropy_bits,information_bits\n"
        for m in all {
            text += "\(m.variant.rawValue),\(m.lookups),\(m.involved),"
                + "\(share(m.lookups > 0 ? Double(m.involved) / Double(m.lookups) : 0)),"
                + "\(String(format: "%.4f", m.moveEntropyBits)),\(String(format: "%.4f", m.conditionalEntropyBits)),"
                + "\(String(format: "%.4f", m.informationBits))\n"
        }
        return text
    }

    static func impact(_ s: EngramImpact, variant: EngramFeatureSet) -> String {
        var text = "rank,key,count,involved,move_bits,choice_bits,legality_bits,outcome_bits,impact_bits,cumulative_share,pattern\n"
        var cumulative = 0.0
        let f1 = { (v: Double) in String(format: "%.1f", v) }
        for (i, r) in s.ranked.prefix(EngramRelevance.listedPatterns).enumerated() {
            cumulative += max(0, r.impactBits)
            text += "\(i + 1),\(r.key),\(r.count),\(r.involved),\(f1(r.moveBits)),\(f1(r.choiceBits)),\(f1(r.legalityBits)),"
                + "\(f1(r.outcomeBits)),\(f1(r.impactBits)),\(share(s.totalBits > 0 ? cumulative / s.totalBits : 0)),"
                + "\(variant.readable(r.key))\n"
        }
        return text
    }

    static func impactSummary(_ all: [(set: EngramFeatureSet, impact: EngramImpact)]) -> String {
        var text = "variant,lookups,eligible_patterns,involved_lookups,involvement_rate,total_bits,move_bits,choice_bits,"
            + "legality_bits,outcome_bits,bits_per_lookup,choice_bits_per_lookup,outcome_bits_per_lookup,"
            + "move_bits_per_involved,choice_bits_per_involved,rows_for_50pct,rows_for_80pct,rows_for_90pct,rows_for_95pct\n"
        for (set, m) in all {
            let perLookup = { (b: Double) in String(format: "%.6f", m.lookups > 0 ? b / Double(m.lookups) : 0) }
            let perInvolved = { (b: Double) in String(format: "%.6f", m.involvedLookups > 0 ? b / Double(m.involvedLookups) : 0) }
            let f0 = { (v: Double) in String(format: "%.0f", v) }
            text += "\(set.rawValue),\(m.lookups),\(m.ranked.count),\(m.involvedLookups),"
                + "\(share(m.lookups > 0 ? Double(m.involvedLookups) / Double(m.lookups) : 0)),"
                + "\(f0(m.totalBits)),\(f0(m.totalMoveBits)),\(f0(m.totalChoiceBits)),"
                + "\(f0(m.totalMoveBits - m.totalChoiceBits)),\(f0(m.totalOutcomeBits)),"
                + "\(perLookup(m.totalBits)),\(perLookup(m.totalChoiceBits)),\(perLookup(m.totalOutcomeBits)),"
                + "\(perInvolved(m.totalMoveBits)),\(perInvolved(m.totalChoiceBits)),"
                + m.rowsForShare.map { String($0.rows) }.joined(separator: ",") + "\n"
        }
        return text
    }

    /// What a set adds on top of the 3×3 patch, per involved lookup of the 3×3
    /// window (decision T2 limits it to sets keyed per square).
    struct OverlapRow {
        let name: String
        let method: String
        let set: EngramImpact
        let patch: EngramImpact
    }

    static func overlap(_ rows: [OverlapRow]) -> String {
        var text = "comparison,method,involved_lookups,move_bits_per_involved,patch_move_bits_per_involved,"
            + "added_move_bits_per_involved,choice_bits_per_involved,patch_choice_bits_per_involved,added_choice_bits_per_involved\n"
        let per = { (b: Double, n: Int) in n > 0 ? b / Double(n) : 0 }
        let f = { (v: Double) in String(format: "%.6f", v) }
        for r in rows {
            let sm = per(r.set.totalMoveBits, r.set.involvedLookups), pm = per(r.patch.totalMoveBits, r.patch.involvedLookups)
            let sc = per(r.set.totalChoiceBits, r.set.involvedLookups), pc = per(r.patch.totalChoiceBits, r.patch.involvedLookups)
            text += "\(r.name),\(r.method),\(r.set.involvedLookups),\(f(sm)),\(f(pm)),\(f(sm - pm)),\(f(sc)),\(f(pc)),\(f(sc - pc))\n"
        }
        return text
    }

    /// Held-out choice bits per stream (fifth pass).
    static func heldOut(_ scorer: EngramHeldOutScorer) -> String {
        var text = "stream,scored_involved_lookups,held_out_choice_bits,held_out_choice_bits_per_involved\n"
        for (stream, t) in zip(scorer.streams, scorer.tallies) {
            let per = t.lookups > 0 ? t.bits / Double(t.lookups) : 0
            text += "\(stream.name),\(t.lookups),\(String(format: "%.0f", t.bits)),\(String(format: "%.6f", per))\n"
        }
        return text
    }

    /// What each set adds to the 3×3 patch on held-out lookups, with the patch
    /// scored on the same lookups (fifth pass). `patch_bits_per_involved_all`
    /// is the patch over all its own involved lookups: the difference from
    /// the matched figure is the selection effect the fourth pass's overlap
    /// included.
    static func heldOutOverlap(_ scorer: EngramHeldOutScorer, methods: [String: String]) -> String {
        var text = "comparison,method,matched_lookups,set_bits_per_involved,patch_bits_per_involved_matched,"
            + "added_bits_per_involved,patch_bits_per_involved_all\n"
        guard let patchIndex = scorer.patchStreamIndex else { return text }
        let patch = scorer.tallies[patchIndex]
        let patchAll = patch.lookups > 0 ? patch.bits / Double(patch.lookups) : 0
        let f = { (v: Double) in String(format: "%.6f", v) }
        for index in scorer.comparisonStreamIndices {
            guard let m = scorer.matched[index] else { preconditionFailure("every comparison has a matched tally") }
            let name = scorer.streams[index].name
            guard let method = methods[name] else { preconditionFailure("no overlap method named for \(name)") }
            let set = m.lookups > 0 ? m.setBits / Double(m.lookups) : 0
            let patchMatched = m.lookups > 0 ? m.patchBits / Double(m.lookups) : 0
            text += "\(name),\(method),\(m.lookups),\(f(set)),\(f(patchMatched)),\(f(set - patchMatched)),\(f(patchAll))\n"
        }
        return text
    }

    /// Separate tables vs the joint key (seventh pass), one row per pairable
    /// set, all per involved lookup over the joint key's matched lookups: the
    /// patch alone, the set alone over the patch's window, their arithmetic,
    /// geometric and product combinations, the best log-linear pair, and the
    /// joint key. The best pair is picked on these same scored lookups.
    static func heldOutSeparate(_ scorer: EngramHeldOutScorer) -> String {
        var text = "set,matched_lookups,patch_bits_per_involved,other_window_bits_per_involved,"
            + "arithmetic_bits_per_involved,geometric_bits_per_involved,product_bits_per_involved,"
            + "best_loglinear_a,best_loglinear_b,best_loglinear_bits_per_involved,joint_bits_per_involved,"
            + "best_loglinear_selection\n"
        let f = { (v: Double) in String(format: "%.6f", v) }
        let geometric = EngramTableCombination.gridIndex(a: 0.5, b: 0.5)
        let product = EngramTableCombination.gridIndex(a: 1, b: 1)
        for (comparison, s) in zip(scorer.separateComparisons, scorer.separate) {
            guard let m = scorer.matched[comparison.jointStreamIndex] else {
                preconditionFailure("every separate comparison's joint key has a matched tally")
            }
            precondition(s.lookups == m.lookups, "the combinations cover exactly the joint key's matched lookups")
            guard s.lookups > 0 else {
                // No matched lookup (no joint key reached the minimum count): no scores, no winner.
                text += "\(comparison.set.rawValue),0,,,,,,,,,,no matched lookups\n"
                continue
            }
            let per = { (bits: Double) in bits / Double(s.lookups) }
            var best = 0
            for index in s.logLinearBits.indices where s.logLinearBits[index] > s.logLinearBits[best] { best = index }
            let (a, b) = EngramTableCombination.exponents(ofGridIndex: best)
            text += "\(comparison.set.rawValue),\(s.lookups),\(f(per(m.patchBits))),\(f(per(s.otherBits))),"
                + "\(f(per(s.arithmeticBits))),\(f(per(s.logLinearBits[geometric]))),\(f(per(s.logLinearBits[product]))),"
                + "\(a),\(b),\(f(per(s.logLinearBits[best]))),\(f(per(m.setBits))),"
                + "best of \(EngramTableCombination.gridSize) grid pairs chosen on the scored lookups\n"
        }
        return text
    }
}
