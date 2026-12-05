import Foundation

/// Held-out choice bits and the matched overlap with the 3×3 patch
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Fifth
/// pass").
///
/// Why held out: the in-sample choice bits (`EngramChoiceCounter`) score each
/// pattern's move distribution on the very lookups it was counted from. A
/// finer key sees fewer lookups per pattern, so its distribution fits more
/// noise and scores better in-sample whether or not it predicts anything —
/// the pawn window looked useful at 3M positions and fell five-fold at 16M.
/// Here the distributions come from one half of the positions (pass 4,
/// `EngramMoveCounter` fed the fit half) and are scored on the other.
///
/// Why matched: the fourth pass's overlap subtracted the patch's bits over all
/// of the patch's involved lookups from a finer key's bits over only its own
/// eligible lookups — the common positions, where the move is easier to
/// predict anyway. The matched comparison scores the patch on exactly the
/// lookups where the finer key is eligible and involved, at the same square.
///
/// Seventh pass: on each joint key's matched lookups, the patch's and the
/// other set's separate distributions over the same 3×3 window
/// (`EngramJointKeys.windowStream(of:)`) combined (`EngramTableCombination`),
/// to tell whether two separate tables would capture what the joint key does.
final class EngramHeldOutScorer {
    /// Krichevsky–Trofimov: half a count per legal code (owner-noted decision, fifth pass).
    static let pseudocount = 0.5

    struct Tally: Equatable {
        var lookups = 0
        var bits = 0.0
    }

    /// One comparison's sums over the lookups where its key is eligible and involved.
    struct Matched: Equatable {
        var lookups = 0
        var setBits = 0.0
        var patchBits = 0.0
    }

    /// Seventh pass: a joint (patch, `set`) key's comparison, scored against
    /// the patch's and `set`'s separate distributions over the same window.
    struct SeparateComparison: Equatable {
        let set: EngramFeatureSet
        /// The joint key's stream; one of `comparisonStreamIndices`.
        let jointStreamIndex: Int
        /// `EngramJointKeys.windowStream(of: set)`.
        let windowStreamIndex: Int
    }

    /// Seventh pass sums over a joint key's matched lookups (the patch's and
    /// the joint key's bits on those lookups are `matched[jointStreamIndex]`'s).
    struct Separate: Equatable {
        var lookups = 0
        /// The window-restricted set alone.
        var otherBits = 0.0
        var arithmeticBits = 0.0
        /// By `EngramTableCombination.gridIndex`.
        var logLinearBits = [Double](repeating: 0, count: EngramTableCombination.gridSize)
    }

    let streams: [EngramKeyStream]
    /// Index of the 3×3 patch's stream, or nil when the patch is not counted
    /// (then nothing is matched).
    let patchStreamIndex: Int?
    /// Streams compared with the patch: keyed per square over the patch's own
    /// 3×3 windows (region ID = square), checked at init.
    let comparisonStreamIndices: [Int]
    let separateComparisons: [SeparateComparison]
    /// Per stream: scored involved lookups and their held-out bits.
    private(set) var tallies: [Tally]
    /// Per comparison stream index.
    private(set) var matched: [Int: Matched]
    /// Parallel to `separateComparisons`.
    private(set) var separate: [Separate]
    /// Involved lookups whose played move was not among the rebuilt position's
    /// legal moves touching the region (still scored). Expected 0.
    private(set) var playedNotLegal = 0

    private let eligible: [Set<UInt64>]
    private let distributions: [[UInt64: [Int: Int]]]
    /// Joint stream index → position in `separateComparisons`.
    private let separateSlotByJoint: [Int: Int]
    private let windowStreamIndices: Set<Int>

    /// One scored lookup, kept per square for the patch and the window
    /// streams so a joint key's lookup at that square can combine them.
    private struct Lookup {
        let legalCodes: [Int]
        let playedIndex: Int
        let legalCounts: [Int]
        let bits: Double
    }

    /// - Parameters:
    ///   - eligible: per stream, the patterns scored (pass 1's ≥ minimum-count keys).
    ///   - fitTallies: per stream, pass 4's move counts from the fit half.
    init(streams: [EngramKeyStream], eligible: [[UInt64]], fitTallies: [[UInt64: EngramMoveCounter.Tally]],
         patchStreamIndex: Int?, comparisonStreamIndices: [Int], separateComparisons: [SeparateComparison] = []) {
        precondition(streams.count == eligible.count && streams.count == fitTallies.count, "one list per stream")
        precondition(patchStreamIndex != nil || comparisonStreamIndices.isEmpty, "a comparison needs the patch")
        precondition(patchStreamIndex != nil || separateComparisons.isEmpty, "a separate comparison needs the patch")
        func isKeyedOverThePatchWindows(_ index: Int) -> Bool {
            guard let patchStreamIndex else { return false }
            let regions = streams[index].regions
            let patchRegions = streams[patchStreamIndex].regions
            return index != patchStreamIndex && regions.count == patchRegions.count
                && zip(regions, patchRegions).allSatisfy { $0.anchor == $1.anchor && $0.mask == $1.mask }
        }
        for index in comparisonStreamIndices {
            precondition(isKeyedOverThePatchWindows(index), "\(streams[index].name) is not keyed over the patch's 3×3 windows")
        }
        for comparison in separateComparisons {
            precondition(comparisonStreamIndices.contains(comparison.jointStreamIndex),
                         "the joint key \(streams[comparison.jointStreamIndex].name) is a matched comparison")
            precondition(isKeyedOverThePatchWindows(comparison.windowStreamIndex)
                         && !comparisonStreamIndices.contains(comparison.windowStreamIndex),
                         "\(streams[comparison.windowStreamIndex].name) is a window stream, not a comparison")
        }
        let windowStreamIndices = Set(separateComparisons.map(\.windowStreamIndex))
        precondition(windowStreamIndices.count == separateComparisons.count
                     && Set(separateComparisons.map(\.jointStreamIndex)).count == separateComparisons.count,
                     "each separate comparison has its own joint and window streams")
        self.streams = streams
        self.patchStreamIndex = patchStreamIndex
        self.comparisonStreamIndices = comparisonStreamIndices
        self.separateComparisons = separateComparisons
        self.eligible = eligible.map(Set.init)
        distributions = fitTallies.map { $0.compactMapValues { $0.involved > 0 ? $0.moves : nil } }
        tallies = Array(repeating: Tally(), count: streams.count)
        matched = Dictionary(uniqueKeysWithValues: comparisonStreamIndices.map { ($0, Matched()) })
        separate = Array(repeating: Separate(), count: separateComparisons.count)
        separateSlotByJoint = Dictionary(uniqueKeysWithValues: separateComparisons.enumerated().map { ($1.jointStreamIndex, $0) })
        self.windowStreamIndices = windowStreamIndices
    }

    /// Score one held-out position.
    func count(_ codes: EngramSquareCodes, policyIndex: Int, legal: [(from: Int, to: Int)]) {
        let played = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        // The patch first, so each comparison can add the patch's bits at its square.
        var patchBySquare = [Lookup?](repeating: nil, count: 64)
        if let patchStreamIndex {
            score(stream: patchStreamIndex, codes, played: played, legal: legal) { square, lookup in
                patchBySquare[square] = lookup
            }
        }
        // Then the window streams, so each joint key's lookup can combine the patch's and its set's.
        var windowBySquare: [[Lookup?]] = []
        for comparison in separateComparisons {
            var bySquare = [Lookup?](repeating: nil, count: 64)
            score(stream: comparison.windowStreamIndex, codes, played: played, legal: legal) { square, lookup in
                bySquare[square] = lookup
            }
            windowBySquare.append(bySquare)
        }
        for index in streams.indices where index != patchStreamIndex && !windowStreamIndices.contains(index) {
            let isComparison = matched[index] != nil
            let separateSlot = separateSlotByJoint[index]
            score(stream: index, codes, played: played, legal: legal) { square, lookup in
                guard isComparison else { return }
                // The comparison key contains the patch key at this square (or
                // pairs with it), so the patch key occurs at least as often:
                // eligible, and involved for the same window.
                guard let patch = patchBySquare[square] else {
                    preconditionFailure("\(streams[index].name) scored square \(square) where the patch did not")
                }
                matched[index]?.lookups += 1
                matched[index]?.setBits += lookup.bits
                matched[index]?.patchBits += patch.bits
                guard let separateSlot else { return }
                // Each pair occurrence in pass 1 is an occurrence of the set's
                // key too, so it is eligible; same window, so involved.
                guard let window = windowBySquare[separateSlot][square] else {
                    preconditionFailure("\(streams[index].name) scored square \(square) where "
                                        + "\(streams[separateComparisons[separateSlot].windowStreamIndex].name) did not")
                }
                combine(patch: patch, window: window, slot: separateSlot)
            }
        }
    }

    /// Seventh pass: the patch's and the window-restricted set's held-out
    /// distributions over the same legal codes, combined.
    private func combine(patch: Lookup, window: Lookup, slot: Int) {
        precondition(patch.legalCodes == window.legalCodes && patch.playedIndex == window.playedIndex,
                     "the patch and the window stream share the window's legal codes")
        let p1 = EngramLegality.heldOutDistribution(legalCounts: patch.legalCounts, pseudocount: Self.pseudocount)
        let p2 = EngramLegality.heldOutDistribution(legalCounts: window.legalCounts, pseudocount: Self.pseudocount)
        separate[slot].lookups += 1
        separate[slot].otherBits += window.bits
        separate[slot].arithmeticBits += EngramTableCombination.arithmeticBits(playedIndex: patch.playedIndex, p1, p2)
        EngramTableCombination.addLogLinearGridBits(playedIndex: patch.playedIndex, p1, p2,
                                                    into: &separate[slot].logLinearBits)
    }

    private func score(stream index: Int, _ codes: EngramSquareCodes, played: (from: Int, to: Int),
                       legal: [(from: Int, to: Int)], _ scored: (Int, Lookup) -> Void) {
        let regions = streams[index].regions
        let eligibleKeys = eligible[index]
        let distribution = distributions[index]
        streams[index].forEachKey(codes) { key, regionID in
            guard regionID >= 0, eligibleKeys.contains(key) else { return }
            let region = regions[regionID]
            guard let playedCode = EngramMoveCode.code(from: played.from, to: played.to, region: region) else { return }
            let (legalCodes, playedWasLegal) = EngramLegality.legalCodes(legal, region: region, playedCode: playedCode)
            if !playedWasLegal { playedNotLegal += 1 }
            let (playedIndex, legalCounts) = EngramLegality.legalCounts(played: playedCode, legalCodes: legalCodes,
                                                                         distribution: distribution[key])
            let bits = EngramLegality.heldOutChoiceBits(playedIndex: playedIndex, legalCounts: legalCounts,
                                                        pseudocount: Self.pseudocount)
            tallies[index].lookups += 1
            tallies[index].bits += bits
            scored(regionID, Lookup(legalCodes: legalCodes, playedIndex: playedIndex, legalCounts: legalCounts, bits: bits))
        }
    }
}

/// Seventh pass: two tables' held-out distributions over the same legal codes
/// L combined into one, each combination normalised over L and scored like
/// the fifth pass, log₂ q(played) + log₂ |L|
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Seventh
/// pass"). The product (logits summed) and the geometric mean are points of
/// the log-linear grid q ∝ p1^a · p2^b.
enum EngramTableCombination {
    /// a and b of the log-linear grid: 0, 0.25, …, 2.
    static let exponents: [Double] = (0...8).map { Double($0) * 0.25 }
    static let gridSize = exponents.count * exponents.count

    /// Position of (a, b) in a grid sum; both must be grid exponents.
    static func gridIndex(a: Double, b: Double) -> Int {
        guard let ai = exponents.firstIndex(of: a), let bi = exponents.firstIndex(of: b) else {
            preconditionFailure("(\(a), \(b)) is not on the log-linear grid")
        }
        return ai * exponents.count + bi
    }

    /// (a, b) of a grid position.
    static func exponents(ofGridIndex index: Int) -> (a: Double, b: Double) {
        precondition((0..<gridSize).contains(index), "grid index \(index) out of range")
        return (exponents[index / exponents.count], exponents[index % exponents.count])
    }

    /// q ∝ (p1 + p2) / 2.
    static func arithmeticBits(playedIndex: Int, _ p1: [Double], _ p2: [Double]) -> Double {
        precondition(p1.count == p2.count && p1.indices.contains(playedIndex), "two distributions over the same L")
        var z = 0.0
        for i in p1.indices { z += (p1[i] + p2[i]) / 2 }
        return log2((p1[playedIndex] + p2[playedIndex]) / 2 / z) + log2(Double(p1.count))
    }

    /// Adds each grid pair's bits for one lookup to `sums` (by `gridIndex`).
    /// Computed from per-code powers p^a, so no exponential of a sum: every
    /// p is ≥ α / (fit mass + α·|L|), and p^2 · p^2 stays far above the
    /// smallest double for any count this tool reaches.
    static func addLogLinearGridBits(playedIndex: Int, _ p1: [Double], _ p2: [Double], into sums: inout [Double]) {
        precondition(p1.count == p2.count && p1.indices.contains(playedIndex), "two distributions over the same L")
        precondition(sums.count == gridSize, "one sum per grid pair")
        let n = exponents.count
        var powers1 = [Double](repeating: 0, count: p1.count * n)
        var powers2 = [Double](repeating: 0, count: p2.count * n)
        for i in p1.indices {
            for (e, exponent) in exponents.enumerated() {
                powers1[i * n + e] = pow(p1[i], exponent)
                powers2[i * n + e] = pow(p2[i], exponent)
            }
        }
        let log2L = log2(Double(p1.count))
        for a in 0..<n {
            for b in 0..<n {
                var z = 0.0
                for i in p1.indices { z += powers1[i * n + a] * powers2[i * n + b] }
                sums[a * n + b] += log2(powers1[playedIndex * n + a] * powers2[playedIndex * n + b] / z) + log2L
            }
        }
    }

    /// One lookup's bits for every grid pair (by `gridIndex`).
    static func logLinearGridBits(playedIndex: Int, _ p1: [Double], _ p2: [Double]) -> [Double] {
        var sums = [Double](repeating: 0, count: gridSize)
        addLogLinearGridBits(playedIndex: playedIndex, p1, p2, into: &sums)
        return sums
    }
}
