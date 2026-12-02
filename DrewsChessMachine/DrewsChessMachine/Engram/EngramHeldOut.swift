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

    let streams: [EngramKeyStream]
    /// Index of the 3×3 patch's stream, or nil when the patch is not counted
    /// (then nothing is matched).
    let patchStreamIndex: Int?
    /// Streams compared with the patch: keyed per square over the patch's own
    /// 3×3 windows (region ID = square), checked at init.
    let comparisonStreamIndices: [Int]
    /// Per stream: scored involved lookups and their held-out bits.
    private(set) var tallies: [Tally]
    /// Per comparison stream index.
    private(set) var matched: [Int: Matched]
    /// Involved lookups whose played move was not among the rebuilt position's
    /// legal moves touching the region (still scored). Expected 0.
    private(set) var playedNotLegal = 0

    private let eligible: [Set<UInt64>]
    private let distributions: [[UInt64: [Int: Int]]]

    /// - Parameters:
    ///   - eligible: per stream, the patterns scored (pass 1's ≥ minimum-count keys).
    ///   - fitTallies: per stream, pass 4's move counts from the fit half.
    init(streams: [EngramKeyStream], eligible: [[UInt64]], fitTallies: [[UInt64: EngramMoveCounter.Tally]],
         patchStreamIndex: Int?, comparisonStreamIndices: [Int]) {
        precondition(streams.count == eligible.count && streams.count == fitTallies.count, "one list per stream")
        precondition(patchStreamIndex != nil || comparisonStreamIndices.isEmpty, "a comparison needs the patch")
        if let patchStreamIndex {
            let patchRegions = streams[patchStreamIndex].regions
            for index in comparisonStreamIndices {
                let regions = streams[index].regions
                precondition(index != patchStreamIndex && regions.count == patchRegions.count
                             && zip(regions, patchRegions).allSatisfy { $0.anchor == $1.anchor && $0.mask == $1.mask },
                             "\(streams[index].name) is not keyed over the patch's 3×3 windows")
            }
        }
        self.streams = streams
        self.patchStreamIndex = patchStreamIndex
        self.comparisonStreamIndices = comparisonStreamIndices
        self.eligible = eligible.map(Set.init)
        distributions = fitTallies.map { $0.compactMapValues { $0.involved > 0 ? $0.moves : nil } }
        tallies = Array(repeating: Tally(), count: streams.count)
        matched = Dictionary(uniqueKeysWithValues: comparisonStreamIndices.map { ($0, Matched()) })
    }

    /// Score one held-out position.
    func count(_ codes: EngramSquareCodes, policyIndex: Int, legal: [(from: Int, to: Int)]) {
        let played = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        // The patch first, so each comparison can add the patch's bits at its square.
        var patchBitsBySquare = [Double?](repeating: nil, count: 64)
        if let patchStreamIndex {
            score(stream: patchStreamIndex, codes, played: played, legal: legal) { square, bits in
                patchBitsBySquare[square] = bits
            }
        }
        for index in streams.indices where index != patchStreamIndex {
            let isComparison = matched[index] != nil
            score(stream: index, codes, played: played, legal: legal) { square, bits in
                guard isComparison else { return }
                // The comparison key contains the patch key at this square (or
                // pairs with it), so the patch key occurs at least as often:
                // eligible, and involved for the same window.
                guard let patchBits = patchBitsBySquare[square] else {
                    preconditionFailure("\(streams[index].name) scored square \(square) where the patch did not")
                }
                matched[index]?.lookups += 1
                matched[index]?.setBits += bits
                matched[index]?.patchBits += patchBits
            }
        }
    }

    private func score(stream index: Int, _ codes: EngramSquareCodes, played: (from: Int, to: Int),
                       legal: [(from: Int, to: Int)], _ scored: (Int, Double) -> Void) {
        let regions = streams[index].regions
        let eligibleKeys = eligible[index]
        let distribution = distributions[index]
        streams[index].forEachKey(codes) { key, regionID in
            guard regionID >= 0, eligibleKeys.contains(key) else { return }
            let region = regions[regionID]
            guard let playedCode = EngramMoveCode.code(from: played.from, to: played.to, region: region) else { return }
            let (legalCodes, playedWasLegal) = EngramLegality.legalCodes(legal, region: region, playedCode: playedCode)
            if !playedWasLegal { playedNotLegal += 1 }
            let bits = EngramLegality.heldOutChoiceBits(played: playedCode, legalCodes: legalCodes,
                                                        distribution: distribution[key], pseudocount: Self.pseudocount)
            tallies[index].lookups += 1
            tallies[index].bits += bits
            scored(regionID, bits)
        }
    }
}
