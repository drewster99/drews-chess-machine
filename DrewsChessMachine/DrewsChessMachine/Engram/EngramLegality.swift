import Foundation

/// The legality baseline for the move signal
/// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`, "Fourth
/// pass", item 2). Move bits count what a pattern says about the played move,
/// including what it merely makes legal (a home pawn row "predicts" pawn
/// pushes because little else can move there). Choice bits measure only the
/// part beyond legality: how much better the pattern's move distribution,
/// restricted to the legal moves touching its region and renormalised,
/// predicts the played move than a uniform pick among those legal moves.
enum EngramLegality {
    /// Legal moves of an encoded position as plan squares (side-to-move
    /// frame). `BoardEncoder.decodeSynthetic` rebuilds the position with the
    /// mover as white in the encoder frame, so `MoveGenerator`'s moves are in
    /// the same frame as the policy index; plan rank = 7 − encoder row.
    static func planMoves(encodedPosition planes: UnsafePointer<Float>) -> [(from: Int, to: Int)] {
        let state = BoardEncoder.decodeSynthetic(from: planes)
        return MoveGenerator.legalMoves(for: state).map {
            ((7 - $0.fromRow) * 8 + $0.fromCol, (7 - $0.toRow) * 8 + $0.toCol)
        }
    }

    /// log₂ p_L(played) + log₂ |L| for one lookup: p_L is `distribution`
    /// (the pattern's move-code counts) restricted to the codes in
    /// `legalCodes` and renormalised. `legalCodes` holds distinct codes and
    /// contains `played`; `distribution[played]` is positive.
    static func choiceBits(played: Int, legalCodes: [Int], distribution: [Int: Int]) -> Double {
        var mass = 0
        for code in legalCodes { mass += distribution[code] ?? 0 }
        guard let playedCount = distribution[played], playedCount > 0, mass > 0 else {
            preconditionFailure("the played move's code was counted for this pattern in the move pass")
        }
        return log2(Double(playedCount) / Double(mass)) + log2(Double(legalCodes.count))
    }

    /// The distinct codes of the legal moves touching `region`, with the
    /// played move's code added when the rebuilt position's moves lack it (so
    /// the lookup still scores; `playedWasLegal` reports it, expected always
    /// true). `playedCode` is the played move's code in this region.
    static func legalCodes(_ legal: [(from: Int, to: Int)], region: EngramFeatureSet.Region,
                           playedCode: Int) -> (codes: [Int], playedWasLegal: Bool) {
        var codes: [Int] = []
        for move in legal {
            guard let code = EngramMoveCode.code(from: move.from, to: move.to, region: region),
                  !codes.contains(code) else { continue }
            codes.append(code)
        }
        if codes.contains(playedCode) { return (codes, true) }
        codes.append(playedCode)
        return (codes, false)
    }

    /// Held-out choice bits for one lookup: log₂ p(played) + log₂ |L|, where
    /// p is the pattern's move counts from the *fit* positions restricted to
    /// `legalCodes` with `pseudocount` added to every legal code
    /// (Krichevsky–Trofimov at 0.5). The fitted counts never saw this lookup,
    /// so unlike `choiceBits` no small-sample correction applies — and a played
    /// move the fit half never saw must still get probability, hence the
    /// pseudocount. A pattern without fit counts (`distribution` nil or no
    /// mass on L) scores exactly 0: a uniform pick among the legal moves.
    static func heldOutChoiceBits(played: Int, legalCodes: [Int], distribution: [Int: Int]?,
                                  pseudocount: Double) -> Double {
        guard let playedIndex = legalCodes.firstIndex(of: played) else {
            preconditionFailure("the played move's code is among the legal codes")
        }
        let counts = legalCodes.map { distribution?[$0] ?? 0 }
        return heldOutChoiceBits(playedIndex: playedIndex, legalCounts: counts, pseudocount: pseudocount)
    }

    /// The same score from counts already gathered per legal code
    /// (`legalCounts[i]` for the i-th legal code, `playedIndex` the played
    /// move's position): the one formula, shared with the sixth pass's exact
    /// and hashed-row scores so they agree with the fifth pass bit for bit.
    static func heldOutChoiceBits(playedIndex: Int, legalCounts: [Int], pseudocount: Double) -> Double {
        precondition(pseudocount > 0, "a held-out score needs a positive pseudocount")
        precondition(legalCounts.indices.contains(playedIndex), "the played move is one of the legal codes")
        var mass = 0
        for count in legalCounts { mass += count }
        let p = (Double(legalCounts[playedIndex]) + pseudocount) / (Double(mass) + pseudocount * Double(legalCounts.count))
        return log2(p) + log2(Double(legalCounts.count))
    }
}

/// Per-pattern choice bits over the third pass.
final class EngramChoiceCounter {
    struct Tally {
        var lookups = 0
        var bits = 0.0
    }

    let streams: [EngramKeyStream]
    /// `tallies[i][key]`: patterns of `streams[i]` with a move distribution.
    private(set) var tallies: [[UInt64: Tally]]
    private let distributions: [[UInt64: [Int: Int]]]
    /// Involved lookups whose played move was not among the rebuilt
    /// position's legal moves touching the region (counted, then included in L
    /// so the lookup still scores). Expected 0; reported in the manifest.
    private(set) var playedNotLegal = 0
    private(set) var involvedLookups = 0

    init(streams: [EngramKeyStream], moveTallies: [[UInt64: EngramMoveCounter.Tally]]) {
        precondition(streams.count == moveTallies.count, "one move-tally map per stream")
        self.streams = streams
        distributions = moveTallies.map { $0.compactMapValues { $0.involved > 0 ? $0.moves : nil } }
        tallies = distributions.map { d in Dictionary(uniqueKeysWithValues: d.keys.map { ($0, Tally()) }) }
    }

    func count(_ codes: EngramSquareCodes, policyIndex: Int, legal: [(from: Int, to: Int)]) {
        let played = EngramMoveCode.planSquares(ofPolicyIndex: policyIndex)
        for (index, stream) in streams.enumerated() {
            let regions = stream.regions
            let distribution = distributions[index]
            stream.forEachKey(codes) { key, regionID in
                guard regionID >= 0, let dist = distribution[key] else { return }
                let region = regions[regionID]
                guard let playedCode = EngramMoveCode.code(from: played.from, to: played.to, region: region) else { return }
                let (legalCodes, playedWasLegal) = EngramLegality.legalCodes(legal, region: region, playedCode: playedCode)
                if !playedWasLegal { playedNotLegal += 1 }
                involvedLookups += 1
                let bits = EngramLegality.choiceBits(played: playedCode, legalCodes: legalCodes, distribution: dist)
                tallies[index][key]?.lookups += 1
                tallies[index][key]?.bits += bits
            }
        }
    }
}
