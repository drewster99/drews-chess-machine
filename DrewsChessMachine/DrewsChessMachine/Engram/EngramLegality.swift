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
                var legalCodes: [Int] = []
                for move in legal {
                    guard let code = EngramMoveCode.code(from: move.from, to: move.to, region: region),
                          !legalCodes.contains(code) else { continue }
                    legalCodes.append(code)
                }
                if !legalCodes.contains(playedCode) {
                    playedNotLegal += 1
                    legalCodes.append(playedCode)
                }
                involvedLookups += 1
                let bits = EngramLegality.choiceBits(played: playedCode, legalCodes: legalCodes, distribution: dist)
                tallies[index][key]?.lookups += 1
                tallies[index][key]?.bits += bits
            }
        }
    }
}
