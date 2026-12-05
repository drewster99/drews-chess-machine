import Foundation

/// A source of keys the move and choice passes track: a feature set, or a
/// joint (3×3 patch, other set) key used to measure what the other set adds
/// on top of the patch (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`,
/// "Fourth pass"). Each key comes with a region ID into `regions`.
struct EngramKeyStream {
    let name: String
    let regions: [EngramFeatureSet.Region]
    let forEachKey: (EngramSquareCodes, (UInt64, Int) -> Void) -> Void

    static func of(_ set: EngramFeatureSet) -> EngramKeyStream {
        EngramKeyStream(name: set.rawValue, regions: set.regions) { codes, body in set.forEachKey(codes, body) }
    }
}

/// Joint keys (3×3 patch at a square, another per-square set's key at the
/// same square), for the overlap measure. The pair needs more than 64 bits, so
/// each distinct pair gets a dense ID in first-seen order (deterministic for a
/// given batch stream); the move and choice passes look IDs up and never add
/// them. Region: the 3×3 window, so the added information is measured for the
/// moves the patch's own window sees.
final class EngramJointKeys {
    struct Pair: Hashable {
        let patch: UInt64
        let other: UInt64
    }

    /// The per-square sets a joint key can pair with the patch.
    static let pairable: [EngramFeatureSet] = [.pawnWindow5x5, .knightSquares]

    let other: EngramFeatureSet
    private(set) var ids: [Pair: UInt64] = [:]
    private(set) var pairs: [Pair] = []
    private(set) var tallies: [UInt64: EngramKeyTally] = [:]

    var name: String { "patch3x3+\(other.rawValue)" }

    init(other: EngramFeatureSet) {
        precondition(Self.pairable.contains(other), "\(other) is not keyed per square like the patch")
        self.other = other
    }

    static func otherKey(_ set: EngramFeatureSet, _ codes: EngramSquareCodes, square: Int) -> UInt64 {
        switch set {
        case .pawnWindow5x5: return EngramFeatureSet.pawnWindowKey(codes, centre: square)
        case .knightSquares: return EngramFeatureSet.knightKey(codes, centre: square)
        default: preconditionFailure("\(set) is not pairable")
        }
    }

    /// The seventh pass's stream for `set` alone over the patch's window
    /// (`documentation/plans-active/ENGRAM_FEATURE_FREQUENCY_PLAN.md`,
    /// "Seventh pass"): at each square the set's own key (`otherKey`, the key
    /// `set.forEachKey` gives that square, so the set's eligible patterns
    /// apply unchanged) with the patch's 3×3 window as its region. Its move
    /// codes, legal codes and played code are then the patch's and the joint
    /// key's at that square, so the patch's and this stream's held-out
    /// distributions can be combined on the joint key's lookups and compared
    /// with it.
    static func windowStream(of set: EngramFeatureSet) -> EngramKeyStream {
        precondition(pairable.contains(set), "\(set) is not keyed per square like the patch")
        return EngramKeyStream(name: windowStreamName(of: set), regions: EngramFeatureSet.patch3x3.regions) { codes, body in
            for square in 0..<64 { body(otherKey(set, codes, square: square), square) }
        }
    }

    static func windowStreamName(of set: EngramFeatureSet) -> String { "\(set.rawValue)@patch3x3_window" }

    /// Pass 1: count each square's pair, assigning IDs to new pairs.
    func count(_ codes: EngramSquareCodes, outcome: Int32) {
        for square in 0..<64 {
            let pair = Pair(patch: EngramFeatureVariant.patch3x3.key(codes, square: square),
                            other: Self.otherKey(other, codes, square: square))
            let id: UInt64
            if let existing = ids[pair] {
                id = existing
            } else {
                id = UInt64(pairs.count)
                ids[pair] = id
                pairs.append(pair)
            }
            tallies[id, default: EngramKeyTally()].add(outcome: outcome)
        }
    }

    /// Later passes: each square's pair ID (pairs pass 1 never saw are skipped;
    /// the same batch stream makes that impossible, and the passes' batch-hash
    /// check enforces the same stream).
    func stream() -> EngramKeyStream {
        let other = self.other
        let ids = self.ids
        return EngramKeyStream(name: name, regions: EngramFeatureSet.patch3x3.regions) { codes, body in
            for square in 0..<64 {
                let pair = Pair(patch: EngramFeatureVariant.patch3x3.key(codes, square: square),
                                other: Self.otherKey(other, codes, square: square))
                if let id = ids[pair] { body(id, square) }
            }
        }
    }
}
