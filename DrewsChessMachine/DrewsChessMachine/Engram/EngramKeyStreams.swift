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

    /// The pair at plan square `square`: the 3×3 patch without the square
    /// (`EngramFeatureVariant.patch3x3`) and `other`'s key there. The one
    /// definition of a joint key's parts: the counting passes below and the
    /// network's joint feature sets (`EngramBranchFeatureSet.key`) both read
    /// it, so the trained key is the measured one.
    static func components(of other: EngramFeatureSet, _ codes: EngramSquareCodes, square: Int) -> Pair {
        Pair(patch: EngramFeatureVariant.patch3x3.key(codes, square: square),
             other: otherKey(other, codes, square: square))
    }

    /// The network's 64-bit key of a pair: `SplitMix64(patch) XOR other`.
    ///
    /// The counting passes give each pair a dense ID in first-seen order,
    /// which depends on the stream and so cannot index a network's table;
    /// the pair itself needs 85 bits (pawn window) or 66 (knight squares),
    /// so no packing into 64 bits is exact. SplitMix64 is a bijection on 64
    /// bits: two pairs with the same patch differ in `other` and never
    /// collide, and two with different patches collide only when
    /// SplitMix64(p₁) XOR SplitMix64(p₂) equals o₁ XOR o₂ — a 64-bit
    /// coincidence (`other` < 2⁵⁰). The branch's hash then mixes this key
    /// with its word seeds like any other (`EngramBranchHasher`).
    @inline(__always)
    static func trainingKey(_ pair: Pair) -> UInt64 {
        DCMSplitMix64.mix(pair.patch) ^ pair.other
    }

    /// Pass 1: count each square's pair, assigning IDs to new pairs.
    func count(_ codes: EngramSquareCodes, outcome: Int32) {
        for square in 0..<64 {
            let pair = Self.components(of: other, codes, square: square)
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
                let pair = Self.components(of: other, codes, square: square)
                if let id = ids[pair] { body(id, square) }
            }
        }
    }
}

// MARK: - Network feature-set keys

extension EngramBranchFeatureSet {
    /// The frequency analysis's other set of a joint key; nil for a set that
    /// is not a joint key.
    var jointPartner: EngramFeatureSet? {
        switch self {
        case .patch3x3Square: return nil
        case .patch3x3PawnWindow5x5: return .pawnWindow5x5
        case .patch3x3KnightSquares: return .knightSquares
        }
    }

    /// This feature set's key at plan square `square` — the one definition
    /// the network's indexer (`EngramIndexer`) and the tools read, built from
    /// the frequency analysis's own key code: `patch3x3_square` is
    /// `EngramFeatureVariant.patch3x3Square`'s key, a joint set is
    /// `EngramJointKeys.trainingKey` of `EngramJointKeys.components`.
    func key(_ codes: EngramSquareCodes, square: Int) -> UInt64 {
        switch (self, jointPartner) {
        case (.patch3x3Square, _):
            return EngramFeatureVariant.patch3x3Square.key(codes, square: square)
        case (.patch3x3PawnWindow5x5, let partner?), (.patch3x3KnightSquares, let partner?):
            return EngramJointKeys.trainingKey(EngramJointKeys.components(of: partner, codes, square: square))
        case (.patch3x3PawnWindow5x5, nil), (.patch3x3KnightSquares, nil):
            preconditionFailure("\(rawValue) is a joint key and names its partner set")
        }
    }
}
