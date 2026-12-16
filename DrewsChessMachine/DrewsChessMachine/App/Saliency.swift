import Foundation

/// A6, board saliency for a chosen move
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md` A6, phase 9): the
/// pure parts `SaliencyCLI` and the tests share.
///
/// **Target.** The frozen solution-rival margin m = logsumexp(z_A) − z_r: A is
/// the puzzle's accepted moves legal on the original board P, r the strongest
/// non-accepted legal move there (production's own rival on P), frozen for
/// every variant of P. A square's saliency is the margin lost when the square
/// is taken away, m(P) − m(P without it): positive where the square supports
/// the solution against the rival.
///
/// **Three methods, reported apart.**
/// - Board edits: remove the piece on the square (never a king), as a
///   position a game could hold (castling and en passant made consistent,
///   `ActivationPatching.removing`), evaluated by production. An edit that
///   leaves the side not to move in check is no position (`illegalPosition`);
///   an edit after which an accepted move or the rival is not legal is "move
///   removed", never a number (the margin would compare other moves).
/// - Encoded-plane occlusion: the square's `.perSquare` planes zeroed in the
///   encoded input (piece planes, the en-passant plane); broadcast and
///   constant planes stay whole. Not a position (castling rights can survive
///   their rook), which is why it is labelled apart.
/// - Gradient × input through F5 (`InputGradientNetwork.attribution`): the
///   first-order estimate of the same loss, per square over the `.perSquare`
///   planes, with the broadcast planes' share as one whole-board number. On
///   an empty square it is 0 by construction (the planes there are 0), so it
///   cannot credit a missing blocker.
///
/// **Sanity check** (Adebayo et al.'s weight randomization): the same maps
/// from a network of the same architecture with random weights must not
/// match the trained ones (per-puzzle Spearman, median ≤ 0.5). Squares where
/// a method is 0 by construction in both networks (empty squares for
/// occlusion and gradient × input; unmeasured edits) are left out of the
/// correlation: shared structural zeros would make any two networks agree.
/// What a saliency measurement needs of its subject: the position, its
/// encoded planes, the moves the frozen margin favours (A) and the rival it
/// is measured against. A puzzle's `SaliencyCLI.Target` is one; the browser's
/// position microscope (A11) measures a free position through the same code
/// with its own.
protocol SaliencyTarget: Sendable {
    /// Named in a refused pass's message.
    var name: String { get }
    var state: GameState { get }
    var accepted: [ActivationPatching.MoveIndex] { get }
    var rival: ActivationPatching.MoveIndex { get }
    var planes: [Float] { get }
}

extension SaliencyTarget {
    var mover: PieceColor { state.currentPlayer }
}

enum Saliency {
    /// The largest median Spearman between trained and random maps the
    /// sanity check accepts.
    static let sanityCheckMaximumMedianSpearman = 0.5

    /// What an edit of one square gave.
    enum EditStatus: String, Codable, Sendable {
        case measured
        case empty
        case king
        /// The side not to move would be in check.
        case illegalPosition = "illegal_position"
        /// An accepted move or the rival is not legal after the edit.
        case moveRemoved = "move_removed"
    }

    /// One square's edit: its status, and the edited position when measured.
    struct SquareEdit: Sendable {
        let square: Int
        let status: EditStatus
        let state: GameState?
    }

    /// Every square of `state` edited (board order): the piece removed where
    /// that is a measurable position for `accepted` against `rival`.
    static func edits(of state: GameState, accepted: [ActivationPatching.MoveIndex],
                      rival: ActivationPatching.MoveIndex) -> [SquareEdit] {
        let needed = accepted.map(\.move) + [rival.move]
        return (0..<64).map { square in
            guard let piece = state.board[square] else { return SquareEdit(square: square, status: .empty, state: nil) }
            guard piece.type != .king else { return SquareEdit(square: square, status: .king, state: nil) }
            let edited = ActivationPatching.removing(square: square, from: state)
            guard !MoveGenerator.isInCheck(edited, color: edited.currentPlayer.opposite) else {
                return SquareEdit(square: square, status: .illegalPosition, state: nil)
            }
            let legal = Set(MoveGenerator.legalMoves(for: edited))
            guard needed.allSatisfy(legal.contains) else { return SquareEdit(square: square, status: .moveRemoved, state: nil) }
            return SquareEdit(square: square, status: .measured, state: edited)
        }
    }

    /// The encoded position `planes` with board square `square`'s
    /// `.perSquare` planes zeroed (encoder frame for `mover`); broadcast and
    /// constant planes untouched.
    static func occluding(square: Int, in planes: [Float], encoding: InputEncoding, mover: PieceColor) -> [Float] {
        var out = planes
        let encoderSquare = ActivationPatching.encoderSquare(square, mover: mover)
        for (plane, description) in encoding.planes.enumerated() where description.fill == .perSquare {
            out[plane * 64 + encoderSquare] = 0
        }
        return out
    }

    /// Board squares whose `.perSquare` planes hold anything in `planes`
    /// (the squares occlusion and gradient × input can move).
    static func occupiedSquares(_ planes: [Float], encoding: InputEncoding, mover: PieceColor) -> Set<Int> {
        var out = Set<Int>()
        for (plane, description) in encoding.planes.enumerated() where description.fill == .perSquare {
            for square in 0..<64 where planes[plane * 64 + square] != 0 {
                out.insert(ActivationPatching.boardSquare(encoder: square, mover: mover))
            }
        }
        return out
    }

    // MARK: - Rank correlation

    /// Spearman's ρ: the dot product of the two sides' rank-standardized
    /// vectors (`AblationSimilarity.rankStandardized`, average ranks for
    /// ties, the one rank transform, which ranks Float values: two margins
    /// closer than Float's resolution tie); nil with fewer than two values, a
    /// non-finite value, or a constant side (undefined).
    static func spearman(_ a: [Double], _ b: [Double]) -> Double? {
        precondition(a.count == b.count, "spearman of \(a.count) and \(b.count) values")
        guard a.allSatisfy(\.isFinite), b.allSatisfy(\.isFinite),
              let ra = AblationSimilarity.rankStandardized(a.map { Float($0) }),
              let rb = AblationSimilarity.rankStandardized(b.map { Float($0) }) else { return nil }
        return zip(ra, rb).reduce(0) { $0 + $1.0 * $1.1 }
    }

    /// Spearman of two maps (by board square, nil = not measured) over
    /// `squares` where both are measured.
    static func spearman(_ a: [Double?], _ b: [Double?], over squares: Set<Int>) -> Double? {
        var x: [Double] = []
        var y: [Double] = []
        for square in squares.sorted() {
            if let u = a[square], let v = b[square] {
                x.append(u)
                y.append(v)
            }
        }
        return spearman(x, y)
    }

    // MARK: - Chunks

    /// Consecutive groups packed into submissions of at most `capacity`
    /// positions, never splitting a group (a puzzle's variants share one
    /// submission, so its baseline and its variants see the same batch
    /// shape). A group larger than `capacity` is refused.
    static func chunks(groupSizes: [Int], capacity: Int) throws -> [Range<Int>] {
        var out: [Range<Int>] = []
        var start = 0
        var used = 0
        for (index, size) in groupSizes.enumerated() {
            guard size <= capacity else {
                throw AblationError.passFailed("a group of \(size) positions exceeds the \(capacity)-position chunk")
            }
            if used + size > capacity {
                out.append(start..<index)
                start = index
                used = 0
            }
            used += size
        }
        if start < groupSizes.count { out.append(start..<groupSizes.count) }
        return out
    }

    // MARK: - Alignment

    /// Offsets from an anchor square in the mover's frame: rows forward
    /// (toward the opponent) negative, as the encoder frame has them, both in
    /// −7…7, stored as a 15 × 15 grid (row-major, centre = the anchor).
    static let alignedSide = 15

    /// The aligned grid cell of board square `square` relative to `anchor`,
    /// for `mover`.
    static func alignedCell(square: Int, anchor: Int, mover: PieceColor) -> Int {
        let s = ActivationPatching.encoderSquare(square, mover: mover)
        let a = ActivationPatching.encoderSquare(anchor, mover: mover)
        let row = s / 8 - a / 8 + 7
        let col = s % 8 - a % 8 + 7
        return row * alignedSide + col
    }

    /// Mean saliency per aligned cell, summed over puzzles.
    struct AlignedMap: Sendable {
        private(set) var sums = [Double](repeating: 0, count: alignedSide * alignedSide)
        private(set) var counts = [Int](repeating: 0, count: alignedSide * alignedSide)

        mutating func add(_ map: [Double?], anchor: Int, mover: PieceColor) {
            for (square, value) in map.enumerated() {
                guard let value else { continue }
                let cell = alignedCell(square: square, anchor: anchor, mover: mover)
                sums[cell] += value
                counts[cell] += 1
            }
        }

        /// Per cell the mean, nil where nothing landed.
        var means: [Double?] { zip(sums, counts).map { $1 > 0 ? $0 / Double($1) : nil } }
    }

    /// The share of a map's total |saliency| (over its measured squares) on
    /// each of `squares`, in order; nil for a square the map did not measure
    /// (an edit that removed the move is no zero), and all nil when the
    /// total is 0.
    static func shares(of map: [Double?], at squares: [Int]) -> [Double?] {
        let total = map.reduce(0) { $0 + abs($1 ?? 0) }
        guard total > 0 else { return squares.map { _ in nil } }
        return squares.map { square in map[square].map { abs($0) / total } }
    }
}
