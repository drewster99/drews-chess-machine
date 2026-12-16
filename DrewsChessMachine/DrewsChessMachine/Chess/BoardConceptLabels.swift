import Foundation

/// Chess facts about one position and its moves, computed from the rules the
/// app already has (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`, F1):
/// the analyses that ask what a network gets right or wrong (the failure atlas,
/// Stockfish losses by phase, Engram geometry, later concept probes and
/// saliency) all label positions here, so no two of them can disagree about
/// what a pin or a passed pawn is.
///
/// Reused, not reimplemented: legal moves, check, attacks and pins come from
/// `MoveGenerator` (its pin rule is the generator's own `pinnedSquares`),
/// material from `MaterialCount`, game phase from the replay buffer's material
/// buckets (`ReplayBufferAnalyzer.materialBuckets`: non-pawn pieces, kings
/// included). New here: passed / isolated / doubled pawns, king rings and their
/// attackers, mobility and hanging pieces.
///
/// **Frames.** Square sets are bitboards (bit i = square i, i = row × 8 + col)
/// in the absolute frame of `GameState.board` (row 0 = rank 8). Activations are
/// in the encoder frame (mover-relative, flipped vertically for Black), so
/// `encoderFrame(_:)` converts a set through `BoardEncoder.encoderSquare`, the
/// one mapping the encoder itself uses; displays keep the absolute frame.
struct BoardConceptLabels: Sendable {
    enum LabelError: Error, LocalizedError, Equatable {
        case missingKing(PieceColor)

        var errorDescription: String? {
            switch self {
            case .missingKing(let color): return "the position has no \(color) king"
            }
        }
    }

    /// One side's square sets and counts.
    struct Side: Sendable, Equatable {
        let king: Int
        /// This side's pieces absolutely pinned to its king.
        let pinned: UInt64
        /// Squares this side attacks.
        let attacks: UInt64
        /// This side's pieces (king excluded) that are attacked and either
        /// undefended or attacked by a lower-value piece.
        let hanging: UInt64
        /// The king's square and its neighbours.
        let kingRing: UInt64
        /// Squares of the king ring the other side attacks.
        let kingRingAttacked: UInt64
        /// The other side's pieces attacking any square of the king ring.
        let kingRingAttackers: UInt64
        let passedPawns: UInt64
        let isolatedPawns: UInt64
        let doubledPawns: UInt64
        /// Pseudo-legal moves this side would have if it were to move.
        let mobility: Int
    }

    /// What kind of move a move is; an empty set is a quiet move.
    struct MoveTypes: OptionSet, Sendable, Hashable {
        let rawValue: Int
        static let capture = MoveTypes(rawValue: 1 << 0)
        static let check = MoveTypes(rawValue: 1 << 1)
        static let promotion = MoveTypes(rawValue: 1 << 2)
        static let underpromotion = MoveTypes(rawValue: 1 << 3)
        static let castling = MoveTypes(rawValue: 1 << 4)
        static let enPassant = MoveTypes(rawValue: 1 << 5)
        static let quiet: MoveTypes = []

        /// Names of the set's members, in declaration order; `quiet` for none.
        var names: [String] {
            let all: [(MoveTypes, String)] = [(.capture, "capture"), (.check, "check"), (.promotion, "promotion"),
                                              (.underpromotion, "underpromotion"), (.castling, "castling"),
                                              (.enPassant, "en_passant")]
            let named = all.filter { contains($0.0) }.map(\.1)
            return named.isEmpty ? ["quiet"] : named
        }
    }

    let state: GameState
    let mover: PieceColor
    let legalMoves: [ChessMove]
    let inCheck: Bool
    /// Squares of the opponent's pieces giving check to the mover.
    let checkers: UInt64
    let material: MaterialCount
    /// Non-pawn pieces on the board, kings included (the replay buffer's count).
    let nonPawnPieces: Int
    /// `ReplayBufferAnalyzer.materialBuckets` index of `nonPawnPieces`.
    let phaseBucket: Int
    /// The side to move's and the other side's labels.
    let moverSide: Side
    let opponentSide: Side
    /// Files (0 = a) with no pawn of either colour.
    let openFiles: [Int]

    var phaseLabel: String { ReplayBufferAnalyzer.materialBuckets[phaseBucket].label }

    init(_ state: GameState) throws {
        self.state = state
        mover = state.currentPlayer
        legalMoves = MoveGenerator.legalMoves(for: state)
        inCheck = MoveGenerator.isInCheck(state, color: mover)
        material = MaterialCount(state)
        nonPawnPieces = state.board.reduce(0) { count, piece in
            guard let piece, piece.type != .pawn else { return count }
            return count + 1
        }
        phaseBucket = ReplayBufferAnalyzer.materialBucketIndex(for: nonPawnPieces)
        moverSide = try Self.side(state, color: mover)
        opponentSide = try Self.side(state, color: mover.opposite)
        checkers = Self.attackers(of: moverSide.king, by: mover.opposite, in: state)
        openFiles = (0..<8).filter { col in
            !(0..<8).contains { row in state.board[row * 8 + col]?.type == .pawn }
        }
    }

    /// `squares` (absolute frame) in the encoder frame of the side to move.
    func encoderFrame(_ squares: UInt64) -> UInt64 {
        var out: UInt64 = 0
        for square in Self.squares(in: squares) {
            let encoded = BoardEncoder.encoderSquare(row: square / 8, col: square % 8, perspective: mover)
            out |= UInt64(1) << (encoded.row * 8 + encoded.col)
        }
        return out
    }

    /// The kind of `move`, read from its SAN (`SANFormatter`, the app's one
    /// rendering of capture, check, promotion and castling); en passant is the
    /// one fact SAN does not spell out (a pawn capturing onto an empty
    /// square). Throws for a move that is not legal here.
    func moveTypes(_ move: ChessMove) throws -> MoveTypes {
        try Self.moveTypes(move, in: state, legalMoves: legalMoves)
    }

    /// `move`'s types in `state`, whose legal moves are `legalMoves` (SAN's
    /// disambiguation needs them): the one move-type rule, for callers that
    /// need only this and not a position's other labels (head agreement,
    /// A7). Capture is `isCapture`, the board fact SAN's "x" spells.
    static func moveTypes(_ move: ChessMove, in state: GameState, legalMoves: [ChessMove]) throws -> MoveTypes {
        let san = try SANFormatter.san(for: move, in: state, legalMoves: legalMoves)
        var types: MoveTypes = []
        let captures = isCapture(move, in: state)
        if captures { types.insert(.capture) }
        if san.hasSuffix("+") || san.hasSuffix("#") { types.insert(.check) }
        if san.hasPrefix("O-O") { types.insert(.castling) }
        if let promotion = move.promotion {
            types.insert(.promotion)
            if promotion != .queen { types.insert(.underpromotion) }
        }
        if captures, state.board[move.toRow * 8 + move.toCol] == nil { types.insert(.enPassant) }
        return types
    }

    /// Whether `move` captures in `state`: a piece stands on its target, or a
    /// pawn moves diagonally onto an empty square (en passant). The one
    /// capture test: move types, and head agreement's count of the
    /// opponent's best reply capture.
    static func isCapture(_ move: ChessMove, in state: GameState) -> Bool {
        if state.board[move.toRow * 8 + move.toCol] != nil { return true }
        guard let piece = state.board[move.fromRow * 8 + move.fromCol] else { return false }
        return piece.type == .pawn && move.fromCol != move.toCol
    }

    /// The position after `move` is checkmate, stalemate or neither.
    enum Outcome: Sendable, Equatable { case checkmate, stalemate, ongoing }

    /// What the position after `move` is, for the side then to move.
    static func outcome(after move: ChessMove, in state: GameState) -> Outcome {
        let after = MoveGenerator.applyMove(move, to: state)
        guard MoveGenerator.legalMoves(for: after).isEmpty else { return .ongoing }
        return MoveGenerator.isInCheck(after, color: after.currentPlayer) ? .checkmate : .stalemate
    }

    // MARK: - Squares

    static func squares(in set: UInt64) -> [Int] {
        var out: [Int] = []
        var rest = set
        while rest != 0 {
            let square = rest.trailingZeroBitCount
            out.append(square)
            rest &= rest - 1
        }
        return out
    }

    static func bit(_ square: Int) -> UInt64 { UInt64(1) << square }

    /// Squares of `color`'s pieces attacking `square`. Each piece is tested
    /// through `MoveGenerator.isSquareAttacked` (the generator's own attack
    /// rule) on a board where every other piece of `color` is replaced by a
    /// piece of the other colour: it still blocks rays, but is not an
    /// attacker, so only the tested piece can attack.
    static func attackers(of square: Int, by color: PieceColor, in state: GameState) -> UInt64 {
        var out: UInt64 = 0
        let blocker = Piece(type: .pawn, color: color.opposite)
        var board = state.board.map { piece -> Piece? in
            guard let piece else { return nil }
            return piece.color == color ? blocker : piece
        }
        for index in 0..<64 {
            guard let piece = state.board[index], piece.color == color else { continue }
            board[index] = piece
            let hits = board.withUnsafeBufferPointer {
                MoveGenerator.isSquareAttacked(board: $0, row: square / 8, col: square % 8, by: color)
            }
            board[index] = blocker
            if hits { out |= bit(index) }
        }
        return out
    }

    private static func side(_ state: GameState, color: PieceColor) throws -> Side {
        guard let king = (0..<64).first(where: { state.board[$0] == Piece(type: .king, color: color) }) else {
            throw LabelError.missingKing(color)
        }
        let pinned = state.board.withUnsafeBufferPointer {
            MoveGenerator.pinnedSquares(board: $0, kingIndex: king, color: color)
        }
        var attacks: UInt64 = 0
        for square in 0..<64 where MoveGenerator.isSquareAttacked(state, row: square / 8, col: square % 8, by: color) {
            attacks |= bit(square)
        }
        var hanging: UInt64 = 0
        for square in 0..<64 {
            guard let piece = state.board[square], piece.color == color, piece.type != .king else { continue }
            let attackerSquares = attackers(of: square, by: color.opposite, in: state)
            guard attackerSquares != 0 else { continue }
            let defended = attackers(of: square, by: color, in: state) != 0
            // A king cannot take a defended piece, so only the other attackers
            // can make a defended piece hang by being cheaper.
            let cheaperAttacker = squares(in: attackerSquares).contains { attacker in
                guard let attacking = state.board[attacker], attacking.type != .king else { return false }
                return attacking.type.materialValue < piece.type.materialValue
            }
            if !defended || cheaperAttacker {
                hanging |= bit(square)
            }
        }
        var ring: UInt64 = 0
        for dr in -1...1 {
            for dc in -1...1 {
                let r = king / 8 + dr, c = king % 8 + dc
                if (0..<8).contains(r), (0..<8).contains(c) { ring |= bit(r * 8 + c) }
            }
        }
        var ringAttacked: UInt64 = 0
        var ringAttackers: UInt64 = 0
        for square in squares(in: ring) {
            let attackers = attackers(of: square, by: color.opposite, in: state)
            if attackers != 0 {
                ringAttacked |= bit(square)
                ringAttackers |= attackers
            }
        }
        let pawns = pawnStructure(state, color: color)
        // Mobility: this side's pseudo-legal moves, as if it were to move.
        let asMover = GameState(board: state.board, currentPlayer: color,
                                whiteKingsideCastle: state.whiteKingsideCastle, whiteQueensideCastle: state.whiteQueensideCastle,
                                blackKingsideCastle: state.blackKingsideCastle, blackQueensideCastle: state.blackQueensideCastle,
                                enPassantSquare: color == state.currentPlayer ? state.enPassantSquare : nil,
                                halfmoveClock: state.halfmoveClock)
        return Side(king: king, pinned: pinned, attacks: attacks, hanging: hanging, kingRing: ring,
                    kingRingAttacked: ringAttacked, kingRingAttackers: ringAttackers, passedPawns: pawns.passed, isolatedPawns: pawns.isolated,
                    doubledPawns: pawns.doubled, mobility: MoveGenerator.pseudoLegalMoves(for: asMover).count)
    }

    /// Passed pawns (no enemy pawn ahead on the same or an adjacent file),
    /// isolated pawns (no friendly pawn on an adjacent file) and doubled pawns
    /// (another friendly pawn on the same file).
    private static func pawnStructure(_ state: GameState, color: PieceColor) -> (passed: UInt64, isolated: UInt64, doubled: UInt64) {
        var passed: UInt64 = 0, isolated: UInt64 = 0, doubled: UInt64 = 0
        let ownPawn = Piece(type: .pawn, color: color)
        let enemyPawn = Piece(type: .pawn, color: color.opposite)
        // White pawns move toward row 0, black toward row 7.
        let forward = color == .white ? -1 : 1
        for square in 0..<64 where state.board[square] == ownPawn {
            let row = square / 8, col = square % 8
            var blocked = false
            var r = row + forward
            while (0..<8).contains(r), !blocked {
                for c in (col - 1)...(col + 1) where (0..<8).contains(c) && state.board[r * 8 + c] == enemyPawn {
                    blocked = true
                }
                r += forward
            }
            if !blocked { passed |= bit(square) }
            let neighbourFiles = [col - 1, col + 1].filter { (0..<8).contains($0) }
            if !neighbourFiles.contains(where: { c in (0..<8).contains { state.board[$0 * 8 + c] == ownPawn } }) {
                isolated |= bit(square)
            }
            if (0..<8).contains(where: { $0 != row && state.board[$0 * 8 + col] == ownPawn }) {
                doubled |= bit(square)
            }
        }
        return (passed, isolated, doubled)
    }
}
