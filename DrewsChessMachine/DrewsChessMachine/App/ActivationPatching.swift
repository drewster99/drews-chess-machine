import Foundation

/// A9, minimal edits and activation patching
/// (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md` A9, phase 8): the
/// pure parts `PatchingCLI` and the tests share.
///
/// **Edits.** A pair is a puzzle position P the network solves and a legal
/// position Q made from it by removing one non-king piece (a blocker, a
/// pinned defender, a pawn's blocker…), with the same side to move, where the
/// network's decision flips: it no longer plays an accepted move in Q. Both
/// positions are legal: the side not to move is not in check. Pieces of the
/// accepted moves (the one that moves, the one it takes) are never removed,
/// the accepted moves legal in P are exactly those legal in Q, and Q's rival
/// (the move it prefers) is legal in P too, so both margins are measured over
/// the same pair of moves. These are fragile positions by construction
/// (selection bias): one removal flipped the decision.
///
/// **Patching.** Q's forward pass runs with P's activations put in at block k
/// (`AblationIntervention.inject`) on some squares; the measure is the
/// fraction of the frozen logit margin restored,
/// (m(patched) − m(Q)) / (m(P) − m(Q)), with every margin
/// logsumexp(z_A) − z_{r₀} against Q's rival r₀ (`PolicyMargin`'s frozen
/// margin). It depends only on the logits of the accepted moves and r₀, which
/// are legal in both positions.
enum ActivationPatching {
    /// One removal.
    struct Edit: Codable, Equatable, Sendable {
        /// `GameState.board` index (row 0 = rank 8).
        let square: Int
        let piece: String
        let pieceColor: String

        enum CodingKeys: String, CodingKey {
            case square, piece
            case pieceColor = "piece_color"
        }

        /// The square's name (`e4`, `BoardEncoder.squareName`).
        var squareName: String { BoardEncoder.squareName(square) }
    }

    /// A candidate Q of one puzzle.
    struct Candidate: Sendable {
        let edit: Edit
        let state: GameState
    }

    /// Every legal single-piece removal of `state` that keeps `acceptable`'s
    /// legal moves exactly as they are, in square order. Castling rights of
    /// a removed rook on its corner, and the en-passant square of a removed
    /// pawn that just moved two squares, are cleared, so Q is a position a
    /// game could hold. Refused (left out): removing a king, a piece of an
    /// accepted move, or a removal that leaves the side not to move in check.
    static func removals(of state: GameState, acceptable: Set<ChessMove>) -> [Candidate] {
        // P itself must be legal: a set file can hold a structurally valid
        // FEN whose side not to move is in check.
        guard !MoveGenerator.isInCheck(state, color: state.currentPlayer.opposite) else { return [] }
        let legalBefore = Set(MoveGenerator.legalMoves(for: state))
        let accepted = acceptable.intersection(legalBefore)
        guard !accepted.isEmpty else { return [] }
        var protected = Set<Int>()
        for move in accepted {
            protected.insert(move.fromRow * 8 + move.fromCol)
            protected.insert(move.toRow * 8 + move.toCol)
        }
        var out: [Candidate] = []
        for square in 0..<64 {
            guard let piece = state.board[square], piece.type != .king, !protected.contains(square) else { continue }
            let edited = removing(square: square, from: state)
            guard !MoveGenerator.isInCheck(edited, color: edited.currentPlayer.opposite) else { continue }
            let legalAfter = Set(MoveGenerator.legalMoves(for: edited))
            guard acceptable.intersection(legalAfter) == accepted, legalAfter.count > accepted.count else { continue }
            out.append(Candidate(edit: Edit(square: square, piece: "\(piece.type)", pieceColor: "\(piece.color)"),
                                 state: edited))
        }
        return out
    }

    /// `state` with the piece on `square` removed (castling and en passant
    /// made consistent with the removal).
    static func removing(square: Int, from state: GameState) -> GameState {
        var board = state.board
        let removed = board[square]
        board[square] = nil
        let row = square / 8
        let col = square % 8
        let rook = removed?.type == .rook
        let whiteRook = rook && removed?.color == .white
        let blackRook = rook && removed?.color == .black
        var enPassant = state.enPassantSquare
        if let ep = enPassant, removed?.type == .pawn {
            // The pawn that just moved two squares stands one row past the
            // en-passant square, on the side of the player who moved it.
            let pawnRow = state.currentPlayer == .white ? ep.row + 1 : ep.row - 1
            if row == pawnRow, col == ep.col { enPassant = nil }
        }
        return GameState(
            board: board, currentPlayer: state.currentPlayer,
            whiteKingsideCastle: state.whiteKingsideCastle && !(whiteRook && square == 63),
            whiteQueensideCastle: state.whiteQueensideCastle && !(whiteRook && square == 56),
            blackKingsideCastle: state.blackKingsideCastle && !(blackRook && square == 7),
            blackQueensideCastle: state.blackQueensideCastle && !(blackRook && square == 0),
            enPassantSquare: enPassant, halfmoveClock: state.halfmoveClock,
            repetitionCount: state.repetitionCount, recentRepetitionMask: state.recentRepetitionMask)
    }

    // MARK: - Margins

    /// The frozen margin logsumexp(z_A) − z_{rival} of one position's raw
    /// policy logits (`PolicyMargin.compute`, the one margin): `moves` are
    /// the accepted moves and the rival with their policy indices.
    static func frozenMargin(logits: UnsafeBufferPointer<Float>, accepted: [MoveIndex], rival: MoveIndex) -> Double {
        let entries = (accepted + [rival]).map {
            PolicyMargin.LegalMoveLogit(move: $0.move, policyIndex: $0.policyIndex, logit: logits[$0.policyIndex])
        }
        return PolicyMargin.compute(logits: entries, accepted: Set(accepted.map(\.policyIndex)),
                                    frozen: .rival(rival.policyIndex)).frozenMargin
    }

    struct MoveIndex: Sendable, Equatable {
        let move: ChessMove
        let policyIndex: Int
    }

    /// (m(patched) − m(recipient)) / (m(donor) − m(recipient)); nil when the
    /// donor and recipient margins are equal (no gap to restore) or any
    /// margin is not finite.
    static func restoreFraction(patched: Double, recipient: Double, donor: Double) -> Double? {
        let gap = donor - recipient
        guard patched.isFinite, recipient.isFinite, donor.isFinite, gap != 0 else { return nil }
        return (patched - recipient) / gap
    }

    // MARK: - Squares

    /// The convolutional receptive-field radius (Chebyshev, in squares) of
    /// block `block`'s state: the stem's and every conv of blocks 0…`block`.
    /// A width change's 1×1 skip projection adds nothing.
    static func receptiveFieldRadius(throughBlock block: Int, architecture: NetworkArchitecture) -> Int {
        var radius = (architecture.stemConvKernelSize - 1) / 2
        for spec in architecture.expandedBlocks.prefix(block + 1) {
            radius += (spec.conv1KernelSize - 1) / 2 + (spec.conv2KernelSize - 1) / 2
        }
        return radius
    }

    /// What mixes squares beyond the convolutions before block `block`'s
    /// state: SE blocks (a board-wide pool) and Engram branches (keys read
    /// beyond one square). Empty when the receptive field is exact.
    static func globalMixing(throughBlock block: Int, architecture: NetworkArchitecture) -> [String] {
        var out: [String] = []
        for (index, spec) in architecture.expandedBlocks.prefix(block + 1).enumerated() where spec.seStyle != .none {
            out.append("block\(index) SE")
        }
        for branch in architecture.engram?.branches ?? [] {
            switch branch.insertion {
            case .afterStem: out.append("engram \(branch.name) after the stem")
            case .afterBlock(let index) where index <= block: out.append("engram \(branch.name) after block \(index)")
            case .afterBlock: continue
            }
        }
        return out
    }

    /// Encoder-frame squares (row × 8 + col) within Chebyshev distance
    /// `radius` of `center`.
    static func region(around center: Int, radius: Int) -> [Int] {
        let row = center / 8
        let col = center % 8
        return (0..<64).filter { max(abs($0 / 8 - row), abs($0 % 8 - col)) <= radius }
    }

    /// The encoder-frame square of board square `square` for `mover`
    /// (`BoardEncoder.encoderSquare`, the one mapping).
    static func encoderSquare(_ square: Int, mover: PieceColor) -> Int {
        let mapped = BoardEncoder.encoderSquare(row: square / 8, col: square % 8, perspective: mover)
        return mapped.row * 8 + mapped.col
    }

    /// The board square of encoder-frame square `square` for `mover`.
    static func boardSquare(encoder square: Int, mover: PieceColor) -> Int {
        let mapped = BoardEncoder.absoluteSquare(encoderRow: square / 8, encoderCol: square % 8, perspective: mover)
        return mapped.row * 8 + mapped.col
    }

    /// An injection keep (`[units, 8, 8]`, NCHW) patching `squares`
    /// (encoder frame) of every unit: 0 there, 1 elsewhere.
    static func keep(patching squares: [Int], units: Int) -> [Float] {
        var keep = [Float](repeating: 1, count: units * 64)
        for unit in 0..<units {
            for square in squares { keep[unit * 64 + square] = 0 }
        }
        return keep
    }

    /// Whether a patch of block `block`'s state (and the feature skip, when
    /// the model routes one) is a full patch: no other path carries the
    /// recipient's board past it. Otherwise the label names what still reads
    /// the recipient (F4b: "partial patch: …").
    static func completeness(afterBlock block: Int, architecture: NetworkArchitecture) -> String {
        let unpatched = AblationSiteDataflow.downstreamInputPaths(afterBlock: block, architecture: architecture).filter {
            if case .featureSkip = $0 { return false }
            return true
        }
        guard !unpatched.isEmpty else { return "full" }
        return "partial patch: " + unpatched.map(\.description).joined(separator: "; ") + " read the recipient"
    }

    /// The sites a block-`block` patch injects: the block's state, and the
    /// routed feature skip when the model has one.
    static func patchSites(block: Int, architecture: NetworkArchitecture) -> [AblationSiteID] {
        let routesSkip = architecture.featureSkipEnabled
            && (architecture.featureSkipToPolicyHead || architecture.featureSkipToValueHead)
        return [.blockState(block: block)] + (routesSkip ? [.featureSkip] : [])
    }
}

/// `summary.json` of a patching run: per block, the restore fractions'
/// distribution for each patch and donor, and the controls.
struct PatchingSummary: Codable, Sendable {
    /// Mean and median of the defined values, and how many there are.
    struct Distribution: Codable, Equatable, Sendable {
        let count: Int
        let mean: Double?
        let median: Double?

        init(_ values: [Double?]) {
            let defined = values.compactMap { $0 }
            count = defined.count
            mean = defined.isEmpty ? nil : defined.reduce(0, +) / Double(defined.count)
            median = AblationPropagation.median(defined)
        }

        private enum CodingKeys: String, CodingKey { case count, mean, median }

        /// Without defined values, `mean` and `median` are written as null
        /// (not available), never left out of `summary.json`.
        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(count, forKey: .count)
            try container.encode(mean, forKey: .mean)
            try container.encode(median, forKey: .median)
        }
    }

    struct Block: Codable, Sendable {
        let block: Int
        /// Confirmed pairs whose flip holds on this block's network (the
        /// pairs every distribution below is over).
        let pairs: Int
        let fullMatched: Distribution
        let fullUnrelated: Distribution
        let regionMatched: Distribution
        let regionUnrelated: Distribution
        /// The removed square's own single-square patch.
        let editedSquareMatched: Distribution
        let editedSquareUnrelated: Distribution
        /// Each pair's largest single-square restore.
        let bestSquareMatched: Distribution
        let bestSquareUnrelated: Distribution
        /// Pairs whose largest single-square restore (matched) is on a square
        /// of the receptive-field region.
        let bestSquareInRegion: Int
        /// Pairs whose matched full patch restores at least half the margin.
        let fullMatchedAtLeastHalf: Int
        let controls: PatchingCLI.BlockControls

        enum CodingKeys: String, CodingKey {
            case block, controls, pairs
            case fullMatched = "full_matched"
            case fullUnrelated = "full_unrelated"
            case regionMatched = "region_matched"
            case regionUnrelated = "region_unrelated"
            case editedSquareMatched = "edited_square_matched"
            case editedSquareUnrelated = "edited_square_unrelated"
            case bestSquareMatched = "best_square_matched"
            case bestSquareUnrelated = "best_square_unrelated"
            case bestSquareInRegion = "best_square_in_region"
            case fullMatchedAtLeastHalf = "full_matched_at_least_half"
        }
    }

    /// Pairs measured, and of them those whose flip held when scored
    /// together (the only ones summarized).
    let pairs: Int
    let confirmedPairs: Int
    let removedPieces: [String: Int]
    let categories: [String: Int]
    let blocks: [Block]

    enum CodingKeys: String, CodingKey {
        case pairs, categories, blocks
        case confirmedPairs = "confirmed_pairs"
        case removedPieces = "removed_pieces"
    }

    static func make(lines all: [PatchingCLI.PairLine], controls: [PatchingCLI.BlockControls]) -> PatchingSummary {
        let lines = all.filter(\.flipConfirmed)
        var pieces: [String: Int] = [:]
        var categories: [String: Int] = [:]
        for line in lines {
            pieces["\(line.edit.pieceColor) \(line.edit.piece)", default: 0] += 1
            categories[line.category, default: 0] += 1
        }
        let perBlock = controls.map { control in
            let results = lines.compactMap { line in
                line.blocks.first { $0.block == control.block && $0.flipHolds }.map { (line, $0) }
            }
            func best(_ map: [Double?]) -> (square: Int, value: Double)? {
                map.enumerated().compactMap { index, value in value.map { (index, $0) } }.max { $0.1 < $1.1 }
            }
            return Block(
                block: control.block, pairs: results.count,
                fullMatched: Distribution(results.map(\.1.fullMatched)),
                fullUnrelated: Distribution(results.map(\.1.fullUnrelated)),
                regionMatched: Distribution(results.filter(\.1.regionFlipHolds).map(\.1.regionMatched)),
                regionUnrelated: Distribution(results.filter(\.1.regionFlipHolds).map(\.1.regionUnrelated)),
                editedSquareMatched: Distribution(results.map { $0.1.squaresMatched[$0.0.edit.square] }),
                editedSquareUnrelated: Distribution(results.map { $0.1.squaresUnrelated[$0.0.edit.square] }),
                bestSquareMatched: Distribution(results.map { best($0.1.squaresMatched)?.value }),
                bestSquareUnrelated: Distribution(results.map { best($0.1.squaresUnrelated)?.value }),
                bestSquareInRegion: results.filter { pair in
                    best(pair.1.squaresMatched).map { pair.1.regionSquares.contains($0.square) } ?? false
                }.count,
                fullMatchedAtLeastHalf: results.filter { ($0.1.fullMatched ?? -.infinity) >= 0.5 }.count,
                controls: control)
        }
        return PatchingSummary(pairs: all.count, confirmedPairs: lines.count, removedPieces: pieces, categories: categories, blocks: perBlock)
    }
}
