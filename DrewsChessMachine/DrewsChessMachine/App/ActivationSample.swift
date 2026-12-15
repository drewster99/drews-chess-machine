import CryptoKit
import Foundation

/// F3's fixed sample of positions (`documentation/plans-active/NETWORK_INSIGHT_PLAN.md`,
/// F3 "Sample"): one position per game of a corpus (the held-out elite
/// corpus for the statistics), deduplicated by `PositionKey`, drawn once
/// under a seed and stored as boards, not planes, so each model encodes the
/// same boards with its own encoding.
///
/// A position is stored as its game's ID, its FEN, and the game's start and
/// moves up to it (`PackedMove`, the corpus's own packing): replaying them
/// rebuilds the exact repetition history the encoder reads, which a FEN
/// alone does not carry.
///
/// Folds (train 60 / validation 20 / test 20) come from a hash of the game
/// ID and are frozen in the file, so every checkpoint and run sees the same
/// split, and all squares of a board share its position's fold.
struct ActivationSample: Codable, Equatable, Sendable {
    static let schema = 1
    /// The draw's stream under the sample's seed.
    static let stream = DCMStream.activationSample

    enum Fold: String, Codable, CaseIterable, Sendable {
        case train
        case validation
        case test
    }

    struct Entry: Codable, Equatable, Sendable {
        /// `<shard file>#<index in the shard>`: unique within its corpus.
        let game: String
        let fen: String
        /// The game's start FEN; nil for the standard start.
        let startFEN: String?
        /// The game's moves before this position (`PackedMove`).
        let moves: [UInt16]
        let fold: Fold

        enum CodingKeys: String, CodingKey {
            case game, fen, moves, fold
            case startFEN = "start_fen"
        }
    }

    enum SampleError: Error, LocalizedError, Equatable {
        case invalid(String)

        var errorDescription: String? {
            switch self {
            case .invalid(let detail): return "activation sample: \(detail)"
            }
        }
    }

    let schema: Int
    let corpusID: String
    /// The draw's master seed, as a decimal string (above 2^53 survives JSON).
    let seed: String
    let streamName: String
    let streamDerivation: String
    let requested: Int
    let entries: [Entry]

    enum CodingKeys: String, CodingKey {
        case schema, seed, requested, entries
        case corpusID = "corpus_id"
        case streamName = "stream"
        case streamDerivation = "stream_derivation"
    }

    /// The fold of `game`: the first eight bytes of SHA-256 of its ID,
    /// big-endian, modulo 100 (below 60 train, below 80 validation, else
    /// test).
    static func fold(game: String) -> Fold {
        let digest = SHA256.hash(data: Data(game.utf8))
        let value = digest.prefix(8).reduce(UInt64(0)) { ($0 << 8) | UInt64($1) } % 100
        switch value {
        case ..<60: return .train
        case ..<80: return .validation
        default: return .test
        }
    }

    /// Draws `count` positions from the sealed shards of the corpus at
    /// `directory`: the games in an order shuffled under `seed`, one ply per
    /// game drawn from the same stream, a position whose `PositionKey`
    /// already appeared skipped. Fewer than `count` positions is refused.
    /// Long synchronous work: call off the cooperative pool.
    static func draw(corpusDirectory directory: URL, count: Int, seed: UInt64) throws -> ActivationSample {
        guard count > 0 else { throw SampleError.invalid("a sample needs at least one position") }
        let corpus = try GameCorpus.openReadOnly(directory: directory)
        var games: [(id: String, record: GameRecord)] = []
        for url in corpus.sealedShardURLs {
            let shard = try GameCorpusShardIO.readSealed(at: url)
            for (index, game) in shard.games.enumerated() {
                games.append(("\(url.lastPathComponent)#\(index)", game))
            }
        }
        var random = DCMRandomStreams(masterSeed: seed).generator(stream)
        var order = Array(games.indices)
        // Fisher-Yates through the stream (no defaulted generator).
        if order.count > 1 {
            for i in stride(from: order.count - 1, to: 0, by: -1) {
                order.swapAt(i, random.nextBounded(i + 1))
            }
        }
        var seen = Set<PositionKey>()
        var entries: [Entry] = []
        for index in order {
            guard entries.count < count else { break }
            let game = games[index]
            guard !game.record.moves.isEmpty else { continue }
            let ply = random.nextBounded(game.record.moves.count)
            let start = try game.record.startFEN.map { try FENParser.parse($0) } ?? .starting
            let engine = ChessGameEngine(state: start, adjudication: .serverAuthoritative)
            for move in game.record.moves.prefix(ply) {
                try engine.applyMoveAndAdvance(move)
            }
            guard seen.insert(PositionKey(from: engine.state)).inserted else { continue }
            entries.append(Entry(game: game.id, fen: FENParser.fen(from: engine.state), startFEN: game.record.startFEN,
                                 moves: game.record.moves.prefix(ply).map(PackedMove.pack), fold: fold(game: game.id)))
        }
        guard entries.count == count else {
            throw SampleError.invalid("the corpus gives \(entries.count) distinct positions, fewer than \(count)")
        }
        return ActivationSample(schema: schema, corpusID: corpus.corpusID, seed: String(seed), streamName: stream.name,
                                streamDerivation: DCMRandomStreams.derivationVersion, requested: count, entries: entries)
    }

    /// One replayed position: the board, the encoder's history, its game.
    struct Position: Sendable {
        let state: GameState
        let history: [GameState]
        let fold: Fold
    }

    /// Every entry replayed from its game's start, checked against its
    /// stored FEN; refuses a file whose folds do not follow `fold(game:)`
    /// or that repeats a game or a position.
    func positions() throws -> [Position] {
        guard schema == Self.schema else { throw SampleError.invalid("schema \(schema), not \(Self.schema)") }
        guard requested > 0, entries.count == requested else {
            throw SampleError.invalid("\(entries.count) entries for \(requested) requested positions")
        }
        var games = Set<String>()
        var keys = Set<PositionKey>()
        return try entries.enumerated().map { offset, entry in
            guard entry.fold == Self.fold(game: entry.game) else {
                throw SampleError.invalid("entry \(offset) (\(entry.game)) is in fold \(entry.fold.rawValue), "
                    + "its game's hash says \(Self.fold(game: entry.game).rawValue)")
            }
            guard games.insert(entry.game).inserted else { throw SampleError.invalid("game \(entry.game) appears twice") }
            let start = try entry.startFEN.map { try FENParser.parse($0) } ?? .starting
            let engine = ChessGameEngine(state: start, adjudication: .serverAuthoritative)
            for packed in entry.moves {
                try engine.applyMoveAndAdvance(try PackedMove.unpack(packed))
            }
            guard FENParser.fen(from: engine.state) == entry.fen else {
                throw SampleError.invalid("entry \(offset) (\(entry.game)) replays to another position than its FEN")
            }
            guard keys.insert(PositionKey(from: engine.state)).inserted else {
                throw SampleError.invalid("entry \(offset) (\(entry.game)) repeats an earlier position")
            }
            return Position(state: engine.state, history: engine.recentStates, fold: entry.fold)
        }
    }

    /// SHA-256 of the fold's game IDs in sample order, one per line: equal
    /// for two runs exactly when they split the sample the same way.
    func foldDigest(_ fold: Fold) -> String {
        let text = entries.filter { $0.fold == fold }.map(\.game).joined(separator: "\n")
        return AblationRunFolder.hex(SHA256.hash(data: Data(text.utf8)))
    }

    /// The file's bytes as written (sorted keys), and their SHA-256: the
    /// sample's identity in every product that reads it.
    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }

    static func read(at url: URL) throws -> (sample: ActivationSample, sha256: String) {
        let data = try Data(contentsOf: url)
        let sample = try JSONDecoder().decode(ActivationSample.self, from: data)
        return (sample, AblationRunFolder.hex(SHA256.hash(data: data)))
    }
}

/// The board labels F3's ridge statistics carry (from `BoardConceptLabels`,
/// F1, the one definition of each fact): per square in the encoder frame
/// (the activations' frame), and per position.
enum ActivationConceptLabels {
    /// Square labels, 0 or 1 each: the 13 square states (empty, the mover's
    /// six pieces, the opponent's six), then attack, pin, hanging, king-ring
    /// (the ring, its attacked squares, the other side's pieces attacking it)
    /// and pawn-structure facts for both sides, and the checkers. Every
    /// square set `BoardConceptLabels` computes is here.
    static let squareNames: [String] = {
        let pieces = ["pawn", "knight", "bishop", "rook", "queen", "king"]
        var names = ["empty"] + pieces.map { "mover_\($0)" } + pieces.map { "opponent_\($0)" }
        for fact in ["attacked_by", "pinned", "hanging", "king_ring", "king_ring_attacked", "king_ring_attacker",
                     "passed_pawn", "isolated_pawn", "doubled_pawn"] {
            names += ["mover_\(fact)", "opponent_\(fact)"]
        }
        return names + ["checker"]
    }()

    /// Position labels: in check (0/1), the material-bucket index, material
    /// balance (the mover's minus the opponent's), each side's mobility,
    /// legal moves, open files and non-pawn pieces.
    static let globalNames = ["in_check", "phase_bucket", "material_balance", "mover_mobility", "opponent_mobility",
                              "legal_moves", "open_files", "non_pawn_pieces"]

    /// `labels`'s square labels, `squareNames.count` values per encoder-frame
    /// square, square-major (`square × count + label`).
    static func squareValues(_ labels: BoardConceptLabels) -> [Double] {
        let count = squareNames.count
        var out = [Double](repeating: 0, count: 64 * count)
        let states = ActivationNeighbourhood.encoderFrameStates(labels.state)
        for square in 0..<64 {
            out[square * count + Int(states[square])] = 1
        }
        let mover = labels.moverSide, opponent = labels.opponentSide
        let sets: [UInt64] = [
            mover.attacks, opponent.attacks, mover.pinned, opponent.pinned, mover.hanging, opponent.hanging,
            mover.kingRing, opponent.kingRing, mover.kingRingAttacked, opponent.kingRingAttacked,
            mover.kingRingAttackers, opponent.kingRingAttackers, mover.passedPawns, opponent.passedPawns,
            mover.isolatedPawns, opponent.isolatedPawns, mover.doubledPawns, opponent.doubledPawns, labels.checkers,
        ]
        precondition(13 + sets.count == count, "one square set per label after the 13 states")
        for (offset, set) in sets.enumerated() {
            for square in BoardConceptLabels.squares(in: labels.encoderFrame(set)) {
                out[square * count + 13 + offset] = 1
            }
        }
        return out
    }

    /// `labels`'s position labels, in `globalNames` order.
    static func globalValues(_ labels: BoardConceptLabels) -> [Double] {
        let balance = labels.mover == .white
            ? labels.material.white - labels.material.black
            : labels.material.black - labels.material.white
        return [labels.inCheck ? 1 : 0, Double(labels.phaseBucket), Double(balance), Double(labels.moverSide.mobility),
                Double(labels.opponentSide.mobility), Double(labels.legalMoves.count), Double(labels.openFiles.count),
                Double(labels.nonPawnPieces)]
    }
}
