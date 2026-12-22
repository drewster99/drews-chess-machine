import CryptoKit
import Foundation

/// The openings of a match between two networks (`--play-match`): the first
/// plies of recorded games.
///
/// Why a match needs them: both sides play close to greedily, so from the
/// starting position every game would be nearly the same game. Taking the
/// first games of a corpus that reach different positions, in corpus order,
/// needs no random draw: the same corpus, count and length give the same
/// openings in every match, so matches of different checkpoints compare on
/// the same games.
struct MatchOpenings: Sendable, Equatable {
    enum SelectionError: Error, LocalizedError, Equatable {
        case tooFew(found: Int, wanted: Int, plies: Int)

        var errorDescription: String? {
            switch self {
            case .tooFew(let found, let wanted, let plies):
                return "the corpus holds \(found) different \(plies)-ply openings, \(wanted) wanted"
            }
        }
    }

    let plies: Int
    let lines: [[ChessMove]]

    /// SHA-256 over the openings' moves in order: two matches with the same
    /// fingerprint were played from the same positions.
    var fingerprint: String {
        let text = lines.map { $0.map(\.uci).joined(separator: " ") }.joined(separator: "\n")
        return SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Collects openings one game at a time, so a caller reads only as many
    /// shards as it needs.
    struct Collector {
        let plies: Int
        let wanted: Int
        private(set) var lines: [[ChessMove]] = []
        private var reached: Set<String> = []

        init(plies: Int, wanted: Int) {
            precondition(plies > 0 && wanted > 0, "MatchOpenings.Collector: plies and wanted must be positive")
            self.plies = plies
            self.wanted = wanted
        }

        var isComplete: Bool { lines.count == wanted }

        /// Takes the game's opening unless the game starts from a set-up
        /// position, ends within the opening (a recorded game may go on past
        /// a draw nobody claimed; the match's rules end it there), or reaches
        /// a position an earlier opening already reached (a transposition
        /// would play the same games twice).
        mutating func offer(_ game: GameRecord) throws {
            guard !isComplete, game.startFEN == nil, game.moves.count > plies else { return }
            let line = Array(game.moves.prefix(plies))
            let engine = ChessGameEngine()
            for move in line {
                try engine.applyMoveAndAdvance(move)
                if engine.result != nil { return }
            }
            guard reached.insert(Self.positionName(engine)).inserted else { return }
            lines.append(line)
        }

        /// The position's FEN without its move counters, and with the en
        /// passant square only when a pawn can capture there: every double
        /// step sets the square, so two move orders into one position would
        /// otherwise count as two.
        private static func positionName(_ engine: ChessGameEngine) -> String {
            var fields = FENParser.fen(from: engine.state).split(separator: " ").prefix(4).map(String.init)
            let board = engine.state.board
            let canCaptureEnPassant = engine.state.enPassantSquare.map { square in
                engine.currentLegalMoves.contains { move in
                    move.toRow == square.row && move.toCol == square.col && move.fromCol != move.toCol
                        && board[move.fromRow * 8 + move.fromCol]?.type == .pawn
                }
            } ?? false
            if !canCaptureEnPassant { fields[3] = "-" }
            return fields.joined(separator: " ")
        }

        func openings() throws -> MatchOpenings {
            guard isComplete else { throw SelectionError.tooFew(found: lines.count, wanted: wanted, plies: plies) }
            return MatchOpenings(plies: plies, lines: lines)
        }
    }

    /// Long synchronous work (reads shards and replays openings): call off
    /// the cooperative pool.
    static func read(corpus: GameCorpusReadOnlyView, plies: Int, count: Int) throws -> MatchOpenings {
        var collector = Collector(plies: plies, wanted: count)
        for url in corpus.sealedShardURLs where !collector.isComplete {
            let shard = try GameCorpusShardIO.SealedShardGameStream(verifyingSealedShardAt: url)
            while !collector.isComplete, let game = shard.nextGame() { try collector.offer(game) }
        }
        return try collector.openings()
    }
}
