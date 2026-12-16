import XCTest
@testable import DrewsChessMachine

/// B1's Stockfish loss rules (`StockfishLoss`) and the engine search it uses
/// (`UCIArbiter.search`).
final class StockfishLossTests: XCTestCase {
    private static let engineURL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("bin/stockfish")

    private func engine(depth: Int = 12) async throws -> UCIArbiter {
        guard FileManager.default.isExecutableFile(atPath: Self.engineURL.path) else {
            throw XCTSkip("no Stockfish at \(Self.engineURL.path)")
        }
        let engine = UCIArbiter(configuration: .init(
            command: Self.engineURL, options: [.init(name: "Threads", value: "1"), .init(name: "Hash", value: "64")],
            goLimit: "depth \(depth)", label: "test"))
        try await engine.launch()
        try await engine.handshake()
        return engine
    }

    /// A move's child value for the mover, searched fresh.
    private func value(_ uci: String, from fen: String, engine: UCIArbiter) async throws -> Int {
        let state = try FENParser.parse(fen)
        let move = try XCTUnwrap(ChessMove.parseUCI(uci, legal: MoveGenerator.legalMoves(for: state)))
        switch BoardConceptLabels.outcome(after: move, in: state) {
        case .checkmate: return StockfishLoss.moverValue(.checkmate)
        case .stalemate: return StockfishLoss.moverValue(.stalemate)
        case .ongoing:
            try await engine.startNewGame()
            let child = FENParser.fen(from: MoveGenerator.applyMove(move, to: state))
            return StockfishLoss.moverValue(.engine(try await engine.search(fen: child, limit: "depth 12").score))
        }
    }

    /// Protects: an engine score for the child's side to move is negated into the mover's view, mates mapped to ±(100,000 − 100·|n|).
    /// Fails if: the negation is dropped or a mate's sign is reversed.
    func testChildValuesInTheMoversView() {
        XCTAssertEqual(StockfishLoss.moverValue(.engine(.centipawns(150))), -150)
        XCTAssertEqual(StockfishLoss.moverValue(.engine(.mate(2))), -(100_000 - 200), "the opponent mates in 2")
        XCTAssertEqual(StockfishLoss.moverValue(.engine(.mate(-3))), 100_000 - 300, "the opponent is mated in 3")
        XCTAssertEqual(StockfishLoss.moverValue(.checkmate), 100_000)
        XCTAssertEqual(StockfishLoss.moverValue(.stalemate), 0)
        XCTAssertEqual(StockfishLoss.loss(rightValue: 50, playedValue: 80), 0, "a better played move has no loss")
    }

    /// Protects: the production job router decides mate and stalemate children itself and sends only ongoing ones to the engine.
    /// Fails if: a terminal child becomes an engine job (Stockfish has no move to search there) or an ongoing one is decided locally.
    func testTerminalChildrenAreNeverEngineJobs() throws {
        let mating = try FENParser.parse("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        let fen = FENParser.fen(from: mating)
        let legal = MoveGenerator.legalMoves(for: mating)
        let mateMove = try XCTUnwrap(ChessMove.parseUCI("a1a8", legal: legal))
        let mate = StockfishLossCLI.childJob(state: mating, fen: fen, move: mateMove)
        XCTAssertNil(mate.job)
        XCTAssertEqual(mate.terminal, .checkmate)
        let quiet = try XCTUnwrap(ChessMove.parseUCI("a1a2", legal: legal))
        let ongoing = StockfishLossCLI.childJob(state: mating, fen: fen, move: quiet)
        XCTAssertNil(ongoing.terminal)
        XCTAssertEqual(ongoing.job?.searchFEN, FENParser.fen(from: MoveGenerator.applyMove(quiet, to: mating)))
        let staleState = try FENParser.parse("7k/8/5Q2/8/8/8/8/K7 w - - 0 1")
        let stale = StockfishLossCLI.childJob(state: staleState, fen: FENParser.fen(from: staleState),
                                              move: try XCTUnwrap(ChessMove.parseUCI("f6f7", legal: MoveGenerator.legalMoves(for: staleState))))
        XCTAssertEqual(stale.terminal, .stalemate)
    }

    /// Protects: `info` score parsing skips bounds.
    /// Fails if: an aspiration-window bound is taken as the score.
    func testInfoScoreParsing() {
        XCTAssertEqual(UCIScore.parse(infoLine: "info depth 14 seldepth 20 multipv 1 score cp 23 nodes 100 pv e2e4"), .centipawns(23))
        XCTAssertEqual(UCIScore.parse(infoLine: "info depth 9 score mate -3 nodes 5"), .mate(-3))
        XCTAssertNil(UCIScore.parse(infoLine: "info depth 14 score cp 40 lowerbound nodes 9"))
        XCTAssertNil(UCIScore.parse(infoLine: "info string NNUE evaluation"))
    }

    /// Protects: a move that loses a piece in a quiet position has a large positive loss; the right move's own loss is 0.
    /// Fails if: the child's score is not negated (the loss comes out negative, clamped to 0).
    func testHangingTheQueenHasAPositiveLoss() async throws {
        let engine = try await engine()
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        let right = try await value("f1b5", from: fen, engine: engine)
        let blunder = try await value("f3e5", from: fen, engine: engine)   // Nxe5? Nxe5 loses the knight for a pawn
        await engine.shutdown()
        XCTAssertEqual(StockfishLoss.loss(rightValue: right, playedValue: right), 0)
        XCTAssertGreaterThan(StockfishLoss.loss(rightValue: right, playedValue: blunder), 150)
        // Unnegated (the opponent's view) the blunder would score higher than the right move.
        XCTAssertGreaterThan(right, blunder)
    }

    /// Protects: a mate-in-1 puzzle whose played move misses the mate counts as "mate missed" with a capped loss of 2,000; a stalemating move scores 0.
    /// Fails if: a checkmating child is sent to the engine, the cap is not applied, or stalemate is scored as a loss for the mover.
    func testMateMissedAndStalemate() async throws {
        let engine = try await engine()
        let fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
        let mate = try await value("a1a8", from: fen, engine: engine)
        let quiet = try await value("a1a2", from: fen, engine: engine)
        let stale = try await value("f6f7", from: "7k/8/5Q2/8/8/8/8/K7 w - - 0 1", engine: engine)
        await engine.shutdown()
        XCTAssertEqual(mate, 100_000)
        XCTAssertTrue(StockfishLoss.isMateMissed(rightValue: mate, playedValue: quiet))
        XCTAssertEqual(StockfishLoss.cappedLoss(StockfishLoss.loss(rightValue: mate, playedValue: quiet)), 2_000)
        XCTAssertEqual(stale, 0)
    }

    /// Protects: a cached evaluation equals a fresh one, and rows made under another depth or binary are never reused.
    /// Fails if: the cache key ignores the engine identity, or searches depend on the previous search's hash.
    func testCacheIsKeyedByEngineIdentityAndEqualsAFreshSearch() async throws {
        let engine = try await engine()
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        try await engine.startNewGame()
        let first = try await engine.search(fen: fen, limit: "depth 12").score
        try await engine.startNewGame()
        _ = try await engine.search(fen: "8/8/8/8/8/4k3/8/4K2R w K - 0 1", limit: "depth 12")
        try await engine.startNewGame()
        let again = try await engine.search(fen: fen, limit: "depth 12").score
        await engine.shutdown()
        XCTAssertEqual(first, again)

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("sf-cache-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: folder) }
        let identity = StockfishLoss.EngineIdentity(binarySHA256: "abc", idName: "SF", depth: 12, threads: 1, hashMB: 64, multiPV: 1)
        try StockfishLoss.publishCachePart([.init(fen: fen, move: "f1b5", engine: identity, score: first)], folder: folder, run: "t", part: 0)
        XCTAssertEqual(try StockfishLoss.loadCache(folder: folder, engine: identity)[StockfishLoss.cacheKey(fen: fen, move: "f1b5")], first)
        let deeper = StockfishLoss.EngineIdentity(binarySHA256: "abc", idName: "SF", depth: 14, threads: 1, hashMB: 64, multiPV: 1)
        let otherBinary = StockfishLoss.EngineIdentity(binarySHA256: "def", idName: "SF", depth: 12, threads: 1, hashMB: 64, multiPV: 1)
        XCTAssertTrue(try StockfishLoss.loadCache(folder: folder, engine: deeper).isEmpty)
        XCTAssertTrue(try StockfishLoss.loadCache(folder: folder, engine: otherBinary).isEmpty)
        let otherHash = StockfishLoss.EngineIdentity(binarySHA256: "abc", idName: "SF", depth: 12, threads: 1, hashMB: 128, multiPV: 1)
        XCTAssertTrue(try StockfishLoss.loadCache(folder: folder, engine: otherHash).isEmpty)
    }

    /// Protects: a loss group under the 30-puzzle minimum shows its counts only (ST4), like every other insight product.
    /// Fails if: a mean or median is written for a group of ten puzzles, or the rule hides a group's statistics at 30.
    func testSmallLossGroupsShowCountsOnly() throws {
        var groups = StockfishLossCLI.LossGroups()
        for k in 0..<AblationSummary.minimumCellPuzzles {
            groups.add(keys: k < 10 ? ["all", "tag:equality"] : ["all"], loss: 40, mateMissed: false, solved: true)
        }
        let object = groups.jsonObject
        let small = try XCTUnwrap(object["tag:equality"] as? [String: Any])
        XCTAssertEqual(small["n"] as? Int, 10)
        XCTAssertNil(small["mean_capped_loss"])
        XCTAssertNil(small["median_loss"])
        XCTAssertNotNil(small["statistics"])
        let all = try XCTUnwrap(object["all"] as? [String: Any])
        XCTAssertEqual(all["n"] as? Int, AblationSummary.minimumCellPuzzles)
        XCTAssertEqual(all["mean_capped_loss"] as? Double, Double(StockfishLoss.cappedLoss(40)))
        XCTAssertEqual(all["median_loss"] as? Double, 40)
    }
}
