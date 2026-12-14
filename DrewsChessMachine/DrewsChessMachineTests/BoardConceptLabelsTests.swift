import Foundation
import XCTest
@testable import DrewsChessMachine

/// F1's board labels (`BoardConceptLabels`) and the encoder's one square
/// mapping (`BoardEncoder.encoderSquare`).
final class BoardConceptLabelsTests: XCTestCase {
    /// Absolute square index of an algebraic square (row 0 = rank 8).
    private func sq(_ name: String) -> Int {
        let chars = Array(name.utf8)
        let col = Int(chars[0]) - Int(UInt8(ascii: "a"))
        let rank = Int(chars[1]) - Int(UInt8(ascii: "0"))
        return (8 - rank) * 8 + col
    }

    private func labels(_ fen: String) throws -> BoardConceptLabels { try BoardConceptLabels(try FENParser.parse(fen)) }

    private func move(_ uci: String, _ labels: BoardConceptLabels) throws -> ChessMove {
        try XCTUnwrap(ChessMove.parseUCI(uci, legal: labels.legalMoves), "\(uci) is legal")
    }

    /// Protects: a piece of every type standing between its king and an enemy slider is pinned.
    /// Fails if: the pin rule skips a piece type or reads the wrong side's pins.
    func testPinsThroughEveryPieceType() throws {
        for piece in ["N", "B", "R", "Q", "P"] {
            let labels = try labels("4r2k/8/8/8/8/8/4\(piece)3/4K3 w - - 0 1")
            XCTAssertEqual(labels.moverSide.pinned, BoardConceptLabels.bit(sq("e2")), "\(piece) on e2 is pinned")
            XCTAssertEqual(labels.opponentSide.pinned, 0)
        }
        // A diagonal pin, and no pin when two pieces stand in the ray.
        XCTAssertEqual(try labels("7k/8/8/8/1b6/8/3N4/4K3 w - - 0 1").moverSide.pinned, BoardConceptLabels.bit(sq("d2")))
        XCTAssertEqual(try labels("4r2k/8/8/8/8/4N3/4B3/4K3 w - - 0 1").moverSide.pinned, 0)
    }

    /// Protects: move kinds: en passant, discovered check, promotion vs underpromotion, castling, quiet.
    /// Fails if: en passant is not counted as a capture, a discovered check is missed, or a knight promotion reads as a plain promotion.
    func testMoveKinds() throws {
        let ep = try labels("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        XCTAssertEqual(try ep.moveTypes(try move("e5d6", ep)), [.capture, .enPassant])
        let discovered = try labels("4k3/8/8/8/4N3/8/8/4RK2 w - - 0 1")
        XCTAssertTrue(try discovered.moveTypes(try move("e4c5", discovered)).contains(.check))
        XCTAssertEqual(try discovered.moveTypes(try move("f1g1", discovered)), .quiet)
        let promote = try labels("7k/P7/8/8/8/8/8/4K3 w - - 0 1")
        XCTAssertEqual(try promote.moveTypes(try move("a7a8q", promote)), [.promotion, .check])
        XCTAssertEqual(try promote.moveTypes(try move("a7a8n", promote)), [.promotion, .underpromotion])
        let castle = try labels("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        XCTAssertEqual(try castle.moveTypes(try move("e1g1", castle)), [.castling])
        XCTAssertEqual(BoardConceptLabels.MoveTypes.quiet.names, ["quiet"])
    }

    /// Protects: checkers and check; checkmate / stalemate outcomes of a move.
    /// Fails if: checkers are read for the wrong side, or a stalemate reads as mate.
    func testCheckersAndOutcomes() throws {
        let checked = try labels("4k3/8/8/8/8/8/8/q3K3 w - - 0 1")
        XCTAssertTrue(checked.inCheck)
        XCTAssertEqual(checked.checkers, BoardConceptLabels.bit(sq("a1")))
        let mateIn1 = try FENParser.parse("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        let rookMate = try XCTUnwrap(ChessMove.parseUCI("a1a8", legal: MoveGenerator.legalMoves(for: mateIn1)))
        XCTAssertEqual(BoardConceptLabels.outcome(after: rookMate, in: mateIn1), .checkmate)
        let trueStale = try FENParser.parse("7k/8/5Q2/8/8/8/8/K7 w - - 0 1")
        let qf7 = try XCTUnwrap(ChessMove.parseUCI("f6f7", legal: MoveGenerator.legalMoves(for: trueStale)))
        XCTAssertEqual(BoardConceptLabels.outcome(after: qf7, in: trueStale), .stalemate)
    }

    /// Protects: a slider behind a piece of its own colour attacks nothing through it (checkers, hanging).
    /// Fails if: the attacker scan drops the attacker's own pieces from the board, as the first implementation did
    /// (97 of 10,000 held-out positions then named a blocked rook or bishop as a checker).
    func testAttackersAreBlockedByTheirOwnPieces() throws {
        // White rook f4 behind its own pawn f6, black king f8 to move: no check.
        let blocked = try labels("5k2/8/5P2/8/5R2/8/8/4K3 b - - 0 1")
        XCTAssertFalse(blocked.inCheck)
        XCTAssertEqual(blocked.checkers, 0)
        XCTAssertEqual(BoardConceptLabels.attackers(of: sq("f8"), by: .white, in: blocked.state), 0)
        // Black rook d8 behind its own pawn d6: the white rook d4 is attacked by nothing.
        let shielded = try labels("3rk3/8/3p4/8/3R4/8/8/6K1 w - - 0 1")
        XCTAssertEqual(shielded.moverSide.hanging & BoardConceptLabels.bit(sq("d4")), 0)
    }

    /// Protects: hanging = attacked and undefended, or attacked by a cheaper non-king piece.
    /// Fails if: a defended piece attacked only by the king counts as hanging, or a cheaper attacker is ignored.
    func testHangingPieces() throws {
        // Knight d4 defended by pawn c3, attacked by pawn e5: hangs (cheaper attacker).
        XCTAssertNotEqual(try labels("4k3/8/8/4p3/3N4/2P5/8/4K3 w - - 0 1").moverSide.hanging & BoardConceptLabels.bit(sq("d4")), 0)
        // Rook d4 undefended, attacked by rook d8: hangs.
        XCTAssertNotEqual(try labels("3rk3/8/8/8/3R4/8/8/6K1 w - - 0 1").moverSide.hanging & BoardConceptLabels.bit(sq("d4")), 0)
        // Rook d4 defended by rook d1, attacked by rook d8: equal value, defended: not hanging.
        XCTAssertEqual(try labels("3rk3/8/8/8/3R4/8/8/3RK3 w - - 0 1").moverSide.hanging & BoardConceptLabels.bit(sq("d4")), 0)
        // Pawn e2 defended by king e1, attacked only by the black king on e3: not hanging.
        XCTAssertEqual(try labels("8/8/8/8/8/4k3/4P3/4K3 w - - 0 1").moverSide.hanging & BoardConceptLabels.bit(sq("e2")), 0)
    }

    /// Protects: passed, isolated and doubled pawns.
    /// Fails if: a pawn's direction is reversed for Black, or an adjacent-file enemy pawn does not stop a passer.
    func testPawnStructure() throws {
        let labels = try labels("4k3/8/8/1p6/8/P7/P5P1/4K3 w - - 0 1")
        let white = labels.moverSide
        XCTAssertNotEqual(white.passedPawns & BoardConceptLabels.bit(sq("g2")), 0)
        XCTAssertEqual(white.passedPawns & BoardConceptLabels.bit(sq("a3")), 0, "b5 guards a3's path")
        XCTAssertNotEqual(white.isolatedPawns & BoardConceptLabels.bit(sq("g2")), 0)
        XCTAssertNotEqual(white.doubledPawns & BoardConceptLabels.bit(sq("a2")), 0)
        XCTAssertEqual(white.doubledPawns & BoardConceptLabels.bit(sq("g2")), 0)
        XCTAssertEqual(labels.opponentSide.passedPawns & BoardConceptLabels.bit(sq("b5")), 0, "a3 and a2 stand ahead of b5 on the a-file")
        XCTAssertEqual(labels.openFiles, [2, 3, 4, 5, 7])
    }

    /// Protects: encoder-frame labels line up with the encoder's tensor for either side to move (tensor row 7 = the mover's back rank).
    /// Fails if: `encoderSquare` and `writeBasicBlock` flip differently, or the flip mirrors files.
    func testEncoderFrameMatchesTheEncodersPiecePlanes() throws {
        for fen in ["n6k/8/8/8/8/8/8/N3K2b w - - 0 1", "n6k/8/8/8/8/8/8/N3K2b b - - 0 1"] {
            let state = try FENParser.parse(fen)
            let labels = try BoardConceptLabels(state)
            let planes = BoardEncoder.encode(state, encoding: .basic25)
            for (square, piece) in [("a1", Piece(type: .knight, color: .white)), ("e1", Piece(type: .king, color: .white)),
                                    ("a8", Piece(type: .knight, color: .black)), ("h8", Piece(type: .king, color: .black)),
                                    ("h1", Piece(type: .bishop, color: .black))] {
                let encoded = labels.encoderFrame(BoardConceptLabels.bit(sq(square)))
                let index = encoded.trailingZeroBitCount
                let plane = (piece.color == state.currentPlayer ? 0 : 6) + piece.type.rawValue
                XCTAssertEqual(planes[plane * 64 + index], 1, "\(fen): \(square)")
                let absolute = BoardEncoder.absoluteSquare(encoderRow: index / 8, encoderCol: index % 8, perspective: state.currentPlayer)
                XCTAssertEqual(absolute.row * 8 + absolute.col, sq(square))
            }
            // The mover's own back rank is tensor row 7.
            let moverKing = state.currentPlayer == .white ? "e1" : "h8"
            let encodedKing = labels.encoderFrame(BoardConceptLabels.bit(sq(moverKing))).trailingZeroBitCount
            XCTAssertEqual(encodedKing / 8, 7, "\(fen): the mover's king is on its back rank")
        }
    }

    /// Protects: legal moves and checkers agree with an independent engine (Stockfish `go perft 1` and `d`) on
    /// 10,000 held-out game positions.
    /// Fails if: move generation or the checkers rule is wrong in any position class those games reach.
    func testLegalMovesAndCheckersMatchStockfishOnHeldOutPositions() throws {
        let engineURL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("bin/stockfish")
        guard FileManager.default.isExecutableFile(atPath: engineURL.path) else {
            throw XCTSkip("no Stockfish at \(engineURL.path)")
        }
        let corpus = CorpusPaths.corporaDir.appendingPathComponent("20261108-100629-lahw9i")
        guard FileManager.default.fileExists(atPath: corpus.appendingPathComponent("corpus.json").path) else {
            throw XCTSkip("the held-out corpus is not on this Mac")
        }
        let sample = try EngramAnalysisPositions.corpus(directory: corpus, requested: 10_000, sampleSeed: 0xB0A2_D1AB)
        XCTAssertEqual(sample.count, 10_000)
        let engine = try StockfishPipe(url: engineURL)
        defer { engine.close() }
        var checked = 0
        for position in sample.positions {
            let fen = FENParser.fen(from: position.state)
            let labels = try BoardConceptLabels(position.state)
            let reply = try engine.perftAndBoard(fen: fen)
            XCTAssertEqual(Set(labels.legalMoves.map(\.uci)), reply.moves, fen)
            let checkers = Set(BoardConceptLabels.squares(in: labels.checkers).map { BoardEncoder.squareName($0) })
            XCTAssertEqual(checkers, reply.checkers, fen)
            checked += 1
        }
        XCTAssertEqual(checked, 10_000)
    }
}

/// A Stockfish process driven line by line over pipes (test-side only).
private final class StockfishPipe {
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var buffer = Data()

    init(url: URL) throws {
        process.executableURL = url
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        send("uci")
        _ = try lines(until: { $0 == "uciok" })
    }

    func close() {
        send("quit")
        process.waitUntilExit()
    }

    private func send(_ line: String) { input.fileHandleForWriting.write(Data((line + "\n").utf8)) }

    private func lines(until done: (String) -> Bool) throws -> [String] {
        var out: [String] = []
        while true {
            while let newline = buffer.firstIndex(of: 10) {
                let line = String(decoding: buffer[buffer.startIndex..<newline], as: UTF8.self)
                buffer.removeSubrange(buffer.startIndex...newline)
                out.append(line)
                if done(line) { return out }
            }
            let chunk = output.fileHandleForReading.availableData
            guard !chunk.isEmpty else { throw CocoaError(.fileReadUnknown) }
            buffer.append(chunk)
        }
    }

    /// The legal moves (`go perft 1`) and the checkers (`d`) of `fen`.
    func perftAndBoard(fen: String) throws -> (moves: Set<String>, checkers: Set<String>) {
        send("position fen \(fen)")
        send("go perft 1")
        let perft = try lines(until: { $0.hasPrefix("Nodes searched") })
        let moves = Set(perft.compactMap { line -> String? in
            let parts = line.split(separator: ":")
            guard parts.count == 2, line.hasSuffix(": 1"), !line.hasPrefix("Nodes") else { return nil }
            return String(parts[0])
        })
        send("d")
        let board = try lines(until: { $0.hasPrefix("Checkers:") })
        let checkers = board.last.map { Set($0.dropFirst("Checkers:".count).split(separator: " ").map(String.init)) } ?? []
        return (moves, checkers)
    }
}
