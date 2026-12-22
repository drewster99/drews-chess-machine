import XCTest
@testable import DrewsChessMachine

/// Protects: a match's openings are the first plies of the corpus's first
/// games that reach different positions, the same on every call.
/// Fails if: an opening is taken from a set-up position or a game that ended
/// inside it, two openings reach one position, or the order changes.
final class MatchOpeningsTests: XCTestCase {

    /// The moves written in UCI, played from the starting position.
    private func game(_ line: String, startFEN: String? = nil) throws -> GameRecord {
        let engine = ChessGameEngine()
        for text in line.split(separator: " ") {
            let move = try XCTUnwrap(ChessMove.parseUCI(String(text), legal: engine.currentLegalMoves), "\(text) in \(line)")
            try engine.applyMoveAndAdvance(move)
        }
        return GameRecord(startFEN: startFEN, moves: engine.moveHistory, outcome: .draw)
    }

    private func openings(_ games: [GameRecord], plies: Int, wanted: Int) throws -> MatchOpenings {
        var collector = MatchOpenings.Collector(plies: plies, wanted: wanted)
        for game in games { try collector.offer(game) }
        return try collector.openings()
    }

    private func text(_ openings: MatchOpenings) -> [String] {
        openings.lines.map { $0.map(\.uci).joined(separator: " ") }
    }

    func testTakesTheFirstPliesOfTheFirstGamesInOrder() throws {
        let taken = try openings([game("e2e4 e7e5 g1f3"), game("d2d4 d7d5 c2c4"), game("c2c4 e7e5 b1c3")], plies: 2, wanted: 2)
        XCTAssertEqual(text(taken), ["e2e4 e7e5", "d2d4 d7d5"])
    }

    func testRepeatedOpeningIsTakenOnce() throws {
        let taken = try openings([game("e2e4 e7e5 g1f3"), game("e2e4 e7e5 f1c4"), game("d2d4 d7d5 c2c4")], plies: 2, wanted: 2)
        XCTAssertEqual(text(taken), ["e2e4 e7e5", "d2d4 d7d5"])
    }

    func testTranspositionIsTakenOnce() throws {
        let taken = try openings(
            [game("g1f3 g8f6 b1c3 b8c6"), game("b1c3 b8c6 g1f3 g8f6 e2e4"), game("g1f3 g8f6 b1c3 b8c6 e2e4"), game("e2e3 e7e6 d2d3 d7d6 a2a3")],
            plies: 4, wanted: 2)
        XCTAssertEqual(text(taken), ["b1c3 b8c6 g1f3 g8f6", "e2e3 e7e6 d2d3 d7d6"],
                       "the first game ends with its opening, the third reaches the second's position")
    }

    func testTranspositionIsTakenOnceWhenOnlyAnUnusableEnPassantSquareDiffers() throws {
        let taken = try openings(
            [game("e2e4 e7e6 d2d4 d7d6 a2a3"), game("d2d4 e7e6 e2e4 d7d6 a2a3"), game("d2d4 d7d6 e2e4 e7e6 h2h3"), game("c2c4 e7e5 b1c3 g8f6 a2a3")],
            plies: 3, wanted: 3)
        XCTAssertEqual(text(taken), ["e2e4 e7e6 d2d4", "d2d4 d7d6 e2e4", "c2c4 e7e5 b1c3"],
                       "the first two reach one position, whichever pawn stepped last")
    }

    func testPositionsThatDifferByAUsableEnPassantSquareAreBothTaken() throws {
        // White to move with pawns on e5 and d5: capturing en passant is
        // legal only when d7d5 was the last move.
        let taken = try openings(
            [game("e2e4 a7a6 e4e5 d7d5 a2a3"), game("e2e4 d7d5 e4e5 a7a6 a2a3")], plies: 4, wanted: 2)
        XCTAssertEqual(taken.lines.count, 2)
    }

    func testGameDrawnByRepetitionInsideTheOpeningIsSkipped() throws {
        let shuffle = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
        let repeated = GameRecord(moves: try game(shuffle).moves + game("e2e4 e7e5").moves, outcome: .draw)
        let taken = try openings([repeated, game("d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 h7h6")], plies: 9, wanted: 1)
        XCTAssertEqual(text(taken), ["d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3"])
    }

    func testGameEndingAtTheOpeningsLengthIsSkippedAndOnePlyLongerIsTaken() throws {
        let taken = try openings([game("e2e4 e7e5"), game("d2d4 d7d5 c2c4")], plies: 2, wanted: 1)
        XCTAssertEqual(text(taken), ["d2d4 d7d5"])
    }

    func testSetUpPositionIsSkipped() throws {
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        let taken = try openings([game("e2e4 e7e5 g1f3", startFEN: fen), game("d2d4 d7d5 c2c4")], plies: 2, wanted: 1)
        XCTAssertEqual(text(taken), ["d2d4 d7d5"])
    }

    func testTooFewDifferentOpeningsIsAnError() throws {
        XCTAssertThrowsError(try openings([game("e2e4 e7e5 g1f3"), game("e2e4 e7e5 f1c4")], plies: 2, wanted: 2)) {
            XCTAssertEqual($0 as? MatchOpenings.SelectionError, .tooFew(found: 1, wanted: 2, plies: 2))
        }
    }

    func testFingerprintNamesTheOpeningsAndTheirOrder() throws {
        let first = try game("e2e4 e7e5 g1f3"), second = try game("d2d4 d7d5 c2c4")
        let forward = try openings([first, second], plies: 2, wanted: 2)
        XCTAssertEqual(forward.fingerprint, try openings([first, second], plies: 2, wanted: 2).fingerprint)
        XCTAssertNotEqual(forward.fingerprint, try openings([second, first], plies: 2, wanted: 2).fingerprint)
    }
}
