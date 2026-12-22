import XCTest
@testable import DrewsChessMachine

/// Protects: a match's score is A's, whichever color A had, and its error is
/// taken over opening pairs.
/// Fails if: a win is credited by color, the error treats the two games of a
/// pair as independent, or a missing or repeated game goes unnoticed.
final class PairedMatchResultTests: XCTestCase {

    private func record(_ index: Int, _ result: GameResult, aIsWhite: Bool? = nil) -> TournamentGameRecord {
        TournamentGameRecord(gameIndex: index, aIsWhite: aIsWhite ?? index.isMultiple(of: 2), result: result,
                             moveHistory: [], candidateValueSamples: [])
    }

    private let whiteWins = GameResult.checkmate(winner: .white)
    private let blackWins = GameResult.checkmate(winner: .black)

    func testWinsAreCreditedToAWithEitherColor() throws {
        let result = try PairedMatchResult(
            records: [record(0, whiteWins), record(1, blackWins), record(2, blackWins), record(3, whiteWins)], openings: 2)
        XCTAssertEqual(result.pairScores, [1, 0], "A wins both games of the first opening and loses both of the second")
        XCTAssertEqual(result.score, 0.5)
    }

    func testOpeningsThatAlwaysFavorWhiteLeaveNoError() throws {
        let result = try PairedMatchResult(records: (0..<8).map { record($0, whiteWins) }, openings: 4)
        XCTAssertEqual(result.score, 0.5)
        XCTAssertEqual(result.standardError, 0, "each pair splits one win each: nothing about A varies")
        XCTAssertEqual(try XCTUnwrap(result.elo), 0, accuracy: 1e-9)
    }

    func testErrorIsTheSpreadOfPairScores() throws {
        // Pair scores 1, 0.5, 0.75: mean 0.75, sample variance 0.0625.
        let result = try PairedMatchResult(
            records: [record(0, whiteWins), record(1, blackWins), record(2, whiteWins), record(3, whiteWins),
                      record(4, whiteWins), record(5, .drawByThreefoldRepetition)], openings: 3)
        XCTAssertEqual(result.score, 0.75, accuracy: 1e-12)
        XCTAssertEqual(result.standardError, (0.0625 / 3).squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(result.elo), 190.848_501_9, accuracy: 1e-6)
    }

    func testEveryKindOfDrawCountsHalf() throws {
        let draws: [GameResult] = [.stalemate, .drawByFiftyMoveRule, .drawByInsufficientMaterial, .drawByThreefoldRepetition]
        let result = try PairedMatchResult(records: draws.enumerated().map { record($0.offset, $0.element) }, openings: 2)
        XCTAssertEqual(result.pairScores, [0.5, 0.5])
    }

    func testRecordsInFinishingOrderArePairedByGameNumber() throws {
        let result = try PairedMatchResult(
            records: [record(3, blackWins), record(0, blackWins), record(2, whiteWins), record(1, whiteWins)], openings: 2)
        XCTAssertEqual(result.pairScores, [0, 1])
    }

    func testCleanSweepHasNoFiniteElo() throws {
        let result = try PairedMatchResult(
            records: [record(0, whiteWins), record(1, blackWins), record(2, whiteWins), record(3, blackWins)], openings: 2)
        XCTAssertEqual(result.score, 1)
        XCTAssertNil(result.elo)
        XCTAssertNil(result.eloHigh)
    }

    func testMissingGameIsAnError() {
        XCTAssertThrowsError(try PairedMatchResult(
            records: [record(0, whiteWins), record(1, whiteWins), record(2, whiteWins)], openings: 2)) {
            XCTAssertEqual($0 as? PairedMatchResult.ResultError, .incompletePair(opening: 1))
        }
    }

    func testOpeningPlayedTwiceWithOneColorIsAnError() {
        XCTAssertThrowsError(try PairedMatchResult(
            records: [record(0, whiteWins), record(1, whiteWins, aIsWhite: true), record(2, whiteWins), record(3, whiteWins)],
            openings: 2)) {
            XCTAssertEqual($0 as? PairedMatchResult.ResultError, .incompletePair(opening: 0))
        }
    }

    func testGameBeyondTheOpeningsIsAnError() {
        XCTAssertThrowsError(try PairedMatchResult(records: (0..<6).map { record($0, whiteWins) }, openings: 2)) {
            XCTAssertEqual($0 as? PairedMatchResult.ResultError, .incompletePair(opening: 2))
        }
    }
}
