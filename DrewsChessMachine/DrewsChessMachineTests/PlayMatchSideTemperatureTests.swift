import XCTest
@testable import DrewsChessMachine

/// Protects: a match can sample its two players at different temperatures.
/// `ActiveGame` samples each move under the schedule of the side to move, and
/// `--play-match --match-tau-a/--match-tau-b` give model A and model B their
/// own schedules.
/// Fails if: the side-to-move lookup is swapped or ignored (one side's
/// schedule used for both), a reset keeps the previous game's schedules, the
/// single-schedule entry points stop applying to both sides, or the flags
/// accept a half-specified or mixed set instead of refusing it.
final class PlayMatchSideTemperatureTests: XCTestCase {

    private static let network: ChessMPSNetwork = {
        do {
            return try ChessMPSNetwork(.randomWeights(initSeed: 1))
        } catch {
            fatalError("PlayMatchSideTemperatureTests: ChessMPSNetwork(.randomWeights) failed: \(error)")
        }
    }()

    private let favored = ChessMove(fromRow: 1, fromCol: 4, toRow: 3, toCol: 4, promotion: nil)
    private let other = ChessMove(fromRow: 1, fromCol: 3, toRow: 3, toCol: 3, promotion: nil)
    private let cold = SamplingSchedule(startTau: 0.0001, decayPerPly: 0, floorTau: 0.0001)
    private let hot = SamplingSchedule(startTau: 1000, decayPerPly: 0, floorTau: 1000)

    /// How many of `draws` samples for `side` pick the move with the higher
    /// logit (one logit apart: always at `cold`, about half at `hot`).
    private func favoredCount(_ game: ActiveGame, side: PieceColor, draws: Int = 400) -> Int {
        var logits = [Float](repeating: 0, count: ChessNetwork.policySize)
        logits[PolicyEncoding.policyIndex(favored, currentPlayer: side)] = 1
        var probs = [Float](repeating: 0, count: MoveSampler.scratchCapacity)
        var eta = [Float](repeating: 0, count: MoveSampler.scratchCapacity)
        var count = 0
        for _ in 0..<draws {
            let move = logits.withUnsafeBufferPointer { logitsBuffer in
                probs.withUnsafeMutableBufferPointer { probsBuffer in
                    eta.withUnsafeMutableBufferPointer { etaBuffer in
                        game.sampleMove(logits: logitsBuffer, legalMoves: [favored, other], currentPlayer: side, ply: 0,
                                        probsScratch: probsBuffer, etaScratch: etaBuffer).move
                    }
                }
            }
            if move == favored { count += 1 }
        }
        return count
    }

    private func makeGame(white: SamplingSchedule, black: SamplingSchedule) -> ActiveGame {
        ActiveGame(workerId: 1, whiteNetwork: Self.network, blackNetwork: Self.network, capPlies: 20,
                   whiteSchedule: white, blackSchedule: black, random: DCMRandom(seed: 7))
    }

    func testEachSideSamplesUnderItsOwnSchedule() {
        let game = makeGame(white: cold, black: hot)
        XCTAssertEqual(favoredCount(game, side: .white), 400, "white is cold: always the higher logit")
        XCTAssertLessThan(favoredCount(game, side: .black), 300, "black is hot: both moves drawn")
    }

    func testResetGivesTheNewGameItsOwnSchedules() {
        let game = makeGame(white: cold, black: hot)
        game.resetForNewGame(maxPliesCap: 20, whiteSchedule: hot, blackSchedule: cold, random: DCMRandom(seed: 8))
        XCTAssertLessThan(favoredCount(game, side: .white), 300, "white is now hot")
        XCTAssertEqual(favoredCount(game, side: .black), 400, "black is now cold")
    }

    func testOneScheduleEntryPointsApplyToBothSides() {
        let game = ActiveGame(workerId: 1, whiteNetwork: Self.network, blackNetwork: Self.network, capPlies: 20,
                              schedule: cold, random: DCMRandom(seed: 9))
        XCTAssertEqual(favoredCount(game, side: .white), 400)
        XCTAssertEqual(favoredCount(game, side: .black), 400)
        game.resetForNewGame(maxPliesCap: 20, schedule: hot, random: DCMRandom(seed: 10))
        XCTAssertLessThan(favoredCount(game, side: .white), 300)
        XCTAssertLessThan(favoredCount(game, side: .black), 300)
    }

    private let required = ["--play-match", "/tmp/a.safetensors", "--match-against", "/tmp/b.safetensors",
                            "--match-openings-corpus", "corpus", "--match-out", "/tmp/out.json"]

    func testTheTwoSideFlagsSetModelAAndModelBApart() throws {
        let options = try PlayMatchCLI.Options.parse(required + ["--match-tau-a", "0.5,0,0.5", "--match-tau-b", "0.0001,0,0.0001"])
        XCTAssertEqual(options.temperature, PlayMatchCLI.Temperature(start: 0.5, decayPerPly: 0, floor: 0.5))
        XCTAssertEqual(options.againstTemperature, PlayMatchCLI.firstChoiceTemperature)
    }

    func testOneScheduleForBothOrNoneStillGivesBothTheSame() throws {
        let both = try PlayMatchCLI.Options.parse(required + ["--match-tau", "0.5,0,0.5"])
        XCTAssertEqual(both.temperature, both.againstTemperature)
        let none = try PlayMatchCLI.Options.parse(required)
        XCTAssertEqual(none.againstTemperature, PlayMatchCLI.firstChoiceTemperature)
    }

    func testHalfSpecifiedOrMixedSideFlagsAreRefused() {
        let schedule = "0.5,0,0.5"
        let cases: [(name: String, extra: [String])] = [
            ("A only", ["--match-tau-a", schedule]),
            ("B only", ["--match-tau-b", schedule]),
            ("both and A", ["--match-tau", schedule, "--match-tau-a", schedule]),
            ("both and B", ["--match-tau", schedule, "--match-tau-b", schedule]),
            ("all three", ["--match-tau", schedule, "--match-tau-a", schedule, "--match-tau-b", schedule]),
            ("bad A value", ["--match-tau-a", "0.1,0,0.2", "--match-tau-b", schedule]),
            ("bad B value", ["--match-tau-a", schedule, "--match-tau-b", "0.5,0,0"]),
        ]
        for (name, extra) in cases {
            XCTAssertThrowsError(try PlayMatchCLI.Options.parse(required + extra), name) {
                XCTAssertTrue($0 is InsightCLIArguments.UsageError, name)
            }
        }
    }
}
