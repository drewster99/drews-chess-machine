import XCTest
import os
@testable import DrewsChessMachine

/// Protects: what `--play-match` accepts, and that a match's games start from
/// its openings with the colors swapped between the two games of each.
/// Fails if: an odd game count or an unknown flag passes, or a recycled slot
/// starts its next game without its opening or with the wrong one.
final class PlayMatchCLITests: XCTestCase {

    private let required = ["--play-match", "/tmp/a.safetensors", "--match-against", "/tmp/b.safetensors",
                            "--match-openings-corpus", "corpus", "--match-out", "/tmp/out.json"]

    func testDefaults() throws {
        let options = try PlayMatchCLI.Options.parse(required)
        XCTAssertEqual(options.modelA.path, "/tmp/a.safetensors")
        XCTAssertEqual(options.modelB.path, "/tmp/b.safetensors")
        XCTAssertEqual(options.corpus, "corpus")
        XCTAssertEqual(options.out.path, "/tmp/out.json")
        XCTAssertEqual([options.games, options.openings, options.openingPlies, options.concurrency], [1000, 500, 8, 200])
    }

    func testBadArgumentsAreRefused() {
        let cases: [(name: String, arguments: [String])] = [
            ("odd game count", required + ["--match-games", "1001"]),
            ("a single pair", required + ["--match-games", "2"]),
            ("zero games", required + ["--match-games", "0"]),
            ("zero opening plies", required + ["--match-opening-plies", "0"]),
            ("unknown flag", required + ["--match-temperature", "1"]),
            ("no output", Array(required.dropLast(2))),
            ("no opponent", Array(required.prefix(2)) + Array(required.suffix(4))),
        ]
        for (name, arguments) in cases {
            XCTAssertThrowsError(try PlayMatchCLI.Options.parse(arguments), name) {
                XCTAssertTrue($0 is InsightCLIArguments.UsageError, name)
            }
        }
    }

    func testEachOpeningIsPlayedOnceWithEachColorAlsoOnRecycledSlots() async throws {
        let a = try ChessMPSNetwork(.randomWeights(initSeed: 1)), b = try ChessMPSNetwork(.randomWeights(initSeed: 2))
        let openings = try [["e2e4", "c7c5", "g1f3"], ["d2d4", "g8f6", "c2c4"]].map { line in
            let engine = ChessGameEngine()
            for text in line {
                try engine.applyMoveAndAdvance(XCTUnwrap(ChessMove.parseUCI(text, legal: engine.currentLegalMoves)))
            }
            return engine.moveHistory
        }
        for concurrency in [1, 4] {
            let records = OSAllocatedUnfairLock(initialState: [TournamentGameRecord]())
            _ = try await TickTournamentDriver().run(
                randomStreams: DCMRandomStreams(masterSeed: 1), arenaIndex: 0, candidateNetwork: a, championNetwork: b,
                arenaSchedule: .arena, openings: openings, games: 4, concurrency: concurrency,
                onGameRecorded: { record in records.withLock { $0.append(record) } })
            let games = records.withLock { $0 }.sorted { $0.gameIndex < $1.gameIndex }
            XCTAssertEqual(games.map(\.gameIndex), [0, 1, 2, 3], "concurrency \(concurrency)")
            XCTAssertEqual(games.map(\.aIsWhite), [true, false, true, false], "concurrency \(concurrency)")
            for game in games {
                XCTAssertEqual(Array(game.moveHistory.prefix(3)), openings[game.gameIndex / 2],
                               "concurrency \(concurrency), game \(game.gameIndex)")
                XCTAssertGreaterThan(game.moveHistory.count, 3, "the networks play on from the opening")
                // A's values are recorded on the plies A's network moved, so
                // they show which network really had which color.
                XCTAssertFalse(game.candidateValueSamples.isEmpty)
                XCTAssertEqual(game.candidateValueSamples.map(\.ply),
                               (3..<game.moveHistory.count).filter { $0.isMultiple(of: 2) == game.aIsWhite },
                               "concurrency \(concurrency), game \(game.gameIndex)")
            }
        }
    }

    /// A network whose policy is not a number loses its meaning, not the
    /// game: without the check the sampler plays the last legal move and the
    /// match counts the result.
    func testNonFinitePolicyStopsTheMatchForEitherSide() async throws {
        let sound = try ChessMPSNetwork(.randomWeights(initSeed: 1)), broken = try ChessMPSNetwork(.randomWeights(initSeed: 2))
        // Every tensor: the head's last layer is linear, while a ReLU after
        // an earlier one turns NaN into 0.
        let weights = try await broken.network.exportWeights().map { [Float](repeating: .nan, count: $0.count) }
        try await broken.network.loadWeights(weights)
        for (a, b, side) in [(broken, sound, "candidate"), (sound, broken, "champion")] {
            do {
                _ = try await TickTournamentDriver().run(
                    randomStreams: DCMRandomStreams(masterSeed: 1), arenaIndex: 0, candidateNetwork: a, championNetwork: b,
                    arenaSchedule: PlayMatchCLI.firstChoice, games: 2, concurrency: 2, stopsOnNonFinitePolicy: true)
                XCTFail("\(side): the match finished")
            } catch let error as TickTournamentDriverError {
                guard case .nonFinitePolicy(let named, _) = error else { return XCTFail("\(side): \(error)") }
                XCTAssertEqual(named, side)
            }
        }
    }
}
