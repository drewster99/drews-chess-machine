import Foundation
import XCTest
@testable import DrewsChessMachine

/// `--eval-corpus … --eval-reliability` end to end on a corpus and a model
/// file the app writes (`NETWORK_INSIGHT_PLAN.md` A7; phase 9 notes, third
/// review item T): the evaluator path the command runs
/// (`EvalCorpusCLI.selectPositions` then `records(ofModel:…)`, the lines
/// `runAndExit` emits, encoded as it encodes them), checked against an
/// independent oracle — the same positions replayed and encoded here, put
/// through a separately built production network in one batch.
///
/// GPU: builds MPSGraph networks (skipped without Metal).
final class EvalCorpusReliabilityFixtureTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// Games in the fixture corpus: more than `AblationSummary.minimumCellPuzzles`,
    /// so the line's statistics are not count-only.
    private static let gameCount = 40

    /// Probabilities from two separately built networks of one architecture
    /// and weights, fp32, at different batch sizes: equal up to the
    /// reduction order's rounding.
    private static let probabilityTolerance = 1e-5

    /// Protects: with `--eval-reliability` every game contributes exactly one
    /// position, at the ply `reliabilityPlies` drew for it, and the line's
    /// reliability object (positions, per-class bins and their calibration
    /// error, Brier and log score) is computed from the network's W/D/L
    /// probabilities on exactly those positions against each game's result
    /// from the side to move; without the flag the same corpus scores every
    /// position and the line has no reliability object. Fails if the
    /// evaluator ignored the selected plies (scored every ply, or another
    /// ply: the per-bucket counts and the scores move), scored a game twice,
    /// took the result from White's side instead of the mover's, binned or
    /// averaged over another population, or reported reliability without
    /// the flag.
    func testReliabilityScoresOnePositionPerGameAtItsDrawnPly() async throws {
        try Fixtures.requireMetal()
        let arch = Fixtures.architecture
        let (weights, _) = try await Fixtures.seededWeights(arch)
        let root = try InsightCommandFixtures.temporaryFolder("EvalCorpusReliabilityFixtureTests", testCase: self)
        let modelURL = try InsightCommandFixtures.writeModelFile(arch, weights: weights, modelID: "20261219-1-RELY",
                                                                 name: "reliability.safetensors", in: root)
        // 1 to `gameCount` plies: a one-move game has only ply 0 to draw.
        let games = InsightCommandFixtures.randomGames(count: Self.gameCount, seed: 0x5EED_0000_0000_00A7) { 1 + $0 }
        let corpusDirectory = try InsightCommandFixtures.writeCorpus(games, in: root)

        let withReliability = try await evaluatedLine(corpusDirectory: corpusDirectory, modelURL: modelURL, reliability: true)
        let everyPly = try await evaluatedLine(corpusDirectory: corpusDirectory, modelURL: modelURL, reliability: false)

        // The oracle: each game replayed to its drawn ply, encoded with the
        // engine's history, all positions in one production batch.
        let plies = EvalCorpusCLI.reliabilityPlies(moveCounts: games.map(\.moves.count))
        var planes: [Float] = []
        var results: [WDLClass] = []
        var expectedBuckets: [CorpusEvaluationPlyBucket: Int] = [:]
        for (game, ply) in zip(games, plies) {
            let engine = ChessGameEngine(adjudication: .serverAuthoritative)
            for move in game.moves.prefix(ply) { _ = try engine.applyMoveAndAdvance(move) }
            planes += BoardEncoder.encode(engine.state, history: engine.recentStates, encoding: arch.inputEncoding)
            results.append(WDLClass(outcome: game.outcome, sideToMove: engine.state.currentPlayer))
            expectedBuckets[CorpusEvaluationPlyBucket(ply: ply), default: 0] += 1
        }
        XCTAssertEqual(Set(results).count, WDLClass.allCases.count, "the fixture covers every result class")
        let oracle = try await Fixtures.production(arch, weights: weights, boards: (planes, games.count))
        var expected = ValueReliability()
        for (position, result) in results.enumerated() {
            let probabilities = WDLProbabilities(win: Double(oracle.probs[position * 3]),
                                                 draw: Double(oracle.probs[position * 3 + 1]),
                                                 loss: Double(oracle.probs[position * 3 + 2]))
            expected.add(probabilities, result: result,
                         score: CorpusEvaluationMetrics.valueScore(probabilities: probabilities, result: result))
        }

        // One position per game, at the drawn plies.
        XCTAssertEqual(withReliability["games"] as? Int, games.count)
        XCTAssertEqual(withReliability["positions"] as? Int, games.count)
        let skipped = try XCTUnwrap(withReliability["skipped"] as? [String: Any])
        XCTAssertEqual(skipped["games"] as? Int, 0, "every fixture game replays")
        let byPly = try XCTUnwrap(withReliability["by_ply"] as? [String: Any])
        for bucket in CorpusEvaluationPlyBucket.allCases {
            let metrics = try XCTUnwrap(byPly[bucket.jsonKey] as? [String: Any])
            XCTAssertEqual(metrics["positions"] as? Int, expectedBuckets[bucket] ?? 0, bucket.jsonKey)
        }

        // The reliability object over those positions.
        let reliability = try XCTUnwrap(withReliability["reliability"] as? [String: Any])
        XCTAssertEqual(reliability["positions"] as? Int, games.count)
        let brier = try XCTUnwrap(reliability["brier"] as? Double)
        let logScore = try XCTUnwrap(reliability["log_score"] as? Double)
        XCTAssertEqual(brier, try XCTUnwrap(expected.brier), accuracy: Self.probabilityTolerance)
        XCTAssertEqual(logScore, try XCTUnwrap(expected.logScore), accuracy: Self.probabilityTolerance)
        // The log score is the line's value cross-entropy (one definition,
        // one population); only the summation order differs.
        XCTAssertEqual(logScore, try XCTUnwrap(withReliability["value_ce"] as? Double), accuracy: 1e-12)
        let classes = try XCTUnwrap(reliability["classes"] as? [String: Any])
        for (resultClass, name) in [(WDLClass.win, "win"), (.draw, "draw"), (.loss, "loss")] {
            let entry = try XCTUnwrap(classes[name] as? [String: Any], name)
            let bins = try XCTUnwrap(entry["bins"] as? [[String: Any]], name)
            let oracleBins = try XCTUnwrap(expected.bins[resultClass])
            // A forecast lands in another bin only if the two networks'
            // probabilities straddled a bin edge (a 1e-7 window of a 0.1
            // wide bin), so the counts are compared exactly.
            XCTAssertEqual(bins.compactMap { $0["count"] as? Int }, oracleBins.counts, name)
            XCTAssertEqual(bins.compactMap { $0["count"] as? Int }.reduce(0, +), games.count, name)
            XCTAssertEqual(try XCTUnwrap(entry["expected_calibration_error"] as? Double, name),
                           try XCTUnwrap(oracleBins.expectedCalibrationError), accuracy: Self.probabilityTolerance, name)
        }

        // Without the flag: every position of every game, no reliability.
        XCTAssertEqual(everyPly["positions"] as? Int, games.map(\.moves.count).reduce(0, +))
        XCTAssertNil(everyPly["reliability"])
    }

    // MARK: - Fixtures

    /// The command's own line for one model: options parsed from the
    /// command line, positions selected and the model evaluated through the
    /// CLI's functions off the cooperative pool (they block on the GPU, as
    /// `runAndExit` does on the main thread), encoded by the CLI's encoder
    /// and read back as JSON.
    private func evaluatedLine(corpusDirectory: URL, modelURL: URL, reliability: Bool) async throws -> [String: Any] {
        var arguments = [EvalCorpusCLI.corpusFlag, corpusDirectory.path, EvalCorpusCLI.modelFlag, modelURL.path,
                         EvalCorpusCLI.gamesFlag, String(Self.gameCount)]
        if reliability { arguments.append(EvalCorpusCLI.reliabilityFlag) }
        let commandLine = arguments
        let lines = try await runOffTheCooperativePool { () -> [Data] in
            let options = try EvalCorpusCLI.parseOptions(commandLine)
            let corpus = try GameCorpus.openReadOnly(directory: corpusDirectory)
            let positions = try EvalCorpusCLI.selectPositions(of: corpus, options: options)
            return try EvalCorpusCLI.records(ofModel: modelURL, on: positions, corpus: corpus, options: options)
                .map { try ProbeModelCLI.encodeLine($0) }
        }
        XCTAssertEqual(lines.count, 1, "one line: the plain network, no affine arm")
        return try XCTUnwrap(JSONSerialization.jsonObject(with: try XCTUnwrap(lines.first)) as? [String: Any])
    }
}
