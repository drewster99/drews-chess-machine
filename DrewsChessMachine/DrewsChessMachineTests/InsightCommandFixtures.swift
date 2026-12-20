import Foundation
import XCTest
@testable import DrewsChessMachine

/// Files the app's own writers produce, for the end-to-end tests of the
/// insight commands (`--eval-corpus --eval-reliability`, `--concept-probes`,
/// `--negadv-audit`): sealed game corpora (`GameCorpus`), model files and
/// trainer-state files (`SafetensorsModelIO`). Every reader check the
/// commands run on real files applies to them.
enum InsightCommandFixtures {
    /// A new temporary folder, removed when `testCase` ends.
    static func temporaryFolder(_ label: String, testCase: XCTestCase) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("\(label)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        testCase.addTeardownBlock { try FileManager.default.removeItem(at: root) }
        return root
    }

    /// `count` games of seeded random legal moves from the standard start;
    /// game `i` aims for `lengths(i)` plies and stops early only at a
    /// position with no legal move. Results cycle White win, draw, Black win,
    /// so every result occurs from either side.
    static func randomGames(count: Int, seed: UInt64, lengths: (Int) -> Int) -> [GameRecord] {
        var lcg = seed
        let outcomes: [(GameOutcome, GameTerminationReason)] = [(.whiteWin, .resignation), (.draw, .maxPlies),
                                                                (.blackWin, .resignation)]
        return (0..<count).map { index in
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < lengths(index) {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                let move = legal[Int((lcg >> 33) % UInt64(legal.count))]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            let (outcome, reason) = outcomes[index % outcomes.count]
            return GameRecord(moves: moves, outcome: outcome, terminationReason: reason)
        }
    }

    /// A sealed corpus of `games` under `root`, written by the app's corpus
    /// writer; returns its folder.
    static func writeCorpus(_ games: [GameRecord], in root: URL) throws -> URL {
        let corpus = try GameCorpus.create(name: "insight-fixture", comment: "InsightCommandFixtures",
                                           shardSoftLimitBytes: 4096, parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        for game in games { try corpus.append(game) }
        try corpus.seal()
        return corpus.directory
    }

    /// `weights` (no velocity) as a model file `name` under `root`.
    static func writeModelFile(_ arch: NetworkArchitecture, weights: [[Float]], modelID: String, name: String,
                               in root: URL) throws -> URL {
        let data = try SafetensorsModelIO.encode(
            modelID: modelID, createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "insight fixture"),
            weights: weights, architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = root.appendingPathComponent(name)
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }

    /// The full parameter snapshot a corpus-replay trainer file records,
    /// adopting `schedule`, with `overrides`; `removing` drops keys, as a
    /// record written before those parameters existed lacks them.
    static func recordedParameters(adopting schedule: TrainerScheduleState, overriding overrides: [String: ParameterValue],
                                   removing removed: Set<String> = []) throws -> LineageRecord.Parameters {
        let values = try TrainingParametersSnapshot.declaredDefaults(overriding: overrides)
            .adoptingSchedule(schedule).lineageValues()
        return try LineageRecord.Parameters(values: values.filter { !removed.contains($0.key) })
    }

    /// A trainer-state file (weights followed by velocity, `trainerWeights`)
    /// at trainer step `schedule.completedTrainSteps`, as the corpus-replay
    /// runner writes one, with a lineage record carrying `parameters` (nil:
    /// a record without a parameter snapshot).
    static func writeTrainerFile(_ arch: NetworkArchitecture, trainerWeights: [[Float]], schedule: TrainerScheduleState,
                                 dropoutPhiloxState: DropoutPhiloxState?, parameters: LineageRecord.Parameters?,
                                 name: String, in root: URL) throws -> URL {
        let start = Date(timeIntervalSince1970: 1_790_000_000)
        let step = schedule.completedTrainSteps
        let tracker = try LineageTracker(
            start: .fresh(initialization: .forTests, naming: .unnamedWithoutPreset), pathKind: .replay,
            argv: ["DrewsChessMachine", "--replay-corpus", "fixture"], startedAt: start, segmentStartTrainerStep: step)
        try tracker.noteSegmentStartForTests(trainerStep: step, policyTailPrecision: arch.policyTailPrecision)
        let lineage = try tracker.record(
            at: start.addingTimeInterval(60), trainerCompletedSteps: step, segmentLocalStep: 0, segmentGames: 0,
            segmentPositions: 0, corpus: nil, parameters: parameters,
            rng: .withoutRunStreams(dropoutPhiloxState: dropoutPhiloxState), inputs: tracker.testInputs)
        let data = try SafetensorsModelIO.encode(
            modelID: "20261219-1-TRNR", createdAtUnix: 1_790_000_060,
            metadata: .trainerFile(creator: ModelCheckpointMetadata.corpusReplayCreator, trainingStep: step,
                                   parentModelID: "", notes: "insight trainer fixture", schedule: schedule),
            weights: trainerWeights, architecture: arch, includesVelocity: true, lineage: lineage)
        let url = root.appendingPathComponent(name)
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }

    /// Finite, distinct trainer tensors for `arch` without a GPU: every
    /// weight of the plan, then a velocity per trainable. Only for files
    /// whose refusal comes before any network is built.
    static func plannedTrainerWeights(_ arch: NetworkArchitecture) -> [[Float]] {
        let base = arch.weightTensorPlan().enumerated().map { index, spec in
            (0..<spec.elementCount).map { Float(index) * 0.01 + Float($0 % 7) * 0.001 + 0.5 }
        }
        let velocity = arch.trainableTensorPlan().enumerated().map { index, spec in
            (0..<spec.elementCount).map { -Float(index) * 0.002 - Float($0 % 5) * 0.0001 }
        }
        return base + velocity
    }
}
