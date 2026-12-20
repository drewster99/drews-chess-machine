import Foundation
import XCTest
@testable import DrewsChessMachine

/// `--negadv-audit` end to end (`NETWORK_INSIGHT_PLAN.md` B6; phase 7 notes,
/// "Left for the owner") through `NegativeAdvantageAuditCLI.run`, the one
/// path the command runs, on files the app writes in the test: trainer-state
/// files as the corpus-replay runner writes them (`SafetensorsModelIO`, a
/// lineage record carrying the run's parameter snapshot) and a corpus the
/// app's writer sealed.
///
/// The refusals are reached before any network is built (no GPU); the full
/// audit builds the snapshot's trainer (GPU, skipped without Metal).
final class NegativeAdvantageAuditCommandTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// The recorded batch: the smallest `training_batch_size` allows.
    private static let batchSize = 32
    private static let batches = 2
    private static let bufferPositions = 2_000
    private static let seed: UInt64 = 9

    /// What the audit reads from a run that it can reproduce: the
    /// unlikelihood branch, fixed-total smoothing, no dropout, a draw
    /// penalty (so the batch's draws are rewritten), and a batch the test
    /// corpus fills.
    private static let auditableOverrides: [String: ParameterValue] = [
        TrainingBatchSize.id: .int(batchSize),
        NegativeAdvantagePolicyLossParameter.id: .int(NegativeAdvantagePolicyLoss.unlikelihood.rawValue),
        PolicyLabelSmoothingModeParameter.id: .int(PolicyLabelSmoothingMode.fixedTotal.rawValue),
        DropoutRate.id: .double(0),
        DrawPenalty.id: .double(0.1),
    ]

    /// A step-0 schedule for the files built without a trainer.
    private static let plannedSchedule = TrainerScheduleState(completedTrainSteps: 0, lrWarmupSteps: 0,
                                                             lrMomentumCycle: .disabled)

    // MARK: - The audit

    /// Protects: the audit of a trainer-state file writes `report.json` and
    /// `pushed_down.jsonl` naming the snapshot it read (file hash, trainer
    /// step, unchanged after), every drawn sample counted once
    /// (batches × the recorded batch size), one detail row per batch whose
    /// pushed-down counts add up to the JSON lines written and to the "all"
    /// group, and a gradient share equal to its own norm sums; without
    /// `--negadv-later` and `--stockfish` it reports no later checkpoint and
    /// no engine. The snapshot file is unchanged on disk. Fails if a batch
    /// were dropped or audited twice, a pushed-down row lost between the
    /// rows and the groups, the share computed from other sums, or the
    /// snapshot touched.
    func testTheAuditReportsEveryBatchOfTheSnapshot() async throws {
        try Fixtures.requireMetal()
        let root = try InsightCommandFixtures.temporaryFolder("NegativeAdvantageAuditCommandTests", testCase: self)
        let arch = Fixtures.architecture
        let snapshot = try await runOffTheCooperativePool { () -> TrainerResumeSnapshot in
            let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), arch: arch, initialization: .seeded(initSeed: 3))
            return try runBlocking { try await trainer.exportResumeSnapshot() }
        }
        let modelURL = try InsightCommandFixtures.writeTrainerFile(
            arch, trainerWeights: snapshot.trainerWeights, schedule: snapshot.schedule,
            dropoutPhiloxState: snapshot.dropoutRNG.philoxState,
            parameters: try InsightCommandFixtures.recordedParameters(adopting: snapshot.schedule,
                                                                      overriding: Self.auditableOverrides),
            name: "snapshot.safetensors", in: root)
        let corpusDirectory = try writeCorpus(in: root)
        let fileSHA256 = try AblationRunFolder.fileSHA256(at: modelURL)
        let outURL = root.appendingPathComponent("audit")

        try await runOffTheCooperativePool {
            let options = try Self.options(modelURL: modelURL, corpusDirectory: corpusDirectory, outURL: outURL)
            try NegativeAdvantageAuditCLI.run(options, corpusDirectory: corpusDirectory)
        }

        let report = try XCTUnwrap(JSONSerialization.jsonObject(
            with: try Data(contentsOf: outURL.appendingPathComponent("report.json"))) as? [String: Any])
        XCTAssertEqual(report["kind"] as? String, "negative_advantage_audit")
        XCTAssertEqual(report["schema"] as? Int, NegativeAdvantageAuditCLI.schema)
        let snapshotRow = try XCTUnwrap(report["snapshot"] as? [String: Any])
        XCTAssertEqual(snapshotRow["file_sha256"] as? String, fileSHA256)
        XCTAssertEqual(snapshotRow["trainer_step"] as? Int, snapshot.schedule.completedTrainSteps)
        XCTAssertEqual(snapshotRow["unchanged_after"] as? Bool, true)
        XCTAssertEqual(try AblationRunFolder.fileSHA256(at: modelURL), fileSHA256, "the snapshot file is unchanged")
        XCTAssertEqual(report["samples"] as? Int, Self.batches * Self.batchSize)

        let details = try XCTUnwrap(report["batches_detail"] as? [[String: Any]])
        XCTAssertEqual(details.compactMap { $0["batch"] as? Int }, Array(0..<Self.batches))
        XCTAssertEqual(details.compactMap { $0["positions"] as? Int }, Array(repeating: Self.batchSize, count: Self.batches))
        let pushedCount = details.compactMap { $0["pushed_down"] as? Int }.reduce(0, +)
        XCTAssertGreaterThan(pushedCount, 0, "the fixture batches hold negative-advantage samples")
        let lines = try String(contentsOf: outURL.appendingPathComponent("pushed_down.jsonl"), encoding: .utf8)
            .split(separator: "\n")
        XCTAssertEqual(lines.count, pushedCount)
        let groups = try XCTUnwrap(report["groups"] as? [[String: Any]])
        let all = try XCTUnwrap(groups.first { $0["group"] as? String == "all" })
        XCTAssertEqual(all["pushed_down"] as? Int, pushedCount)

        let share = try XCTUnwrap(report["gradient_share_at_logits"] as? [String: Any])
        let positive = try XCTUnwrap(share["positive_norm_sum"] as? Double)
        let negative = try XCTUnwrap(share["negative_norm_sum"] as? Double)
        XCTAssertEqual(try XCTUnwrap(share["negative"] as? Double), negative / (positive + negative), accuracy: 1e-12)
        XCTAssertEqual(positive, details.compactMap { $0["gradient_norm_positive"] as? Double }.reduce(0, +),
                       accuracy: 1e-9 * max(positive, 1))
        XCTAssertEqual(negative, details.compactMap { $0["gradient_norm_negative"] as? Double }.reduce(0, +),
                       accuracy: 1e-9 * max(negative, 1))
        XCTAssertEqual((report["later_checkpoints"] as? [Any])?.count, 0)
        XCTAssertTrue(report["stockfish"] is NSNull)
    }

    // MARK: - Refusals (no GPU)

    /// Protects: a snapshot whose lineage record lacks a parameter the
    /// audit reads is refused (model unusable, 105) naming the key, and so
    /// is a record with no parameter snapshot at all; nothing is written.
    /// Fails if a missing key fell back to today's default (the negative
    /// branch's default is the unlikelihood, so an old complement-CE run
    /// would be audited as an unlikelihood run).
    func testARecordLackingAnAuditParameterIsRefused() throws {
        let root = try InsightCommandFixtures.temporaryFolder("NegativeAdvantageAuditCommandTests", testCase: self)
        let arch = Fixtures.architecture
        let corpusDirectory = try writeCorpus(in: root)
        let lacking = try InsightCommandFixtures.writeTrainerFile(
            arch, trainerWeights: InsightCommandFixtures.plannedTrainerWeights(arch), schedule: Self.plannedSchedule,
            dropoutPhiloxState: nil,
            parameters: try InsightCommandFixtures.recordedParameters(adopting: Self.plannedSchedule,
                                                                      overriding: Self.auditableOverrides,
                                                                      removing: [NegativeAdvantagePolicyLossParameter.id]),
            name: "lacking.safetensors", in: root)
        let failure = try refusal(modelURL: lacking, corpusDirectory: corpusDirectory, root: root)
        XCTAssertEqual(failure.code, .inputUnusable)
        XCTAssertTrue(failure.message.contains(NegativeAdvantagePolicyLossParameter.id), failure.message)

        let unrecorded = try InsightCommandFixtures.writeTrainerFile(
            arch, trainerWeights: InsightCommandFixtures.plannedTrainerWeights(arch), schedule: Self.plannedSchedule,
            dropoutPhiloxState: nil, parameters: nil, name: "unrecorded.safetensors", in: root)
        XCTAssertEqual(try refusal(modelURL: unrecorded, corpusDirectory: corpusDirectory, root: root).code, .inputUnusable)
    }

    /// Protects: a run trained with dropout is refused (105): the audit's
    /// forward pass has none, so its logits would not be the step's. Fails
    /// if the dropout rate were ignored.
    func testARunWithDropoutIsRefused() throws {
        let root = try InsightCommandFixtures.temporaryFolder("NegativeAdvantageAuditCommandTests", testCase: self)
        let arch = Fixtures.architecture
        var overrides = Self.auditableOverrides
        overrides[DropoutRate.id] = .double(0.1)
        let modelURL = try InsightCommandFixtures.writeTrainerFile(
            arch, trainerWeights: InsightCommandFixtures.plannedTrainerWeights(arch), schedule: Self.plannedSchedule,
            dropoutPhiloxState: nil,
            parameters: try InsightCommandFixtures.recordedParameters(adopting: Self.plannedSchedule, overriding: overrides),
            name: "dropout.safetensors", in: root)
        let failure = try refusal(modelURL: modelURL, corpusDirectory: try writeCorpus(in: root), root: root)
        XCTAssertEqual(failure.code, .inputUnusable)
        XCTAssertTrue(failure.message.contains("dropout"), failure.message)
    }

    /// Protects: an Engram model is refused (105): the audit computes no
    /// Engram indices, so its forward pass would not be the model's. Fails
    /// if an Engram snapshot reached the audit.
    func testAnEngramModelIsRefused() throws {
        let root = try InsightCommandFixtures.temporaryFolder("NegativeAdvantageAuditCommandTests", testCase: self)
        var arch = Fixtures.architecture
        arch.engram = EngramConfiguration(branches: [
            AblationSitesTests.engramBranch(name: "engram0", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        let modelURL = try InsightCommandFixtures.writeTrainerFile(
            arch, trainerWeights: InsightCommandFixtures.plannedTrainerWeights(arch), schedule: Self.plannedSchedule,
            dropoutPhiloxState: nil,
            parameters: try InsightCommandFixtures.recordedParameters(adopting: Self.plannedSchedule,
                                                                      overriding: Self.auditableOverrides),
            name: "engram.safetensors", in: root)
        let failure = try refusal(modelURL: modelURL, corpusDirectory: try writeCorpus(in: root), root: root)
        XCTAssertEqual(failure.code, .inputUnusable)
        XCTAssertTrue(failure.message.contains("Engram"), failure.message)
    }

    // MARK: - Fixtures

    /// 60 games of 20 to 40 plies: about 1,800 positions, under
    /// `bufferPositions`, so the buffer holds every game.
    private func writeCorpus(in root: URL) throws -> URL {
        let games = InsightCommandFixtures.randomGames(count: 60, seed: 0x5EED_0000_0000_00D9) { 20 + $0 % 21 }
        return try InsightCommandFixtures.writeCorpus(games, in: root.appendingPathComponent("corpus-\(UUID().uuidString)"))
    }

    /// The command line's options for an audit of `modelURL`.
    private static func options(modelURL: URL, corpusDirectory: URL, outURL: URL) throws -> NegativeAdvantageAuditCLI.Options {
        try NegativeAdvantageAuditCLI.Options.parse([
            NegativeAdvantageAuditCLI.flag, modelURL.path, NegativeAdvantageAuditCLI.corpusFlag, corpusDirectory.path,
            NegativeAdvantageAuditCLI.seedFlag, String(Self.seed), NegativeAdvantageAuditCLI.outFlag, outURL.path,
            NegativeAdvantageAuditCLI.batchesFlag, String(Self.batches),
            NegativeAdvantageAuditCLI.bufferPositionsFlag, String(Self.bufferPositions),
        ])
    }

    /// The audit's refusal of `modelURL`, checking it wrote nothing. A run
    /// that does not refuse throws `NotRefused`, failing the test.
    private func refusal(modelURL: URL, corpusDirectory: URL, root: URL) throws -> NegativeAdvantageAuditCLI.Failure {
        let outURL = root.appendingPathComponent("audit-\(UUID().uuidString)")
        let options = try Self.options(modelURL: modelURL, corpusDirectory: corpusDirectory, outURL: outURL)
        do {
            try NegativeAdvantageAuditCLI.run(options, corpusDirectory: corpusDirectory)
        } catch let failure as NegativeAdvantageAuditCLI.Failure {
            XCTAssertNil(try FileSafety.existingItem(at: outURL), "a refused audit writes nothing")
            return failure
        }
        throw NotRefused(model: modelURL.lastPathComponent)
    }

    /// An audit the test expected to be refused ran to completion.
    private struct NotRefused: Error, LocalizedError {
        let model: String
        var errorDescription: String? { "the audit of \(model) was not refused" }
    }
}
