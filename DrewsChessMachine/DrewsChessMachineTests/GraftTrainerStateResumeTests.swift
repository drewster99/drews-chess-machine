//
//  GraftTrainerStateResumeTests.swift
//  DrewsChessMachineTests
//
//  A graft of a trainer-state file that adds an Engram branch (owner
//  decision 2026-12-04) continued through the real corpus-replay path (GPU):
//
//  - `--resume-exact` is refused naming `graft` until it is accepted, then
//    continues as the next segment of the same run from the saved clock;
//  - it trains on exactly the batches the uninterrupted run would: the plain
//    exact resume of the same save and the grafted resume log the same
//    `[BATCH-HASH]` (the SHA-256 of the batch's boards, moves and outcomes)
//    at the same trainer step, and stand at the same corpus position, sampler
//    and dropout states afterwards, so the only difference between the two
//    continuations is the added branch;
//  - the trainer the resume builds holds, right after `restoreExactly`, every
//    copied tensor's master and velocity bit for bit as the save stored them
//    (by name, so a same-shaped swap shows), and zeros for the new ones.
//

import XCTest
@testable import DrewsChessMachine

@MainActor
final class GraftTrainerStateResumeTests: XCTestCase {

    private var tempDir: URL!
    private var corpusDir: URL!

    private static let runSeed: UInt64 = 0xDE51_7E57

    override func setUp() async throws {
        try await super.setUp()
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dcm-graft-trainer-state-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        tempDir = dir
        corpusDir = try ResumeEquivalenceTests.writeCorpus(in: dir)
    }

    override func tearDown() async throws {
        if let tempDir {
            do { try FileManager.default.removeItem(at: tempDir) } catch { /* best-effort cleanup */ }
        }
        try await super.tearDown()
    }

    private func bf16() throws -> NetworkArchitecture {
        try DeriveTrainerStateTests.bf16Architecture()
    }

    /// The replay tests' parameters: declared defaults with a small batch and
    /// buffer, dropout on, a short warmup, diagnostics off.
    private func params() throws -> ReplayParams {
        try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: [
            TrainingBatchSize.id: .int(32),
            ReplayBufferCapacity.id: .int(2000),
            ReplayBufferMinPositionsBeforeTraining.id: .int(500),
            ReplayRatioTarget.id: .double(0.48),
            DropoutRate.id: .double(0.1),
            LRWarmupSteps.id: .int(5),
            KLProbeInterval.id: .int(0),
            BatchStatsInterval.id: .int(0),
        ]))
    }

    private func config(stepLimit: Int, startModel: URL, resumeExact: Bool, accepting: Set<ResumeGap>,
                        out: String) -> CorpusReplayConfig {
        CorpusReplayConfig(
            corpusDirectories: [corpusDir],
            stepLimit: stepLimit,
            epochs: nil,
            startModelPath: startModel.path,
            presetName: nil,
            startShard: nil,
            startGameIndex: nil,
            resumeExact: resumeExact,
            acceptInexact: accepting,
            outModelPath: tempDir.appendingPathComponent(out).path,
            overwriteOutModel: false,
            runModelID: "20261204-2-GTSR",
            output: nil,
            runRandomSeed: RunRandomSeed.resolve(
                mode: .seeded, configuredSeed: Self.runSeed, commandLineSeed: nil,
                drawSeed: { preconditionFailure("a seeded run never draws its seed") }))
    }

    /// A bf16 start model with seeded weights and no trainer state.
    private func writeStartModel() async throws -> URL {
        let net = try ChessMPSNetwork(.randomWeights(initSeed: 11), arch: try bf16())
        let weights = try await net.network.exportWeights()
        let data = try SafetensorsModelIO.encode(
            modelID: "20261112-1-BFST", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "",
                                              notes: "derive-trainer-state start model"),
            weights: weights, architecture: try bf16(), includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = tempDir.appendingPathComponent("start.safetensors")
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }

    // MARK: - Helpers

    /// Every `[BATCH-HASH]` line logged after `marker` (and before the next
    /// test marker), as trainer step → line. The runner logs to the shared
    /// session logger, which an XCTest host writes under
    /// `SessionLogger.xcTestRunLogsDirectory`.
    private func batchHashLines(after marker: String) throws -> [Int: String] {
        SessionLogger.shared.flush()
        let files = try FileManager.default.contentsOfDirectory(
            at: SessionLogger.xcTestRunLogsDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "txt" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let text = try files.map { try String(contentsOf: $0, encoding: .utf8) }.joined()
        let start = try XCTUnwrap(text.range(of: marker), "the session log holds marker \(marker)")
        var lines: [Int: String] = [:]
        for line in text[start.upperBound...].split(separator: "\n") {
            if line.contains(Self.markerPrefix) { break }
            guard let tag = line.range(of: "[BATCH-HASH] trainerStep=") else { continue }
            let rest = line[tag.upperBound...]
            guard let step = Int(rest.prefix { $0.isNumber }) else { continue }
            lines[step] = String(line[tag.lowerBound...])
        }
        return lines
    }

    private static let markerPrefix = "[TEST] graft-resume marker"

    /// Log a unique marker so this test's lines can be told from every
    /// other test's in the shared session log.
    private func logMarker(_ label: String) -> String {
        let marker = "\(Self.markerPrefix) \(UUID().uuidString) \(label)"
        SessionLogger.shared.start()
        SessionLogger.shared.log(marker)
        return marker
    }

    /// Run `work` off the cooperative pool (a network build or a trainer
    /// construction is long synchronous work).
    private func offThePool<T: Sendable>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async { continuation.resume(with: Result { try work() }) }
        }
    }

    // MARK: - Tests

    func testCorpusReplayContinuesAGraftedSaveOnTheSameBatches() async throws {
        // Trainer step 100 (a `[BATCH-HASH]` line) falls inside both
        // continuations.
        let n = 95, m = 10
        let startURL = try await writeStartModel()
        _ = try await CorpusReplayRunner.runReplay(
            config: config(stepLimit: n, startModel: startURL, resumeExact: false, accepting: [], out: "bf16.safetensors"),
            params: try params(), abort: ReplayAbortFlag())
        let saveURL = tempDir.appendingPathComponent("bf16.safetensors")
        let saveData = try Data(contentsOf: saveURL)
        let saveRecord = try XCTUnwrap(try SafetensorsModelIO.decode(saveData).file.lineageParent.lineage.record)

        // The uninterrupted continuation: an exact resume of the save.
        let plainMarker = logMarker("plain")
        _ = try await CorpusReplayRunner.runReplay(
            config: config(stepLimit: m, startModel: saveURL, resumeExact: true, accepting: [], out: "plain.safetensors"),
            params: try params(), abort: ReplayAbortFlag())
        let plainRecord = try XCTUnwrap(try SafetensorsModelIO.decode(
            Data(contentsOf: tempDir.appendingPathComponent("plain.safetensors"))).file.lineageParent.lineage.record)

        // The graft, built off the cooperative pool (a network build).
        let target = try GraftTrainerStateTests.withEngram(try bf16())
        let grafted = try await offThePool {
            let fresh = try GraftFreshTarget.build(architecture: target, initSeed: 31)
            return try ModelDerivation.graft(
                sourceData: saveData, sourceName: "bf16.safetensors", fresh: fresh, targetLabel: "engram",
                targetPreset: nil, map: .empty, initSeedOrigin: .entered, newModelID: "20261204-3-GRFT",
                createdAtUnix: 1_790_002_000, build: "test", invocationArguments: ["test"], renamedTo: nil)
        }
        let graftURL = tempDir.appendingPathComponent("engram-start.safetensors")
        try grafted.data.write(to: graftURL, options: .withoutOverwriting)

        // The trainer as the resume builds it, exported right after the
        // restore: every tensor by name against the save (copied) or zero /
        // the drawn value (new).
        let graftFile = try CheckpointManager.loadModelFile(at: graftURL)
        let snapshot = try TrainerResumeSnapshot(checkpoint: graftFile, fileName: graftURL.lastPathComponent)
        let trainerParams = try params().trainer
        let restoredTrainer = try await offThePool {
            try ChessTrainer(dropoutStream: DCMRandom(seed: 3), hyperparameters: trainerParams,
                             arch: graftFile.architecture, initialization: .overwrittenByLoad)
        }
        try await restoredTrainer.restoreExactly(from: snapshot, schedule: .keepConfigured)
        XCTAssertEqual(restoredTrainer.completedTrainSteps, n)
        let live = try await restoredTrainer.exportTrainerWeights()
        let liveNames = SafetensorsModelIO.tensorNames(for: graftFile.architecture, includesVelocity: true)
        XCTAssertEqual(live.count, liveNames.count)
        let save = try SafetensorsModelIO.decode(saveData, valueHead: .asStored)
        let saveNames = SafetensorsModelIO.tensorNames(for: save.architecture, includesVelocity: true)
        let saved = Dictionary(uniqueKeysWithValues: zip(saveNames, save.file.weights))
        let initialized = Set(grafted.initialized)
        let graftedByName = Dictionary(uniqueKeysWithValues: zip(
            liveNames, try SafetensorsModelIO.decode(grafted.data, valueHead: .asStored).file.weights))
        for (name, values) in zip(liveNames, live) {
            if let savedValues = saved[name] {
                XCTAssertEqual(values.map(\.bitPattern), savedValues.map(\.bitPattern), "\(name): the save's, bit for bit")
            } else if name.hasPrefix("opt.") {
                XCTAssertTrue(values.allSatisfy { $0 == 0 }, "\(name): a new trainable's velocity starts at zero")
            } else {
                XCTAssertTrue(initialized.contains(name), "\(name) is either copied or initialized")
                XCTAssertEqual(values.map(\.bitPattern), try XCTUnwrap(graftedByName[name]).map(\.bitPattern),
                               "\(name): the drawn value")
            }
        }

        do {
            _ = try await CorpusReplayRunner.runReplay(
                config: config(stepLimit: m, startModel: graftURL, resumeExact: true, accepting: [],
                               out: "refused.safetensors"),
                params: try params(), abort: ReplayAbortFlag())
            XCTFail("a resume of a graft must be refused until the graft gap is accepted")
        } catch let refusal as CLIRunRefusal {
            XCTAssertTrue(refusal.message.contains("lacks graft."), refusal.message)
        }

        let graftMarker = logMarker("graft")
        let resumed = try await CorpusReplayRunner.runReplay(
            config: config(stepLimit: m, startModel: graftURL, resumeExact: true, accepting: [.graft],
                           out: "engram.safetensors"),
            params: try params(), abort: ReplayAbortFlag())
        XCTAssertEqual(resumed.steps, m)
        let end = try SafetensorsModelIO.decode(Data(contentsOf: tempDir.appendingPathComponent("engram.safetensors"))).file
        let endRecord = try XCTUnwrap(end.lineageParent.lineage.record)
        XCTAssertNotNil(end.architecture.engram)
        XCTAssertEqual(end.metadata.trainerSchedule?.completedTrainSteps, n + m, "the clock continues from the save")
        XCTAssertEqual(endRecord.run.lineageRunID, saveRecord.run.lineageRunID)
        XCTAssertEqual(endRecord.run.segmentIndex, saveRecord.run.segmentIndex + 1)
        XCTAssertFalse(endRecord.run.exactResume)
        XCTAssertEqual(endRecord.run.notExactItems, ["graft"])
        XCTAssertEqual(endRecord.parent?.modelID, "20261204-3-GRFT")
        // Same batches as the uninterrupted continuation.
        XCTAssertEqual(endRecord.fed.corpus?.nextGameIndex, plainRecord.fed.corpus?.nextGameIndex)
        XCTAssertEqual(endRecord.fed.corpus?.epoch, plainRecord.fed.corpus?.epoch)
        XCTAssertEqual(endRecord.fed.corpus?.feedAheadPositions, plainRecord.fed.corpus?.feedAheadPositions)
        XCTAssertEqual(endRecord.fed.cumPositions, plainRecord.fed.cumPositions)
        XCTAssertEqual(endRecord.rng.streams?.samplerState, plainRecord.rng.streams?.samplerState)
        XCTAssertEqual(endRecord.rng.streams?.masterSeed, saveRecord.rng.streams?.masterSeed)
        XCTAssertEqual(endRecord.rng.streams?.dropoutStreamState, plainRecord.rng.streams?.dropoutStreamState)
        XCTAssertEqual(endRecord.rng.dropoutPhiloxState, plainRecord.rng.dropoutPhiloxState)
        let plainHashes = try batchHashLines(after: plainMarker)
        let graftHashes = try batchHashLines(after: graftMarker)
        let plainAt100 = try XCTUnwrap(plainHashes[100], "the plain continuation logged step 100's batch hash")
        XCTAssertEqual(graftHashes[100], plainAt100, "the same batch at trainer step 100")
        // The next save is a training save under the Engram architecture.
        let capture = try TrainerStateCapture(fileArchitecture: end.architecture, record: endRecord)
        XCTAssertEqual(capture.graftedEngramBranches, [])
    }
}
