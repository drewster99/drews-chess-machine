import XCTest
@testable import DrewsChessMachine

/// `engram_table_update` (`EngramTableUpdate`;
/// `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md` S1) through
/// every place a parameter lives: `parameters.json`, the session file and the
/// GUI resume, the trainer configuration, and the settings popover.
///
/// Every test snapshots `TrainingParameters.shared` and restores it with
/// persistence suppressed, so the user's saved settings are never written.
@MainActor
final class EngramTableUpdateParameterTests: XCTestCase {

    private var savedParameterValues: [String: ParameterValue] = [:]
    private var logLines: [String] = []

    override func setUp() async throws {
        try await super.setUp()
        savedParameterValues = TrainingParameters.shared.snapshot().rawValueMap()
        TrainingParameters.suppressPersistence = true
        logLines = []
    }

    override func tearDown() async throws {
        TrainingParameters.suppressPersistence = true
        _ = try TrainingParameters.shared.releaseRunHolds()
        try TrainingParameters.shared.apply(savedParameterValues)
        TrainingParameters.suppressPersistence = false
        try await super.tearDown()
    }

    private func makeResume() -> SessionParameterResume {
        SessionParameterResume(parameters: TrainingParameters.shared, log: { [weak self] line in
            self?.logLines.append(line)
        })
    }

    private func sessionState(extraFields: String) throws -> SessionCheckpointState {
        let json = """
        {
          "formatVersion": \(SessionCheckpointState.currentFormatVersion),
          "lineage": \(LineageRecord.sessionTestFixtureJSON),
          "sessionID": "20261204-1-ETUP", "savedAtUnix": 1790000000,
          "sessionStartUnix": 1789996400, "elapsedTrainingSec": 3600,
          "trainingSteps": 500, "selfPlayGames": 40, "selfPlayMoves": 3000,
          "trainingPositionsSeen": 16000, "batchSize": 32, "learningRate": 0.001,
          "promoteThreshold": 0.53, "arenaGames": 400,
          "selfPlayTau": {"startTau": 1.0, "decayPerPly": 0.007, "floorTau": 0.5},
          "arenaTau": {"startTau": 0.6, "decayPerPly": 0.02, "floorTau": 0.02},
          "selfPlayWorkerCount": 6,
          \(extraFields)
          "championID": "20261204-1-ETUP", "trainerID": "20261204-2-ETUP", "arenaHistory": []
        }
        """
        return try SessionCheckpointState.decode(Data(json.utf8))
    }

    private func diffLines() -> [String] {
        logLines.filter { $0.hasPrefix("[RESUME-DIFF] \(EngramTableUpdateParameter.id):") }
    }

    private func write(_ data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("json")
        try data.write(to: url, options: [.withoutOverwriting])
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    /// Protects: a generated parameters file carries the key at 0, an edited
    /// file loads `1` as touched rows into the settings and the snapshot, and
    /// a value outside 0…1 is refused.
    func testParametersFileRoundTripsTheKey() throws {
        let defaults = try CliTrainingConfig.load(from: try write(TrainingParameters.defaultsJSON()))
        XCTAssertEqual(try EngramTableUpdateParameter.decode(
            try XCTUnwrap(defaults.trainingParameters[EngramTableUpdateParameter.id])), 0)

        let p = TrainingParameters.shared
        // Touched rows alone, over table momentum on, is refused before
        // anything is assigned.
        p.engramTableUpdate = .dense
        p.engramTableMomentum = true
        let alone = try CliTrainingConfig.load(from: try write(Data(#"{ "engram_table_update": 1 }"#.utf8)))
        XCTAssertThrowsError(try p.apply(alone.trainingParameters)) { error in
            XCTAssertEqual(error as? EngramTableOptimizer.ConfigurationError, .touchedRowsWithMomentum)
        }
        XCTAssertEqual(p.engramTableUpdate, .dense)
        XCTAssertTrue(p.engramTableMomentum)

        let edited = try CliTrainingConfig.load(from: try write(Data(
            #"{ "engram_table_update": 1, "engram_table_momentum": false }"#.utf8)))
        try p.apply(edited.trainingParameters)
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertEqual(p.snapshot().engramTableUpdate, .touchedRows)
        XCTAssertEqual(p.snapshot().rawValueMap()[EngramTableUpdateParameter.id], .int(1))
        XCTAssertEqual(TrainerHyperparameters(p.snapshot()).engramTableUpdate, .touchedRows)

        let outOfRange = try CliTrainingConfig.load(from: try write(Data(#"{ "engram_table_update": 2 }"#.utf8)))
        XCTAssertThrowsError(try p.apply(outOfRange.trainingParameters)) { error in
            guard case TrainingConfigError.outOfRange = error else { return XCTFail("unexpected \(error)") }
        }
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
    }

    /// Protects: `apply(to:)` never changes a trainer's built mode (it is the
    /// graph, not a per-step value), and the read-back reports the built mode.
    func testHyperparametersDoNotRebuildARunningTrainer() throws {
        let p = TrainingParameters.shared
        p.engramTableUpdate = .touchedRows
        let hyperparameters = TrainerHyperparameters(p.snapshot())
        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), initialization: .seeded(initSeed: 1))
        XCTAssertEqual(trainer.engramTableUpdate, .dense)
        hyperparameters.apply(to: trainer)
        XCTAssertEqual(trainer.engramTableUpdate, .dense)
        XCTAssertEqual(TrainerHyperparameters(currentlyAppliedTo: trainer).engramTableUpdate, .dense)
    }

    /// Protects: a session saves the mode and the GUI resume restores it with
    /// one `[RESUME-DIFF]` line; a session without the key (written before
    /// it) resumes dense, the pre-feature value, whatever the setting.
    func testASessionSavesAndResumesTheMode() throws {
        let saved = try sessionState(extraFields: "")
            .withEngramTableSettings(lrMultiplier: 1, weightDecay: false, tableUpdate: .touchedRows, tableMomentum: false, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)
        let decoded = try SessionCheckpointState.decode(try saved.encode())
        XCTAssertEqual(decoded.engramTableUpdate, 1)
        let p = TrainingParameters.shared
        p.engramTableUpdate = .dense
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertEqual(diffLines().count, 1, logLines.joined(separator: "\n"))

        logLines = []
        let old = try sessionState(extraFields: "")
        XCTAssertNil(old.engramTableUpdate)
        p.engramTableUpdate = .touchedRows
        makeResume().applyGuiSession(old, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableUpdate, .dense)
        XCTAssertTrue(diffLines().first?.contains("saved=absent") ?? false, logLines.joined(separator: "\n"))
    }

    /// Protects: a saved pair that cannot be resumed — a mode this build
    /// does not know, or touched rows with table momentum — is a load-review
    /// finding (the load stops for the user), and a replacement the user
    /// accepted keeps the current settings with a line saying so.
    func testAnUnresumableSavedPairIsReviewedAtLoad() throws {
        let p = TrainingParameters.shared
        p.engramTableUpdate = .touchedRows
        p.engramTableMomentum = false
        let current = p.snapshot()
        for extra in [#""engramTableUpdate": 7,"#, #""engramTableUpdate": 1, "engramTableMomentum": true,"#] {
            let decoded = try sessionState(extraFields: extra)
            let findings = decoded.invalidSavedSettings(current: current)
            XCTAssertEqual(findings.map(\.id), [SessionCheckpointState.SavedSettingID.engramTableOptimizer], extra)
            logLines = []
            makeResume().applyGuiSession(
                decoded, acceptedReplacements: [SessionCheckpointState.SavedSettingID.engramTableOptimizer])
            XCTAssertEqual(p.engramTableUpdate, .touchedRows)
            XCTAssertFalse(p.engramTableMomentum)
            XCTAssertTrue(diffLines().first?.contains("accepted by the user at load") ?? false, logLines.joined(separator: "\n"))
        }
        XCTAssertEqual(try sessionState(extraFields: "").invalidSavedSettings(current: current).map(\.id)
            .filter { $0 == SessionCheckpointState.SavedSettingID.engramTableOptimizer }, [], "absent keys resume dense, on")
    }

    /// Protects: a run's in-force parameters carry the table optimizer its
    /// start captured, not a setting edited during the run, and an edit of
    /// either key is not journalled as an in-run change (it applies at the
    /// next start).
    func testTheRunStartCaptureHoldsTheTableOptimizer() throws {
        let capture = RunStartParameterCapture(
            trainingBatchSize: 4096, replayBufferMinPositionsBeforeTraining: 10, replayBufferCapacity: 100,
            engramTableOptimizer: try EngramTableOptimizer(update: .touchedRows, momentum: false))
        let inForce = capture.inForce(over: try TrainingParametersSnapshot.declaredDefaults(overriding: [:]))
        XCTAssertEqual(inForce.engramTableUpdate, .touchedRows)
        XCTAssertFalse(inForce.engramTableMomentum)
        XCTAssertTrue(RunStartParameterCapture.capturedKeyIDs.contains(EngramTableUpdateParameter.id))
        XCTAssertTrue(RunStartParameterCapture.capturedKeyIDs.contains(EngramTableMomentum.id))
    }

    /// Protects: the popover seeds the picker from the setting and Save
    /// writes it.
    func testThePopoverSeedsAndSavesTheMode() throws {
        let p = TrainingParameters.shared
        p.engramTableUpdate = .dense
        p.engramTableMomentum = true
        let model = TrainingSettingsPopoverModel(selfPlayDelayMaxMs: 1000, stepDelayMaxMs: 1000, maxSelfPlayWorkers: 8)
        model.seedFromParams()
        XCTAssertEqual(model.engramTableUpdateValue, .dense)
        // Touched rows with table momentum on is refused and writes nothing.
        model.engramTableUpdateValue = .touchedRows
        model.save()
        XCTAssertTrue(model.engramTableOptimizerError)
        XCTAssertEqual(p.engramTableUpdate, .dense)
        model.engramTableMomentumValue = false
        model.save()
        XCTAssertFalse(model.engramTableOptimizerError)
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertFalse(p.engramTableMomentum)
    }

    /// Protects: the run-start `[ENGRAM] config` line states the mode, and
    /// its parser reads it back; a line without the field (an older log)
    /// parses with the mode not stated.
    func testTheConfigLineStatesAndParsesTheMode() throws {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 16
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7, heads: [EngramHead(rows: 256, width: 4)]),
            tableInit: .normal(std: 0.5), valueInit: .zero, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        try arch.validate()
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let line = try XCTUnwrap(EngramLog.configLines(architecture: arch, event: .runStart(
            path: "replay", training: EngramTableTraining(lrMultiplier: 100, tableWeightDecay: false, tableUpdate: .touchedRows, tableMomentum: false, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true))).first)
        XCTAssertTrue(line.contains(" table_update=touched_rows "), line)
        XCTAssertEqual(try EngramLog.parseConfigLine(Substring(line), malformed: malformed).tableUpdate, .touchedRows)
        let older = line.replacingOccurrences(of: " table_update=touched_rows", with: "")
        XCTAssertNil(try EngramLog.parseConfigLine(Substring(older), malformed: malformed).tableUpdate)
        let unknown = line.replacingOccurrences(of: "table_update=touched_rows", with: "table_update=sparse")
        XCTAssertThrowsError(try EngramLog.parseConfigLine(Substring(unknown), malformed: malformed))
    }

    // MARK: - Review fixes (second pass)

    /// Protects: a session that states only one of the pair (here momentum
    /// on, over settings of touched rows with momentum off) resumes the
    /// resolved pair — dense from the update's pre-feature value, momentum
    /// on — held for the run, writing neither key to the settings, so
    /// releasing the run's holds gives back the user's valid pair rather
    /// than touched rows with momentum on.
    /// Fails if: one key is persisted beside the user's other key.
    func testASessionStatingOneKeyHoldsTheResolvedPair() throws {
        let p = TrainingParameters.shared
        p.engramTableUpdate = .dense
        p.engramTableMomentum = false
        p.engramTableUpdate = .touchedRows
        let decoded = try sessionState(extraFields: #""engramTableMomentum": true,"#)
        XCTAssertNil(decoded.engramTableOptimizerProblem)
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableUpdate, .dense)
        XCTAssertTrue(p.engramTableMomentum)
        _ = try p.releaseRunHolds()
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertFalse(p.engramTableMomentum)
        XCTAssertNoThrow(try EngramTableOptimizer(update: p.engramTableUpdate, momentum: p.engramTableMomentum))
    }

    /// Protects: a session stating both keys restores both as settings,
    /// whatever order the change needs (touched rows over dense with
    /// momentum on).
    func testASessionStatingBothKeysRestoresBoth() throws {
        let p = TrainingParameters.shared
        p.engramTableUpdate = .dense
        p.engramTableMomentum = true
        let decoded = try sessionState(extraFields: #""engramTableUpdate": 1, "engramTableMomentum": false,"#)
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertFalse(p.engramTableMomentum)
        let released = try p.releaseRunHolds()
        XCTAssertNil(released[EngramTableUpdateParameter.id], "not held: the session's setting")
        XCTAssertNil(released[EngramTableMomentum.id], "not held: the session's setting")
        XCTAssertEqual(p.engramTableUpdate, .touchedRows)
        XCTAssertFalse(p.engramTableMomentum)
    }

    /// Protects: a start that fails after rebuilding the trainer for a new
    /// table optimizer puts back a capture naming the optimizer the kept
    /// trainer is built for, not the replaced capture's.
    func testAFailedStartAfterARebuildKeepsTheTrainersOptimizerInTheCapture() async throws {
        let harness = try GuiSaveHarness()
        defer { XCTAssertNoThrow(try harness.removeSessionsDirectory()) }
        let controller = harness.controller
        let first = try XCTUnwrap(controller.runStartCapture)
        XCTAssertEqual(first.engramTableOptimizer, .denseWithMomentum)
        let p = TrainingParameters.shared
        p.engramTableMomentum = false
        p.engramTableUpdate = .touchedRows
        controller.realTraining = false
        let second = controller.beginRunStartCapture(buffer: harness.buffer)
        try await harness.trainer.rebuild(forEngramTableOptimizer: second.engramTableOptimizer)
        controller.restoreRunStartCaptureAfterFailedStart()
        XCTAssertEqual(controller.runStartCapture, first.with(engramTableOptimizer: second.engramTableOptimizer))
    }

    /// Protects (a pre-existing crash Codex found while reviewing this
    /// feature): a saved arena auto interval no `Int` holds is a load-review
    /// finding, and the accepted replacement keeps the current interval —
    /// never held and later trapped on by its whole-second readers.
    func testAnArenaIntervalNoIntHoldsIsReviewedAtLoad() throws {
        XCTAssertTrue(SessionCheckpointState.isUsableArenaAutoInterval(900))
        XCTAssertFalse(SessionCheckpointState.isUsableArenaAutoInterval(Double(Int.max)))
        XCTAssertFalse(SessionCheckpointState.isUsableArenaAutoInterval(0))
        let p = TrainingParameters.shared
        let current = p.arenaAutoIntervalSec
        let decoded = try sessionState(extraFields: #""arenaAutoIntervalSec": 1e300,"#)
        XCTAssertEqual(decoded.invalidSavedSettings(current: p.snapshot()).map(\.id),
                       [SessionCheckpointState.SavedSettingID.arenaAutoInterval])
        makeResume().applyGuiSession(decoded, acceptedReplacements: [SessionCheckpointState.SavedSettingID.arenaAutoInterval])
        XCTAssertEqual(p.arenaAutoIntervalSec, current)
        XCTAssertTrue(logLines.contains { $0.hasPrefix("[RESUME-DIFF] \(ArenaAutoIntervalSec.id):") && $0.contains("accepted by the user") },
                      logLines.joined(separator: "\n"))
    }
}
