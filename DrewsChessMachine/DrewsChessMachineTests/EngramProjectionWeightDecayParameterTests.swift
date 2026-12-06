import XCTest
@testable import DrewsChessMachine

/// The Engram projections' weight-decay parameters
/// (`engram_value_projection_weight_decay`,
/// `engram_key_projection_weight_decay`) through every place a parameter
/// lives: `parameters.json`, the session file and the GUI resume, the
/// trainer configuration and its log fields, the `[ENGRAM] config` run-start
/// line and results.json's `engram` block, and the settings popover.
///
/// Every test snapshots `TrainingParameters.shared` and restores it with
/// persistence suppressed, so the user's saved settings are never written.
@MainActor
final class EngramProjectionWeightDecayParameterTests: XCTestCase {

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

    private func sessionState() throws -> SessionCheckpointState {
        let json = """
        {
          "formatVersion": \(SessionCheckpointState.currentFormatVersion),
          "lineage": \(LineageRecord.sessionTestFixtureJSON),
          "sessionID": "20261205-1-ENPD", "savedAtUnix": 1790000000,
          "sessionStartUnix": 1789996400, "elapsedTrainingSec": 3600,
          "trainingSteps": 500, "selfPlayGames": 40, "selfPlayMoves": 3000,
          "trainingPositionsSeen": 16000, "batchSize": 32, "learningRate": 0.001,
          "promoteThreshold": 0.53, "arenaGames": 400,
          "selfPlayTau": {"startTau": 1.0, "decayPerPly": 0.007, "floorTau": 0.5},
          "arenaTau": {"startTau": 0.6, "decayPerPly": 0.02, "floorTau": 0.02},
          "selfPlayWorkerCount": 6,
          "championID": "20261205-1-ENPD", "trainerID": "20261205-2-ENPD", "arenaHistory": []
        }
        """
        return try SessionCheckpointState.decode(Data(json.utf8))
    }

    private func diffLines(_ id: String) -> [String] {
        logLines.filter { $0.hasPrefix("[RESUME-DIFF] \(id):") }
    }

    private func write(_ data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("json")
        try data.write(to: url, options: [.withoutOverwriting])
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    // MARK: - Declarations

    /// Protects: both switches default on and resolve to on when a run or
    /// session predates them (they decayed both projections), and both are
    /// live (fed to the graph each step).
    /// Fails if: a default, an absent value or the liveness changes.
    func testDefaultsAndPreFeatureValuesAreOnAndBothAreLive() {
        XCTAssertTrue(EngramValueProjectionWeightDecay.declaredDefault)
        XCTAssertTrue(EngramKeyProjectionWeightDecay.declaredDefault)
        XCTAssertTrue(EngramValueProjectionWeightDecay.definition.liveTunable)
        XCTAssertTrue(EngramKeyProjectionWeightDecay.definition.liveTunable)
        XCTAssertEqual(EngramValueProjectionWeightDecay.id, "engram_value_projection_weight_decay")
        XCTAssertEqual(EngramKeyProjectionWeightDecay.id, "engram_key_projection_weight_decay")
        let value = TrainingParameterResolution.resolve(EngramValueProjectionWeightDecay.self, saved: nil, current: false)
        XCTAssertTrue(value.applied)
        XCTAssertEqual(value.source, .preFeature)
        let key = TrainingParameterResolution.resolve(EngramKeyProjectionWeightDecay.self, saved: nil, current: false)
        XCTAssertTrue(key.applied)
        XCTAssertEqual(key.source, .preFeature)
    }

    // MARK: - parameters.json

    /// Protects: both keys appear in a generated defaults file and load
    /// independently from a parameters file into the settings and snapshot.
    /// Fails if: a key is missing from the CLI path, or one key's value lands
    /// on the other.
    func testParametersFileRoundTripsEachKeyIndependently() throws {
        let defaults = try CliTrainingConfig.load(from: try write(TrainingParameters.defaultsJSON()))
        XCTAssertEqual(try EngramValueProjectionWeightDecay.decode(
            try XCTUnwrap(defaults.trainingParameters[EngramValueProjectionWeightDecay.id])), true)
        XCTAssertEqual(try EngramKeyProjectionWeightDecay.decode(
            try XCTUnwrap(defaults.trainingParameters[EngramKeyProjectionWeightDecay.id])), true)

        let p = TrainingParameters.shared
        for (value, key) in [(false, true), (true, false), (false, false)] {
            let edited = try CliTrainingConfig.load(from: try write(Data(
                #"{ "engram_value_projection_weight_decay": \#(value), "engram_key_projection_weight_decay": \#(key) }"#.utf8)))
            try p.apply(edited.trainingParameters)
            XCTAssertEqual(p.engramValueProjectionWeightDecay, value)
            XCTAssertEqual(p.engramKeyProjectionWeightDecay, key)
            let snapshot = p.snapshot()
            XCTAssertEqual(snapshot.engramValueProjectionWeightDecay, value)
            XCTAssertEqual(snapshot.engramKeyProjectionWeightDecay, key)
            XCTAssertEqual(snapshot.rawValueMap()[EngramValueProjectionWeightDecay.id], .bool(value))
            XCTAssertEqual(snapshot.rawValueMap()[EngramKeyProjectionWeightDecay.id], .bool(key))
        }
    }

    // MARK: - Trainer configuration and log fields

    /// Protects: the settings reach a trainer through `TrainerHyperparameters`
    /// and read back from it, and the hyperparameter log lines state both.
    /// Fails if: either field is dropped or swapped on the way in or out.
    func testTrainerHyperparametersCarryBothSettingsToTheTrainer() throws {
        let p = TrainingParameters.shared
        p.engramValueProjectionWeightDecay = false
        p.engramKeyProjectionWeightDecay = true
        let hyperparameters = TrainerHyperparameters(p.snapshot())
        XCTAssertFalse(hyperparameters.engramValueProjectionWeightDecay)
        XCTAssertTrue(hyperparameters.engramKeyProjectionWeightDecay)
        XCTAssertEqual(hyperparameters.engramProjectionDecayLogFields, "engramValueProjDecay=off engramKeyProjDecay=on")

        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), initialization: .seeded(initSeed: 1))
        XCTAssertTrue(trainer.engramValueProjectionWeightDecay)
        XCTAssertTrue(trainer.engramKeyProjectionWeightDecay)
        // Both opposite combinations on one trainer, read back field by field
        // (a whole-configuration comparison would also depend on build-time
        // settings `apply(to:)` does not write).
        for (value, key) in [(false, true), (true, false)] {
            p.engramValueProjectionWeightDecay = value
            p.engramKeyProjectionWeightDecay = key
            TrainerHyperparameters(p.snapshot()).apply(to: trainer)
            XCTAssertEqual(trainer.engramValueProjectionWeightDecay, value)
            XCTAssertEqual(trainer.engramKeyProjectionWeightDecay, key)
            let readBack = TrainerHyperparameters(currentlyAppliedTo: trainer)
            XCTAssertEqual(readBack.engramValueProjectionWeightDecay, value)
            XCTAssertEqual(readBack.engramKeyProjectionWeightDecay, key)
        }
    }

    /// Protects: the `[ENGRAM] config` run-start line and results.json's
    /// `engram` block state each switch, off as well as on.
    /// Fails if: a field is missing, swapped or renders the wrong value.
    func testTheRunStartLineAndResultsBlockStateEachSwitch() throws {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7, heads: [EngramHead(rows: 1 << 12, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .zero, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        try arch.validate()
        let training = EngramTableTraining(
            lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true,
            valueProjectionWeightDecay: false, keyProjectionWeightDecay: true)
        let line = try XCTUnwrap(try EngramLog.configLines(
            architecture: arch, event: .runStart(path: "replay", training: training)).first)
        XCTAssertTrue(line.contains(" table_momentum=on value_projection_weight_decay=off key_projection_weight_decay=on "),
                      line)
        let network = try EngramLog.configLines(architecture: arch, event: .networkBuild(bnMode: "training"))
        XCTAssertFalse(try XCTUnwrap(network.first).contains("projection_weight_decay"),
                       "a network-build line states no training treatment")

        let json = try JSONSerialization.jsonObject(with: try JSONEncoder().encode(training))
        let object = try XCTUnwrap(json as? [String: Any])
        XCTAssertEqual(object["value_projection_weight_decay"] as? Bool, false)
        XCTAssertEqual(object["key_projection_weight_decay"] as? Bool, true)
    }

    // MARK: - Session save and GUI resume

    /// Protects: a session saves both settings and a GUI resume restores
    /// each, with one `[RESUME-DIFF]` line apiece.
    /// Fails if: a field is not encoded, decoded or restored, or the two swap.
    func testASessionSavesAndTheResumeRestoresBothSettings() throws {
        let saved = try sessionState().withEngramTableSettings(
            lrMultiplier: 1, weightDecay: false, tableUpdate: .dense, tableMomentum: true,
            valueProjectionWeightDecay: false, keyProjectionWeightDecay: true)
        let decoded = try SessionCheckpointState.decode(try saved.encode())
        XCTAssertEqual(decoded.engramValueProjectionWeightDecay, false)
        XCTAssertEqual(decoded.engramKeyProjectionWeightDecay, true)

        let p = TrainingParameters.shared
        p.engramValueProjectionWeightDecay = true
        p.engramKeyProjectionWeightDecay = false
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertFalse(p.engramValueProjectionWeightDecay)
        XCTAssertTrue(p.engramKeyProjectionWeightDecay)
        XCTAssertEqual(diffLines(EngramValueProjectionWeightDecay.id).count, 1, logLines.joined(separator: "\n"))
        XCTAssertEqual(diffLines(EngramKeyProjectionWeightDecay.id).count, 1, logLines.joined(separator: "\n"))
    }

    /// Protects: a session written before the parameters resumes with both
    /// projections decaying (what it ran with), whatever the current
    /// settings.
    /// Fails if: an absent key silently takes the live setting.
    func testASessionWithoutTheKeysResumesWithBothProjectionsDecaying() throws {
        let decoded = try sessionState()
        XCTAssertNil(decoded.engramValueProjectionWeightDecay)
        XCTAssertNil(decoded.engramKeyProjectionWeightDecay)

        let p = TrainingParameters.shared
        p.engramValueProjectionWeightDecay = false
        p.engramKeyProjectionWeightDecay = false
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertTrue(p.engramValueProjectionWeightDecay)
        XCTAssertTrue(p.engramKeyProjectionWeightDecay)
        XCTAssertTrue(diffLines(EngramValueProjectionWeightDecay.id).first?.contains("saved=absent") ?? false,
                      logLines.joined(separator: "\n"))
        XCTAssertTrue(diffLines(EngramKeyProjectionWeightDecay.id).first?.contains("saved=absent") ?? false,
                      logLines.joined(separator: "\n"))
    }

    // MARK: - Settings popover

    /// Protects: the Optimizer tab's two toggles are seeded from the settings
    /// and Save writes each to its own parameter.
    /// Fails if: a toggle is not wired to its parameter, or the two swap.
    func testThePopoverSeedsAndSavesBothToggles() {
        let p = TrainingParameters.shared
        p.engramValueProjectionWeightDecay = true
        p.engramKeyProjectionWeightDecay = false
        let model = TrainingSettingsPopoverModel(selfPlayDelayMaxMs: 1000, stepDelayMaxMs: 1000, maxSelfPlayWorkers: 8)
        model.seedFromParams()
        XCTAssertTrue(model.engramValueProjectionWeightDecayValue)
        XCTAssertFalse(model.engramKeyProjectionWeightDecayValue)

        model.engramValueProjectionWeightDecayValue = false
        model.engramKeyProjectionWeightDecayValue = true
        model.save()
        XCTAssertFalse(p.engramValueProjectionWeightDecay)
        XCTAssertTrue(p.engramKeyProjectionWeightDecay)
    }
}
