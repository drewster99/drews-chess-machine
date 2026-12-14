import XCTest
@testable import DrewsChessMachine

/// The two Engram training parameters (`engram_table_lr_multiplier`,
/// `engram_table_weight_decay`; `ENGRAM_MEMORY_PLAN.md` Training) through
/// every place a parameter lives: `parameters.json`, the session file and the
/// GUI resume, the trainer configuration, and the settings popover.
///
/// Every test snapshots `TrainingParameters.shared` and restores it with
/// persistence suppressed, so the user's saved settings are never written.
@MainActor
final class EngramTrainingParameterTests: XCTestCase {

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
          "sessionID": "20261203-1-ENGR", "savedAtUnix": 1790000000,
          "sessionStartUnix": 1789996400, "elapsedTrainingSec": 3600,
          "trainingSteps": 500, "selfPlayGames": 40, "selfPlayMoves": 3000,
          "trainingPositionsSeen": 16000, "batchSize": 32, "learningRate": 0.001,
          "promoteThreshold": 0.53, "arenaGames": 400,
          "selfPlayTau": {"startTau": 1.0, "decayPerPly": 0.007, "floorTau": 0.5},
          "arenaTau": {"startTau": 0.6, "decayPerPly": 0.02, "floorTau": 0.02},
          "selfPlayWorkerCount": 6,
          \(extraFields)
          "championID": "20261203-1-ENGR", "trainerID": "20261203-2-ENGR", "arenaHistory": []
        }
        """
        return try SessionCheckpointState.decode(Data(json.utf8))
    }

    private func diffLines(_ id: String) -> [String] {
        logLines.filter { $0.hasPrefix("[RESUME-DIFF] \(id):") }
    }

    // MARK: - Declarations

    /// Protects: the declared defaults and pre-feature values — multiplier 1,
    /// decay off — so a model without Engram, and a run before the feature,
    /// train exactly as before.
    /// Fails if: a default or an absent value changes.
    func testDefaultsAndPreFeatureValuesAreMultiplierOneAndDecayOff() {
        XCTAssertEqual(EngramTableLRMultiplier.declaredDefault, 1.0)
        XCTAssertEqual(EngramTableLRMultiplier.declaredClosedRange, 0.0...1000.0)
        XCTAssertFalse(EngramTableWeightDecay.declaredDefault)
        XCTAssertTrue(EngramTableLRMultiplier.definition.liveTunable)
        XCTAssertTrue(EngramTableWeightDecay.definition.liveTunable)
        let multiplier = TrainingParameterResolution.resolve(EngramTableLRMultiplier.self, saved: nil, current: 9)
        XCTAssertEqual(multiplier.applied, 1.0)
        XCTAssertEqual(multiplier.source, .preFeature)
        let decay = TrainingParameterResolution.resolve(EngramTableWeightDecay.self, saved: nil, current: true)
        XCTAssertFalse(decay.applied)
        XCTAssertEqual(decay.source, .preFeature)
    }

    // MARK: - parameters.json

    /// Protects: both keys load from a parameters file into the settings, a
    /// generated defaults file carries them, and an out-of-range multiplier
    /// is refused.
    /// Fails if: a key is missing from the CLI path or its validation.
    func testParametersFileRoundTripsBothKeys() throws {
        let defaults = try CliTrainingConfig.load(from: try write(TrainingParameters.defaultsJSON()))
        // The file writes 1.0 as the JSON number 1; the key's decoder reads
        // the value the loader hands back.
        XCTAssertEqual(try EngramTableLRMultiplier.decode(
            try XCTUnwrap(defaults.trainingParameters[EngramTableLRMultiplier.id])), 1.0)
        XCTAssertEqual(try EngramTableWeightDecay.decode(
            try XCTUnwrap(defaults.trainingParameters[EngramTableWeightDecay.id])), false)

        let edited = try CliTrainingConfig.load(from: try write(Data(
            #"{ "engram_table_lr_multiplier": 4.5, "engram_table_weight_decay": true }"#.utf8)))
        let p = TrainingParameters.shared
        try p.apply(edited.trainingParameters)
        XCTAssertEqual(p.engramTableLRMultiplier, 4.5)
        XCTAssertTrue(p.engramTableWeightDecay)
        let snapshot = p.snapshot()
        XCTAssertEqual(snapshot.engramTableLRMultiplier, 4.5)
        XCTAssertTrue(snapshot.engramTableWeightDecay)
        XCTAssertEqual(snapshot.rawValueMap()[EngramTableLRMultiplier.id], .double(4.5))

        // Just above the declared maximum (read from the declaration, so a
        // range change, like 2026-12-10's 0...100 -> 0...1000, can't make
        // this value legal).
        let maximum = try XCTUnwrap(EngramTableLRMultiplier.definition.doubleRange).max
        let outOfRange = try CliTrainingConfig.load(from: try write(Data(
            #"{ "engram_table_lr_multiplier": \#(maximum + 1) }"#.utf8)))
        XCTAssertThrowsError(try p.apply(outOfRange.trainingParameters)) { error in
            guard case TrainingConfigError.outOfRange = error else { return XCTFail("unexpected \(error)") }
        }
        XCTAssertEqual(p.engramTableLRMultiplier, 4.5)
    }

    private func write(_ data: Data) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("json")
        try data.write(to: url, options: [.withoutOverwriting])
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    // MARK: - Trainer configuration

    /// Protects: the settings reach a trainer through
    /// `TrainerHyperparameters` (the one path every run and the popover's
    /// live apply use) and read back from it.
    /// Fails if: either field is dropped on the way in or out.
    func testTrainerHyperparametersCarryBothSettingsToTheTrainer() throws {
        let p = TrainingParameters.shared
        p.engramTableLRMultiplier = 6
        p.engramTableWeightDecay = true
        let hyperparameters = TrainerHyperparameters(p.snapshot())
        XCTAssertEqual(hyperparameters.engramTableLRMultiplier, 6)
        XCTAssertTrue(hyperparameters.engramTableWeightDecay)
        XCTAssertEqual(hyperparameters.engramTableLogFields, "engramTableLRx=6 engramTableDecay=on")

        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), initialization: .seeded(initSeed: 1))
        hyperparameters.apply(to: trainer)
        XCTAssertEqual(trainer.engramTableLRMultiplier, 6)
        XCTAssertTrue(trainer.engramTableWeightDecay)
        XCTAssertEqual(TrainerHyperparameters(currentlyAppliedTo: trainer), hyperparameters)
    }

    // MARK: - Session save and GUI resume

    /// Protects: a session saves both settings and a GUI resume restores
    /// each, with one `[RESUME-DIFF]` line apiece.
    /// Fails if: a field is not encoded, decoded or restored.
    func testASessionSavesAndTheResumeRestoresBothSettings() throws {
        let saved = try sessionState(extraFields: "")
            .withEngramTableSettings(lrMultiplier: 2.5, weightDecay: true, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)
        let decoded = try SessionCheckpointState.decode(try saved.encode())
        XCTAssertEqual(decoded.engramTableLRMultiplier, 2.5)
        XCTAssertEqual(decoded.engramTableWeightDecay, true)

        let p = TrainingParameters.shared
        p.engramTableLRMultiplier = 1
        p.engramTableWeightDecay = false
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableLRMultiplier, 2.5)
        XCTAssertTrue(p.engramTableWeightDecay)
        XCTAssertEqual(diffLines(EngramTableLRMultiplier.id).count, 1, logLines.joined(separator: "\n"))
        XCTAssertEqual(diffLines(EngramTableWeightDecay.id).count, 1, logLines.joined(separator: "\n"))
    }

    /// Protects: a session written before the parameters (no keys) resumes
    /// at their pre-feature values — multiplier 1, decay off — whatever the
    /// current settings, since that run trained no table.
    /// Fails if: an absent key silently takes the live setting.
    func testASessionWithoutTheKeysResumesAtThePreFeatureValues() throws {
        let decoded = try sessionState(extraFields: "")
        XCTAssertNil(decoded.engramTableLRMultiplier)
        XCTAssertNil(decoded.engramTableWeightDecay)

        let p = TrainingParameters.shared
        p.engramTableLRMultiplier = 7
        p.engramTableWeightDecay = true
        makeResume().applyGuiSession(decoded, acceptedReplacements: [])
        XCTAssertEqual(p.engramTableLRMultiplier, 1)
        XCTAssertFalse(p.engramTableWeightDecay)
        XCTAssertTrue(diffLines(EngramTableLRMultiplier.id).first?.contains("saved=absent") ?? false,
                      logLines.joined(separator: "\n"))
    }

    // MARK: - Settings popover

    /// Protects: the Optimizer tab's two fields are seeded from the settings
    /// and Save writes them; an out-of-range multiplier is refused and
    /// written nowhere.
    /// Fails if: a field is not wired to its parameter or its validation.
    func testThePopoverSeedsSavesAndValidatesBothSettings() throws {
        let p = TrainingParameters.shared
        p.engramTableLRMultiplier = 1.5
        p.engramTableWeightDecay = false
        let model = TrainingSettingsPopoverModel(selfPlayDelayMaxMs: 1000, stepDelayMaxMs: 1000, maxSelfPlayWorkers: 8)
        model.seedFromParams()
        XCTAssertEqual(model.engramTableLRMultiplierText, "1.50")
        XCTAssertFalse(model.engramTableWeightDecayValue)

        model.engramTableLRMultiplierText = "3.25"
        model.engramTableWeightDecayValue = true
        model.save()
        XCTAssertFalse(model.engramTableLRMultiplierError)
        XCTAssertEqual(p.engramTableLRMultiplier, 3.25)
        XCTAssertTrue(p.engramTableWeightDecay)

        let maximum = try XCTUnwrap(EngramTableLRMultiplier.definition.doubleRange).max
        model.engramTableLRMultiplierText = String(maximum + 1)
        model.save()
        XCTAssertTrue(model.engramTableLRMultiplierError)
        XCTAssertEqual(p.engramTableLRMultiplier, 3.25)
    }
}
