import Metal
import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

/// Lineage schema 8, start facts (`documentation/plans-active/LINEAGE_START_FACTS_PLAN.md`,
/// owner approval 2026-12-13): how a fresh model's BN running statistics
/// started and the precision it was minted in travel with its init seed, the
/// drawing run's init facts survive a branch in ancestry, the analyzers'
/// init reference is rebuilt in the mint's precision, and the totals behind
/// the weights are summed by the app (`WeightsTotals`).
final class LineageStartFactsTests: XCTestCase {

    // MARK: - Fixtures

    private let start = Date(timeIntervalSince1970: 1_790_000_000)

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// A small network with ReZero (a constant init a narrow build rounds)
    /// and the standard draw prior, in `computeDataType`.
    private static func architecture(_ computeDataType: ComputeDataType) throws -> NetworkArchitecture {
        let fp32 = NetworkArchitecture(
            inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
            activationFunction: .relu, blockActivationStyle: .pre,
            blockSkipMerge: .cleanAdd, blockUseRezero: true, rezeroAlphaInit: 0.3,
            blockConv1KernelSize: 3, blockConv2KernelSize: 3,
            blockSeStyle: .scaleAndBias, blockSeReductionRatio: 4,
            policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
            valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
            computeDataType: .float32)
        let arch = computeDataType == .float32
            ? fp32 : try fp32.withComputeDataType(computeDataType, tail: .mixedFinalProjection)
        try arch.validate()
        return arch
    }

    private static func initRecord(seed: UInt64, start: RunningStatisticsStart?,
                                   precision: ComputeDataType?) -> ModelInitRecord {
        ModelInitRecord(initSeed: seed, scheme: WeightInitScheme.current, seedSource: .recorded(.entered),
                        runningStatisticsStart: start.map { .recorded($0) } ?? .unrecorded,
                        computeDataType: precision.map { .recorded($0) } ?? .unrecorded)
    }

    private func mint(_ initialization: ModelInitRecord) throws -> LineageRecord {
        try LineageTracker.mintRecord(pathKind: .newModel, argv: ["DrewsChessMachine", "--new-model"],
                                      initialization: initialization, naming: .unnamedWithoutPreset, at: start)
    }

    private static func object(_ text: String) throws -> [String: Any] {
        try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    private static func text(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
    }

    /// `work` on a GCD queue: building a network is long synchronous work
    /// that must not hold a cooperative-pool thread.
    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try work() })
            }
        }
    }

    // MARK: - The run's own initialization

    /// Protects: both start facts travel in `rng` beside `init_seed`, each
    /// value of each fact reads back equal, and a record is written at
    /// this build's schema.
    /// Fails if: a fact is dropped on encode or decode, or the schema is not
    /// bumped (an older build would then read a schema-8 record and ignore
    /// the new keys).
    func testTheStartFactsRoundTripInTheRunsInitialization() throws {
        XCTAssertEqual(LineageRecord.currentSchema, 9)
        let elsewhere = try RunningStatisticsStart.CalibratedWarmup(warmupStream: "elsewhere", warmupPlies: 7,
                                                                    streamDerivation: "v9")
        let cases: [(RunningStatisticsStart, ComputeDataType)] = [
            (.unit, .float32), (.calibratedWarmupOfThisBuild, .bFloat16), (.unit, .float16),
            (.calibratedWarmup(elsewhere), .float32),
        ]
        for (start, precision) in cases {
            let initialization = Self.initRecord(seed: UInt64.max - 3, start: start, precision: precision)
            let record = try mint(initialization)
            XCTAssertEqual(record.schema, 9)
            let text = try record.jsonText()
            XCTAssertTrue(text.contains("\"init_running_statistics_start\":{\"recorded\":true"), text)
            XCTAssertTrue(text.contains("\"init_compute_data_type\":{\"recorded\":true,\"value\":\"\(precision.rawValue)\"}"), text)
            let decoded = try LineageRecord.decode(jsonText: text)
            XCTAssertEqual(decoded, record)
            XCTAssertEqual(decoded.rng.initialization, initialization)
        }
        // This build's calibration is what the GUI build runs.
        XCTAssertEqual(RunningStatisticsStart.calibratedWarmupOfThisBuild,
                       .calibratedWarmup(try RunningStatisticsStart.CalibratedWarmup(
                           warmupStream: DCMRandomStreams.batchNormCalibrationStreamName,
                           warmupPlies: ChessMPSNetwork.warmupBatchSize,
                           streamDerivation: DCMRandomStreams.derivationVersion)))
    }

    /// Protects: a calibrated start the decoder would refuse cannot be built
    /// (so it can never be encoded and written): the construction applies
    /// the same rule as the decoder.
    /// Fails if: a zero ply count, an empty stream or an empty derivation is
    /// accepted at construction, producing a file no build can read back.
    func testAnInvalidCalibratedStartCannotBeBuilt() {
        let invalid: [(String, Int, String)] = [("", 64, "v1"), ("s", 0, "v1"), ("s", -3, "v1"), ("s", 64, "")]
        for (stream, plies, derivation) in invalid {
            XCTAssertThrowsError(try RunningStatisticsStart.CalibratedWarmup(
                warmupStream: stream, warmupPlies: plies, streamDerivation: derivation), "\(stream) \(plies) \(derivation)")
            XCTAssertNotNil(RunningStatisticsStart.CalibratedWarmup.problem(
                warmupStream: stream, warmupPlies: plies, streamDerivation: derivation))
        }
        XCTAssertNoThrow(try RunningStatisticsStart.CalibratedWarmup(warmupStream: "s", warmupPlies: 1, streamDerivation: "v1"))
    }

    /// Protects: a running-statistics start is read strictly — every key its
    /// kind carries, and no other.
    /// Fails if: a calibration without its stream, ply count or derivation
    /// reads as replayable, or a stray key is silently ignored.
    func testTheRunningStatisticsStartDecodesStrictly() throws {
        let decoder = JSONDecoder()
        XCTAssertEqual(try decoder.decode(RunningStatisticsStart.self, from: Data(#"{"kind":"unit"}"#.utf8)), .unit)
        XCTAssertEqual(
            try decoder.decode(RunningStatisticsStart.self, from: Data(
                #"{"kind":"calibrated_warmup","stream_derivation":"v1","warmup_plies":64,"warmup_stream":"init.bn_calibration"}"#.utf8)),
            .calibratedWarmup(try RunningStatisticsStart.CalibratedWarmup(
                warmupStream: "init.bn_calibration", warmupPlies: 64, streamDerivation: "v1")))
        for bad in [
            #"{"kind":"unit","warmup_plies":64}"#,
            #"{"kind":"calibrated_warmup","warmup_plies":64,"stream_derivation":"v1"}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"s","stream_derivation":"v1"}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"s","warmup_plies":64}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"","warmup_plies":64,"stream_derivation":"v1"}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"s","warmup_plies":0,"stream_derivation":"v1"}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"s","warmup_plies":64,"stream_derivation":""}"#,
            #"{"kind":"calibrated_warmup","warmup_stream":"s","warmup_plies":64,"stream_derivation":"v1","note":1}"#,
            #"{"kind":"identity"}"#,
            #"{}"#,
        ] {
            XCTAssertThrowsError(try decoder.decode(RunningStatisticsStart.self, from: Data(bad.utf8)), bad)
        }
    }

    /// Protects: a schema-7 record (no start facts) still reads, its init
    /// seed's source kept and both new facts unrecorded; schema 7 may not
    /// carry either key, schema 8 must carry both, and each is null exactly
    /// when `init_seed` is.
    /// Fails if: older files stop loading, a fact gains a silent default at
    /// schema 8, or a fact appears without a seed.
    func testTheStartFactsAreSchemaEightKeys() throws {
        let current = try Self.object(try mint(Self.initRecord(seed: 3, start: .unit, precision: .bFloat16)).jsonText())
        var rng = try XCTUnwrap(current["rng"] as? [String: Any])

        for key in ["init_running_statistics_start", "init_compute_data_type"] {
            var older = current
            older["schema"] = 7
            var olderRNG = rng
            olderRNG.removeValue(forKey: key == "init_running_statistics_start" ? "init_compute_data_type" : "init_running_statistics_start")
            older["rng"] = olderRNG
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(older)), "schema 7 carrying \(key)")

            var missing = current
            var missingRNG = rng
            missingRNG.removeValue(forKey: key)
            missing["rng"] = missingRNG
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(missing)), "schema 8 without \(key)")

            var nullWithSeed = current
            var nullRNG = rng
            nullRNG[key] = NSNull()
            nullWithSeed["rng"] = nullRNG
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(nullWithSeed)), "init_seed without \(key)")

            var factWithoutSeed = current
            var noSeedRNG = rng
            for other in ["init_seed", "init_scheme", "init_seed_source", "init_running_statistics_start", "init_compute_data_type"]
            where other != key {
                noSeedRNG[other] = NSNull()
            }
            factWithoutSeed["rng"] = noSeedRNG
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: try Self.text(factWithoutSeed)), "\(key) without init_seed")
        }

        rng.removeValue(forKey: "init_running_statistics_start")
        rng.removeValue(forKey: "init_compute_data_type")
        var older = current
        older["schema"] = 7
        older["rng"] = rng
        let decoded = try LineageRecord.decode(jsonText: try Self.text(older))
        let initialization = try XCTUnwrap(decoded.rng.initialization)
        XCTAssertEqual(initialization.initSeed, 3)
        XCTAssertEqual(initialization.seedSource, .recorded(.entered))
        XCTAssertEqual(initialization.runningStatisticsStart, .unrecorded)
        XCTAssertEqual(initialization.computeDataType, .unrecorded)
    }

    /// Protects: a real schema-3 file's record (a GUI run on a GUI-built
    /// champion, seed 42) reads its init facts as unrecorded, and any later
    /// write of it is schema 8 stating them unrecorded, never filled in.
    /// Fails if: a carried older record invents a start fact, or is written
    /// back at its own schema.
    func testARealSchemaThreeRecordReadsItsStartFactsAsUnrecordedAndWritesSchemaEight() throws {
        let record = try LineageRecord.decode(jsonText: LineageSchemaThreeFixtures.guiPromotedChampion)
        XCTAssertEqual(record.schema, 3)
        let initialization = try XCTUnwrap(record.rng.initialization)
        XCTAssertEqual(initialization.initSeed, 42)
        XCTAssertEqual(initialization.seedSource, .unrecorded)
        XCTAssertEqual(initialization.runningStatisticsStart, .unrecorded)
        XCTAssertEqual(initialization.computeDataType, .unrecorded)

        let rewritten = try record.withoutTrainerState()
        XCTAssertEqual(rewritten.schema, 9)
        let text = try rewritten.jsonText()
        XCTAssertTrue(text.contains("\"init_running_statistics_start\":{\"recorded\":false}"), text)
        XCTAssertTrue(text.contains("\"init_compute_data_type\":{\"recorded\":false}"), text)
        XCTAssertEqual(try LineageRecord.decode(jsonText: text), rewritten)
    }

    // MARK: - Ancestry

    private func trainedRecord(_ tracker: LineageTracker, clock: Int, at offset: TimeInterval) throws -> LineageRecord {
        try tracker.record(at: start.addingTimeInterval(offset), trainerCompletedSteps: clock, segmentLocalStep: clock,
                           segmentGames: 0, segmentPositions: 0, corpus: nil,
                           parameters: try LineageRecord.Parameters(values: ["learning_rate": .double(0.0005)]),
                           rng: .withoutRunStreams(dropoutPhiloxState: nil), inputs: tracker.testInputs)
    }

    /// A fresh run drawn under `initialization` trained 40 steps, and a run
    /// branched from its file trained 5.
    private func branchRecord(from initialization: ModelInitRecord) throws -> (left: LineageRecord, branch: LineageRecord) {
        let first = try LineageTracker(start: .fresh(initialization: initialization, naming: .unnamedWithoutPreset),
                                       pathKind: .replay, argv: ["dcm"], startedAt: start, segmentStartTrainerStep: 0)
        try first.noteSegmentStartForTests(trainerStep: 0)
        let left = try trainedRecord(first, clock: 40, at: 60)
        let parent = LineageTracker.ParentFile(modelID: "20261201-3-MXRV", contentSHA256: String(repeating: "c", count: 64),
                                               trainerCompletedSteps: 40, lineage: .recorded(left), derivationHistory: [])
        let branch = try LineageTracker(start: .branch(parent: parent), pathKind: .replay, argv: ["dcm"],
                                        startedAt: start.addingTimeInterval(100), segmentStartTrainerStep: 0)
        try branch.noteSegmentStartForTests(trainerStep: 0)
        return (left, try trainedRecord(branch, clock: 5, at: 160))
    }

    /// The R-mxrv case: a fresh GUI-built model (seed derived from a run
    /// seed, calibrated, bf16) and a corpus-replay run branched from it.
    private static let guiMint = ModelInitRecord(
        initSeed: 17_026_497_628_901_686_051, scheme: WeightInitScheme.current,
        seedSource: .recorded(.runSeed(masterSeed: 77, seedOrigin: .drawn, streamDerivation: DCMRandomStreams.derivationVersion)),
        runningStatisticsStart: .recorded(.calibratedWarmupOfThisBuild), computeDataType: .recorded(.bFloat16))

    /// Protects: a branch keeps the drawing run's whole init record in
    /// ancestry — the seed's source, how the running statistics started and
    /// the mint's precision, not only seed and scheme — and the weights'
    /// initialization resolves to exactly that record through the branch.
    /// Fails if: the ancestry copy drops a fact again (before schema 8 it
    /// dropped the seed source), or the resolver rebuilds a partial record.
    func testABranchCarriesTheDrawingRunsWholeInitialization() throws {
        let (left, next) = try branchRecord(from: Self.guiMint)
        XCTAssertNil(next.rng.initialization, "the branched run drew nothing")
        let ancestor = try XCTUnwrap(next.ancestry.runs.first)
        XCTAssertEqual(ancestor.lineageRunID, left.run.lineageRunID)
        guard case .recorded(let copy?) = ancestor.initialization else {
            return XCTFail("expected the drawing run's initialization, got \(ancestor.initialization)")
        }
        XCTAssertEqual(copy.modelInitRecord, Self.guiMint)
        XCTAssertEqual(next.weightsInitialization, .drawn(Self.guiMint, drawnBy: .ancestor(lineageRunID: left.run.lineageRunID)))

        let text = try next.jsonText()
        let ancestry = try XCTUnwrap(try Self.object(text)["ancestry"] as? [String: Any])
        let runs = try XCTUnwrap(ancestry["runs"] as? [[String: Any]])
        let stated = try XCTUnwrap((runs.first?["initialization"] as? [String: Any])?["value"] as? [String: Any])
        for key in ["init_seed", "init_scheme", "init_seed_source", "init_running_statistics_start", "init_compute_data_type"] {
            XCTAssertNotNil(stated[key], key)
        }
        XCTAssertEqual(try LineageRecord.decode(jsonText: text), next)
    }

    /// Protects: an ancestry written before schema 8 (seed and scheme only)
    /// still reads, its three init facts unrecorded and the seed resolving;
    /// a schema-7 ancestry initialization may not carry a schema-8 key, and
    /// a schema-8 one must carry all three.
    /// Fails if: R-mxrv's existing files stop loading, or a schema-8 ancestry
    /// missing a fact reads it as unrecorded.
    func testAnAncestryInitializationStatesItsFactsFromSchemaEight() throws {
        let current = try Self.object(try branchRecord(from: Self.guiMint).branch.jsonText())
        func editingInitialization(_ base: [String: Any], schema: Int,
                                   _ change: (inout [String: Any]) -> Void) throws -> String {
            var object = base
            object["schema"] = schema
            if schema < 8 {
                var rng = try XCTUnwrap(object["rng"] as? [String: Any])
                rng.removeValue(forKey: "init_running_statistics_start")
                rng.removeValue(forKey: "init_compute_data_type")
                object["rng"] = rng
            }
            var ancestry = try XCTUnwrap(object["ancestry"] as? [String: Any])
            var runs = try XCTUnwrap(ancestry["runs"] as? [[String: Any]])
            var initialization = try XCTUnwrap(runs[0]["initialization"] as? [String: Any])
            var value = try XCTUnwrap(initialization["value"] as? [String: Any])
            change(&value)
            initialization["value"] = value
            runs[0]["initialization"] = initialization
            ancestry["runs"] = runs
            object["ancestry"] = ancestry
            return try Self.text(object)
        }
        let newKeys = ["init_seed_source", "init_running_statistics_start", "init_compute_data_type"]

        let olderText = try editingInitialization(current, schema: 7) { value in
            for key in newKeys { value.removeValue(forKey: key) }
        }
        let older = try LineageRecord.decode(jsonText: olderText)
        guard case .recorded(let copy?) = older.ancestry.runs.first?.initialization else {
            return XCTFail("the schema-7 ancestry's initialization did not read")
        }
        XCTAssertEqual(copy.initSeed, Self.guiMint.initSeed)
        XCTAssertEqual(copy.seedSource, .unrecorded)
        XCTAssertEqual(copy.runningStatisticsStart, .unrecorded)
        XCTAssertEqual(copy.computeDataType, .unrecorded)
        XCTAssertEqual(older.weightsInitialization.record?.initSeed, Self.guiMint.initSeed)

        for key in newKeys {
            let carrying = try editingInitialization(current, schema: 7) { value in
                for other in newKeys where other != key { value.removeValue(forKey: other) }
            }
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: carrying), "schema 7 ancestry carrying \(key)")
            let missing = try editingInitialization(current, schema: 8) { value in value.removeValue(forKey: key) }
            XCTAssertThrowsError(try LineageRecord.decode(jsonText: missing), "schema 8 ancestry without \(key)")
        }
    }

    // MARK: - Fresh-build paths

    private static func runningStatistics(weights: [[Float]], architecture: NetworkArchitecture) -> [[Float]] {
        zip(architecture.weightTensorPlan(), weights).filter { $0.0.kind == .bnRunningStat }.map(\.1)
    }

    private static func isUnit(_ values: [Float]) -> Bool {
        values.allSatisfy { $0 == 0 } || values.allSatisfy { $0 == 1 }
    }

    /// Protects: `--new-model` records a calibrated running-statistics start
    /// (this build's warmup) and its architecture's precision — and the
    /// minted running statistics really are calibrated, not mean 0 /
    /// variance 1.
    /// Fails if: the mint records the wrong start or precision, or its build
    /// stops calibrating while the record still says it does.
    func testNewModelRecordsACalibratedStartInItsPrecision() async throws {
        try requireMetal()
        for precision in [ComputeDataType.float32, .bFloat16] {
            let arch = try Self.architecture(precision)
            let minted = try await Self.offThePool {
                try NewModelCLI.mint(architecture: arch, naming: .unnamedWithoutPreset, initSeedChoice: .entered(31),
                                     argv: ["DrewsChessMachine", "--new-model"], at: Date(timeIntervalSince1970: 1_790_000_000))
            }
            let initialization = try XCTUnwrap(minted.lineage.rng.initialization)
            XCTAssertEqual(initialization.runningStatisticsStart, .recorded(.calibratedWarmupOfThisBuild), "\(precision)")
            XCTAssertEqual(initialization.computeDataType, .recorded(precision))
            let statistics = Self.runningStatistics(weights: minted.weights, architecture: minted.architecture)
            XCTAssertFalse(statistics.isEmpty)
            XCTAssertTrue(statistics.contains { !Self.isUnit($0) }, "a calibrated start moves the statistics off 0 / 1")
        }
    }

    /// Protects: GUI Build Network records a calibrated start and the built
    /// architecture's precision on the champion it builds.
    /// Fails if: the GUI path records another start or precision than the
    /// network it built.
    @MainActor
    func testBuildNetworkRecordsACalibratedStartInItsPrecision() async throws {
        try requireMetal()
        let controller = SessionController()
        let arch = try Self.architecture(.bFloat16)
        controller.buildNetwork(architecture: arch, enteredInitSeed: 13, naming: .unnamedWithoutPreset)
        let deadline = Date().addingTimeInterval(120)
        while controller.isBuilding {
            guard Date() < deadline else { throw XCTSkip("the build did not finish within 120 s") }
            try await Task.sleep(for: .milliseconds(50))
        }
        guard case .built(let initialization, _)? = controller.championOrigin else {
            return XCTFail("expected a built champion, got \(String(describing: controller.championOrigin))")
        }
        XCTAssertEqual(initialization.initSeed, 13)
        XCTAssertEqual(initialization.runningStatisticsStart, .recorded(.calibratedWarmupOfThisBuild))
        XCTAssertEqual(initialization.computeDataType, .recorded(.bFloat16))
    }

    /// Protects: the one function both CLI runners take a fresh trainer's
    /// start from (`freshTrainerStart`) pairs a `.seeded` trainer under the
    /// choice's init seed with a record saying `unit` in the architecture's
    /// precision, and that trainer really holds every running mean at exactly
    /// 0 and every running variance at exactly 1.
    /// Fails if: the runners' record and the trainer they build disagree
    /// (another initialization, a calibrated record, or statistics that are
    /// not the builder's 0 / 1 — swapped, or all zero).
    func testAFreshTrainerStartRecordsAndHoldsAUnitStart() async throws {
        let choice = ModelInitSeedChoice.entered(4)
        for precision in [ComputeDataType.float32, .float16] {
            let start = choice.freshTrainerStart(architecture: try Self.architecture(precision))
            XCTAssertEqual(start.weightInitialization, .seeded(initSeed: 4))
            XCTAssertEqual(start.initRecord.initSeed, 4)
            XCTAssertEqual(start.initRecord.runningStatisticsStart, .recorded(.unit))
            XCTAssertEqual(start.initRecord.computeDataType, .recorded(precision))
            XCTAssertEqual(start.initRecord.seedSource, .recorded(.entered))
        }
        let calibrated = choice.calibratedBuildInitRecord(architecture: try Self.architecture(.bFloat16))
        XCTAssertEqual(calibrated.runningStatisticsStart, .recorded(.calibratedWarmupOfThisBuild))
        XCTAssertEqual(calibrated.computeDataType, .recorded(.bFloat16))

        try requireMetal()
        let arch = try Self.architecture(.float32)
        let start = choice.freshTrainerStart(architecture: arch)
        let trainer = try ChessTrainer(dropoutStream: DCMRandom(seed: 1), arch: arch,
                                       initialization: start.weightInitialization)
        let state = try await trainer.exportAnalysisState()
        let names = Array(state.names[state.trainableCount...])
        let statistics = Array(state.weights[state.trainableCount...])
        XCTAssertFalse(statistics.isEmpty)
        var means = 0
        var variances = 0
        for (name, values) in zip(names, statistics) {
            if name.hasSuffix("_running_mean") {
                means += 1
                XCTAssertTrue(values.allSatisfy { $0 == 0 }, name)
            } else if name.hasSuffix("_running_var") {
                variances += 1
                XCTAssertTrue(values.allSatisfy { $0 == 1 }, name)
            } else {
                XCTFail("a running statistic that is neither a mean nor a variance: \(name)")
            }
        }
        XCTAssertGreaterThan(means, 0)
        XCTAssertEqual(means, variances)
    }

    // MARK: - Init reference

    /// An analysis snapshot of `weights` (exported from a network of
    /// `variableNames` / `trainableCount`) analyzed as `architecture`, its
    /// reference from a fresh cache under `initialization`.
    private func snapshot(architecture: NetworkArchitecture, names: [String], weights: [[Float]], trainableCount: Int,
                          initialization: ModelInitRecord?) async throws -> AnalyzedNetworkSnapshot {
        let reference = try await AnalysisInitReferenceCache().reference(architecture: architecture, initialization: initialization)
        try reference.requireMatches(variableNames: names, trainableCount: trainableCount)
        return AnalyzedNetworkSnapshot(
            role: .champion, modelID: "20261213-1-STRT", architecture: architecture, names: names, weights: weights,
            trainableCount: trainableCount, trainingStep: 0, trainingStepSource: "test", takenAt: start,
            initReference: reference)
    }

    /// An untrained bf16 GUI build (seed 21) loaded the way Load as Float32
    /// loads it: an fp32 network holding the bf16 weights.
    private func bf16BuildLoadedAsFloat32() async throws
        -> (architecture: NetworkArchitecture, names: [String], weights: [[Float]], trainableCount: Int) {
        let bf16 = try Self.architecture(.bFloat16)
        let built = try await Self.offThePool { try ChessMPSNetwork(.randomWeights(initSeed: 21), arch: bf16).network }
        let exported = try await built.exportWeights()
        let fp32 = try bf16.withComputeDataType(.float32, tail: nil)
        let loaded = try await Self.offThePool { try ChessNetwork(arch: fp32, initialization: .overwrittenByLoad) }
        try await loaded.loadWeights(exported)
        let names = (loaded.trainableVariables + loaded.bnRunningStatsVariables).map { $0.operation.name }
        let weights = try await loaded.exportWeights()
        return (fp32, names, weights, loaded.trainableVariables.count)
    }

    /// Protects (analyzer coverage plan fix 12): an untrained bf16 model
    /// loaded as fp32 is at its init — every trainable exact with zero
    /// drift — because the reference is rebuilt in the recorded mint
    /// precision; its calibrated running statistics get init figures,
    /// flagged inexact. The same weights measured against an fp32 build do
    /// drift, so the precision is what makes the difference.
    /// Fails if: the reference is built in the analyzed precision again, or
    /// a calibrated statistic is called exact.
    func testAnUntrainedBF16ModelLoadedAsFloat32ShowsNoDrift() async throws {
        try requireMetal()
        let loaded = try await bf16BuildLoadedAsFloat32()
        let record = Self.initRecord(seed: 21, start: .calibratedWarmupOfThisBuild, precision: .bFloat16)
        let snapshot = try await self.snapshot(architecture: loaded.architecture, names: loaded.names, weights: loaded.weights,
                                          trainableCount: loaded.trainableCount, initialization: record)
        XCTAssertEqual(snapshot.initReference.basis, .modelInitSeed(21))
        XCTAssertEqual(snapshot.initReference.mintPrecision, .recorded(.bFloat16))
        XCTAssertEqual(snapshot.initReference.architecture, loaded.architecture, "the analyzed architecture, for the audit")
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        var runningStatistics = 0
        for variable in result.sections.flatMap(\.variables) {
            if variable.isRunningStatistic {
                runningStatistics += 1
                XCTAssertNotNil(variable.initL2Norm, variable.name)
                XCTAssertFalse(variable.initExact, variable.name)
                XCTAssertNil(variable.driftFromInit, variable.name)
            } else {
                XCTAssertTrue(variable.initExact, variable.name)
                XCTAssertEqual(try XCTUnwrap(variable.driftFromInit, variable.name), 0, variable.name)
            }
        }
        XCTAssertGreaterThan(runningStatistics, 0)
        for section in result.sections { XCTAssertTrue(section.initExact, section.sectionName) }

        let asIfFP32 = try await self.snapshot(
            architecture: loaded.architecture, names: loaded.names, weights: loaded.weights,
            trainableCount: loaded.trainableCount,
            initialization: Self.initRecord(seed: 21, start: .calibratedWarmupOfThisBuild, precision: .float32))
        let drifted = try NetworkWeightAnalyzer.run(snapshot: asIfFP32, modelLabel: asIfFP32.modelLabel)
            .sections.flatMap(\.variables).filter { ($0.driftFromInit ?? 0) > 0 }
        XCTAssertFalse(drifted.isEmpty, "an fp32 reference shows false drift on the rounded weights")
    }

    /// Protects: with the mint's precision unrecorded (a record before
    /// schema 8), a tensor the precision could have rounded is inexact and
    /// gets no drift, and only tensors no rounding changes stay exact.
    /// Fails if: an unrecorded precision is read as the analyzed one, so a
    /// drawn tensor is called exact.
    func testAnUnrecordedPrecisionMarksEveryRoundableTensorInexact() async throws {
        try requireMetal()
        let loaded = try await bf16BuildLoadedAsFloat32()
        let record = ModelInitRecord(initSeed: 21, scheme: WeightInitScheme.current, seedSource: .recorded(.entered))
        let snapshot = try await self.snapshot(architecture: loaded.architecture, names: loaded.names, weights: loaded.weights,
                                          trainableCount: loaded.trainableCount, initialization: record)
        let reference = snapshot.initReference
        XCTAssertEqual(reference.mintPrecision, .unrecorded)
        XCTAssertTrue(reference.basisDescription.contains("not recorded"), reference.basisDescription)
        var exact = 0
        var inexact = 0
        for name in loaded.names.prefix(loaded.trainableCount) {
            let initial = try XCTUnwrap(reference.initialValues[name], name)
            let roundable = !AnalysisInitReference.isUnchangedByEveryRounding(initial)
            XCTAssertEqual(reference.exactNames.contains(name), !roundable, name)
            if roundable { inexact += 1 } else { exact += 1 }
        }
        XCTAssertGreaterThan(exact, 0, "zero biases and unit γ are exact whatever the precision")
        XCTAssertGreaterThan(inexact, 0, "drawn weights could have been rounded")
        XCTAssertTrue(reference.exactNames.contains("stem_bn_gamma") || reference.exactNames.contains { $0.hasSuffix("_gamma") })
        XCTAssertFalse(reference.exactNames.contains("stem_conv_weights"))
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        for variable in result.sections.flatMap(\.variables) where variable.isRunningStatistic {
            XCTAssertNil(variable.initL2Norm, "no recorded start, no figure: \(variable.name)")
        }
    }

    /// Protects: a `unit` start gives every running statistic an exact init
    /// figure, so an untrained fresh trainer's statistics show zero drift.
    /// Fails if: `unit` is flagged inexact, or its values are not the
    /// builder's 0 / 1.
    func testAUnitStartGivesRunningStatisticsAnExactInitFigure() async throws {
        try requireMetal()
        let arch = try Self.architecture(.float32)
        let network = try await Self.offThePool {
            try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 3))
        }
        let names = (network.trainableVariables + network.bnRunningStatsVariables).map { $0.operation.name }
        let weights = try await network.exportWeights()
        let snapshot = try await self.snapshot(
            architecture: arch, names: names, weights: weights,
            trainableCount: network.trainableVariables.count,
            initialization: Self.initRecord(seed: 3, start: .unit, precision: .float32))
        XCTAssertEqual(snapshot.initReference.runningStatistics, .unit)
        let result = try NetworkWeightAnalyzer.run(snapshot: snapshot, modelLabel: snapshot.modelLabel)
        let statistics = result.sections.flatMap(\.variables).filter(\.isRunningStatistic)
        XCTAssertFalse(statistics.isEmpty)
        for variable in statistics {
            XCTAssertTrue(variable.initExact, variable.name)
            XCTAssertEqual(try XCTUnwrap(variable.driftFromInit, variable.name), 0, variable.name)
        }
    }

    /// Protects: with the mint's precision unrecorded, an Engram table stored
    /// `fp32` stays exact — no tower precision rounds it — while a table
    /// stored at the model's compute dtype is inexact like any drawn tensor.
    /// Fails if: the unrecorded-precision rule rounds tensors whose storage
    /// ignores the compute dtype, losing their exact drift.
    func testAnFP32StoredEngramTableStaysExactWithThePrecisionUnrecorded() async throws {
        try requireMetal()
        func branch(_ name: String, afterBlock: Int, storage: EngramStorage) -> EngramBranch {
            EngramBranch(
                name: name, featureSet: .patch3x3Square, insertion: .afterBlock(index: afterBlock),
                placement: .afterOutputNorm,
                hash: EngramHash(algorithm: .splitmix64BitSlice, seed: .stated(afterBlock == 0 ? 7 : 11),
                                 heads: [EngramHead(rows: 1 << 8, width: 4)]),
                tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard, gate: .keyValueDot,
                storage: storage)
        }
        var arch = try Self.architecture(.bFloat16)
        arch.engram = EngramConfiguration(branches: [branch("fixed", afterBlock: 0, storage: .fp32),
                                                     branch("tower", afterBlock: 1, storage: .modelComputeDtype)])
        try arch.validate()
        let engramArch = arch
        let network = try await Self.offThePool { try ChessNetwork(arch: engramArch, initialization: .seeded(initSeed: 9)) }
        let names = (network.trainableVariables + network.bnRunningStatsVariables).map { $0.operation.name }
        let weights = try await network.exportWeights()
        let snapshot = try await self.snapshot(
            architecture: arch, names: names, weights: weights, trainableCount: network.trainableVariables.count,
            initialization: ModelInitRecord(initSeed: 9, scheme: WeightInitScheme.current, seedSource: .recorded(.entered)))
        XCTAssertEqual(snapshot.initReference.mintPrecision, .unrecorded)
        let plan = arch.weightTensorPlan()
        let tableName: (String) throws -> String = { branchName in
            let planName = try XCTUnwrap(arch.engram?.branches.first { $0.name == branchName }).tableTensorName(head: 0)
            return names[try XCTUnwrap(plan.firstIndex { $0.name == planName })]
        }
        XCTAssertTrue(snapshot.initReference.exactNames.contains(try tableName("fixed")))
        XCTAssertFalse(snapshot.initReference.exactNames.contains(try tableName("tower")))
    }

    // MARK: - Engram analyzer

    /// Protects: the Engram analyzer rebuilds tables in the recorded mint
    /// precision; with it unrecorded, a table stored at the model's compute
    /// dtype in an fp32 file is unrecorded (it may hold a narrower mint's
    /// rounded draw, Load as Float32), and every case no widening can hide
    /// rebuilds as before.
    /// Fails if: an fp32 file of a bf16 mint is compared with the unrounded
    /// draw (false drift on untouched rows), or known starts stop rebuilding.
    func testTheEngramAnalyzerUsesTheRecordedMintPrecision() {
        let recorded = Self.initRecord(seed: 5, start: .calibratedWarmupOfThisBuild, precision: .bFloat16)
        XCTAssertEqual(EngramInitialValues.resolve(runInitialization: recorded, history: []),
                       .rebuildable(initSeed: 5, drawnUnder: .bFloat16))
        let unrecorded = ModelInitRecord(initSeed: 5, scheme: WeightInitScheme.current, seedSource: .recorded(.entered))
        XCTAssertEqual(EngramInitialValues.resolve(runInitialization: unrecorded, history: []), .rebuildable(initSeed: 5))

        let unknown = EngramTableInitialOrigin.drawn(initSeed: 5)
        guard case .unrecorded(let reason) = unknown.judged(storage: .modelComputeDtype, fileComputeDataType: .float32) else {
            return XCTFail("an unrecorded precision in an fp32 file must not rebuild a model-dtype table")
        }
        XCTAssertTrue(reason.contains("not recorded"), reason)
        XCTAssertEqual(unknown.judged(storage: .modelComputeDtype, fileComputeDataType: .bFloat16), unknown)
        XCTAssertEqual(unknown.judged(storage: .fp32, fileComputeDataType: .float32), unknown)
        let known = EngramTableInitialOrigin.drawn(initSeed: 5, drawnUnder: .bFloat16)
        XCTAssertEqual(known.judged(storage: .modelComputeDtype, fileComputeDataType: .float32), known)
        let none = EngramTableInitialOrigin.unrecorded(reason: "r")
        XCTAssertEqual(none.judged(storage: .modelComputeDtype, fileComputeDataType: .float32), none)
    }

    // MARK: - Totals behind the weights

    private typealias Totals = (step: Int?, games: Int?, positions: Int?, trainSec: Double?, wallSec: Double?)

    private static func json(_ value: Int?) -> String { value.map(String.init) ?? "null" }
    private static func json(_ value: Double?) -> String { value.map { "\($0)" } ?? "null" }

    /// A record whose own totals are `own` and whose ancestry is `ancestors`
    /// (oldest first), the rest from the session fixture.
    private static func record(own: Totals, history: String = "none",
                               ancestors: [(runID: String, leftBy: String, totals: Totals)] = []) throws -> LineageRecord {
        let runs = ancestors.map { ancestor in
            """
            {"architecture_at_departure":null,"initialization":{"recorded":true,"value":null},
             "left_at":{"content_sha256":null,"lineage_run_id":"\(ancestor.runID)","model_id":"\(ancestor.runID)-model",
              "segment_id":null,"trainer_completed_steps":null},
             "left_by":"\(ancestor.leftBy)","lineage_run_id":"\(ancestor.runID)","segments":[],
             "totals_at_departure":{"cum_games":\(json(ancestor.totals.games)),"cum_positions":\(json(ancestor.totals.positions)),
              "cum_train_step_sec":\(json(ancestor.totals.trainSec)),"cum_trainer_step":\(json(ancestor.totals.step)),
              "cum_wall_sec":\(json(ancestor.totals.wallSec))}}
            """
        }
        let ancestry = try JSONDecoder().decode(LineageRecord.Ancestry.self, from: Data(
            #"{"history_before_oldest_run":"\#(history)","runs":[\#(runs.joined(separator: ","))]}"#.utf8))
        let fixture = LineageRecord.sessionTestFixture
        return try LineageRecord(
            run: fixture.run, parent: fixture.parent,
            steps: LineageRecord.Steps(cumTrainerStep: own.step, segmentStartTrainerStep: 0, segmentLocalStep: 1),
            fed: LineageRecord.Fed(cumGames: own.games, cumPositions: own.positions, segmentGames: 0, segmentPositions: 0,
                                   corpus: nil),
            time: LineageRecord.Time(cumTrainStepSec: own.trainSec, cumWallSec: own.wallSec, segmentTrainStepSec: 0,
                                     segmentWallSec: 0),
            parameters: nil, configuration: .notTrained, runSeeds: .notTrained, build: fixture.build,
            invocation: fixture.invocation, device: fixture.device, rng: fixture.rng, segments: [],
            ancestry: ancestry, derivationHistory: [], modelNaming: fixture.modelNaming)
    }

    /// Protects: the app's totals behind the weights are the run's own plus
    /// each branched-from ancestor's totals at departure, never a derived-
    /// from ancestor's (a derive continues its source's totals), and the
    /// same numbers as `scripts/dcm_lineage.py` `weights_totals`
    /// (`test_weights_totals_sum_along_ancestry_and_stop_at_unrecorded`).
    /// Fails if: a derive is counted twice, an ancestor is skipped, or the
    /// Swift and Python rules diverge.
    func testWeightsTotalsAddBranchedFromRunsOnly() throws {
        let record = try Self.record(own: (50, 5, 500, 25.0, 30.0), ancestors: [
            ("A", "branch", (100, 10, 1000, 50.0, 60.0)),
            ("B", "derive", (7, 7, 7, 7.0, 7.0)),
            ("C", "branch", (1, 2, 3, 0.5, 0.25)),
        ])
        XCTAssertEqual(record.weightsTotals, .recorded(WeightsTotals.Totals(
            cumTrainerStep: 151, cumGames: 17, cumPositions: 1503, cumTrainStepSec: 75.5, cumWallSec: 90.25)))
        XCTAssertEqual(try Self.record(own: (7, 1, 70, 3.5, 4.0)).weightsTotals,
                       .recorded(WeightsTotals.Totals(cumTrainerStep: 7, cumGames: 1, cumPositions: 70,
                                                      cumTrainStepSec: 3.5, cumWallSec: 4.0)))
        // A derive ancestor's totals are never read, null or not.
        XCTAssertEqual(try Self.record(own: (7, 1, 70, 3.5, 4.0), ancestors: [("D", "derive", (nil, nil, nil, nil, nil))]).weightsTotals,
                       .recorded(WeightsTotals.Totals(cumTrainerStep: 7, cumGames: 1, cumPositions: 70,
                                                      cumTrainStepSec: 3.5, cumWallSec: 4.0)))
        let object = record.weightsTotals.jsonObject
        XCTAssertEqual(object["status"] as? String, "recorded")
        let totals = try XCTUnwrap(object["totals"] as? [String: Any])
        XCTAssertEqual(totals["cum_trainer_step"] as? Int, 151)
        XCTAssertEqual(totals["cum_wall_sec"] as? Double, 90.25)
    }

    /// Protects: any unrecorded part of the history gives no totals — never a
    /// partial sum — with the part named: a null own total, a null total of a
    /// branched-from ancestor, an unrecorded history before the oldest run, a
    /// schema-2 record (no ancestry) and a file without a record.
    /// Fails if: a partial sum is reported as the weights' totals.
    func testWeightsTotalsAreUnrecordedWhenAnyPartIsMissing() throws {
        func reason(_ totals: WeightsTotals) -> String? {
            if case .unrecorded(let reason) = totals { return reason }
            return nil
        }
        XCTAssertNotNil(reason(try Self.record(own: (50, nil, 500, 25.0, 30.0)).weightsTotals))
        let ancestorNull = try Self.record(own: (50, 5, 500, 25.0, 30.0), ancestors: [("A", "branch", (100, 10, 1000, nil, 60.0))])
        XCTAssertTrue(try XCTUnwrap(reason(ancestorNull.weightsTotals)).contains("cum_train_step_sec"))
        XCTAssertNotNil(reason(try Self.record(own: (50, 5, 500, 25.0, 30.0), history: "unrecorded").weightsTotals))
        for text in [LineageSchemaTwoFixtures.fatconv98ContStep6093, LineageSchemaTwoFixtures.segResumeCheckSeg1Step1000] {
            let schemaTwo = try LineageRecord.decode(jsonText: text)
            XCTAssertTrue(try XCTUnwrap(reason(schemaTwo.weightsTotals)).contains("schema-2"))
        }
        XCTAssertEqual(WeightsTotals.unrecorded(reason: "r").jsonObject["status"] as? String, "unrecorded")
    }

    /// Protects: totals read from a file that sum past Int.max are reported
    /// unrecorded with the overflowing total named, never a trap that takes
    /// `--describe-model` down.
    /// Fails if: the sum uses unchecked arithmetic.
    func testWeightsTotalsThatOverflowAreUnrecorded() throws {
        let record = try Self.record(own: (Int.max, 5, 500, 25.0, 30.0), ancestors: [("A", "branch", (1, 10, 1000, 50.0, 60.0))])
        guard case .unrecorded(let reason) = record.weightsTotals else {
            return XCTFail("an overflowing sum must be unrecorded, got \(record.weightsTotals)")
        }
        XCTAssertTrue(reason.contains("overflows"), reason)
        XCTAssertTrue(reason.contains("cum_trainer_step"), reason)
        let large = try Self.record(own: (Int.max - 1, 5, 500, 25.0, 30.0), ancestors: [("A", "branch", (1, 10, 1000, 50.0, 60.0))])
        XCTAssertEqual(large.weightsTotals, .recorded(WeightsTotals.Totals(
            cumTrainerStep: Int.max, cumGames: 15, cumPositions: 1500, cumTrainStepSec: 75.0, cumWallSec: 90.0)))
    }
}
