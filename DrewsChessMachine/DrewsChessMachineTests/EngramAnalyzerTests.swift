import XCTest
import Metal
@testable import DrewsChessMachine

/// The Engram snapshot analyzer (`--analyze-engram`, Engram plan phase 6
/// part 2) and the offline replay of the Engram health rules
/// (`--replay-health-log` reading `[ENGRAM]` lines).
///
/// Analyzer runs use tiny models (3 blocks × 32 channels, two small tables),
/// 32 test-set positions and two 16-puzzle test sets, written to and read
/// from a temporary folder through the real save and load paths.
final class EngramAnalyzerTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    private static func plainArchitecture(dataType: ComputeDataType) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if dataType != arch.computeDataType {
            arch = try arch.withComputeDataType(dataType, tail: dataType == .float32 ? nil : .mixedFinalProjection)
        }
        try arch.validate()
        return arch
    }

    private static func branch(valueInit: EngramValueInit = .standard, gate: EngramGate = .keyValueDot,
                               name: String = "engram0", afterBlock: Int = 0, seed: UInt64 = 7) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: .afterBlock(index: afterBlock), placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed,
                             heads: [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: valueInit, keyInit: .standard, gate: gate,
            storage: .modelComputeDtype)
    }

    private static func architecture(dataType: ComputeDataType, _ branches: EngramBranch...) throws -> NetworkArchitecture {
        var arch = try plainArchitecture(dataType: dataType)
        arch.engram = EngramConfiguration(branches: branches)
        try arch.validate()
        return arch
    }

    /// Two small test sets: the first 16 puzzles of each bundled set.
    private static let smallTestSets: [ProbeTestSet] = LichessProbeData.modelFileTestSets.map {
        ProbeTestSet(id: "\($0.id)-16", title: $0.title, description: $0.description,
                     fingerprintSHA256: "test subset", probes: Array($0.probes.prefix(16)))
    }

    private static let positions = EngramAnalysisPositions.testSets(smallTestSets, requested: 32)

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("engram-analyzer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }

    /// Saves `weights` as a model file whose lineage records `initSeed` and
    /// the architecture's precision (a schema-8 mint record, as `--new-model`
    /// writes), and loads it back.
    private static func savedAndLoaded(weights: [[Float]], arch: NetworkArchitecture, initSeed: UInt64,
                                       modelID: String, directory: URL) async throws -> (file: ModelCheckpointFile, path: String) {
        let date = Date(timeIntervalSince1970: 1_790_000_000)
        let lineage = try LineageTracker.mintRecord(
            pathKind: .newModel, argv: ["DrewsChessMachine", "--test"],
            initialization: ModelInitRecord(initSeed: initSeed, scheme: WeightInitScheme.current, seedSource: .recorded(.entered),
                                            runningStatisticsStart: .unrecorded,
                                            computeDataType: .recorded(arch.computeDataType)),
            naming: .unnamedWithoutPreset, at: date)
        let url = try await CheckpointManager.saveModel(
            weights: weights, modelID: modelID, createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "analyzer"),
            architecture: arch, lineage: lineage, testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest",
            at: date, modelsDirectory: directory)
        let file = try await runOffTheCooperativePool { try CheckpointManager.loadModelFile(at: url) }
        return (file, url.path)
    }

    // MARK: - Drift

    /// Protects: a freshly initialized model's tables equal the initial rows
    /// the analyzer rebuilds from the file's recorded init seed, bit for bit
    /// — every row "never moved", none moved in norm, zero distance — in a
    /// bf16 model, whose tables hold the draws narrowed to bf16.
    /// Fails if: the rebuild draws from another seed or tensor stream, skips
    /// the narrowing to the table's graph dtype, or the lineage's init seed
    /// is not the one read.
    func testAFreshModelHasNoDriftFromItsRebuiltInitialValues() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, Self.branch())
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 17)) }
        let saved = try await Self.savedAndLoaded(
            weights: try await network.exportWeights(), arch: arch, initSeed: 17, modelID: "20261203-1-ANLZ",
            directory: directory)
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: saved.file, path: saved.path, positions: Self.positions, testSets: Self.smallTestSets)
        XCTAssertEqual(report.initialValues, .rebuildable(initSeed: 17, drawnUnder: .bFloat16),
                       "the mint's recorded precision")
        for head in try XCTUnwrap(report.branches.first).heads {
            let drift = try XCTUnwrap(head.table.drift, "head \(head.head)")
            XCTAssertEqual(drift.neverMovedRows, head.table.rows, "head \(head.head)")
            XCTAssertEqual(drift.movedNormRows, 0, "head \(head.head)")
            XCTAssertEqual(drift.distance.max, 0, "head \(head.head)")
            XCTAssertTrue(drift.mostChanged.isEmpty, "head \(head.head)")
        }
    }

    /// Protects: an empty position sample (a corpus with no game to sample)
    /// on a gated model gives empty gate statistics — counts 0, every
    /// measure null — instead of failing for a gate tap that was never run.
    /// Fails if: the analyzer requires the tap whatever the sample size.
    func testAnEmptySampleOnAGatedModelGivesEmptyGateStatistics() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, Self.branch())
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 17)) }
        let saved = try await Self.savedAndLoaded(
            weights: try await network.exportWeights(), arch: arch, initSeed: 17, modelID: "20261204-1-ANLZ",
            directory: directory)
        let empty = EngramAnalysisPositions(source: .corpus(id: "empty", path: "/empty"), requested: 64, positions: [])
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: saved.file, path: saved.path, positions: empty, testSets: Self.smallTestSets)
        let gate = try XCTUnwrap(try XCTUnwrap(report.branches.first).gate, "a gated branch reports gate statistics")
        XCTAssertEqual(gate.overall.count, 0)
        XCTAssertNil(gate.overall.mean)
        XCTAssertNil(gate.fractionBelow)
    }

    /// Protects: after training steps the analyzer sees the rows the steps
    /// moved — fewer rows never moved, a positive distance, farthest-moved
    /// rows listed farthest first and each with its sample patterns — and
    /// the gate statistics of a trained model are finite and inside (0, 1).
    /// Fails if: drift is measured against the wrong rows, the ordering of
    /// the most-changed list breaks, or the gate taps are misread.
    func testTrainingStepsShowAsDriftAndTheGateStaysInsideZeroOne() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .float32, Self.branch())
        let trainer = try await runOffTheCooperativePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.1, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
                momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch,
                initialization: .seeded(initSeed: 3))
        }
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for _ in 0..<2 {
            _ = try await trainer.trainStep(replayBuffer: buffer, batchSize: RelativeGradientCapFixture.batchSize)
        }
        let saved = try await Self.savedAndLoaded(
            weights: try await trainer.network.exportWeights(), arch: arch, initSeed: 3, modelID: "20261203-2-ANLZ",
            directory: directory)
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: saved.file, path: saved.path, positions: Self.positions, testSets: Self.smallTestSets)
        let branch = try XCTUnwrap(report.branches.first)
        for head in branch.heads {
            let drift = try XCTUnwrap(head.table.drift)
            XCTAssertLessThan(drift.neverMovedRows, head.table.rows, "head \(head.head)")
            XCTAssertGreaterThan(try XCTUnwrap(drift.distance.max), 0, "head \(head.head)")
            XCTAssertFalse(drift.mostChanged.isEmpty, "head \(head.head)")
            XCTAssertEqual(drift.mostChanged.map(\.drift), drift.mostChanged.map(\.drift).sorted(by: >))
            XCTAssertEqual(head.collisions.requested.map(\.row), drift.mostChanged.map(\.row))
            XCTAssertEqual(head.collisions.lookups, Self.positions.count * 64)
        }
        let gate = try XCTUnwrap(branch.gate)
        XCTAssertEqual(gate.overall.count, Self.positions.count * 64)
        XCTAssertEqual(gate.overall.nonFinite, 0)
        XCTAssertGreaterThan(try XCTUnwrap(gate.overall.p10), 0)
        XCTAssertLessThan(try XCTUnwrap(gate.overall.max), 1)
        XCTAssertEqual(gate.byContent.reduce(0) { $0 + $1.distribution.count }, gate.overall.count)
        XCTAssertEqual(gate.byPhase.reduce(0) { $0 + $1.distribution.count }, gate.overall.count)
        XCTAssertEqual(branch.value.singularValues.count, 16, "min(32 channels, 2 × 8 joined width)")
        XCTAssertNotNil(branch.key)
    }

    /// Protects: a file whose initial values cannot be rebuilt says so with
    /// the reason, and the table analysis then measures no drift (nothing is
    /// guessed).
    /// Fails if: a file without a recorded init seed is given drift numbers.
    func testUnrecordedInitialValuesAreReportedAndDriftSkipped() throws {
        guard case .unrecorded(let legacy) = EngramInitialValues.resolve(nil) else {
            return XCTFail("a file without provenance is unrecorded")
        }
        XCTAssertTrue(legacy.contains("legacy"))
        let noLineage = ModelCheckpointFile.SafetensorsProvenance(
            contentSHA256: nil, lineage: .unrecorded(formatVersion: 6), derivationHistory: [])
        guard case .unrecorded(let reason) = EngramInitialValues.resolve(noLineage) else {
            return XCTFail("a file without a lineage record is unrecorded")
        }
        XCTAssertTrue(reason.contains("no lineage record"))
        let analysis = EngramTableAnalysis.analyze(values: [1, 0, 0, 2], rows: 2, width: 2, initial: nil, topRows: 20)
        XCTAssertNil(analysis.drift)
        XCTAssertEqual(analysis.norms.max, 2)
    }

    // MARK: - Ablation, JSON, refusal

    /// Protects: switching one branch's memory off zeroes that branch's value
    /// projection alone: on a model of two branches with distinct non-zero
    /// value projections, each branch's memory-off scores equal an
    /// independently built evaluation of the weights with only that
    /// projection zeroed, differ from the normal scores and from each other;
    /// and the JSON document has the documented shape and serializes.
    /// Fails if: the ablation is skipped (the off scores then equal the
    /// normal ones), zeroes another branch or every branch, or a documented
    /// key goes missing.
    func testEachBranchAblationZeroesThatBranchAloneAndTheJSONHasItsShape() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(
            dataType: .float32, Self.branch(name: "engram0", afterBlock: 0, seed: 7),
            Self.branch(name: "engram1", afterBlock: 1, seed: 11))
        let plan = arch.weightTensorPlan()
        let engram = try XCTUnwrap(arch.engram)
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 5)) }
        var weights = try await network.exportWeights()
        // Distinct, clearly non-zero value projections, so each branch adds
        // something of its own.
        let valueIndices = try engram.branches.map { branch in
            try XCTUnwrap(plan.firstIndex { $0.name == branch.valueTensorName })
        }
        for (branchIndex, valueIndex) in valueIndices.enumerated() {
            weights[valueIndex] = weights[valueIndex].indices.map {
                Float(($0 * (branchIndex + 3)) % 11 - 5) * 0.02 * Float(branchIndex + 1)
            }
        }
        let saved = try await Self.savedAndLoaded(
            weights: weights, arch: arch, initSeed: 5, modelID: "20261203-3-ANLZ", directory: directory)
        let report = try await EngramSnapshotAnalyzer.analyze(
            file: saved.file, path: saved.path, positions: Self.positions, testSets: Self.smallTestSets)
        XCTAssertEqual(report.ablations.map(\.branch), ["engram0", "engram1"])
        guard case .evaluated(let normal) = report.normal else { return XCTFail("the normal evaluation succeeds") }
        let evaluator = ModelTestSetEvaluator(testSets: Self.smallTestSets)
        var offSets: [[ModelTestSetResults.SetResult]] = []
        for (ablation, valueIndex) in zip(report.ablations, valueIndices) {
            var reference = Array(saved.file.weights.prefix(plan.count))
            reference[valueIndex] = [Float](repeating: 0, count: reference[valueIndex].count)
            guard case .evaluated(let expected) = await evaluator.evaluate(weights: reference, architecture: arch),
                  case .evaluated(let off) = ablation.memoryOff else {
                return XCTFail("both \(ablation.branch) evaluations succeed")
            }
            XCTAssertEqual(off.sets, expected.sets, ablation.branch)
            XCTAssertNotEqual(off.sets.map(\.nll), normal.sets.map(\.nll), "\(ablation.branch) off changes the scores")
            offSets.append(off.sets)
        }
        XCTAssertNotEqual(offSets[0].map(\.nll), offSets[1].map(\.nll), "each ablation is its own branch's")
        XCTAssertGreaterThan(try XCTUnwrap(report.branches.first).value.rankAboveOnePercent, 0)

        let document = EngramAnalyzerCLI.jsonDocument([report], options: EngramAnalyzerCLI.Options(modelPaths: [saved.path]))
        let data = try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])
        let parsed = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(parsed["schema"] as? Int, 1)
        let file = try XCTUnwrap((parsed["files"] as? [[String: Any]])?.first)
        for key in ["path", "model_id", "training_step", "positions", "initial_values", "branches", "test_sets"] {
            XCTAssertNotNil(file[key], key)
        }
        let branch = try XCTUnwrap((file["branches"] as? [[String: Any]])?.first)
        for key in ["name", "insertion", "gate_style", "heads", "value_projection", "key_projection", "gate"] {
            XCTAssertNotNil(branch[key], key)
        }
        let head = try XCTUnwrap((branch["heads"] as? [[String: Any]])?.first)
        for key in ["head", "rows", "width", "row_norm", "drift", "collisions"] {
            XCTAssertNotNil(head[key], key)
        }
        let testSets = try XCTUnwrap(file["test_sets"] as? [String: Any])
        let memoryOff = try XCTUnwrap(testSets["memory_off"] as? [[String: Any]])
        XCTAssertEqual(memoryOff.count, 2)
        let deltas = try XCTUnwrap(memoryOff.first?["delta"] as? [[String: Any]])
        XCTAssertEqual(deltas.count, Self.smallTestSets.count)
        for (delta, (set, off)) in zip(deltas, zip(normal.sets, offSets[0])) {
            // JSONSerialization's decimal text may move the last bit.
            XCTAssertEqual(try XCTUnwrap(delta["nll"] as? Double), off.nll - set.nll, accuracy: 1e-15)
        }
        XCTAssertFalse(report.textLines.isEmpty)
    }

    /// Protects: a model without Engram is refused with a message naming the
    /// file, before any analysis.
    /// Fails if: the analyzer accepts a plain model.
    func testANonEngramModelIsRefused() async throws {
        try requireMetal()
        let arch = try Self.plainArchitecture(dataType: .float32)
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 1)) }
        let file = ModelCheckpointFile(
            modelID: "20261203-4-PLAN", createdAtUnix: 0,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: ""),
            weights: try await network.exportWeights(), architecture: arch)
        do {
            _ = try await EngramSnapshotAnalyzer.analyze(file: file, path: "plain.safetensors", positions: Self.positions,
                                                         testSets: Self.smallTestSets)
            XCTFail("a plain model is refused")
        } catch let error as EngramSnapshotAnalyzer.AnalyzerError {
            XCTAssertTrue(error.description.contains("plain.safetensors is not an Engram model"), error.description)
        }
    }

    /// Protects: the command line's parse (files, flags once, values).
    /// Fails if: a flag is lost or a bad value accepted.
    func testOptionsParse() throws {
        let options = try EngramAnalyzerCLI.parseOptions(
            ["--analyze-engram", "a.safetensors", "b.safetensors", "--positions", "500", "--json-out", "out.json"])
        XCTAssertEqual(options.modelPaths, ["a.safetensors", "b.safetensors"])
        XCTAssertEqual(options.positions, 500)
        XCTAssertEqual(options.jsonOutPath, "out.json")
        XCTAssertNil(options.corpus)
        XCTAssertThrowsError(try EngramAnalyzerCLI.parseOptions(["--analyze-engram"]))
        XCTAssertThrowsError(try EngramAnalyzerCLI.parseOptions(["--analyze-engram", "a", "--positions", "0"]))
        XCTAssertThrowsError(try EngramAnalyzerCLI.parseOptions(["--analyze-engram", "a", "--bogus"]))
    }

    // MARK: - Pure parts

    /// Protects: the singular values of known matrices (tall and wide), the
    /// effective-rank measures, and a zero matrix.
    /// Fails if: the Jacobi rotation, the transpose for wide matrices or a
    /// rank measure is wrong.
    func testSingularValuesOfKnownMatrices() throws {
        // [[3, 0], [4, 5]]: AᵀA has eigenvalues 45 and 5.
        let a = try EngramSpectrum(rows: 2, columns: 2, values: [3, 0, 4, 5])
        XCTAssertEqual(a.singularValues[0], 45.0.squareRoot(), accuracy: 1e-12)
        XCTAssertEqual(a.singularValues[1], 5.0.squareRoot(), accuracy: 1e-12)
        // Wide: diag(1, 2) with a zero column.
        let b = try EngramSpectrum(rows: 2, columns: 3, values: [1, 0, 0, 0, 2, 0])
        XCTAssertEqual(b.singularValues.count, 2)
        XCTAssertEqual(b.singularValues[0], 2, accuracy: 1e-12)
        XCTAssertEqual(b.singularValues[1], 1, accuracy: 1e-12)
        // Equal singular values: effective rank n by both measures.
        let identity = try EngramSpectrum(rows: 3, columns: 3, values: [1, 0, 0, 0, 1, 0, 0, 0, 1])
        XCTAssertEqual(identity.entropyEffectiveRank, 3, accuracy: 1e-12)
        XCTAssertEqual(identity.rankAboveOnePercent, 3)
        // One dominant direction and one below 1% of it.
        let skewed = try EngramSpectrum(rows: 2, columns: 2, values: [1, 0, 0, 0.001])
        XCTAssertEqual(skewed.rankAboveOnePercent, 1)
        let zero = try EngramSpectrum(rows: 2, columns: 2, values: [0, 0, 0, 0])
        XCTAssertEqual(zero.entropyEffectiveRank, 0)
        XCTAssertEqual(zero.rankAboveOnePercent, 0)
        XCTAssertThrowsError(try EngramSpectrum(rows: 2, columns: 2, values: [1, .nan, 0, 1]))
        // Rank one (rows 1·, 2·, 3· of [4, 5, 6]): √(1+4+9)·√(16+25+36) =
        // √1078, then two numerically zero values. Before the rotation was
        // overflow-safe and noise columns were deflated, this never converged.
        let rankOne = try EngramSpectrum(rows: 3, columns: 3, values: [4, 5, 6, 8, 10, 12, 12, 15, 18])
        XCTAssertEqual(rankOne.singularValues[0], 1078.0.squareRoot(), accuracy: 1e-11)
        XCTAssertEqual(rankOne.singularValues[1], 0, accuracy: 1e-11)
        XCTAssertEqual(rankOne.singularValues[2], 0, accuracy: 1e-11)
        XCTAssertEqual(rankOne.rankAboveOnePercent, 1)
        let zero3 = try EngramSpectrum(rows: 3, columns: 3, values: [Float](repeating: 0, count: 9))
        XCTAssertEqual(zero3.singularValues, [0, 0, 0])
    }

    /// Protects: a non-finite α is counted and left out of every mean and
    /// fraction, a square with no finite α is `null`, and the JSON
    /// serializes.
    /// Fails if: one NaN gate value poisons a square mean or a fraction (the
    /// report then cannot be written as JSON).
    func testANonFiniteGateValueIsCountedAndTheReportStillSerializes() throws {
        var gates = [Float](repeating: 0.5, count: 2 * 64)
        gates[0] = .nan           // encoder square 0 of position 0 = plan a8
        gates[64] = .nan          // the same square of position 1: no finite value there
        gates[1] = .infinity
        gates[2] = 0.01           // below the closed level
        let codes = [UInt8](repeating: 0, count: 2 * 64)
        let statistics = EngramGateStatistics.build(gates: gates, squareCodes: codes, phases: [0, 0])
        XCTAssertEqual(statistics.overall.count, 128)
        XCTAssertEqual(statistics.overall.nonFinite, 3)
        XCTAssertEqual(try XCTUnwrap(statistics.fractionBelow), 1.0 / 125.0, accuracy: 1e-15)
        // Encoder square s is plan square (7 − s/8)·8 + s%8: 0 → 56 (a8), 2 → 58 (c8).
        XCTAssertNil(statistics.bySquare[56])
        XCTAssertEqual(try XCTUnwrap(statistics.bySquare[58]), (Double(Float(0.01)) + 0.5) / 2, accuracy: 1e-15)
        let data = try JSONSerialization.data(withJSONObject: statistics.jsonObject, options: [.sortedKeys])
        let parsed = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertTrue((parsed["by_square_mean"] as? [String: Any])?["a8"] is NSNull)

        let none = EngramGateStatistics.build(gates: [Float](repeating: .nan, count: 64),
                                              squareCodes: [UInt8](repeating: 0, count: 64), phases: [0])
        XCTAssertNil(none.fractionBelow)
        XCTAssertNoThrow(try JSONSerialization.data(withJSONObject: none.jsonObject))
    }

    /// Protects: the corpus sample's report names its random stream and
    /// derivation, and the stream is the named analyzer stream under the
    /// fixed seed.
    /// Fails if: the sample draws outside `DCMRandomStreams` or the report
    /// drops how to reproduce it.
    func testTheCorpusSampleRecordsItsNamedStream() {
        let positions = EngramAnalysisPositions(source: .corpus(id: "c", path: "/c"), requested: 1, positions: [])
        let object = positions.jsonObject
        XCTAssertEqual(object["sample_stream"] as? String, "analyzer.engram.position_sample")
        XCTAssertEqual(object["rng_stream_derivation"] as? String, DCMRandomStreams.derivationVersion)
        XCTAssertEqual(object["sample_seed"] as? String, String(EngramAnalysisPositions.positionSampleSeed))
        XCTAssertEqual(EngramAnalysisPositions.sampleStream.name, "analyzer.engram.position_sample")
    }

    /// Protects: the collision count of a hand-built sample — rows touched,
    /// distinct patterns, colliding rows and their lookups, the most-shared
    /// ordering, and requested rows (including one the sample never reached).
    /// Fails if: runs of (row, key) are miscounted or the ordering changes.
    func testCollisionCountingOnAHandBuiltSample() {
        let picture = EngramCollisionPicture.build(
            rows: [5, 9, 5, 7, 5, 7], keys: [10, 13, 10, 12, 11, 12], topRows: 2, patternsPerRow: 5,
            rowsOfInterest: [9, 42])
        XCTAssertEqual(picture.lookups, 6)
        XCTAssertEqual(picture.rowsTouched, 3)
        XCTAssertEqual(picture.distinctPatterns, 4)
        XCTAssertEqual(picture.collidingRows, 1)
        XCTAssertEqual(picture.lookupsInCollidingRows, 3)
        XCTAssertEqual(picture.mostShared.map(\.row), [5, 7])
        XCTAssertEqual(picture.mostShared[0].topPatterns.map(\.key), [10, 11])
        XCTAssertEqual(picture.mostShared[0].topPatterns.map(\.count), [2, 1])
        XCTAssertEqual(picture.requested.map(\.row), [9, 42])
        XCTAssertEqual(picture.requested.map(\.lookups), [1, 0])
    }

    /// Protects: a pattern key reads back as its centre square (mover's
    /// frame) and 3×3 window, at the board's middle and at a corner.
    /// Fails if: the slot order, the square naming or the off-board marking
    /// changes.
    func testPatternDecoding() {
        let planes = BoardEncoder.encode(.starting, encoding: .basic30)
        let codes = planes.withUnsafeBufferPointer { buffer -> EngramSquareCodes? in
            buffer.baseAddress.map { EngramSquareCodes(encodedPosition: $0) }
        }
        guard let codes else { return XCTFail("encoded planes have storage") }
        let e2 = EngramPatternText(key: EngramFeatureVariant.patch3x3Square.key(codes, square: 12))
        XCTAssertEqual(e2.centre, "e2")
        XCTAssertEqual(e2.window, ".../PPP/QKB")
        let a1 = EngramPatternText(key: EngramFeatureVariant.patch3x3Square.key(codes, square: 0))
        XCTAssertEqual(a1.centre, "a1")
        XCTAssertEqual(a1.window, "#PP/#RN/###")
    }

    // MARK: - Replay of [ENGRAM] lines

    private static func observation(configuration: EngramConfiguration, step: Int, contribution: Double, outOfRange: Int,
                                    tablesRead: Bool = true) -> EngramStepObservation {
        let window = EngramBranchWindowReading(
            branch: "engram0",
            heads: [EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 300, runDistinctRows: 512,
                                                        windowLookups: 2048, windowOutOfRangeLookups: outOfRange),
                    EngramBranchWindowReading.HeadUsage(rows: 512, windowDistinctRows: 256, runDistinctRows: 384,
                                                        windowLookups: 2048, windowOutOfRangeLookups: 0)],
            distinctPositions: EngramDistinctPositions(count: 32, reachedCap: false),
            gate: EngramBranchWindowReading.Gate(steps: 4, mean: 0.5, standardDeviation: 0.125, fractionBelow: 0.0625,
                                                 fractionAbove: 0.25, contributionRatio: contribution),
            gradientShare: EngramBranchWindowReading.GradientShare(share: 0.125, trainerStep: 1000))
        let tables = EngramBranchTableState(
            branch: "engram0",
            heads: [EngramRowNormSummary(rows: 1024, nonFiniteRows: 0, p50: 1.5, p99: 2.25, max: 3),
                    EngramRowNormSummary(rows: 512, nonFiniteRows: 1, p50: 0.5, p99: 1, max: nil)],
            valueWeightNorm: 0.75, keyWeightNorm: 1.25)
        return EngramStepObservation(trainerStep: step, configuration: configuration, windows: [window],
                                     tables: tablesRead ? [tables] : nil)
    }

    /// Protects: the one reader of the `[ENGRAM]` lines reads back exactly
    /// what the real writer (`EngramLog`) printed: the config line's heads,
    /// feature set and table init, and a step line's window and table
    /// readings (values chosen exact at the printed precision), with and
    /// without a table read.
    /// Fails if: the writer's format and the reader drift apart.
    func testTheReaderParsesLinesTheWriterProduced() throws {
        let arch = try Self.architecture(dataType: .float32, Self.branch())
        let engram = try XCTUnwrap(arch.engram)
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let configLine = try XCTUnwrap(EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true))).first)
        let config = try EngramLog.parseConfigLine(Substring(configLine), malformed: malformed)
        let branch = try XCTUnwrap(arch.engram?.branches.first)
        XCTAssertEqual(config, EngramLog.ParsedConfig(event: "run start replay", branch: "engram0", featureSet: .patch3x3Square,
                                                      heads: branch.heads, tableInit: branch.tableInit,
                                                      tableUpdate: .dense, tableMomentum: true))

        for tablesRead in [true, false] {
            let observation = Self.observation(configuration: engram, step: 1200, contribution: 0.25, outOfRange: 2,
                                               tablesRead: tablesRead)
            let line = try XCTUnwrap(EngramLog.stepLines(observation).first)
            let parsed = try EngramLog.parseStepLine(Substring(line), malformed: malformed)
            XCTAssertEqual(parsed.trainerStep, 1200)
            XCTAssertEqual(parsed.window, observation.branches[0].window, line)
            XCTAssertEqual(parsed.tables, observation.branches[0].tables, line)
        }
    }

    /// Protects: `--replay-health-log` replays the Engram rules from a log of
    /// writer-produced lines: out-of-table lookups raise
    /// `engram_index_anomaly` (critical), a contribution ratio above 1.0 over
    /// three step lines and ≥ 100 steps raises `engram_memory_dominant`, and
    /// a step line for a branch with no config line before it is refused.
    /// Fails if: the replay drops the lines, mis-groups a step's branches or
    /// judges them by the wrong configuration.
    func testReplayHealthLogFiresTheEngramRulesOnACraftedLog() throws {
        let arch = try Self.architecture(dataType: .float32, Self.branch())
        let engram = try XCTUnwrap(arch.engram)
        var lines = try EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        for step in [1000, 1050, 1100, 1150] {
            lines += EngramLog.stepLines(Self.observation(configuration: engram, step: step, contribution: 1.4,
                                                          outOfRange: step == 1150 ? 3 : 0))
        }
        let config = try TrainingHealthReplayCLI.config(for: TrainingHealthReplayCLI.Arguments(
            logPaths: ["crafted"], learningGraceSteps: 0, lrWarmupSteps: 0, segmentStepAsTrainerStep: false))
        let output = try TrainingHealthLogReplay.run(
            [TrainingHealthLogReplay.Source(name: "crafted.txt", text: lines.joined(separator: "\n"))],
            options: TrainingHealthLogReplay.Options(segmentStepAsTrainerStep: false, config: config))
        let raises = output.events.filter { $0.kind == .raise }
        XCTAssertTrue(raises.contains { $0.rule == .engramMemoryDominant && $0.severity == .warning },
                      output.lines.map(\.text).joined(separator: "\n"))
        XCTAssertTrue(raises.contains { $0.rule == .engramIndexAnomaly && $0.severity == .critical && $0.trainerStep == 1150 },
                      output.lines.map(\.text).joined(separator: "\n"))
        XCTAssertTrue(output.header.contains { $0.contains("4 [ENGRAM] step lines") })

        let orphan = EngramLog.stepLines(Self.observation(configuration: engram, step: 1000, contribution: 0.1, outOfRange: 0))
        XCTAssertThrowsError(try TrainingHealthLogReplay.run(
            [TrainingHealthLogReplay.Source(name: "orphan.txt", text: orphan.joined(separator: "\n"))],
            options: TrainingHealthLogReplay.Options(segmentStepAsTrainerStep: false, config: config)))
    }

    /// One branch's observation of the replay tests' heads (1024 and 512
    /// rows), with the values given.
    private static func branchObservation(
        name: String, contribution: Double = 0.25, gradientShare: Double = 0.125, valueNorm: Double = 0.75,
        heads: [EngramBranchWindowReading.HeadUsage]? = nil
    ) -> EngramStepObservation.Branch {
        let usage = heads ?? [
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 300, runDistinctRows: 512,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
            EngramBranchWindowReading.HeadUsage(rows: 512, windowDistinctRows: 256, runDistinctRows: 384,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
        ]
        // At most one distinct position per 64 lookups (one lookup per
        // square): the reader refuses a line claiming more.
        let positions = min(32, usage[0].windowLookups / 64)
        return EngramStepObservation.Branch(
            window: EngramBranchWindowReading(
                branch: name, heads: usage, distinctPositions: EngramDistinctPositions(count: positions, reachedCap: false),
                gate: EngramBranchWindowReading.Gate(steps: 4, mean: 0.5, standardDeviation: 0.125, fractionBelow: 0.0625,
                                                     fractionAbove: 0.25, contributionRatio: contribution),
                gradientShare: EngramBranchWindowReading.GradientShare(share: gradientShare, trainerStep: 1000)),
            tables: EngramBranchTableState(
                branch: name,
                heads: usage.map { EngramRowNormSummary(rows: $0.rows, nonFiniteRows: 0, p50: 1.5, p99: 2.25, max: 3) },
                valueWeightNorm: valueNorm, keyWeightNorm: 1.25),
            initialRowNormScales: usage.map { _ in 0.35 * 8.0.squareRoot() }, distinctKeysPerPosition: 64)
    }

    private static func replay(_ lines: [String]) throws -> TrainingHealthLogReplay.Output {
        let config = try TrainingHealthReplayCLI.config(for: TrainingHealthReplayCLI.Arguments(
            logPaths: ["crafted"], learningGraceSteps: 0, lrWarmupSteps: 0, segmentStepAsTrainerStep: false))
        return try TrainingHealthLogReplay.run(
            [TrainingHealthLogReplay.Source(name: "crafted.txt", text: lines.joined(separator: "\n"))],
            options: TrainingHealthLogReplay.Options(segmentStepAsTrainerStep: false, config: config))
    }

    /// Protects: a value a hair over a threshold and a single row of a
    /// 2²⁰-row head read back exactly — the writer prints round-trip values
    /// and integer counts — so `--replay-health-log` judges what the live
    /// rule judged: a contribution of 1.00004 over three lines and ≥ 100
    /// steps raises `engram_memory_dominant` offline as it does live.
    /// Fails if: a value is printed at a fixed precision again (1.00004 then
    /// reads as 1 and never raises) or the run's distinct rows are rebuilt
    /// from a rounded fraction (1/1,048,576 reads as 0).
    func testThresholdAdjacentValuesAndALargeHeadRoundTripExactly() throws {
        let wide = [EngramBranchWindowReading.HeadUsage(rows: 1 << 20, windowDistinctRows: 1, runDistinctRows: 1,
                                                        windowLookups: 64, windowOutOfRangeLookups: 0)]
        let branch = Self.branchObservation(name: "engram0", contribution: 1.00004, gradientShare: 0.30000000000000004,
                                            valueNorm: 1.0000000000000002e-4, heads: wide)
        let observation = EngramStepObservation(trainerStep: 1000, branches: [branch])
        let line = try XCTUnwrap(EngramLog.stepLines(observation).first)
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let parsed = try EngramLog.parseStepLine(Substring(line), malformed: malformed)
        XCTAssertEqual(parsed.window, branch.window, line)
        XCTAssertEqual(parsed.tables, branch.tables, line)
        XCTAssertTrue(line.contains("contrib=1.00004 "), line)
        XCTAssertTrue(line.contains("head0=used:0.0000/0.0000,distinct:1,since_start:1,rows:1048576,"), line)

        // Live and offline agree on the sustained raise just above 1.0.
        var arch = try Self.plainArchitecture(dataType: .float32)
        var wideBranch = Self.branch()
        wideBranch.featureSets[0].hash = EngramHash(algorithm: .splitmix64BitSlice, seed: 7, heads: [EngramHead(rows: 1 << 20, width: 8)])
        arch.engram = EngramConfiguration(branches: [wideBranch])
        try arch.validate()
        var lines = try EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        for step in [1000, 1050, 1100] {
            lines += EngramLog.stepLines(EngramStepObservation(trainerStep: step, branches: [branch]))
        }
        let output = try Self.replay(lines)
        XCTAssertTrue(output.events.contains { $0.rule == .engramMemoryDominant && $0.kind == .raise },
                      output.lines.map(\.text).joined(separator: "\n"))
    }

    /// Protects: a malformed `used:` fraction — `nan`, outside 0…1, or not
    /// the ratio of the counts beside it — is a malformed-line error naming
    /// the field, never a trap.
    /// Fails if: the reader converts the fraction unchecked again (`nan`
    /// trapped in `Int(...)`) or accepts a fraction the counts contradict.
    func testMalformedUsageFractionsAreRefusedWithAnError() throws {
        let line = try XCTUnwrap(EngramLog.stepLines(EngramStepObservation(
            trainerStep: 1000, branches: [Self.branchObservation(name: "engram0")])).first)
        let good = "used:0.2930/0.5000"
        XCTAssertTrue(line.contains(good), line)
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 7, reason: $0) }
        for bad in ["used:0.2930/nan", "used:nan/0.5000", "used:0.2930/1.5000", "used:0.2930/-0.0001",
                    "used:0.2000/0.5000"] {
            XCTAssertThrowsError(try EngramLog.parseStepLine(
                Substring(line.replacingOccurrences(of: good, with: bad)), malformed: malformed), bad) { error in
                guard case .malformedLine(let file, let number, let reason)? = error as? TrainingHealthLogReplayError else {
                    return XCTFail("\(bad): \(error)")
                }
                XCTAssertEqual(file, "test")
                XCTAssertEqual(number, 7)
                XCTAssertTrue(reason.contains("head0 used"), reason)
            }
        }
    }

    /// Protects: one step's lines for every configured branch are one
    /// evaluation even when other loggers' lines fall between them: two
    /// branches' gradient shares of 0.3 sum to 0.6 and, sustained, raise
    /// `engram_gradient_dominance` offline as live; a step missing a branch's
    /// line is reported and not evaluated.
    /// Fails if: an intervening line splits the group (each half then reads
    /// 0.3 and nothing raises), or a partial group is judged.
    func testInterleavedBranchLinesAreOneEvaluationAndAPartialStepIsReported() throws {
        let arch = try Self.architecture(
            dataType: .float32, Self.branch(name: "engram0", afterBlock: 0, seed: 7),
            Self.branch(name: "engram1", afterBlock: 1, seed: 11))
        var lines = try EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        XCTAssertEqual(lines.count, 2)
        for step in [1000, 1050, 1100] {
            let pair = EngramLog.stepLines(EngramStepObservation(trainerStep: step, branches: [
                Self.branchObservation(name: "engram0", gradientShare: 0.3),
                Self.branchObservation(name: "engram1", gradientShare: 0.3),
            ]))
            lines += [pair[0], "[ARENA] another logger's line between the branches", pair[1]]
        }
        lines += EngramLog.stepLines(EngramStepObservation(trainerStep: 1150, branches: [
            Self.branchObservation(name: "engram0", gradientShare: 0.3),
        ]))
        let output = try Self.replay(lines)
        let dominance = output.events.filter { $0.rule == .engramGradientDominance && $0.kind == .raise }
        XCTAssertEqual(dominance.map(\.trainerStep), [1100], output.lines.map(\.text).joined(separator: "\n"))
        XCTAssertEqual(dominance.first?.value, "tableGradSqShare=0.6000")
        XCTAssertTrue(output.header.contains {
            $0.contains("trainerStep=1150 lack branch(es) engram1") && $0.contains("not evaluated")
        }, output.header.joined(separator: "\n"))
    }

    /// Protects: a run start's `[ENGRAM] config` lines are one set however
    /// other loggers' lines fall between them, and a step's branch lines are
    /// one evaluation however other lines fall between those: with an
    /// unrelated line between the two branches' config lines and between
    /// each step's two branch lines, the two gradient shares of 0.3 sum to
    /// 0.6 and, sustained, raise `engram_gradient_dominance`.
    /// Fails if: an intervening line ends the config set (the second config
    /// line then starts a new set without the first branch, and the first
    /// branch's step line is refused for having no config).
    func testConfigLinesSplitByAnotherLoggersLineStayOneRunStart() throws {
        let arch = try Self.architecture(
            dataType: .float32, Self.branch(name: "engram0", afterBlock: 0, seed: 7),
            Self.branch(name: "engram1", afterBlock: 1, seed: 11))
        let configs = try EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        XCTAssertEqual(configs.count, 2)
        var lines = ["[RUN] path=replay", configs[0], "[MEM] another logger's line between the config lines", configs[1],
                     "[ARCH] and one more before the first step"]
        for step in [1000, 1050, 1100] {
            let pair = EngramLog.stepLines(EngramStepObservation(trainerStep: step, branches: [
                Self.branchObservation(name: "engram0", gradientShare: 0.3),
                Self.branchObservation(name: "engram1", gradientShare: 0.3),
            ]))
            lines += [pair[0], "[ARENA] another logger's line between the branches", pair[1]]
        }
        let output = try Self.replay(lines)
        let dominance = output.events.filter { $0.rule == .engramGradientDominance && $0.kind == .raise }
        XCTAssertEqual(dominance.map(\.trainerStep), [1100], output.lines.map(\.text).joined(separator: "\n"))
        XCTAssertEqual(dominance.first?.value, "tableGradSqShare=0.6000")

        // A second run start after a step line is a new set: its one branch
        // alone is then the whole run, so a step with only that branch is
        // evaluated, not reported as missing a branch.
        let single = try Self.architecture(dataType: .float32, Self.branch(name: "engram0", afterBlock: 0, seed: 7))
        lines += try EngramLog.configLines(
            architecture: single,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        lines += EngramLog.stepLines(EngramStepObservation(trainerStep: 1200, branches: [
            Self.branchObservation(name: "engram0", gradientShare: 0.1),
        ]))
        let rerun = try Self.replay(lines)
        XCTAssertFalse(rerun.header.contains { $0.contains("trainerStep=1200 lack") }, rerun.header.joined(separator: "\n"))
    }

    /// Protects: the config line prints the table init's std at round-trip
    /// `Float` precision, so rule 17's starting scale offline is the live
    /// one: a largest row norm a hair above 50 × the scale raises
    /// `engram_table_runaway` from the replayed log as it does live.
    /// Fails if: the std is printed at six significant digits again
    /// (0.123456789 reads back as 0.123457, the scale grows by 1.7e-6 and the
    /// hair-above norm reads as below the threshold).
    func testTheConfigInitStdRoundTripsAndJudgesTheRunawayBoundaryAsLive() throws {
        let std = Float(0.123456789)
        var branch = Self.branch()
        branch.tableInit = .normal(std: std)
        let arch = try Self.architecture(dataType: .float32, branch)
        let configs = try EngramLog.configLines(
            architecture: arch,
            event: .runStart(path: "replay", training: EngramTableTraining(lrMultiplier: 1, tableWeightDecay: false, tableUpdate: .dense, tableMomentum: true, valueProjectionWeightDecay: true, keyProjectionWeightDecay: true)))
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let configLine = try XCTUnwrap(configs.first)
        let parsed = try EngramLog.parseConfigLine(Substring(configLine), malformed: malformed)
        XCTAssertEqual(parsed.tableInit, .normal(std: std), configLine)

        let scale = Double(std) * 8.0.squareRoot()
        let maximum = TrainingHealthThresholds.engramTableRunawayRatio * scale * (1 + 1e-9)
        let usage = [
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 300, runDistinctRows: 512,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
            EngramBranchWindowReading.HeadUsage(rows: 512, windowDistinctRows: 256, runDistinctRows: 384,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
        ]
        let observed = EngramStepObservation.Branch(
            window: EngramBranchWindowReading(
                branch: "engram0", heads: usage, distinctPositions: EngramDistinctPositions(count: 32, reachedCap: false),
                gate: nil, gradientShare: nil),
            tables: EngramBranchTableState(
                branch: "engram0",
                heads: usage.map { EngramRowNormSummary(rows: $0.rows, nonFiniteRows: 0, p50: 1, p99: 2, max: maximum) },
                valueWeightNorm: 0.75, keyWeightNorm: 1.25),
            initialRowNormScales: [scale, scale], distinctKeysPerPosition: 64)
        var lines = configs
        for step in [1000, 1050, 1100] {
            lines += EngramLog.stepLines(EngramStepObservation(trainerStep: step, branches: [observed]))
        }

        var live = TrainingHealthEvaluator(valueFC1Applicability: .applies)
        let liveEvents = live.evaluate(TrainingHealthObservation(
            trainerStep: 1000, window: nil, layerHealth: nil,
            engram: EngramStepObservation(trainerStep: 1000, branches: [observed]),
            stamp: TrainingHealthTestSupport.stamp(), effectiveLearningRate: nil, effectiveMomentum: nil),
            config: try TrainingHealthTestSupport.config(learningGraceSteps: 0, lrWarmupSteps: 0)).events
        XCTAssertTrue(liveEvents.contains { $0.rule == .engramTableRunaway && $0.kind == .raise }, "\(liveEvents)")
        let output = try Self.replay(lines)
        XCTAssertTrue(output.events.contains { $0.rule == .engramTableRunaway && $0.kind == .raise },
                      output.lines.map(\.text).joined(separator: "\n"))
    }

    /// Protects: a corpus sample draws each game's ply from the named
    /// analyzer stream under the fixed seed: every sampled position is the
    /// one reached by replaying that game to the ply the stream gives, game
    /// by game in corpus order.
    /// Fails if: the sample draws from another generator or stream (the
    /// metadata alone would still name the stream), skips a draw, or replays
    /// to another ply.
    func testTheCorpusSampleReplaysEachGameToThePlyTheNamedStreamDraws() throws {
        let root = try temporaryDirectory()
        var games: [GameRecord] = []
        var lcg: UInt64 = 0x5EED_0000_0000_0001
        for gameIndex in 0..<12 {
            var state = GameState.starting
            var moves: [ChessMove] = []
            while moves.count < 14 + gameIndex * 3 {
                let legal = MoveGenerator.legalMoves(for: state)
                if legal.isEmpty { break }
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                let move = legal[Int((lcg >> 33) % UInt64(legal.count))]
                moves.append(move)
                state = MoveGenerator.applyMove(move, to: state)
            }
            games.append(GameRecord(moves: moves, outcome: .draw, terminationReason: .maxPlies))
        }
        let corpus = try GameCorpus.create(name: "engram-sample", comment: "EngramAnalyzerTests",
                                           shardSoftLimitBytes: 4096, parentDirectory: root)
        try corpus.beginSource(kind: "selfPlay")
        for game in games { try corpus.append(game) }
        try corpus.seal()

        let sample = try EngramAnalysisPositions.corpus(directory: corpus.directory, requested: games.count)
        XCTAssertEqual(sample.count, games.count)
        // A request far above the corpus (`--positions` is a ceiling, not a
        // size) samples what the corpus holds instead of trapping on a
        // reservation.
        XCTAssertEqual(try EngramAnalysisPositions.corpus(directory: corpus.directory, requested: Int.max).count,
                       games.count)
        var random = DCMRandomStreams(masterSeed: EngramAnalysisPositions.positionSampleSeed)
            .generator(DCMStream.engramAnalyzerPositionSample)
        var plies: [Int] = []
        for (index, game) in games.enumerated() {
            let ply = random.nextBounded(game.moves.count)
            plies.append(ply)
            let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
            for move in game.moves.prefix(ply) { try engine.applyMoveAndAdvance(move) }
            let expected = BoardEncoder.encode(engine.state, history: engine.recentStates, encoding: .basic30)
            XCTAssertEqual(sample.encoded(index..<(index + 1), .basic30), expected, "game \(index) at ply \(ply)")
        }
        XCTAssertGreaterThan(Set(plies).count, games.count / 2, "the plies vary: \(plies)")
    }

    /// Protects (A3): counts no window can hold are malformed-line errors
    /// naming the file and line, never a trap: distinct positions above
    /// lookups / 64 (`positions=Int.max` with positive lookups trapped at
    /// positions × 64), a head's distinct rows or out-of-table lookups above
    /// the window's lookups, per-head oob counts whose sum overflows, and more non-finite rows than rows.
    /// Fails if: the reader accepts such a line (the rule then multiplies or
    /// sums past `Int.max`).
    func testImpossibleCountsAreMalformedLinesNotTraps() throws {
        let heads = [
            EngramBranchWindowReading.HeadUsage(rows: 1024, windowDistinctRows: 300, runDistinctRows: 512,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
            EngramBranchWindowReading.HeadUsage(rows: 512, windowDistinctRows: 256, runDistinctRows: 384,
                                                windowLookups: 2048, windowOutOfRangeLookups: 0),
        ]
        let line = try XCTUnwrap(EngramLog.stepLines(EngramStepObservation(
            trainerStep: 1000, branches: [Self.branchObservation(name: "engram0", heads: heads)])).first)
        XCTAssertTrue(line.contains(" lookups=2048 positions=32 "), line)
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "crafted.txt", line: 9, reason: $0) }
        XCTAssertNoThrow(try EngramLog.parseStepLine(Substring(line), malformed: malformed))
        let huge = String(Int.max)
        let cases: [(String, String, String)] = [
            ("positions=Int.max", " positions=32 ", " positions=\(huge) "),
            ("positions above lookups/64", " positions=32 ", " positions=33 "),
            // Consistent with its own rows and fractions; only the lookups
            // make it impossible.
            ("distinct above lookups", "used:0.2930/0.5000,distinct:300,since_start:512,rows:1024",
             "used:0.5002/0.5002,distinct:2049,since_start:2049,rows:4096"),
        ]
        for (label, old, new) in cases {
            XCTAssertTrue(line.contains(old), "\(label): \(line)")
            let bad = line.replacingOccurrences(of: old, with: new)
            XCTAssertThrowsError(try EngramLog.parseStepLine(Substring(bad), malformed: malformed), label) { error in
                guard case .malformedLine(let file, let number, _)? = error as? TrainingHealthLogReplayError else {
                    return XCTFail("\(label): \(error)")
                }
                XCTAssertEqual(file, "crafted.txt", label)
                XCTAssertEqual(number, 9, label)
            }
        }
        // oob above lookups, and two heads' oob counts summing past Int.max
        // with lookups large enough for each alone.
        let bigLookups = String(Int.max)
        let oobLine = line.replacingOccurrences(of: " lookups=2048 ", with: " lookups=\(bigLookups) ")
            .replacingOccurrences(of: "oob:0", with: "oob:\(Int.max - 1)")
        XCTAssertThrowsError(try EngramLog.parseStepLine(Substring(oobLine), malformed: malformed), "oob sum") { error in
            guard case .malformedLine(_, _, let reason)? = error as? TrainingHealthLogReplayError else {
                return XCTFail("oob sum: \(error)")
            }
            XCTAssertTrue(reason.contains("oob"), reason)
        }
        // A head with more non-finite rows than rows.
        XCTAssertTrue(line.contains("nonfinite:0"), line)
        let nonFiniteAboveRows = line.replacingOccurrences(of: "nonfinite:0", with: "nonfinite:1025")
        XCTAssertThrowsError(try EngramLog.parseStepLine(Substring(nonFiniteAboveRows), malformed: malformed),
                             "nonfinite > rows") { error in
            guard case .malformedLine(_, _, let reason)? = error as? TrainingHealthLogReplayError else {
                return XCTFail("nonfinite > rows: \(error)")
            }
            XCTAssertTrue(reason.contains("nonfinite"), reason)
        }
        let aboveLookups = line.replacingOccurrences(of: "oob:0", with: "oob:2049")
        XCTAssertThrowsError(try EngramLog.parseStepLine(Substring(aboveLookups), malformed: malformed), "oob > lookups")
        // The live bound saturates instead of trapping.
        XCTAssertEqual(EngramDistinctPositions(count: Int.max, reachedCap: false).keyBound, Int.max)
    }

    /// Protects: `--replay-health-log` still reads step lines written before
    /// 2026-12-04 — `grad_share=mean:…,max:…,steps:…` (a window mean; read
    /// as the share the rule judged, with no step) and the head's `run:`
    /// count (now `since_start:`, same meaning) — and reads the new
    /// `share:…,step:…` form, including a share with no step (`step:--`).
    /// Fails if: older logs stop replaying, or the new field's step is lost.
    func testTheReaderReadsTheOldAndNewShareAndStartCountForms() throws {
        let malformed: (String) -> TrainingHealthLogReplayError = { .malformedLine(file: "test", line: 1, reason: $0) }
        let line = try XCTUnwrap(EngramLog.stepLines(EngramStepObservation(
            trainerStep: 1000, branches: [Self.branchObservation(name: "engram0", gradientShare: 0.125)])).first)
        XCTAssertTrue(line.contains(" grad_share=share:0.125,step:1000 "), line)
        XCTAssertEqual(try EngramLog.parseStepLine(Substring(line), malformed: malformed).window.gradientShare,
                       EngramBranchWindowReading.GradientShare(share: 0.125, trainerStep: 1000))

        let legacy = line
            .replacingOccurrences(of: " grad_share=share:0.125,step:1000 ", with: " grad_share=mean:0.25,max:0.5,steps:50 ")
            .replacingOccurrences(of: ",since_start:", with: ",run:")
        XCTAssertFalse(legacy.contains("since_start"), legacy)
        let parsed = try EngramLog.parseStepLine(Substring(legacy), malformed: malformed)
        XCTAssertEqual(parsed.window.gradientShare, EngramBranchWindowReading.GradientShare(share: 0.25, trainerStep: nil))
        XCTAssertEqual(parsed.window.heads.map(\.runDistinctRows), [512, 384])

        let noStep = line.replacingOccurrences(of: "step:1000 ", with: "step:-- ")
        XCTAssertEqual(try EngramLog.parseStepLine(Substring(noStep), malformed: malformed).window.gradientShare,
                       EngramBranchWindowReading.GradientShare(share: 0.125, trainerStep: nil))
    }

    // MARK: - Grafted lineages

    /// A plain bf16 model file with seeded weights, as a graft's source.
    private static func plainSourceFile(directory: URL) async throws -> URL {
        let arch = try plainArchitecture(dataType: .bFloat16)
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 13)) }
        let data = try SafetensorsModelIO.encode(
            modelID: "20261204-6-PLAN", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "graft source"),
            weights: try await network.exportWeights(), architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let url = directory.appendingPathComponent("plain-source.safetensors")
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }

    /// `source` grafted onto `target` under `initSeed` (the production graft
    /// engine, `--derive-model --graft-to`), written next to it.
    private static func graftFile(source: URL, onto target: NetworkArchitecture, initSeed: UInt64,
                                  modelID: String, directory: URL) async throws -> URL {
        let sourceData = try Data(contentsOf: source)
        let result = try await runOffTheCooperativePool {
            let fresh = try GraftFreshTarget.build(architecture: target, initSeed: initSeed)
            return try ModelDerivation.graft(
                sourceData: sourceData, sourceName: source.lastPathComponent, fresh: fresh, targetLabel: "target",
                targetPreset: nil, map: .empty, initSeedOrigin: .entered, newModelID: modelID,
                createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)
        }
        let url = directory.appendingPathComponent("\(modelID).safetensors")
        try result.data.write(to: url, options: .withoutOverwriting)
        return url
    }

    private static func analyze(_ url: URL) async throws -> EngramFileReport {
        let file = try await runOffTheCooperativePool { try CheckpointManager.loadModelFile(at: url) }
        return try await EngramSnapshotAnalyzer.analyze(
            file: file, path: url.path, positions: positions, testSets: smallTestSets)
    }

    /// Protects: a graft's tables are rebuilt from the graft operation's init
    /// seed (its lineage has no `rng.init_seed`): the graft itself shows no
    /// drift, and a checkpoint trained from it by the real corpus-replay
    /// runner — whose record carries the graft in `derivation_history` —
    /// shows the rows its batches moved and only those.
    /// Fails if: a grafted lineage is reported unrecorded again, the rebuild
    /// uses another seed or draw than the graft's, or the descendant loses
    /// the graft record.
    @MainActor
    func testAGraftAndItsTrainedDescendantMeasureDriftFromTheGraftsSeed() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let target = try Self.architecture(dataType: .bFloat16, Self.branch())
        let grafted = try await Self.graftFile(
            source: try await Self.plainSourceFile(directory: directory), onto: target, initSeed: 21,
            modelID: "20261204-7-GRFT", directory: directory)

        let graftReport = try await Self.analyze(grafted)
        guard case .graft(let tables) = graftReport.initialValues else {
            return XCTFail("a graft's lineage resolves through its graft record, got \(graftReport.initialValues)")
        }
        XCTAssertEqual(tables.initSeed, 21)
        XCTAssertEqual(tables.graftModelID, "20261204-7-GRFT")
        for head in try XCTUnwrap(graftReport.branches.first).heads {
            XCTAssertEqual(head.initialOrigin, .drawn(initSeed: 21), "head \(head.head)")
            let drift = try XCTUnwrap(head.table.drift, "head \(head.head)")
            XCTAssertEqual(drift.neverMovedRows, head.table.rows, "an untrained graft: head \(head.head)")
            XCTAssertEqual(drift.distance.max, 0, "head \(head.head)")
        }

        // Two real corpus-replay steps from the graft (no warmup, a large LR,
        // so the bf16 tables visibly move).
        let corpus = try ResumeEquivalenceTests.writeCorpus(in: directory)
        let trained = directory.appendingPathComponent("trained.safetensors")
        _ = try await CorpusReplayRunner.runReplay(
            config: CorpusReplayConfig(
                corpusDirectories: [corpus], stepLimit: 2, epochs: nil, startModelPath: grafted.path,
                presetName: nil, startShard: nil, startGameIndex: nil, resumeExact: false, acceptInexact: [],
                outModelPath: trained.path, overwriteOutModel: false, runModelID: "20261204-8-TRND", output: nil,
                runRandomSeed: RunRandomSeed.resolve(
                    mode: .seeded, configuredSeed: 0x6A, commandLineSeed: nil,
                    drawSeed: { preconditionFailure("a seeded run never draws its seed") })),
            params: try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: [
                TrainingBatchSize.id: .int(32),
                ReplayBufferCapacity.id: .int(2000),
                ReplayBufferMinPositionsBeforeTraining.id: .int(500),
                KLProbeInterval.id: .int(0),
                BatchStatsInterval.id: .int(0),
                LRCycleEnabled.id: .bool(false),
                LRWarmupSteps.id: .int(0),
                LearningRate.id: .double(0.1),
            ])),
            abort: ReplayAbortFlag())
        let trainedReport = try await Self.analyze(trained)
        guard case .graft(let carried) = trainedReport.initialValues else {
            return XCTFail("the trained descendant carries the graft record, got \(trainedReport.initialValues)")
        }
        XCTAssertEqual(carried.initSeed, 21)
        for head in try XCTUnwrap(trainedReport.branches.first).heads {
            XCTAssertEqual(head.initialOrigin, .drawn(initSeed: 21), "head \(head.head)")
            let drift = try XCTUnwrap(head.table.drift, "head \(head.head)")
            XCTAssertLessThan(drift.neverMovedRows, head.table.rows, "two steps moved rows: head \(head.head)")
            XCTAssertGreaterThan(drift.neverMovedRows, 0, "rows no batch looked up stayed: head \(head.head)")
        }
    }

    /// Protects: a table the graft copied from its source is not rebuilt from
    /// the graft's seed — it started as the source lineage's — and says so.
    /// Fails if: a copied table is compared with rows the graft never drew.
    func testAGraftsCopiedTableIsUnrecordedWithTheReason() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, Self.branch())
        let network = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 5)) }
        let source = directory.appendingPathComponent("engram-source.safetensors")
        try SafetensorsModelIO.encode(
            modelID: "20261204-9-ESRC", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "graft source"),
            weights: try await network.exportWeights(), architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
            .write(to: source, options: .withoutOverwriting)
        let grafted = try await Self.graftFile(source: source, onto: arch, initSeed: 22,
                                               modelID: "20261204-10-GRFT", directory: directory)
        let report = try await Self.analyze(grafted)
        for head in try XCTUnwrap(report.branches.first).heads {
            guard case .unrecorded(let reason) = head.initialOrigin else {
                return XCTFail("a copied table is not rebuilt from the graft's seed: head \(head.head)")
            }
            XCTAssertTrue(reason.contains("copied") && reason.contains("20261204-9-ESRC"), reason)
            XCTAssertNil(head.table.drift)
        }
    }

    /// Protects: after the graft, a derive that rewrote a table or changed
    /// what its stored values are (the compute dtype for a table stored at
    /// the model's dtype, the branch, every field) leaves that table
    /// unrecorded; one that changed an unrelated field does not, and a
    /// compute-dtype change does not touch an `fp32`-stored table (its bytes
    /// and draw precision are unchanged). The newest graft is the one that
    /// counts.
    /// Fails if: a later precision change or rewrite is ignored and drift is
    /// measured against rows the table no longer started from.
    func testLaterDerivesAfterTheGraftDecidePerTable() {
        func operation(_ name: String, fields: [String] = [], rewritten: [String] = []) -> ModelDerivation.OperationRecord {
            ModelDerivation.OperationRecord(operation: name, arguments: [:], changedArchitectureFields: fields,
                                            rewrittenTensors: rewritten)
        }
        func record(_ modelID: String, _ operations: [ModelDerivation.OperationRecord]) -> ModelDerivation.DerivationRecord {
            ModelDerivation.DerivationRecord(modelID: modelID, parentModelID: "parent-of-\(modelID)", sourceFile: "s",
                                             sourceSHA256: "0", sourceFormatVersion: 13, createdAtUnix: 0, build: "test",
                                             operations: operations)
        }
        func graft(seed: String) -> ModelDerivation.OperationRecord {
            var op = operation(ModelDerivation.graftOperationName, fields: ["*"], rewritten: ["t0", "t1"])
            op.initSeed = seed
            op.initRuleVersion = WeightInitScheme.current
            op.perTensorInit = ["t0": "drawn", "t1": "drawn"]
            op.copiedTensors = ["old -> t2"]
            return op
        }
        func origins(_ history: [ModelDerivation.DerivationRecord],
                     storage: EngramStorage = .modelComputeDtype) -> [EngramTableInitialOrigin] {
            let resolved = EngramGraftedTables.resolve(history: history)
            return ["t0", "t1", "t2"].map { resolved.origin(ofTable: $0, storage: storage) }
        }
        let unrelated = origins([record("g1", [graft(seed: "1")]),
                                 record("d1", [operation("set-value-head-draw-prior", fields: ["value_head_draw_prior"])]),
                                 record("g2", [graft(seed: "2")])])
        XCTAssertEqual(unrelated[0], .drawn(initSeed: 2), "the newest graft's seed")
        XCTAssertEqual(unrelated[1], .drawn(initSeed: 2))
        guard case .unrecorded(let copied) = unrelated[2] else { return XCTFail("a copied table") }
        XCTAssertTrue(copied.contains("old") && copied.contains("parent-of-g2"), copied)

        let precisionHistory = [record("g1", [graft(seed: "1")]),
                                record("d1", [operation("set-compute-dtype",
                                                        fields: [NetworkArchitecture.CodingKeys.computeDataType.rawValue,
                                                                 NetworkArchitecture.CodingKeys.policyTailPrecision.rawValue])])]
        let precision = origins(precisionHistory)
        guard case .unrecorded(let reason) = precision[0] else { return XCTFail("a later precision change") }
        XCTAssertTrue(reason.contains("set-compute-dtype"), reason)
        XCTAssertEqual(origins(precisionHistory, storage: .fp32)[0], .drawn(initSeed: 1),
                       "an fp32-stored table keeps its draw precision across a tower dtype change")
        let branchChanged = origins([record("g1", [graft(seed: "1")]),
                                     record("d1", [operation("x", fields: [NetworkArchitecture.CodingKeys.engram.rawValue])])],
                                    storage: .fp32)
        guard case .unrecorded = branchChanged[0] else { return XCTFail("a later branch change, whatever the storage") }

        let rewrite = origins([record("g1", [graft(seed: "1"), operation("rewrite", rewritten: ["t1"])])])
        XCTAssertEqual(rewrite[0], .drawn(initSeed: 1), "a rewrite of another tensor in the same record")
        guard case .unrecorded(let rewritten) = rewrite[1] else { return XCTFail("a rewritten table") }
        XCTAssertTrue(rewritten.contains("rewrote"), rewritten)

        guard case .unrecorded(let none) = EngramGraftedTables.resolve(history: [record("d1", [operation("x")])]) else {
            return XCTFail("no graft and no init seed is unrecorded")
        }
        XCTAssertTrue(none.contains("no graft"), none)
    }
}
