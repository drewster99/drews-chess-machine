import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// Engram models on disk and in memory (`documentation/plans-active/ENGRAM_MEMORY_PLAN.md`,
/// phase 5): model files, trainer files with table velocity and sessions
/// round-trip bit for bit in every table storage dtype and reload into
/// networks that compute exactly what the saved ones did; `--describe-model`
/// reports the layout of a real file; test sets evaluate an Engram model on
/// save; a graft adds a branch to a trained plain model without changing its
/// outputs; pre-Engram (v12) files load unchanged; and a table's weight-load,
/// master-load and velocity-load staging arrays live only for their load.
///
/// Every file goes to a temporary folder removed at teardown. Synchronous
/// network and trainer builds, file reads and grafts run off the cooperative
/// pool (`offThePool`).
final class EngramPersistenceTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// The current preset cut down to 3 blocks of 32 channels, in `dataType`
    /// (bf16 keeps the preset's tail).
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

    private static func branch(
        name: String = "engram0",
        insertion: EngramInsertion = .afterBlock(index: 0),
        heads: [EngramHead] = [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)],
        seed: UInt64 = 7,
        tableInit: EngramTableInit = .normal(std: 0.35),
        valueInit: EngramValueInit = .standard,
        storage: EngramStorage = .modelComputeDtype
    ) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: heads),
            tableInit: tableInit, valueInit: valueInit, keyInit: .standard, gate: .keyValueDot, storage: storage)
    }

    private static func architecture(dataType: ComputeDataType, _ branches: [EngramBranch]) throws -> NetworkArchitecture {
        var arch = try plainArchitecture(dataType: dataType)
        arch.engram = EngramConfiguration(branches: branches)
        try arch.validate()
        return arch
    }

    /// The table storage cases: fp32, bf16 and fp16 models with model-dtype
    /// tables, and an fp32-stored table in a bf16 model.
    private static func storageCases() throws -> [(label: String, arch: NetworkArchitecture)] {
        [("fp32 model", try architecture(dataType: .float32, [branch()])),
         ("bf16 model", try architecture(dataType: .bFloat16, [branch()])),
         ("fp16 model", try architecture(dataType: .float16, [branch()])),
         ("bf16 model, fp32 table", try architecture(dataType: .bFloat16, [branch(storage: .fp32)]))]
    }

    /// `work` on a GCD queue, resumed through a continuation. Building a
    /// network or trainer, reading or decoding a model file and grafting are
    /// long synchronous work (Metal setup, GPU waits, file I/O), which must
    /// not hold a cooperative-pool thread.
    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result { try work() })
            }
        }
    }

    /// `weights` with every BatchNorm parameter and running statistic made
    /// different per channel (γ, β and mean around their usual ranges,
    /// variance positive), as training leaves them. A freshly built network
    /// has γ = 1, β = 0, mean 0, variance 1 everywhere, which a copy that
    /// reset them would reproduce.
    private static func weightsWithDistinctBatchNormParameters(_ weights: [[Float]],
                                                               plan: [WeightTensorSpec]) -> [[Float]] {
        var generator = DCMRandom(seed: 77)
        return zip(weights, plan).map { values, spec in
            let draw = { (low: Float, high: Float) in
                values.indices.map { _ in Float.random(in: low...high, using: &generator) }
            }
            switch spec.kind {
            case .bnAffine:
                return spec.name.hasSuffix(".weight") ? draw(0.5, 1.5) : draw(-0.5, 0.5)
            case .bnRunningStat:
                return spec.name.hasSuffix(".running_var") ? draw(0.25, 2.0) : draw(-0.75, 0.75)
            case .conv, .linear, .bias, .scalar, .embeddingTable:
                return values
            }
        }
    }

    /// The device's allocation for this process once it stops changing:
    /// read every 20 ms until five reads in a row agree (at most 2 s).
    ///
    /// Why: Metal releases a completed command buffer's resources — a load's
    /// per-load staging array among them — on its own completion thread, a
    /// moment after `waitUntilCompleted` returns and after the Swift
    /// references are gone. A reading taken right after a load can therefore
    /// still count a staging array that is already on its way out (measured:
    /// see the staging test). Waiting for the value to settle measures what
    /// an object keeps, not what is still being released; it never hides a
    /// kept array, which does not go away however long the wait. It does not
    /// stop at any limit, so it cannot "wait until the test passes".
    private static func settledAllocation(of device: any MTLDevice) async throws -> Int {
        var last = device.currentAllocatedSize
        var agreeing = 0
        for _ in 0..<100 where agreeing < 5 {
            try await Task.sleep(nanoseconds: 20_000_000)
            let current = device.currentAllocatedSize
            agreeing = current == last ? agreeing + 1 : 0
            last = current
        }
        return last
    }

    /// Real encoded positions (the large probe set), `count` of them.
    private static func boards(_ count: Int, encoding: InputEncoding) -> [Float] {
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: encoding)
        }
        return boards
    }

    private static let positionCount = 8

    /// Policy, value and W/D/L outputs of `network` on the fixture positions,
    /// concatenated (batched entry point).
    private static func outputs(_ network: ChessNetwork) async throws -> [Float] {
        let boards = boards(positionCount, encoding: network.arch.inputEncoding)
        let out = try await CoreMLParity.networkOutputs(network: network, boards: boards, count: positionCount)
        return out.policy + out.value + out.valueProbabilities
    }

    private static func bitIdentical(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    private static func assertBitIdentical(_ a: [[Float]], _ b: [[Float]], names: [String], _ label: String,
                                           file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, label, file: file, line: line)
        for (index, (x, y)) in zip(a, b).enumerated() {
            let name = index < names.count ? names[index] : "tensor \(index)"
            XCTAssertTrue(bitIdentical(x, y), "\(label): \(name)", file: file, line: line)
        }
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("engram-persistence-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        addTeardownBlock {
            try FileManager.default.removeItem(at: url)
        }
        return url
    }

    private static func sessionState(sessionID: String, championID: String, trainerID: String) throws
        -> SessionCheckpointState {
        let json = """
        {
          "formatVersion": \(SessionCheckpointState.currentFormatVersion),
          "lineage": \(LineageRecord.sessionTestFixtureJSON),
          "sessionID": "\(sessionID)", "savedAtUnix": 1700000000,
          "sessionStartUnix": 1699996400, "elapsedTrainingSec": 3600,
          "trainingSteps": 2, "selfPlayGames": 0, "selfPlayMoves": 0,
          "trainingPositionsSeen": 64, "batchSize": 32, "learningRate": 0.01,
          "promoteThreshold": 0.53, "arenaGames": 400,
          "selfPlayTau": {"startTau": 1.0, "decayPerPly": 0.007, "floorTau": 0.5},
          "arenaTau": {"startTau": 0.6, "decayPerPly": 0.02, "floorTau": 0.2},
          "selfPlayWorkerCount": 4,
          "championID": "\(championID)", "trainerID": "\(trainerID)", "arenaHistory": []
        }
        """
        return try SessionCheckpointState.decode(Data(json.utf8))
    }

    // MARK: - Model files

    /// Protects: an Engram model file holds every table as an F32 tensor of
    /// its plan name and shape, whatever the table's storage dtype — a bf16
    /// table's values exactly (each one bf16-representable), an fp16 table's
    /// values equal to the table's seeded draw rounded to `Float16` on the
    /// CPU, independently of the app's conversion — and the file written by
    /// the real save path (with its re-read and scratch-network forward
    /// check) reloads into a network that holds the same values and computes
    /// the same outputs bit for bit.
    /// Fails if: a table is converted through the wrong dtype on export, save
    /// or load (an fp16 table held or saved as bf16 or fp32, or rounded
    /// differently from IEEE half), mislabeled or reshaped on disk, or the
    /// save's verification cannot build or load an Engram network.
    func testModelFilesRoundTripBitExactInEveryTableStorage() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let initSeed: UInt64 = 21
        for (caseIndex, (label, arch)) in try Self.storageCases().enumerated() {
            let source = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: initSeed)) }
            let weights = try await source.exportWeights()
            let plan = arch.weightTensorPlan()
            let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: label)
            let url = try await CheckpointManager.saveModel(
                weights: weights, modelID: "20261203-\(caseIndex + 1)-ENGM", createdAtUnix: 1_790_000_000, metadata: meta,
                architecture: arch, lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
                testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest", modelsDirectory: directory)

            // On disk: tables are F32 tensors named and shaped per the plan.
            let data = try await Self.offThePool { try Data(contentsOf: url) }
            let (tensors, _) = try await Self.offThePool { try SafetensorsFile.decode(data) }
            let onDisk = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0) })
            let branch = try XCTUnwrap(arch.engram?.branches.first)
            let tableDataType = branch.storage.tableDataType(modelComputeDataType: arch.computeDataType)
            for (head, spec) in branch.heads.enumerated() {
                let name = branch.tableTensorName(head: head)
                let tensor = try XCTUnwrap(onDisk[name], "\(label): \(name) on disk")
                XCTAssertEqual(tensor.shape, [spec.rows, spec.width], "\(label): \(name)")
                let index = try XCTUnwrap(plan.firstIndex { $0.name == name })
                XCTAssertTrue(Self.bitIdentical(tensor.data, weights[index]), "\(label): \(name) values")
                switch tableDataType {
                case .bFloat16:
                    XCTAssertTrue(tensor.data.allSatisfy { $0.bitPattern & 0xFFFF == 0 },
                                  "\(label): \(name) holds bf16 values exactly")
                case .float32:
                    XCTAssertFalse(tensor.data.allSatisfy { $0.bitPattern & 0xFFFF == 0 },
                                   "\(label): \(name) keeps its fp32 values")
                case .float16:
                    // The seeded draw, rounded to IEEE half by Swift's own
                    // `Float16`, not by the app's conversion under test.
                    let drawn = try WeightInitScheme.engramTableStoredValues(
                        initSeed: initSeed, spec: plan[index], tableInit: branch.tableInit)
                    let roundedToHalf = drawn.map { Float(Float16($0)) }
                    XCTAssertTrue(zip(drawn, roundedToHalf).contains { $0.bitPattern != $1.bitPattern },
                                  "\(label): \(name) draws values fp16 must round")
                    XCTAssertTrue(Self.bitIdentical(tensor.data, roundedToHalf),
                                  "\(label): \(name) holds the seeded draw rounded to fp16")
                }
            }

            // Reload: the loader's weights, a fresh network's state and its
            // outputs equal the saved network's.
            let decoded = try await Self.offThePool {
                try SafetensorsModelIO.decode(data, valueHead: .asStored, source: label)
            }
            XCTAssertEqual(decoded.architecture, arch, label)
            let loaded = try await Self.offThePool { try CheckpointManager.loadModelFile(at: url) }
            Self.assertBitIdentical(weights, loaded.weights, names: plan.map(\.name), "\(label) file")
            let reloaded = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
            try await reloaded.loadWeights(loaded.weights)
            Self.assertBitIdentical(weights, try await reloaded.exportWeights(), names: plan.map(\.name),
                                    "\(label) reloaded network")
            let expected = try await Self.outputs(source)
            let actual = try await Self.outputs(reloaded)
            XCTAssertTrue(Self.bitIdentical(expected, actual), "\(label): outputs")
        }
    }

    /// Protects: `--describe-model` (`ModelDescription`, the header-only
    /// reader tools use) reads a real Engram file: the architecture with its
    /// branch, the weight plan with the tables, and the derived
    /// `engram_layout` (bit fields, sizes, seed as a decimal string).
    /// Fails if: the header reader refuses an Engram architecture, or the
    /// layout block is missing or disagrees with the architecture.
    func testDescribeModelReportsTheEngramLayoutOfARealFile() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, [Self.branch(seed: 9_876_543_210_123)])
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 3)) }
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "describe")
        let url = try await CheckpointManager.saveModel(
            weights: try await network.exportWeights(), modelID: "20261203-2-DSCR", createdAtUnix: 1_790_000_000,
            metadata: meta, architecture: arch,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest", modelsDirectory: directory)

        let description = try await Self.offThePool { try ModelDescription.describe(fileAt: url) }
        XCTAssertEqual(description.architecture, arch)
        XCTAssertEqual(description.formatVersion, ArchitectureFormat.currentVersion)
        let object = try description.jsonObject()
        let plan = try XCTUnwrap(object["weight_plan"] as? [[String: Any]])
        let tables = plan.filter { $0["kind"] as? String == WeightKind.embeddingTable.rawValue }.compactMap { $0["name"] as? String }
        XCTAssertEqual(tables, ["engram0.table0.weight", "engram0.table1.weight"])
        let layout = try XCTUnwrap(object["engram_layout"] as? [[String: Any]])
        XCTAssertEqual(layout.count, 1)
        let branch = layout[0]
        XCTAssertEqual(branch["branch"] as? String, "engram0")
        XCTAssertEqual(branch["hash_seed"] as? String, "9876543210123")
        XCTAssertEqual(branch["trunk_channels"] as? Int, 32)
        XCTAssertEqual(branch["hash_word_count"] as? Int, 1)
        XCTAssertEqual(branch["table_elements"] as? Int, (1 << 10) * 8 + (1 << 9) * 8)
        XCTAssertEqual(branch["table_bytes_on_disk"] as? Int, ((1 << 10) * 8 + (1 << 9) * 8) * 4)
        let heads = try XCTUnwrap(branch["heads"] as? [[String: Any]])
        XCTAssertEqual(heads.map { $0["bit_count"] as? Int }, [10, 9])
        XCTAssertEqual(heads.map { $0["bit_offset"] as? Int }, [0, 10])
        let architecture = try XCTUnwrap(object["architecture"] as? [String: Any])
        XCTAssertFalse(architecture["engram"] is NSNull, "the architecture states its branch")
    }

    // MARK: - Trainer files and sessions

    /// Protects: a trained Engram trainer's state — fp32 masters and fp32
    /// velocity for its tables included (`opt.<table>.velocity`) — goes
    /// through the real session save (both files verified on write, the
    /// session listed by `--list-sessions`) and load, and a new trainer
    /// restored from the loaded trainer file holds it bit for bit; the
    /// champion file reloads into a network with the same outputs. The
    /// table's fp32 master is checked against a reference read apart from
    /// the export under test (`exportAnalysisState`, the analyzers' one-turn
    /// read of working weights, masters and velocity): after training it
    /// differs from its bf16 working copy, the export, the file and the
    /// restored trainer all hold that master, and the restored trainer's
    /// working table is the master rounded to bf16.
    /// Fails if: table velocity or masters are dropped, misnamed, reordered
    /// or narrowed anywhere between the trainer, the file and a restore (an
    /// export that wrote the bf16 working table in place of the master would
    /// round-trip consistently with itself, and fails the master reference),
    /// or the session tools refuse an Engram session.
    func testTrainerStateWithTableVelocityRoundTripsThroughASession() async throws {
        try requireMetal()
        let sessionsDirectory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, [Self.branch()])
        let trainer = try await Self.offThePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.01, momentumCoeff: 0.9,
                sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch, initialization: .seeded(initSeed: 3))
        }
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for _ in 0..<2 {
            let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: 32)
            XCTAssertNotNil(timing, "the fixture buffer holds a batch")
        }
        let trainerWeights = try await trainer.exportTrainerWeights()
        let championWeights = try await trainer.network.exportWeights()
        let names = SafetensorsModelIO.tensorNames(for: arch, includesVelocity: true)
        XCTAssertEqual(names.count, trainerWeights.count)
        let tableVelocityIndex = try XCTUnwrap(names.firstIndex(of: "opt.engram0.table0.weight.velocity"))
        XCTAssertTrue(trainerWeights[tableVelocityIndex].contains { $0 != 0 },
                      "two steps leave momentum in the looked-up rows")

        // The reference: the trained table's fp32 master and bf16 working
        // copy, read together by the analyzers' path, not by the export.
        let tableIndex = try XCTUnwrap(names.firstIndex(of: "engram0.table0.weight"))
        let tableTrainableIndex = try XCTUnwrap(arch.trainableTensorPlan().firstIndex { $0.name == "engram0.table0.weight" })
        let reference = try await trainer.exportAnalysisState()
        let referenceMasters = try XCTUnwrap(reference.masters, "a bf16 trainer keeps fp32 masters")
        let masterTable = referenceMasters[tableIndex]
        let workingTable = reference.weights[tableIndex]
        XCTAssertEqual(masterTable.count, workingTable.count)
        XCTAssertTrue(zip(masterTable, workingTable).contains { $0.bitPattern != $1.bitPattern },
                      "training moves the table's fp32 master off its bf16 working copy")
        XCTAssertTrue(Self.bitIdentical(trainerWeights[tableIndex], masterTable),
                      "the trainer export holds the table's fp32 master")
        XCTAssertTrue(Self.bitIdentical(trainerWeights[tableVelocityIndex], reference.velocity[tableTrainableIndex]),
                      "the trainer export holds the table's velocity")

        let championMeta = ModelCheckpointMetadata(creator: "test", trainingStep: 2, parentModelID: "", notes: "champion")
        let trainerMeta = ModelCheckpointMetadata(creator: "test", trainingStep: 2, parentModelID: "20261203-3-CHMP",
                                                  notes: "trainer")
        let folder = try await CheckpointManager.saveSession(
            championWeights: championWeights, championID: "20261203-3-CHMP", championMetadata: championMeta,
            championCreatedAtUnix: 1_790_000_000, trainerWeights: trainerWeights, trainerID: "20261203-4-TRNR",
            trainerMetadata: trainerMeta, trainerCreatedAtUnix: 1_790_000_001,
            state: try Self.sessionState(sessionID: "20261203-3-CHMP", championID: "20261203-3-CHMP",
                                         trainerID: "20261203-4-TRNR"),
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            championLineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            architecture: arch, trigger: "unittest", sessionsDirectory: sessionsDirectory)

        let loaded = try await Self.offThePool { try CheckpointManager.loadSession(at: folder) }
        Self.assertBitIdentical(trainerWeights, loaded.trainerFile.weights, names: names, "trainer file")
        Self.assertBitIdentical(championWeights, loaded.championFile.weights, names: names, "champion file")
        XCTAssertTrue(Self.bitIdentical(loaded.trainerFile.weights[tableIndex], masterTable),
                      "the trainer file holds the table's fp32 master")

        let restored = try await Self.offThePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.01, momentumCoeff: 0.9,
                sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch, initialization: .overwrittenByLoad)
        }
        try await restored.loadTrainerWeights(loaded.trainerFile.weights)
        Self.assertBitIdentical(trainerWeights, try await restored.exportTrainerWeights(), names: names,
                                "restored trainer")
        Self.assertBitIdentical(championWeights, try await restored.network.exportWeights(), names: names,
                                "restored trainer's working weights")
        let restoredState = try await restored.exportAnalysisState()
        let restoredMasters = try XCTUnwrap(restoredState.masters, "the restored bf16 trainer keeps fp32 masters")
        XCTAssertTrue(Self.bitIdentical(restoredMasters[tableIndex], masterTable),
                      "the restored trainer's table master is the trained master")
        XCTAssertTrue(Self.bitIdentical(restoredState.weights[tableIndex], workingTable),
                      "the restored trainer's working table is the master rounded to bf16")
        XCTAssertTrue(Self.bitIdentical(restoredState.velocity[tableTrainableIndex], reference.velocity[tableTrainableIndex]),
                      "the restored trainer's table velocity is the trained velocity")

        // An inference network from the champion file computes what one
        // given the trainer's weights in memory computes.
        let inMemory = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
        try await inMemory.loadWeights(championWeights)
        let fromFile = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
        try await fromFile.loadWeights(loaded.championFile.weights)
        let expected = try await Self.outputs(inMemory)
        let actual = try await Self.outputs(fromFile)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "the champion file computes what the trainer's weights do")

        let rows = try await Self.offThePool { try ListSessionsCLI.rows(in: sessionsDirectory) }
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?.errors, [], "--list-sessions reads the Engram session")
    }

    // MARK: - Test sets on save

    /// Protects: the test-set evaluation every model-file writer runs builds
    /// a fresh Engram inference network, scores the bundled sets and records
    /// them in the file; a second save of the same weights reuses that
    /// evaluation (`ModelTestSetMemo`, keyed by architecture and a digest of
    /// the weights, tables included); and weights that differ from those
    /// only in one table element, everything else fixed, are evaluated
    /// afresh, not served the earlier results.
    /// Fails if: the evaluator cannot build or feed an Engram network (the
    /// file would record `failed`), the memo misses identical weights, or
    /// its digest leaves the tables out (a model whose tables changed would
    /// then be recorded with another model's test-set results).
    func testTestSetsEvaluateAnEngramModelOnSave() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .float32, [Self.branch()])
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 4)) }
        let weights = try await network.exportWeights()
        let evaluator = ModelTestSetEvaluator(testSets: LichessProbeData.modelFileTestSets)

        let first = await evaluator.resultsForSave(weights: weights, architecture: arch, file: "first.safetensors")
        guard case .evaluated(let results) = first.field else { return XCTFail("\(first.field)") }
        XCTAssertEqual(first.source, .evaluatedForThisFile)
        XCTAssertEqual(results.sets.map(\.id), LichessProbeData.modelFileTestSets.map(\.id))
        let second = await evaluator.resultsForSave(weights: weights, architecture: arch, file: "second.safetensors")
        XCTAssertEqual(second.source, .reusedFrom(file: "first.safetensors"))

        // One table element changed (an fp32 model holds it exactly), every
        // other tensor and the architecture unchanged.
        let tableIndex = try XCTUnwrap(arch.weightTensorPlan().firstIndex { $0.name == "engram0.table0.weight" })
        var tableChanged = weights
        tableChanged[tableIndex][0] = weights[tableIndex][0].nextUp
        XCTAssertNotEqual(tableChanged[tableIndex][0].bitPattern, weights[tableIndex][0].bitPattern)
        let originalKey = await ModelTestSetMemo.Key(weights: weights, architecture: arch)
        let tableChangedKey = await ModelTestSetMemo.Key(weights: tableChanged, architecture: arch)
        XCTAssertNotNil(originalKey)
        XCTAssertNotNil(tableChangedKey)
        XCTAssertNotEqual(originalKey, tableChangedKey, "the memo's digest covers the tables")
        let third = await evaluator.resultsForSave(weights: tableChanged, architecture: arch, file: "third.safetensors")
        XCTAssertEqual(third.source, .evaluatedForThisFile, "a changed table is evaluated afresh")
        guard case .evaluated = third.field else { return XCTFail("\(third.field)") }

        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "test sets")
        let url = try await CheckpointManager.saveModel(
            weights: weights, modelID: "20261203-5-TSET", createdAtUnix: 1_790_000_000, metadata: meta,
            architecture: arch, lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            testSetEvaluator: evaluator, trigger: "unittest", modelsDirectory: directory)
        let description = try await Self.offThePool { try ModelDescription.describe(fileAt: url) }
        guard case .recorded(.evaluated(let recorded)) = description.testSetResults else {
            return XCTFail("the file records an evaluation")
        }
        XCTAssertEqual(recorded.sets.map(\.id), results.sets.map(\.id))
    }

    // MARK: - Creation

    /// Protects: `--new-model`'s build of an Engram architecture (a seeded
    /// network with its BN warm-up forward) keeps the hash seed the
    /// architecture states — none is derived from the init seed — and draws
    /// each table from the init seed by its tensor name.
    /// Fails if: the warm-up cannot run an Engram network, or a creation
    /// path rewrites a stated seed.
    func testANewModelKeepsTheStatedHashSeedAndDrawsTablesFromTheInitSeed() async throws {
        try requireMetal()
        let arch = try Self.architecture(dataType: .bFloat16, [Self.branch(seed: 0)])
        let initSeed: UInt64 = 31
        let minted = try await Self.offThePool { try ChessMPSNetwork(.randomWeights(initSeed: initSeed), arch: arch) }
        XCTAssertEqual(minted.network.arch.engram?.branches.first?.featureSets.first?.hash.seed, .stated(0), "a stated seed (0 included) is kept")
        let weights = try await minted.network.exportWeights()
        let plan = arch.weightTensorPlan()
        let index = try XCTUnwrap(plan.firstIndex { $0.name == "engram0.table1.weight" })
        let drawn = try WeightInitScheme.engramTableStoredValues(
            initSeed: initSeed, spec: plan[index], tableInit: .normal(std: 0.35))
        let held = ChessNetwork.decodeWeightData(ChessNetwork.makeWeightData(drawn, dataType: .bFloat16),
                                                 dataType: .bFloat16)
        XCTAssertTrue(Self.bitIdentical(weights[index], held))
        let mintedOutputs = try await Self.outputs(minted.network)
        XCTAssertTrue(mintedOutputs.allSatisfy(\.isFinite))
    }

    // MARK: - Graft

    /// Protects: grafting an Engram branch (value projection zero) onto a
    /// trained plain model — the documented way to add Engram — copies every
    /// source tensor bit for bit, initializes exactly the branch's tensors
    /// from the graft's init seed (tables drawn by name, value projection
    /// zero), keeps the hash seed the target architecture states, and leaves
    /// the network's outputs equal to the source's: bit for bit in fp32,
    /// within bf16 rounding in bf16 (the kernel-choice tolerance pinned in
    /// `EngramGraphTests`). The source's BatchNorm parameters and running
    /// statistics differ per channel, as a trained model's do, so the
    /// copied-tensor comparisons see them.
    /// Fails if: the graft drops or alters a source tensor (BatchNorm γ, β or
    /// running statistics reset to a fresh network's 1 / 0 included), draws a
    /// table from another seed, replaces the stated hash seed, or the zero
    /// value projection does not make the branch add exactly nothing.
    func testAGraftAddsAnEngramBranchWithoutChangingTheModel() async throws {
        try requireMetal()
        let statedSeed: UInt64 = 4242
        let graftInitSeed: UInt64 = 99
        for dataType in [ComputeDataType.float32, .bFloat16] {
            let label = dataType.rawValue
            let sourceArch = try Self.plainArchitecture(dataType: dataType)
            let targetArch = try Self.architecture(
                dataType: dataType, [Self.branch(seed: statedSeed, valueInit: .zero)])
            let sourceNetwork = try await Self.offThePool {
                try ChessNetwork(arch: sourceArch, initialization: .seeded(initSeed: 17))
            }
            // Distinct per-channel BatchNorm values, loaded and read back so
            // the source holds them in its own dtype.
            let sourcePlan = sourceArch.weightTensorPlan()
            let freshWeights = try await sourceNetwork.exportWeights()
            try await sourceNetwork.loadWeights(
                Self.weightsWithDistinctBatchNormParameters(freshWeights, plan: sourcePlan))
            let sourceWeights = try await sourceNetwork.exportWeights()
            let batchNormIndices = sourcePlan.indices.filter {
                sourcePlan[$0].kind == .bnAffine || sourcePlan[$0].kind == .bnRunningStat
            }
            XCTAssertFalse(batchNormIndices.isEmpty, "\(label): the source has BatchNorm tensors")
            for index in batchNormIndices {
                let name = sourcePlan[index].name
                XCTAssertFalse(Self.bitIdentical(sourceWeights[index], freshWeights[index]),
                               "\(label): \(name) differs from a fresh network's")
                if sourceWeights[index].count > 1 {
                    XCTAssertGreaterThan(Set(sourceWeights[index].map(\.bitPattern)).count, 1,
                                         "\(label): \(name) differs per channel")
                }
            }
            let meta = ModelCheckpointMetadata(creator: "test", trainingStep: 5000, parentModelID: "", notes: "source")
            let sourceData = try await Self.offThePool {
                try SafetensorsModelIO.encode(
                    modelID: "20261203-6-SRCE", createdAtUnix: 1_790_000_000, metadata: meta, weights: sourceWeights,
                    architecture: sourceArch, includesVelocity: false,
                    lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
            }

            let fresh = try await Self.offThePool {
                try GraftFreshTarget.build(architecture: targetArch, initSeed: graftInitSeed)
            }
            let result = try await Self.offThePool {
                try ModelDerivation.graft(
                    sourceData: sourceData, sourceName: "source.safetensors", fresh: fresh, targetLabel: "engram target",
                    targetPreset: nil, map: .empty, initSeedOrigin: .entered, newModelID: "20261203-7-GRFT",
                    createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)
            }

            let branchTensors = targetArch.weightTensorPlan().map(\.name).filter { $0.hasPrefix("engram0.") }
            XCTAssertEqual(Set(result.initialized), Set(branchTensors), label)
            XCTAssertEqual(Set(result.copied), Set(sourceArch.weightTensorPlan().map(\.name)), label)
            XCTAssertTrue(result.dropped.isEmpty, label)
            let perTensorInit = try XCTUnwrap(result.record.operations.first?.perTensorInit, label)
            XCTAssertEqual(perTensorInit["engram0.table0.weight"], RandomTensorRole.engramTableNormal.rawValue, label)
            XCTAssertEqual(perTensorInit["engram0.value.weight"], RandomTensorRole.zero.rawValue, label)

            let decoded = try await Self.offThePool {
                try SafetensorsModelIO.decode(result.data, valueHead: .asStored, source: "graft")
            }
            XCTAssertEqual(decoded.architecture, targetArch, label)
            let seed = try XCTUnwrap(decoded.architecture.engram?.branches.first?.featureSets.first?.hash.seed)
            XCTAssertEqual(seed, .stated(statedSeed), "\(label): the stated hash seed wins")
            XCTAssertNotEqual(seed, .stated(EngramBranchHasher.branchSeed(initSeed: graftInitSeed, branchName: "engram0")))

            // Copied tensors equal the source; tables are the init seed's draw.
            let targetPlan = targetArch.weightTensorPlan()
            let sourceByName = Dictionary(uniqueKeysWithValues: zip(sourceArch.weightTensorPlan().map(\.name),
                                                                    sourceWeights))
            for (spec, values) in zip(targetPlan, decoded.file.weights) {
                if let source = sourceByName[spec.name] {
                    XCTAssertTrue(Self.bitIdentical(values, source), "\(label): copied \(spec.name)")
                } else if spec.kind == .embeddingTable {
                    let drawn = try WeightInitScheme.engramTableStoredValues(
                        initSeed: graftInitSeed, spec: spec, tableInit: .normal(std: 0.35))
                    let storage = ChessNetwork.mpsDataType(for: dataType)
                    let held = ChessNetwork.decodeWeightData(ChessNetwork.makeWeightData(drawn, dataType: storage),
                                                             dataType: storage)
                    XCTAssertTrue(Self.bitIdentical(values, held), "\(label): drawn \(spec.name)")
                }
            }

            let grafted = try await Self.offThePool { try ChessNetwork(arch: targetArch, initialization: .overwrittenByLoad) }
            try await grafted.loadWeights(decoded.file.weights)
            let expected = try await Self.outputs(sourceNetwork)
            let actual = try await Self.outputs(grafted)
            XCTAssertEqual(expected.count, actual.count, label)
            switch dataType {
            case .float32:
                XCTAssertTrue(Self.bitIdentical(expected, actual), "\(label): outputs")
            case .bFloat16, .float16:
                // Per element against its own bf16 spacing, an absolute
                // tolerance below 1/16 (EngramGraphTests.assertWithinBF16).
                // Measured 2026-12-03 (macOS 27.2, this fixture with its
                // non-default BatchNorm statistics): 34.9 steps, 0.0153 below
                // 1/16 — kernel-choice differences between the plain and the
                // grafted graph, not rounding of one value. Bounds ≈ 1.8×.
                EngramGraphTests.assertWithinBF16(expected, actual, steps: 64, nearZero: 0.03, "\(label): outputs")
            }
        }
    }

    // MARK: - Pre-Engram files

    /// Protects: a format-v12 model file (written before Engram: no `engram`
    /// key) still loads as the same plain architecture, its weights bit for
    /// bit, into a network that computes what the original did.
    /// Fails if: the v13 gate refuses an older file, or resolves it to
    /// anything but no Engram.
    func testAV12ModelFileLoadsUnchanged() async throws {
        try requireMetal()
        let arch = try Self.plainArchitecture(dataType: .bFloat16)
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 8)) }
        let weights = try await network.exportWeights()
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "v12")
        let current = try await Self.offThePool {
            try SafetensorsModelIO.encode(
                modelID: "20261203-8-VTWL", createdAtUnix: 1_790_000_000, metadata: meta, weights: weights,
                architecture: arch, includesVelocity: false,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        }
        let (tensors, decodedMetadata) = try await Self.offThePool { try SafetensorsFile.decode(current) }
        var metadata = decodedMetadata
        metadata.removeValue(forKey: SafetensorsFile.contentHashKey)
        metadata[SafetensorsModelIO.Key.formatVersion] = "12"
        let archText = try XCTUnwrap(metadata[SafetensorsModelIO.Key.architecture])
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(archText.utf8)) as? [String: Any])
        XCTAssertNotNil(object.removeValue(forKey: NetworkArchitecture.CodingKeys.engram.rawValue))
        metadata[SafetensorsModelIO.Key.architecture] = String(
            decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
        let v12MetadataEdited = metadata
        let v12 = try await Self.offThePool { try SafetensorsFile.encode(tensors: tensors, metadata: v12MetadataEdited) }

        let decoded = try await Self.offThePool {
            try SafetensorsModelIO.decode(v12, valueHead: .asStored, source: "v12.safetensors")
        }
        XCTAssertEqual(decoded.architectureFormat.formatVersion, 12)
        XCTAssertEqual(decoded.architecture, arch)
        XCTAssertNil(decoded.architecture.engram)
        Self.assertBitIdentical(weights, decoded.file.weights, names: arch.weightTensorPlan().map(\.name), "v12 file")
        let decodedArchitecture = decoded.architecture
        let reloaded = try await Self.offThePool {
            try ChessNetwork(arch: decodedArchitecture, initialization: .overwrittenByLoad)
        }
        try await reloaded.loadWeights(decoded.file.weights)
        let expected = try await Self.outputs(network)
        let actual = try await Self.outputs(reloaded)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "v12 outputs")
    }

    // MARK: - Transient table staging

    /// Protects: an Engram network loads weights correctly four times in a
    /// row (each load's own staging array), and holds no table-sized staging
    /// array between loads. Observed through the device's allocation for
    /// this process (`MTLDevice.currentAllocatedSize`): after building the
    /// network and loading it, the device holds the table variable — one
    /// table's bytes — plus the small rest, not a second table-sized array.
    /// Fails if: a table's staging array is kept for the network's life
    /// (the device then holds about two tables' bytes), or a per-load array
    /// is fed wrongly.
    func testAnEngramNetworkLoadsTwiceWithoutKeepingATableSizedStagingArray() async throws {
        try requireMetal()
        // One fp32 table of 2^19 × 32: 64 MiB, far above everything else the
        // tiny network allocates.
        let rows = 1 << 19, width = 32
        let tableBytes = rows * width * MemoryLayout<Float>.size
        let arch = try Self.architecture(dataType: .float32, [Self.branch(
            heads: [EngramHead(rows: rows, width: width)], tableInit: .zero)])
        let plan = arch.weightTensorPlan()
        let tableIndex = try XCTUnwrap(plan.firstIndex { $0.kind == .embeddingTable })
        let source = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 2)) }
        var first = try await source.exportWeights()
        first[tableIndex] = (0..<(rows * width)).map { Float($0 % 977) * 0.001 }
        var second = first
        second[tableIndex] = (0..<(rows * width)).map { Float($0 % 991) * -0.002 }
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())

        // Readings right after each load ("immediate") and once the
        // allocation has settled; the assertions judge the settled ones (see
        // `settledAllocation`), and the immediate ones are printed beside
        // them so a delayed release shows as the difference.
        let before = try await Self.settledAllocation(of: device)
        let network = try await Self.offThePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
        var readings: [(load: String, immediate: Int, settled: Int, afterExport: Int)] = []
        for (load, weights) in [("first", first), ("second", second), ("third", first), ("fourth", second)] {
            try await network.loadWeights(weights)
            let immediate = device.currentAllocatedSize
            let settled = try await Self.settledAllocation(of: device)
            let held = try await network.exportWeights()
            readings.append((load, immediate - before, settled - before, device.currentAllocatedSize - before))
            XCTAssertTrue(Self.bitIdentical(held[tableIndex], weights[tableIndex]), "\(load) load")
        }
        print("STAGING-MEASURE tableBytes=\(tableBytes) " + readings.map {
            "\($0.load):immediate=\($0.immediate),settled=\($0.settled),rightAfterExport=\($0.afterExport)"
        }.joined(separator: " "))

        let limit = tableBytes + tableBytes / 2
        for reading in readings {
            XCTAssertLessThan(reading.settled, limit, "held after the \(reading.load) load: \(reading.settled) B")
        }
        let heldAfterFirst = readings[0].settled
        XCTAssertGreaterThanOrEqual(heldAfterFirst, tableBytes, "the table variable itself is allocated")
    }

    /// Protects: a bf16 trainer restoring trainer state from a saved trainer
    /// file (`loadTrainerWeights`: fp32 masters, bf16 working weights, fp32
    /// velocity) restores the table's master, working copy and velocity
    /// exactly, and a repeated restore keeps none of the table-sized staging
    /// arrays it feeds (`VariableLoadStaging.perLoad`) once it has completed
    /// (device allocation, `MTLDevice.currentAllocatedSize`, settled; see the
    /// comment at the measurement for why the first restore is not judged).
    /// Fails if: a restore keeps a table's staging array after it returns
    /// (the device then holds at least 32 MiB more per restore), or a
    /// per-load array is fed wrongly.
    func testABF16TrainerRestoresTableStateWithoutKeepingTableSizedStagingArrays() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        // One table of 2^19 × 32: 32 MiB as the bf16 working copy, 64 MiB as
        // each of the fp32 master and velocity.
        let rows = 1 << 19, width = 32
        let tableElementCount = rows * width
        let workingTableStagingBytes = tableElementCount * MemoryLayout<UInt16>.size
        let tableName = "engram0.table0.weight"
        let arch = try Self.architecture(dataType: .bFloat16, [Self.branch(
            heads: [EngramHead(rows: rows, width: width)], tableInit: .zero)])
        let trainer = try await Self.offThePool {
            try ChessTrainer(
                dropoutStream: DCMRandom(seed: 1), learningRate: 0.01, momentumCoeff: 0.9,
                sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch, initialization: .seeded(initSeed: 2))
        }

        // The state to save: the trainer's own, with a table master off the
        // bf16 grid and a nonzero table velocity. Reading it also backs every
        // master and velocity variable.
        let names = SafetensorsModelIO.tensorNames(for: arch, includesVelocity: true)
        let tableIndex = try XCTUnwrap(names.firstIndex(of: tableName))
        let tableVelocityIndex = try XCTUnwrap(names.firstIndex(of: "opt.\(tableName).velocity"))
        let tableTrainableIndex = try XCTUnwrap(arch.trainableTensorPlan().firstIndex { $0.name == tableName })
        let exported = try await trainer.exportTrainerWeights()
        XCTAssertEqual(exported.count, names.count)
        // Two table-sized arrays: built off the cooperative pool.
        let state = try await Self.offThePool {
            var state = exported
            state[tableIndex] = (0..<tableElementCount).map { Float($0 % 977) * 0.001 + 0.0001 }
            state[tableVelocityIndex] = (0..<tableElementCount).map { Float($0 % 991) * -0.0003 }
            return state
        }
        XCTAssertTrue(state[tableIndex].contains { $0.bitPattern & 0xFFFF != 0 }, "the table master is off the bf16 grid")
        let savedState = state
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: 0, parentModelID: "", notes: "trainer state")
        let url = directory.appendingPathComponent("trainer.safetensors")
        try await Self.offThePool {
            let data = try SafetensorsModelIO.encode(
                modelID: "20261203-9-STGT", createdAtUnix: 1_790_000_000, metadata: meta, weights: savedState,
                architecture: arch, includesVelocity: true,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
            try data.write(to: url, options: .withoutOverwriting)
        }
        let loaded = try await Self.offThePool { try CheckpointManager.loadModelFile(at: url) }
        XCTAssertEqual(loaded.weights.count, names.count)
        XCTAssertTrue(Self.bitIdentical(loaded.weights[tableIndex], savedState[tableIndex]), "the file's table master")
        XCTAssertTrue(Self.bitIdentical(loaded.weights[tableVelocityIndex], savedState[tableVelocityIndex]),
                      "the file's table velocity")

        // Measured 2026-12-03 (macOS 27.2): the FIRST restore leaves about
        // one fp32 table (64 MiB) more on the device even though every
        // staging array of a table is per load — what the device counts then
        // includes the first run of each restore graph (MPSGraph backs a
        // graph's intermediates on its first run and keeps them), so a first
        // restore cannot tell a kept staging array from that. A repeated
        // restore can: its graphs already ran, so anything it leaves behind
        // is kept per restore — the leak this guards against. The first
        // restore's growth is printed for the record.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let beforeFirst = try await Self.settledAllocation(of: device)
        try await trainer.loadTrainerWeights(loaded.weights)
        let afterFirst = try await Self.settledAllocation(of: device)
        try await trainer.loadTrainerWeights(loaded.weights)
        let afterSecond = try await Self.settledAllocation(of: device)
        let firstGrowth = afterFirst - beforeFirst
        let repeatGrowth = afterSecond - afterFirst
        print("TRAINER-RESTORE-MEASURE first=\(firstGrowth) B repeat=\(repeatGrowth) B "
              + "(bf16 table staging \(workingTableStagingBytes) B)")
        XCTAssertLessThan(repeatGrowth, workingTableStagingBytes / 2,
                          "a repeated restore keeps \(repeatGrowth) B (first restore: \(firstGrowth) B)")

        // The restore landed: master and velocity exactly, the working copy
        // as the master rounded to bf16 (rounded here, not by the trainer).
        let restored = try await trainer.exportAnalysisState()
        let restoredMasters = try XCTUnwrap(restored.masters, "a bf16 trainer keeps fp32 masters")
        XCTAssertTrue(Self.bitIdentical(restoredMasters[tableIndex], savedState[tableIndex]), "restored table master")
        let roundedMaster = ChessNetwork.decodeWeightData(
            ChessNetwork.makeWeightData(savedState[tableIndex], dataType: .bFloat16), dataType: .bFloat16)
        XCTAssertTrue(Self.bitIdentical(restored.weights[tableIndex], roundedMaster), "restored bf16 working table")
        XCTAssertTrue(Self.bitIdentical(restored.velocity[tableTrainableIndex], savedState[tableVelocityIndex]),
                      "restored table velocity")
    }
}
