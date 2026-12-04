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
/// outputs; pre-Engram (v12) files load unchanged; and a table's weight-load
/// staging array lives only for its load.
///
/// Every file goes to a temporary folder removed at teardown.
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

    /// The table storage cases the plan names: fp32 and bf16 models with
    /// model-dtype tables, and an fp32-stored table in a bf16 model.
    private static func storageCases() throws -> [(label: String, arch: NetworkArchitecture)] {
        [("fp32 model", try architecture(dataType: .float32, [branch()])),
         ("bf16 model", try architecture(dataType: .bFloat16, [branch()])),
         ("bf16 model, fp32 table", try architecture(dataType: .bFloat16, [branch(storage: .fp32)]))]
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
    /// table's values exactly (each one bf16-representable) — and the file
    /// written by the real save path (with its re-read and scratch-network
    /// forward check) reloads into a network that holds the same values and
    /// computes the same outputs bit for bit.
    /// Fails if: a table is converted through the wrong dtype on export, save
    /// or load, mislabeled or reshaped on disk, or the save's verification
    /// cannot build or load an Engram network.
    func testModelFilesRoundTripBitExactInEveryTableStorage() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        for (caseIndex, (label, arch)) in try Self.storageCases().enumerated() {
            let source = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 21))
            let weights = try await source.exportWeights()
            let plan = arch.weightTensorPlan()
            let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: label)
            let url = try await CheckpointManager.saveModel(
                weights: weights, modelID: "20261203-\(caseIndex + 1)-ENGM", createdAtUnix: 1_790_000_000, metadata: meta,
                architecture: arch, lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
                testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest", modelsDirectory: directory)

            // On disk: tables are F32 tensors named and shaped per the plan.
            let data = try Data(contentsOf: url)
            let (tensors, _) = try SafetensorsFile.decode(data)
            let onDisk = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0) })
            let branch = try XCTUnwrap(arch.engram?.branches.first)
            let tableDataType = branch.storage.tableDataType(modelComputeDataType: arch.computeDataType)
            for (head, spec) in branch.hash.heads.enumerated() {
                let name = branch.tableTensorName(head: head)
                let tensor = try XCTUnwrap(onDisk[name], "\(label): \(name) on disk")
                XCTAssertEqual(tensor.shape, [spec.rows, spec.width], "\(label): \(name)")
                let index = try XCTUnwrap(plan.firstIndex { $0.name == name })
                XCTAssertTrue(Self.bitIdentical(tensor.data, weights[index]), "\(label): \(name) values")
                if tableDataType == .bFloat16 {
                    XCTAssertTrue(tensor.data.allSatisfy { $0.bitPattern & 0xFFFF == 0 },
                                  "\(label): \(name) holds bf16 values exactly")
                } else {
                    XCTAssertFalse(tensor.data.allSatisfy { $0.bitPattern & 0xFFFF == 0 },
                                   "\(label): \(name) keeps its fp32 values")
                }
            }

            // Reload: the loader's weights, a fresh network's state and its
            // outputs equal the saved network's.
            let decoded = try SafetensorsModelIO.decode(data, valueHead: .asStored, source: label)
            XCTAssertEqual(decoded.architecture, arch, label)
            let loaded = try CheckpointManager.loadModelFile(at: url)
            Self.assertBitIdentical(weights, loaded.weights, names: plan.map(\.name), "\(label) file")
            let reloaded = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad)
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
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 3))
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "describe")
        let url = try await CheckpointManager.saveModel(
            weights: try await network.exportWeights(), modelID: "20261203-2-DSCR", createdAtUnix: 1_790_000_000,
            metadata: meta, architecture: arch,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            testSetEvaluator: FixtureTestSetEvaluator(), trigger: "unittest", modelsDirectory: directory)

        let description = try ModelDescription.describe(fileAt: url)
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
    /// champion file reloads into a network with the same outputs.
    /// Fails if: table velocity or masters are dropped, misnamed, reordered
    /// or narrowed anywhere between the trainer, the file and a restore, or
    /// the session tools refuse an Engram session.
    func testTrainerStateWithTableVelocityRoundTripsThroughASession() async throws {
        try requireMetal()
        let sessionsDirectory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .bFloat16, [Self.branch()])
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: 0.01, momentumCoeff: 0.9,
            sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch, initialization: .seeded(initSeed: 3))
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

        let loaded = try CheckpointManager.loadSession(at: folder)
        Self.assertBitIdentical(trainerWeights, loaded.trainerFile.weights, names: names, "trainer file")
        Self.assertBitIdentical(championWeights, loaded.championFile.weights, names: names, "champion file")

        let restored = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: 0.01, momentumCoeff: 0.9,
            sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: arch, initialization: .overwrittenByLoad)
        try await restored.loadTrainerWeights(loaded.trainerFile.weights)
        Self.assertBitIdentical(trainerWeights, try await restored.exportTrainerWeights(), names: names,
                                "restored trainer")
        Self.assertBitIdentical(championWeights, try await restored.network.exportWeights(), names: names,
                                "restored trainer's working weights")

        // An inference network from the champion file computes what one
        // given the trainer's weights in memory computes.
        let inMemory = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad)
        try await inMemory.loadWeights(championWeights)
        let fromFile = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad)
        try await fromFile.loadWeights(loaded.championFile.weights)
        let expected = try await Self.outputs(inMemory)
        let actual = try await Self.outputs(fromFile)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "the champion file computes what the trainer's weights do")

        let rows = try ListSessionsCLI.rows(in: sessionsDirectory)
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?.errors, [], "--list-sessions reads the Engram session")
    }

    // MARK: - Test sets on save

    /// Protects: the test-set evaluation every model-file writer runs builds
    /// a fresh Engram inference network, scores the bundled sets and records
    /// them in the file; a second save of the same weights reuses that
    /// evaluation (`ModelTestSetMemo`, keyed by architecture and a digest of
    /// the weights, tables included).
    /// Fails if: the evaluator cannot build or feed an Engram network (the
    /// file would record `failed`), or the memo misses identical weights.
    func testTestSetsEvaluateAnEngramModelOnSave() async throws {
        try requireMetal()
        let directory = try temporaryDirectory()
        let arch = try Self.architecture(dataType: .float32, [Self.branch()])
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 4))
        let weights = try await network.exportWeights()
        let evaluator = ModelTestSetEvaluator(testSets: LichessProbeData.modelFileTestSets)

        let first = await evaluator.resultsForSave(weights: weights, architecture: arch, file: "first.safetensors")
        guard case .evaluated(let results) = first.field else { return XCTFail("\(first.field)") }
        XCTAssertEqual(first.source, .evaluatedForThisFile)
        XCTAssertEqual(results.sets.map(\.id), LichessProbeData.modelFileTestSets.map(\.id))
        let second = await evaluator.resultsForSave(weights: weights, architecture: arch, file: "second.safetensors")
        XCTAssertEqual(second.source, .reusedFrom(file: "first.safetensors"))

        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "test sets")
        let url = try await CheckpointManager.saveModel(
            weights: weights, modelID: "20261203-5-TSET", createdAtUnix: 1_790_000_000, metadata: meta,
            architecture: arch, lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil),
            testSetEvaluator: evaluator, trigger: "unittest", modelsDirectory: directory)
        guard case .recorded(.evaluated(let recorded)) = try ModelDescription.describe(fileAt: url).testSetResults else {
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
        let minted = try ChessMPSNetwork(.randomWeights(initSeed: initSeed), arch: arch)
        XCTAssertEqual(minted.network.arch.engram?.branches.first?.hash.seed, 0, "a stated seed (0 included) is kept")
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
    /// `EngramGraphTests`).
    /// Fails if: the graft drops or alters a source tensor, draws a table
    /// from another seed, replaces the stated hash seed, or the zero value
    /// projection does not make the branch add exactly nothing.
    func testAGraftAddsAnEngramBranchWithoutChangingTheModel() async throws {
        try requireMetal()
        let statedSeed: UInt64 = 4242
        let graftInitSeed: UInt64 = 99
        for dataType in [ComputeDataType.float32, .bFloat16] {
            let label = dataType.rawValue
            let sourceArch = try Self.plainArchitecture(dataType: dataType)
            let targetArch = try Self.architecture(
                dataType: dataType, [Self.branch(seed: statedSeed, valueInit: .zero)])
            let sourceNetwork = try ChessNetwork(arch: sourceArch, initialization: .seeded(initSeed: 17))
            let sourceWeights = try await sourceNetwork.exportWeights()
            let meta = ModelCheckpointMetadata(creator: "test", trainingStep: 5000, parentModelID: "", notes: "source")
            let sourceData = try SafetensorsModelIO.encode(
                modelID: "20261203-6-SRCE", createdAtUnix: 1_790_000_000, metadata: meta, weights: sourceWeights,
                architecture: sourceArch, includesVelocity: false,
                lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))

            let fresh = try GraftFreshTarget.build(architecture: targetArch, initSeed: graftInitSeed)
            let result = try ModelDerivation.graft(
                sourceData: sourceData, sourceName: "source.safetensors", fresh: fresh, targetLabel: "engram target",
                targetPreset: nil, map: .empty, initSeedOrigin: "entered", newModelID: "20261203-7-GRFT",
                createdAtUnix: 1_790_000_100, build: "test", invocationArguments: ["test"], renamedTo: nil)

            let branchTensors = targetArch.weightTensorPlan().map(\.name).filter { $0.hasPrefix("engram0.") }
            XCTAssertEqual(Set(result.initialized), Set(branchTensors), label)
            XCTAssertEqual(Set(result.copied), Set(sourceArch.weightTensorPlan().map(\.name)), label)
            XCTAssertTrue(result.dropped.isEmpty, label)
            let perTensorInit = try XCTUnwrap(result.record.operations.first?.perTensorInit, label)
            XCTAssertEqual(perTensorInit["engram0.table0.weight"], RandomTensorRole.engramTableNormal.rawValue, label)
            XCTAssertEqual(perTensorInit["engram0.value.weight"], RandomTensorRole.zero.rawValue, label)

            let decoded = try SafetensorsModelIO.decode(result.data, valueHead: .asStored, source: "graft")
            XCTAssertEqual(decoded.architecture, targetArch, label)
            let seed = try XCTUnwrap(decoded.architecture.engram?.branches.first?.hash.seed)
            XCTAssertEqual(seed, statedSeed, "\(label): the stated hash seed wins")
            XCTAssertNotEqual(seed, EngramBranchHasher.branchSeed(initSeed: graftInitSeed, branchName: "engram0"))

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

            let grafted = try ChessNetwork(arch: targetArch, initialization: .overwrittenByLoad)
            try await grafted.loadWeights(decoded.file.weights)
            let expected = try await Self.outputs(sourceNetwork)
            let actual = try await Self.outputs(grafted)
            XCTAssertEqual(expected.count, actual.count, label)
            switch dataType {
            case .float32:
                XCTAssertTrue(Self.bitIdentical(expected, actual), "\(label): outputs")
            case .bFloat16, .float16:
                let scale = max(try XCTUnwrap(expected.map { abs($0) }.max()), 1)
                let worst = try XCTUnwrap(zip(expected, actual).map { abs($0 - $1) }.max())
                XCTAssertLessThanOrEqual(worst, scale / 128, "\(label): outputs within one bf16 step")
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
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 8))
        let weights = try await network.exportWeights()
        let meta = ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "v12")
        let current = try SafetensorsModelIO.encode(
            modelID: "20261203-8-VTWL", createdAtUnix: 1_790_000_000, metadata: meta, weights: weights,
            architecture: arch, includesVelocity: false,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let (tensors, decodedMetadata) = try SafetensorsFile.decode(current)
        var metadata = decodedMetadata
        metadata.removeValue(forKey: SafetensorsFile.contentHashKey)
        metadata[SafetensorsModelIO.Key.formatVersion] = "12"
        let archText = try XCTUnwrap(metadata[SafetensorsModelIO.Key.architecture])
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(archText.utf8)) as? [String: Any])
        XCTAssertNotNil(object.removeValue(forKey: NetworkArchitecture.CodingKeys.engram.rawValue))
        metadata[SafetensorsModelIO.Key.architecture] = String(
            decoding: try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]), as: UTF8.self)
        let v12 = try SafetensorsFile.encode(tensors: tensors, metadata: metadata)

        let decoded = try SafetensorsModelIO.decode(v12, valueHead: .asStored, source: "v12.safetensors")
        XCTAssertEqual(decoded.architectureFormat.formatVersion, 12)
        XCTAssertEqual(decoded.architecture, arch)
        XCTAssertNil(decoded.architecture.engram)
        Self.assertBitIdentical(weights, decoded.file.weights, names: arch.weightTensorPlan().map(\.name), "v12 file")
        let reloaded = try ChessNetwork(arch: decoded.architecture, initialization: .overwrittenByLoad)
        try await reloaded.loadWeights(decoded.file.weights)
        let expected = try await Self.outputs(network)
        let actual = try await Self.outputs(reloaded)
        XCTAssertTrue(Self.bitIdentical(expected, actual), "v12 outputs")
    }

    // MARK: - Transient table staging

    /// Protects: an Engram network loads weights correctly twice in a row
    /// (each load's own staging array), and holds no table-sized staging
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
        let source = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 2))
        var first = try await source.exportWeights()
        first[tableIndex] = (0..<(rows * width)).map { Float($0 % 977) * 0.001 }
        var second = first
        second[tableIndex] = (0..<(rows * width)).map { Float($0 % 991) * -0.002 }
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())

        let before = device.currentAllocatedSize
        let network = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad)
        try await network.loadWeights(first)
        let afterFirst = device.currentAllocatedSize
        let heldFirst = try await network.exportWeights()
        XCTAssertTrue(Self.bitIdentical(heldFirst[tableIndex], first[tableIndex]), "first load")
        try await network.loadWeights(second)
        let afterSecond = device.currentAllocatedSize
        let heldSecond = try await network.exportWeights()
        XCTAssertTrue(Self.bitIdentical(heldSecond[tableIndex], second[tableIndex]), "second load")

        let heldAfterFirst = afterFirst > before ? afterFirst - before : 0
        let heldAfterSecond = afterSecond > before ? afterSecond - before : 0
        let limit = tableBytes + tableBytes / 2
        XCTAssertLessThan(heldAfterFirst, limit, "held after the first load: \(heldAfterFirst) B")
        XCTAssertLessThan(heldAfterSecond, limit, "held after the second load: \(heldAfterSecond) B")
        XCTAssertGreaterThanOrEqual(heldAfterFirst, tableBytes, "the table variable itself is allocated")
    }
}
