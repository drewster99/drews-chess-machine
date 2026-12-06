import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// Training an Engram network (`documentation/plans-active/ENGRAM_MEMORY_PLAN.md`,
/// phase 4): the tables' gradients are right and reach only the rows a batch
/// looks up, gradient flow starts where recheck R3 says it does, the tables'
/// learning-rate multiplier and weight-decay switch act on the tables and
/// nothing else, real-data and synthetic steps train in fp32, bf16 and with
/// fp32 tables inside a bf16 model, and a network without Engram gets no
/// Engram input in its training graph.
///
/// Every trainer here starts from momentum 0 and no LR warmup, so one step
/// moves a weight by exactly `lr · (clipped gradient + decay)`: the deltas
/// the tests compare are the update rule itself.
final class EngramTrainingTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    private static let batchSize = 32
    private static let learningRate: Float = 0.1
    /// Far above any gradient norm here, so the clip scale is exactly 1.
    private static let noClip: Float = 1.0e9

    /// The current preset cut to 3 blocks of 32 channels with one branch
    /// after block 0 (owner decision E1's insertion point).
    private static func architecture(
        dataType: ComputeDataType = .float32,
        valueInit: EngramValueInit,
        storage: EngramStorage = .modelComputeDtype,
        heads: [EngramHead] = [EngramHead(rows: 1 << 16, width: 8), EngramHead(rows: 1 << 15, width: 8)]
    ) throws -> NetworkArchitecture {
        var arch = try plainArchitecture(dataType: dataType)
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7, heads: heads),
            tableInit: .normal(std: 0.35), valueInit: valueInit, keyInit: .standard,
            gate: .keyValueDot, storage: storage)])
        try arch.validate()
        return arch
    }

    private static func plainArchitecture(dataType: ComputeDataType = .float32) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if dataType != arch.computeDataType {
            arch = try arch.withComputeDataType(dataType, tail: dataType == .float32 ? nil : .mixedFinalProjection)
        }
        try arch.validate()
        return arch
    }

    private static func makeTrainer(
        _ arch: NetworkArchitecture, weightDecay: Float = 0,
        tableLRMultiplier: Float = 1, tableWeightDecay: Bool = false
    ) throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1),
            learningRate: learningRate,
            weightDecayC: weightDecay,
            gradClipMaxNorm: noClip,
            momentumCoeff: 0,
            sqrtBatchScalingForLR: false,
            lrWarmupSteps: 0,
            arch: arch,
            initialization: .seeded(initSeed: 3))
        trainer.engramTableLRMultiplier = tableLRMultiplier
        trainer.engramTableWeightDecay = tableWeightDecay
        return trainer
    }

    /// One real-data step on a batch of the fixture buffer (seeded sampler:
    /// two buffers built alike hand two trainers the same batches).
    private static func realStep(_ trainer: ChessTrainer, _ buffer: ReplayBuffer,
                                 file: StaticString = #filePath, line: UInt = #line) async throws -> TrainStepTiming {
        let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: batchSize)
        return try XCTUnwrap(timing, "the fixture buffer holds more than one batch", file: file, line: line)
    }

    /// The trainer network's weights by plan name (trainables, then BN
    /// running statistics).
    private static func weightsByName(_ trainer: ChessTrainer) async throws -> [String: [Float]] {
        let weights = try await trainer.network.exportWeights()
        let names = trainer.arch.weightTensorPlan().map(\.name)
        XCTAssertEqual(weights.count, names.count)
        return Dictionary(uniqueKeysWithValues: zip(names, weights))
    }

    private static func tableNames(_ arch: NetworkArchitecture) -> Set<String> {
        Set(arch.weightTensorPlan().filter { $0.kind == .embeddingTable }.map(\.name))
    }

    private static func trainableNames(_ arch: NetworkArchitecture, network: ChessNetwork) -> [String] {
        Array(arch.weightTensorPlan().prefix(network.trainableVariables.count).map(\.name))
    }

    private static func delta(_ after: [Float], _ before: [Float]) -> [Double] {
        zip(after, before).map { Double($0) - Double($1) }
    }

    private static func norm(_ values: [Double]) -> Double {
        values.reduce(0) { $0 + $1 * $1 }.squareRoot()
    }

    private static func bitIdentical(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    // MARK: - Gradient of the tables

    /// Protects: the gradient MPSGraph computes for a table through the whole
    /// branch (gather, value and key projections, gate, the trunk after it,
    /// both heads) is the derivative of the loss — central finite differences
    /// on the most affected entries agree — and every row no position of the
    /// batch looks up gets a gradient of exactly 0.
    /// Fails if: the gather's gradient lands on the wrong rows, is scaled
    /// wrongly, or leaks into rows that were not looked up.
    func testTableGradientsMatchFiniteDifferencesAndUnusedRowsGetZero() async throws {
        try requireMetal()
        let count = 8
        let arch = try Self.architecture(valueInit: .standard, heads: [EngramHead(rows: 1 << 12, width: 8),
                                                                       EngramHead(rows: 1 << 11, width: 8)])
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 5))
        let input = try XCTUnwrap(network.engramIndexInput)
        let graph = network.graph
        let tablePlanIndex = try XCTUnwrap(arch.weightTensorPlan().firstIndex { $0.name == "engram0.table0.weight" })
        let table = network.trainableVariables[tablePlanIndex]
        let rows = 1 << 12, width = 8

        // loss = Σ c · value + Σ d · policy logits, fixed noise.
        var random = DCMRandom(seed: 17)
        let c = (0..<count).map { _ in Float.random(in: -1...1, using: &random) }
        let d = (0..<(count * ChessNetwork.policySize)).map { _ in Float.random(in: -1...1, using: &random) * 1e-3 }
        func constant(_ values: [Float], _ shape: [Int]) -> MPSGraphTensor {
            graph.constant(values.withUnsafeBufferPointer { Data(buffer: $0) },
                           shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        }
        func total(_ t: MPSGraphTensor) -> MPSGraphTensor {
            graph.reductionSum(with: graph.reshape(t, shape: [-1], name: nil), axis: 0, name: nil)
        }
        let loss = graph.addition(
            total(graph.multiplication(network.valueOutput, constant(c, [count, 1]), name: nil)),
            total(graph.multiplication(network.policyOutput, constant(d, [count, ChessNetwork.policySize]), name: nil)),
            name: nil)
        let gradientTensor = try XCTUnwrap(graph.gradients(of: loss, with: [table], name: nil)[table])

        // Real positions and their indices.
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: arch.inputEncoding)
        }
        var indices = [Int32](repeating: -1, count: try input.indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer {
                try input.indexer.computeIndices(positions: count, planes: planes, into: $0)
            }
        }
        let device = MPSGraphDevice(mtlDevice: network.metalDevice)
        let feeds: [MPSGraphTensor: MPSGraphTensorData] = [
            network.inputPlaceholder: MPSGraphTensorData(
                device: device, data: boards.withUnsafeBufferPointer { Data(buffer: $0) },
                shape: [NSNumber(value: count), NSNumber(value: arch.inputPlanes), 8, 8], dataType: .float32),
            input.placeholder: MPSGraphTensorData(
                device: device, data: indices.withUnsafeBufferPointer { Data(buffer: $0) },
                shape: [NSNumber(value: count), NSNumber(value: input.indexer.totalHeads), 8, 8], dataType: .int32),
        ]
        func run(_ targets: [MPSGraphTensor]) throws -> [MPSGraphTensor: MPSGraphTensorData] {
            try GPUSubmission.runGraph(graph, on: network.commandQueue, feeds: feeds, targetTensors: targets,
                                       targetOperations: nil, stage: .analysisTaps, work: .positions(count))
        }
        let gradient = ChessNetwork.readFloatsFP32(
            from: try XCTUnwrap(try run([gradientTensor])[gradientTensor]), count: rows * width)

        // Head 0's rows: plane 0 of each position's `totalHeads` planes.
        var lookedUp = Set<Int>()
        let planeStride = input.indexer.totalHeads * 64
        for position in 0..<count {
            for square in 0..<64 { lookedUp.insert(Int(indices[position * planeStride + square])) }
        }
        XCTAssertLessThan(lookedUp.count, rows, "the check needs rows the batch never looks up")
        var nonzeroOutside = 0
        for row in 0..<rows where !lookedUp.contains(row) {
            for column in 0..<width where gradient[row * width + column] != 0 { nonzeroOutside += 1 }
        }
        XCTAssertEqual(nonzeroOutside, 0, "rows no position looks up must get exactly zero gradient")

        // Central differences on the six largest entries.
        let probes = gradient.indices.sorted { abs(gradient[$0]) > abs(gradient[$1]) }.prefix(6)
        let largest = try XCTUnwrap(probes.first.map { abs(gradient[$0]) })
        XCTAssertGreaterThan(largest, 1e-3, "the probe entries must carry a measurable gradient")
        let base = try await network.exportWeights()
        let h: Float = 3e-3
        func lossAt(_ entry: Int, _ offset: Float) async throws -> Double {
            var weights = base
            weights[tablePlanIndex][entry] += offset
            try await network.loadWeights(weights)
            return Double(ChessNetwork.readFloatsFP32(from: try XCTUnwrap(try run([loss])[loss]), count: 1)[0])
        }
        for entry in probes {
            let plus = try await lossAt(entry, h)
            let minus = try await lossAt(entry, -h)
            let finiteDifference = (plus - minus) / Double(2 * h)
            let analytic = Double(gradient[entry])
            XCTAssertEqual(finiteDifference, analytic, accuracy: 0.05 * abs(analytic) + 2e-4,
                           "entry \(entry) (row \(entry / width))")
        }
    }

    // MARK: - Recheck R3

    /// Protects: recheck R3 — with a zero value projection the first step
    /// moves the value projection (and the plain network's weights) but
    /// leaves every table and the key projection exactly where they were
    /// (their gradients scale with v = 0); from the second step they train.
    /// Fails if: the branch's gradients do not flow as designed, or the
    /// tables move without a gradient (a decay or update leak).
    func testWithAZeroValueProjectionOnlyTheValueProjectionMovesOnTheFirstStep() async throws {
        try requireMetal()
        let arch = try Self.architecture(valueInit: .zero)
        let trainer = try Self.makeTrainer(arch)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let tables = Self.tableNames(arch)
        XCTAssertEqual(tables.count, 2)

        let before = try await Self.weightsByName(trainer)
        _ = try await Self.realStep(trainer, buffer)
        let afterOne = try await Self.weightsByName(trainer)
        for name in tables {
            XCTAssertTrue(Self.bitIdentical(try XCTUnwrap(afterOne[name]), try XCTUnwrap(before[name])), name)
        }
        XCTAssertTrue(Self.bitIdentical(try XCTUnwrap(afterOne["engram0.key.weight"]),
                                        try XCTUnwrap(before["engram0.key.weight"])), "key projection")
        XCTAssertFalse(Self.bitIdentical(try XCTUnwrap(afterOne["engram0.value.weight"]),
                                         try XCTUnwrap(before["engram0.value.weight"])), "value projection")
        let plainNames = Self.trainableNames(arch, network: trainer.network).filter { !$0.hasPrefix("engram0.") }
        XCTAssertTrue(plainNames.contains { name in
            guard let a = afterOne[name], let b = before[name] else { return false }
            return !Self.bitIdentical(a, b)
        }, "the plain network's weights train from the first step")

        _ = try await Self.realStep(trainer, buffer)
        let afterTwo = try await Self.weightsByName(trainer)
        for name in tables {
            XCTAssertFalse(Self.bitIdentical(try XCTUnwrap(afterTwo[name]), try XCTUnwrap(afterOne[name])), name)
        }
        XCTAssertFalse(Self.bitIdentical(try XCTUnwrap(afterTwo["engram0.key.weight"]),
                                         try XCTUnwrap(afterOne["engram0.key.weight"])), "key projection")
    }

    /// Protects: a step changes only the table rows its batch looked up
    /// (momentum 0, table decay off): every moved row is one the batch's own
    /// boards index (the trainer's copy of the batch through the indexer),
    /// so no more than batch × 64 rows of a head can move, and most rows the
    /// batch looked up do move.
    /// Fails if: the dense table update moves rows that got no gradient, or
    /// the training feed's indices are not the batch's (shifted, another
    /// head's, another batch's) — then the moved rows fall outside the set.
    func testOneStepMovesOnlyRowsTheBatchLookedUp() async throws {
        try requireMetal()
        let arch = try Self.architecture(valueInit: .standard)
        let trainer = try Self.makeTrainer(arch, weightDecay: 0.1)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let before = try await Self.weightsByName(trainer)
        _ = try await Self.realStep(trainer, buffer)
        let after = try await Self.weightsByName(trainer)
        // The rows the batch the step trained on looks up, per head, from its
        // boards (the trainer's copy of that batch) through the indexer.
        let captured = try await trainer.captureLastBatch()
        let batch = try XCTUnwrap(captured)
        XCTAssertEqual(batch.batchSize, Self.batchSize)
        let indexer = try EngramIndexer(inputEncoding: arch.inputEncoding, configuration: try XCTUnwrap(arch.engram))
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: batch.batchSize))
        try batch.boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer {
                try indexer.computeIndices(positions: batch.batchSize, planes: planes, into: $0)
            }
        }
        for (head, rows) in [(0, 1 << 16), (1, 1 << 15)] {
            let name = "engram0.table\(head).weight"
            var expected = Set<Int>()
            for position in 0..<batch.batchSize {
                for square in 0..<64 { expected.insert(Int(indices[(position * 2 + head) * 64 + square])) }
            }
            let a = try XCTUnwrap(after[name]), b = try XCTUnwrap(before[name])
            var moved = Set<Int>()
            for row in 0..<rows where (0..<8).contains(where: { a[row * 8 + $0] != b[row * 8 + $0] }) {
                moved.insert(row)
            }
            XCTAssertGreaterThan(moved.count, 0, name)
            XCTAssertLessThanOrEqual(moved.count, Self.batchSize * 64, name)
            let outside = moved.subtracting(expected)
            XCTAssertTrue(outside.isEmpty, "\(name): \(outside.count) moved rows the batch never looked up, e.g. \(outside.sorted().prefix(5))")
            XCTAssertGreaterThan(moved.count, expected.count / 2, "\(name): most looked-up rows move")
        }
    }

    // MARK: - Table learning rate and decay

    /// Protects: `engram_table_lr_multiplier` scales the tables' step and
    /// nothing else; 0 freezes the tables.
    /// Fails if: the multiplier reaches another trainable, is not applied to
    /// a table, or is applied twice.
    func testTheLRMultiplierScalesOnlyTheTables() async throws {
        try requireMetal()
        let arch = try Self.architecture(valueInit: .standard)
        let tables = Self.tableNames(arch)
        var deltas: [Float: [String: [Double]]] = [:]
        var trainables: [String] = []
        for multiplier: Float in [1, 3, 0] {
            let trainer = try Self.makeTrainer(arch, tableLRMultiplier: multiplier)
            trainables = Self.trainableNames(arch, network: trainer.network)
            let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
            let before = try await Self.weightsByName(trainer)
            _ = try await Self.realStep(trainer, buffer)
            let after = try await Self.weightsByName(trainer)
            var byName: [String: [Double]] = [:]
            for name in trainables {
                byName[name] = Self.delta(try XCTUnwrap(after[name]), try XCTUnwrap(before[name]))
            }
            deltas[multiplier] = byName
        }
        let one = try XCTUnwrap(deltas[1]), three = try XCTUnwrap(deltas[3]), zero = try XCTUnwrap(deltas[0])
        for name in trainables {
            let reference = try XCTUnwrap(one[name])
            let referenceNorm = Self.norm(reference)
            if tables.contains(name) {
                XCTAssertGreaterThan(referenceNorm, 0, name)
                let tripled = try XCTUnwrap(three[name])
                XCTAssertEqual(Self.norm(zip(tripled, reference).map { $0 - 3 * $1 }), 0,
                               accuracy: 1e-3 * 3 * referenceNorm, "\(name): step × 3")
                XCTAssertTrue(try XCTUnwrap(zero[name]).allSatisfy { $0 == 0 }, "\(name): multiplier 0 freezes it")
            } else {
                for (label, other) in [("× 3", three), ("× 0", zero)] {
                    let difference = Self.norm(zip(try XCTUnwrap(other[name]), reference).map { $0 - $1 })
                    XCTAssertEqual(difference, 0, accuracy: 1e-4 * referenceNorm + 1e-7,
                                   "\(name) must not see the table multiplier (\(label))")
                }
            }
        }
    }

    /// Protects: `engram_table_weight_decay` decays the tables, at the shared
    /// coefficient and the tables' own learning rate (lr × multiplier), and
    /// leaves every other trainable alone; off, the tables take no decay.
    /// A zero value projection makes the tables' gradient exactly 0 on the
    /// first step (R3), so their whole step is the decay term.
    /// Fails if: the switch is ignored, decays another trainable, or the
    /// tables' decay uses another rate.
    func testTableWeightDecayActsOnlyOnTheTables() async throws {
        try requireMetal()
        let arch = try Self.architecture(valueInit: .zero)
        let tables = Self.tableNames(arch)
        let weightDecay: Float = 0.1, multiplier: Float = 2
        var results: [Bool: (before: [String: [Float]], after: [String: [Float]])] = [:]
        var trainables: [String] = []
        var learningRate: Float = .nan
        for decayOn in [false, true] {
            let trainer = try Self.makeTrainer(arch, weightDecay: weightDecay,
                                               tableLRMultiplier: multiplier, tableWeightDecay: decayOn)
            trainables = Self.trainableNames(arch, network: trainer.network)
            learningRate = trainer.effectiveLearningRate(forBatchSize: Self.batchSize, completedSteps: 0)
            let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
            let before = try await Self.weightsByName(trainer)
            _ = try await Self.realStep(trainer, buffer)
            results[decayOn] = (before, try await Self.weightsByName(trainer))
        }
        let off = try XCTUnwrap(results[false]), on = try XCTUnwrap(results[true])
        let factor = 1 - Double(learningRate) * Double(multiplier) * Double(weightDecay)
        for name in tables {
            let before = try XCTUnwrap(off.before[name])
            XCTAssertTrue(Self.bitIdentical(try XCTUnwrap(off.after[name]), before), "\(name): decay off")
            let decayed = try XCTUnwrap(on.after[name])
            var worst = 0.0
            for (a, b) in zip(decayed, try XCTUnwrap(on.before[name])) {
                worst = max(worst, abs(Double(a) - Double(b) * factor))
            }
            XCTAssertLessThan(worst, 1e-6, "\(name): w · (1 − lr · multiplier · decay)")
        }
        for name in trainables where !tables.contains(name) {
            let stepOff = Self.delta(try XCTUnwrap(off.after[name]), try XCTUnwrap(off.before[name]))
            let stepOn = Self.delta(try XCTUnwrap(on.after[name]), try XCTUnwrap(on.before[name]))
            XCTAssertEqual(Self.norm(zip(stepOn, stepOff).map { $0 - $1 }), 0,
                           accuracy: 1e-4 * Self.norm(stepOff) + 1e-7, "\(name) must not see the table decay switch")
        }
    }

    // MARK: - Steps in every precision

    /// Protects: an Engram trainer runs real-data steps (value baseline and
    /// training step on one index computation), random-data steps and KL
    /// probe steps with finite losses in fp32, bf16, and bf16 with fp32
    /// tables (the table trained in its own dtype), and reads back the
    /// branch statistics on diagnostics steps: gate mean inside (0, 1), and
    /// contribution exactly 0 while the value projection is still zero.
    /// Fails if: a feed is missing or mis-sized, a dtype mismatch reaches
    /// the update or the working-weight sync, or the statistics are wrong.
    func testRealSyntheticAndProbeStepsTrainInEveryPrecision() async throws {
        try requireMetal()
        let cases: [(ComputeDataType, EngramStorage)] = [
            (.float32, .modelComputeDtype), (.bFloat16, .modelComputeDtype), (.bFloat16, .fp32),
        ]
        for (dataType, storage) in cases {
            let label = "\(dataType.rawValue) tables \(storage.rawValue)"
            let arch = try Self.architecture(dataType: dataType, valueInit: .zero, storage: storage)
            let trainer = try Self.makeTrainer(arch)
            trainer.batchStatsInterval = 1
            trainer.klProbeInterval = 1
            let tableIndex = try XCTUnwrap(arch.weightTensorPlan().firstIndex { $0.name == "engram0.table0.weight" })
            let expectedTableType: MPSDataType = storage == .fp32 ? .float32 : ChessNetwork.mpsDataType(for: arch)
            XCTAssertEqual(trainer.network.trainableVariables[tableIndex].dataType, expectedTableType, label)

            let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
            let first = try await Self.realStep(trainer, buffer)
            XCTAssertTrue(first.loss.isFinite, label)
            // Every step is a KL probe step (interval 1): the probe ran on the
            // Engram graph and produced its numbers, not a swallowed error.
            XCTAssertTrue(ChessTrainer.isKLProbeStep(stepIndex: 0, interval: trainer.klProbeInterval), label)
            let klMean = try XCTUnwrap(first.klMean, "the KL probe ran: \(label)")
            let klStdDev = try XCTUnwrap(first.klStdDev, "the KL probe ran: \(label)")
            XCTAssertTrue(klMean.isFinite && klStdDev.isFinite, "\(label): KL \(klMean) ± \(klStdDev)")
            let statistics = try XCTUnwrap(first.engramBranchStatistics, label)
            XCTAssertEqual(statistics.map(\.branch), ["engram0"], label)
            XCTAssertGreaterThan(statistics[0].gateMean, 0, label)
            XCTAssertLessThan(statistics[0].gateMean, 1, label)
            XCTAssertEqual(statistics[0].contributionRatioMean, 0, "v = 0 on the first step: \(label)")

            let tableBefore = try await trainer.network.exportWeights()[tableIndex]
            for _ in 0..<2 {
                let timing = try await Self.realStep(trainer, buffer)
                XCTAssertTrue(timing.loss.isFinite, label)
            }
            let synthetic = try await trainer.trainStep(batchSize: 16)
            XCTAssertTrue(synthetic.loss.isFinite, label)
            let last = try await Self.realStep(trainer, buffer)
            XCTAssertTrue(last.loss.isFinite, label)
            XCTAssertTrue(try XCTUnwrap(last.klMean, label).isFinite && (try XCTUnwrap(last.klStdDev, label)).isFinite,
                          label)
            XCTAssertGreaterThan(try XCTUnwrap(last.engramBranchStatistics?.first?.contributionRatioMean), 0, label)
            let tableAfter = try await trainer.network.exportWeights()[tableIndex]
            XCTAssertFalse(Self.bitIdentical(tableAfter, tableBefore), "\(label): the table trains")
            XCTAssertTrue(tableAfter.allSatisfy(\.isFinite), label)
            // The random-data step trains but does not advance the trainer
            // step (it is a benchmark step); the four real-data steps do.
            XCTAssertEqual(trainer.completedTrainSteps, 4, label)
        }
    }

    // MARK: - Index contract

    /// Protects: recheck R5's contract — the value-baseline forward takes the
    /// indices its caller computed from the same boards (the trainer computes
    /// them once per batch for the baseline and the step) and refuses to run
    /// without them on an Engram network, with them on a plain one, or with
    /// the wrong count.
    /// Fails if: the baseline indexes the batch itself again or runs with
    /// indices that do not belong to its boards.
    func testTheValueBaselineTakesOnlyIndicesComputedForItsBatch() async throws {
        try requireMetal()
        let count = 4
        let engramArch = try Self.architecture(valueInit: .zero)
        let engram = try ChessNetwork(arch: engramArch, initialization: .seeded(initSeed: 1))
        let plain = try ChessNetwork(arch: try Self.plainArchitecture(), initialization: .seeded(initSeed: 1))
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: engramArch.inputEncoding)
        }
        let indexer = try XCTUnwrap(engram.engramIndexInput?.indexer)
        var indices = [Int32](repeating: 0, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }

        func baseline(_ network: ChessNetwork, _ engramIndices: [Int32]?) async throws {
            try await network.computeValueBaselineGPU(batchBoards: boards, count: count, engramIndices: engramIndices) { _ in }
            try network.verifyPendingValueBaseline()
        }
        try await baseline(engram, indices)
        try await baseline(plain, nil)
        do {
            try await baseline(engram, nil)
            XCTFail("an Engram network must refuse a baseline without indices")
        } catch ChessNetworkError.engramIndexFeedMissing {}
        do {
            try await baseline(engram, Array(indices.dropLast()))
            XCTFail("a wrong index count must be refused")
        } catch ChessNetworkError.engramIndexCountMismatch {}
        do {
            try await baseline(plain, indices)
            XCTFail("a plain network must refuse indices")
        } catch ChessNetworkError.engramIndexCountMismatch {}
    }

    /// Protects (T7): the value baseline reads the index array it is given,
    /// not a recomputation from the boards: with a non-zero value
    /// projection, the same boards under two different valid index arrays —
    /// the rows of hash seeds 7 and 99 — give two different baselines, each
    /// equal to a direct forward of a network whose own indexer produces
    /// that array (same weights; the seed changes only the indexing).
    /// Fails if: the baseline ignores the values of `engramIndices` (writes
    /// zeros, recomputes from the boards, or keeps an earlier array).
    func testTheValueBaselineUsesTheIndicesItIsGiven() async throws {
        try requireMetal()
        let count = 8
        func arch(seed: UInt64) throws -> NetworkArchitecture {
            var arch = try Self.architecture(valueInit: .standard)
            arch.engram?.branches[0].featureSets[0].hash.seed = .stated(seed)
            try arch.validate()
            return arch
        }
        let archSeven = try arch(seed: 7), archNinetyNine = try arch(seed: 99)
        let seven = try await runOffTheCooperativePool {
            try ChessNetwork(arch: archSeven, bnMode: .training, initialization: .seeded(initSeed: 5))
        }
        let ninetyNine = try await runOffTheCooperativePool {
            try ChessNetwork(arch: archNinetyNine, bnMode: .training, initialization: .overwrittenByLoad)
        }
        try await ninetyNine.loadWeights(try await seven.exportWeights())
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: archSeven.inputEncoding)
        }
        func indices(_ network: ChessNetwork) throws -> [Int32] {
            let indexer = try XCTUnwrap(network.engramIndexInput?.indexer)
            var out = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
            try boards.withUnsafeBufferPointer { planes in
                try out.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
            }
            return out
        }
        let indicesSeven = try indices(seven), indicesNinetyNine = try indices(ninetyNine)
        XCTAssertNotEqual(indicesSeven, indicesNinetyNine)

        final class Holder: @unchecked Sendable { var data: MPSGraphTensorData? }
        func baseline(_ engramIndices: [Int32]) async throws -> [Float] {
            let holder = Holder()
            try await seven.computeValueBaselineGPU(batchBoards: boards, count: count, engramIndices: engramIndices) {
                holder.data = $0
            }
            try seven.verifyPendingValueBaseline()
            return ChessNetwork.readFloatsFP32(from: try XCTUnwrap(holder.data), count: count)
        }
        func direct(_ network: ChessNetwork) async throws -> [Float] {
            try await CoreMLParity.networkOutputs(network: network, boards: boards, count: count).value
        }
        let underSeven = try await baseline(indicesSeven)
        let underNinetyNine = try await baseline(indicesNinetyNine)
        let directSeven = try await direct(seven)
        let directNinetyNine = try await direct(ninetyNine)
        func worst(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? .infinity }
        XCTAssertGreaterThan(worst(directSeven, directNinetyNine), 1e-4, "the two index arrays give different values")
        XCTAssertLessThan(worst(underSeven, directSeven), 1e-5, "baseline under seed-7 indices")
        XCTAssertLessThan(worst(underNinetyNine, directNinetyNine), 1e-5, "baseline under seed-99 indices")
    }

    // MARK: - Plain networks

    /// Protects: a network without Engram trains through exactly the graph
    /// it had before Engram existed — no index input, no table LR or decay
    /// input — while an Engram network's training graph has all three.
    /// Fails if: Engram inputs leak into every training graph (a changed
    /// executable, feed set or update for existing models).
    func testOnlyAnEngramTrainingGraphHasEngramInputs() throws {
        try requireMetal()
        func placeholderNames(_ trainer: ChessTrainer) -> [String] {
            trainer.network.graph.placeholderTensors.map(\.operation.name)
        }
        let plain = try Self.makeTrainer(try Self.plainArchitecture())
        XCTAssertNil(plain.network.engramIndexInput)
        XCTAssertEqual(placeholderNames(plain).filter { $0.contains("engram") }, [])

        let engram = try Self.makeTrainer(try Self.architecture(valueInit: .zero))
        let names = placeholderNames(engram)
        XCTAssertNotNil(engram.network.engramIndexInput)
        XCTAssertTrue(names.contains("engram_table_lr_multiplier"), names.description)
        XCTAssertTrue(names.contains("engram_table_weight_decay_coeff"), names.description)
    }
}
