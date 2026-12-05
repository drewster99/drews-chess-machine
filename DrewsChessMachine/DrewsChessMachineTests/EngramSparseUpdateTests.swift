import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// The `touched_rows` Engram table update (`EngramTableUpdate.touchedRows`;
/// `documentation/plans-active/ENGRAM_SPARSE_TABLE_UPDATE_PLAN.md` phase 3,
/// owner decision S2: no table momentum) on a real trainer.
///
/// The fixture model is a bf16 network (bf16 tables: MPSGraph's bf16 gather
/// gradient repeats bit for bit, plan R1, and phase 0 measured the compact
/// proxy gradient bit-equal to the dense one's rows), so the comparisons are
/// exact. Every pair of trainers starts from the same seeded weights and
/// trains on two replay buffers built alike, whose seeded samplers hand both
/// the same batches.
final class EngramSparseUpdateTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    private static let batchSize = 32
    /// Far above any gradient norm here, so the clip scale is exactly 1.
    private static let noClip: Float = 1.0e9

    /// The current preset cut to 3 blocks of 32 channels, bf16, with one
    /// branch of two heads after block 0.
    private static func engramArchitecture() throws -> NetworkArchitecture {
        var arch = try plainArchitecture()
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7,
                             heads: [EngramHead(rows: 1 << 16, width: 8), EngramHead(rows: 1 << 15, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        try arch.validate()
        return arch
    }

    private static func plainArchitecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if arch.computeDataType != .bFloat16 {
            arch = try arch.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        }
        try arch.validate()
        return arch
    }

    private static func makeTrainer(
        _ arch: NetworkArchitecture, _ mode: EngramTableUpdate, momentum: Float,
        clip: Float = noClip, tableDecay: Bool = true, tableMomentum: Bool? = nil
    ) throws -> ChessTrainer {
        // Touched rows has no table momentum; dense keeps it unless asked.
        let optimizer = try EngramTableOptimizer(update: mode, momentum: tableMomentum ?? (mode == .dense))
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1),
            learningRate: 0.05,
            weightDecayC: 0.01,
            gradClipMaxNorm: clip,
            momentumCoeff: momentum,
            sqrtBatchScalingForLR: false,
            lrWarmupSteps: 0,
            arch: arch,
            initialization: .seeded(initSeed: 3),
            engramTableOptimizer: optimizer)
        trainer.engramTableLRMultiplier = 2.5
        trainer.engramTableWeightDecay = tableDecay
        return trainer
    }

    private static func step(_ trainer: ChessTrainer, _ buffer: ReplayBuffer,
                             file: StaticString = #filePath, line: UInt = #line) async throws {
        let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: batchSize)
        _ = try XCTUnwrap(timing, "the fixture buffer holds more than one batch", file: file, line: line)
    }

    private static func tableTrainableIndices(_ arch: NetworkArchitecture) -> [Int] {
        let plan = arch.trainableTensorPlan()
        return plan.indices.filter { plan[$0].kind == .embeddingTable }
    }

    /// The trainer's state split: base (fp32 masters, plan order) and
    /// velocity by trainable index.
    private static func state(_ trainer: ChessTrainer) async throws -> (base: [[Float]], velocity: [Int: [Float]]) {
        let exported = try await trainer.exportTrainerWeights()
        let planCount = trainer.arch.weightTensorPlan().count
        let indices = trainer.velocityLayout.velocityTrainableIndices(trainer.arch)
        XCTAssertEqual(exported.count, planCount + indices.count)
        var velocity: [Int: [Float]] = [:]
        for (position, trainable) in indices.enumerated() {
            velocity[trainable] = exported[planCount + position]
        }
        return (Array(exported.prefix(planCount)), velocity)
    }

    private static func bitIdentical(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    /// Names of the tensors whose values differ bit for bit.
    private static func differing(_ a: [[Float]], _ b: [[Float]], names: [String]) -> [String] {
        zip(names, zip(a, b)).compactMap { name, pair in bitIdentical(pair.0, pair.1) ? nil : name }
    }

    /// The rows each table head looked up in the trainer's last batch.
    private static func lastBatchRows(_ trainer: ChessTrainer) async throws -> [Set<Int>] {
        let captured = try await trainer.captureLastBatch()
        let batch = try XCTUnwrap(captured)
        let arch = trainer.arch
        let indexer = try EngramIndexer(inputEncoding: arch.inputEncoding, configuration: try XCTUnwrap(arch.engram))
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: batch.batchSize))
        try batch.boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer {
                try indexer.computeIndices(positions: batch.batchSize, planes: planes, into: $0)
            }
        }
        let heads = indexer.totalHeads
        return (0..<heads).map { head in
            var rows = Set<Int>()
            for position in 0..<batch.batchSize {
                for square in 0..<64 { rows.insert(Int(indices[(position * heads + head) * 64 + square])) }
            }
            return rows
        }
    }

    // MARK: - V1, V10: which graph each mode builds

    /// Protects: `dense` builds no touched-rows input and keeps a velocity
    /// for every trainable (today's graph); `touched_rows` adds the four
    /// per-table inputs and keeps no table velocity; on a model without
    /// Engram, `touched_rows` builds the plain graph and keeps every
    /// velocity.
    /// Fails if: dense mode grows a touched-rows input, or the layouts drift.
    func testEachModeBuildsItsOwnGraphAndVelocityLayout() throws {
        try requireMetal()
        func touchedPlaceholders(_ trainer: ChessTrainer) -> [String] {
            trainer.network.graph.placeholderTensors.map(\.operation.name).filter { $0.contains("_touched_") }
        }
        let arch = try Self.engramArchitecture()
        let trainables = arch.trainableTensorPlan().count
        let tables = Self.tableTrainableIndices(arch).count
        XCTAssertEqual(tables, 2)

        let dense = try Self.makeTrainer(arch, .dense, momentum: 0)
        XCTAssertEqual(touchedPlaceholders(dense), [])
        XCTAssertEqual(dense.velocityLayout, .everyTrainable)
        XCTAssertEqual(dense.engramTableUpdate, .dense)

        let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0)
        XCTAssertEqual(touchedPlaceholders(touched).count, 4 * tables, touchedPlaceholders(touched).description)
        XCTAssertEqual(touched.velocityLayout, .everyTrainableExceptEngramTables)
        XCTAssertEqual(touched.velocityLayout.velocityTrainableIndices(arch).count, trainables - tables)

        let plainArch = try Self.plainArchitecture()
        let plain = try Self.makeTrainer(plainArch, .touchedRows, momentum: 0)
        XCTAssertEqual(touchedPlaceholders(plain), [])
        XCTAssertEqual(plain.velocityLayout, .everyTrainable)
        XCTAssertThrowsError(try plain.requireEngramTableOptimizer(.denseWithMomentum))
        XCTAssertNoThrow(try plain.requireEngramTableOptimizer(try EngramTableOptimizer(update: .touchedRows, momentum: false)))
    }

    /// Protects: on a model without Engram the two modes train identically,
    /// bit for bit (V10).
    func testAPlainModelTrainsTheSameInBothModes() async throws {
        try requireMetal()
        let arch = try Self.plainArchitecture()
        let dense = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let denseBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let touchedBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for _ in 0..<3 {
            try await Self.step(dense, denseBuffer)
            try await Self.step(touched, touchedBuffer)
        }
        let a = try await dense.exportTrainerWeights(), b = try await touched.exportTrainerWeights()
        XCTAssertEqual(a.count, b.count)
        XCTAssertEqual(Self.differing(a, b, names: (0..<a.count).map { "tensor \($0)" }), [])
    }

    // MARK: - V2: μ = 0 equality with dense

    /// Protects: with momentum 0, a clip scale of exactly 1 and table decay
    /// on, a touched-rows trainer and a dense one trained on the same batches
    /// hold bit-identical fp32 masters, working weights and (non-table)
    /// velocities after every step — the touched update is the dense update
    /// at μ = 0, by construction (table decay off; with it on dense also
    /// decays unlooked rows). A dense-vs-dense pair is the control: two
    /// identical runs repeat on this GPU.
    /// Fails if: the compact gradient, the per-row update, the scatter, the
    /// split working sync or the padding differs from dense anywhere.
    func testAtMomentumZeroTouchedRowsEqualsDenseBitForBit() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let names = arch.weightTensorPlan().map(\.name)
        // Table decay off: with it on, dense also decays the rows a step did
        // not look up, which touched rows by design does not.
        let dense = try Self.makeTrainer(arch, .dense, momentum: 0, tableDecay: false)
        let control = try Self.makeTrainer(arch, .dense, momentum: 0, tableDecay: false)
        let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0, tableDecay: false)
        let buffers = (0..<3).map { _ in RelativeGradientCapFixture.makeReplayBuffer(arch: arch) }
        for stepIndex in 1...5 {
            try await Self.step(dense, buffers[0])
            try await Self.step(control, buffers[1])
            try await Self.step(touched, buffers[2])
            let d = try await Self.state(dense), c = try await Self.state(control), t = try await Self.state(touched)
            XCTAssertEqual(Self.differing(d.base, c.base, names: names), [], "control: dense repeats at step \(stepIndex)")
            XCTAssertEqual(Self.differing(d.base, t.base, names: names), [], "masters at step \(stepIndex)")
            for (trainable, velocity) in t.velocity {
                XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(d.velocity[trainable])),
                              "velocity of \(names[trainable]) at step \(stepIndex)")
            }
            let dw = try await dense.network.exportWeights(), tw = try await touched.network.exportWeights()
            XCTAssertEqual(Self.differing(dw, tw, names: names), [], "working weights at step \(stepIndex)")
        }
    }

    // MARK: - V3: with momentum, a touched step is a dense step at zero table velocity

    /// Protects: at μ = 0.9 (every other trainable keeps momentum), one
    /// touched-rows step equals one dense step taken from the same state with
    /// the tables' velocity at zero — the conversion a mode change across a
    /// resume makes — bit for bit, table decay off, with a gap of several steps
    /// between a row's lookups; and the same with the clip active, within
    /// the last bits the two global-norm reductions may differ by.
    /// Fails if: the tables get momentum, the other trainables lose theirs,
    /// the converted state is wrong, or the clip scale reaches the tables
    /// differently.
    func testWithMomentumATouchedStepIsADenseStepFromZeroTableVelocity() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let names = arch.weightTensorPlan().map(\.name)
        for clip in [Self.noClip, Float(0.05)] {
            // Table decay off, as in the μ = 0 test.
            let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9, clip: clip, tableDecay: false)
            let dense = try Self.makeTrainer(arch, .dense, momentum: 0.9, clip: clip, tableDecay: false)
            let touchedBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
            let denseBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
            for _ in 0..<4 {
                try await Self.step(touched, touchedBuffer)
                // Advances the dense trainer's buffer to the same batch.
                try await Self.step(dense, denseBuffer)
            }
            let snapshot = try await touched.exportResumeSnapshot()
            try await dense.restoreExactly(from: snapshot, schedule: .keepConfigured)
            let converted = try await Self.state(dense)
            for table in Self.tableTrainableIndices(arch) {
                XCTAssertTrue(try XCTUnwrap(converted.velocity[table]).allSatisfy { $0 == 0 }, "\(names[table]) velocity starts at 0")
            }
            try await Self.step(touched, touchedBuffer)
            try await Self.step(dense, denseBuffer)
            let t = try await Self.state(touched), d = try await Self.state(dense)
            if clip == Self.noClip {
                XCTAssertEqual(Self.differing(t.base, d.base, names: names), [], "masters, clip inactive")
                for (trainable, velocity) in t.velocity {
                    XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(d.velocity[trainable])), "velocity of \(names[trainable])")
                }
            } else {
                for (index, pair) in zip(t.base, d.base).enumerated() {
                    var worst: Float = 0, scale: Float = 0
                    for (a, b) in zip(pair.0, pair.1) {
                        worst = max(worst, abs(a - b))
                        scale = max(scale, abs(b))
                    }
                    XCTAssertLessThanOrEqual(worst, 1e-5 * max(scale, 1), "\(names[index]), clip active")
                }
            }
        }
    }

    // MARK: - V4, V5: untouched rows never move

    /// Protects: over several touched-rows steps with momentum and table
    /// decay on, every table row no step looked up keeps its fp32 master and
    /// its working value bit for bit, and the last step's looked-up rows do
    /// move. Padding slots repeat a looked-up row, so no row outside a
    /// batch's set is ever written.
    /// Fails if: a scatter writes a row outside the unique set, padding
    /// writes another row, or any full-table pass (decay, momentum, working
    /// sync) remains.
    func testRowsNoStepLookedUpStayBitForBit() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let plan = arch.weightTensorPlan()
        let trainer = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let before = try await Self.state(trainer).base
        let workingBefore = try await trainer.network.exportWeights()
        var looked: [Set<Int>] = []
        var lastRows: [Set<Int>] = []
        for _ in 0..<3 {
            try await Self.step(trainer, buffer)
            lastRows = try await Self.lastBatchRows(trainer)
            looked = looked.isEmpty ? lastRows : zip(looked, lastRows).map { $0.union($1) }
        }
        let after = try await Self.state(trainer).base
        let workingAfter = try await trainer.network.exportWeights()
        for (head, table) in Self.tableTrainableIndices(arch).enumerated() {
            let width = plan[table].shape[1], rows = plan[table].shape[0]
            var movedOutside = 0, workingMovedOutside = 0, movedInside = 0
            for row in 0..<rows {
                let range = (row * width)..<((row + 1) * width)
                let moved = !Self.bitIdentical(Array(after[table][range]), Array(before[table][range]))
                let workingMoved = !Self.bitIdentical(Array(workingAfter[table][range]), Array(workingBefore[table][range]))
                if looked[head].contains(row) {
                    if lastRows[head].contains(row) && moved { movedInside += 1 }
                } else {
                    if moved { movedOutside += 1 }
                    if workingMoved { workingMovedOutside += 1 }
                }
            }
            XCTAssertEqual(movedOutside, 0, "\(plan[table].name): masters of rows never looked up moved")
            XCTAssertEqual(workingMovedOutside, 0, "\(plan[table].name): working rows never looked up moved")
            XCTAssertGreaterThan(movedInside, lastRows[head].count / 2, "\(plan[table].name): looked-up rows move")
        }
    }

    // MARK: - V8: save and resume

    /// Protects: a touched-rows run exported after step 3 and continued in a
    /// new touched-rows trainer equals the uninterrupted run at step 6 bit
    /// for bit, through a trainer file encoded and decoded with no table
    /// velocity (`TrainerVelocityLayout.everyTrainableExceptEngramTables`).
    /// Fails if: the export, the file layout, the restore or the per-step
    /// inputs carry state the uninterrupted run does not have.
    func testATouchedRowsRunResumesExactlyThroughAFile() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let names = arch.weightTensorPlan().map(\.name)
        let uninterrupted = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let first = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let resumed = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let buffers = (0..<3).map { _ in RelativeGradientCapFixture.makeReplayBuffer(arch: arch) }
        for _ in 0..<3 {
            try await Self.step(uninterrupted, buffers[0])
            try await Self.step(first, buffers[1])
            try await Self.step(resumed, buffers[2])
        }
        let snapshot = try await first.exportResumeSnapshot()
        let data = try SafetensorsModelIO.encode(
            modelID: "20261204-1-TCHD", createdAtUnix: 1_790_000_000,
            metadata: ModelCheckpointMetadata(creator: "test", trainingStep: nil, parentModelID: "", notes: "touched"),
            weights: snapshot.trainerWeights, architecture: arch, includesVelocity: true,
            lineage: try LineageRecord.forTests(trainerCompletedSteps: nil, corpus: nil))
        let tensorNames = Set(try SafetensorsFile.decode(data).0.map(\.name))
        for table in Self.tableTrainableIndices(arch) {
            XCTAssertFalse(tensorNames.contains(SafetensorsModelIO.velocityTensorName(forTrainable: names[table])))
        }
        let decoded = try SafetensorsModelIO.decode(data, valueHead: .asStored, source: "touched.safetensors")
        XCTAssertEqual(decoded.file.weights.count, snapshot.trainerWeights.count)
        XCTAssertEqual(Self.differing(decoded.file.weights, snapshot.trainerWeights,
                                      names: (0..<snapshot.trainerWeights.count).map { "tensor \($0)" }), [])
        XCTAssertNoThrow(try LayerHealth.summarizeTrainerState(arch: arch, trainerWeights: decoded.file.weights))

        var fromFile = snapshot
        fromFile.trainerWeights = decoded.file.weights
        try await resumed.restoreExactly(from: fromFile, schedule: .keepConfigured)
        for _ in 0..<3 {
            try await Self.step(uninterrupted, buffers[0])
            try await Self.step(resumed, buffers[2])
        }
        let a = try await uninterrupted.exportTrainerWeights(), b = try await resumed.exportTrainerWeights()
        XCTAssertEqual(Self.differing(a, b, names: (0..<a.count).map { "tensor \($0)" }), [])
    }

    /// Protects: a dense trainer state loads into a touched-rows trainer
    /// (table velocity dropped) and a touched-rows state into a dense one
    /// (table velocity zero), every other tensor bit for bit; a state of
    /// neither layout is refused.
    func testTrainerStateLoadsAcrossModes() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let tables = Set(Self.tableTrainableIndices(arch))
        let dense = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        try await Self.step(dense, buffer)
        try await Self.step(dense, buffer)
        let denseState = try await Self.state(dense)
        XCTAssertTrue(tables.allSatisfy { denseState.velocity[$0]?.contains { $0 != 0 } ?? false }, "dense tables have momentum")

        let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        try await touched.loadTrainerWeights(try await dense.exportTrainerWeights())
        let touchedState = try await Self.state(touched)
        XCTAssertEqual(Self.differing(touchedState.base, denseState.base, names: arch.weightTensorPlan().map(\.name)), [])
        XCTAssertEqual(Set(touchedState.velocity.keys), Set(denseState.velocity.keys).subtracting(tables))
        for (trainable, velocity) in touchedState.velocity {
            XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(denseState.velocity[trainable])))
        }

        let back = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        try await back.loadTrainerWeights(try await touched.exportTrainerWeights())
        let backState = try await Self.state(back)
        for table in tables {
            XCTAssertTrue(try XCTUnwrap(backState.velocity[table]).allSatisfy { $0 == 0 })
        }
        for (trainable, velocity) in touchedState.velocity {
            XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(backState.velocity[trainable])))
        }

        var broken = try await dense.exportTrainerWeights()
        broken.removeLast()
        do {
            try await back.loadTrainerWeights(broken)
            XCTFail("a trainer state of neither layout loaded")
        } catch {}
    }

    // MARK: - V9: rebuild

    /// Protects: rebuilding a trainer for the other mode keeps its weights,
    /// masters, clock and every non-table velocity bit for bit, converts the
    /// table velocity, and builds the other graph; a later step trains.
    func testRebuildForTheOtherModeKeepsTheState() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let names = arch.weightTensorPlan().map(\.name)
        let trainer = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        try await Self.step(trainer, buffer)
        try await Self.step(trainer, buffer)
        let before = try await Self.state(trainer)
        let workingBefore = try await trainer.network.exportWeights()
        let clock = trainer.completedTrainSteps
        let identity = ModelID(value: "20261205-1-RBLD")
        trainer.identifier = identity

        let touchedOptimizer = try EngramTableOptimizer(update: .touchedRows, momentum: false)
        let rebuilt = try await trainer.rebuild(forEngramTableOptimizer: touchedOptimizer)
        XCTAssertTrue(rebuilt)
        XCTAssertEqual(trainer.engramTableUpdate, .touchedRows)
        XCTAssertEqual(trainer.completedTrainSteps, clock)
        // The weights are the same, so their identity is re-stamped: exports
        // that attribute the weights still accept the trainer.
        XCTAssertEqual(trainer.identifier, identity)
        XCTAssertFalse(trainer.weightIdentityState.awaitingIdentity)
        let after = try await Self.state(trainer)
        XCTAssertEqual(Self.differing(after.base, before.base, names: names), [])
        let workingAfter = try await trainer.network.exportWeights()
        XCTAssertEqual(Self.differing(workingAfter, workingBefore, names: names), [])
        for (trainable, velocity) in after.velocity {
            XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(before.velocity[trainable])), names[trainable])
        }
        XCTAssertNoThrow(try trainer.requireEngramTableOptimizer(touchedOptimizer))
        XCTAssertThrowsError(try trainer.requireEngramTableOptimizer(.denseWithMomentum))
        let unchanged = try await trainer.rebuild(forEngramTableOptimizer: touchedOptimizer)
        XCTAssertFalse(unchanged)
        try await Self.step(trainer, buffer)

        let back = try await trainer.rebuild(forEngramTableOptimizer: .denseWithMomentum)
        XCTAssertTrue(back)
        let dense = try await Self.state(trainer)
        for table in Self.tableTrainableIndices(arch) {
            XCTAssertTrue(try XCTUnwrap(dense.velocity[table]).allSatisfy { $0 == 0 })
        }
    }

    // MARK: - V7: [DYNAMICS]

    /// Protects: on a sampled touched-rows step the tables' layers print
    /// `v:n/a,cos:n/a` with a finite gradient norm and relative update, and
    /// every other layer prints numbers; sampled and unsampled steps update
    /// the weights identically.
    func testDynamicsReadingUnderTouchedRows() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let sampled = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let unsampled = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let a = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let b = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        try await Self.step(sampled, a)
        try await Self.step(unsampled, b)
        sampled.requestDynamicsSample()
        try await Self.step(sampled, a)
        try await Self.step(unsampled, b)
        let drained = try XCTUnwrap(sampled.dynamicsLog.drain())
        let line = drained.sample.line
        for name in ["engram0.table0", "engram0.table1"] {
            let field = try XCTUnwrap(line.split(separator: " ").first { $0.hasPrefix("\(name)=") }, line)
            XCTAssertTrue(field.contains(",v:n/a,") && field.hasSuffix(",cos:n/a"), String(field))
            XCTAssertFalse(field.contains("g:0,"), String(field))
        }
        XCTAssertFalse(line.contains("nonfinite"), line)
        let valueLayer = try XCTUnwrap(line.split(separator: " ").first { $0.hasPrefix("engram0.value=") }, line)
        XCTAssertFalse(valueLayer.contains("n/a"), String(valueLayer))
        let x = try await sampled.exportTrainerWeights(), y = try await unsampled.exportTrainerWeights()
        XCTAssertEqual(Self.differing(x, y, names: (0..<x.count).map { "tensor \($0)" }), [])
    }

    // MARK: - V12: random-data step

    /// Protects: the random-data step (`--train-variant-benchmark`) derives
    /// the compact inputs from its drawn indices and trains, finite.
    func testTheRandomDataStepTrainsUnderTouchedRows() async throws {
        try requireMetal()
        let trainer = try Self.makeTrainer(try Self.engramArchitecture(), .touchedRows, momentum: 0.9)
        for _ in 0..<2 {
            let timing = try await trainer.trainStep(batchSize: 16)
            XCTAssertTrue(timing.loss.isFinite)
        }
    }

    // MARK: - The parameter's declaration

    /// Protects: the enum and the parameter's declared range agree, the
    /// default and pre-feature value are dense, and the parameter is not
    /// live (it decides the graph).
    func testTheParameterDeclaration() {
        XCTAssertEqual(EngramTableUpdateParameter.declaredDefault, 0)
        XCTAssertEqual(EngramTableUpdate.parameterRawValueRange, 0...1)
        XCTAssertFalse(EngramTableUpdateParameter.definition.liveTunable)
        let resolved = TrainingParameterResolution.resolve(EngramTableUpdateParameter.self, saved: nil, current: 1)
        XCTAssertEqual(resolved.applied, 0)
        XCTAssertEqual(resolved.source, .preFeature)
        XCTAssertEqual(EngramTableUpdate(logToken: "touched_rows"), .touchedRows)
        XCTAssertNil(EngramTableUpdate(logToken: "sparse"))
    }

    /// Protects: `--train-variant-benchmark --engram-table-update` parses
    /// both modes, refuses another word, and defaults to dense.
    func testTheBenchmarkFlag() throws {
        XCTAssertEqual(try TrainVariantBenchmarkCLI.parseOptions(["--train-variant-benchmark"]).engramTableUpdate, .dense)
        let touched = try TrainVariantBenchmarkCLI.parseOptions(
            ["--train-variant-benchmark", "--engram-table-update", "touched_rows", "--engram-table-momentum", "off"])
        XCTAssertEqual(touched.engramTableUpdate, .touchedRows)
        XCTAssertFalse(touched.engramTableMomentum)
        XCTAssertThrowsError(try TrainVariantBenchmarkCLI.parseOptions(
            ["--train-variant-benchmark", "--engram-table-update", "touched_rows"]), "touched rows with momentum on")
        XCTAssertThrowsError(try TrainVariantBenchmarkCLI.parseOptions(
            ["--train-variant-benchmark", "--engram-table-update", "sparse"]))
    }

    // MARK: - engram_table_momentum

    /// Protects: `dense` with table momentum off trains exactly like
    /// `touched_rows` (both: the tables step by their clipped gradient alone)
    /// — bit for bit on masters, working weights and every other velocity,
    /// at μ = 0.9 for the other tensors and table decay off (with decay on,
    /// dense also decays rows no step looked up, by design); the tables keep
    /// no velocity.
    /// Fails if: dense without momentum keeps a table velocity or carries any
    /// momentum into the tables, or the two updates differ.
    func testDenseWithoutTableMomentumEqualsTouchedRowsBitForBit() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let names = arch.weightTensorPlan().map(\.name)
        let dense = try Self.makeTrainer(arch, .dense, momentum: 0.9, tableDecay: false, tableMomentum: false)
        let touched = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9, tableDecay: false)
        XCTAssertEqual(dense.velocityLayout, .everyTrainableExceptEngramTables)
        let a = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let b = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        for stepIndex in 1...4 {
            try await Self.step(dense, a)
            try await Self.step(touched, b)
            let d = try await dense.exportTrainerWeights(), t = try await touched.exportTrainerWeights()
            XCTAssertEqual(Self.differing(d, t, names: (0..<d.count).map { "tensor \($0)" }), [], "step \(stepIndex)")
            let dw = try await dense.network.exportWeights(), tw = try await touched.network.exportWeights()
            XCTAssertEqual(Self.differing(dw, tw, names: names), [], "working weights at step \(stepIndex)")
        }
    }

    /// Protects: `touched_rows` with table momentum on is refused by name at
    /// every entry point — the optimizer value, the validated run
    /// hyperparameters and the trainer built from them — never trained
    /// silently without the momentum it asks for.
    func testTouchedRowsWithTableMomentumIsRefused() async throws {
        XCTAssertThrowsError(try EngramTableOptimizer(update: .touchedRows, momentum: true)) { error in
            XCTAssertEqual(error as? EngramTableOptimizer.ConfigurationError, .touchedRowsWithMomentum)
        }
        XCTAssertNoThrow(try EngramTableOptimizer(update: .touchedRows, momentum: false))
        XCTAssertNoThrow(try EngramTableOptimizer(update: .dense, momentum: false))
        var hyperparameters = TrainerHyperparameters(await TrainingParameters.shared.snapshot())
        hyperparameters.engramTableUpdate = .touchedRows
        hyperparameters.engramTableMomentum = true
        XCTAssertThrowsError(try hyperparameters.engramTableOptimizer())
        XCTAssertThrowsError(try ChessTrainer(dropoutStream: DCMRandom(seed: 1), hyperparameters: hyperparameters,
                                              arch: try Self.engramArchitecture(), initialization: .seeded(initSeed: 1)))
    }

    /// Protects: a trainer state with table momentum loads into a dense
    /// trainer without it (table velocity dropped) and back (zero), every
    /// other tensor bit for bit — the momentum switch handled like the mode.
    func testTrainerStateLoadsAcrossTheMomentumSwitch() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let tables = Set(Self.tableTrainableIndices(arch))
        let withMomentum = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        try await Self.step(withMomentum, buffer)
        let source = try await Self.state(withMomentum)
        let without = try Self.makeTrainer(arch, .dense, momentum: 0.9, tableMomentum: false)
        try await without.loadTrainerWeights(try await withMomentum.exportTrainerWeights())
        let dropped = try await Self.state(without)
        XCTAssertEqual(Set(dropped.velocity.keys), Set(source.velocity.keys).subtracting(tables))
        XCTAssertEqual(Self.differing(dropped.base, source.base, names: arch.weightTensorPlan().map(\.name)), [])
        let back = try Self.makeTrainer(arch, .dense, momentum: 0.9)
        try await back.loadTrainerWeights(try await without.exportTrainerWeights())
        let zeroed = try await Self.state(back)
        for table in tables {
            XCTAssertTrue(try XCTUnwrap(zeroed.velocity[table]).allSatisfy { $0 == 0 })
        }
        for (trainable, velocity) in dropped.velocity {
            XCTAssertTrue(Self.bitIdentical(velocity, try XCTUnwrap(zeroed.velocity[trainable])))
        }
    }

    // MARK: - Trainer files without table momentum (review fixes)

    /// A trainer-state file of an Engram model whose tables have no
    /// velocity (`everyTrainableExceptEngramTables`): the fixture file with
    /// its table velocities removed, re-encoded.
    private static func momentumFreeTrainerFile(_ arch: NetworkArchitecture) throws -> Data {
        let dense = try DeriveTrainerStateTests.trainerFile(arch)
        let (tensors, decodedMetadata) = try SafetensorsFile.decode(dense)
        var metadata = decodedMetadata
        metadata.removeValue(forKey: SafetensorsFile.contentHashKey)
        let tableVelocities = Set(TrainerVelocityLayout.everyTrainable.velocityTensorNames(arch))
            .subtracting(TrainerVelocityLayout.everyTrainableExceptEngramTables.velocityTensorNames(arch))
        XCTAssertFalse(tableVelocities.isEmpty)
        return try SafetensorsFile.encode(tensors: tensors.filter { !tableVelocities.contains($0.name) }, metadata: metadata)
    }

    private static func offThePool<T>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async { continuation.resume(with: Result { try work() }) }
        }
    }

    /// Protects: grafting another Engram branch onto a trainer file without
    /// table momentum keeps that layout — no velocity for any table, copied
    /// or new — and the output loads back with exactly that velocity set.
    /// Fails if: the graft writes zero table velocities back into the file.
    func testAGraftOntoAMomentumFreeTrainerFileKeepsItsLayout() async throws {
        try requireMetal()
        let sourceArch = try GraftTrainerStateTests.withEngram(try DeriveTrainerStateTests.bf16Architecture())
            .resolvingEngramHashSeeds(initSeed: 5)
        let source = try Self.momentumFreeTrainerFile(sourceArch)
        let target = try GraftTrainerStateTests.withEngram(sourceArch, name: "engram1", insertion: .afterStem)
        let result = try await Self.offThePool {
            let fresh = try GraftFreshTarget.build(architecture: target, initSeed: 77)
            return try ModelDerivation.graft(
                sourceData: source, sourceName: "trainer.safetensors", fresh: fresh, targetLabel: "engram target",
                targetPreset: nil, map: .empty, initSeedOrigin: .entered, newModelID: "20261205-5-GRMF",
                createdAtUnix: 1_790_002_000, build: "test", invocationArguments: ["test"], renamedTo: nil)
        }
        let (written, _) = try SafetensorsFile.decode(result.data)
        let velocityNames = Set(written.map(\.name).filter { $0.hasPrefix("opt.") })
        XCTAssertEqual(velocityNames,
                       Set(TrainerVelocityLayout.everyTrainableExceptEngramTables.velocityTensorNames(result.targetArchitecture)))
        XCTAssertFalse(velocityNames.contains { $0.contains(".table") }, velocityNames.sorted().description)
        let decoded = try SafetensorsModelIO.decode(result.data, valueHead: .asStored)
        XCTAssertNoThrow(try LayerHealth.summarizeTrainerState(arch: result.targetArchitecture, trainerWeights: decoded.file.weights))
    }

    /// Protects: a trainer file whose velocity set is neither layout — an
    /// unknown extra velocity, a missing one — or whose velocity has the
    /// wrong size, is refused at load, never read as the nearest layout.
    func testAnUnrecognizedVelocitySetIsRefused() throws {
        let arch = try GraftTrainerStateTests.withEngram(try DeriveTrainerStateTests.bf16Architecture())
            .resolvingEngramHashSeeds(initSeed: 5)
        let dense = try DeriveTrainerStateTests.trainerFile(arch)
        XCTAssertNoThrow(try SafetensorsModelIO.decode(dense, valueHead: .asStored))
        XCTAssertNoThrow(try SafetensorsModelIO.decode(try Self.momentumFreeTrainerFile(arch), valueHead: .asStored))
        let (tensors, decodedMetadata) = try SafetensorsFile.decode(dense)
        var metadata = decodedMetadata
        metadata.removeValue(forKey: SafetensorsFile.contentHashKey)
        let extra = tensors + [SafetensorsTensor(name: "opt.bogus.velocity", shape: [3], data: [0, 0, 0])]
        XCTAssertThrowsError(try SafetensorsModelIO.decode(
            try SafetensorsFile.encode(tensors: extra, metadata: metadata), valueHead: .asStored))
        let firstVelocity = try XCTUnwrap(tensors.firstIndex { $0.name.hasPrefix("opt.") })
        var missing = tensors
        missing.remove(at: firstVelocity)
        XCTAssertThrowsError(try SafetensorsModelIO.decode(
            try SafetensorsFile.encode(tensors: missing, metadata: metadata), valueHead: .asStored))
        var resized = tensors
        let short = resized[firstVelocity]
        resized[firstVelocity] = SafetensorsTensor(name: short.name, shape: [short.data.count - 1],
                                                   data: Array(short.data.dropLast()))
        XCTAssertThrowsError(try SafetensorsModelIO.decode(
            try SafetensorsFile.encode(tensors: resized, metadata: metadata), valueHead: .asStored))
    }

    /// Protects: over several touched-rows steps with table decay on, each
    /// step changes exactly the rows that step looked up (recomputed here from
    /// the step's own batch through the indexer, independently of the
    /// trainer's compaction), comparing each step's before and after masters:
    /// a row absent from the step — looked up by an earlier step or never —
    /// keeps its bits, decay included, and every looked-up row moves (with
    /// decay on its update is never exactly zero).
    /// Fails if: a step decays or moves a row it did not look up, including
    /// one an earlier step touched.
    func testEachStepMovesExactlyItsOwnRows() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let plan = arch.weightTensorPlan()
        let trainer = try Self.makeTrainer(arch, .touchedRows, momentum: 0.9)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        var before = try await Self.state(trainer).base
        for stepIndex in 1...4 {
            try await Self.step(trainer, buffer)
            let rows = try await Self.lastBatchRows(trainer)
            let after = try await Self.state(trainer).base
            for (head, table) in Self.tableTrainableIndices(arch).enumerated() {
                let width = plan[table].shape[1]
                var movedAbsent = 0, unmovedLooked = 0
                for row in 0..<plan[table].shape[0] {
                    let range = (row * width)..<((row + 1) * width)
                    let moved = !Self.bitIdentical(Array(after[table][range]), Array(before[table][range]))
                    if rows[head].contains(row) {
                        if !moved { unmovedLooked += 1 }
                    } else if moved {
                        movedAbsent += 1
                    }
                }
                XCTAssertEqual(movedAbsent, 0, "\(plan[table].name) step \(stepIndex): rows the step did not look up moved")
                // Decay on: a looked-up row always moves (w·d ≠ 0 for these
                // nonzero rows), whatever its gradient.
                XCTAssertEqual(unmovedLooked, 0, "\(plan[table].name) step \(stepIndex): looked-up rows did not move")
            }
            before = after
        }
    }

    /// Protects: a rebuild re-stamps only an identity that named the
    /// trainer's weights; a trainer already awaiting its identity keeps
    /// waiting (exports that attribute weights keep refusing it).
    func testARebuildKeepsAnAwaitingIdentityAwaiting() async throws {
        try requireMetal()
        let trainer = try Self.makeTrainer(try Self.engramArchitecture(), .dense, momentum: 0.9)
        trainer.identifier = ModelID(value: "20261205-2-STAL")
        trainer.noteWeightsReplaced()
        XCTAssertTrue(trainer.weightIdentityState.awaitingIdentity)
        _ = try await trainer.rebuild(forEngramTableOptimizer: try EngramTableOptimizer(update: .touchedRows, momentum: false))
        XCTAssertTrue(trainer.weightIdentityState.awaitingIdentity)
    }

    /// Protects: a legacy LR schedule whose warmup and decay horizon each fit
    /// an Int but whose sum does not is a conversion error, not a trap.
    func testALegacyScheduleWhoseEndStepOverflowsIsRefused() {
        let legacy = LegacyLRSchedule(
            lrEnabled: true, lrPeriodSteps: 1000, lrCount: 1, lrMin: 0.002, lrMax: 0.02, lrInvert: false,
            momentumEnabled: false, momentumPeriodSteps: 1000, momentumCount: 1, momentumMin: 0.85,
            momentumMax: 0.95, momentumInvert: false, lrPeakEnd: 0.02, lrTroughEnd: 0.002,
            decayHorizonSteps: Int.max, momentumFollowsLRCycle: false, momentumFollowStartLow: 0.9,
            momentumFollowStartHigh: 0.9, momentumFollowEndLow: 0.9, momentumFollowEndHigh: 0.9, lrWarmupSteps: 10)
        XCTAssertThrowsError(try LRMomentumCycle.converting(legacy)) { error in
            XCTAssertTrue(error is LegacyLRScheduleConversionError, "\(error)")
        }
    }
}
