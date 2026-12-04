import XCTest
@testable import DrewsChessMachine

/// The `[DYNAMICS]` sums behind the training graph's conditional
/// (`ChessTrainer.buildTrainingDynamics`, owner decision 2026-12-04):
/// computed only on a step that samples them, the same weights either way,
/// and the right numbers when they are computed. Real-data steps on a bf16
/// Engram network (bf16 tables repeat bit for bit, plan recheck R1), so the
/// tables' gradient share is covered too.
final class TrainingDynamicsSampleTests: XCTestCase {

    private static let batchSize = RelativeGradientCapFixture.batchSize
    private static let momentum: Float = 0.5

    /// The current preset cut to 2 blocks of 32 channels, bf16, with one
    /// branch after block 0 whose value projection starts drawn (so the
    /// tables get a gradient from the first step).
    private static func architecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 2
        arch.blockGroups[0].channels = 32
        if arch.computeDataType != .bFloat16 {
            arch = try arch.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        }
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 11,
                             heads: [EngramHead(rows: 1 << 12, width: 8), EngramHead(rows: 1 << 11, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
            gate: .keyValueDot, storage: .modelComputeDtype)])
        try arch.validate()
        return arch
    }

    /// No clip (the clip scale is exactly 1), momentum `momentum`, decay
    /// `weightDecay` (the tables' too when `tableDecay`), so g = v_new − μ·v_old
    /// up to the fp32 rounding of that formula.
    private static func makeTrainer(_ arch: NetworkArchitecture, learningRate: Float = 0.05, momentum: Float = momentum,
                                    weightDecay: Float = 0, tableLRMultiplier: Float = 1,
                                    tableDecay: Bool = false) throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1),
            learningRate: learningRate,
            weightDecayC: weightDecay,
            gradClipMaxNorm: 1.0e9,
            momentumCoeff: momentum,
            sqrtBatchScalingForLR: false,
            lrWarmupSteps: 0,
            arch: arch,
            initialization: .seeded(initSeed: 5))
        trainer.engramTableLRMultiplier = tableLRMultiplier
        trainer.engramTableWeightDecay = tableDecay
        return trainer
    }

    private static func step(_ trainer: ChessTrainer, _ buffer: ReplayBuffer,
                             file: StaticString = #filePath, line: UInt = #line) async throws {
        let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: batchSize)
        XCTAssertNotNil(timing, "the fixture buffer holds more than one batch", file: file, line: line)
    }

    /// Protects: the conditional feeds nothing back — a trainer that samples
    /// the sums on every step ends bit-identical (masters and momentum) to
    /// one that never does, and only the sampling one has samples and an
    /// Engram gradient share, each named by its step.
    /// Fails if: the sums (or the recomputation inside the conditional)
    /// change the update, the clip or the norms, or a step samples unasked.
    func testSamplingChangesNoWeightAndOnlyRequestedStepsSample() async throws {
        let arch = try Self.architecture()
        let sampling = try Self.makeTrainer(arch)
        let skipping = try Self.makeTrainer(arch)
        let samplingBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let skippingBuffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        var lastSample: TrainingDynamicsSample?
        for trainerStep in 1...3 {
            sampling.requestDynamicsSample()
            try await Self.step(sampling, samplingBuffer)
            try await Self.step(skipping, skippingBuffer)
            let drained = try XCTUnwrap(sampling.dynamicsLog.drain(), "step \(trainerStep) was asked to sample")
            XCTAssertEqual(drained.sample.trainerStep, trainerStep)
            XCTAssertEqual(drained.replacedUndrained, 0)
            lastSample = drained.sample
            XCTAssertNil(skipping.dynamicsLog.drain(), "step \(trainerStep) is not a fixed line step and was not asked")
        }
        let samplingCut = await sampling.readEngramStepLineCut(onlyIfStepsLanded: false, dynamicsSample: lastSample)
        let skippingCut = await skipping.readEngramStepLineCut(onlyIfStepsLanded: false, dynamicsSample: nil)
        let share = try XCTUnwrap(samplingCut?.windows.first?.gradientShare)
        XCTAssertEqual(share.trainerStep, 3)
        XCTAssertGreaterThan(share.share, 0)
        XCTAssertNil(try XCTUnwrap(skippingCut?.windows.first).gradientShare)

        let a = try await sampling.exportTrainerWeights()
        let b = try await skipping.exportTrainerWeights()
        XCTAssertEqual(a.count, b.count)
        for (index, (x, y)) in zip(a, b).enumerated() {
            XCTAssertEqual(x.map(\.bitPattern), y.map(\.bitPattern), "trainer tensor \(index)")
        }
    }

    /// Protects: a request is taken by the one step that honours it.
    /// Fails if: a request keeps every later step sampling (the cost the
    /// change removed) or is lost before a step runs.
    func testARequestSamplesExactlyTheNextStep() async throws {
        let arch = try Self.architecture()
        let trainer = try Self.makeTrainer(arch)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        trainer.requestDynamicsSample()
        trainer.requestDynamicsSample()
        try await Self.step(trainer, buffer)
        try await Self.step(trainer, buffer)
        let drained = try XCTUnwrap(trainer.dynamicsLog.drain())
        XCTAssertEqual(drained.sample.trainerStep, 1)
        XCTAssertEqual(drained.replacedUndrained, 0, "step 2 did not sample")
    }

    /// Protects: the sampled numbers are the step's: ‖g‖ (g = v_new − μ·v_old
    /// with no clip), ‖v_new‖, ‖Δw‖/‖w_old‖ and cos(g, v_old), per layer, from
    /// the masters and momentum read before and after the step.
    /// Fails if: the conditional reads post-update variables for an old
    /// value, the wrong gradient, or another update than the one applied.
    func testSampledNormsMatchTheStepTheOptimizerApplied() async throws {
        try await Self.assertSampledReadingMatchesTheStep(try Self.makeTrainer(try Self.architecture()), momentum: Self.momentum)
    }

    /// Protects: at the table decay boundary lr·multiplier·d = 1 (a valid
    /// update: w_new = −v_new) the sampled reading is finite and exact. A
    /// reading reconstructed backwards through 1 − lr·d divided by zero
    /// there and printed the whole network `nonfinite`.
    /// Fails if: the conditional divides by 1 − lr·d again, or misreads a
    /// decayed table's update.
    func testTheTableDecayBoundaryGivesAFiniteExactReading() async throws {
        let trainer = try Self.makeTrainer(try Self.architecture(), learningRate: 0.1, weightDecay: 1,
                                           tableLRMultiplier: 10, tableDecay: true)
        try await Self.assertSampledReadingMatchesTheStep(trainer, momentum: Self.momentum)
    }

    /// Protects: a momentum far below the gradient (μ·v_old lost in v_new's
    /// fp32 rounding) still gives the true cosine of g with v_old, because
    /// the conditional reads μ·v_old itself. Recovering it as v_new − c·g
    /// returned 0 there (an undefined cosine) or noise.
    /// Fails if: μ·v_old is reconstructed from v_new again.
    func testATinyMomentumKeepsItsCosine() async throws {
        let tiny: Float = 1.0e-9
        let trainer = try Self.makeTrainer(try Self.architecture(), momentum: tiny)
        try await Self.assertSampledReadingMatchesTheStep(trainer, momentum: tiny)
    }

    /// One unsampled step (so v_old is non-zero), then a sampled one; every
    /// layer's reading against an independent computation from the trainer
    /// state read before and after it: g = v_new − μ·v_old (exact enough for
    /// the norms and cosine: for a tiny μ, v_new ≈ g), Δw = w_old − w_new.
    private static func assertSampledReadingMatchesTheStep(_ trainer: ChessTrainer, momentum: Float,
                                                           file: StaticString = #filePath, line: UInt = #line) async throws {
        let arch = trainer.arch
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        try await Self.step(trainer, buffer)
        let trainables = trainer.network.trainableVariables.count
        let names = Array(arch.weightTensorPlan().prefix(trainables).map(\.name))
        let before = try await trainer.exportTrainerWeights()
        let baseCount = before.count - trainables
        trainer.requestDynamicsSample()
        try await Self.step(trainer, buffer)
        let after = try await trainer.exportTrainerWeights()
        let sample = try XCTUnwrap(trainer.dynamicsLog.drain(), file: file, line: line).sample
        XCTAssertEqual(sample.nonFiniteSums, 0, file: file, line: line)
        XCTAssertNotNil(sample.network, file: file, line: line)

        let layout = TrainingDynamicsLayout(tensorNames: names)
        var g2 = [Double](repeating: 0, count: layout.layerNames.count)
        var gv = g2, vOld2 = g2, vNew2 = g2, dw2 = g2, w2 = g2
        for tensor in 0..<trainables {
            let layer = layout.layerIndexOfTensor[tensor]
            let wOld = before[tensor], wNew = after[tensor]
            let vOld = before[baseCount + tensor], vNew = after[baseCount + tensor]
            for i in wOld.indices {
                let g = Double(vNew[i]) - Double(momentum) * Double(vOld[i])
                g2[layer] += g * g
                gv[layer] += g * Double(vOld[i])
                vOld2[layer] += Double(vOld[i]) * Double(vOld[i])
                vNew2[layer] += Double(vNew[i]) * Double(vNew[i])
                let dw = Double(wOld[i]) - Double(wNew[i])
                dw2[layer] += dw * dw
                w2[layer] += Double(wOld[i]) * Double(wOld[i])
            }
        }
        var checkedCosines = 0
        for (layer, name) in layout.layerNames.enumerated() {
            let reading = try XCTUnwrap(sample.layers[layer], name, file: file, line: line)
            assertClose(reading.gradientNorm, g2[layer].squareRoot(), "\(name) ‖g‖", file: file, line: line)
            assertClose(reading.velocityNorm, vNew2[layer].squareRoot(), "\(name) ‖v‖", file: file, line: line)
            if w2[layer] > 0 {
                assertClose(try XCTUnwrap(reading.relativeUpdate, name, file: file, line: line),
                            dw2[layer].squareRoot() / w2[layer].squareRoot(), "\(name) ‖Δw‖/‖w‖", file: file, line: line)
            }
            let gradientNorm = g2[layer].squareRoot(), oldVelocityNorm = vOld2[layer].squareRoot()
            if gradientNorm > 1e-6 && oldVelocityNorm > 1e-6 {
                let cosine = try XCTUnwrap(reading.cosine, "\(name) cos", file: file, line: line)
                XCTAssertEqual(cosine, gv[layer] / (gradientNorm * oldVelocityNorm), accuracy: 2e-3, "\(name) cos",
                               file: file, line: line)
                checkedCosines += 1
            }
        }
        XCTAssertGreaterThan(checkedCosines, 0, file: file, line: line)
        XCTAssertTrue(layout.layerNames.contains("engram0.table0"), "the tables are layers of their own", file: file, line: line)
    }

    /// Relative agreement to 1e-3: the reference is rebuilt from fp32 values
    /// the update rounded (v_new, w_new), the graph sums in fp32.
    private static func assertClose(_ actual: Double, _ expected: Double, _ what: String,
                                    file: StaticString = #filePath, line: UInt = #line) {
        let tolerance = max(1e-3 * abs(expected), 1e-9)
        XCTAssertEqual(actual, expected, accuracy: tolerance, what, file: file, line: line)
    }
}
