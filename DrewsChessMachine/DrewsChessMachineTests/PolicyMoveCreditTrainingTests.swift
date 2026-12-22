//
//  PolicyMoveCreditTrainingTests.swift
//  DrewsChessMachineTests
//
//  `policy_move_credit` in the training step and in a corpus-replay run: what
//  each mode weighs positions by, that the value head never sees a credit,
//  and that a run, its records and its resume carry the setting.
//

import XCTest
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

final class PolicyMoveCreditLossGraphTests: XCTestCase {

    /// Protects: the policy loss is up·playedMoveLoss + down·negativeBranch
    /// with the documented weights, against numbers worked out by hand, for a
    /// move better than expected, one worse and one exactly as expected.
    /// Fails if: the sign convention flips, a weight reaches the wrong
    /// branch, `uniform` keeps any advantage, or the blend cuts the gradient
    /// (which must be exactly the two weights).
    func testLossAndGradientMatchHandComputedValues() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let graph = MPSGraph()
        let shape: [NSNumber] = [3, 1]
        func bytes(_ values: [Float]) -> Data { values.withUnsafeBufferPointer { Data(buffer: $0) } }
        let playedMoveLoss = graph.variable(with: bytes([1, 2, 3]), shape: shape, dataType: .float32, name: "played")
        let negativeBranch = graph.variable(with: bytes([4, 5, 6]), shape: shape, dataType: .float32, name: "negative")
        let uniformWeight = graph.placeholder(shape: [1], dataType: .float32, name: "uniform")
        let built = HeadLossGraph.advantageWeightedPolicyLoss(
            graph: graph,
            advantage: graph.constant(bytes([2, -0.5, 0]), shape: shape, dataType: .float32),
            uniformWeight: uniformWeight, playedMoveLoss: playedMoveLoss, negativeBranchLoss: negativeBranch)
        let total = graph.reductionSum(with: built.lossPerPosition, axes: [0, 1], name: "total")
        let gradients = graph.gradients(of: total, with: [playedMoveLoss, negativeBranch], name: "gradients")
        let playedGradient = try XCTUnwrap(gradients[playedMoveLoss])
        let negativeGradient = try XCTUnwrap(gradients[negativeBranch])

        let expectations: [(uniform: Float, up: [Float], down: [Float], loss: [Float])] = [
            (0, [2, 0, 0], [0, 0.5, 0], [2, 2.5, 0]),
            (1, [1, 1, 1], [0, 0, 0], [1, 2, 3]),
        ]
        for expected in expectations {
            let feed = MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: bytes([expected.uniform]),
                                          shape: [1], dataType: .float32)
            let results = graph.run(
                feeds: [uniformWeight: feed],
                targetTensors: [built.weightUp, built.weightDown, built.lossPerPosition, playedGradient, negativeGradient],
                targetOperations: nil)
            func read(_ tensor: MPSGraphTensor) throws -> [Float] {
                ChessNetwork.readFloatsFP32(from: try XCTUnwrap(results[tensor]), count: 3)
            }
            let what = "uniform \(expected.uniform)"
            XCTAssertEqual(try read(built.weightUp), expected.up, what)
            XCTAssertEqual(try read(built.weightDown), expected.down, what)
            XCTAssertEqual(try read(built.lossPerPosition), expected.loss, what)
            XCTAssertEqual(try read(playedGradient), expected.up, what)
            XCTAssertEqual(try read(negativeGradient), expected.down, what)
        }
    }
}

final class PolicyMoveCreditStepTests: XCTestCase {

    /// The shared fixture's positions, refed so that each carries
    /// `credit(outcome)`; nil feeds them without credits.
    private func makeBuffer(credit: ((Float) -> Float)?) throws -> ReplayBuffer {
        let source = RelativeGradientCapFixture.makeReplayBuffer(arch: ResumeEquivalenceTests.architecture)
        let stride = source.floatsPerBoard
        struct Copy: Sendable {
            let boards: [Float], moves: [Int32], outcomes: [Float], plies: [UInt16], taus: [Float]
            let hashes: [UInt64], materials: [UInt8]
        }
        let copy = source.withSlotData { view in
            func array<T>(_ pointer: UnsafePointer<T>, _ count: Int) -> [T] { Array(UnsafeBufferPointer(start: pointer, count: count)) }
            return Copy(boards: array(view.boards, view.count * stride), moves: array(view.moves, view.count),
                        outcomes: array(view.outcomes, view.count), plies: array(view.plyIndex, view.count),
                        taus: array(view.samplingTau, view.count), hashes: array(view.stateHash, view.count),
                        materials: array(view.materialCount, view.count))
        }
        let n = copy.moves.count
        let buffer = ReplayBuffer(capacity: n, inputEncoding: ResumeEquivalenceTests.architecture.inputEncoding,
                                  sampler: DCMRandom(seed: 1))
        let credits = credit.map { copy.outcomes.map($0) }
        try copy.boards.withUnsafeBufferPointer { b in
        try copy.moves.withUnsafeBufferPointer { m in
        try copy.outcomes.withUnsafeBufferPointer { o in
        try copy.plies.withUnsafeBufferPointer { p in
        try copy.taus.withUnsafeBufferPointer { t in
        try copy.hashes.withUnsafeBufferPointer { h in
        try copy.materials.withUnsafeBufferPointer { mc in
        try (credits ?? []).withUnsafeBufferPointer { c in
            buffer.append(
                boards: try XCTUnwrap(b.baseAddress), policyIndices: try XCTUnwrap(m.baseAddress),
                plyIndices: try XCTUnwrap(p.baseAddress), samplingTaus: try XCTUnwrap(t.baseAddress),
                stateHashes: try XCTUnwrap(h.baseAddress), materialCounts: try XCTUnwrap(mc.baseAddress),
                gameLength: UInt16(n), workerId: 0, intraWorkerGameIndex: 0,
                outcomes: try XCTUnwrap(o.baseAddress), policyCredits: credits == nil ? nil : c.baseAddress, count: n)
        }}}}}}}}
        return buffer
    }

    private func makeTrainer(_ mode: PolicyMoveCredit) throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), policyMoveCredit: PolicyMoveCreditSettings(mode: mode, lambda: 0.8),
            lrWarmupSteps: 0, arch: ResumeEquivalenceTests.architecture, initialization: .seeded(initSeed: 9))
        // Every step reports the weight means, the first one included.
        trainer.batchStatsInterval = 1
        return trainer
    }

    /// The first step of a fresh trainer under `mode`, on the same batch
    /// every time.
    private func firstStep(_ mode: PolicyMoveCredit, credit: ((Float) -> Float)?) async throws
        -> (timing: TrainStepTiming, weights: [[Float]]) {
        let trainer = try makeTrainer(mode)
        let timing = try await RelativeGradientCapFixture.step(trainer, try makeBuffer(credit: credit))
        XCTAssertTrue(timing.hasDiagnostics, "premise: the step reports the weight means")
        return (timing, try await trainer.exportTrainerWeights())
    }

    private func assertSameWeights(_ a: [[Float]], _ b: [[Float]], _ what: String, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, what, line: line)
        for (index, (x, y)) in zip(a, b).enumerated() {
            let scale = max(y.map { abs($0) }.max() ?? 0, Float.leastNormalMagnitude)
            let worst = zip(x, y).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThanOrEqual(worst / scale, 1e-5, "\(what): tensor \(index)", line: line)
        }
    }

    /// Protects: `valueChange` differs from `gameResult` by its credits
    /// alone: with every credit equal to the result, the step is the same
    /// step. (A λ = 1 run is the plan's plumbing check and relies on this.)
    /// Fails if: the mode changes anything else, or `gameResult` reads the
    /// stored credits (its buffer here holds none).
    func testCreditsEqualToTheResultGiveTheGameResultStep() async throws {
        let result = try await firstStep(.gameResult, credit: nil)
        let credited = try await firstStep(.valueChange, credit: { $0 })
        XCTAssertEqual(credited.timing.policyLoss, result.timing.policyLoss, accuracy: 1e-5)
        XCTAssertEqual(credited.timing.valueLoss, result.timing.valueLoss, accuracy: 1e-5)
        XCTAssertEqual(credited.timing.policyWeightUpMean, result.timing.policyWeightUpMean, accuracy: 1e-5)
        XCTAssertEqual(credited.timing.policyWeightDownMean, result.timing.policyWeightDownMean, accuracy: 1e-5)
        XCTAssertGreaterThan(result.timing.policyWeightUpMean, 0)
        XCTAssertGreaterThan(result.timing.policyWeightDownMean, 0)
        assertSameWeights(credited.weights, result.weights, "after one step")
    }

    /// Protects: the value head trains on the game result whatever the
    /// credits say; only the policy loss sees them.
    /// Fails if: the credit is fed where `z` belongs, or `z` where the
    /// credit belongs.
    func testReversedCreditsChangeThePolicyLossOnly() async throws {
        let result = try await firstStep(.gameResult, credit: nil)
        let reversed = try await firstStep(.valueChange, credit: { -$0 })
        XCTAssertEqual(reversed.timing.valueLoss, result.timing.valueLoss, accuracy: 1e-5)
        XCTAssertGreaterThan(abs(reversed.timing.policyLoss - result.timing.policyLoss), 1e-3)
    }

    /// Protects: `uniform` is plain cross-entropy: weight 1 on every played
    /// move, none on the negative branch, for wins, draws and losses alike.
    /// Fails if: the advantage still leaks into either weight.
    ///
    /// The cross-entropy is measured through the untouched advantage path: a
    /// credit far above any value gives every position the same advantage,
    /// which its own normalization turns into a weight of 1 (within
    /// 1/credit).
    func testUniformIsTheMeanCrossEntropyOfThePlayedMoves() async throws {
        let uniform = try await firstStep(.uniform, credit: nil)
        XCTAssertEqual(uniform.timing.policyWeightUpMean, 1)
        XCTAssertEqual(uniform.timing.policyWeightDownMean, 0)
        let equallyCredited = try await firstStep(.valueChange, credit: { _ in 10_000 })
        XCTAssertEqual(equallyCredited.timing.policyWeightUpMean, 1, accuracy: 1e-3)
        XCTAssertEqual(uniform.timing.policyLoss, equallyCredited.timing.policyLoss, accuracy: 5e-3)
        XCTAssertGreaterThan(uniform.timing.policyLoss, 1, "premise: an untrained policy's cross-entropy")
    }

    /// Protects: a credit below the position's value pushes the played move
    /// down.
    /// Fails if: the advantage's sign is lost for stored credits.
    func testCreditsBelowTheValueWeighOnlyTheNegativeBranch() async throws {
        let step = try await firstStep(.valueChange, credit: { _ in -10_000 })
        XCTAssertEqual(step.timing.policyWeightUpMean, 0)
        XCTAssertEqual(step.timing.policyWeightDownMean, 1, accuracy: 1e-3)
    }

    /// Protects: the reported push-down weight is what the loss applied:
    /// none with the negative branch off, though half the advantages are
    /// negative.
    /// Fails if: the weight is reported before the branch is switched off, so
    /// a run without one looks as if it pushed moves down.
    func testNoPushDownIsReportedWithTheNegativeBranchOff() async throws {
        let trainer = try makeTrainer(.gameResult)
        trainer.negativeAdvantagePolicyLoss = .off
        let timing = try await RelativeGradientCapFixture.step(trainer, try makeBuffer(credit: nil))
        XCTAssertEqual(timing.policyWeightDownMean, 0)
        XCTAssertGreaterThan(timing.policyWeightUpMean, 0)
    }

    /// Protects: every mode trains on the same batches in the same row order,
    /// step after step; credits are read beside a batch, never instead of it.
    /// Fails if: the credit-reading draw picks, orders or copies rows
    /// differently from the plain one.
    func testEveryModeTrainsOnTheSameBatches() async throws {
        var baseline: [String] = []
        for mode in PolicyMoveCredit.allCases {
            let trainer = try makeTrainer(mode)
            let buffer = try makeBuffer(credit: mode == .valueChange ? { -0.5 * $0 } : nil)
            var hashes: [String] = []
            for step in 1...3 {
                _ = try await RelativeGradientCapFixture.step(trainer, buffer)
                let entry = await trainer.batchHashes.entry(forTrainerStep: step)
                hashes.append(try XCTUnwrap(entry, "\(mode.logToken) step \(step)").batchHash)
            }
            if mode == .gameResult {
                baseline = hashes
                XCTAssertEqual(Set(hashes).count, 3, "premise: three different batches")
            } else {
                XCTAssertEqual(hashes, baseline, mode.logToken)
            }
        }
    }

    /// Protects: a position fed without a credit fails the step before it
    /// changes anything.
    /// Fails if: NaN reaches the loss, or the step counts.
    func testAPositionWithoutACreditFailsTheStepUntrained() async throws {
        let trainer = try makeTrainer(.valueChange)
        let before = try await trainer.exportTrainerWeights()
        do {
            _ = try await trainer.trainStep(replayBuffer: try makeBuffer(credit: nil),
                                            batchSize: RelativeGradientCapFixture.batchSize)
            XCTFail("the step trained")
        } catch ChessTrainerError.policyCreditNotFinite(_, let credit) {
            XCTAssertTrue(credit.isNaN)
        }
        XCTAssertEqual(trainer.completedTrainSteps, 0)
        let after = try await trainer.exportTrainerWeights()
        XCTAssertEqual(after, before)
    }
}

@MainActor
final class PolicyMoveCreditReplayRunTests: XCTestCase {

    private var tempDir: URL!
    private var corpus: URL!
    private var startModel: URL!

    override func setUp() async throws {
        try await super.setUp()
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dcm-move-credit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        tempDir = dir
        corpus = try ResumeEquivalenceTests.writeCorpus(in: dir)
        startModel = try await ResumeEquivalenceTests.writeStartModel(in: dir)
    }

    override func tearDown() async throws {
        if let tempDir { try FileManager.default.removeItem(at: tempDir) }
        try await super.tearDown()
    }

    private func run(_ mode: PolicyMoveCredit, steps: Int, from start: URL, resumeExact: Bool = false,
                     accepting accepted: Set<ResumeGap> = [], out: String
    ) async throws -> (file: URL, result: CorpusReplayRunner.Result, stats: [[String: Any]]) {
        let results = tempDir.appendingPathComponent(out + ".json")
        let file = tempDir.appendingPathComponent(out + ".safetensors")
        let config = CorpusReplayConfig(
            corpusDirectories: [corpus], stepLimit: steps, epochs: nil, startModelPath: start.path,
            presetName: nil, startShard: nil, startGameIndex: nil, resumeExact: resumeExact, acceptInexact: accepted,
            outModelPath: file.path, overwriteOutModel: false, runModelID: "20261222-6-MCRD",
            output: try CliResultsOutput.preflight(url: results, overwriteAuthorized: false),
            runRandomSeed: RunRandomSeed.resolve(
                mode: .seeded, configuredSeed: 0xC4ED17, commandLineSeed: nil,
                drawSeed: { preconditionFailure("a seeded run never draws its seed") }))
        let params = try ReplayParams(TrainingParametersSnapshot.declaredDefaults(overriding: [
            TrainingBatchSize.id: .int(32), ReplayBufferCapacity.id: .int(2000),
            ReplayBufferMinPositionsBeforeTraining.id: .int(500), LRWarmupSteps.id: .int(5),
            KLProbeInterval.id: .int(0), BatchStatsInterval.id: .int(10),
            PolicyMoveCreditParameter.id: .int(mode.rawValue), PolicyMoveCreditLambda.id: .double(0.8),
        ]))
        let result = try await CorpusReplayRunner.runReplay(config: config, params: params, abort: ReplayAbortFlag())
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: results)) as? [String: Any])
        return (file, result, try XCTUnwrap(json["stats"] as? [[String: Any]]))
    }

    private func record(_ file: URL) throws -> LineageRecord {
        try XCTUnwrap(try CheckpointManager.loadModelFileAsStored(at: file).lineageParent.lineage.record)
    }

    /// Protects: runs that differ only in the credit mode are comparable
    /// step for step: they feed the same games, draw the same batches and end
    /// at the same place in the corpus; each says in `results.json` and in
    /// its file which signal it trained on. The run passes trainer step 25,
    /// so the value network's refresh runs inside the loop, and ends on step
    /// 50, the first step line that carries diagnostics.
    /// Fails if: staging changes when prefill or feeding stops, a save finds
    /// games not yet in the buffer, or a mode consumes a random draw.
    func testEveryModeFeedsAndDrawsTheSame() async throws {
        let steps = 50
        let baseline = try await run(.gameResult, steps: steps, from: startModel, out: "game-result")
        let baselineRecord = try record(baseline.file)
        for mode in [PolicyMoveCredit.valueChange, .uniform] {
            let other = try await run(mode, steps: steps, from: startModel, out: mode.logToken)
            XCTAssertEqual(other.result.steps, steps, mode.logToken)
            XCTAssertEqual(other.result.gamesFed, baseline.result.gamesFed, mode.logToken)
            XCTAssertEqual(other.result.positionsFed, baseline.result.positionsFed, mode.logToken)
            let otherRecord = try record(other.file)
            XCTAssertEqual(otherRecord.fed.corpus, baselineRecord.fed.corpus, "\(mode.logToken): corpus position and buffer fill")
            XCTAssertEqual(otherRecord.rng.streams?.samplerState, baselineRecord.rng.streams?.samplerState,
                           "\(mode.logToken): the same batch draws")
            let recorded = try ParameterValue.parametersObject(
                fromJSON: Data(try XCTUnwrap(otherRecord.parameters).snapshotJSON.utf8))
            XCTAssertEqual(recorded[PolicyMoveCreditParameter.id], .int(mode.rawValue))
            XCTAssertEqual(recorded[PolicyMoveCreditLambda.id], .double(0.8))

            let row = try XCTUnwrap(other.stats.last)
            XCTAssertEqual(row["policy_move_credit"] as? String, mode.logToken)
            let up = try XCTUnwrap(row["policy_weight_up_mean"] as? Double)
            let down = try XCTUnwrap(row["policy_weight_down_mean"] as? Double)
            switch mode {
            case .valueChange:
                XCTAssertEqual(row["policy_move_credit_lambda"] as? Double, 0.8)
                XCTAssertGreaterThan(up + down, 0)
                let stored = other.stats.compactMap { $0["policy_credit_positions"] as? Int }.reduce(0, +)
                XCTAssertGreaterThan(stored, 500, "the prefill and the fed games got credits")
                XCTAssertNotNil(row["policy_credit_evaluation_ms"] as? Double)
            case .uniform:
                XCTAssertEqual(up, 1)
                XCTAssertEqual(down, 0)
                XCTAssertNil(row["policy_move_credit_lambda"])
                XCTAssertNil(row["policy_credit_positions"])
            case .gameResult:
                XCTFail("the baseline is not compared with itself")
            }
        }
    }

    /// Protects: an exact resume of a `valueChange` run states that its
    /// buffer's credits are recomputed with later weights, and runs only when
    /// told to accept that.
    /// Fails if: the gap is not raised on this path, or an accepted resume
    /// cannot train on its rebuilt buffer.
    func testAnExactResumeOfAValueChangeRunNamesItsCredits() async throws {
        let first = try await run(.valueChange, steps: 4, from: startModel, out: "first")
        do {
            _ = try await run(.valueChange, steps: 3, from: first.file, resumeExact: true, out: "refused")
            XCTFail("the resume was not refused")
        } catch let refusal as CLIRunRefusal {
            XCTAssertTrue(refusal.message.contains("move_credit"), refusal.message)
        }
        let resumed = try await run(.valueChange, steps: 3, from: first.file, resumeExact: true,
                                    accepting: [.moveCredit], out: "resumed")
        XCTAssertEqual(resumed.result.steps, 3)
        XCTAssertEqual(try record(resumed.file).steps.cumTrainerStep, 7)
    }
}
