import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

/// B6's audit (plan validation V-B6): both branches' analytic logit
/// gradients equal central differences of the loss terms; the advantage the
/// audit computes is the training step's on the same batch; the audit's
/// forward passes leave the snapshot trainer's state unchanged.
final class NegativeAdvantageAuditTests: XCTestCase {
    /// The positive branch's loss term (unweighted): CE(t, softmax(z)), the
    /// oracle whose central differences the analytic gradient must match.
    /// log p from the log-sum-exp, finite where p itself underflows.
    private static func positiveLoss(logits: [Float], legal: [Int], played: Int, epsilon: Double) -> Double {
        let normalizer = PolicyMargin.logSumExp(logits.map(Double.init))
        let t = NegativeAdvantageAudit.positiveTarget(cells: logits.count, legal: legal, played: played, epsilon: epsilon)
        return zip(t, logits).reduce(0.0) { $1.0 > 0 ? $0 - $1.0 * (Double($1.1) - normalizer) : $0 }
    }

    /// The unlikelihood term (unweighted): −log Σ_{legal j ≠ played} p_j =
    /// logsumexp(z) − logsumexp(z over the other legal moves), as the graph
    /// computes it; 0 with a single legal move.
    private static func unlikelihoodLoss(logits: [Float], legal: [Int], played: Int) -> Double {
        let others = legal.filter { $0 != played }
        guard !others.isEmpty else { return 0 }
        return PolicyMargin.logSumExp(logits.map(Double.init)) - PolicyMargin.logSumExp(others.map { Double(logits[$0]) })
    }

    /// Protects: the gradients at the logits of the positive branch
    /// (fixed-total smoothed CE) and of the unlikelihood branch equal central
    /// finite differences of the two loss terms, within 1e-4, for a positive
    /// and a negative advantage, with illegal cells holding mass. Fails if
    /// either branch's gradient used the one-hot or the legal-masked softmax,
    /// or dropped the advantage weight.
    func testAnalyticLogitGradientsEqualFiniteDifferences() {
        var random = DCMRandom(seed: 13)
        let cells = 12
        let logits = (0..<cells).map { _ in Float(Double(random.nextBounded(2_000)) / 500 - 2) }
        let legal = [1, 3, 4, 7, 9], played = 4, epsilon = 0.1
        for advantage in [0.8, -1.3] {
            let analytic = NegativeAdvantageAudit.branchGradients(logits: logits, legal: legal, played: played,
                                                                  normalizedAdvantage: advantage, epsilon: epsilon)
            let h = 1e-3
            for cell in 0..<cells {
                var up = logits, down = logits
                up[cell] += Float(h)
                down[cell] -= Float(h)
                let step = Double(up[cell]) - Double(down[cell])
                let positive = max(0, advantage) * (Self.positiveLoss(logits: up, legal: legal, played: played, epsilon: epsilon)
                    - Self.positiveLoss(logits: down, legal: legal, played: played, epsilon: epsilon)) / step
                let negative = max(0, -advantage) * (Self.unlikelihoodLoss(logits: up, legal: legal, played: played)
                    - Self.unlikelihoodLoss(logits: down, legal: legal, played: played)) / step
                XCTAssertEqual(analytic.positive[cell], positive, accuracy: 1e-4, "positive, cell \(cell), A \(advantage)")
                XCTAssertEqual(analytic.negative[cell], negative, accuracy: 1e-4, "negative, cell \(cell), A \(advantage)")
            }
        }
        // A forced move has no unlikelihood term.
        let forced = NegativeAdvantageAudit.branchGradients(logits: logits, legal: [played], played: played,
                                                            normalizedAdvantage: -1, epsilon: epsilon)
        XCTAssertEqual(NegativeAdvantageAudit.norm(forced.negative), 0)
    }

    /// Protects: the audit's branch gradients are the trainer's loss terms'
    /// gradients, checked against MPSGraph's own autodiff of
    /// `HeadLossGraph`'s positive CE (fixed-total smoothed target, centered
    /// logits over every policy cell) and unlikelihood on a real-size policy
    /// row, independent of the audit's CPU target and loss helpers. Fails if
    /// the audit's target were the one-hot, its softmax the legal-masked one,
    /// or its unlikelihood set included the played move.
    func testBranchGradientsEqualTheTrainingGraphsAutodiff() throws {
        try AblationInterventionFixtures.requireMetal()
        let cells = ChessNetwork.policySize
        var random = DCMRandom(seed: 31)
        let logits = (0..<cells).map { _ in Float(Double(random.nextBounded(4_000)) / 1_000 - 2) }
        let legal = [17, 230, 901, 1_500, 2_048, 3_333, 4_800], played = 901, epsilon: Float = 0.1
        var mask = [Float](repeating: 0, count: cells)
        for index in legal { mask[index] = 1 }
        let graph = MPSGraph()
        let input = graph.placeholder(shape: [1, NSNumber(value: cells)], dataType: .float32, name: "logits")
        let legalMask = graph.constant(mask.withUnsafeBufferPointer { Data(buffer: $0) }, shape: [1, NSNumber(value: cells)],
                                       dataType: .float32)
        let movePlayed = graph.constant([Int32(played)].withUnsafeBufferPointer { Data(buffer: $0) }, shape: [1], dataType: .int32)
        let eps = graph.constant([epsilon].withUnsafeBufferPointer { Data(buffer: $0) }, shape: [1], dataType: .float32)
        let targets = HeadLossGraph.policyTargets(graph: graph, movePlayed: movePlayed, legalMask: legalMask, epsilon: eps,
                                                  policySize: cells)
        let centered = HeadLossGraph.centerLogits(input, graph: graph, name: "test").centered
        let positive = graph.reductionSum(
            with: graph.softMaxCrossEntropy(centered, labels: targets.smoothed, axis: 1, reuctionType: .none, name: nil),
            axes: [0], name: nil)
        let unlikelihood = graph.reductionSum(
            with: HeadLossGraph.policyUnlikelihoodPerPosition(graph: graph, centeredLogits: centered, targets: targets),
            axes: [0, 1], name: nil)
        let positiveGradient = try XCTUnwrap(graph.gradients(of: positive, with: [input], name: nil)[input])
        let negativeGradient = try XCTUnwrap(graph.gradients(of: unlikelihood, with: [input], name: nil)[input])
        let feed = MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: try XCTUnwrap(MTLCreateSystemDefaultDevice())),
                                      data: logits.withUnsafeBufferPointer { Data(buffer: $0) },
                                      shape: [1, NSNumber(value: cells)], dataType: .float32)
        let results = graph.run(feeds: [input: feed], targetTensors: [positiveGradient, negativeGradient, positive, unlikelihood],
                                targetOperations: nil)
        let graphPositive = ChessNetwork.readFloatsFP32(from: try XCTUnwrap(results[positiveGradient]), count: cells)
        let graphNegative = ChessNetwork.readFloatsFP32(from: try XCTUnwrap(results[negativeGradient]), count: cells)
        let positiveAudit = NegativeAdvantageAudit.branchGradients(logits: logits, legal: legal, played: played,
                                                                   normalizedAdvantage: 1, epsilon: Double(epsilon)).positive
        let negativeAudit = NegativeAdvantageAudit.branchGradients(logits: logits, legal: legal, played: played,
                                                                   normalizedAdvantage: -1, epsilon: Double(epsilon)).negative
        for cell in 0..<cells {
            XCTAssertEqual(positiveAudit[cell], Double(graphPositive[cell]), accuracy: 1e-5, "positive, cell \(cell)")
            XCTAssertEqual(negativeAudit[cell], Double(graphNegative[cell]), accuracy: 1e-5, "negative, cell \(cell)")
        }
        let graphLosses = try [positive, unlikelihood].map { ChessNetwork.readFloatsFP32(from: try XCTUnwrap(results[$0]), count: 1)[0] }
        XCTAssertEqual(Self.positiveLoss(logits: logits, legal: legal, played: played, epsilon: Double(epsilon)),
                       Double(graphLosses[0]), accuracy: 1e-4)
        XCTAssertEqual(Self.unlikelihoodLoss(logits: logits, legal: legal, played: played),
                       Double(graphLosses[1]), accuracy: 1e-4)
    }

    /// Protects: the unlikelihood gradient stays finite (and right) when the
    /// other legal moves' probabilities underflow in the full softmax, where
    /// the trainer's two log-sum-exps still give a finite loss. Fails on a
    /// 0/0 renormalization.
    func testTheUnlikelihoodGradientSurvivesUnderflow() {
        let logits: [Float] = [0, -1_000, -1_001]
        let gradients = NegativeAdvantageAudit.branchGradients(logits: logits, legal: [0, 1, 2], played: 0,
                                                               normalizedAdvantage: -1, epsilon: 0.1)
        XCTAssertTrue(gradients.negative.allSatisfy(\.isFinite))
        // p ≈ (1, 0, 0); q over {1, 2} = softmax(−1000, −1001).
        let q1 = 1 / (1 + exp(-1.0)), q2 = 1 - q1
        XCTAssertEqual(gradients.negative[0], 1, accuracy: 1e-12)
        XCTAssertEqual(gradients.negative[1], -q1, accuracy: 1e-12)
        XCTAssertEqual(gradients.negative[2], -q2, accuracy: 1e-12)
        XCTAssertEqual(Self.unlikelihoodLoss(logits: logits, legal: [0, 1, 2], played: 0),
                       1_000 - log(1 + exp(-1.0)), accuracy: 1e-9)
    }

    /// Protects: a "later" checkpoint must continue the snapshot's training
    /// (same lineage run; its own segment at a higher step, or a record
    /// whose earlier segments include the snapshot's, left at or after the
    /// snapshot's step). Read from R-mxrv's real files (skipped where absent):
    /// 782,000 continues 450,000 across segment ends; 450,000 does not continue
    /// 782,000; a record whose copy of the snapshot's segment ended before the
    /// snapshot's step (a resume from an earlier file of it) does not continue
    /// it. Fails if any higher step of the run counted as later.
    func testALaterCheckpointMustContinueTheSnapshot() throws {
        let models = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
            "Library/Application Support/DrewsChessMachine/Models")
        // Each file's lineage record as its header stores it (JSON text).
        func recordText(_ step: Int) throws -> String {
            let url = models.appendingPathComponent("20261201-mxrv-elite-unlik-latest-step\(step).safetensors")
            guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("R-mxrv's checkpoints are not on this Mac") }
            return try XCTUnwrap(try ModelFileCatalog.headerMetadata(at: url)[LineageRecord.metadataKey])
        }
        let lateText = try recordText(782_000)
        let early = try LineageRecord.decode(jsonText: try recordText(450_000)), late = try LineageRecord.decode(jsonText: lateText)
        XCTAssertNotEqual(early.run.segmentID, late.run.segmentID, "the fixture must cross a segment end")
        XCTAssertTrue(NegativeAdvantageAuditCLI.continues(late, snapshot: early, snapshotStep: 450_000, candidateStep: 782_000))
        XCTAssertFalse(NegativeAdvantageAuditCLI.continues(early, snapshot: late, snapshotStep: 782_000, candidateStep: 450_000))
        // The same record, but its copy of the snapshot's segment ended before 450,000.
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lateText.utf8)) as? [String: Any])
        var segments = try XCTUnwrap(object["segments"] as? [[String: Any]])
        let index = try XCTUnwrap(segments.firstIndex { $0["segment_id"] as? String == early.run.segmentID })
        segments[index]["end_trainer_step"] = 449_000
        object["segments"] = segments
        let rewound = try LineageRecord.decode(jsonText: String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self))
        XCTAssertFalse(NegativeAdvantageAuditCLI.continues(rewound, snapshot: early, snapshotStep: 450_000, candidateStep: 782_000))
    }

    /// Protects: a tiny unlikelihood gradient keeps its size (the other
    /// moves' full and restricted probabilities both round to 1, so p − q
    /// computed as a difference would vanish). With logits (−40, 0), the
    /// played move first and a negative advantage, both components are
    /// ±p(played) ≈ 4.25e−18. Fails if p − q were formed by subtraction.
    func testATinyUnlikelihoodGradientKeepsItsSize() {
        let gradients = NegativeAdvantageAudit.branchGradients(logits: [-40, 0], legal: [0, 1], played: 0,
                                                               normalizedAdvantage: -1, epsilon: 0.1)
        let p0 = exp(-40.0) / (1 + exp(-40.0))
        XCTAssertEqual(gradients.negative[0], p0, accuracy: p0 * 1e-9)
        XCTAssertEqual(gradients.negative[1], -p0, accuracy: p0 * 1e-9)
        XCTAssertEqual(NegativeAdvantageAudit.norm(gradients.negative), p0 * 2.0.squareRoot(), accuracy: p0 * 1e-9)
        // The positive branch at the mirrored logits (0, −40), ε = 0: ±p(other).
        let positive = NegativeAdvantageAudit.branchGradients(logits: [0, -40], legal: [0, 1], played: 0,
                                                              normalizedAdvantage: 1, epsilon: 0).positive
        XCTAssertEqual(positive[0], -p0, accuracy: p0 * 1e-9)
        XCTAssertEqual(positive[1], p0, accuracy: p0 * 1e-9)
    }

    private func trainer() throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: 0.05, weightDecayC: 0, gradClipMaxNorm: 1.0e9,
            momentumCoeff: 0, sqrtBatchScalingForLR: false, lrWarmupSteps: 0, arch: AblationInterventionFixtures.architecture,
            initialization: .seeded(initSeed: 3))
        trainer.drawPenalty = 0.1
        return trainer
    }

    /// Protects: the audit's advantage is the training step's (V-B6): on the
    /// same batch (two buffers filled and seeded identically), with the same
    /// weights and a draw penalty, the audit's E[A²] (draw-penalty rewrite,
    /// the trainer network's own value baseline) equals the step's
    /// `advantageMeanSquare`, and the floor and ε are the graph's. Fails if
    /// the audit drew another batch, skipped the draw penalty, or computed
    /// its baseline another way.
    func testTheAdvantageIsTheTrainingSteps() async throws {
        try AblationInterventionFixtures.requireMetal()
        let arch = AblationInterventionFixtures.architecture
        let stepped = try await runOffTheCooperativePool { try self.trainer() }
        let audited = try await runOffTheCooperativePool { try self.trainer() }
        let batch = 32
        // Every step a diagnostics step, so the step reads back its per-row
        // advantages.
        stepped.batchStatsInterval = 1
        let timing = try await stepped.trainStep(replayBuffer: RelativeGradientCapFixture.makeReplayBuffer(arch: arch), batchSize: batch)
        let stepMeanSquare = Double(try XCTUnwrap(timing).advantageMeanSquare)
        let stepRows = try XCTUnwrap(try XCTUnwrap(timing).advantageRaw)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let audit = try await runOffTheCooperativePool { () -> (Double, [Float], [Double]) in
            let drawn = try NegativeAdvantageAuditCLI.drawBatch(buffer: buffer, count: batch, floatsPerBoard: buffer.reconstructedStride,
                                                               drawPenalty: audited.drawPenalty)
            let baseline = try NegativeAdvantageAuditCLI.valueBaseline(audited.network, boards: drawn.boards, count: batch)
            let advantages = NegativeAdvantageAudit.advantages(outcomes: drawn.zs, baseline: baseline)
            return (advantages.meanSquare, drawn.zs, advantages.raw)
        }
        XCTAssertTrue(audit.1.contains(-0.1), "the fixture batch must hold a draw the penalty rewrote")
        XCTAssertEqual(audit.0, stepMeanSquare, accuracy: 1e-5 * max(stepMeanSquare, 1))
        // Row by row, in the batch's order.
        XCTAssertEqual(stepRows.count, batch)
        for (row, value) in stepRows.enumerated() {
            XCTAssertEqual(audit.2[row], Double(value), accuracy: 1e-5, "row \(row)")
        }
        // The normalization's constants are the graph's.
        let normalized = NegativeAdvantageAudit.advantages(outcomes: [1, -1], baseline: [0, 0])
        XCTAssertEqual(normalized.normalized[0], 1 / (1 + ChessTrainer.advantageNormEpsilon).squareRoot(), accuracy: 1e-12)
        // E[A²] = 1/64 is under the floor (exact in Float).
        let floored = NegativeAdvantageAudit.advantages(outcomes: [0.125], baseline: [0])
        XCTAssertEqual(floored.normalized[0],
                       0.125 / (ChessTrainer.advantagePowerFloor + ChessTrainer.advantageNormEpsilon).squareRoot(), accuracy: 1e-12)
    }

    /// Protects: probe isolation (V-B6): the audit's batch draw, value
    /// baseline and policy forward leave the trainer's weights, velocity,
    /// step clock and dropout state identical. Fails if a forward pass of the
    /// training-mode network updated BatchNorm running statistics or
    /// anything else the trainer owns.
    func testTheAuditLeavesTheTrainerUnchanged() async throws {
        try AblationInterventionFixtures.requireMetal()
        let arch = AblationInterventionFixtures.architecture
        let audited = try await runOffTheCooperativePool { try self.trainer() }
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let (before, after) = try await runOffTheCooperativePool { () -> (String, String) in
            let before = try NegativeAdvantageAuditCLI.trainerDigest(audited)
            let drawn = try NegativeAdvantageAuditCLI.drawBatch(buffer: buffer, count: 32, floatsPerBoard: buffer.reconstructedStride,
                                                               drawPenalty: audited.drawPenalty)
            _ = try NegativeAdvantageAuditCLI.valueBaseline(audited.network, boards: drawn.boards, count: 32)
            _ = try NegativeAdvantageAuditCLI.policyLogits(audited.network, boards: drawn.boards, count: 32)
            return (before, try NegativeAdvantageAuditCLI.trainerDigest(audited))
        }
        XCTAssertEqual(before, after)
    }
}
