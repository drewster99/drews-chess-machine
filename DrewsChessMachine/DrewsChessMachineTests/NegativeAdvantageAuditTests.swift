import XCTest
@testable import DrewsChessMachine

/// B6's audit (plan validation V-B6): both branches' analytic logit
/// gradients equal central differences of the loss terms; the advantage the
/// audit computes is the training step's on the same batch; the audit's
/// forward passes leave the snapshot trainer's state unchanged.
final class NegativeAdvantageAuditTests: XCTestCase {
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
                let positive = max(0, advantage) * (NegativeAdvantageAudit.positiveLoss(logits: up, legal: legal, played: played, epsilon: epsilon)
                    - NegativeAdvantageAudit.positiveLoss(logits: down, legal: legal, played: played, epsilon: epsilon)) / step
                let negative = max(0, -advantage) * (NegativeAdvantageAudit.unlikelihoodLoss(logits: up, legal: legal, played: played)
                    - NegativeAdvantageAudit.unlikelihoodLoss(logits: down, legal: legal, played: played)) / step
                XCTAssertEqual(analytic.positive[cell], positive, accuracy: 1e-4, "positive, cell \(cell), A \(advantage)")
                XCTAssertEqual(analytic.negative[cell], negative, accuracy: 1e-4, "negative, cell \(cell), A \(advantage)")
            }
        }
        // A forced move has no unlikelihood term.
        let forced = NegativeAdvantageAudit.branchGradients(logits: logits, legal: [played], played: played,
                                                            normalizedAdvantage: -1, epsilon: epsilon)
        XCTAssertEqual(NegativeAdvantageAudit.norm(forced.negative), 0)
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
        let timing = try await stepped.trainStep(replayBuffer: RelativeGradientCapFixture.makeReplayBuffer(arch: arch), batchSize: batch)
        let stepMeanSquare = Double(try XCTUnwrap(timing).advantageMeanSquare)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let audit = try await runOffTheCooperativePool { () -> (Double, [Float]) in
            let drawn = try NegativeAdvantageAuditCLI.drawBatch(buffer: buffer, count: batch, floatsPerBoard: buffer.reconstructedStride,
                                                               drawPenalty: audited.drawPenalty)
            let baseline = try NegativeAdvantageAuditCLI.valueBaseline(audited.network, boards: drawn.boards, count: batch)
            return (NegativeAdvantageAudit.advantages(outcomes: drawn.zs, baseline: baseline).meanSquare, drawn.zs)
        }
        XCTAssertTrue(audit.1.contains(-0.1), "the fixture batch must hold a draw the penalty rewrote")
        XCTAssertEqual(audit.0, stepMeanSquare, accuracy: 1e-5 * max(stepMeanSquare, 1))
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
