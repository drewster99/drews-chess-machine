import XCTest
@testable import DrewsChessMachine

/// B2: checkpoint averaging and batch-norm recalibration (`CheckpointAverage`).
final class CheckpointAverageTests: XCTestCase {
    /// A small fp32 tower with batch norms in the stem, every block and both heads.
    private static let architecture = NetworkArchitecture(
        inputEncoding: .basic25, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
        activationFunction: .relu, blockActivationStyle: .pre,
        blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
        blockConv1KernelSize: 3, blockConv2KernelSize: 3,
        blockSeStyle: .none, blockSeReductionRatio: 4,
        policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
        valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
        computeDataType: .float32
    )

    private func seededWeights(_ seed: UInt64) async throws -> [[Float]] {
        let network = try ChessNetwork(arch: Self.architecture, bnMode: .inference, initialization: .seeded(initSeed: seed))
        return try await network.exportWeights()
    }

    /// Protects: k copies of one checkpoint average back to it bit for bit (the plan tensors only).
    /// Fails if: the mean is accumulated in Float (rounding drifts) or velocity tensors are averaged in.
    func testAveragingCopiesOfOneCheckpointReproducesIt() async throws {
        let weights = try await seededWeights(5)
        let count = Self.architecture.weightTensorPlan().count
        XCTAssertEqual(count, weights.count, "the plan is the trainables and running statistics")
        let withVelocity = weights + [[1, 2, 3]]
        let averaged = try CheckpointAverage.average([withVelocity, withVelocity, withVelocity], tensorCount: count)
        XCTAssertEqual(averaged.map { $0.map(\.bitPattern) }, weights.map { $0.map(\.bitPattern) })
        let mixed = try CheckpointAverage.average([[[1, 3]], [[2, 4]]], tensorCount: 1)
        XCTAssertEqual(mixed, [[1.5, 3.5]])
        XCTAssertThrowsError(try CheckpointAverage.average([[[1, 3]], [[2]]], tensorCount: 1))
    }

    /// Protects: recalibrated running statistics are the sample's true batch statistics, every layer, and the trainables are untouched.
    /// Fails if: layers are calibrated against stale earlier statistics, the variance is unbiased or EMA-blended, or a trainable changes.
    func testCalibrationEqualsTrainingModeStatisticsOverTheWholeSample() async throws {
        // Weights from one seed with running statistics from another: the
        // statistics are wrong for the weights, as an average's would be.
        var weights = try await seededWeights(11)
        let trainables = try ChessNetwork(arch: Self.architecture, bnMode: .inference, initialization: .overwrittenByLoad)
            .trainableVariables.count
        for t in trainables..<weights.count { weights[t] = weights[t].map { _ in 0.5 } }
        let sample = EngramAnalysisPositions.testSets([LichessProbeData.set200], requested: 96)
        // `calibrate` blocks on its GPU passes, so it runs on a dispatch
        // queue, never in a task.
        let frozenWeights = weights
        let calibrated = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(with: Result {
                    // Chunks of 40: 40 + 40 + 16, so a reducer that keeps only
                    // one chunk's sums fails.
                    try CheckpointAverage.calibrate(weights: frozenWeights, architecture: Self.architecture, sample: sample,
                                                    chunkPositions: 40)
                })
            }
        }
        XCTAssertEqual(calibrated.weights.prefix(trainables).map { $0.map(\.bitPattern) },
                       weights.prefix(trainables).map { $0.map(\.bitPattern) })

        // The independent reference: a training-mode network's batch
        // statistics over the whole sample as one batch (each batch norm
        // normalizes with them, so later layers see what calibrated inference
        // will).
        let training = try ChessNetwork(arch: Self.architecture, bnMode: .training, initialization: .overwrittenByLoad)
        try await training.loadWeights(weights)
        let reference = try await training.computeBatchStats(boards: sample.encoded(0..<sample.count, Self.architecture.inputEncoding),
                                                             count: sample.count)
        XCTAssertEqual(calibrated.layers, reference.means.count)
        for layer in 0..<calibrated.layers {
            for c in reference.means[layer].indices {
                XCTAssertEqual(calibrated.means[layer][c], reference.means[layer][c],
                               accuracy: 1e-4 * max(1, abs(reference.means[layer][c])), "layer \(layer) mean \(c)")
                XCTAssertEqual(calibrated.variances[layer][c], reference.vars[layer][c],
                               accuracy: 1e-3 * max(1, reference.vars[layer][c]), "layer \(layer) variance \(c)")
            }
        }
    }
}
