import XCTest
@testable import DrewsChessMachine

/// Rules of the `[DYNAMICS]` accumulator (`TrainingDynamics.swift`).
final class TrainingDynamicsTests: XCTestCase {

    /// One tensor's six sums in `TrainingDynamicsSums` order.
    private func sums(g2: Float, gv: Float, vOld2: Float, vNew2: Float, dw2: Float, w2: Float) -> [Float] {
        [g2, gv, vOld2, vNew2, dw2, w2]
    }

    // MARK: - Layout

    /// Protects: a BN's γ/β and an FC's weight/bias report as one layer; other names stand alone.
    /// Fails if: the suffix rule changes or layers are emitted out of first-appearance order.
    func testLayoutGroupsWeightAndBiasIntoOneLayerInFirstAppearanceOrder() {
        let layout = TrainingDynamicsLayout(tensorNames: [
            "stem.conv.weight", "stem.bn.weight", "stem.bn.bias",
            "blocks.0.se_attenuate.fc1.weight", "blocks.0.se_attenuate.fc1.bias",
            "value.fc1.weight", "value.fc1.bias", "odd_tensor"
        ])
        XCTAssertEqual(layout.layerNames,
                       ["stem.conv", "stem.bn", "blocks.0.se_attenuate.fc1", "value.fc1", "odd_tensor"])
        XCTAssertEqual(layout.layerIndexOfTensor, [0, 1, 1, 2, 2, 3, 3, 4])
    }

    /// Protects: a name that is only the suffix is not reduced to an empty layer name.
    /// Fails if: `.weight` alone becomes "".
    func testLayerNameKeepsANameThatIsOnlyTheSuffix() {
        XCTAssertEqual(TrainingDynamicsLayout.layerName(ofTensor: ".weight"), ".weight")
        XCTAssertEqual(TrainingDynamicsLayout.layerName(ofTensor: "a.weights"), "a.weights")
    }

    // MARK: - Sample

    private func sample(_ sums: [Float], names: [String] = ["a.weight"], step: Int = 1000) throws -> TrainingDynamicsSample {
        try TrainingDynamicsSample(trainerStep: step, layout: TrainingDynamicsLayout(tensorNames: names), stepSums: sums)
    }

    /// Protects: a step vector of the wrong length is a layout bug and is refused.
    /// Fails if: a short or long vector is silently accepted.
    func testSampleRefusesAWrongLengthVector() {
        XCTAssertThrowsError(try sample([1, 2, 3])) { error in
            XCTAssertEqual(error as? TrainingDynamicsSample.RecordError, .wrongLength(expected: 6, got: 3))
        }
    }

    /// Protects: a layer with any non-finite sum prints `nonfinite` (never a
    /// number made from it), `all` too, the count of such sums is on the
    /// line, and a finite layer beside it still reads normally.
    /// Fails if: a NaN reaches a printed value, or the non-finite sum goes uncounted.
    func testNonFiniteSumMarksItsLayerAndTheWholeNetwork() throws {
        let reading = try sample(
            sums(g2: .nan, gv: 0, vOld2: 1, vNew2: 1, dw2: 1, w2: 1)
                + sums(g2: 4, gv: 0, vOld2: 0, vNew2: 9, dw2: 1, w2: 4),
            names: ["a.weight", "b.weight"], step: 7)
        XCTAssertEqual(reading.nonFiniteSums, 1)
        XCTAssertNil(reading.layers[0])
        XCTAssertNil(reading.network)
        XCTAssertEqual(reading.line,
                       "[DYNAMICS] trainerStep=7 nonFinite=1 all=nonfinite a=nonfinite b=g:2,v:3,dww:0.5,cos:-")
    }

    /// Protects: ‖g‖, ‖v_new‖ and ‖Δw‖/‖w‖ of the one sampled step.
    /// Fails if: a norm is printed squared, or v_old is reported for v.
    func testNormsAndRelativeUpdateOfTheSampledStep() throws {
        let layer = try XCTUnwrap(try sample(sums(g2: 9, gv: 0, vOld2: 1, vNew2: 16, dw2: 1, w2: 16)).layers[0])
        XCTAssertEqual(layer.gradientNorm, 3, accuracy: 1e-12)
        XCTAssertEqual(layer.velocityNorm, 4, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(layer.relativeUpdate), 0.25, accuracy: 1e-12)
    }

    /// Protects: cos(g, v_old) — parallel 1, opposed −1, undefined when either norm is 0, clamped.
    /// Fails if: the cosine uses v_new, is not normalized, or a zero momentum counts as 0.
    func testCosineEdgeCases() throws {
        // Parallel: g = v_old = (1, 0): Σg·v = 1, norms 1.
        XCTAssertEqual(try XCTUnwrap(try sample(sums(g2: 1, gv: 1, vOld2: 1, vNew2: 1, dw2: 0, w2: 1)).layers[0]?.cosine),
                       1, accuracy: 1e-12)
        // Opposed, with magnitudes: g = (2, 0), v_old = (−3, 0): Σg·v = −6.
        XCTAssertEqual(try XCTUnwrap(try sample(sums(g2: 4, gv: -6, vOld2: 9, vNew2: 1, dw2: 0, w2: 1)).layers[0]?.cosine),
                       -1, accuracy: 1e-12)
        // Zero incoming momentum (first step after a reset): undefined.
        let fresh = try sample(sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        XCTAssertNil(fresh.layers[0]?.cosine)
        XCTAssertTrue(TrainingDynamicsSample.fields(fresh.layers[0]).hasSuffix("cos:-"))
        // Rounding past ±1 is clamped.
        XCTAssertEqual(try XCTUnwrap(try sample(sums(g2: 1, gv: 1.000001, vOld2: 1, vNew2: 1, dw2: 0, w2: 1)).layers[0]?.cosine),
                       1, accuracy: 0)
    }

    /// Protects: zero weights leave the relative update undefined rather than infinite.
    /// Fails if: ‖Δw‖/0 reaches the line.
    func testZeroWeightNormLeavesRelativeUpdateUndefined() throws {
        let reading = try sample(sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 1, w2: 0))
        XCTAssertNil(reading.layers[0]?.relativeUpdate)
        XCTAssertTrue(TrainingDynamicsSample.fields(reading.layers[0]).contains("dww:-"))
    }

    /// Protects: a layer's sums are the sums over its tensors (norms of the
    /// concatenation, not sums of norms), and `all` covers every tensor.
    /// Fails if: per-tensor norms are added, or `all` misses a layer.
    func testLayerAndWholeNetworkCombineSumsBeforeTakingNorms() throws {
        let reading = try sample(
            sums(g2: 9, gv: 0, vOld2: 0, vNew2: 0, dw2: 0, w2: 1)
                + sums(g2: 16, gv: 0, vOld2: 0, vNew2: 0, dw2: 0, w2: 1)
                + sums(g2: 144, gv: 0, vOld2: 0, vNew2: 0, dw2: 0, w2: 1),
            names: ["a.weight", "a.bias", "b.weight"])
        XCTAssertEqual(try XCTUnwrap(reading.layers[0]).gradientNorm, 5, accuracy: 1e-12)   // √(9 + 16)
        XCTAssertEqual(try XCTUnwrap(reading.layers[1]).gradientNorm, 12, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(reading.network).gradientNorm, 13, accuracy: 1e-12)    // √169
    }

    // MARK: - Line and drain

    /// Protects: the line's exact shape — the sampled step's own values, no
    /// window count, no mean/max pair.
    /// Fails if: a field is renamed, reordered, a layer is omitted, or the
    /// window form (`steps=`, `g:<mean>/<max>`) comes back.
    func testLineFormat() throws {
        XCTAssertEqual(try sample(sums(g2: 4, gv: 2, vOld2: 1, vNew2: 9, dw2: 0.01, w2: 100)).line,
                       "[DYNAMICS] trainerStep=1000 nonFinite=0 all=g:2,v:3,dww:0.01,cos:1 a=g:2,v:3,dww:0.01,cos:1")
    }

    /// Protects: a step line's one drain returns the newest sample once,
    /// named by its own trainer step, with how many undrained samples it
    /// displaced; with none it says `noSample` (and hands no sample on, so
    /// the Engram share is `--` too); a command-line line discards a sample
    /// of another step instead of reporting it as its own.
    /// Fails if: a drain repeats a sample, reports an older one, drops one
    /// silently, or a line reports a sample of another step as its own.
    func testTheStepLineDrainReportsOneSampleOrNone() throws {
        let log = TrainingDynamicsLog(layout: TrainingDynamicsLayout(tensorNames: ["a.weight"]))
        let none = log.takeStepLineSample(lineTrainerStep: 7, requiringStep: nil)
        XCTAssertEqual(none.line, "[DYNAMICS] noSample lineTrainerStep=7")
        XCTAssertNil(none.sample)
        try log.record(trainerStep: 50, stepSums: sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        let fifty = log.takeStepLineSample(lineTrainerStep: 52, requiringStep: nil)
        XCTAssertTrue(fifty.line.hasPrefix("[DYNAMICS] trainerStep=50 "), fifty.line)
        XCTAssertEqual(fifty.sample?.trainerStep, 50)
        XCTAssertNil(log.drain())
        try log.record(trainerStep: 990, stepSums: sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        try log.record(trainerStep: 1000, stepSums: sums(g2: 4, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        let thousand = log.takeStepLineSample(lineTrainerStep: 1000, requiringStep: 1000)
        XCTAssertTrue(thousand.line.hasPrefix("[DYNAMICS] trainerStep=1000 "), thousand.line)
        XCTAssertTrue(thousand.line.hasSuffix(" replacedUndrained=1"), thousand.line)
        try log.record(trainerStep: 1210, stepSums: sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        let other = log.takeStepLineSample(lineTrainerStep: 1220, requiringStep: 1220)
        XCTAssertEqual(other.line, "[DYNAMICS] noSample lineTrainerStep=1220 discardedSampleStep=1210")
        XCTAssertNil(other.sample)
        XCTAssertNil(log.drain())
    }

    /// Protects: a wrong-length vector reaching the log throws and leaves the
    /// previous sample in place.
    /// Fails if: a layout mismatch is logged as garbage or erases a good sample.
    func testLogRefusesAWrongLengthVector() throws {
        let log = TrainingDynamicsLog(layout: TrainingDynamicsLayout(tensorNames: ["a.weight"]))
        try log.record(trainerStep: 50, stepSums: sums(g2: 1, gv: 0, vOld2: 0, vNew2: 1, dw2: 0, w2: 1))
        XCTAssertThrowsError(try log.record(trainerStep: 51, stepSums: [1]))
        XCTAssertEqual(log.drain()?.sample.trainerStep, 50)
    }

    // MARK: - Which steps sample

    /// Protects: the trainer samples on its own exactly on the fixed
    /// step-line steps — the lines every path writes at a known step.
    /// Fails if: a fixed line step goes unsampled, or other steps sample (the
    /// cost the change removed).
    func testTheTrainerSamplesExactlyTheFixedLineSteps() {
        for step in [1, 49, 50, 51, 999, 1000, 1001, 1050, 1999, 2000, 123_000] {
            XCTAssertEqual(ChessTrainer.isDynamicsSampleStep(trainerStep: step),
                           TrainingStepLineSchedule.isFixedLineStep(trainerStep: step), "step \(step)")
        }
        XCTAssertTrue(ChessTrainer.isDynamicsSampleStep(trainerStep: 50))
        XCTAssertFalse(ChessTrainer.isDynamicsSampleStep(trainerStep: 1050))
    }
}
