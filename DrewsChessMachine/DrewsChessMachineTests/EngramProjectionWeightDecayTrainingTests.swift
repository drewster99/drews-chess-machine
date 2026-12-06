import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// The Engram projections' weight-decay switches
/// (`engram_value_projection_weight_decay`,
/// `engram_key_projection_weight_decay`) in the training graph: each switch
/// removes the decay term from its own projection only, every other decayed
/// weight still decays at the shared coefficient, and a network without the
/// projection gets no new graph input.
///
/// Every trainer here trains at momentum 0.9 from zero velocity and no LR
/// warmup, so its first step sets each velocity to the clipped gradient and
/// moves a weight by exactly `lr · (clipped gradient + decay · w)`. Trainers
/// of one comparison share their initial weights and their batches, so the
/// first step's gradients agree and a switched-off projection's step differs
/// from the all-on step by exactly the decay term `lr · decay · w`.
final class EngramProjectionWeightDecayTrainingTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    private static let batchSize = 32
    private static let learningRate: Float = 0.1
    /// Large enough that the decay term is far above the comparison tolerance.
    private static let weightDecay: Float = 0.1
    /// Far above any gradient norm here, so the clip scale is exactly 1.
    private static let noClip: Float = 1.0e9
    /// Non-zero so a switch that touched the velocity would show.
    private static let momentum: Float = 0.9

    /// The current preset cut to 3 blocks of 32 channels, in fp32 so the
    /// exported weights are the weights the optimizer updated (a narrower
    /// model exports rounded working copies, which the exact decay-term
    /// comparisons cannot use).
    private static func plainArchitecture() throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if arch.computeDataType != .float32 {
            arch = try arch.withComputeDataType(.float32, tail: nil)
        }
        try arch.validate()
        return arch
    }

    /// `plainArchitecture` with one branch after block 0. `standard` value
    /// init so W_V is non-zero (a zero W_V decays to zero either way).
    private static func architecture(gate: EngramGate) throws -> NetworkArchitecture {
        var arch = try plainArchitecture()
        arch.engram = EngramConfiguration(branches: [EngramBranch(
            name: "engram0", featureSet: .patch3x3Square, insertion: .afterBlock(index: 0),
            placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: 7,
                             heads: [EngramHead(rows: 1 << 12, width: 8), EngramHead(rows: 1 << 11, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard,
            gate: gate, storage: .modelComputeDtype)])
        try arch.validate()
        return arch
    }

    private static func makeTrainer(
        _ arch: NetworkArchitecture, valueDecay: Bool, keyDecay: Bool
    ) throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1),
            learningRate: learningRate,
            weightDecayC: weightDecay,
            gradClipMaxNorm: noClip,
            momentumCoeff: momentum,
            sqrtBatchScalingForLR: false,
            lrWarmupSteps: 0,
            arch: arch,
            initialization: .seeded(initSeed: 3))
        // Table decay on, so "every other weight steps as with all on" also
        // covers the tables' own decay term.
        trainer.engramTableWeightDecay = true
        trainer.engramValueProjectionWeightDecay = valueDecay
        trainer.engramKeyProjectionWeightDecay = keyDecay
        return trainer
    }

    private struct Step {
        let before: [String: [Float]]
        let after: [String: [Float]]
        let learningRate: Float
        /// The projections' velocities after the step, by tensor name.
        var projectionVelocities: [String: [Float]] = [:]
    }

    /// One real-data step from the shared initial weights on the fixture
    /// buffer's first batch.
    private static func oneStep(_ arch: NetworkArchitecture, valueDecay: Bool, keyDecay: Bool) async throws -> Step {
        let trainer = try makeTrainer(arch, valueDecay: valueDecay, keyDecay: keyDecay)
        let learningRate = trainer.effectiveLearningRate(forBatchSize: batchSize, completedSteps: 0)
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let before = try await weightsByName(trainer)
        let timing = try await trainer.trainStep(replayBuffer: buffer, batchSize: batchSize)
        XCTAssertNotNil(timing, "the fixture buffer holds more than one batch")
        var step = Step(before: before, after: try await weightsByName(trainer), learningRate: learningRate)
        for branch in arch.engram?.branches ?? [] {
            var names = [branch.valueTensorName]
            if branch.gate.hasKeyProjection { names.append(branch.keyTensorName) }
            for name in names {
                step.projectionVelocities[name] = try await trainer.readTrainableVelocity(named: name).velocity
            }
        }
        return step
    }

    /// Asserts the step left `name`'s velocity as with all on: decay never
    /// enters the velocity (decoupled form), so a switch must not change it.
    private static func assertSameVelocity(
        _ name: String, variant: Step, reference: Step, label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let velocity = try XCTUnwrap(variant.projectionVelocities[name], file: file, line: line)
        let referenceVelocity = try XCTUnwrap(reference.projectionVelocities[name], file: file, line: line)
        let referenceNorm = norm(referenceVelocity.map(Double.init))
        XCTAssertGreaterThan(referenceNorm, 0, "\(label) \(name): a non-zero velocity", file: file, line: line)
        XCTAssertEqual(norm(zip(velocity, referenceVelocity).map { Double($0) - Double($1) }), 0,
                       accuracy: 1e-4 * referenceNorm, "\(label) \(name): velocity unchanged", file: file, line: line)
    }

    private static func weightsByName(_ trainer: ChessTrainer) async throws -> [String: [Float]] {
        let weights = try await trainer.network.exportWeights()
        let names = trainer.arch.weightTensorPlan().map(\.name)
        XCTAssertEqual(weights.count, names.count)
        return Dictionary(uniqueKeysWithValues: zip(names, weights))
    }

    private static func norm(_ values: [Double]) -> Double {
        values.reduce(0) { $0 + $1 * $1 }.squareRoot()
    }

    private static func delta(_ after: [Float], _ before: [Float]) -> [Double] {
        zip(after, before).map { Double($0) - Double($1) }
    }

    /// Asserts `variant`'s step of `name` is the reference's step without the
    /// decay term: `w_variant − w_reference = lr · decay · w_before` per
    /// element (the gradient steps agree, so only the decay term differs).
    private static func assertDecayRemoved(
        _ name: String, variant: Step, reference: Step, label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let before = try XCTUnwrap(reference.before[name], file: file, line: line)
        XCTAssertEqual(before, try XCTUnwrap(variant.before[name], file: file, line: line),
                       "\(label) \(name): both trainers start from the same weights", file: file, line: line)
        let variantAfter = try XCTUnwrap(variant.after[name], file: file, line: line)
        let referenceAfter = try XCTUnwrap(reference.after[name], file: file, line: line)
        let factor = Double(reference.learningRate) * Double(weightDecay)
        let expected = before.map { Double($0) * factor }
        let observed = zip(variantAfter, referenceAfter).map { Double($0) - Double($1) }
        let mismatch = norm(zip(observed, expected).map { $0 - $1 })
        XCTAssertGreaterThan(norm(expected), 1e-3, "\(label) \(name): the decay term is visible", file: file, line: line)
        XCTAssertEqual(mismatch, 0, accuracy: 1e-4 * norm(expected),
                       "\(label) \(name): the step is the all-on step without lr · decay · w", file: file, line: line)
    }

    /// Asserts `variant`'s step of `name` matches the reference's (decay
    /// included when the reference decays it), to the fp32 tolerance the
    /// table-decay test uses (fp32 table gradients are not bit-repeatable,
    /// plan R1).
    private static func assertSameStep(
        _ name: String, variant: Step, reference: Step, label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let stepVariant = delta(try XCTUnwrap(variant.after[name]), try XCTUnwrap(variant.before[name]))
        let stepReference = delta(try XCTUnwrap(reference.after[name]), try XCTUnwrap(reference.before[name]))
        XCTAssertEqual(norm(zip(stepVariant, stepReference).map { $0 - $1 }), 0,
                       accuracy: 1e-4 * norm(stepReference) + 1e-7,
                       "\(label) \(name) must not see the switch", file: file, line: line)
    }

    /// Protects: each projection switch removes the decay term from its own
    /// projection only — W_V off only, W_K off only, both off — against all
    /// on, and every other trainable (tables, trunk, heads, the other
    /// projection when it stays on) steps exactly as with all on, its decay
    /// included. Also pins that "on" still decays the projection, so the
    /// default is the behavior before the switches existed.
    /// Fails if: a switch is ignored, acts on the other projection or on any
    /// other weight, or removes more than the decay term.
    func testEachProjectionSwitchRemovesOnlyItsOwnDecayTerm() async throws {
        try requireMetal()
        let arch = try Self.architecture(gate: .keyValueDot)
        let branch = try XCTUnwrap(arch.engram?.branches.first)
        let valueName = branch.valueTensorName, keyName = branch.keyTensorName
        let trainables = Array(arch.weightTensorPlan().prefix(
            try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 3)).trainableVariables.count).map(\.name))
        XCTAssertTrue(trainables.contains(valueName) && trainables.contains(keyName))

        let allOn = try await Self.oneStep(arch, valueDecay: true, keyDecay: true)
        let cases: [(label: String, valueDecay: Bool, keyDecay: Bool)] = [
            ("W_V off", false, true), ("W_K off", true, false), ("both off", false, false),
        ]
        for (label, valueDecay, keyDecay) in cases {
            let variant = try await Self.oneStep(arch, valueDecay: valueDecay, keyDecay: keyDecay)
            for name in trainables {
                let switchedOff = (name == valueName && !valueDecay) || (name == keyName && !keyDecay)
                if switchedOff {
                    try Self.assertDecayRemoved(name, variant: variant, reference: allOn, label: label)
                } else {
                    try Self.assertSameStep(name, variant: variant, reference: allOn, label: label)
                }
            }
            try Self.assertSameVelocity(valueName, variant: variant, reference: allOn, label: label)
            try Self.assertSameVelocity(keyName, variant: variant, reference: allOn, label: label)
        }

        // "On" is a real decay: with the global coefficient at 0, the all-on
        // projections step by exactly the decay term less.
        let noDecayTrainer = try ChessTrainer(
            dropoutStream: DCMRandom(seed: 1), learningRate: Self.learningRate, weightDecayC: 0,
            gradClipMaxNorm: Self.noClip, momentumCoeff: Self.momentum, sqrtBatchScalingForLR: false, lrWarmupSteps: 0,
            arch: arch, initialization: .seeded(initSeed: 3))
        let buffer = RelativeGradientCapFixture.makeReplayBuffer(arch: arch)
        let noDecayBefore = try await Self.weightsByName(noDecayTrainer)
        _ = try await noDecayTrainer.trainStep(replayBuffer: buffer, batchSize: Self.batchSize)
        let noDecay = Step(before: noDecayBefore, after: try await Self.weightsByName(noDecayTrainer),
                           learningRate: allOn.learningRate)
        try Self.assertDecayRemoved(valueName, variant: noDecay, reference: allOn, label: "no global decay")
        try Self.assertDecayRemoved(keyName, variant: noDecay, reference: allOn, label: "no global decay")
    }

    /// Protects: with gate `none` there is no key projection, so the key
    /// switch has no input and no effect, while the value switch still acts.
    /// Fails if: a gate-`none` graph builds a key decay input, or the key
    /// switch changes any weight.
    func testTheKeySwitchHasNoEffectWithoutAKeyProjection() async throws {
        try requireMetal()
        let arch = try Self.architecture(gate: .none)
        let branch = try XCTUnwrap(arch.engram?.branches.first)
        let trainer = try Self.makeTrainer(arch, valueDecay: true, keyDecay: true)
        let names = trainer.network.graph.placeholderTensors.map(\.operation.name)
        XCTAssertTrue(names.contains("engram_value_projection_weight_decay_coeff"), names.description)
        XCTAssertFalse(names.contains("engram_key_projection_weight_decay_coeff"), names.description)
        XCTAssertEqual(ChessTrainer.engramProjectionTrainableRoles(of: trainer.network).compactMap { $0 }, [.value])

        let trainables = Array(arch.weightTensorPlan().prefix(trainer.network.trainableVariables.count).map(\.name))
        let allOn = try await Self.oneStep(arch, valueDecay: true, keyDecay: true)
        let keyOff = try await Self.oneStep(arch, valueDecay: true, keyDecay: false)
        for name in trainables {
            try Self.assertSameStep(name, variant: keyOff, reference: allOn, label: "gate none, W_K switch off")
        }
        let valueOff = try await Self.oneStep(arch, valueDecay: false, keyDecay: true)
        try Self.assertDecayRemoved(branch.valueTensorName, variant: valueOff, reference: allOn, label: "gate none, W_V off")
    }

    /// Protects: the projections' decay inputs exist exactly when the
    /// projections do — a network without Engram gets neither (its training
    /// graph is unchanged), a `key_value_dot` branch gets both — and the
    /// roles name exactly the branch's two projection tensors.
    /// Fails if: a plain network gains an Engram input, or a role lands on
    /// the wrong tensor.
    func testDecayInputsAndRolesMatchTheProjections() throws {
        try requireMetal()
        let plain = try Self.plainArchitecture()
        let plainTrainer = try Self.makeTrainer(plain, valueDecay: false, keyDecay: false)
        XCTAssertEqual(plainTrainer.network.graph.placeholderTensors.map(\.operation.name)
            .filter { $0.contains("projection_weight_decay") }, [])
        XCTAssertTrue(ChessTrainer.engramProjectionTrainableRoles(of: plainTrainer.network).allSatisfy { $0 == nil })

        let arch = try Self.architecture(gate: .keyValueDot)
        let branch = try XCTUnwrap(arch.engram?.branches.first)
        let trainer = try Self.makeTrainer(arch, valueDecay: true, keyDecay: true)
        let names = trainer.network.graph.placeholderTensors.map(\.operation.name)
        XCTAssertTrue(names.contains("engram_value_projection_weight_decay_coeff"), names.description)
        XCTAssertTrue(names.contains("engram_key_projection_weight_decay_coeff"), names.description)
        let roles = ChessTrainer.engramProjectionTrainableRoles(of: trainer.network)
        let plan = arch.weightTensorPlan()
        let named = zip(plan, roles).compactMap { entry, role in role.map { (entry.name, $0) } }
        XCTAssertEqual(named.map { $0.0 }, [branch.valueTensorName, branch.keyTensorName])
        XCTAssertEqual(named.map { $0.1 }, [.value, .key])
    }

    /// Protects: a run start states the trainer's own switches — on the
    /// `[ENGRAM] config (run start …)` line and in results.json's
    /// `engram.table_training` block — each the right way round.
    /// Fails if: `EngramRunTelemetry.beginRun` drops or swaps a switch, or
    /// does not record it.
    func testARunStartStatesTheTrainersOwnSwitches() async throws {
        try requireMetal()
        let arch = try Self.architecture(gate: .keyValueDot)
        for (valueDecay, keyDecay) in [(false, true), (true, false)] {
            let trainer = try Self.makeTrainer(arch, valueDecay: valueDecay, keyDecay: keyDecay)
            let recorder = CliTrainingRecorder()
            let lines = try EngramRunTelemetry.beginRun(trainer: trainer, path: "test", recorder: recorder)
            let line = try XCTUnwrap(lines.first)
            XCTAssertEqual(lines.count, 1)
            let onOff = { (flag: Bool) in flag ? "on" : "off" }
            XCTAssertTrue(line.contains(" value_projection_weight_decay=\(onOff(valueDecay))"
                                        + " key_projection_weight_decay=\(onOff(keyDecay)) "), line)
            let json = try JSONSerialization.jsonObject(with: try recorder.encodedJSONData(totalTrainingSeconds: 1))
            let block = try XCTUnwrap((json as? [String: Any])?["engram"] as? [String: Any])
            let training = try XCTUnwrap(block["table_training"] as? [String: Any])
            XCTAssertEqual(training["value_projection_weight_decay"] as? Bool, valueDecay)
            XCTAssertEqual(training["key_projection_weight_decay"] as? Bool, keyDecay)
        }
    }
}
