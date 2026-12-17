import Metal
import MetalPerformanceShadersGraph
import XCTest
@testable import DrewsChessMachine

/// The numerics audit's activation taps (`AnalysisTapRecorder`) against every
/// network feature the app builds, and the rule that keeps their cost inside
/// the audit run: a tap never adds a forward op.
///
/// The expected taps are derived from the architecture's tensor plan
/// (`weightTensorPlan()`, the one authority for which components a network
/// has), not from a copy of the tap list: each plan tensor names the taps
/// that observe its component's output, and a plan tensor with no rule fails
/// the test — so a new component cannot be added without taps.
final class AnalysisTapCoverageTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// The analyzer-coverage set (`AnalyzerCoverageTests.coverageArchitectures`)
    /// plus what only the taps tell apart: the activation-gated skip merge (pre
    /// and post activation) and every policy style under both reduced-precision
    /// tails.
    static func architectures() throws -> [(String, NetworkArchitecture)] {
        var models = try AnalyzerCoverageTests.coverageArchitectures()
        guard let base = models.first?.1 else { throw XCTSkip("no coverage architectures") }
        // The set's pre- and post-activation towers (a post tower's stem has
        // its own activation, which the set's post model already states).
        let pre = models.filter { $0.1.engram == nil && $0.1.blockGroups.allSatisfy { $0.activationStyle == .pre } }.first
        let post = models.filter { $0.1.blockGroups.allSatisfy { $0.activationStyle == .post } }.first
        for tower in [pre, post] {
            guard var gated = tower?.1 else {
                XCTFail("the coverage set lost its pre- or post-activation tower")
                continue
            }
            for group in gated.blockGroups.indices { gated.blockGroups[group].skipMerge = .activationGated }
            models.append(("activation-gated merge, \(gated.blockGroups[0].activationStyle)", gated))
        }
        for policy in [PolicyHeadStyle.simpleConv, .intermediateConv, .fcBottleneck] {
            for tail in PolicyTailPrecisionSetting.reducedPrecisionCases {
                var arch = base
                arch.policyHeadStyle = policy
                if policy == .simpleConv { arch.policyHeadActivation = .doesNotApply }
                if policy == .fcBottleneck { arch.policyPreConvChannels = 4 }
                arch = try arch.withComputeDataType(.bFloat16, tail: tail)
                models.append(("bf16 \(policy) under \(tail.rawValue)", arch))
            }
        }
        return models
    }

    /// The taps `network`'s architecture requires, from its tensor plan zipped
    /// with the builder's own variable names (a normalization's site name is
    /// its γ variable's), plus the parameter-free sites: every block's output,
    /// an activation-gated merge's sum and the heads' outputs. `unknown`
    /// collects plan tensors no rule covers.
    static func expectedTaps(of network: ChessNetwork) -> (taps: Set<String>, unknown: [String]) {
        let arch = network.arch
        let trainablePlan = arch.trainableTensorPlan()
        let variableNames = network.trainableVariables.map { $0.operation.name }
        var taps: Set<String> = ["stem_output", "tower_output", "policy_logits", "value_logits", "value_probs",
                                 "value_output"]
        var unknown: [String] = []
        if trainablePlan.count != variableNames.count {
            unknown.append("plan has \(trainablePlan.count) trainables, network \(variableNames.count)")
        }

        // Engram tensors by name: rows from a table, the value / contribution
        // (and the trunk it adds to) from the value projection, the key and
        // gate from the key projection.
        var engramTaps: [String: [String]] = [:]
        for branch in arch.engram?.branches ?? [] {
            for head in branch.heads.indices {
                engramTaps[branch.tableTensorName(head: head)] = ["\(branch.name)_rows"]
            }
            var valueTaps = ["\(branch.name)_value", "\(branch.name)_contribution", "\(branch.name)_trunk"]
            if branch.insertion == .afterStem { valueTaps.append("\(branch.name)_output") }
            engramTaps[branch.valueTensorName] = valueTaps
            if branch.gate.hasKeyProjection {
                engramTaps[branch.keyTensorName] = ["\(branch.name)_key", "\(branch.name)_gate_logit", "\(branch.name)_gate"]
            }
        }

        let blocks = arch.expandedBlocks
        for (spec, variableName) in zip(trainablePlan, variableNames) {
            // Every normalization (BatchNorm or LayerNorm) is observed at its
            // input, a BatchNorm also at its output (a LayerNorm's output is
            // its block's output).
            if spec.kind == .bnAffine, variableName.hasSuffix("_gamma") {
                let site = String(variableName.dropLast("_gamma".count))
                taps.insert(site + "_input")
                if !spec.name.contains(".res_ln.") { taps.insert(site + "_output") }
            }
            if let engram = engramTaps[spec.name] {
                taps.formUnion(engram)
                continue
            }
            let parts = spec.name.split(separator: ".").map(String.init)
            guard let component = parts.first, parts.count >= 2 else {
                unknown.append(spec.name)
                continue
            }
            switch component {
            case "stem":
                switch parts[1] {
                case "conv": taps.insert("stem_bn_input")
                case "bn": taps.insert("stem_output")
                default: unknown.append(spec.name)
                }
            case "blocks":
                guard parts.count >= 3, let i = Int(parts[1]), blocks.indices.contains(i) else {
                    unknown.append(spec.name)
                    continue
                }
                let block = blocks[i]
                let p = "block\(i)"
                let pre = block.activationStyle == .pre
                // The SE input; without SE the same tensor is the branch output.
                let seInput = block.hasSEFC1 ? "\(p)_branch_before_se" : "\(p)_branch"
                switch parts[2] {
                case "bn1": taps.insert("\(p)_act1")
                case "conv1": taps.insert(pre ? "\(p)_bn2_input" : "\(p)_bn1_input")
                case "bn2": taps.insert(pre ? "\(p)_act2" : seInput)
                case "conv2": taps.insert(pre ? seInput : "\(p)_bn2_input")
                case "se_scalebias", "se_attenuate":
                    switch parts.count >= 4 ? parts[3] : "" {
                    case "fc1": taps.formUnion(["\(p)_se_squeeze", "\(p)_se_fc1_pre_act", "\(p)_se_fc1_act"])
                    case "fc2": taps.formUnion(["\(p)_se_fc2", "\(p)_se_gate", "\(p)_branch"])
                    default: unknown.append(spec.name)
                    }
                case "rezero_alpha": taps.insert("\(p)_branch_scaled")
                case "skip_proj": taps.insert("\(p)_skip_proj")
                case "res_ln": taps.insert("\(p)_output")
                default: unknown.append(spec.name)
                }
            case "tower_final_bn":
                taps.insert("tower_output")
            case "feature_skip":
                switch parts[1] {
                case "conv": taps.insert("feature_skip_bn_input")
                case "bn": taps.insert("feature_skip_output")
                default: unknown.append(spec.name)
                }
            case "policy":
                switch parts[1] {
                case "pre_conv": taps.insert("policy_pre_bn_input")
                case "pre_bn": taps.insert("policy_pre_act")
                case "conv", "fc": taps.formUnion(["policy_final_projection", "policy_logits"])
                default: unknown.append(spec.name)
                }
            case "value":
                switch parts[1] {
                case "conv": taps.insert("value_bn_input")
                case "bn": taps.insert("value_conv_act")
                case "fc1": taps.formUnion(["value_fc1_pre_act", "value_fc1_act"])
                case "wdl_fc2", "scalar_fc2": taps.formUnion(["value_logits", "value_probs"])
                default: unknown.append(spec.name)
                }
            default:
                unknown.append(spec.name)
            }
        }
        for (i, block) in blocks.enumerated() {
            taps.insert("block\(i)_output")
            if block.skipMerge == .activationGated { taps.insert("block\(i)_skip_sum") }
        }
        return (taps, unknown)
    }

    /// Every architecture: the audit network's taps are exactly the ones its
    /// plan requires, each once, every one read back in fp32; a production
    /// build of it has none.
    func testEveryArchitectureFeatureHasItsTaps() throws {
        try requireMetal()
        var featureTapNames: Set<String> = []
        for (name, arch) in try Self.architectures() {
            let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 7),
                                           analysisTaps: true)
            let built = network.analysisTapReadbacks.map(\.name)
            XCTAssertEqual(built.count, Set(built).count, "\(name): a tap name appears twice")
            let expected = Self.expectedTaps(of: network)
            XCTAssertEqual(expected.unknown, [], "\(name): plan tensors with no tap rule")
            XCTAssertEqual(Set(built).subtracting(expected.taps).sorted(), [], "\(name): taps the plan does not explain")
            XCTAssertEqual(expected.taps.subtracting(built).sorted(), [], "\(name): required taps not built")
            for tap in network.analysisTapReadbacks {
                XCTAssertEqual(tap.tensor.dataType, .float32, "\(name): \(tap.name)")
                // Where MPSGraph infers the shape statically, the batch axis
                // leads (the accumulator reads it as the position count).
                if let leading = tap.tensor.shape?.first {
                    XCTAssertEqual(leading.intValue, -1, "\(name): \(tap.name) is not batch-first")
                }
            }
            featureTapNames.formUnion(built)
            let production = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 7))
            XCTAssertTrue(production.analysisTapReadbacks.isEmpty, name)
        }
        // The set exercises every kind of tap at least once.
        for required in ["block0_branch_before_se", "block0_se_squeeze", "block0_se_fc1_act", "block0_se_fc2",
                         "block0_se_gate", "block0_branch", "block0_branch_scaled", "block1_skip_proj",
                         "block0_skip_sum", "block0_act1", "block0_act2", "feature_skip_output",
                         "policy_final_projection", "value_conv_act", "value_fc1_pre_act", "mem_rows", "mem_output",
                         "late_rows", "block0_res_ln_input", "block0_se_fc1_pre_act", "mem_gate_logit",
                         "stem_bn_output", "value_output"] {
            XCTAssertTrue(featureTapNames.contains(required), "no architecture built \(required)")
        }
    }

    /// Taps never add a forward op: an audit network records exactly the
    /// operations a production network of the same architecture records, in
    /// inference and in training mode (the fp32 readback casts are built on
    /// the raw graph, outside the forward pass). The recording has no form
    /// for an Engram branch, whose taps are the same bare `record` calls.
    func testTapsAddNoForwardOperation() throws {
        try requireMetal()
        for (name, arch) in try Self.architectures() where arch.engram == nil {
            for mode in [BNMode.inference, .training] {
                let productionRecording = InferenceGraphRecorder(purpose: .audit)
                let production = try ChessNetwork(arch: arch, bnMode: mode, initialization: .seeded(initSeed: 5),
                                                  graphRecorder: productionRecording)
                let auditRecording = InferenceGraphRecorder(purpose: .audit)
                let audit = try ChessNetwork(arch: arch, bnMode: mode, initialization: .seeded(initSeed: 5),
                                             analysisTaps: true, graphRecorder: auditRecording)
                XCTAssertTrue(production.analysisTapReadbacks.isEmpty, name)
                XCTAssertFalse(audit.analysisTapReadbacks.isEmpty, name)
                XCTAssertFalse(productionRecording.recordedOperations.isEmpty, name)
                XCTAssertNil(productionRecording.recordingFailure, name)
                XCTAssertNil(auditRecording.recordingFailure, name)
                XCTAssertEqual(productionRecording.recordedOperations, auditRecording.recordedOperations, "\(name), \(mode)")
            }
        }
    }

    /// An Engram branch named like another site (`tower` after the stem would
    /// record `tower_output`) is refused at build: the audit keys taps by
    /// name, so one would silently replace the other.
    func testATapNameCollisionRefusesTheBuild() throws {
        try requireMetal()
        guard var arch = try Self.architectures().first(where: { $0.1.engram != nil })?.1,
              var engram = arch.engram,
              let index = engram.branches.firstIndex(where: { $0.insertion == .afterStem }) else {
            return XCTFail("the coverage set lost its after-stem Engram branch")
        }
        engram.branches[index].name = "tower"
        arch.engram = engram
        XCTAssertThrowsError(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 9),
                                              analysisTaps: true)) { error in
            guard case ChessNetworkError.analysisTapNameCollision("tower_output") = error else {
                return XCTFail("expected analysisTapNameCollision(tower_output), got \(error)")
            }
        }
        XCTAssertNoThrow(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 9)))
    }
}
