import Metal
import MetalPerformanceShadersGraph
import os
import XCTest
@testable import DrewsChessMachine

/// The ablation map's graph masks (`AblationSiteRecorder`,
/// `ChessNetwork.evaluateAblationPass`): every pass is checked against an
/// oracle built without masks — production inference, or a production
/// network whose weights were edited to remove the same unit.
final class AblationSitesTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// A small fp32 pre-activation tower (two blocks, no SE, no ReZero), so a
    /// branch is exactly conv2's output and the oracles are exact.
    private static let architecture = NetworkArchitecture(
        inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
        activationFunction: .relu, blockActivationStyle: .pre,
        blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
        blockConv1KernelSize: 3, blockConv2KernelSize: 3,
        blockSeStyle: .none, blockSeReductionRatio: 4,
        policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
        valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
        computeDataType: .float32
    )

    /// A few distinct positions, encoded.
    private static func boards(_ arch: NetworkArchitecture) throws -> (planes: [Float], count: Int) {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var planes: [Float] = []
        var count = 0
        for _ in 0..<6 {
            planes += BoardEncoder.encode(engine.state, encoding: arch.inputEncoding)
            count += 1
            let legal = MoveGenerator.legalMoves(for: engine.state)
            guard let move = legal.last else { break }
            _ = try engine.applyMoveAndAdvance(move)
        }
        return (planes, count)
    }

    private static func network(_ arch: NetworkArchitecture, weights: [[Float]], ablation: Bool) async throws -> ChessNetwork {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       ablationSites: ablation)
        try await network.loadWeights(weights)
        return network
    }

    private static func productionOutputs(_ network: ChessNetwork, _ boards: (planes: [Float], count: Int))
        async throws -> (policy: [Float], probs: [Float]) {
        let box = OutputBox()
        try await network.evaluateBatched(batchBoards: boards.planes, count: boards.count) { policy, _, probs in
            box.set(Array(policy), Array(probs))
        }
        return box.take()
    }

    private final class OutputBox: Sendable {
        private let value = OSAllocatedUnfairLock<([Float], [Float])>(initialState: ([], []))
        func set(_ policy: [Float], _ probs: [Float]) { value.withLock { $0 = (policy, probs) } }
        func take() -> (policy: [Float], probs: [Float]) { value.withLock { ($0.0, $0.1) } }
    }

    private static func maxAbsDifference(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        return zip(a, b).map { abs($0 - $1) }.max() ?? 0
    }

    /// Seeded weights, with the index of each plan tensor by name.
    private static func seededWeights(_ arch: NetworkArchitecture) async throws -> (weights: [[Float]], index: [String: Int]) {
        let seeded = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 51))
        let weights = try await seeded.exportWeights()
        let plan = arch.weightTensorPlan()
        return (weights, Dictionary(uniqueKeysWithValues: plan.enumerated().map { ($1.name, $0) }))
    }

    /// The registry: one site per (block, kind) in build order plus the value
    /// head's fc1, sized by the architecture; none on a production network.
    func testTheRegistryMatchesTheArchitecture() throws {
        try requireMetal()
        let arch = Self.architecture
        let production = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 1))
        XCTAssertTrue(production.ablationSites.isEmpty)
        let ablation = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 1), ablationSites: true)
        XCTAssertEqual(ablation.ablationSites.map(\.id).sorted(), ablation.ablationSites.map(\.id), "build order")
        XCTAssertEqual(ablation.ablationSites.map(\.id),
                       [.inputPlanes, .stem,
                        .blockPreactivation(block: 0), .blockMid(block: 0), .blockBranch(block: 0), .blockState(block: 0),
                        .blockPreactivation(block: 1), .blockMid(block: 1), .blockBranch(block: 1), .blockState(block: 1),
                        .tower, .policyIntermediate, .valueConv, .valueFC1])
        XCTAssertEqual(ablation.ablationSites.map(\.unitCount),
                       [arch.inputPlanes, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4, 16])
        XCTAssertEqual(ablation.ablationSites.first?.unitName(3), "input.plane003")
        XCTAssertEqual(ablation.ablationSites.first { $0.id == .blockPreactivation(block: 0) }?.unitName(3),
                       "block0.preact.ch003")
        XCTAssertThrowsError(try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 1),
                                              ablationSites: true,
                                              graphRecorder: InferenceGraphRecorder(purpose: .inferenceExport)))
    }

    /// The intact pass (every unit kept) equals production inference.
    func testTheIntactPassEqualsProductionInference() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let production = try await Self.productionOutputs(try await Self.network(arch, weights: seeded.weights, ablation: false), boards)
        let ablation = try await Self.network(arch, weights: seeded.weights, ablation: true)
        let intact = try await ablation.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:], readback: .outputs)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(intact.policy, production.policy), 1e-5)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(intact.valueProbs, production.probs), 1e-6)
    }

    /// Zeroing pre-activation channel c of block 1 equals a production
    /// network whose block-1 bn1 γ and β are zero at c (ReLU(0) = 0).
    func testAPreactivationChannelEqualsZeroingItsBatchNorm() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let channel = 5
        var edited = seeded.weights
        for name in ["blocks.1.bn1.weight", "blocks.1.bn1.bias"] {
            let i = try XCTUnwrap(seeded.index[name])
            edited[i][channel] = 0
        }
        let oracle = try await Self.productionOutputs(try await Self.network(arch, weights: edited, ablation: false), boards)
        let ablation = try await Self.network(arch, weights: seeded.weights, ablation: true)
        var keep = [Float](repeating: 1, count: 16)
        keep[channel] = 0
        let masked = try await ablation.evaluateAblationPass(
            boards: boards.planes, count: boards.count,
            feeds: [.blockPreactivation(block: 1): .init(keep: keep, fill: [Float](repeating: 0, count: 16 * 64))],
            readback: .outputs)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(masked.policy, oracle.policy), 1e-5)
    }

    /// Removing a block branch's channel c equals a production network whose
    /// block conv2 weights for output channel c are zero (no SE, no ReZero:
    /// the branch is conv2's output; the skip still carries the input).
    func testABranchChannelEqualsZeroingItsConv2Output() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let channel = 9
        var edited = seeded.weights
        let conv2 = try XCTUnwrap(seeded.index["blocks.0.conv2.weight"])
        let perOutput = edited[conv2].count / 16
        for k in 0..<perOutput { edited[conv2][channel * perOutput + k] = 0 }
        let oracle = try await Self.productionOutputs(try await Self.network(arch, weights: edited, ablation: false), boards)
        let ablation = try await Self.network(arch, weights: seeded.weights, ablation: true)
        var keep = [Float](repeating: 1, count: 16)
        keep[channel] = 0
        let masked = try await ablation.evaluateAblationPass(
            boards: boards.planes, count: boards.count,
            feeds: [.blockBranch(block: 0): .init(keep: keep, fill: [Float](repeating: 0, count: 16 * 64))],
            readback: .outputs)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(masked.policy, oracle.policy), 1e-5)
    }

    /// A value-head unit leaves the policy bit for bit unchanged and moves
    /// the value; a mean fill puts the given value only on removed units.
    func testAValueUnitChangesOnlyTheValue() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let ablation = try await Self.network(arch, weights: seeded.weights, ablation: true)
        let intact = try await ablation.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:], readback: .outputs)
        let keep = [Float](repeating: 0, count: 16)
        let masked = try await ablation.evaluateAblationPass(
            boards: boards.planes, count: boards.count,
            feeds: [.valueFC1: .init(keep: keep, fill: [Float](repeating: 0, count: 16))], readback: .outputs)
        XCTAssertEqual(masked.policy.map(\.bitPattern), intact.policy.map(\.bitPattern))
        XCTAssertNotEqual(masked.valueProbs, intact.valueProbs)
    }

    /// The batch sums the mean collector reads equal the sum of the intact
    /// site tensor read through the analysis taps.
    func testSiteSumsEqualTheIntactTensorSummed() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .overwrittenByLoad,
                                       analysisTaps: true, ablationSites: true)
        try await network.loadWeights(seeded.weights)
        let sums = try await network.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:],
                                                          readback: .siteSums)
        let taps = try await network.evaluateAnalysisTaps(boards: boards.planes, count: boards.count,
                                                          tapNames: ["value_fc1_act"])
        let tap = try XCTUnwrap(taps.first)
        var expected = [Float](repeating: 0, count: 16)
        for position in 0..<boards.count {
            for unit in 0..<16 { expected[unit] += tap.values[position * 16 + unit] }
        }
        let got = try XCTUnwrap(sums.siteSums[.valueFC1])
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(got, expected), 1e-4)
    }

    /// A pass record round-trips; a corrupted one is refused.
    func testPassRecordsRoundTripAndRefuseCorruption() throws {
        var record = AblationPassRecord(classes: 3)
        let probe = try XCTUnwrap(LichessProbeData.set200.probes.first)
        try record.append(ProbeResult(probe: probe, topMoves: [], expectedRank: 1, expectedProb: 0.7, legalCount: 20,
                                      legalEntropyNats: 1, uniformLegalEntropy: 3, illegalMass: 0,
                                      valueWDL: (0.5, 0.3, 0.2), verdict: .correctAndConfident))
        let data = record.encoded()
        XCTAssertEqual(try AblationPassRecord(decoding: data), record)
        var corrupted = data
        corrupted[corrupted.count / 2] ^= 0xFF
        XCTAssertThrowsError(try AblationPassRecord(decoding: corrupted))
    }
}
