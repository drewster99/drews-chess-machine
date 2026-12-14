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

    /// An Engram branch (one `patch3x3_square` feature set, heads of 8 + 8
    /// coordinates, value projection drawn standard so it is not zero).
    static func engramBranch(name: String, insertion: EngramInsertion, gate: EngramGate, seed: UInt64) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed,
                             heads: [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)]),
            tableInit: .normal(std: 0.35), valueInit: .standard, keyInit: .standard, gate: gate,
            storage: .modelComputeDtype)
    }

    /// `architecture` with an ungated Engram branch after the stem
    /// (`engram0`) and a gated one after block 0 (`engram1`), fp32.
    private static func engramArchitecture() throws -> NetworkArchitecture {
        var arch = architecture
        arch.engram = EngramConfiguration(branches: [
            engramBranch(name: "engram0", insertion: .afterStem, gate: .none, seed: 3),
            engramBranch(name: "engram1", insertion: .afterBlock(index: 0), gate: .keyValueDot, seed: 5),
        ])
        try arch.validate()
        return arch
    }

    /// Named weight tensors to edit; reading or writing a name the plan does
    /// not hold throws (an edit can never silently miss its tensor).
    private struct Tensors {
        var byName: [String: [Float]]

        func values(_ name: String) throws -> [Float] { try XCTUnwrap(byName[name], "no tensor \(name)") }

        mutating func set(_ name: String, _ values: [Float]) throws {
            let old = try self.values(name)
            XCTAssertEqual(old.count, values.count, name)
            byName[name] = values
        }

        mutating func update(_ name: String, _ change: (inout [Float]) -> Void) throws {
            var values = try self.values(name)
            change(&values)
            try set(name, values)
        }

        mutating func zero(_ name: String) throws {
            try update(name) { values in values = [Float](repeating: 0, count: values.count) }
        }
    }

    /// The seeded weights with `edit` applied, in plan order.
    private static func edited(_ seeded: (weights: [[Float]], index: [String: Int]),
                               _ edit: (inout Tensors) throws -> Void) throws -> [[Float]] {
        var tensors = Tensors(byName: Dictionary(uniqueKeysWithValues: seeded.index.map { ($0.key, seeded.weights[$0.value]) }))
        try edit(&tensors)
        var out = seeded.weights
        for (name, i) in seeded.index { out[i] = try tensors.values(name) }
        return out
    }

    /// Passes `feeds` through an ablation network of `arch` and compares the
    /// policy and value with a production network built from `oracle`.
    private static func assertMatchesOracle(_ arch: NetworkArchitecture, weights: [[Float]], oracle: [[Float]],
                                            feeds: [AblationSiteID: ChessNetwork.AblationSiteFeed],
                                            boards: (planes: [Float], count: Int)? = nil, oracleBoards: [Float]? = nil,
                                            tolerance: Float = 1e-5,
                                            file: StaticString = #filePath, line: UInt = #line) async throws {
        let positions = try boards ?? Self.boards(arch)
        let expected = try await productionOutputs(
            try await network(arch, weights: oracle, ablation: false), (oracleBoards ?? positions.planes, positions.count))
        let ablation = try await network(arch, weights: weights, ablation: true)
        let masked = try await ablation.evaluateAblationPass(boards: positions.planes, count: positions.count,
                                                             feeds: feeds, readback: .outputs)
        let intact = try await ablation.evaluateAblationPass(boards: positions.planes, count: positions.count,
                                                             feeds: [:], readback: .outputs)
        XCTAssertLessThanOrEqual(maxAbsDifference(masked.policy, expected.policy), tolerance, "policy", file: file, line: line)
        XCTAssertLessThanOrEqual(maxAbsDifference(masked.valueProbs, expected.probs), tolerance, "value", file: file, line: line)
        // The oracle must differ from the intact network, or the comparison
        // proves nothing.
        XCTAssertGreaterThan(maxAbsDifference(intact.policy, expected.policy) + maxAbsDifference(intact.valueProbs, expected.probs),
                             tolerance * 10, "the edit changed nothing", file: file, line: line)
    }

    private static func keep(_ count: Int, removing removed: [Int]) -> [Float] {
        var keep = [Float](repeating: 1, count: count)
        for i in removed { keep[i] = 0 }
        return keep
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

    // MARK: - Mean fills

    /// A single value fc1 unit filled with a non-zero value equals a
    /// production network whose fc1 column for that unit is zero and whose
    /// bias is that value (ReLU keeps it); the fill entries of kept units
    /// are ignored.
    func testAMeanFillReplacesOnlyTheRemovedHiddenUnit() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let unit = 7, value: Float = 0.75, hidden = 16
        let oracle = try Self.edited(seeded) { tensors in
            try tensors.update("value.fc1.weight") { w in for i in 0..<(w.count / hidden) { w[i * hidden + unit] = 0 } }
            try tensors.update("value.fc1.bias") { $0[unit] = value }
        }
        var fill = [Float](repeating: 5, count: hidden)
        fill[unit] = value
        try await Self.assertMatchesOracle(arch, weights: seeded.weights, oracle: oracle,
                                           feeds: [.valueFC1: .init(keep: Self.keep(hidden, removing: [unit]), fill: fill)])
    }

    /// A channel site's fill is per channel and per square in NCHW order:
    /// input plane p filled with a pattern over the squares equals production
    /// on boards whose plane p holds that pattern; other planes' fill entries
    /// are ignored.
    func testAChannelFillIsPerSquare() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let positions = try Self.boards(arch)
        let planes = arch.inputPlanes, plane = 3
        var fill = [Float](repeating: 9, count: planes * 64)
        var pattern = [Float](repeating: 0, count: 64)
        for square in 0..<64 { pattern[square] = Float((square * 7) % 5) / 4 }
        for square in 0..<64 { fill[plane * 64 + square] = pattern[square] }
        var editedBoards = positions.planes
        for position in 0..<positions.count {
            for square in 0..<64 { editedBoards[(position * planes + plane) * 64 + square] = pattern[square] }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: seeded.weights,
            feeds: [.inputPlanes: .init(keep: Self.keep(planes, removing: [plane]), fill: fill)],
            boards: positions, oracleBoards: editedBoards)
    }

    /// A pre-activation channel filled with a constant equals bn1 γ = 0 and
    /// β = that constant there (ReLU keeps it).
    func testAPreactivationChannelMeanFillEqualsAConstantBatchNorm() async throws {
        try requireMetal()
        let arch = Self.architecture
        let seeded = try await Self.seededWeights(arch)
        let channel = 4, value: Float = 0.4
        let oracle = try Self.edited(seeded) { tensors in
            try tensors.update("blocks.1.bn1.weight") { $0[channel] = 0 }
            try tensors.update("blocks.1.bn1.bias") { $0[channel] = value }
        }
        var fill = [Float](repeating: -3, count: 16 * 64)
        for square in 0..<64 { fill[channel * 64 + square] = value }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: oracle,
            feeds: [.blockPreactivation(block: 1): .init(keep: Self.keep(16, removing: [channel]), fill: fill)])
    }

    // MARK: - Post-activation, SE, skip projection, feature skip

    /// Post-activation `blockMid` (after bn1 + act1): removing channel c
    /// equals zeroing that block's bn1 γ and β at c (ReLU(0) = 0).
    func testAPostActivationMidChannelEqualsZeroingItsBatchNorm() async throws {
        try requireMetal()
        let arch = InitNeutralOptionsTests.architecture()
        let seeded = try await Self.seededWeights(arch)
        let channel = 6
        let oracle = try Self.edited(seeded) { tensors in
            try tensors.update("blocks.0.bn1.weight") { $0[channel] = 0 }
            try tensors.update("blocks.0.bn1.bias") { $0[channel] = 0 }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: oracle,
            feeds: [.blockMid(block: 0): .init(keep: Self.keep(16, removing: [channel]), fill: [Float](repeating: 0, count: 16 * 64))])
    }

    /// The whole SE module bypassed equals an SE whose gate is 1 and bias 0:
    /// fc2 weights zero, the gate half's bias saturating sigmoid to 1 in fp32,
    /// the bias half zero. Both styles: attenuate-only (block 0) and
    /// scale-and-bias (block 1).
    func testAnSEBypassEqualsAnOpenGate() async throws {
        try requireMetal()
        let arch = InitNeutralOptionsTests.architecture()
        let seeded = try await Self.seededWeights(arch)
        let attenuate = try Self.edited(seeded) { tensors in
            try tensors.zero("blocks.0.se_attenuate.fc2.weight")
            try tensors.update("blocks.0.se_attenuate.fc2.bias") { bias in bias = [Float](repeating: 30, count: bias.count) }
        }
        try await Self.assertMatchesOracle(arch, weights: seeded.weights, oracle: attenuate,
                                           feeds: [.blockSE(block: 0): .init(keep: [0], fill: [0])])
        let channels = 24
        let scaleAndBias = try Self.edited(seeded) { tensors in
            try tensors.zero("blocks.1.se_scalebias.fc2.weight")
            try tensors.set("blocks.1.se_scalebias.fc2.bias", (0..<(2 * channels)).map { $0 < channels ? 30 : 0 })
        }
        try await Self.assertMatchesOracle(arch, weights: seeded.weights, oracle: scaleAndBias,
                                           feeds: [.blockSE(block: 1): .init(keep: [0], fill: [0])])
    }

    /// A width-change block's projected skip channel c removed equals the
    /// skip projection's output row c zeroed.
    func testASkipProjectionChannelEqualsZeroingItsRow() async throws {
        try requireMetal()
        let arch = InitNeutralOptionsTests.architecture()
        let seeded = try await Self.seededWeights(arch)
        let channel = 11, inputs = 16
        let oracle = try Self.edited(seeded) { tensors in
            try tensors.update("blocks.1.skip_proj.weight") { w in for k in 0..<inputs { w[channel * inputs + k] = 0 } }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: oracle,
            feeds: [.blockSkipProjection(block: 1): .init(keep: Self.keep(24, removing: [channel]),
                                                          fill: [Float](repeating: 0, count: 24 * 64))])
    }

    /// The routed feature skip's channel c removed equals the compress
    /// node's input column (tower width + c) zeroed; the whole edge equals
    /// every skip column zeroed.
    func testAFeatureSkipChannelEqualsZeroingItsCompressColumn() async throws {
        try requireMetal()
        var arch = Self.architecture
        arch.featureSkipSource = .stemOutput
        arch.featureSkipFusion = .compressConvBNReLU
        arch.featureSkipToPolicyHead = true
        arch.featureSkipToValueHead = true
        try arch.setActivation(.relu, at: .featureSkip)
        try arch.validate()
        let seeded = try await Self.seededWeights(arch)
        let tower = 16, inputs = 32, channel = 2
        let one = try Self.edited(seeded) { tensors in
            try tensors.update("feature_skip.conv.weight") { w in for o in 0..<tower { w[o * inputs + tower + channel] = 0 } }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: one,
            feeds: [.featureSkip: .init(keep: Self.keep(16, removing: [channel]), fill: [Float](repeating: 0, count: 16 * 64))])
        let whole = try Self.edited(seeded) { tensors in
            try tensors.update("feature_skip.conv.weight") { w in
                for o in 0..<tower { for c in 0..<16 { w[o * inputs + tower + c] = 0 } }
            }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: whole,
            feeds: [.featureSkip: .init(keep: [Float](repeating: 0, count: 16), fill: [Float](repeating: 0, count: 16 * 64))])
    }

    // MARK: - Engram

    /// The registry of an Engram network is in build order (each branch's
    /// sites before its block's state), and its intact pass equals
    /// production inference.
    func testAnEngramNetworkIsInBuildOrderAndIntactEqualsProduction() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let ablation = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 1), ablationSites: true)
        let ids = ablation.ablationSites.map(\.id)
        XCTAssertEqual(ids.sorted(), ids, "build order")
        XCTAssertEqual(Array(ids.prefix(5)), [
            .inputPlanes, .stem, .engramRows(branch: "engram0", position: -1),
            .engramContribution(branch: "engram0", position: -1), .blockPreactivation(block: 0)])
        let state0 = try XCTUnwrap(ids.firstIndex(of: .blockState(block: 0)))
        let gate1 = try XCTUnwrap(ids.firstIndex(of: .engramGate(branch: "engram1", position: 0)))
        XCTAssertLessThan(gate1, state0, "the branch after block 0 is built before block 0's state")
        let seeded = try await Self.seededWeights(arch)
        let boards = try Self.boards(arch)
        let production = try await Self.productionOutputs(try await Self.network(arch, weights: seeded.weights, ablation: false), boards)
        let network = try await Self.network(arch, weights: seeded.weights, ablation: true)
        let intact = try await network.evaluateAblationPass(boards: boards.planes, count: boards.count, feeds: [:], readback: .outputs)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(intact.policy, production.policy), 1e-5)
        XCTAssertLessThanOrEqual(Self.maxAbsDifference(intact.valueProbs, production.probs), 1e-6)
    }

    /// Engram masks through the weights equal removing the unit: a value
    /// channel = that output row of the value projection zeroed; a head =
    /// its table zeroed (every one of its coordinates is 0 for the value
    /// and the key alike); the feature set = every head's table zeroed; the
    /// gate closed or the whole branch removed = the value projection zeroed.
    func testEngramMasksEqualRemovingTheUnit() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let seeded = try await Self.seededWeights(arch)
        let channels = 16, joined = 16, channel = 5
        let zeroFill = [Float](repeating: 0, count: channels * 64)
        // A value channel of the gated branch.
        let row = try Self.edited(seeded) { tensors in
            try tensors.update("engram1.value.weight") { w in for k in 0..<joined { w[channel * joined + k] = 0 } }
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: row,
            feeds: [.engramContribution(branch: "engram1", position: 0):
                        .init(keep: Self.keep(channels, removing: [channel]), fill: zeroFill)])
        // Head 1's coordinates (8..<16) of the gated branch.
        let head = try Self.edited(seeded) { try $0.zero("engram1.table1.weight") }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: head,
            feeds: [.engramRows(branch: "engram1", position: 0):
                        .init(keep: Self.keep(joined, removing: Array(8..<16)), fill: [Float](repeating: 0, count: joined * 64))])
        // The feature set: every coordinate.
        let set = try Self.edited(seeded) { tensors in
            try tensors.zero("engram1.table0.weight")
            try tensors.zero("engram1.table1.weight")
        }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: set,
            feeds: [.engramRows(branch: "engram1", position: 0):
                        .init(keep: [Float](repeating: 0, count: joined), fill: [Float](repeating: 0, count: joined * 64))])
        // The gate closed, and the whole branch removed.
        let off = try Self.edited(seeded) { try $0.zero("engram1.value.weight") }
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: off,
            feeds: [.engramGate(branch: "engram1", position: 0): .init(keep: [0], fill: [Float](repeating: 0, count: 64))])
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: off,
            feeds: [.engramContribution(branch: "engram1", position: 0):
                        .init(keep: [Float](repeating: 0, count: channels), fill: zeroFill)])
    }

    /// The additive fill of a site masked through its weights: the ungated
    /// branch after the stem with value channel c removed and filled with a
    /// constant k adds k to the trunk at c, which equals a production network
    /// whose value row c is zero and whose stem BN β[c] is raised by k (the
    /// trunk there is the stem BN's output). Kept channels' fill entries
    /// must add nothing (`AblationMapCLI.additiveFill`).
    func testAnAdditiveFillAddsOnlyOnTheRemovedChannel() async throws {
        try requireMetal()
        let arch = try Self.engramArchitecture()
        let seeded = try await Self.seededWeights(arch)
        let channels = 16, joined = 16, channel = 9, value: Float = 0.3
        let oracle = try Self.edited(seeded) { tensors in
            try tensors.update("engram0.value.weight") { w in for k in 0..<joined { w[channel * joined + k] = 0 } }
            try tensors.update("stem.bn.bias") { $0[channel] += value }
        }
        let keep = Self.keep(channels, removing: [channel])
        let fill = AblationMapCLI.additiveFill([Float](repeating: value, count: channels * 64), keep: keep, unitCount: channels)
        XCTAssertEqual(fill.filter { $0 != 0 }.count, 64, "only the removed channel's squares")
        try await Self.assertMatchesOracle(
            arch, weights: seeded.weights, oracle: oracle,
            feeds: [.engramContribution(branch: "engram0", position: -1): .init(keep: keep, fill: fill)],
            tolerance: 1e-4)
    }
}
