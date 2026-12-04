import XCTest
import Metal
import MetalPerformanceShadersGraph
@testable import DrewsChessMachine

/// The Engram branch in the network graph (plan
/// `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`, phase 3): built at
/// every insertion point, fed its row indices at every entry point, exact
/// against CPU references, identical to its plain twin while its value
/// projection is zero, and refused where it is not supported yet (recording,
/// graph audit, Core ML).
final class EngramGraphTests: XCTestCase {

    // MARK: - Fixtures

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// Sendable carrier for values handed out of a network's `consume` closure.
    private final class Box<T>: @unchecked Sendable {
        var value: T
        init(_ value: T) { self.value = value }
    }

    /// The current preset cut down to 3 blocks of 32 channels, in `dataType`
    /// (bf16 keeps the preset's tail), with `branches`.
    private static func tinyArchitecture(
        _ branches: [EngramBranch]?, dataType: ComputeDataType = .float32
    ) throws -> NetworkArchitecture {
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.blockGroups[0].count = 3
        arch.blockGroups[0].channels = 32
        if dataType != arch.computeDataType {
            arch = try arch.withComputeDataType(dataType, tail: dataType == .float32 ? nil : .mixedFinalProjection)
        }
        arch.engram = branches.map { EngramConfiguration(branches: $0) }
        try arch.validate()
        return arch
    }

    private static func branch(
        name: String = "engram0",
        insertion: EngramInsertion,
        heads: [EngramHead] = [EngramHead(rows: 1 << 10, width: 8), EngramHead(rows: 1 << 9, width: 8)],
        seed: UInt64 = 7,
        valueInit: EngramValueInit = .zero,
        gate: EngramGate = .keyValueDot,
        storage: EngramStorage = .modelComputeDtype
    ) -> EngramBranch {
        EngramBranch(
            name: name, featureSet: .patch3x3Square, insertion: insertion, placement: .afterOutputNorm,
            hash: EngramHash(algorithm: .splitmix64BitSlice, seed: seed, heads: heads),
            tableInit: .normal(std: 0.35), valueInit: valueInit, keyInit: .standard, gate: gate, storage: storage)
    }

    /// Real encoded positions (the large probe set), `count` of them.
    private static func boards(_ count: Int, encoding: InputEncoding) -> [Float] {
        var boards: [Float] = []
        for probe in LichessProbeData.largeSet.prefix(count) {
            boards += BoardEncoder.encode(probe.state, encoding: encoding)
        }
        return boards
    }

    private static func planIndex(_ name: String, in arch: NetworkArchitecture) throws -> Int {
        try XCTUnwrap(arch.weightTensorPlan().firstIndex { $0.name == name }, "plan has no \(name)")
    }

    /// The single-position outputs of `network` for each board: policy
    /// logits and value scalar, through `evaluate(board:)`.
    private static func singleOutputs(_ network: ChessNetwork, boards: [Float], count: Int) async throws
        -> (policy: [Float], value: [Float]) {
        let stride = boards.count / count
        var policy: [Float] = []
        var value: [Float] = []
        for i in 0..<count {
            let box = Box<([Float], Float)>(([], .nan))
            try await network.evaluate(board: Array(boards[i * stride ..< (i + 1) * stride])) { p, v in
                box.value = (Array(p), v)
            }
            policy += box.value.0
            value.append(box.value.1)
        }
        return (policy, value)
    }

    /// Asserts `x` and `y` agree element by element to `steps` bf16
    /// spacings of the larger magnitude (spacing 2^(exponent − 7)), or to
    /// `nearZero` absolutely where that magnitude is below 1/16; and that
    /// every element is finite.
    static func assertWithinBF16(_ x: [Float], _ y: [Float], steps: Float, nearZero: Float, _ message: String,
                                 file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(x.count, y.count, message, file: file, line: line)
        var worstSteps: Float = 0, worstNearZero: Float = 0
        for (u, v) in zip(x, y) {
            guard u.isFinite, v.isFinite else {
                return XCTFail("\(message): non-finite \(u) vs \(v)", file: file, line: line)
            }
            let magnitude = max(abs(u), abs(v))
            if magnitude >= 1.0 / 16 {
                let spacing = Float(sign: .plus, exponent: magnitude.exponent - 7, significand: 1)
                worstSteps = max(worstSteps, abs(u - v) / spacing)
            } else {
                worstNearZero = max(worstNearZero, abs(u - v))
            }
        }
        XCTAssertLessThanOrEqual(worstSteps, steps, "\(message): bf16 steps", file: file, line: line)
        XCTAssertLessThanOrEqual(worstNearZero, nearZero, "\(message): below 1/16", file: file, line: line)
    }

    private static func mismatches(_ a: [Float], _ b: [Float]) -> Int {
        guard a.count == b.count else { return max(a.count, b.count) }
        return zip(a, b).reduce(0) { $0 + ($1.0.bitPattern == $1.1.bitPattern || $1.0 == $1.1 ? 0 : 1) }
    }

    // MARK: - Zero value projection = plain twin

    /// Protects: an Engram network whose value projection is zero computes
    /// exactly what the same network without the branch computes — the
    /// guarantee that adding Engram (fresh or by graft) starts from the plain
    /// network's behavior — at every kind of insertion point, in fp32 and
    /// bf16: every layer bit for bit (audit taps), and the single-position
    /// and batched entry points bit for bit in fp32, within bf16 rounding in
    /// bf16 (see the comment there).
    /// Fails if: the branch changes the trunk when α·v = 0 (wrong add, a
    /// gate that is not finite, a dtype round trip), or an entry point feeds
    /// the wrong indices or none.
    func testAZeroValueProjectionNetworkEqualsItsPlainTwinBitForBit() async throws {
        try requireMetal()
        let count = 8
        let insertions: [EngramInsertion] = [.afterStem, .afterBlock(index: 0), .afterBlock(index: 2)]
        for dataType in [ComputeDataType.float32, .bFloat16] {
            for insertion in insertions {
                let label = "\(dataType.rawValue) \(insertion)"
                let plainArch = try Self.tinyArchitecture(nil, dataType: dataType)
                let engramArch = try Self.tinyArchitecture([Self.branch(insertion: insertion)], dataType: dataType)
                let plain = try ChessNetwork(arch: plainArch, initialization: .seeded(initSeed: 11))
                let engram = try ChessNetwork(arch: engramArch, initialization: .seeded(initSeed: 12))

                // The twin: every tensor the plain network has, copied by name.
                let plainWeights = try await plain.exportWeights()
                let plainByName = Dictionary(uniqueKeysWithValues: zip(plainArch.weightTensorPlan().map(\.name),
                                                                       plainWeights))
                var engramWeights = try await engram.exportWeights()
                var copied = 0
                for (i, spec) in engramArch.weightTensorPlan().enumerated() {
                    if let w = plainByName[spec.name] {
                        engramWeights[i] = w
                        copied += 1
                    }
                }
                XCTAssertEqual(copied, plainWeights.count, label)
                try await engram.loadWeights(engramWeights)

                let boards = Self.boards(count, encoding: plainArch.inputEncoding)

                // Every audit tap, every layer from the stem through both
                // heads: bit for bit in both dtypes. This is the proof that
                // the branch adds exactly zero.
                let plainTapped = try ChessNetwork(arch: plainArch, initialization: .overwrittenByLoad, analysisTaps: true)
                let engramTapped = try ChessNetwork(arch: engramArch, initialization: .overwrittenByLoad, analysisTaps: true)
                try await plainTapped.loadWeights(plainWeights)
                try await engramTapped.loadWeights(engramWeights)
                let plainTaps = try await plainTapped.evaluateAnalysisTaps(boards: boards, count: count)
                let engramTaps = Dictionary(uniqueKeysWithValues: try await engramTapped
                    .evaluateAnalysisTaps(boards: boards, count: count).map { ($0.name, $0.values) })
                for tap in plainTaps {
                    let other = try XCTUnwrap(engramTaps[tap.name], "\(label) tap \(tap.name)")
                    XCTAssertEqual(Self.mismatches(tap.values, other), 0, "\(label) tap \(tap.name)")
                }

                // The production entry points (single position, compiled
                // batched executable): bit for bit in fp32. In bf16, MPSGraph
                // picks different kernels for the two graphs' policy head at
                // some insertion points (measured 2026-12-03, macOS 27.2,
                // after block 0: policy logits differ by up to 0.4% of their
                // magnitude in both paths while the value outputs and every
                // tap above are bit-identical, and the plain network alone
                // moves by as much under another compile option), so bf16 is
                // held to bf16 rounding there.
                let sa = try await Self.singleOutputs(plain, boards: boards, count: count)
                let sb = try await Self.singleOutputs(engram, boards: boards, count: count)
                let a = try await CoreMLParity.networkOutputs(network: plain, boards: boards, count: count)
                let b = try await CoreMLParity.networkOutputs(network: engram, boards: boards, count: count)
                let pairs = [("single policy", sa.policy, sb.policy), ("single value", sa.value, sb.value),
                             ("batched policy", a.policy, b.policy), ("batched value", a.value, b.value),
                             ("batched W/D/L", a.valueProbabilities, b.valueProbabilities)]
                for (what, x, y) in pairs {
                    XCTAssertEqual(x.count, y.count, "\(what) \(label)")
                    switch dataType {
                    case .float32:
                        XCTAssertEqual(Self.mismatches(x, y), 0, "\(what) \(label)")
                    case .bFloat16, .float16:
                        // Per element, against that element's own bf16
                        // spacing (2^(exponent − 7)); below 1/16 in magnitude
                        // an absolute tolerance instead (a relative step
                        // there is tiny and meaningless for values that are
                        // sums of larger terms). Measured 2026-12-03 (macOS
                        // 27.2, this fixture, worst over the three insertion
                        // points): policy 4.5 steps / 0.0023 below 1/16,
                        // value 0 steps / 1.2e-4, W/D/L 0.24 steps / 0. The
                        // bounds are about 1.8× those, rounded up.
                        let bound: (steps: Float, nearZero: Float)
                        switch what {
                        case "single policy", "batched policy": bound = (8, 0.004)
                        case "single value", "batched value": bound = (2, 2.5e-4)
                        default: bound = (1, 1e-4)
                        }
                        Self.assertWithinBF16(x, y, steps: bound.steps, nearZero: bound.nearZero, "\(what) \(label)")
                    }
                }
                XCTAssertTrue(b.policy.allSatisfy(\.isFinite), label)
            }
        }
    }

    // MARK: - Gather and gate against CPU references

    /// Protects: each square reads its own head rows — the row its index
    /// plane names, for the right head, at the right square of the right
    /// position — and the value projection maps them to the trunk channels.
    /// Fails if: the index planes are sliced in the wrong head order, the
    /// gathered rows are laid out in the wrong square or channel order, or
    /// heads are joined in the wrong order.
    func testTheBranchContributionIsTheGatheredRowsProjected() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture(
            [Self.branch(insertion: .afterBlock(index: 1), valueInit: .standard, gate: .none)])
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 3), analysisTaps: true)
        let count = 5
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let taps = try await network.evaluateAnalysisTaps(boards: boards, count: count)
        let contribution = try XCTUnwrap(taps.first { $0.name == "engram0_contribution" })
        let channels = 32
        XCTAssertEqual(contribution.shape, [count, channels, 8, 8])

        let weights = try await network.exportWeights()
        let branch = try XCTUnwrap(arch.engram?.branches[0])
        let tables = try branch.hash.heads.indices.map {
            weights[try Self.planIndex(branch.tableTensorName(head: $0), in: arch)]
        }
        let value = weights[try Self.planIndex(branch.valueTensorName, in: arch)]
        let indexer = try XCTUnwrap(try EngramIndexer.make(for: arch))
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }
        let heads = branch.hash.heads
        let joinedWidth = heads.reduce(0) { $0 + $1.width }
        var worst = 0.0
        var scale = 0.0
        for b in 0..<count {
            for square in 0..<64 {
                // The joined rows of this square, head by head.
                var joined: [Double] = []
                for (h, head) in heads.enumerated() {
                    let row = Int(indices[(b * indexer.totalHeads + h) * 64 + square])
                    joined += (0..<head.width).map { Double(tables[h][row * head.width + $0]) }
                }
                for c in 0..<channels {
                    var expected = 0.0
                    for w in 0..<joinedWidth { expected += Double(value[c * joinedWidth + w]) * joined[w] }
                    let actual = Double(contribution.values[(b * channels + c) * 64 + square])
                    worst = max(worst, abs(actual - expected))
                    scale = max(scale, abs(expected))
                }
            }
        }
        XCTAssertGreaterThan(scale, 0.1, "a non-trivial contribution")
        XCTAssertLessThan(worst, 1e-4 * scale, "largest error \(worst) at scale \(scale)")
    }

    /// Protects: the `key_value_dot` gate is α = σ(RMSNorm(h)·RMSNorm(k)/√C)
    /// per square, from the trunk at the insertion point and the key there.
    /// Fails if: the norm, the dot's axis, the 1/√C scale or the epsilon
    /// change, or the gate reads another tensor than the trunk.
    func testTheGateMatchesItsCPUDefinition() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture([Self.branch(insertion: .afterStem, valueInit: .standard)])
        let network = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 4), analysisTaps: true)
        let count = 3
        let taps = try await network.evaluateAnalysisTaps(boards: Self.boards(count, encoding: arch.inputEncoding),
                                                          count: count)
        let trunk = try XCTUnwrap(taps.first { $0.name == "engram0_trunk" })
        let key = try XCTUnwrap(taps.first { $0.name == "engram0_key" })
        let gate = try XCTUnwrap(taps.first { $0.name == "engram0_gate" })
        let channels = 32
        XCTAssertEqual(gate.shape, [count, 1, 8, 8])
        let epsilon = Double(ChessNetwork.engramGateRMSNormEpsilon)
        var worst = 0.0
        var spread = (low: 1.0, high: 0.0)
        for b in 0..<count {
            for square in 0..<64 {
                func column(_ t: ChessNetwork.AnalysisTapValues) -> [Double] {
                    (0..<channels).map { Double(t.values[(b * channels + $0) * 64 + square]) }
                }
                let h = column(trunk)
                let k = column(key)
                let rmsH = (h.reduce(0) { $0 + $1 * $1 } / Double(channels) + epsilon).squareRoot()
                let rmsK = (k.reduce(0) { $0 + $1 * $1 } / Double(channels) + epsilon).squareRoot()
                let dot = zip(h, k).reduce(0) { $0 + ($1.0 / rmsH) * ($1.1 / rmsK) }
                let expected = 1 / (1 + exp(-dot / Double(channels).squareRoot()))
                let actual = Double(gate.values[b * 64 + square])
                worst = max(worst, abs(actual - expected))
                spread = (min(spread.low, expected), max(spread.high, expected))
            }
        }
        XCTAssertLessThan(worst, 1e-5)
        XCTAssertLessThan(spread.low, spread.high - 0.05, "the gate varies over squares")
    }

    // MARK: - Every entry point

    /// Protects: every way the app runs a network feeds an Engram model its
    /// indices — single, with distribution, value distribution, both batched
    /// forms, the value baseline, the analysis taps and the BN calibration a
    /// fresh inference network runs — and gets finite outputs.
    /// Fails if: an entry point leaves `engram_indices` unfed (MPSGraph
    /// refuses the run) or feeds a stale or wrong-sized array.
    func testEveryEvaluationEntryPointAcceptsAnEngramModel() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture(
            [Self.branch(insertion: .afterBlock(index: 0), valueInit: .standard),
             Self.branch(name: "late", insertion: .afterBlock(index: 2), valueInit: .standard, gate: .none,
                         storage: .fp32)],
            dataType: .bFloat16)
        let player = try ChessMPSNetwork(.randomWeights(initSeed: 5), arch: arch)
        let network = player.network
        let count = 6
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let one = Array(boards[0 ..< boards.count / count])

        let single = Box<([Float], Float)>(([], .nan))
        try await network.evaluate(board: one) { p, v in single.value = (Array(p), v) }
        XCTAssertEqual(single.value.0.count, ChessNetwork.policySize)
        XCTAssertTrue(single.value.0.allSatisfy(\.isFinite) && single.value.1.isFinite)

        let withDistribution = Box<[Float]>([])
        try await network.evaluateWithValueDistribution(board: one) { _, d in
            withDistribution.value = [d.win, d.draw, d.loss]
        }
        XCTAssertTrue(withDistribution.value.count == 3 && withDistribution.value.allSatisfy(\.isFinite))
        let distribution = try await network.evaluateValueDistribution(board: one)
        XCTAssertEqual(distribution.win + distribution.draw + distribution.loss, 1, accuracy: 1e-3)

        let batched = try await CoreMLParity.networkOutputs(network: network, boards: boards, count: count)
        XCTAssertTrue(batched.policy.allSatisfy(\.isFinite) && batched.value.allSatisfy(\.isFinite))
        let pointerValues = Box<[Float]>([])
        let pointer = UnsafeMutablePointer<Float>.allocate(capacity: boards.count)
        defer { pointer.deallocate() }
        pointer.initialize(from: boards, count: boards.count)
        try await network.evaluateBatched(batchBoardsPointer: pointer, floatCount: boards.count, count: count) { _, v, _ in
            pointerValues.value = Array(v)
        }
        XCTAssertEqual(pointerValues.value, batched.value, "both batched forms read the same indices")

        let indexer = try XCTUnwrap(network.engramIndexInput?.indexer)
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }
        let baseline = Box<MPSGraphTensorData?>(nil)
        try await network.computeValueBaselineGPU(batchBoards: boards, count: count, engramIndices: indices) {
            baseline.value = $0
        }
        try network.verifyPendingValueBaseline()
        let baselineValues = ChessNetwork.readFloatsFP32(from: try XCTUnwrap(baseline.value), count: count)
        XCTAssertTrue(baselineValues.allSatisfy(\.isFinite))

        let tapped = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad, analysisTaps: true)
        try await tapped.loadWeights(try await network.exportWeights())
        let taps = try await tapped.evaluateAnalysisTaps(boards: boards, count: count)
        for name in ["engram0_gate", "engram0_contribution", "late_contribution"] {
            let tap = try XCTUnwrap(taps.first { $0.name == name }, name)
            XCTAssertTrue(tap.values.allSatisfy(\.isFinite), name)
        }
    }

    /// Protects: a network without Engram gets no second input — nothing in
    /// its graph or feeds changes.
    /// Fails if: the index placeholder or its feeds are built unconditionally.
    func testANetworkWithoutEngramHasNoIndexInput() throws {
        try requireMetal()
        let network = try ChessNetwork(arch: try Self.tinyArchitecture(nil), initialization: .overwrittenByLoad)
        XCTAssertNil(network.engramIndexInput)
        XCTAssertEqual(Array(network.dummyInputFeeds.keys), [network.inputPlaceholder])
    }

    // MARK: - Plan contract and weight I/O

    /// Protects: an Engram network's variables follow `weightTensorPlan()`
    /// position for position in both BN modes, with the plan's decay groups
    /// and each table in its storage dtype.
    /// Fails if: the builder appends a branch's tensors in another order or
    /// at another point than the plan, decays a table, or stores a table in
    /// the wrong dtype.
    func testEngramVariablesFollowThePlanInBothModes() throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture(
            [Self.branch(insertion: .afterStem, storage: .fp32),
             Self.branch(name: "late", insertion: .afterBlock(index: 1), gate: .none)],
            dataType: .bFloat16)
        let plan = arch.weightTensorPlan()
        for mode in [BNMode.inference, .training] {
            let net = try ChessNetwork(arch: arch, bnMode: mode, initialization: .seeded(initSeed: 1))
            let all = net.trainableVariables + net.bnRunningStatsVariables
            XCTAssertEqual(all.count, plan.count, "\(mode)")
            for (i, spec) in plan.enumerated() where i < all.count {
                XCTAssertEqual(WeightTensorSpec.squeeze((all[i].shape ?? []).map(\.intValue)), spec.squeezedShape,
                               "\(mode) position \(i) \(spec.name)")
                guard spec.name.hasPrefix("engram0.") || spec.name.hasPrefix("late.") else { continue }
                XCTAssertEqual(net.trainableShouldDecay[i], spec.kind != .embeddingTable, spec.name)
                let expectedType: MPSDataType = spec.name.hasPrefix("engram0.table") ? .float32 : .bFloat16
                XCTAssertEqual(all[i].dataType, expectedType, spec.name)
            }
        }
    }

    /// Protects: export → load → export returns every tensor unchanged,
    /// tables included, and a table stored fp32 inside a bf16 model keeps its
    /// fp32 values while a model-dtype table holds them rounded to bf16.
    /// Fails if: the load or export path converts a table through the model
    /// dtype regardless of its storage, or mis-sizes its load buffer.
    func testWeightsRoundTripWithEachTableInItsStorageDtype() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture(
            [Self.branch(insertion: .afterStem, storage: .fp32),
             Self.branch(name: "late", insertion: .afterBlock(index: 1), gate: .none)],
            dataType: .bFloat16)
        let seed: UInt64 = 9
        let source = try ChessNetwork(arch: arch, initialization: .seeded(initSeed: seed))
        let exported = try await source.exportWeights()
        let copy = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad)
        try await copy.loadWeights(exported)
        let again = try await copy.exportWeights()
        XCTAssertEqual(exported.count, again.count)
        for (i, pair) in zip(exported, again).enumerated() {
            XCTAssertEqual(Self.mismatches(pair.0, pair.1), 0, arch.weightTensorPlan()[i].name)
        }

        let plan = arch.weightTensorPlan()
        for (name, storedType) in [("engram0.table0.weight", MPSDataType.float32), ("late.table1.weight", .bFloat16)] {
            let index = try Self.planIndex(name, in: arch)
            let drawn = try WeightInitScheme.engramTableStoredValues(
                initSeed: seed, spec: plan[index], tableInit: .normal(std: 0.35))
            let held = ChessNetwork.decodeWeightData(ChessNetwork.makeWeightData(drawn, dataType: storedType),
                                                     dataType: storedType)
            XCTAssertEqual(Self.mismatches(exported[index], held), 0, name)
            if storedType == .float32 {
                XCTAssertEqual(Self.mismatches(exported[index], drawn), 0, "\(name) keeps its fp32 values")
            }
        }
    }

    // MARK: - Refusals

    /// Protects: recording (export and audit), the Core ML exporter and the
    /// graph-audit / benchmark / parity checks refuse an Engram architecture
    /// up front with one named error, and leave a plain one alone.
    /// Fails if: a recording path builds an Engram network (its gather and
    /// Int32 input have no recorded form), or the shared check stops naming
    /// the branches.
    func testRecordingAndCoreMLRefuseAnEngramArchitecture() throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture([Self.branch(insertion: .afterStem)])
        func assertRefused(_ what: String, _ body: () throws -> Void) {
            XCTAssertThrowsError(try body(), what) { error in
                guard case InferenceGraphRecorder.RecordingError.engramNotSupported(let detail) = error else {
                    return XCTFail("\(what): unexpected error \(error)")
                }
                XCTAssertTrue(detail.contains("engram0"), what)
            }
        }
        assertRefused("shared check") { try InferenceGraphRecorder.refuseEngram(arch) }
        assertRefused("export recording") { _ = try InferenceGraphExport.record(architecture: arch) }
        assertRefused("audit recording") {
            _ = try ChessNetwork(arch: arch, initialization: .overwrittenByLoad,
                                 graphRecorder: InferenceGraphRecorder(purpose: .audit))
        }
        XCTAssertNoThrow(try InferenceGraphRecorder.refuseEngram(try Self.tinyArchitecture(nil)))
    }

    // MARK: - Review fixes (batch B)

    /// Every bundled test-set probe, both sets in order (4,635 positions):
    /// enough for two disjoint batches of 1,024.
    private static let allProbes = LichessProbeData.modelFileTestSets.flatMap(\.probes)

    /// Real encoded positions `range` of `allProbes`.
    private static func boards(_ range: Range<Int>, encoding: InputEncoding) throws -> [Float] {
        let probes = allProbes
        guard probes.count >= range.upperBound else {
            throw XCTSkip("the large probe set holds \(probes.count) probes, fewer than \(range.upperBound)")
        }
        var boards: [Float] = []
        for probe in probes[range] { boards += BoardEncoder.encode(probe.state, encoding: encoding) }
        return boards
    }

    private static func indices(_ indexer: EngramIndexer, boards: [Float], count: Int) throws -> [Int32] {
        var indices = [Int32](repeating: -1, count: try indexer.outputCount(positions: count))
        try boards.withUnsafeBufferPointer { planes in
            try indices.withUnsafeMutableBufferPointer { try indexer.computeIndices(positions: count, planes: planes, into: $0) }
        }
        return indices
    }

    /// Runs a value baseline and leaves it PENDING (committed, not verified):
    /// the state the trainer's phase 2 leaves it in while phase 3 runs.
    private static func pendingBaseline(_ network: ChessNetwork, boards: [Float], count: Int,
                                        indices: [Int32]) async throws -> MPSGraphTensorData {
        let box = Box<MPSGraphTensorData?>(nil)
        try await network.computeValueBaselineGPU(batchBoards: boards, count: count, engramIndices: indices) {
            box.value = $0
        }
        return try XCTUnwrap(box.value)
    }

    /// Protects (F1): a value baseline committed without a wait keeps its own
    /// inputs while another call of the same batch size reuses the network's
    /// per-size input arrays: with the baseline of batch A still pending,
    /// `evaluateBatched`, `computeBatchStats` and `evaluateAnalysisTaps` of a
    /// different batch B (boards and Engram indices) leave the baseline
    /// equal, bit for bit, to A's verified baseline.
    /// Fails if: a reuse site writes the shared input arrays while the
    /// baseline's GPU work may not have read them yet (the baseline then
    /// reads B's boards or indices — or a mix — and silently feeds training a
    /// v(s) of the wrong positions).
    func testAPendingValueBaselineKeepsItsInputsWhenAnotherCallReusesThem() async throws {
        try requireMetal()
        // The default preset's tower (5 blocks of 128 channels, 7×7) and
        // 2,048 positions: a baseline that runs for milliseconds on the GPU,
        // so it is still running when the next call writes its inputs.
        var arch = NetworkArchitecture.preset(.v4_5block_7x7)
        arch.engram = EngramConfiguration(branches: [Self.branch(insertion: .afterBlock(index: 0), valueInit: .standard)])
        try arch.validate()
        let network = try await runOffTheCooperativePool { [arch] in
            try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 31), analysisTaps: true)
        }
        let count = min(2048, Self.allProbes.count / 2)
        let indexer = try XCTUnwrap(network.engramIndexInput?.indexer)
        // Encoding and indexing 4,096 boards: off the cooperative pool.
        let (a, b, indicesA) = try await runOffTheCooperativePool { [arch] in
            let a = try Self.boards(0..<count, encoding: arch.inputEncoding)
            let b = try Self.boards(count..<(2 * count), encoding: arch.inputEncoding)
            return (a, b, try Self.indices(indexer, boards: a, count: count))
        }

        let referenceData = try await Self.pendingBaseline(network, boards: a, count: count, indices: indicesA)
        try await runOffTheCooperativePool { try network.verifyPendingValueBaseline() }
        let reference = ChessNetwork.readFloatsFP32(from: referenceData, count: count)
        XCTAssertTrue(reference.allSatisfy(\.isFinite))

        let reuses: [(String, @Sendable () async throws -> Void)] = [
            ("evaluateBatched", { try await network.evaluateBatched(batchBoards: b, count: count) { _, _, _ in } }),
            ("computeBatchStats", { _ = try await network.computeBatchStats(boards: b, count: count) }),
            ("evaluateAnalysisTaps", {
                _ = try await network.evaluateAnalysisTaps(boards: b, count: count, tapNames: ["engram0_gate"])
            }),
        ]
        for (site, reuse) in reuses {
            // The baseline is held on the GPU (behind the gate) until well
            // after the reuse has written its inputs — unless the reuse waits
            // for it, as the guard does. Without the guard the overwrite
            // therefore always lands before the baseline reads its inputs,
            // not only when the GPU happens to be slow.
            try Self.holdGPUWork(on: network.commandQueue, releaseAfterSeconds: 3)
            let pending = try await Self.pendingBaseline(network, boards: a, count: count, indices: indicesA)
            try await reuse()
            try await runOffTheCooperativePool { try network.verifyPendingValueBaseline() }
            let values = ChessNetwork.readFloatsFP32(from: pending, count: count)
            XCTAssertEqual(Self.mismatches(values, reference), 0, site)
        }
    }

    /// Commits, on `queue`, a command buffer that waits for a shared event
    /// signalled `releaseAfterSeconds` from now, so the queue's later work
    /// cannot start before then (Metal runs one queue's command buffers in
    /// order, and an event wait blocks every command after it). A test gate,
    /// not network work: it goes around `GPUSubmission` on purpose — it has
    /// no outputs to check, and the work behind it is checked as usual.
    private static func holdGPUWork(on queue: MTLCommandQueue, releaseAfterSeconds: Double) throws {
        let event = try XCTUnwrap(queue.device.makeSharedEvent(), "shared event")
        let gate = try XCTUnwrap(queue.makeCommandBuffer(), "gate command buffer")
        gate.label = "test.gpuGate"
        gate.encodeWaitForEvent(event, value: 1)
        gate.commit()
        DispatchQueue.global().asyncAfter(deadline: .now() + releaseAfterSeconds) { event.signaledValue = 1 }
    }

    /// Protects (T1): the memory reaches the trunk — with a non-zero value
    /// projection, the block output after the branch equals trunk + α·v at
    /// every channel and square (CPU from the audit taps), the contribution
    /// is clearly non-zero, and the network's outputs differ from the same
    /// weights with the value projection zeroed.
    /// Fails if: the branch returns the trunk unchanged while keeping its
    /// taps, adds an ungated or wrongly broadcast α·v, or adds it elsewhere.
    func testANonZeroGatedContributionReachesTheTrunk() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture([Self.branch(insertion: .afterBlock(index: 1), valueInit: .standard)])
        let network = try await runOffTheCooperativePool {
            try ChessNetwork(arch: arch, initialization: .seeded(initSeed: 13), analysisTaps: true)
        }
        let count = 4
        let boards = Self.boards(count, encoding: arch.inputEncoding)
        let taps = Dictionary(uniqueKeysWithValues: try await network.evaluateAnalysisTaps(boards: boards, count: count)
            .map { ($0.name, $0.values) })
        let trunk = try XCTUnwrap(taps["engram0_trunk"])
        let value = try XCTUnwrap(taps["engram0_value"])
        let gate = try XCTUnwrap(taps["engram0_gate"])
        let output = try XCTUnwrap(taps["block1_output"])
        let channels = 32
        XCTAssertEqual(output.count, count * channels * 64)
        var worst = 0.0
        var largestContribution = 0.0
        for position in 0..<count {
            for channel in 0..<channels {
                for square in 0..<64 {
                    let i = (position * channels + channel) * 64 + square
                    let contribution = Double(gate[position * 64 + square]) * Double(value[i])
                    largestContribution = max(largestContribution, abs(contribution))
                    worst = max(worst, abs(Double(output[i]) - (Double(trunk[i]) + contribution)))
                }
            }
        }
        XCTAssertGreaterThan(largestContribution, 0.05, "a clearly non-zero α·v")
        XCTAssertLessThan(worst, 1e-5 * max(1, largestContribution), "block1_output vs trunk + α·v")

        let plan = arch.weightTensorPlan()
        let valueIndex = try XCTUnwrap(plan.firstIndex { $0.name == "engram0.value.weight" })
        var zeroed = try await network.exportWeights()
        zeroed[valueIndex] = [Float](repeating: 0, count: zeroed[valueIndex].count)
        let twin = try await runOffTheCooperativePool { try ChessNetwork(arch: arch, initialization: .overwrittenByLoad) }
        try await twin.loadWeights(zeroed)
        let with = try await CoreMLParity.networkOutputs(network: network, boards: boards, count: count)
        let without = try await CoreMLParity.networkOutputs(network: twin, boards: boards, count: count)
        let policyChange = try XCTUnwrap(zip(with.policy, without.policy).map { abs($0 - $1) }.max())
        let valueChange = try XCTUnwrap(zip(with.value, without.value).map { abs($0 - $1) }.max())
        XCTAssertGreaterThan(policyChange, 1e-3, "the memory changes the policy")
        XCTAssertGreaterThan(valueChange, 1e-5, "the memory changes the value")
    }

    /// Protects (T2): every entry point that feeds Engram indices writes the
    /// indices of the batch it runs: with the per-size input arrays primed by
    /// batch A, each path run on a different batch B of the same size gives
    /// exactly what an independent network with the same weights gives for B
    /// alone. Two branches with distinct hash seeds make reading one
    /// branch's head planes for the other observable.
    /// Fails if: a path leaves A's indices in place (stale), writes only the
    /// boards, or slices another branch's planes.
    func testEveryEntryPointRunsItsOwnBatchsIndicesAfterAnotherBatch() async throws {
        try requireMetal()
        let arch = try Self.tinyArchitecture(
            [Self.branch(insertion: .afterBlock(index: 0), seed: 7, valueInit: .standard),
             Self.branch(name: "late", insertion: .afterBlock(index: 2), seed: 99, valueInit: .standard)])
        // Training-mode batch normalization: `computeBatchStats` exists only
        // there (both networks share the mode, so every comparison is like
        // for like).
        let network = try await runOffTheCooperativePool {
            try ChessNetwork(arch: arch, bnMode: .training, initialization: .seeded(initSeed: 21), analysisTaps: true)
        }
        let reference = try await runOffTheCooperativePool {
            try ChessNetwork(arch: arch, bnMode: .training, initialization: .overwrittenByLoad, analysisTaps: true)
        }
        try await reference.loadWeights(try await network.exportWeights())
        let count = 6
        let a = try Self.boards(0..<count, encoding: arch.inputEncoding)
        let b = try Self.boards(count..<(2 * count), encoding: arch.inputEncoding)
        let indexer = try XCTUnwrap(network.engramIndexInput?.indexer)
        let indicesB = try Self.indices(indexer, boards: b, count: count)

        let expected = try await CoreMLParity.networkOutputs(network: reference, boards: b, count: count)
        let expectedTaps = try await reference.evaluateAnalysisTaps(boards: b, count: count)
        let expectedStats = try await reference.computeBatchStats(boards: b, count: count)
        let expectedBaselineData = try await Self.pendingBaseline(reference, boards: b, count: count, indices: indicesB)
        try await runOffTheCooperativePool { try reference.verifyPendingValueBaseline() }
        let expectedBaseline = ChessNetwork.readFloatsFP32(from: expectedBaselineData, count: count)
        let aOutputs = try await CoreMLParity.networkOutputs(network: reference, boards: a, count: count)
        XCTAssertGreaterThan(Self.mismatches(aOutputs.policy, expected.policy), 0, "A and B differ")

        func prime() async throws { _ = try await CoreMLParity.networkOutputs(network: network, boards: a, count: count) }

        try await prime()
        let batched = try await CoreMLParity.networkOutputs(network: network, boards: b, count: count)
        XCTAssertEqual(Self.mismatches(batched.policy, expected.policy), 0, "evaluateBatched policy")
        XCTAssertEqual(Self.mismatches(batched.value, expected.value), 0, "evaluateBatched value")

        try await prime()
        let pointerValues = Box<[Float]>([])
        let pointer = UnsafeMutablePointer<Float>.allocate(capacity: b.count)
        defer { pointer.deallocate() }
        pointer.initialize(from: b, count: b.count)
        try await network.evaluateBatched(batchBoardsPointer: pointer, floatCount: b.count, count: count) { _, v, _ in
            pointerValues.value = Array(v)
        }
        XCTAssertEqual(Self.mismatches(pointerValues.value, expected.value), 0, "pointer evaluateBatched")

        try await prime()
        let baselineData = try await Self.pendingBaseline(network, boards: b, count: count, indices: indicesB)
        try await runOffTheCooperativePool { try network.verifyPendingValueBaseline() }
        let baseline = ChessNetwork.readFloatsFP32(from: baselineData, count: count)
        XCTAssertEqual(Self.mismatches(baseline, expectedBaseline), 0, "value baseline")

        try await prime()
        let stats = try await network.computeBatchStats(boards: b, count: count)
        XCTAssertEqual(stats.means.count, expectedStats.means.count)
        XCTAssertEqual(Self.mismatches(stats.means.flatMap { $0 }, expectedStats.means.flatMap { $0 }), 0,
                       "computeBatchStats means")
        XCTAssertEqual(Self.mismatches(stats.vars.flatMap { $0 }, expectedStats.vars.flatMap { $0 }), 0,
                       "computeBatchStats variances")

        try await prime()
        let taps = try await network.evaluateAnalysisTaps(boards: b, count: count)
        XCTAssertEqual(taps.map(\.name), expectedTaps.map(\.name))
        for (tap, reference) in zip(taps, expectedTaps) {
            XCTAssertEqual(Self.mismatches(tap.values, reference.values), 0, "tap \(tap.name)")
        }
    }
}
