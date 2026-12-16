import XCTest
@testable import DrewsChessMachine

/// F5's input-gradient network (plan validation V-F5): the margin it computes
/// is `PolicyMargin`'s frozen margin, and its gradient with respect to the
/// input planes equals central finite differences, element by element and on
/// the continuous halfmove-clock plane as a whole.
final class InputGradientTests: XCTestCase {
    private typealias Fixtures = AblationInterventionFixtures

    /// The fixture tower with SiLU everywhere: a smooth function, so a central
    /// difference has no kink to straddle and every element must agree.
    static let smoothArchitecture = NetworkArchitecture(
        inputEncoding: .basic30, channels: 16, numBlocks: 2, stemConvKernelSize: 3,
        activationFunction: .silu, blockActivationStyle: .pre,
        blockSkipMerge: .cleanAdd, blockUseRezero: false, rezeroAlphaInit: 1,
        blockConv1KernelSize: 3, blockConv2KernelSize: 3,
        blockSeStyle: .none, blockSeReductionRatio: 4,
        policyHeadStyle: .intermediateConv, policyPreConvChannels: 16,
        valueHeadStyle: .wdlSoftmax, valueHeadConvChannels: 4, valueHeadHiddenUnits: 16,
        computeDataType: .float32
    )

    /// Positions (one Black to move, one with a running halfmove clock), each
    /// with two accepted legal moves and a rival.
    static func positions() throws -> [(state: GameState, accepted: [Int], rival: Int)] {
        let fens = [
            "r3k2r/ppp2ppp/2n5/3pp3/3PP3/2N5/PPP2PPP/R3K2R w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
            "8/5k2/3p4/2pP4/2P5/5K2/8/8 w - - 37 60",
        ]
        return try fens.map { fen in
            let state = try FENParser.parse(fen)
            let legal = MoveGenerator.legalMoves(for: state).map { PolicyEncoding.policyIndex($0, currentPlayer: state.currentPlayer) }
            return (state, [legal[0], legal[2]], legal[1])
        }
    }

    /// The tests' own step and tolerance, tighter than the runtime check's
    /// (whose absolute floor would let a near-zero wrong gradient through):
    /// on the smooth fixture a 1e-2 central difference is accurate to ~1e-4.
    static let step: Float = 1e-2

    static func close(_ gradient: Double, _ difference: Double) -> Bool {
        abs(gradient - difference) <= 2e-2 * max(abs(gradient), abs(difference)) + 1e-4
    }

    static func network(_ arch: NetworkArchitecture) throws -> ChessNetwork {
        let weights = try runBlocking { try await Fixtures.seededWeights(arch) }.weights
        return try InputGradientNetwork.make(architecture: arch, weights: weights, label: "InputGradientTests")
    }

    static func pass(_ network: ChessNetwork, boards: [Float], positions: [(state: GameState, accepted: [Int], rival: Int)])
        throws -> ChessNetwork.InputGradientPassResult {
        let targets = try InputGradientNetwork.acceptedTargets(positions.map(\.accepted))
        let rivals = positions.map { Int32($0.rival) }
        return try runBlocking {
            try await network.evaluateInputGradient(boards: boards, count: positions.count, acceptedTargets: targets, rivals: rivals)
        }
    }

    /// Protects: the graph's margin is logsumexp(z_A) − z_r of its own logits.
    /// Fails if: the CE target, the additive mask or the rival's one-hot is
    /// wrong (a sign, the wrong cell, the mask on the wrong side).
    func testTheMarginIsTheFrozenMargin() throws {
        try Fixtures.requireMetal()
        let positions = try Self.positions()
        let arch = Self.smoothArchitecture
        let network = try Self.network(arch)
        let boards = positions.flatMap { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
        let result = try Self.pass(network, boards: boards, positions: positions)
        for (k, position) in positions.enumerated() {
            let logits = Array(result.policy[(k * ChessNetwork.policySize)..<((k + 1) * ChessNetwork.policySize)])
            let entries = (position.accepted + [position.rival]).map {
                PolicyMargin.LegalMoveLogit(move: MoveGenerator.legalMoves(for: position.state)[0], policyIndex: $0, logit: logits[$0])
            }
            let expected = PolicyMargin.compute(logits: entries, accepted: Set(position.accepted),
                                                frozen: .rival(position.rival)).frozenMargin
            XCTAssertEqual(Double(result.margins[k]), expected, accuracy: 1e-4, "position \(k)")
        }
    }

    /// Protects: ∂m/∂x per input element (V-F5), in the input's own layout.
    /// Fails if: the gradient is taken of another quantity, is transposed
    /// between planes or squares, or belongs to another position of the batch.
    func testTheGradientEqualsCentralDifferencesElementByElement() throws {
        try Fixtures.requireMetal()
        let positions = try Self.positions()
        let arch = Self.smoothArchitecture
        let network = try Self.network(arch)
        let boards = positions.flatMap { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
        let result = try Self.pass(network, boards: boards, positions: positions)
        let width = arch.inputPlanes * 64
        let step = Self.step
        // Occupied and empty squares of several planes, in every position.
        let elements = [(0, 52), (0, 12), (3, 63), (6, 3), (11, 4), (12, 0), (16, 20), (17, 9), (19, 40), (25, 33)]
        var checked = 0
        var magnitudes: [Double] = []
        for k in positions.indices {
            for (plane, square) in elements where plane < arch.inputPlanes {
                let index = k * width + plane * 64 + square
                var up = boards
                up[index] += step
                var down = boards
                down[index] -= step
                let plus = try Self.pass(network, boards: up, positions: positions)
                let minus = try Self.pass(network, boards: down, positions: positions)
                let difference = (Double(plus.margins[k]) - Double(minus.margins[k])) / (2 * Double(step))
                magnitudes.append(abs(difference))
                XCTAssertTrue(Self.close(Double(result.gradients[index]), difference),
                              "position \(k) plane \(plane) square \(square): gradient \(result.gradients[index]), FD \(difference)")
                // Another position's margin does not move.
                let other = (k + 1) % positions.count
                XCTAssertEqual(plus.margins[other], minus.margins[other], accuracy: 1e-5)
                checked += 1
            }
        }
        XCTAssertEqual(checked, positions.count * elements.count)
        // The comparison means something only where the margin moves.
        XCTAssertGreaterThan(magnitudes.sorted()[magnitudes.count / 2], 1e-3, "median |∂m/∂x| too small to test against")
    }

    /// Protects: the plane-17 check the saliency run makes on R-mxrv (the
    /// halfmove clock, one continuous broadcast plane): the gradient summed
    /// over the plane equals the central difference of shifting the plane.
    /// Fails if: `shifting` moves another plane or the sum reads another plane.
    func testTheHalfmovePlaneSumEqualsShiftingThePlane() throws {
        try Fixtures.requireMetal()
        let positions = try Self.positions()
        let arch = Self.smoothArchitecture
        let network = try Self.network(arch)
        let plane = try XCTUnwrap(InputGradientNetwork.planeIndex(analyzerLabel: SaliencyCLI.continuousPlaneLabel,
                                                                 encoding: arch.inputEncoding))
        XCTAssertEqual(plane, 17)
        let boards = positions.flatMap { BoardEncoder.encode($0.state, encoding: arch.inputEncoding) }
        let step = Self.step
        let result = try Self.pass(network, boards: boards, positions: positions)
        let plus = try Self.pass(network, boards: InputGradientNetwork.shifting(
            plane: plane, by: step, in: boards, planesPerPosition: arch.inputPlanes), positions: positions)
        let minus = try Self.pass(network, boards: InputGradientNetwork.shifting(
            plane: plane, by: -step, in: boards, planesPerPosition: arch.inputPlanes), positions: positions)
        let width = arch.inputPlanes * 64
        for k in positions.indices {
            let sum = (0..<64).reduce(0.0) { $0 + Double(result.gradients[k * width + plane * 64 + $1]) }
            let difference = (Double(plus.margins[k]) - Double(minus.margins[k])) / (2 * Double(step))
            XCTAssertTrue(Self.close(sum, difference), "position \(k): Σ gradient \(sum), FD \(difference)")
            XCTAssertGreaterThan(abs(difference), 1e-4, "position \(k): the plane must move the margin to test anything")
        }
        let shifted = InputGradientNetwork.shifting(plane: plane, by: step, in: boards, planesPerPosition: arch.inputPlanes)
        for (index, (a, b)) in zip(boards, shifted).enumerated() {
            let inPlane = (index % width) / 64 == plane
            XCTAssertEqual(b - a, inPlane ? step : 0, accuracy: 1e-7)
        }
    }

    /// Protects: an input-gradient network is fp32 and stands alone; a pass
    /// needs one. Fails if: a bf16 network or an instrumented one builds, or a
    /// plain network answers a gradient pass.
    func testRefusals() throws {
        try Fixtures.requireMetal()
        let bf16 = try Self.smoothArchitecture.withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        XCTAssertThrowsError(try ChessNetwork(arch: bf16, bnMode: .inference, initialization: .seeded(initSeed: 1))
            .enableInputGradient())
        XCTAssertThrowsError(try ChessNetwork(arch: Self.smoothArchitecture, bnMode: .inference, initialization: .seeded(initSeed: 1),
                                              ablationSites: true).enableInputGradient())
        XCTAssertThrowsError(try ChessNetwork(arch: Self.smoothArchitecture, bnMode: .training, initialization: .seeded(initSeed: 1))
            .enableInputGradient())
        let twice = try ChessNetwork(arch: Self.smoothArchitecture, bnMode: .inference, initialization: .seeded(initSeed: 1))
        try twice.enableInputGradient()
        XCTAssertThrowsError(try twice.enableInputGradient())
        let plain = try ChessNetwork(arch: Self.smoothArchitecture, bnMode: .inference, initialization: .seeded(initSeed: 1))
        let positions = try Self.positions()
        let boards = positions.flatMap { BoardEncoder.encode($0.state, encoding: Self.smoothArchitecture.inputEncoding) }
        do {
            _ = try Self.pass(plain, boards: boards, positions: positions)
            XCTFail("a network built without inputGradient answered a gradient pass")
        } catch ChessNetworkError.inputGradientRefused {
        }
        XCTAssertThrowsError(try InputGradientNetwork.acceptedTargets([[]]))
        let targets = try InputGradientNetwork.acceptedTargets([[3, 7, 7]])
        XCTAssertEqual(targets[3], 0.5)
        XCTAssertEqual(targets[7], 0.5)
        XCTAssertEqual(targets.reduce(0, +), 1)
        // The mask excludes a cell only while it stays far below the accepted logits.
        var logits = [Float](repeating: 0, count: ChessNetwork.policySize)
        logits[3] = 2
        XCTAssertTrue(InputGradientNetwork.maskExcludes(logits: logits[...], accepted: [3]))
        logits[9] = 1e9
        XCTAssertFalse(InputGradientNetwork.maskExcludes(logits: logits[...], accepted: [3]),
                       "a masked cell tied with the accepted ones would halve their gradient")
        // At 4e9 Float spacing is 512: a masked cell equal to the accepted one must still be caught.
        logits = [Float](repeating: 0, count: ChessNetwork.policySize)
        logits[3] = 4_294_967_296
        logits[9] = 5_294_967_296
        XCTAssertFalse(InputGradientNetwork.maskExcludes(logits: logits[...], accepted: [3]))
        // The runtime check's comparison: relative where large, absolute floor where small.
        XCTAssertTrue(InputGradientNetwork.agrees(gradient: 1.0, finiteDifference: 1.005))
        XCTAssertFalse(InputGradientNetwork.agrees(gradient: 1.0, finiteDifference: 1.1))
        XCTAssertFalse(InputGradientNetwork.agrees(gradient: 1.0, finiteDifference: -1.0))
        XCTAssertFalse(InputGradientNetwork.agrees(gradient: .nan, finiteDifference: 0))
    }
}
