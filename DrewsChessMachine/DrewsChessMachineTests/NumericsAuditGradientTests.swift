import Metal
import XCTest
@testable import DrewsChessMachine

/// The numerics audit's training-loss gradient checks
/// (`NumericsAudit+Gradients.swift`, `ChessTrainer.lossGradients`).
final class NumericsAuditGradientTests: XCTestCase {

    private func requireMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal not available") }
    }

    /// A one-block fp32 tower, the analyzer-coverage base.
    private static func architecture() throws -> NetworkArchitecture {
        guard let base = try AnalyzerCoverageTests.coverageArchitectures().first?.1 else {
            throw XCTSkip("no coverage architectures")
        }
        return base
    }

    /// `count` positions of one deterministic game from the start (each ply
    /// plays the legal move `ply % legal.count`), each with its played move
    /// and a value target cycling win / draw / loss.
    private static func gamePositions(count: Int, encoding: InputEncoding) throws -> [NumericsAudit.AuditPosition] {
        let engine = ChessGameEngine(state: .starting, adjudication: .serverAuthoritative)
        var positions: [NumericsAudit.AuditPosition] = []
        for ply in 0..<count {
            let legal = engine.currentLegalMoves
            guard !legal.isEmpty else { break }
            let state = engine.state
            let move = legal[ply % legal.count]
            positions.append(NumericsAudit.AuditPosition(
                board: BoardEncoder.encode(state, history: engine.recentStates, encoding: encoding),
                legalPolicyIndices: legal.map { PolicyEncoding.policyIndex($0, currentPlayer: state.currentPlayer) },
                valueTarget: ply % 3,
                playedPolicyIndex: PolicyEncoding.policyIndex(move, currentPlayer: state.currentPlayer)))
            try engine.applyMoveAndAdvance(move)
        }
        return positions
    }

    private static func positionSet(_ positions: [NumericsAudit.AuditPosition]) -> NumericsAudit.PositionSet {
        NumericsAudit.PositionSet(positions: positions, summary: NumericsAudit.PositionSetSummary(
            total: positions.count, startPosition: 0, corpusPositions: 0, corpusSource: nil, corpusNote: "test",
            lichessGames: 0, lichessPositions: 0, lichessGamesSkipped: [], lichessNote: "test",
            withValueTarget: positions.filter { $0.valueTarget != nil }.count))
    }

    /// The feed arrays of `positions`, as the audit builds them.
    private static func batch(_ positions: [NumericsAudit.AuditPosition]) -> (boards: [Float], moves: [Int32], zs: [Float], masks: [Float]) {
        var boards: [Float] = [], moves: [Int32] = [], zs: [Float] = []
        var masks = [Float](repeating: 0, count: positions.count * ChessNetwork.policySize)
        for (row, position) in positions.enumerated() {
            boards += position.board
            moves.append(Int32(position.playedPolicyIndex ?? -1))
            zs.append([Float(1), 0, -1][position.valueTarget ?? 1])
            for index in position.legalPolicyIndices { masks[row * ChessNetwork.policySize + index] = 1 }
        }
        return (boards, moves, zs, masks)
    }

    private static func trainer(
        arch: NetworkArchitecture, weights: [[Float]], policyLossWeight: Float = ChessTrainer.policyLossWeightDefault
    ) async throws -> ChessTrainer {
        let trainer = try ChessTrainer(
            dropoutStream: DCMRandomStreams(masterSeed: 3).generator(.probe(name: "test.dropout", trainerStep: 0)),
            policyLossWeight: policyLossWeight, arch: arch, initialization: .overwrittenByLoad)
        try await trainer.loadBaseWeightsResetVelocity(weights)
        return trainer
    }

    private static func seededWeights(_ arch: NetworkArchitecture) async throws -> [[Float]] {
        let network = try ChessNetwork(arch: arch, bnMode: .inference, initialization: .seeded(initSeed: 21))
        return try await network.exportWeights()
    }

    /// The gradient is the training loss's: a small step against it lowers
    /// the loss by about ε·‖g‖² (central difference), and a step along it
    /// raises it. The policy term is weighted 0 here: its advantage reads the
    /// value baseline, which a training step computes from the current
    /// weights and feeds as a constant (no gradient through it), so the loss
    /// as a function of the weights has a term the gradient deliberately
    /// leaves out; the value, entropy and illegal-mass terms have none.
    func testTheGradientIsTheTrainingLossGradient() async throws {
        try requireMetal()
        let arch = try Self.architecture()
        let weights = try await Self.seededWeights(arch)
        let positions = try Self.gamePositions(count: 48, encoding: arch.inputEncoding)
        let b = Self.batch(positions)
        let trainer = try await Self.trainer(arch: arch, weights: weights, policyLossWeight: 0)
        let at = try await trainer.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks)
        XCTAssertEqual(at.gradients.count, trainer.network.trainableVariables.count)
        XCTAssertTrue(at.gradientFormats.allSatisfy { $0 == .fp32 })
        let normSquared = at.gradients.reduce(0.0) { $0 + $1.reduce(0.0) { $0 + Double($1) * Double($1) } }
        XCTAssertGreaterThan(normSquared, 0)
        XCTAssertTrue(at.totalLoss.isFinite)

        // Same batch again: deterministic.
        let again = try await trainer.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks)
        XCTAssertEqual(again.totalLoss, at.totalLoss)

        let epsilon = 1e-3 / normSquared.squareRoot()
        func stepped(_ sign: Double) -> [[Float]] {
            var moved = weights
            for index in at.gradients.indices {
                for j in moved[index].indices {
                    moved[index][j] -= Float(sign * epsilon * Double(at.gradients[index][j]))
                }
            }
            return moved
        }
        let down = try await Self.trainer(arch: arch, weights: stepped(1), policyLossWeight: 0)
        let lossDown = try await down.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks).totalLoss
        let up = try await Self.trainer(arch: arch, weights: stepped(-1), policyLossWeight: 0)
        let lossUp = try await up.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks).totalLoss
        let predicted = epsilon * normSquared
        let measured = (Double(lossUp) - Double(lossDown)) / 2
        XCTAssertLessThan(lossDown, at.totalLoss)
        XCTAssertGreaterThan(lossUp, at.totalLoss)
        XCTAssertEqual(measured / predicted, 1, accuracy: 0.2, "central difference \(measured), first order \(predicted)")
    }

    /// Reading gradients changes nothing in the trainer: weights, BatchNorm
    /// running statistics, velocity, masters, step clock and dropout state.
    func testReadingGradientsChangesNoTrainerState() async throws {
        try requireMetal()
        let arch = try Self.architecture().withComputeDataType(.bFloat16, tail: .mixedFinalProjection)
        let weights = try await Self.seededWeights(arch)
        let b = Self.batch(try Self.gamePositions(count: 16, encoding: arch.inputEncoding))
        let trainer = try await Self.trainer(arch: arch, weights: weights)
        let stateBefore = try await trainer.exportTrainerWeights()
        let workingBefore = try await trainer.network.exportWeights()
        let dropoutBefore = try await trainer.captureDropoutState()
        let stepsBefore = trainer.completedTrainSteps
        let readback = try await trainer.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks)
        XCTAssertTrue(readback.gradientFormats.contains(.bf16))
        let stateAfter = try await trainer.exportTrainerWeights()
        let workingAfter = try await trainer.network.exportWeights()
        XCTAssertEqual(stateAfter, stateBefore)
        XCTAssertEqual(workingAfter, workingBefore)
        let dropoutAfter = try await trainer.captureDropoutState()
        XCTAssertEqual(dropoutAfter, dropoutBefore)
        XCTAssertEqual(trainer.completedTrainSteps, stepsBefore)
    }

    /// A malformed batch is refused before any GPU work.
    func testAMalformedBatchIsRefused() async throws {
        try requireMetal()
        let arch = try Self.architecture()
        let trainer = try await Self.trainer(arch: arch, weights: try await Self.seededWeights(arch))
        let b = Self.batch(try Self.gamePositions(count: 4, encoding: arch.inputEncoding))
        do {
            _ = try await trainer.lossGradients(boards: b.boards, moves: b.moves, zs: Array(b.zs.dropLast()), legalMasks: b.masks)
            XCTFail("a batch with a missing outcome was accepted")
        } catch ChessTrainerError.lossGradientBatchMalformed {
        }
    }

    /// The whole check: every build's gradients, compared with fp32; the fp32
    /// build has no error against itself and nothing it flushed; the reduced
    /// builds' errors are finite and their findings carry the tail suffix.
    func testTheAuditComparesEveryBuildWithFP32() async throws {
        try requireMetal()
        let arch = try Self.architecture()
        let weights = try await Self.seededWeights(arch)
        var positions = try Self.gamePositions(count: 40, encoding: arch.inputEncoding)
        // The start position has neither a played move nor a result: left out.
        positions.insert(NumericsAudit.AuditPosition(
            board: positions[0].board, legalPolicyIndices: positions[0].legalPolicyIndices,
            valueTarget: nil, playedPolicyIndex: nil), at: 0)
        let (gradients, note) = try await NumericsAudit.runGradients(
            weights: weights, arch: arch, positions: Self.positionSet(positions))
        XCTAssertNil(note)
        let result = try XCTUnwrap(gradients)
        XCTAssertEqual(result.eligiblePositions, 40)
        XCTAssertEqual(result.batchSize, 40)
        XCTAssertEqual(result.batches, 1)
        XCTAssertEqual(result.positionsLeftOut, 0)
        XCTAssertEqual(result.buildErrors, [:])
        XCTAssertEqual(result.buildsBuilt, NumericsAudit.AuditBuild.all)
        XCTAssertEqual(result.losses.count, NumericsAudit.AuditBuild.all.count)
        XCTAssertEqual(result.tensors.count, arch.trainableTensorPlan().count)
        for tensor in result.tensors {
            XCTAssertEqual(tensor.perFormat.count, NumericsAudit.AuditBuild.all.count, tensor.name)
            for report in tensor.perFormat {
                if report.format == .fp32 {
                    XCTAssertNil(report.relativeErrorVsFP32, tensor.name)
                    XCTAssertNil(report.flushToZeroFraction, tensor.name)
                } else {
                    XCTAssertEqual(report.gradientFormat, report.format, tensor.name)
                    XCTAssertNotNil(report.flushToZeroFraction, tensor.name)
                }
                XCTAssertEqual(report.nonFiniteFraction, 0, tensor.name)
            }
        }
        // A reduced build's gradients differ from fp32's, by a measurable,
        // finite amount, in every tensor that has a gradient.
        let bf16Errors = result.tensors.compactMap { tensor in
            tensor.perFormat.first { $0.format == .bf16 && $0.policyTail == .mixedFinalProjection }?.relativeErrorVsFP32
        }
        XCTAssertFalse(bf16Errors.isEmpty)
        XCTAssertTrue(bf16Errors.allSatisfy { $0 > 0 && $0.isFinite }, "\(bf16Errors)")
        XCTAssertLessThan(bf16Errors.sorted()[bf16Errors.count / 2], 0.2, "median bf16 gradient error")
        for loss in result.losses where loss.format != .fp32 {
            let delta = try XCTUnwrap(loss.totalLossDeltaVsFP32)
            XCTAssertLessThan(abs(delta), 0.1, "\(loss.format) \(loss.policyTail)")
        }
        for finding in NumericsAudit.gradientFindings(result) {
            XCTAssertEqual(finding.area, "gradients")
            XCTAssertNotEqual(finding.format, .fp32, "fp32 is the reference: \(finding.subject)")
            XCTAssertTrue(finding.subject.contains(" (policy tail "), finding.subject)
        }
        let summary = NumericsAudit.Result.gradientSummaryLines(result)
        XCTAssertEqual(summary.count, 1 + NumericsAudit.AuditBuild.all.count)
    }

    /// A set with no position carrying both a played move and a result has
    /// no gradient check, and says why.
    func testNoEligiblePositionGivesANote() async throws {
        try requireMetal()
        let arch = try Self.architecture()
        let positions = try Self.gamePositions(count: 3, encoding: arch.inputEncoding).map {
            NumericsAudit.AuditPosition(board: $0.board, legalPolicyIndices: $0.legalPolicyIndices,
                                        valueTarget: $0.valueTarget, playedPolicyIndex: nil)
        }
        let (gradients, note) = try await NumericsAudit.runGradients(
            weights: try await Self.seededWeights(arch), arch: arch, positions: Self.positionSet(positions))
        XCTAssertNil(gradients)
        XCTAssertEqual(note, NumericsAudit.noGradientPositionsNote)
    }

    private static func readback(_ gradient: [Float], format: NumericFormat) -> ChessTrainer.LossGradientReadback {
        ChessTrainer.LossGradientReadback(gradients: [gradient], gradientFormats: [format],
                                          totalLoss: 1, policyLoss: 0.5, valueLoss: 0.5)
    }

    /// The verdicts on hand-made gradients: an underflow flush is BAD, a
    /// zero for another reason degraded, a nonzero gradient where fp32 has
    /// none degraded, a non-finite value BAD, a close copy fine.
    func testTheVerdictsOnHandMadeGradients() throws {
        let fp16Build = NumericsAudit.AuditBuild(format: .fp16, policyTail: .mixedFinalProjection)
        func verdict(reference: [Float], own: [Float], format: NumericFormat = .fp16) throws -> NumericsAudit.GradientFormatReport {
            let accumulator = GradientAccumulator(names: ["w"])
            try accumulator.add(build: .reference, names: ["w"], readbacks: [Self.readback(reference, format: .fp32)])
            try accumulator.add(build: fp16Build, names: ["w"], readbacks: [Self.readback(own, format: format)])
            let reports = accumulator.result(builds: [.reference, fp16Build])
            return try XCTUnwrap(reports.tensors.first?.perFormat.first { $0.format == .fp16 })
        }
        let base: [Float] = (1...100).map { Float($0) / 100 }
        XCTAssertEqual(try verdict(reference: base, own: base).verdict, .fine)

        // Two of 102 nonzero fp32 values below fp16's normal range, flushed.
        let tiny = base + [1e-6, 2e-6]
        let flushed = try verdict(reference: tiny, own: base + [0, 0])
        XCTAssertEqual(flushed.flushToZeroFraction ?? 0, 2.0 / 102, accuracy: 1e-12)
        XCTAssertEqual(flushed.verdict, .bad)

        // Two normal-range values zeroed (a flipped gate): degraded, not flush.
        var gated = base
        gated[10] = 0
        gated[20] = 0
        let zeroed = try verdict(reference: base, own: gated)
        XCTAssertEqual(zeroed.flushToZeroFraction, 0)
        XCTAssertEqual(zeroed.zeroedFraction ?? 0, 0.02, accuracy: 1e-12)
        XCTAssertGreaterThanOrEqual(zeroed.verdict, .degraded)

        // fp32 all zero, the build not.
        let spurious = try verdict(reference: [0, 0, 0], own: [0, 1e-3, 0])
        XCTAssertEqual(spurious.nonzeroWhereFP32IsZero, 1)
        XCTAssertNil(spurious.relativeErrorVsFP32)
        XCTAssertEqual(spurious.verdict, .degraded)

        var nonFinite = base
        nonFinite[3] = .nan
        XCTAssertEqual(try verdict(reference: base, own: nonFinite).verdict, .bad)
    }

    /// Protects: a small tensor's report carries each build's gradient element
    /// by element (the batch mean), so a relative error can be read per channel.
    /// Fails if: the values are summed instead of averaged, taken from one
    /// batch, taken from the fp32 reference for every build, carry a non-finite
    /// value instead of nil (which would fail the audit's JSON encode), or are
    /// reported for a tensor above the element limit.
    func testSmallTensorsReportEachBuildsGradientElementByElement() throws {
        let bf16Build = NumericsAudit.AuditBuild(format: .bf16, policyTail: .float32FromPreBatchNorm)
        let limit = NumericsAudit.gradientValuesElementLimit
        let names = ["small", "large"]
        func readback(_ small: [Float], _ large: [Float], format: NumericFormat) -> ChessTrainer.LossGradientReadback {
            ChessTrainer.LossGradientReadback(gradients: [small, large], gradientFormats: [format, format],
                                              totalLoss: 1, policyLoss: 0.5, valueLoss: 0.5)
        }
        let large = [Float](repeating: 1e-3, count: limit + 1)
        let accumulator = GradientAccumulator(names: names)
        try accumulator.add(build: .reference, names: names, readbacks: [
            readback([1, 2, 3], large, format: .fp32), readback([3, 4, 5], large, format: .fp32)])
        try accumulator.add(build: bf16Build, names: names, readbacks: [
            readback([1, 2, .nan], large, format: .bf16), readback([5, 2, 5], large, format: .bf16)])
        let tensors = accumulator.result(builds: [.reference, bf16Build]).tensors
        func values(_ name: String, _ format: NumericFormat) throws -> [Double?]? {
            let tensor = try XCTUnwrap(tensors.first { $0.name == name })
            return try XCTUnwrap(tensor.perFormat.first { $0.format == format }).elementGradients
        }
        XCTAssertEqual(try values("small", .fp32), [2, 3, 4])
        XCTAssertEqual(try values("small", .bf16), [3, 2, nil])
        XCTAssertNil(try values("large", .fp32))
        XCTAssertNil(try values("large", .bf16))
    }

    /// An Engram model's dense table gradients come back whole, nonzero only
    /// in rows the batch looked up (and nowhere for a branch whose value
    /// projection starts at zero).
    func testAnEngramModelsTableGradientsAreDense() async throws {
        try requireMetal()
        guard let arch = try AnalyzerCoverageTests.coverageArchitectures().first(where: { $0.1.engram != nil })?.1,
              let engram = arch.engram else {
            return XCTFail("the coverage set lost its Engram model")
        }
        let weights = try await Self.seededWeights(arch)
        let b = Self.batch(try Self.gamePositions(count: 12, encoding: arch.inputEncoding))
        let trainer = try await Self.trainer(arch: arch, weights: weights)
        let readback = try await trainer.lossGradients(boards: b.boards, moves: b.moves, zs: b.zs, legalMasks: b.masks)
        let plan = arch.trainableTensorPlan()
        for branch in engram.branches {
            for head in branch.heads.indices {
                let index = try XCTUnwrap(plan.firstIndex { $0.name == branch.tableTensorName(head: head) })
                let gradient = readback.gradients[index]
                XCTAssertEqual(gradient.count, branch.heads[head].rows * branch.heads[head].width)
                let width = branch.heads[head].width
                let touchedRows = Set(stride(from: 0, to: gradient.count, by: width).filter { start in
                    gradient[start..<(start + width)].contains { $0 != 0 }
                })
                // A zero-initialized value projection passes no gradient back
                // to its rows (∂L/∂rows = W_Vᵀ·∂L/∂v = 0) until it moves.
                if branch.valueInit == .zero {
                    XCTAssertEqual(touchedRows.count, 0, branch.tableTensorName(head: head))
                } else {
                    XCTAssertGreaterThan(touchedRows.count, 0, branch.tableTensorName(head: head))
                    XCTAssertLessThanOrEqual(touchedRows.count, 12 * 64, branch.tableTensorName(head: head))
                }
            }
        }
    }
}
